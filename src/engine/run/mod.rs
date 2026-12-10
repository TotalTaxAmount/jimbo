//! Simulated full-run loop and the minimal shop policy.
//!
//! The micro planner chooses a hand play or discard inside one blind. This
//! module drives everything around it: selecting the next blind, cashing out,
//! shopping, skipping packs, and stopping when the run wins, loses, or hits
//! the step cap. Blind decisions are injected by the caller so the same loop
//! can be used by the bench's sim-only validation and, later, by a live
//! driver.
//!
//! The shop policy is deliberately minimal and is not a macro planner. It
//! buys an affordable Joker when a slot is free, prefers purchases that keep
//! the $5 interest boundary intact, and always leaves the shop.
//!
//! For RL data collection, [`Exploration`] adds deterministic epsilon-greedy
//! sampling over [`legal_macro_actions`]; it never samples on a Blind stage.
//! There, [`Macro::blind_action`] may take any number of non-state-driven macro
//! actions (Joker/consumable sales and consumable uses) between Micro hand
//! decisions, and Micro owns every play/discard.

use std::{
    fmt,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use balatro_rs::{
    config::Config as GameConfig,
    error::GameError,
    game::Game,
    stage::{Blind, End, Stage},
};
use balatro_types::{DeckVariant, Stake};
use strum::IntoEnumIterator;

pub use jimbo_micro::{AppliedMicroPlan, MicroPlanError, apply_micro_plan};

use crate::engine::{
    Macro, MacroAction,
    macros::{
        Exploration,
        legal_actions::{legal_action_index, legal_macro_actions},
        logging::{MicroSummary, TransitionLogger, TransitionRecord},
        observation::{
            LastBlindFeedback, MacroObservation, MicroContext, MicroEstimate, blind_key,
        },
        search::{MacroSearch, SearchSummary},
    },
    micro::BlindIntent,
};

mod driver;
mod logging;

pub use logging::RunLogging;
#[cfg(test)]
pub(crate) use logging::won_game;

use driver::play_run_inner;

/// Periodic per-run progress output.
#[derive(Debug, Clone)]
pub struct RunProgress {
    /// Print after every `every` completed steps. Values below one are treated
    /// as one.
    pub every: usize,
    /// Prefix identifying the run in each line.
    pub label: String,
}

/// Hard limits for one simulated run.
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Highest ante the run may play. Beating the Boss Blind of this ante
    /// wins the run.
    pub ante_cap: usize,
    /// Maximum number of macro/micro steps across the whole run.
    pub max_steps: usize,
    /// Maximum number of decisions inside one blind.
    pub max_blind_steps: usize,
    /// Optional one-shot debug capture of the full game before a macro action.
    pub capture: Option<Arc<DecisionCapture>>,
    /// Optional periodic progress lines written to stderr.
    pub progress: Option<RunProgress>,
}

/// One-shot full-state snapshot for reproducing a macro decision.
///
/// This is debug instrumentation only. The policy never reads it, so it cannot
/// introduce hidden information into a decision.
#[derive(Debug)]
pub struct DecisionCapture {
    step: usize,
    run_id: Option<String>,
    path: PathBuf,
    name: String,
    written: AtomicBool,
}

impl DecisionCapture {
    pub fn new(
        step: usize,
        run_id: Option<String>,
        path: PathBuf,
        name: impl Into<String>,
    ) -> Self {
        Self {
            step,
            run_id,
            path,
            name: name.into(),
            written: AtomicBool::new(false),
        }
    }

    pub(super) fn write_if_step(
        &self,
        game: &Game,
        record_step: usize,
        cap: usize,
        run_id: Option<&str>,
    ) -> Result<(), String> {
        if record_step != self.step || self.written.load(Ordering::Relaxed) {
            return Ok(());
        }
        if let Some(expected) = &self.run_id
            && run_id != Some(expected.as_str())
        {
            return Ok(());
        }
        let fixture = crate::engine::fixture::RunFixture::from_game(
            self.name.clone(),
            game.seed,
            cap,
            game.clone(),
            format!("captured before transition step {record_step}"),
        );
        fixture.save(&self.path)?;
        self.written.store(true, Ordering::Relaxed);
        Ok(())
    }
}

impl RunConfig {
    /// Limits sized for `ante_cap`: three blinds per ante, each with enough
    /// decisions for plays and discards, plus shop/pack transitions.
    pub fn new(ante_cap: usize) -> Self {
        let ante_cap = ante_cap.max(1);
        Self {
            ante_cap,
            max_steps: ante_cap
                .saturating_mul(3)
                .saturating_add(2)
                .saturating_mul(200),
            max_blind_steps: 200,
            capture: None,
            progress: None,
        }
    }
}

/// How a simulated run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunEnd {
    /// Cleared the Boss Blind of `ante_cap`.
    Win,
    /// Lost a blind or ran out of plays.
    Lose,
    /// The step cap fired before the run reached a terminal stage.
    StepCap,
}

/// Counts of every executed macro action, including exploration-only kinds.
///
/// The minimal policy only emits select/cash-out/buy-joker/leave/skip, but an
/// exploratory run can execute any [`MacroAction`]. Counting every variant
/// keeps the summary honest about what the data actually contains.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MacroCounts {
    pub select_blind: usize,
    pub skip_blind: usize,
    pub buy_joker: usize,
    pub buy_consumable: usize,
    pub buy_and_use_consumable: usize,
    pub buy_voucher: usize,
    pub buy_playing_card: usize,
    pub buy_pack: usize,
    pub sell_joker: usize,
    pub sell_consumable: usize,
    pub use_consumable: usize,
    pub reroll: usize,
    pub leave_shop: usize,
    pub pick_pack: usize,
    pub skip_pack: usize,
    pub cash_out: usize,
    pub continue_blind: usize,
}

impl MacroCounts {
    /// Record one executed action.
    pub fn record(&mut self, action: &MacroAction) {
        match action {
            MacroAction::SelectBlind(_) => self.select_blind += 1,
            MacroAction::SkipBlind(_) => self.skip_blind += 1,
            MacroAction::BuyJoker(_) => self.buy_joker += 1,
            MacroAction::BuyConsumable(_) => self.buy_consumable += 1,
            MacroAction::BuyAndUseConsumable(_) => {
                self.buy_and_use_consumable += 1;
            }
            MacroAction::BuyVoucher(_) => self.buy_voucher += 1,
            MacroAction::BuyPlayingCard(_) => self.buy_playing_card += 1,
            MacroAction::BuyPack(_) => self.buy_pack += 1,
            MacroAction::SellJoker(_) => self.sell_joker += 1,
            MacroAction::SellConsumable(_) => self.sell_consumable += 1,
            MacroAction::UseConsumable { .. } => self.use_consumable += 1,
            MacroAction::Reroll => self.reroll += 1,
            MacroAction::LeaveShop => self.leave_shop += 1,
            MacroAction::PickPackCard { .. } => self.pick_pack += 1,
            MacroAction::SkipPack => self.skip_pack += 1,
            MacroAction::CashOut => self.cash_out += 1,
            MacroAction::ContinueBlind => self.continue_blind += 1,
        }
    }

    /// Every counter in a stable order, for summaries and merge tests.
    pub fn entries(&self) -> [(&'static str, usize); 17] {
        [
            ("select_blind", self.select_blind),
            ("skip_blind", self.skip_blind),
            ("buy_joker", self.buy_joker),
            ("buy_consumable", self.buy_consumable),
            ("buy_and_use_consumable", self.buy_and_use_consumable),
            ("buy_voucher", self.buy_voucher),
            ("buy_playing_card", self.buy_playing_card),
            ("buy_pack", self.buy_pack),
            ("sell_joker", self.sell_joker),
            ("sell_consumable", self.sell_consumable),
            ("use_consumable", self.use_consumable),
            ("reroll", self.reroll),
            ("leave_shop", self.leave_shop),
            ("pick_pack", self.pick_pack),
            ("skip_pack", self.skip_pack),
            ("cash_out", self.cash_out),
            ("continue_blind", self.continue_blind),
        ]
    }

    pub fn total(&self) -> usize {
        self.entries().iter().map(|(_, count)| count).sum()
    }

    /// Accumulate another run's counts.
    pub fn merge(&mut self, other: Self) {
        self.select_blind += other.select_blind;
        self.skip_blind += other.skip_blind;
        self.buy_joker += other.buy_joker;
        self.buy_consumable += other.buy_consumable;
        self.buy_and_use_consumable += other.buy_and_use_consumable;
        self.buy_voucher += other.buy_voucher;
        self.buy_playing_card += other.buy_playing_card;
        self.buy_pack += other.buy_pack;
        self.sell_joker += other.sell_joker;
        self.sell_consumable += other.sell_consumable;
        self.use_consumable += other.use_consumable;
        self.reroll += other.reroll;
        self.leave_shop += other.leave_shop;
        self.pick_pack += other.pick_pack;
        self.skip_pack += other.skip_pack;
        self.cash_out += other.cash_out;
        self.continue_blind += other.continue_blind;
    }
}

/// Observed result of one simulated run.
#[derive(Debug, Clone)]
pub struct RunOutcome {
    pub end: RunEnd,
    /// Ante the run was on when it ended. A win equals `ante_cap`.
    pub final_ante: usize,
    pub money: usize,
    /// How many shops the run entered.
    pub shops: usize,
    pub steps: usize,
    pub macro_counts: MacroCounts,
    pub elapsed: Duration,
}

/// Reasons the loop cannot continue.
#[derive(Debug)]
pub enum RunError {
    /// A macro action was rejected by the simulator.
    Macro {
        action: MacroAction,
        stage: Stage,
        error: GameError,
    },
    /// The injected blind player reported a failure (panic, invalid plan...).
    BlindFailed(String),
    /// A blind used more than `max_blind_steps` decisions.
    BlindStepCap { blind: Blind, steps: usize },
    /// The policy has no answer for this stage.
    UnsupportedStage(Stage),
    /// Writing a transition record failed.
    Logging(String),
    /// Writing a decision fixture failed.
    Fixture(String),
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Macro {
                action,
                stage,
                error,
            } => write!(
                formatter,
                "macro action {action:?} failed in stage {stage:?}: {error}"
            ),
            Self::BlindFailed(message) => write!(formatter, "blind step failed: {message}"),
            Self::BlindStepCap { blind, steps } => write!(
                formatter,
                "blind {blind:?} did not terminate within {steps} decisions"
            ),
            Self::UnsupportedStage(stage) => {
                write!(formatter, "no run policy for stage {stage:?}")
            }
            Self::Logging(message) => write!(formatter, "transition logging failed: {message}"),
            Self::Fixture(message) => write!(formatter, "decision fixture failed: {message}"),
        }
    }
}

impl std::error::Error for RunError {}

/// Build a fresh deterministic run at ante 1 with the baseline Red Deck /
/// White Stake setup.
///
/// The starting money matches the real game's White Stake ($4), and
/// `ante_cap` is the ante whose Boss Blind ends the run.
///
/// Use [`new_run_with_setup`] to select a different deck or stake.
pub fn new_run(seed: u64, ante_cap: usize) -> Game {
    new_run_with_setup(seed, ante_cap, DeckVariant::Red, Stake::White)
        .expect("the Red Deck / White Stake baseline is always supported")
}

/// Build a fresh deterministic run at ante 1 for a specific deck and stake.
///
/// `money_start` is $4 before the deck's starting-money bonus (Yellow adds
/// $10), and `ante_cap` is the ante whose Boss Blind ends the run. The setup is
/// rejected before `Game::new` when any modifier is not modeled by the
/// simulator, so callers that collect data never train on a silently
/// non-faithful game. The returned run has already been started.
pub fn new_run_with_setup(
    seed: u64,
    ante_cap: usize,
    deck: DeckVariant,
    stake: Stake,
) -> Result<Game, String> {
    let config = run_config(seed, ante_cap, deck, stake)?;
    let mut game = Game::new(config);
    game.start();
    Ok(game)
}

/// Validate a deck/stake pair without constructing a run.
///
/// Returns the same clear error [`new_run_with_setup`] would return for an
/// unsupported combination.
pub fn validate_run_setup(deck: DeckVariant, stake: Stake) -> Result<(), String> {
    run_config(0, 1, deck, stake).map(|_| ())
}

/// Build the shared `GameConfig` for a run, rejecting unsupported modifiers.
fn run_config(
    seed: u64,
    ante_cap: usize,
    deck: DeckVariant,
    stake: Stake,
) -> Result<GameConfig, String> {
    let ante_cap = ante_cap.max(1);
    let mut config = GameConfig::new();
    config.seed = Some(seed);
    config.seed_str = None;
    config.ante_start = 1;
    config.ante_end = ante_cap;
    config.round_start = 1;
    config.money_start = 4;
    config.deck = deck;
    config.stake = stake;
    if let Some(reason) = config.unsupported_simulation_reason() {
        return Err(format!(
            "unsupported deck/stake combination ({deck:?} deck, {stake:?} stake): {reason}"
        ));
    }
    Ok(config)
}

/// Parse a deck name from a CLI flag or config file.
///
/// Accepts the canonical name (`Red`), the display name (`Red Deck`), and the
/// save id (`b_red`), case-insensitively. Hyphens and underscores are treated
/// as spaces, so `red-deck` and `RED_DECK` also work.
pub fn parse_deck_variant(value: &str) -> Result<DeckVariant, String> {
    let normalized = normalize_setup_name(value);
    if let Some(deck) = DeckVariant::iter().find(|deck| {
        let canonical = format!("{deck:?}").to_ascii_lowercase();
        let id = deck.id().replace('_', " ").to_ascii_lowercase();
        normalized == canonical
            || normalized == format!("{canonical} deck")
            || normalized == id
            || normalized == format!("{id} deck")
    }) {
        return Ok(deck);
    }
    let names = DeckVariant::iter()
        .map(|deck| format!("{deck:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "unknown deck {value:?}; expected one of {names}, \"<Name> Deck\", \
         or a save id such as b_red"
    ))
}

/// Parse a stake name from a CLI flag or config file.
///
/// Accepts the canonical name (`White`) and the display name (`White Stake`),
/// case-insensitively. Hyphens and underscores are treated as spaces.
pub fn parse_stake(value: &str) -> Result<Stake, String> {
    let normalized = normalize_setup_name(value);
    if let Some(stake) = Stake::iter().find(|stake| {
        let canonical = format!("{stake:?}").to_ascii_lowercase();
        normalized == canonical || normalized == format!("{canonical} stake")
    }) {
        return Ok(stake);
    }
    let names = Stake::iter()
        .map(|stake| format!("{stake:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "unknown stake {value:?}; expected one of {names} or \"<Name> Stake\""
    ))
}

fn normalize_setup_name(value: &str) -> String {
    value
        .trim()
        .to_ascii_lowercase()
        .replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Play one run from ante 1 until it wins, loses, or hits a cap.
///
/// `apply_blind_step` must play or discard exactly once in the current blind
/// and update `game` to the resulting state. It receives Macro's optional
/// [`BlindIntent`]: `Some` asks for [`Micro::decide_with_intent`], while `None`
/// keeps the existing [`Micro::decide`] path. It may return an error after
/// recording its own diagnostics; the loop then stops.
pub fn play_run(
    game: &mut Game,
    config: &RunConfig,
    macros: &Macro,
    mut apply_blind_step: impl FnMut(&mut Game, Option<BlindIntent>) -> Result<(), String>,
) -> Result<RunOutcome, RunError> {
    play_run_logged(
        game,
        config,
        macros,
        Exploration::disabled(),
        None,
        move |game, intent| apply_blind_step(game, intent).map(|()| None),
    )
}

/// [`play_run`] with deterministic epsilon-greedy exploration and optional
/// JSONL transition logging.
///
/// With `exploration.epsilon > 0` each non-blind decision samples uniformly
/// from the current legal macro actions with that probability and otherwise
/// uses `macros`. The per-step RNG is derived from the exploration seed, run id,
/// and step, so the same inputs reproduce the same action sequence. Blind
/// stages ask Macro for any number of in-blind actions, then call
/// `apply_blind_step` once per Micro play/discard.
///
/// The blind callback receives Macro's optional [`BlindIntent`] for the step
/// and may return a [`MicroSummary`] for the blind-step record; return `None`
/// when logging is disabled or no summary is available.
///
/// Reward convention: intermediate steps are `0.0`; a win is `+1.0`, a loss is
/// `-1.0`, and a harness step cap is `0.0` with `win = null`. `final_ante` is
/// only set on the terminal record, along with the configured `ante_cap` and the
/// game-relative `won_game`. Every executed step records the post-action
/// observation in `next_observation`, including one that ends the run; synthetic
/// harness terminations that execute no action leave it `None`. `exploratory` is
/// set only on actions the sampler produced; policy macro actions and every Micro
/// blind step are `false`.
pub fn play_run_logged(
    game: &mut Game,
    config: &RunConfig,
    macros: &Macro,
    exploration: Exploration,
    logging: Option<RunLogging<'_>>,
    apply_blind_step: impl FnMut(&mut Game, Option<BlindIntent>) -> Result<Option<MicroSummary>, String>,
) -> Result<RunOutcome, RunError> {
    play_run_inner(
        game,
        config,
        macros,
        exploration,
        logging,
        None,
        apply_blind_step,
    )
}

/// [`play_run_logged`] with a [`MacroSearch`] for non-blind decisions.
///
/// Every macro stage asks the search for its action instead of using
/// `macros.run_action` directly. Exploration still wins when it samples an
/// action; search is the fallback. Blind stages remain with Micro.
pub fn play_run_searched(
    game: &mut Game,
    config: &RunConfig,
    macros: &Macro,
    exploration: Exploration,
    logging: Option<RunLogging<'_>>,
    search: &MacroSearch<'_>,
    apply_blind_step: impl FnMut(&mut Game, Option<BlindIntent>) -> Result<Option<MicroSummary>, String>,
) -> Result<RunOutcome, RunError> {
    play_run_inner(
        game,
        config,
        macros,
        exploration,
        logging,
        Some(search),
        apply_blind_step,
    )
}

#[cfg(test)]
mod tests;
