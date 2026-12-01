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
//! sampling over [`legal_macro_actions`]; it never samples on a Blind stage,
//! where Micro owns the decision.

use std::{
    collections::HashSet,
    fmt,
    time::{Duration, Instant},
};

use balatro_rs::{
    action::Action,
    available::Available,
    config::Config as GameConfig,
    error::GameError,
    game::Game,
    stage::{Blind, End, Stage},
};

use crate::engine::{
    Macro, MacroAction,
    macros::{
        Exploration,
        actions::{legal_action_index, legal_macro_actions},
        data::{MicroSummary, TransitionLogger, TransitionRecord},
        observation::{
            LastBlindFeedback, MacroObservation, MicroContext, MicroEstimate, blind_key,
        },
        search::{MacroSearch, SearchSummary},
    },
    micro::{Action as MicroAction, BlindIntent, Micro, Plan},
};

/// Hard limits for one simulated run.
#[derive(Debug, Clone, Copy)]
pub struct RunConfig {
    /// Highest ante the run may play. Beating the Boss Blind of this ante
    /// wins the run.
    pub ante_cap: usize,
    /// Maximum number of macro/micro steps across the whole run.
    pub max_steps: usize,
    /// Maximum number of decisions inside one blind.
    pub max_blind_steps: usize,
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
}

impl MacroCounts {
    /// Record one executed action.
    pub fn record(&mut self, action: &MacroAction) {
        match action {
            MacroAction::SelectBlind(_) => self.select_blind += 1,
            MacroAction::SkipBlind(_) => self.skip_blind += 1,
            MacroAction::BuyJoker(_) => self.buy_joker += 1,
            MacroAction::BuyConsumable(_) => self.buy_consumable += 1,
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
        }
    }

    /// Every counter in a stable order, for summaries and merge tests.
    pub fn entries(&self) -> [(&'static str, usize); 15] {
        [
            ("select_blind", self.select_blind),
            ("skip_blind", self.skip_blind),
            ("buy_joker", self.buy_joker),
            ("buy_consumable", self.buy_consumable),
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
        }
    }
}

impl std::error::Error for RunError {}

/// Build a fresh deterministic run at ante 1.
///
/// The starting money matches the real game's White Stake ($4), and
/// `ante_cap` is the ante whose Boss Blind ends the run.
pub fn new_run(seed: u64, ante_cap: usize) -> Game {
    let ante_cap = ante_cap.max(1);
    let mut config = GameConfig::new();
    config.seed = Some(seed);
    config.seed_str = None;
    config.ante_start = 1;
    config.ante_end = ante_cap;
    config.round_start = 1;
    config.money_start = 4;
    let mut game = Game::new(config);
    game.start();
    game
}

/// Optional per-step transition logging for [`play_run_logged`].
pub struct RunLogging<'a> {
    pub logger: &'a mut TransitionLogger,
    /// Stable id for this run within the campaign/file.
    pub run_id: String,
    /// The run seed (the value passed to [`new_run`]).
    pub seed: u64,
}

/// One captured pre-action snapshot. Only built when logging is enabled.
struct PendingTransition {
    observation: MacroObservation,
    legal: Vec<MacroAction>,
    chosen_index: Option<usize>,
}

/// A macro action choice plus the search target that produced (or lost to
/// exploration) it.
struct MacroChoice {
    action: Option<MacroAction>,
    exploratory: bool,
    search: Option<SearchSummary>,
}

impl PendingTransition {
    fn capture(
        game: &Game,
        chosen: Option<&MacroAction>,
        micro_context: Option<&MicroContext>,
    ) -> Self {
        let observation = MacroObservation::from_game_with_context(game, micro_context);
        let legal = legal_macro_actions(game);
        let chosen_index = chosen.and_then(|chosen| legal_action_index(&legal, chosen));
        Self {
            observation,
            legal,
            chosen_index,
        }
    }
}

fn terminal_end(game: &Game) -> Option<RunEnd> {
    match game.stage {
        Stage::End(End::Win) => Some(RunEnd::Win),
        Stage::End(End::Lose) => Some(RunEnd::Lose),
        _ => None,
    }
}

/// Post-step observation. Only encoded when logging is enabled.
fn capture_next_observation(
    logging: &Option<RunLogging<'_>>,
    game: &Game,
    micro_context: Option<&MicroContext>,
) -> Option<MacroObservation> {
    logging
        .as_ref()
        .map(|_| MacroObservation::from_game_with_context(game, micro_context))
}

/// Game-relative win label for a terminal transition.
///
/// The real game is won by clearing the ante-8 Boss Blind. A run that later
/// loses in endless mode still won the game, so any `final_ante > 8` implies
/// the ante-8 win. At exactly ante 8 the outcome is ambiguous (win versus a loss
/// on the Boss), so `end` decides. A configured cap below 8 cannot establish a
/// game win, and a harness step cap is not a game outcome, so both are `None`
/// and downstream labelers mask the win target.
fn won_game(final_ante: usize, ante_cap: usize, end: RunEnd) -> Option<bool> {
    if ante_cap < 8 || end == RunEnd::StepCap {
        return None;
    }
    Some(final_ante > 8 || (final_ante == 8 && end == RunEnd::Win))
}

/// Append one record. A no-op when logging is disabled.
#[allow(clippy::too_many_arguments)]
fn log_transition(
    logging: &mut Option<RunLogging<'_>>,
    step: usize,
    pending: Option<PendingTransition>,
    chosen: Option<&MacroAction>,
    exploratory: bool,
    next_observation: Option<MacroObservation>,
    micro: Option<MicroSummary>,
    search: Option<SearchSummary>,
    end: Option<RunEnd>,
    final_ante: usize,
    ante_cap: usize,
) -> Result<(), RunError> {
    let (Some(logging), Some(pending)) = (logging.as_mut(), pending) else {
        return Ok(());
    };
    let mut record = TransitionRecord::new(
        logging.run_id.clone(),
        logging.seed,
        step,
        pending.observation,
        pending.legal,
    );
    record.chosen_action_index = pending.chosen_index;
    record.chosen_action = chosen.cloned();
    record.exploratory = exploratory;
    record.next_observation = next_observation;
    record.micro = micro;
    record.search = search;
    if let Some(end) = end {
        record.done = true;
        record.final_ante = Some(final_ante);
        record.ante_cap = Some(ante_cap);
        record.won_game = won_game(final_ante, ante_cap, end);
        match end {
            RunEnd::Win => {
                record.reward = 1.0;
                record.win = Some(true);
                record.end_reason = Some("win".to_string());
            }
            RunEnd::Lose => {
                record.reward = -1.0;
                record.win = Some(false);
                record.end_reason = Some("lose".to_string());
            }
            RunEnd::StepCap => {
                // Harness termination, not a game outcome.
                record.reward = 0.0;
                record.win = None;
                record.end_reason = Some("step_cap".to_string());
            }
        }
    }
    logging
        .logger
        .append(&record)
        .map_err(|error| RunError::Logging(error.to_string()))
}

/// Result of applying a Micro [`Plan`] to a cloned game.
#[derive(Debug, Clone)]
pub struct AppliedMicroPlan {
    pub game: Game,
    /// The plan cleared the blind and moved to `PostBlind`.
    pub cleared: bool,
    /// The plan ended the run.
    pub lost: bool,
    /// Score change caused by the action.
    pub score_delta: f64,
    /// Money change caused by the action.
    pub money_delta: i64,
}

/// A Micro plan could not be applied to this game.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroPlanError {
    message: String,
}

impl MicroPlanError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for MicroPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for MicroPlanError {}

/// Apply a Micro plan exactly as the bench does.
///
/// Joker order is applied first and the Joker registry is rebuilt so copied
/// effects (Blueprint/Brainstorm) see their new positions. A play puts the
/// selected cards first in `available` and then calls the simulator's
/// `Action::Play`; a discard marks the selected positions and calls
/// `Action::Discard`. Card-order plans (`hand_order`) cannot be expressed as a
/// separate simulator action, so the selected-first ordering is the closest
/// equivalent and matches `bench`'s application path.
///
/// The plan is bounds-checked before indexing. `bench` performs its richer
/// shape/prediction validation separately and shares this application step.
pub fn apply_micro_plan(game: &Game, plan: &Plan) -> Result<AppliedMicroPlan, MicroPlanError> {
    let hand_len = game.available.cards().len();
    let mut sim = game.clone();

    if let Some(order) = &plan.joker_order {
        let joker_len = game.jokers.len();
        if order.len() != joker_len {
            return Err(MicroPlanError::new(format!(
                "joker_order has {} entries for {joker_len} jokers",
                order.len()
            )));
        }
        let mut seen = vec![false; joker_len];
        for &index in order {
            if index >= joker_len {
                return Err(MicroPlanError::new(format!(
                    "joker_order index {index} out of range {joker_len}"
                )));
            }
            if seen[index] {
                return Err(MicroPlanError::new(format!(
                    "joker_order repeats index {index}"
                )));
            }
            seen[index] = true;
        }
        sim.jokers = order
            .iter()
            .map(|index| game.jokers[*index].clone())
            .collect();
        sim.register_jokers();
    }

    match &plan.action {
        MicroAction::Play => {
            if plan.play_count == 0 || plan.play_count > 5 {
                return Err(MicroPlanError::new(format!(
                    "play_count {} is outside 1..=5",
                    plan.play_count
                )));
            }
            if plan.fallback_play.len() != plan.play_count {
                return Err(MicroPlanError::new(format!(
                    "fallback has {} cards but play_count is {}",
                    plan.fallback_play.len(),
                    plan.play_count
                )));
            }
            let mut selected = HashSet::new();
            for &index in &plan.fallback_play {
                if index >= hand_len {
                    return Err(MicroPlanError::new(format!(
                        "fallback_play index {index} out of range {hand_len}"
                    )));
                }
                if !selected.insert(index) {
                    return Err(MicroPlanError::new(format!(
                        "fallback_play repeats index {index}"
                    )));
                }
            }

            let hand = game.available.cards();
            let mut ordered: Vec<(balatro_rs::card::Card, bool)> = Vec::with_capacity(hand.len());
            for &index in &plan.fallback_play {
                ordered.push((hand[index], true));
            }
            for (index, card) in hand.iter().enumerate() {
                if !selected.contains(&index) {
                    ordered.push((*card, false));
                }
            }
            sim.available = Available::from_cards(ordered);
            sim.handle_action(Action::Play())
                .map_err(|error| MicroPlanError::new(format!("sim rejected play: {error:?}")))?;
        }
        MicroAction::Discard(indices) => {
            if indices.is_empty() {
                return Err(MicroPlanError::new("discard plan is empty"));
            }
            if indices.len() > 5 {
                return Err(MicroPlanError::new(format!(
                    "discard plan has {} cards (max 5)",
                    indices.len()
                )));
            }
            let mut selected = HashSet::new();
            for &index in indices {
                if index >= hand_len {
                    return Err(MicroPlanError::new(format!(
                        "discard index {index} out of range {hand_len}"
                    )));
                }
                if !selected.insert(index) {
                    return Err(MicroPlanError::new(format!(
                        "discard repeats index {index}"
                    )));
                }
            }

            let hand = game.available.cards();
            let ordered: Vec<(balatro_rs::card::Card, bool)> = hand
                .iter()
                .enumerate()
                .map(|(index, card)| (*card, selected.contains(&index)))
                .collect();
            sim.available = Available::from_cards(ordered);
            sim.handle_action(Action::Discard())
                .map_err(|error| MicroPlanError::new(format!("sim rejected discard: {error:?}")))?;
        }
    }

    let cleared = matches!(sim.stage, Stage::PostBlind());
    let lost = matches!(sim.stage, Stage::End(_));
    let score_delta = sim.score - game.score;
    let money_delta = sim.money as i64 - game.money as i64;
    Ok(AppliedMicroPlan {
        game: sim,
        cleared,
        lost,
        score_delta,
        money_delta,
    })
}

/// Roll a run out from `game` under the baseline macro policy and Micro.
///
/// The input is cloned, so the caller's state is untouched. Blind decisions
/// use [`Macro::blind_intent`] to pick [`Micro::decide_with_intent`] when an
/// intent is present and [`Micro::decide`] otherwise, then [`apply_micro_plan`].
/// Every non-blind decision uses `macros.run_action`. The rollout stops at
/// `End`, `ante_cap`, or the step caps in `config`.
pub fn rollout(
    game: &Game,
    config: &RunConfig,
    micro: &Micro,
    macros: &Macro,
) -> Result<RunOutcome, RunError> {
    let mut sim = game.clone();
    play_run_logged(
        &mut sim,
        config,
        macros,
        Exploration::disabled(),
        None,
        |state, intent| {
            let plan = match intent {
                Some(intent) => micro.decide_with_intent(state, intent),
                None => micro.decide(state),
            };
            let applied =
                apply_micro_plan(state, &plan).map_err(|error| error.message().to_string())?;
            *state = applied.game;
            Ok(None)
        },
    )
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
/// stages are always left to `apply_blind_step` (Micro).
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

fn play_run_inner(
    game: &mut Game,
    config: &RunConfig,
    macros: &Macro,
    exploration: Exploration,
    mut logging: Option<RunLogging<'_>>,
    search: Option<&MacroSearch<'_>>,
    mut apply_blind_step: impl FnMut(
        &mut Game,
        Option<BlindIntent>,
    ) -> Result<Option<MicroSummary>, String>,
) -> Result<RunOutcome, RunError> {
    let started = Instant::now();
    let log_search = logging.is_some();
    let choose_macro = |game: &Game, step: usize| -> MacroChoice {
        let choice = exploration.choose_labeled(game, macros.run_action(game), step);
        if choice.exploratory {
            // Data generation wants a search target even when exploration
            // overrode the recommendation. Skip the extra search when nothing
            // will be logged.
            let search_summary = if log_search {
                search.and_then(|search| {
                    search.choose(game).map(|decision| {
                        SearchSummary::from_decision(&decision, false, search.config())
                    })
                })
            } else {
                None
            };
            return MacroChoice {
                action: choice.action,
                exploratory: true,
                search: search_summary,
            };
        }
        match search {
            Some(search) => match search.choose(game) {
                Some(decision) => {
                    let summary = SearchSummary::from_decision(&decision, true, search.config());
                    MacroChoice {
                        action: Some(decision.chosen),
                        exploratory: false,
                        search: Some(summary),
                    }
                }
                None => MacroChoice {
                    action: choice.action,
                    exploratory: false,
                    search: None,
                },
            },
            None => MacroChoice {
                action: choice.action,
                exploratory: false,
                search: None,
            },
        }
    };
    let mut macro_counts = MacroCounts::default();
    let mut steps = 0usize;
    let mut shops = 0usize;
    let mut blind_steps = 0usize;
    let mut micro_context = MicroContext::default();

    let end = 'run: loop {
        // The current-blind estimate is only meaningful while a blind is in
        // progress. Any other stage clears it; last-blind feedback persists.
        if !matches!(game.stage, Stage::Blind(_)) {
            micro_context.current_blind = None;
        }

        if steps >= config.max_steps {
            if logging.is_some() {
                let pending = PendingTransition::capture(game, None, Some(&micro_context));
                log_transition(
                    &mut logging,
                    steps,
                    Some(pending),
                    None,
                    false,
                    None,
                    None,
                    None,
                    Some(RunEnd::StepCap),
                    game.ante_current.as_usize(),
                    config.ante_cap,
                )?;
            }
            break RunEnd::StepCap;
        }

        if matches!(game.stage, Stage::Blind(_)) {
            blind_steps += 1;
            if blind_steps > config.max_blind_steps {
                return Err(RunError::BlindStepCap {
                    blind: game.blind.unwrap_or(Blind::Small),
                    steps: blind_steps,
                });
            }
        } else {
            blind_steps = 0;
        }

        match game.stage {
            Stage::Blind(_) => {
                // Macro may spend an in-hand Tarot/Spectral on its own targets
                // before handing the blind to Micro. This uses no hand or
                // discard, so Micro's last-blind context is untouched.
                if let Some(action) = macros.blind_consumable(game) {
                    let pending = logging.is_some().then(|| {
                        PendingTransition::capture(game, Some(&action), Some(&micro_context))
                    });
                    perform(game, action.clone(), &mut macro_counts)?;
                    steps += 1;
                    let end = terminal_end(game);
                    let next = capture_next_observation(&logging, game, Some(&micro_context));
                    log_transition(
                        &mut logging,
                        steps,
                        pending,
                        Some(&action),
                        false,
                        next,
                        None,
                        None,
                        end,
                        game.ante_current.as_usize(),
                        config.ante_cap,
                    )?;
                    if let Some(end) = end {
                        break end;
                    }
                    continue;
                }
                let pending = logging
                    .is_some()
                    .then(|| PendingTransition::capture(game, None, Some(&micro_context)));
                let blind_ante = game.ante_current.as_usize();
                let blind_name = game.blind.map(|blind| blind_key(blind).to_string());
                let intent = macros.blind_intent(game);
                let micro = apply_blind_step(game, intent).map_err(RunError::BlindFailed)?;
                if let Some(summary) = micro.as_ref() {
                    if summary.outcome.cleared_blind || summary.outcome.lost_run {
                        micro_context.last_blind = Some(LastBlindFeedback {
                            p_clear: summary.p_clear,
                            expected_cash: summary.expected_cash,
                            margin: summary.outcome.margin,
                            cleared: summary.outcome.cleared_blind,
                            ante: blind_ante,
                            blind: blind_name,
                        });
                        micro_context.current_blind = None;
                    } else {
                        micro_context.current_blind = Some(MicroEstimate {
                            p_clear: summary.p_clear,
                            expected_cash: summary.expected_cash,
                        });
                    }
                }
                steps += 1;
                let end = terminal_end(game);
                let next = capture_next_observation(&logging, game, Some(&micro_context));
                log_transition(
                    &mut logging,
                    steps,
                    pending,
                    None,
                    false,
                    next,
                    micro,
                    None,
                    end,
                    game.ante_current.as_usize(),
                    config.ante_cap,
                )?;
                if let Some(end) = end {
                    break end;
                }
            }
            Stage::Shop() => {
                shops += 1;
                loop {
                    if steps >= config.max_steps {
                        if logging.is_some() {
                            let pending =
                                PendingTransition::capture(game, None, Some(&micro_context));
                            log_transition(
                                &mut logging,
                                steps,
                                Some(pending),
                                None,
                                false,
                                None,
                                None,
                                None,
                                Some(RunEnd::StepCap),
                                game.ante_current.as_usize(),
                                config.ante_cap,
                            )?;
                        }
                        break 'run RunEnd::StepCap;
                    }
                    let choice = choose_macro(game, steps);
                    let action = choice.action.unwrap_or(MacroAction::LeaveShop);
                    let pending = logging.is_some().then(|| {
                        PendingTransition::capture(game, Some(&action), Some(&micro_context))
                    });
                    perform(game, action.clone(), &mut macro_counts)?;
                    steps += 1;
                    let end = terminal_end(game);
                    let next = capture_next_observation(&logging, game, Some(&micro_context));
                    log_transition(
                        &mut logging,
                        steps,
                        pending,
                        Some(&action),
                        choice.exploratory,
                        next,
                        None,
                        choice.search,
                        end,
                        game.ante_current.as_usize(),
                        config.ante_cap,
                    )?;
                    if let Some(end) = end {
                        break 'run end;
                    }
                    // Buying a pack moves to PackOpen; let the outer loop
                    // resolve it instead of leaving the shop from the wrong
                    // stage.
                    if !matches!(game.stage, Stage::Shop()) {
                        break;
                    }
                }
            }
            Stage::End(End::Win) => break RunEnd::Win,
            Stage::End(End::Lose) => break RunEnd::Lose,
            other => {
                let choice = choose_macro(game, steps);
                let Some(action) = choice.action else {
                    return Err(RunError::UnsupportedStage(other));
                };
                let pending = logging
                    .is_some()
                    .then(|| PendingTransition::capture(game, Some(&action), Some(&micro_context)));
                perform(game, action.clone(), &mut macro_counts)?;
                steps += 1;
                let end = terminal_end(game);
                let next = capture_next_observation(&logging, game, Some(&micro_context));
                log_transition(
                    &mut logging,
                    steps,
                    pending,
                    Some(&action),
                    choice.exploratory,
                    next,
                    None,
                    choice.search,
                    end,
                    game.ante_current.as_usize(),
                    config.ante_cap,
                )?;
                if let Some(end) = end {
                    break end;
                }
            }
        }

        if game.ante_current.as_usize() > config.ante_cap {
            // Defensive: a cap mismatch must not let the loop walk into
            // endless antes. Beating the capped Boss normally ends in
            // `Stage::End(Win)` instead.
            let end = if matches!(game.stage, Stage::End(End::Win)) {
                RunEnd::Win
            } else {
                RunEnd::Lose
            };
            if logging.is_some() {
                let pending = PendingTransition::capture(game, None, Some(&micro_context));
                log_transition(
                    &mut logging,
                    steps,
                    Some(pending),
                    None,
                    false,
                    None,
                    None,
                    None,
                    Some(end),
                    game.ante_current.as_usize(),
                    config.ante_cap,
                )?;
            }
            break end;
        }
    };

    if let Some(logging) = logging.as_mut() {
        logging
            .logger
            .flush()
            .map_err(|error| RunError::Logging(error.to_string()))?;
    }

    Ok(RunOutcome {
        end,
        final_ante: game.ante_current.as_usize(),
        money: game.money,
        shops,
        steps,
        macro_counts,
        elapsed: started.elapsed(),
    })
}

fn perform(
    game: &mut Game,
    action: MacroAction,
    macro_counts: &mut MacroCounts,
) -> Result<(), RunError> {
    let stage = game.stage;
    if let Err(error) = action.clone().execute_sim(game) {
        return Err(RunError::Macro {
            action,
            stage,
            error,
        });
    }
    macro_counts.record(&action);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::{Path, PathBuf},
        sync::atomic::{AtomicUsize, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use balatro_rs::{
        available::Available,
        card::{Card, Suit, Value},
        consumable::Consumable,
        deck::Deck,
        joker::{Dna, Jokers, TheJoker, TradingCard},
        shop::ShopOffer,
        tarot::Tarot,
    };

    use super::*;
    use crate::{
        config::MicroConfig,
        engine::macros::{
            SearchConfig,
            data::{MicroConfigSummary, MicroOutcome, MicroSummary},
        },
    };

    fn tiny_micro() -> Micro {
        Micro::with_config(MicroConfig {
            worlds: 1,
            recursive_depth: 0,
            search_budget_ms: None,
            joint_budget_ms: None,
            order_budget_ms: None,
            top_plays: 1,
            joint_candidates: 0,
            rank_candidates: 0,
            root_candidates: 1,
            next_rank_actions: 0,
            parallel: false,
            ..MicroConfig::default()
        })
    }

    fn tiny_search(rollouts: usize) -> SearchConfig {
        SearchConfig {
            rollouts_per_action: rollouts,
            max_actions: 64,
            max_steps: 2,
            common_random_numbers: true,
            parallel: false,
            ..SearchConfig::default()
        }
    }

    static NEXT_LOG: AtomicUsize = AtomicUsize::new(0);

    fn temp_log_path() -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let unique = NEXT_LOG.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "jimbo-run-transition-{}-{nanos}-{unique}.jsonl",
            std::process::id()
        ))
    }

    fn shop_game(money: usize) -> Game {
        let mut game = Game::new(GameConfig::new());
        game.money = money;
        game.stage = Stage::Shop();
        game
    }

    fn joker_offer(cost: usize) -> ShopOffer<Jokers> {
        ShopOffer::with_cost(Jokers::TheJoker(TheJoker::default()), cost, false)
    }

    fn shop_action(game: &Game) -> Option<MacroAction> {
        Macro::default().shop_action(game)
    }

    fn exploration_shop_game(seed: u64) -> Game {
        let mut game = new_run(seed, 1);
        game.stage = Stage::Shop();
        game.money = 20;
        game.reroll_cost = 3;
        game.jokers.push(Jokers::TheJoker(TheJoker::default()));
        game.shop.jokers.push(joker_offer(4));
        game.shop.jokers.push(joker_offer(5));
        game
    }

    fn logged_records(path: &Path) -> Vec<serde_json::Value> {
        fs::read_to_string(path)
            .expect("read log")
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid JSONL"))
            .collect()
    }

    #[test]
    fn won_game_is_game_relative_not_cap_relative() {
        // A real ante-8 win or loss is decided by the terminal event.
        assert_eq!(won_game(8, 8, RunEnd::Win), Some(true));
        assert_eq!(won_game(8, 8, RunEnd::Lose), Some(false));
        // Reaching beyond ante 8 already implies the ante-8 win.
        assert_eq!(won_game(9, 10, RunEnd::Lose), Some(true));
        assert_eq!(won_game(10, 10, RunEnd::Win), Some(true));
        assert_eq!(won_game(8, 10, RunEnd::Lose), Some(false));
        // A cap below the real win ante cannot establish a game win.
        assert_eq!(won_game(1, 1, RunEnd::Win), None);
        assert_eq!(won_game(7, 7, RunEnd::Lose), None);
        // A harness step cap is not a game outcome.
        assert_eq!(won_game(9, 10, RunEnd::StepCap), None);
    }

    #[test]
    fn macro_counts_cover_every_action_kind() {
        let actions = [
            MacroAction::SelectBlind(Blind::Small),
            MacroAction::SkipBlind(Blind::Small),
            MacroAction::BuyJoker(0),
            MacroAction::BuyConsumable(0),
            MacroAction::BuyVoucher(0),
            MacroAction::BuyPlayingCard(0),
            MacroAction::BuyPack(0),
            MacroAction::SellJoker(0),
            MacroAction::SellConsumable(0),
            MacroAction::UseConsumable {
                index: 0,
                targets: Vec::new(),
            },
            MacroAction::Reroll,
            MacroAction::LeaveShop,
            MacroAction::PickPackCard {
                index: 0,
                targets: Vec::new(),
            },
            MacroAction::SkipPack,
            MacroAction::CashOut,
        ];
        let mut counts = MacroCounts::default();
        for action in &actions {
            counts.record(action);
        }
        assert_eq!(counts.total(), actions.len());
        assert_eq!(counts.entries().len(), actions.len());
        assert!(counts.entries().iter().all(|(_, count)| *count == 1));

        let mut merged = MacroCounts::default();
        merged.merge(counts);
        assert_eq!(merged, counts);
    }

    #[test]
    fn starts_a_run_at_ante_one_with_starting_money() {
        let game = new_run(0x1234, 8);
        assert_eq!(game.ante_current.as_usize(), 1);
        assert_eq!(game.ante_end.as_usize(), 8);
        assert_eq!(game.money, 4);
        assert!(matches!(game.stage, Stage::PreBlind()));
        assert!(game.current_boss.is_some());
    }

    #[test]
    fn logged_run_writes_shop_blind_and_terminal_records() {
        let path = temp_log_path();
        let mut logger = TransitionLogger::create(&path).expect("create log");
        let mut game = new_run(0x5EED, 1);
        // Start in the shop so the simple policy leaves it immediately.
        game.stage = Stage::Shop();

        let outcome = play_run_logged(
            &mut game,
            &RunConfig::new(1),
            &Macro::default(),
            Exploration::disabled(),
            Some(RunLogging {
                logger: &mut logger,
                run_id: "test-run".to_string(),
                seed: 0x5EED,
            }),
            |game, _intent| {
                game.stage = Stage::End(End::Lose);
                Ok(Some(MicroSummary {
                    action: "play".to_string(),
                    intent: None,
                    predicted: Some(120.0),
                    p_clear: Some(0.5),
                    expected_cash: Some(3.0),
                    config: MicroConfigSummary {
                        worlds: 1,
                        risk_epsilon: 0.0,
                        recursive_depth: 0,
                        search_budget_ms: None,
                        fast_scoring: true,
                    },
                    outcome: MicroOutcome {
                        cleared_blind: false,
                        lost_run: true,
                        score_delta: None,
                        money_delta: 0,
                        margin: None,
                    },
                }))
            },
        )
        .expect("logged run");
        assert_eq!(outcome.end, RunEnd::Lose);
        assert!(outcome.steps > 0);

        logger.flush().expect("flush");
        drop(logger);

        let lines: Vec<String> = fs::read_to_string(&path)
            .expect("read log")
            .lines()
            .map(str::to_string)
            .collect();
        assert!(!lines.is_empty());
        let records: Vec<serde_json::Value> = lines
            .iter()
            .map(|line| serde_json::from_str(line).expect("valid JSONL"))
            .collect();
        assert!(
            records
                .iter()
                .all(|record| record["schema_version"]
                    == crate::engine::macros::data::SCHEMA_VERSION)
        );
        assert!(
            records
                .iter()
                .all(|record| record["next_observation"].is_object()),
            "every executed step must carry a next observation"
        );

        assert!(
            records.iter().all(|record| record["exploratory"] == false),
            "policy and Micro records must not be labeled exploratory"
        );
        assert!(
            records.iter().all(|record| record.get("search").is_none()),
            "plain heuristic runs must not carry search targets"
        );

        let shop = records
            .iter()
            .find(|record| record["stage"] == "shop")
            .expect("shop record");
        assert_eq!(shop["chosen_action"], "LeaveShop");
        assert!(shop["chosen_action_index"].is_u64());
        assert_eq!(shop["next_observation"]["stage"], "pre_blind");

        let blind = records
            .iter()
            .find(|record| record["stage"] == "blind")
            .expect("blind record");
        assert_eq!(blind["micro"]["action"], "play");
        assert_eq!(blind["micro"]["p_clear"], 0.5);
        assert_eq!(blind["next_observation"]["stage"], "end");

        let terminal = records.last().expect("terminal record");
        assert_eq!(terminal["done"], true);
        assert_eq!(terminal["win"], false);
        assert_eq!(terminal["reward"], -1.0);
        assert_eq!(terminal["final_ante"], 1);
        assert_eq!(terminal["end_reason"], "lose");
        assert_eq!(terminal["ante_cap"], 1);
        assert!(
            terminal.get("won_game").is_none(),
            "a cap-1 run cannot establish the real game win"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn cleared_blind_feedback_reaches_the_next_shop_observation() {
        let path = temp_log_path();
        let mut logger = TransitionLogger::create(&path).expect("create log");
        let mut game = new_run(0x5EED, 1);
        // Start in the shop so the simple policy leaves it immediately.
        game.stage = Stage::Shop();
        let mut blind_count = 0usize;

        play_run_logged(
            &mut game,
            &RunConfig::new(1),
            &Macro::default(),
            Exploration::disabled(),
            Some(RunLogging {
                logger: &mut logger,
                run_id: "micro-context".to_string(),
                seed: 0x5EED,
            }),
            |game, _intent| {
                blind_count += 1;
                let config = MicroConfigSummary {
                    worlds: 1,
                    risk_epsilon: 0.0,
                    recursive_depth: 0,
                    search_budget_ms: None,
                    fast_scoring: true,
                };
                if blind_count == 1 {
                    game.stage = Stage::PostBlind();
                    Ok(Some(MicroSummary {
                        action: "play".to_string(),
                        intent: None,
                        predicted: Some(50.0),
                        p_clear: Some(1.0),
                        expected_cash: Some(3.0),
                        config,
                        outcome: MicroOutcome {
                            cleared_blind: true,
                            lost_run: false,
                            score_delta: None,
                            money_delta: 0,
                            margin: Some(10.0),
                        },
                    }))
                } else {
                    game.stage = Stage::End(End::Lose);
                    Ok(Some(MicroSummary {
                        action: "play".to_string(),
                        intent: None,
                        predicted: None,
                        p_clear: Some(0.0),
                        expected_cash: Some(0.0),
                        config,
                        outcome: MicroOutcome {
                            cleared_blind: false,
                            lost_run: true,
                            score_delta: None,
                            money_delta: 0,
                            margin: None,
                        },
                    }))
                }
            },
        )
        .expect("logged run");

        logger.flush().expect("flush");
        drop(logger);

        let records = logged_records(&path);
        let blind = records
            .iter()
            .find(|record| record["stage"] == "blind")
            .expect("first blind record");
        assert!(
            blind["observation"]["micro_context"]["current_blind"].is_null(),
            "the first blind has no prior estimate to show"
        );
        assert!(
            blind["observation"]["micro_context"]["last_blind"].is_null(),
            "blind stages never mix in the previous blind"
        );

        let next = &blind["next_observation"];
        assert_eq!(next["stage"], "post_blind");
        let last = &next["micro_context"]["last_blind"];
        assert_eq!(last["cleared"], true);
        assert_eq!(last["p_clear"], 1.0);
        assert_eq!(last["expected_cash"], 3.0);
        assert_eq!(last["margin"], 10.0);
        assert_eq!(last["ante"], 1);
        assert_eq!(last["blind"], "small");
        assert!(next["micro_context"]["current_blind"].is_null());

        let shop = records
            .iter()
            .find(|record| {
                record["stage"] == "shop"
                    && record["observation"]["micro_context"]["last_blind"]["cleared"] == true
            })
            .expect("a shop after the clear sees the feedback");
        assert_eq!(
            shop["observation"]["micro_context"]["last_blind"]["margin"],
            10.0
        );
        assert!(shop["observation"]["micro_context"]["current_blind"].is_null());

        fs::remove_file(path).ok();
    }

    #[test]
    fn searched_run_logs_search_targets_for_every_legal_action() {
        use std::collections::HashSet;

        let path = temp_log_path();
        let mut logger = TransitionLogger::create(&path).expect("create log");
        let mut game = exploration_shop_game(0x5EED);
        let micro = tiny_micro();
        let macros = Macro::default();
        let search = MacroSearch::new(&micro, &macros, tiny_search(1));

        let outcome = play_run_searched(
            &mut game,
            &RunConfig::new(1),
            &macros,
            Exploration::disabled(),
            Some(RunLogging {
                logger: &mut logger,
                run_id: "search-run".to_string(),
                seed: 0x5EED,
            }),
            &search,
            |game, _intent| {
                game.stage = Stage::End(End::Lose);
                Ok(None)
            },
        )
        .expect("searched run");
        assert_eq!(outcome.end, RunEnd::Lose);

        logger.flush().expect("flush");
        drop(logger);

        let records = logged_records(&path);
        assert!(
            records.iter().all(|record| record["schema_version"] == 5),
            "searched records are v5"
        );
        let shop = records
            .iter()
            .find(|record| record["stage"] == "shop" && !record["chosen_action"].is_null())
            .expect("search-owned shop record");
        assert_eq!(shop["search"]["chosen_by_search"], true);
        assert_eq!(shop["exploratory"], false);
        assert_eq!(
            shop["search"]["chosen"], shop["chosen_action"],
            "search's recommendation is the executed policy action"
        );

        let legal = shop["legal_actions"]
            .as_array()
            .expect("legal actions")
            .iter()
            .map(|action| action["key"].as_str().expect("key").to_string())
            .collect::<HashSet<_>>();
        let stats = shop["search"]["stats"].as_array().expect("search stats");
        let stat_keys = stats
            .iter()
            .map(|stat| stat["key"].as_str().expect("stat key").to_string())
            .collect::<HashSet<_>>();
        assert_eq!(
            stat_keys, legal,
            "max_actions covers every legal shop action at this state"
        );
        assert_eq!(shop["search"]["legal_action_count"], legal.len());
        assert_eq!(shop["search"]["evaluated_action_count"], stats.len());
        for stat in stats {
            assert!(stat["trials"].as_u64().is_some());
            assert!(stat["wins"].as_u64().is_some());
            assert!(stat["win_rate"].as_f64().is_some());
            assert!(stat["win_lower_bound"].as_f64().is_some());
            assert!(stat["mean_final_ante"].as_f64().is_some());
            assert!(stat["mean_final_ante_on_win"].as_f64().is_some());
            assert!(stat["game_wins"].as_u64().is_some());
            assert!(stat["game_win_rate"].as_f64().is_some());
            assert!(stat["game_win_lower_bound"].as_f64().is_some());
            assert!(stat["mean_final_ante_on_game_win"].as_f64().is_some());
            assert!(stat["final_antes"].is_array());
            assert!(stat["legal_index"].as_u64().is_some());
        }
        assert_eq!(
            shop["search"]["ante_cap"], 1,
            "the searched run used a cap of 1"
        );
        assert_eq!(shop["search"]["config"]["game_win_ante"], 8);
        let blind = records
            .iter()
            .find(|record| record["stage"] == "blind")
            .expect("blind record");
        assert!(
            blind.get("search").is_none(),
            "Micro blind steps never carry a macro search target"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn exploration_override_keeps_search_stats_but_flags_them_as_not_chosen() {
        let path = temp_log_path();
        let mut logger = TransitionLogger::create(&path).expect("create log");
        let mut game = exploration_shop_game(0x5EED);
        let micro = tiny_micro();
        let macros = Macro::default();
        let search = MacroSearch::new(&micro, &macros, tiny_search(1));

        play_run_searched(
            &mut game,
            &RunConfig::new(1),
            &macros,
            Exploration::new(1.0, 0x5EED, "override-run"),
            Some(RunLogging {
                logger: &mut logger,
                run_id: "override-run".to_string(),
                seed: 0x5EED,
            }),
            &search,
            |game, _intent| {
                game.stage = Stage::End(End::Lose);
                Ok(None)
            },
        )
        .expect("exploratory searched run");

        logger.flush().expect("flush");
        drop(logger);

        let records = logged_records(&path);
        let macro_record = records
            .iter()
            .find(|record| record["exploratory"] == true && !record["chosen_action"].is_null())
            .expect("exploratory macro record");
        let search = macro_record
            .get("search")
            .expect("exploration still logs a search target when logging");
        assert_eq!(search["chosen_by_search"], false);
        assert!(
            search["stats"]
                .as_array()
                .is_some_and(|stats| !stats.is_empty())
        );
        assert_eq!(search["config"]["rollouts_per_action"], 1);

        fs::remove_file(path).ok();
    }

    #[test]
    fn exploration_is_reproducible_across_logged_runs() {
        let mut sequences: Vec<Vec<String>> = Vec::new();
        for _ in 0..2 {
            let path = temp_log_path();
            let mut logger = TransitionLogger::create(&path).expect("create log");
            let mut game = exploration_shop_game(0x5EED);
            let outcome = play_run_logged(
                &mut game,
                &RunConfig::new(1),
                &Macro::default(),
                Exploration::new(1.0, 0x5EED, "explore-run"),
                Some(RunLogging {
                    logger: &mut logger,
                    run_id: "explore-run".to_string(),
                    seed: 0x5EED,
                }),
                |game, _intent| {
                    game.stage = Stage::End(End::Lose);
                    Ok(None)
                },
            )
            .expect("logged run");
            assert_eq!(outcome.end, RunEnd::Lose);

            logger.flush().expect("flush");
            drop(logger);

            let records = logged_records(&path);
            assert!(!records.is_empty());
            for record in &records {
                // Synthetic harness terminations execute no action; every
                // real transition must carry its post-action state.
                if !record["chosen_action"].is_null() {
                    assert!(
                        record["next_observation"].is_object(),
                        "missing next observation: {record}"
                    );
                }
            }
            sequences.push(
                records
                    .iter()
                    .map(|record| record["chosen_action"].to_string())
                    .collect(),
            );
            fs::remove_file(path).ok();
        }

        assert_eq!(sequences[0], sequences[1]);
        assert!(
            sequences[0]
                .iter()
                .any(|action| action.contains("SellJoker")
                    || action.contains("Reroll")
                    || action.contains("BuyJoker")),
            "expected exploration to reach a shop action, got {:?}",
            sequences[0]
        );
    }

    #[test]
    fn sampled_macro_actions_are_labeled_exploratory() {
        let path = temp_log_path();
        let mut logger = TransitionLogger::create(&path).expect("create log");
        let mut game = exploration_shop_game(0x5EED);
        play_run_logged(
            &mut game,
            &RunConfig::new(1),
            &Macro::default(),
            Exploration::new(1.0, 0x5EED, "explore-run"),
            Some(RunLogging {
                logger: &mut logger,
                run_id: "explore-run".to_string(),
                seed: 0x5EED,
            }),
            |game, _intent| {
                game.stage = Stage::End(End::Lose);
                Ok(None)
            },
        )
        .expect("logged run");
        logger.flush().expect("flush");
        drop(logger);

        let records = logged_records(&path);
        let blind = records
            .iter()
            .find(|record| record["stage"] == "blind")
            .expect("blind record");
        assert_eq!(blind["exploratory"], false);

        let macro_records: Vec<_> = records
            .iter()
            .filter(|record| record["stage"] != "blind" && !record["chosen_action"].is_null())
            .collect();
        assert!(!macro_records.is_empty(), "expected sampled macro steps");
        assert!(
            macro_records
                .iter()
                .all(|record| record["exploratory"] == true),
            "every epsilon=1.0 macro action came from the sampler"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn disabled_exploration_preserves_the_policy_run() {
        let mut plain_game = exploration_shop_game(0xCAFE);
        let mut logged_game = exploration_shop_game(0xCAFE);
        let plain = play_run(
            &mut plain_game,
            &RunConfig::new(1),
            &Macro::default(),
            |game, _intent| {
                game.stage = Stage::End(End::Lose);
                Ok(())
            },
        )
        .expect("plain run");
        let logged = play_run_logged(
            &mut logged_game,
            &RunConfig::new(1),
            &Macro::default(),
            Exploration::disabled(),
            None,
            |game, _intent| {
                game.stage = Stage::End(End::Lose);
                Ok(None)
            },
        )
        .expect("logged run");

        assert_eq!(plain.end, logged.end);
        assert_eq!(plain.final_ante, logged.final_ante);
        assert_eq!(plain.money, logged.money);
        assert_eq!(plain.shops, logged.shops);
        assert_eq!(plain.steps, logged.steps);
        assert_eq!(plain.macro_counts, logged.macro_counts);
        assert_eq!(plain_game.stage, logged_game.stage);
    }

    fn blind_setup_game(joker: Jokers) -> Game {
        let mut game = Game::new(GameConfig::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.available = Available::from_cards(vec![
            (Card::new(Value::Two, Suit::Club), false),
            (Card::new(Value::King, Suit::Heart), false),
        ]);
        game.deck = Deck::new();
        game.jokers = vec![joker];
        game.effect_registry
            .register_jokers(game.jokers.clone(), &game.clone());
        game.plays = 4;
        game.discards_remaining = game.discards_per_round();
        game
    }

    #[test]
    fn macro_intent_reaches_the_run_loop_and_round_trips() {
        let micro = tiny_micro();
        for (joker, expected_intent, expected_action, expected_plan) in [
            (
                Jokers::Dna(Dna::default()),
                BlindIntent::Setup {
                    play_count: 1,
                    discard_count: 0,
                },
                "play",
                "play:1",
            ),
            (
                Jokers::TradingCard(TradingCard::default()),
                BlindIntent::Setup {
                    play_count: 0,
                    discard_count: 1,
                },
                "discard",
                "discard:1",
            ),
        ] {
            let path = temp_log_path();
            let mut logger = TransitionLogger::create(&path).expect("create log");
            let mut game = blind_setup_game(joker);
            let mut seen_intents = Vec::new();
            let mut seen_plans = Vec::new();

            play_run_logged(
                &mut game,
                &RunConfig::new(1),
                &Macro::default(),
                Exploration::disabled(),
                Some(RunLogging {
                    logger: &mut logger,
                    run_id: "intent-run".to_string(),
                    seed: 1,
                }),
                |state, intent| {
                    seen_intents.push(intent);
                    let plan = match intent {
                        Some(intent) => micro.decide_with_intent(state, intent),
                        None => micro.decide(state),
                    };
                    seen_plans.push(match &plan.action {
                        MicroAction::Play => format!("play:{}", plan.play_count),
                        MicroAction::Discard(indices) => format!("discard:{}", indices.len()),
                    });
                    let action = match &plan.action {
                        MicroAction::Play => "play",
                        MicroAction::Discard(_) => "discard",
                    }
                    .to_string();

                    let applied = apply_micro_plan(state, &plan)
                        .map_err(|error| error.message().to_string())?;
                    *state = applied.game;
                    state.stage = Stage::End(End::Lose);
                    Ok(Some(MicroSummary {
                        action,
                        intent,
                        predicted: None,
                        p_clear: Some(1.0),
                        expected_cash: Some(0.0),
                        config: MicroConfigSummary {
                            worlds: 1,
                            risk_epsilon: 0.0,
                            recursive_depth: 0,
                            search_budget_ms: None,
                            fast_scoring: true,
                        },
                        outcome: MicroOutcome {
                            cleared_blind: false,
                            lost_run: true,
                            score_delta: None,
                            money_delta: 0,
                            margin: None,
                        },
                    }))
                },
            )
            .expect("logged run");

            logger.flush().expect("flush");
            drop(logger);

            assert_eq!(
                seen_intents[0],
                Some(expected_intent),
                "the run loop must pass Macro's intent before the blind step"
            );
            assert_eq!(
                seen_plans[0], expected_plan,
                "Micro must apply the Setup shape the intent requests"
            );

            let records = logged_records(&path);
            let blind = records
                .iter()
                .find(|record| record["stage"] == "blind")
                .expect("blind record");
            assert_eq!(blind["micro"]["action"], expected_action);
            assert_eq!(
                blind["micro"]["intent"],
                serde_json::to_value(expected_intent).expect("intent JSON"),
                "the optional intent must round-trip inside the micro mapping"
            );

            fs::remove_file(path).ok();
        }
    }

    #[test]
    fn blind_consumable_runs_before_micro_and_keeps_the_next_step() {
        let path = temp_log_path();
        let mut logger = TransitionLogger::create(&path).expect("create log");
        let mut game = blind_setup_game(Jokers::TheJoker(TheJoker::default()));
        game.consumables = vec![Consumable::Tarot(Tarot::Star)];
        let mut micro_calls = 0usize;

        let outcome = play_run_logged(
            &mut game,
            &RunConfig::new(1),
            &Macro::default(),
            Exploration::disabled(),
            Some(RunLogging {
                logger: &mut logger,
                run_id: "blind-consumable-run".to_string(),
                seed: 1,
            }),
            |state, _intent| {
                micro_calls += 1;
                state.stage = Stage::End(End::Lose);
                Ok(None)
            },
        )
        .expect("logged run");

        assert_eq!(outcome.end, RunEnd::Lose);
        assert_eq!(
            micro_calls, 1,
            "the consumable step must not call the Micro callback"
        );
        assert_eq!(outcome.macro_counts.use_consumable, 1);
        assert_eq!(outcome.macro_counts.select_blind, 0);

        logger.flush().expect("flush");
        drop(logger);

        let records = logged_records(&path);
        let first = &records[0];
        assert_eq!(first["stage"], "blind");
        assert_eq!(first["chosen_action"]["UseConsumable"]["index"], 0);
        assert_eq!(first["exploratory"], false);
        assert!(
            first["micro"].is_null(),
            "a macro consumable step has no Micro summary"
        );
        assert!(
            first.get("search").is_none(),
            "a macro consumable step has no search target"
        );
        assert_eq!(first["next_observation"]["stage"], "blind");

        // The chosen index must address one of the logged blind consumables.
        let legal = first["legal_actions"].as_array().expect("legal actions");
        assert!(!legal.is_empty());
        assert!(legal.iter().all(|action| {
            action["action"]
                .get("UseConsumable")
                .is_some_and(|value| value.get("index").is_some())
        }));
        let chosen_index = first["chosen_action_index"].as_u64().expect("chosen index") as usize;
        assert_eq!(
            legal[chosen_index]["action"]["UseConsumable"]["index"], 0,
            "chosen_action_index resolves to the executed consumable"
        );

        // The next blind record is Micro's, and it still reaches a terminal.
        let second = &records[1];
        assert_eq!(second["stage"], "blind");
        assert!(second["chosen_action"].is_null());
        assert!(second["micro"].is_null());
        assert_eq!(second["next_observation"]["stage"], "end");

        fs::remove_file(path).ok();
    }

    #[test]
    fn buys_a_joker_and_leaves_the_shop() {
        let mut game = shop_game(20);
        game.shop.jokers.push(joker_offer(4));

        let action = shop_action(&game).expect("affordable joker");
        assert_eq!(action, MacroAction::BuyJoker(0));
        action.execute_sim(&mut game).expect("buy joker");

        assert_eq!(game.money, 16);
        assert_eq!(game.jokers.len(), 1);
        // Nothing left worth buying: the policy leaves.
        assert_eq!(shop_action(&game), None);
        MacroAction::LeaveShop
            .execute_sim(&mut game)
            .expect("leave shop");
        assert!(matches!(game.stage, Stage::PreBlind()));
    }

    #[test]
    fn respects_the_interest_floor_and_free_slots() {
        // $4 purchase from $7 would leave $3, below the $5 boundary.
        let mut game = shop_game(7);
        game.shop.jokers.push(joker_offer(4));
        assert_eq!(shop_action(&game), None);

        // A free joker is always acceptable.
        game.shop.jokers.push(ShopOffer::with_cost(
            Jokers::TheJoker(TheJoker::default()),
            0,
            true,
        ));
        assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(1)));

        // With no free slot, even a free joker is ignored.
        let mut full = shop_game(20);
        full.jokers = (0..full.joker_slots())
            .map(|_| Jokers::TheJoker(TheJoker::default()))
            .collect();
        full.shop.jokers.push(joker_offer(0));
        assert_eq!(shop_action(&full), None);
    }

    #[test]
    fn picks_a_qualifying_joker() {
        let mut game = shop_game(20);
        game.shop.jokers.push(joker_offer(8));
        game.shop.jokers.push(joker_offer(3));
        game.shop.jokers.push(joker_offer(5));
        // The policy scores the Joker, not the listed price; equal Jokers tie
        // on the last shelf slot.
        assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(2)));
    }
}
