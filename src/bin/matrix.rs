//! Differential fidelity matrix against a live (vanilla) Balatro client.
//!
//! It creates a high-ante base save so no test hand can accidentally clear the
//! blind, then for each scenario reloads the base, adds controlled cards and
//! jokers, predicts the play with `calc_score_pure`, executes it, and compares.
//!
//! Run: `cargo run --bin matrix` (the game must be running with balatrobot).
//! Optional: `--filter substring` and `--limit N`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::time::Duration;

use balatro_rs::{
    available::Available,
    card::{Card, Enhancement, Suit, Value, card_display},
    consumable::Consumable,
    game::{Game, LiveAction, ScoreEvaluation},
    hand::SelectHand,
    joker::{JokerEffects, Jokers, SelectorValue},
    pack::{PackCategory, PackContent, PackSize},
    rank::HandRank,
    stage::{Blind, Stage},
    tag::{Tag, TagInstance},
};
use balatro_types::{BossBlind, Rarity};
use jimbo::{
    balatrobot::{BalatroBot, DEFAULT_HOST, DEFAULT_PORT},
    config::Config,
    engine::{
        macros::{MacroAction, consumable_target_range, shop_action},
        micro::{Action as MicroAction, Micro},
        score_delta_in_range, score_delta_matches,
    },
};
use serde_json::{Value as JsonValue, json};
use strum::IntoEnumIterator;
use tokio::time::sleep;

const BASE_SAVE: &str = "C:/users/steamuser/AppData/Roaming/Balatro/jimbo_matrix_base.save";
/// Blind-select base used by boss scenarios; `force_blind` requires this state.
const BASE_SELECT_SAVE: &str =
    "C:/users/steamuser/AppData/Roaming/Balatro/jimbo_matrix_base_select.save";
/// Scratch save used to rebuild blind-select panes after changing ante/boss.
const BOSS_SELECT_SAVE: &str =
    "C:/users/steamuser/AppData/Roaming/Balatro/jimbo_matrix_boss_select.save";
const REPORT_PATH: &str = "docs/fidelity-matrix.md";

type MatrixResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Clone, Copy)]
struct CardSpec {
    key: &'static str,
    enhancement: &'static str,
    edition: Option<&'static str>,
    seal: Option<&'static str>,
}

const fn c(key: &'static str, enhancement: &'static str) -> CardSpec {
    CardSpec {
        key,
        enhancement,
        edition: None,
        seal: None,
    }
}

const fn ce(key: &'static str, enhancement: &'static str, edition: &'static str) -> CardSpec {
    CardSpec {
        key,
        enhancement,
        edition: Some(edition),
        seal: None,
    }
}

const fn cs(key: &'static str, enhancement: &'static str, seal: &'static str) -> CardSpec {
    CardSpec {
        key,
        enhancement,
        edition: None,
        seal: Some(seal),
    }
}

#[derive(Clone, Copy)]
struct JokerSpec {
    key: &'static str,
    edition: Option<&'static str>,
}

const fn j(key: &'static str) -> JokerSpec {
    JokerSpec { key, edition: None }
}

const fn je(key: &'static str, edition: &'static str) -> JokerSpec {
    JokerSpec {
        key,
        edition: Some(edition),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Suite {
    Score,
    Exotic,
    Planner,
    Boss,
    Macro,
}

/// Boss rows normally force one blind. The Pillar ante-walk is the exception:
/// it starts at Small and clears through Big to reach the boss.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum ScenarioRunner {
    #[default]
    Boss,
    PillarAnte,
    /// Live-only tag/shop invariant route: skip Small and Big, beat the Boss,
    /// cash out, and assert tag-driven shop properties.
    TagShop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct InvariantFlags {
    joker_rarities: bool,
    consumable_types: bool,
    stone_count: bool,
    seal_count: bool,
    /// Randomly created jokers can carry passives that change hand size,
    /// discards, or deal extra cards; skip those downstream fields.
    allow_random_side_effects: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffPolicy {
    /// Compare every deterministic field, including joker/card identities.
    Exact,
    /// Compare counts/types and stable fields; ignore random generated card
    /// and joker identities. Only the flagged invariants are compared.
    Invariants(InvariantFlags),
    /// Compare economy/joker/card state, but ignore the client's PostBlind
    /// display of score/plays/discards/blind (the simulator resets the round
    /// immediately on clear).
    Economy,
    /// Compare only the boss state a forced boss blind establishes.
    Boss,
    /// Like `Boss`, but after a live action. The client gamestate does not
    /// expose `boss_triggered_this_hand`, so that field is skipped.
    BossAction,
    /// Run-level (macro) state: stage, economy, blind progression, banked and
    /// pending tags, reroll price, and inventory/shelf counts. Shop identities
    /// are RNG-dependent and handled separately by `run_macro`.
    Macro,
}

/// A live action in a multi-step scenario.
enum Step {
    PlayAdded(Vec<usize>),
    DiscardAdded(Vec<usize>),
    DiscardFirst,
    /// Add cards matching the joker's live selector.
    AddSelectorCards {
        key: &'static str,
        count: usize,
    },
    /// Discard up to `count` cards matching the joker's live selector.
    DiscardSelectorCards {
        key: &'static str,
        count: usize,
    },
    /// Set chips to target-1, reset money/hands/discards, and play the first
    /// card to clear the current blind.
    ClearBlind,
    /// Play cards by their absolute index in the live hand.
    PlayIndices(Vec<usize>),
    /// Play the given indices plus the live Cerulean Bell forced card. An
    /// empty list means the forced card and one other card.
    PlayForcedPlus(Vec<usize>),
    /// Play the first live face card (J/Q/K). The boss hands are dealt from a
    /// fresh shuffle, so face-card positions cannot be hard-coded.
    PlayFirstFace,
    /// Play the first live hidden card, exercising reveal-on-play.
    PlayFirstHidden,
    /// Discard the first live face card (J/Q/K).
    DiscardFirstFace,
    /// Set money before the next step, so a repeated money effect (The Ox)
    /// can be observed more than once.
    SetMoney(i64),
    /// Mirror the live hand, draw pile, and discard pile into the simulator.
    /// Only needed where the client's RNG stream differs (The Hook's random
    /// hook discard), so a later play can address the same live cards.
    MirrorLiveCards,
    /// Sell the joker at an absolute index in the live joker area.
    SellJoker(usize),
    CashOut,
    NextRound,
    SelectBlind,
    /// Run the live micro planner, apply its plan, and validate the prediction.
    Micro,
    /// Apply the same run-level action to both sides.
    Macro(MacroAction),
    /// Run the minimal shop policy on each side until it returns `None`, then
    /// leave the shop. Shelves are RNG-dependent, so each side chooses from
    /// its own shelf; the economy state after the purchases is distributional.
    ShopPolicy,
    /// Buy the first pack each side can afford. Both sides must have an
    /// affordable pack, otherwise the scenario reports `SKIP`.
    BuyFirstAffordablePack,
    /// Buy the first affordable, unowned voucher on each side. Vouchers whose
    /// effects would move a deterministic macro field (ante, reroll price) are
    /// skipped so the row cannot fail for a distributional shelf roll.
    BuyFirstVoucher,
    /// Buy the first affordable consumable on each side (slots permitting).
    BuyFirstConsumable,
    /// Buy the first affordable playing card on each side.
    BuyFirstPlayingCard,
    /// Sell the first non-eternal joker on each side.
    SellFirstJoker,
    /// Sell the first owned consumable on each side.
    SellFirstConsumable,
    /// Use the first owned consumable whose targets fit the live hand.
    UseFirstConsumable,
    /// Pick the first open-pack card that needs targets, using valid hand
    /// indices. The client only exposes a hand target in SELECTING_HAND, so a
    /// shop-opened pack reports `SKIP` unless such a card exists.
    PickTargetPackCard,
    /// Deterministic setup: add the named joker to both sides.
    AddJoker(&'static str),
    /// Deterministic setup: add the named consumable to both sides.
    AddConsumable(&'static str),
    /// Pick the first pack card that needs no targets on each side (or skip
    /// when no such card exists), then leave the pack if a Mega pick remains.
    PickFirstPack,
    /// Skip the open pack on both sides.
    SkipPack,
    Wait(u64),
    Refresh,
}

struct Scenario {
    name: String,
    jokers: Vec<JokerSpec>,
    cards: Vec<CardSpec>,
    play: Vec<usize>,
    hands: usize,
    suite: Suite,
    steps: Vec<Step>,
    initial_money: Option<i64>,
    initial_discards: Option<usize>,
    initial_chips: Option<f64>,
    diff: DiffPolicy,
    /// Set for `Suite::Boss` scenarios: the boss forced on the live client.
    boss: Option<BossBlind>,
    /// Which boss runner executes this row.
    runner: ScenarioRunner,
    /// Save the macro runner loads before the scenario starts.
    base_save: &'static str,
}

impl Scenario {
    fn new(
        name: impl Into<String>,
        jokers: &[JokerSpec],
        cards: &[CardSpec],
        play: &[usize],
        hands: usize,
    ) -> Self {
        Self {
            name: name.into(),
            jokers: jokers.to_vec(),
            cards: cards.to_vec(),
            play: play.to_vec(),
            hands,
            suite: Suite::Score,
            steps: Vec::new(),
            initial_money: None,
            initial_discards: None,
            initial_chips: None,
            diff: DiffPolicy::Exact,
            boss: None,
            runner: ScenarioRunner::Boss,
            base_save: BASE_SAVE,
        }
    }

    fn exotic(
        name: impl Into<String>,
        jokers: &[JokerSpec],
        cards: &[CardSpec],
        steps: Vec<Step>,
    ) -> Self {
        Self {
            name: name.into(),
            jokers: jokers.to_vec(),
            cards: cards.to_vec(),
            play: Vec::new(),
            hands: 4,
            suite: Suite::Exotic,
            steps,
            initial_money: None,
            initial_discards: None,
            initial_chips: None,
            diff: DiffPolicy::Exact,
            boss: None,
            runner: ScenarioRunner::Boss,
            base_save: BASE_SAVE,
        }
    }

    fn planner(name: impl Into<String>, jokers: &[JokerSpec], cards: &[CardSpec]) -> Self {
        Self {
            name: name.into(),
            jokers: jokers.to_vec(),
            cards: cards.to_vec(),
            play: Vec::new(),
            hands: 4,
            suite: Suite::Planner,
            steps: vec![Step::Micro],
            initial_money: None,
            initial_discards: None,
            initial_chips: None,
            diff: DiffPolicy::Exact,
            boss: None,
            runner: ScenarioRunner::Boss,
            base_save: BASE_SAVE,
        }
    }

    fn with_chips(mut self, chips: f64) -> Self {
        self.initial_chips = Some(chips);
        self
    }

    fn boss(boss: BossBlind) -> Self {
        Self {
            name: format!("boss:{}", boss.id()),
            jokers: Vec::new(),
            cards: Vec::new(),
            play: Vec::new(),
            hands: 4,
            suite: Suite::Boss,
            steps: Vec::new(),
            initial_money: None,
            initial_discards: None,
            initial_chips: None,
            diff: DiffPolicy::Boss,
            boss: Some(boss),
            runner: ScenarioRunner::Boss,
            base_save: BASE_SAVE,
        }
    }

    /// A boss scenario that also plays a hand after forcing the boss.
    fn boss_steps(boss: BossBlind, name: &str, steps: Vec<Step>) -> Self {
        let mut scenario = Self::boss(boss);
        scenario.name = name.to_string();
        scenario.steps = steps;
        scenario
    }

    /// A live-only ante progression scenario. This cannot be replayed by the
    /// differential simulator, so `run_pillar` asserts the observed client
    /// state directly instead of comparing against a simulated run.
    fn pillar(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            jokers: Vec::new(),
            cards: Vec::new(),
            play: Vec::new(),
            hands: 4,
            suite: Suite::Boss,
            steps: Vec::new(),
            initial_money: None,
            initial_discards: None,
            initial_chips: None,
            diff: DiffPolicy::Exact,
            boss: Some(BossBlind::Pillar),
            runner: ScenarioRunner::PillarAnte,
            base_save: BASE_SAVE,
        }
    }

    /// A run-level differential scenario. The default base is the
    /// SELECTING_HAND save; blind-select rows override it with
    /// [`BASE_SELECT_SAVE`].
    fn macro_suite(name: impl Into<String>, steps: Vec<Step>) -> Self {
        Self {
            name: name.into(),
            jokers: Vec::new(),
            cards: Vec::new(),
            play: Vec::new(),
            hands: 4,
            suite: Suite::Macro,
            steps,
            initial_money: None,
            initial_discards: None,
            initial_chips: None,
            diff: DiffPolicy::Macro,
            boss: None,
            runner: ScenarioRunner::Boss,
            base_save: BASE_SAVE,
        }
    }

    fn with_base(mut self, save: &'static str) -> Self {
        self.base_save = save;
        self
    }

    /// A live-only tag/shop invariant row. It starts a fresh seeded run,
    /// skips Small and Big, beats the Boss, and inspects the shop generated by
    /// cash-out. Item identity is never asserted.
    fn tag_shop(name: impl Into<String>) -> Self {
        let mut scenario = Self::macro_suite(name, Vec::new());
        scenario.runner = ScenarioRunner::TagShop;
        scenario.diff = DiffPolicy::Macro;
        scenario
    }

    fn with_initial(mut self, money: Option<i64>, discards: Option<usize>) -> Self {
        self.initial_money = money;
        self.initial_discards = discards;
        self
    }

    fn with_jokers(mut self, jokers: &[JokerSpec]) -> Self {
        self.jokers = jokers.to_vec();
        self
    }

    fn with_diff(mut self, diff: DiffPolicy) -> Self {
        self.diff = diff;
        self
    }
}

#[derive(Default)]
struct Row {
    name: String,
    status: String,
    prediction: Option<(f64, f64, f64, f64, usize)>,
    actual_score: f64,
    actual_money: i64,
    detail: String,
    /// Boss name for `Suite::Boss` rows.
    boss: Option<String>,
    /// Required score the forced boss reported.
    target: Option<f64>,
}

// --- card sets ---------------------------------------------------------

const TOOLBOX: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_J", "BONUS"),
    c("H_T", "BONUS"),
];
const PAIR: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_9", "BONUS"),
    c("S_7", "BONUS"),
    c("H_4", "BONUS"),
];
const TWO_PAIR: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_Q", "BONUS"),
    c("H_9", "BONUS"),
];
const TRIPS: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_9", "BONUS"),
    c("H_7", "BONUS"),
];
const TRIPS_FACE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_Q", "BONUS"),
    c("H_J", "BONUS"),
];
const STRAIGHT: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_J", "BONUS"),
    c("H_T", "BONUS"),
];
const FLUSH: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("H_9", "BONUS"),
];
const FULL_HOUSE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_Q", "BONUS"),
    c("H_Q", "BONUS"),
];
const QUADS: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_K", "BONUS"),
];
const STRAIGHT_FLUSH: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("H_T", "BONUS"),
];
const FLUSH_FIVE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
];
const BARON_RED_KINGS: [CardSpec; 5] = [
    cs("H_K", "BONUS", "RED"),
    cs("H_K", "BONUS", "RED"),
    cs("H_K", "BONUS", "RED"),
    cs("H_K", "BONUS", "RED"),
    cs("H_K", "BONUS", "RED"),
];
const FLUSH_HOUSE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_Q", "BONUS"),
];
const LOW: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_3", "BONUS"),
    c("C_5", "BONUS"),
    c("S_8", "BONUS"),
    c("H_A", "BONUS"),
];
const HEARTS: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("H_9", "BONUS"),
];
const DIAMONDS: [CardSpec; 5] = [
    c("D_A", "BONUS"),
    c("D_K", "BONUS"),
    c("D_Q", "BONUS"),
    c("D_J", "BONUS"),
    c("D_9", "BONUS"),
];
const FIB_HEARTS: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_2", "BONUS"),
    c("H_3", "BONUS"),
    c("H_5", "BONUS"),
    c("H_8", "BONUS"),
];
const TWOS: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_2", "BONUS"),
    c("C_2", "BONUS"),
    c("S_2", "BONUS"),
    c("H_3", "BONUS"),
];
const STRAIGHT_LOW: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_3", "BONUS"),
    c("C_4", "BONUS"),
    c("S_5", "BONUS"),
    c("H_6", "BONUS"),
];
const WILD_FLUSH: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("S_9", "WILD"),
];
const STEEL_HELD: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_K", "BONUS"), c("H_K", "STEEL")];
const STEEL_TWO_HELD: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("H_K", "STEEL"),
    c("D_K", "STEEL"),
];
const STONE_TWO_HELD: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("H_K", "STONE"),
    c("D_K", "STONE"),
];
const RAISED_FIST: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_K", "BONUS"), c("H_2", "BONUS")];
const SHOOT_MOON: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_Q", "BONUS"),
];
const GOLD_HELD: [CardSpec; 2] = [c("H_K", "GOLD"), c("H_2", "BONUS")];
const GOLD_TRIPS: [CardSpec; 3] = [c("H_K", "GOLD"), c("D_K", "GOLD"), c("C_K", "GOLD")];
const FACE_HELD: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_Q", "BONUS"), c("C_9", "BONUS")];
const SINGLE_ACE: [CardSpec; 1] = [c("H_A", "BONUS")];
const SINGLE_SIX: [CardSpec; 1] = [c("H_6", "BONUS")];
const FOUR_CARDS: [CardSpec; 4] = [
    c("H_A", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_J", "BONUS"),
];
const FACELESS_CARDS: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_Q", "BONUS"), c("C_J", "BONUS")];
const RAMEN_CARDS: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_3", "BONUS"),
    c("C_4", "BONUS"),
    c("S_5", "BONUS"),
    c("H_6", "BONUS"),
];

fn planner_scenarios() -> Vec<Scenario> {
    vec![
        Scenario::planner(
            "planner:copy_order",
            &[j("j_blueprint"), j("j_mime"), j("j_baron")],
            &[c("S_K", "STEEL"), c("H_K", "BONUS"), c("S_2", "BONUS")],
        ),
        Scenario::planner(
            "planner:baron_duo",
            &[
                j("j_mime"),
                j("j_joker"),
                j("j_blueprint"),
                j("j_baron"),
                j("j_duo"),
            ],
            &[c("H_2", "BONUS"), c("D_2", "BONUS")],
        )
        .with_initial(None, Some(0)),
        Scenario::planner(
            "planner:cash_order",
            &[j("j_blueprint"), j("j_baron"), j("j_mime"), j("j_joker")],
            &[
                c("C_A", "BONUS"),
                c("D_A", "BONUS"),
                c("S_K", "GOLD"),
                c("H_K", "GOLD"),
            ],
        )
        .with_chips(49_990.0)
        .with_diff(DiffPolicy::Economy),
    ]
}

fn macro_scenarios() -> Vec<Scenario> {
    vec![
        // Blind-select rows start from the BLIND_SELECT base; the rest clear
        // the base small blind and then exercise one run-level subsystem.
        Scenario::macro_suite(
            "macro:skip_small",
            vec![Step::Macro(MacroAction::SkipBlind(Blind::Small))],
        )
        .with_base(BASE_SELECT_SAVE),
        Scenario::macro_suite(
            "macro:cashout",
            vec![Step::ClearBlind, Step::Macro(MacroAction::CashOut)],
        ),
        Scenario::macro_suite(
            "macro:shop",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                // The blind reward alone is below the reroll price and below
                // the policy's interest floor; seed both sides with the same
                // spendable money so reroll/buy are actually exercised.
                Step::SetMoney(20),
                Step::Macro(MacroAction::Reroll),
                Step::ShopPolicy,
            ],
        ),
        Scenario::macro_suite(
            "macro:pack",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(12),
                Step::BuyFirstAffordablePack,
                Step::SkipPack,
            ],
        ),
        Scenario::macro_suite(
            "macro:pack_pick",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(12),
                Step::BuyFirstAffordablePack,
                Step::PickFirstPack,
            ],
        ),
        // Cash out, leave the shop, and enter the next blind through the same
        // action the policy uses. This checks the client's on-deck blind and
        // the one-round offset between `LeaveShop` and `SelectBlind`.
        Scenario::macro_suite(
            "macro:continue",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::Macro(MacroAction::LeaveShop),
                Step::Macro(MacroAction::SelectBlind(Blind::Big)),
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
            ],
        ),
        // Deterministic inventory setup, then sell/use. The base save sits in
        // SELECTING_HAND, so The Star is used with a real target (the first
        // hand card); The Hermit has no targets and is sold instead.
        Scenario::macro_suite(
            "macro:sell_use",
            vec![
                Step::AddJoker("j_joker"),
                Step::AddConsumable("c_star"),
                Step::AddConsumable("c_hermit"),
                Step::SellFirstJoker,
                Step::Wait(250),
                Step::UseFirstConsumable,
                Step::SellFirstConsumable,
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
            ],
        ),
        Scenario::macro_suite(
            "macro:buy_voucher",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(30),
                Step::BuyFirstVoucher,
            ],
        ),
        // The sim's shelf roll is independent of the client's, so the row
        // rerolls both sides in lockstep until each has an affordable
        // consumable (or the reroll budget runs out and it reports SKIP).
        Scenario::macro_suite(
            "macro:buy_consumable",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(60),
                Step::BuyFirstConsumable,
            ],
        ),
        // Vanilla shops only stock playing cards once the Magic Trick voucher
        // is owned; without a reliable way to acquire it the row reports SKIP.
        Scenario::macro_suite(
            "macro:buy_playing_card",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(30),
                Step::BuyFirstPlayingCard,
            ],
        ),
        // The client can only target a hand card while SELECTING_HAND; a
        // shop-opened pack has no hand, so this row reports SKIP with that
        // reason instead of claiming parity.
        Scenario::macro_suite(
            "macro:pack_target",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(20),
                Step::BuyFirstAffordablePack,
                Step::PickTargetPackCard,
            ],
        ),
        // Live tag/shop invariants on a seeded ante-1 run.
        Scenario::tag_shop("macro:tag_shop"),
    ]
}

fn boss_scenarios() -> Vec<Scenario> {
    let mut out: Vec<Scenario> = BossBlind::iter().map(Scenario::boss).collect();
    // Start-state only: the Needle must clamp the round to a single play.
    out.push(Scenario::boss_steps(
        BossBlind::Needle,
        "boss:needle:one_play",
        Vec::new(),
    ));
    // Action coverage: the generic suite only compares the forced start
    // state, so play a hand to exercise the Flint rounding and the Psychic
    // full-hand debuff.
    out.push(Scenario::boss_steps(
        BossBlind::Flint,
        "boss:flint:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Psychic,
        "boss:psychic:four_cards",
        vec![Step::PlayIndices(vec![0, 1, 2, 3])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Psychic,
        "boss:psychic:five_cards",
        vec![Step::PlayIndices(vec![0, 1, 2, 3, 4])],
    ));
    // Money-changing bosses: known starting dollars make the deltas
    // meaningful. Tooth can go negative; Ox zeroes dollars.
    out.push(
        Scenario::boss_steps(
            BossBlind::Tooth,
            "boss:tooth:three_cards",
            vec![Step::PlayIndices(vec![0, 1, 2])],
        )
        .with_initial(Some(10), None),
    );
    out.push(
        Scenario::boss_steps(
            BossBlind::Tooth,
            "boss:tooth:debt",
            vec![Step::PlayIndices(vec![0, 1, 2])],
        )
        .with_initial(Some(1), None),
    );
    // The Tooth charges per played card on every hand, not only the first.
    out.push(
        Scenario::boss_steps(
            BossBlind::Tooth,
            "boss:tooth:two_plays",
            vec![Step::PlayIndices(vec![0]), Step::PlayIndices(vec![0])],
        )
        .with_initial(Some(10), None),
    );
    // A fresh run's default most-played hand is High Card, so a one-card
    // play matches The Ox.
    out.push(
        Scenario::boss_steps(
            BossBlind::Ox,
            "boss:ox:high_card",
            vec![Step::PlayIndices(vec![0])],
        )
        .with_initial(Some(10), None),
    );
    // Two matching hands: each play zeroes dollars. Money is restored to $5
    // between plays so the second zeroing is observable.
    out.push(
        Scenario::boss_steps(
            BossBlind::Ox,
            "boss:ox:two_plays",
            vec![
                Step::PlayIndices(vec![0]),
                Step::SetMoney(5),
                Step::PlayIndices(vec![0]),
            ],
        )
        .with_initial(Some(10), None),
    );
    // No cards were played earlier this ante, so the first play scores. The
    // cross-blind case (Small -> Big -> Boss in one ante) is covered by the
    // fork unit test `test_pillar_debuffs_cards_played_in_earlier_blinds_of_the_ante`;
    // the live matrix can only force a boss directly from BLIND_SELECT, so it
    // does not reproduce a live multi-blind ante.
    out.push(Scenario::boss_steps(
        BossBlind::Pillar,
        "boss:pillar:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    // Cerulean Bell forces one card into every play. The client adds it even
    // when the requested indices omit it.
    out.push(Scenario::boss_steps(
        BossBlind::CeruleanBell,
        "boss:cerulean:play_forced",
        vec![Step::PlayForcedPlus(Vec::new())],
    ));
    // Two hands: the client re-picks the forced card after every draw; the
    // loop in `run_boss` mirrors each observed pick before the next play.
    out.push(Scenario::boss_steps(
        BossBlind::CeruleanBell,
        "boss:cerulean:two_plays",
        vec![
            Step::PlayForcedPlus(Vec::new()),
            Step::PlayForcedPlus(Vec::new()),
        ],
    ));
    // The Hook discards two held cards before scoring but must leave the
    // score, money, and discard count matching the client.
    out.push(Scenario::boss_steps(
        BossBlind::Hook,
        "boss:hook:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    // Two hands in a row: still no discard spent. The client's hook discard
    // uses `pseudoseed('hook')`, so the simulator's random pick is
    // distributionally correct but not seed-exact. Mirror only the card zones
    // between plays so the second play addresses the same live cards; score,
    // money, and the discard counter remain the simulator's own.
    out.push(Scenario::boss_steps(
        BossBlind::Hook,
        "boss:hook:two_plays",
        vec![
            Step::PlayIndices(vec![0]),
            Step::MirrorLiveCards,
            Step::PlayIndices(vec![0]),
        ],
    ));
    // The Fish sets `prepped` only after a played hand, so replacements stay
    // face-down but a discard before any hand draws face-up.
    out.push(Scenario::boss_steps(
        BossBlind::Fish,
        "boss:fish:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Fish,
        "boss:fish:discard_first",
        vec![Step::DiscardFirst],
    ));
    // Fish hides every replacement draw after the first played hand. Play a
    // visible card, then play the hidden replacement: it must reveal and the
    // next replacement must hide again.
    out.push(Scenario::boss_steps(
        BossBlind::Fish,
        "boss:fish:two_plays",
        vec![Step::PlayIndices(vec![0]), Step::PlayFirstHidden],
    ));
    // The House hides the opening deal; the first discard makes every
    // replacement draw face-up.
    out.push(Scenario::boss_steps(
        BossBlind::House,
        "boss:house:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::House,
        "boss:house:discard_first",
        vec![Step::DiscardFirst],
    ));
    // Discard one hidden opening card, then play another: the discard ends
    // the hidden opening (its replacement is face-up), while the played
    // hidden original must reveal and its replacement stay face-up.
    out.push(Scenario::boss_steps(
        BossBlind::House,
        "boss:house:discard_then_play",
        vec![Step::DiscardFirst, Step::PlayFirstHidden],
    ));
    // The Mark hides only drawn face cards, including replacements.
    out.push(Scenario::boss_steps(
        BossBlind::Mark,
        "boss:mark:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Mark,
        "boss:mark:discard_first",
        vec![Step::DiscardFirst],
    ));
    // Play a hidden or visible face card, then discard another face card:
    // played/discarded faces reveal and drawn faces hide. Two face cards are
    // added as fixtures because a random deal can contain none.
    let mut mark_faces = Scenario::boss_steps(
        BossBlind::Mark,
        "boss:mark:face_play_discard",
        vec![Step::PlayFirstFace, Step::DiscardFirstFace],
    );
    mark_faces.cards = vec![c("S_K", "BONUS"), c("H_Q", "BONUS")];
    out.push(mark_faces);
    // The Wheel hides each draw independently at 1/7. The client's
    // `pseudoseed('wheel')` stream cannot be reproduced here, so these rows
    // validate score/money but skip the hidden-set diff.
    out.push(Scenario::boss_steps(
        BossBlind::Wheel,
        "boss:wheel:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Wheel,
        "boss:wheel:discard_first",
        vec![Step::DiscardFirst],
    ));
    // Two hands: only score and money are compared because the client's
    // `pseudoseed('wheel')` hide rolls are distributional, not seed-exact.
    out.push(Scenario::boss_steps(
        BossBlind::Wheel,
        "boss:wheel:two_plays",
        vec![Step::PlayIndices(vec![0]), Step::PlayIndices(vec![0])],
    ));
    // Amber Acorn flips the whole Joker lineup face down and shuffles it at
    // blind start. Its `aajk` shuffle is distributionally, not seed,
    // equivalent in the simulator, so this row compares the hidden-id set and
    // score/money; it never compares the Joker order.
    out.push(
        Scenario::boss_steps(
            BossBlind::AmberAcorn,
            "boss:amber:jokers",
            vec![Step::PlayIndices(vec![0])],
        )
        // One Joker keeps the live score independent of Amber's random lineup
        // order. Multi-Joker permutation scoring is covered by unit tests.
        .with_jokers(&[j("j_joker")])
        .with_diff(DiffPolicy::BossAction),
    );
    // Verdant Leaf debuffs every playing card; selling any Joker disables it.
    out.push(Scenario::boss_steps(
        BossBlind::VerdantLeaf,
        "boss:verdant:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(
        Scenario::boss_steps(
            BossBlind::VerdantLeaf,
            "boss:verdant:sell_joker_play",
            vec![Step::SellJoker(0), Step::PlayIndices(vec![0])],
        )
        .with_jokers(&[j("j_joker")]),
    );
    // Sell then play two hands: the boss stays disabled and all cards score.
    out.push(
        Scenario::boss_steps(
            BossBlind::VerdantLeaf,
            "boss:verdant:sell_joker_two_plays",
            vec![
                Step::SellJoker(0),
                Step::PlayIndices(vec![0]),
                Step::PlayIndices(vec![0]),
            ],
        )
        .with_jokers(&[j("j_joker")]),
    );
    // Cross-blind Pillar case: Small -> Big -> Boss in one ante. Kept last
    // because it starts a fresh run and is live-only.
    out.push(Scenario::pillar("pillar:small_big_boss"));
    out
}

fn scenarios() -> (Vec<Scenario>, Vec<String>) {
    let mut out = Vec::new();
    let mut skipped = Vec::new();

    // --- hand types ---------------------------------------------------
    out.push(Scenario::new(
        "hand:high_card",
        &[],
        &[c("H_A", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new("hand:pair", &[], &PAIR, &[], 4));
    out.push(Scenario::new("hand:two_pair", &[], &TWO_PAIR, &[], 4));
    out.push(Scenario::new("hand:trips", &[], &TRIPS, &[], 4));
    out.push(Scenario::new("hand:straight", &[], &STRAIGHT, &[], 4));
    out.push(Scenario::new("hand:flush", &[], &FLUSH, &[], 4));
    out.push(Scenario::new("hand:full_house", &[], &FULL_HOUSE, &[], 4));
    out.push(Scenario::new("hand:quads", &[], &QUADS, &[], 4));
    out.push(Scenario::new(
        "hand:straight_flush",
        &[],
        &STRAIGHT_FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new("hand:flush_five", &[], &FLUSH_FIVE, &[], 4));
    out.push(Scenario::new("hand:flush_house", &[], &FLUSH_HOUSE, &[], 4));

    // --- card modifiers ----------------------------------------------
    out.push(Scenario::new(
        "card:glass_x2",
        &[],
        &[c("H_K", "GLASS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:glass_poly",
        &[],
        &[ce("H_K", "GLASS", "POLYCHROME")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:bonus",
        &[],
        &[c("H_K", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new("card:mult", &[], &[c("H_K", "MULT")], &[], 4));
    out.push(Scenario::new(
        "card:foil",
        &[],
        &[ce("H_K", "BONUS", "FOIL")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:holo",
        &[],
        &[ce("H_K", "BONUS", "HOLO")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:poly",
        &[],
        &[ce("H_K", "BONUS", "POLYCHROME")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:stone",
        &[],
        &[c("H_K", "STONE")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:stone_poly",
        &[],
        &[ce("H_K", "STONE", "POLYCHROME")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:gold_seal",
        &[],
        &[cs("H_K", "BONUS", "GOLD")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:red_seal_glass",
        &[],
        &[cs("H_K", "GLASS", "RED")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:lucky",
        &[],
        &[c("H_2", "LUCKY")],
        &[],
        4,
    ));
    out.push(Scenario::new("card:wild_flush", &[], &WILD_FLUSH, &[], 4));
    out.push(Scenario::new(
        "card:steel_held",
        &[],
        &STEEL_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new("card:gold_held", &[], &GOLD_HELD, &[1], 4));

    // --- every implemented joker with a toolbox hand -----------------
    for joker in Jokers::iter() {
        if !joker.is_implemented() {
            skipped.push(joker.id().to_string());
            continue;
        }
        let key = joker.id();
        out.push(Scenario::new(
            format!("joker:{key}"),
            &[j(key)],
            &TOOLBOX,
            &[],
            4,
        ));
    }

    // --- jokers with conditions the toolbox does not satisfy ---------
    out.push(Scenario::new(
        "joker:j_jolly@pair",
        &[j("j_jolly")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_sly@pair",
        &[j("j_sly")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_duo@pair",
        &[j("j_duo")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_zany@trips",
        &[j("j_zany")],
        &TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_wily@trips",
        &[j("j_wily")],
        &TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_trio@trips",
        &[j("j_trio")],
        &TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mad@two_pair",
        &[j("j_mad")],
        &TWO_PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_clever@two_pair",
        &[j("j_clever")],
        &TWO_PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_crazy@straight",
        &[j("j_crazy")],
        &STRAIGHT,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_devious@straight",
        &[j("j_devious")],
        &STRAIGHT,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_order@straight",
        &[j("j_order")],
        &STRAIGHT,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_droll@flush",
        &[j("j_droll")],
        &FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_crafty@flush",
        &[j("j_crafty")],
        &FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_tribe@flush",
        &[j("j_tribe")],
        &FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_family@quads",
        &[j("j_family")],
        &QUADS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_half@three_cards",
        &[j("j_half")],
        &[c("H_A", "BONUS"), c("D_K", "BONUS"), c("C_Q", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_fibonacci@flush",
        &[j("j_fibonacci")],
        &FIB_HEARTS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_scary_face@trips",
        &[j("j_scary_face")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_smiley@trips",
        &[j("j_smiley")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@trips",
        &[j("j_photograph")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_sock_and_buskin@trips",
        &[j("j_sock_and_buskin")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_raised_fist@held_low",
        &[j("j_raised_fist")],
        &RAISED_FIST,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_shoot_the_moon@held_queens",
        &[j("j_shoot_the_moon")],
        &SHOOT_MOON,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_baron@held_kings",
        &[j("j_baron")],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_vampire@stone",
        &[j("j_vampire")],
        &[c("H_A", "BONUS"), c("H_2", "STONE")],
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blueprint@baron_mime",
        &[j("j_blueprint"), j("j_baron"), j("j_mime")],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blueprint@mime_baron",
        &[j("j_blueprint"), j("j_mime"), j("j_baron")],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blueprint@baron_mime_duo",
        &[
            j("j_blueprint"),
            j("j_baron"),
            j("j_mime"),
            j("j_joker"),
            j("j_duo"),
        ],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blueprint@baron_mime_duo_small",
        &[
            j("j_blueprint"),
            j("j_baron"),
            j("j_mime"),
            j("j_joker"),
            j("j_duo"),
        ],
        &[c("H_2", "BONUS"), c("D_2", "BONUS")],
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mime@baron_kings",
        &[j("j_mime"), j("j_baron")],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mime@baron_red_kings",
        &[j("j_mime"), j("j_baron")],
        &BARON_RED_KINGS,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mime@baron_red_kings_small",
        &[j("j_mime"), j("j_baron")],
        &BARON_RED_KINGS,
        &[0, 1, 2, 3],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mime@held_steel",
        &[j("j_mime")],
        &STEEL_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_steel_joker@held_steel",
        &[j("j_steel_joker")],
        &STEEL_TWO_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_stone@held_stone",
        &[j("j_stone")],
        &STONE_TWO_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blue_joker@deck",
        &[j("j_blue_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_banner@discards",
        &[j("j_banner")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_bull@money",
        &[j("j_bull")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_stencil@slots",
        &[j("j_stencil")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_baseball@two_uncommon",
        &[j("j_baseball"), j("j_mime"), j("j_steel_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_bloodstone@hearts",
        &[j("j_bloodstone")],
        &HEARTS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_business@trips",
        &[j("j_business")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_ticket@gold",
        &[j("j_ticket")],
        &GOLD_TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_rough_gem@diamonds",
        &[j("j_rough_gem")],
        &DIAMONDS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_reserved_parking@held_faces",
        &[j("j_reserved_parking")],
        &FACE_HELD,
        &[2],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_hack@low_straight",
        &[j("j_hack")],
        &STRAIGHT_LOW,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_hanging_chad@toolbox",
        &[j("j_hanging_chad")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_ride_the_bus@no_face",
        &[j("j_ride_the_bus")],
        &LOW,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_green_joker@toolbox",
        &[j("j_green_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_trousers@two_pair",
        &[j("j_trousers")],
        &TWO_PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_obelisk@toolbox",
        &[j("j_obelisk")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_wee@twos",
        &[j("j_wee")],
        &TWOS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_acrobat@final_hand",
        &[j("j_acrobat")],
        &TOOLBOX,
        &[],
        1,
    ));
    out.push(Scenario::new(
        "joker:j_dusk@final_hand",
        &[j("j_dusk")],
        &TOOLBOX,
        &[],
        1,
    ));
    out.push(Scenario::new(
        "joker:j_midas_mask@trips",
        &[j("j_midas_mask")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_pareidolia@toolbox",
        &[j("j_pareidolia")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_baseball@with_edition",
        &[je("j_baseball", "POLYCHROME")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_green_joker@x2",
        &[j("j_green_joker"), j("j_green_joker")],
        &SINGLE_ACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_hanging_chad@glass_first",
        &[
            je("j_photograph", "FOIL"),
            je("j_abstract", "HOLO"),
            je("j_hanging_chad", "FOIL"),
            j("j_scary_face"),
            j("j_half"),
        ],
        &[
            c("H_K", "GLASS"),
            c("D_K", "BONUS"),
            c("C_9", "BONUS"),
            c("S_7", "BONUS"),
            c("H_4", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_smiley@full_order",
        &[
            j("j_smiley"),
            je("j_photograph", "FOIL"),
            j("j_gros_michel"),
            j("j_flash"),
            j("j_constellation"),
        ],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_smiley@photo_order",
        &[j("j_smiley"), je("j_photograph", "FOIL")],
        &[c("H_K", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@smiley_order",
        &[je("j_photograph", "FOIL"), j("j_smiley")],
        &[c("H_K", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@additive_order",
        &[
            j("j_popcorn"),
            j("j_abstract"),
            j("j_photograph"),
            j("j_mime"),
            j("j_steel_joker"),
        ],
        &[c("H_J", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@holo_foil",
        &[
            j("j_popcorn"),
            je("j_abstract", "HOLO"),
            je("j_photograph", "FOIL"),
        ],
        &[c("H_J", "BONUS")],
        &[],
        4,
    ));

    // --- Structural jokers / hand rules ------------------------------
    out.push(Scenario::new(
        "rule:four_fingers_flush4",
        &[j("j_four_fingers")],
        &[
            c("H_A", "BONUS"),
            c("H_K", "BONUS"),
            c("H_Q", "BONUS"),
            c("H_9", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:four_fingers_straight4",
        &[j("j_four_fingers")],
        &[
            c("H_2", "BONUS"),
            c("D_3", "BONUS"),
            c("C_4", "BONUS"),
            c("S_5", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:shortcut_gapped_straight",
        &[j("j_shortcut")],
        &[
            c("H_2", "BONUS"),
            c("D_3", "BONUS"),
            c("C_5", "BONUS"),
            c("S_6", "BONUS"),
            c("H_7", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:smeared_red_flush",
        &[j("j_smeared")],
        &[
            c("H_A", "BONUS"),
            c("D_K", "BONUS"),
            c("H_Q", "BONUS"),
            c("D_J", "BONUS"),
            c("H_9", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:smeared_lusty",
        &[j("j_smeared"), j("j_lusty_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:splash_pair_kickers",
        &[j("j_splash")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:blueprint_copies_right",
        &[j("j_blueprint"), j("j_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:brainstorm_copies_left",
        &[j("j_joker"), j("j_brainstorm")],
        &TOOLBOX,
        &[],
        4,
    ));

    out.extend(exotic_scenarios());
    out.extend(planner_scenarios());
    out.extend(boss_scenarios());
    out.extend(macro_scenarios());

    (out, skipped)
}

fn advance_to_select() -> Vec<Step> {
    vec![
        Step::ClearBlind,
        Step::CashOut,
        Step::NextRound,
        Step::SelectBlind,
        Step::Wait(500),
        Step::Refresh,
    ]
}

fn exotic_scenarios() -> Vec<Scenario> {
    // --- blind selection / round start --------------------------------
    let mut out = vec![
        Scenario::exotic(
            "exotic:blind:marble",
            &[j("j_marble")],
            &[],
            advance_to_select(),
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            stone_count: true,
            ..Default::default()
        })),
    ];
    out.push(Scenario::exotic(
        "exotic:blind:burglar",
        &[j("j_burglar")],
        &[],
        advance_to_select(),
    ));
    out.push(
        Scenario::exotic(
            "exotic:blind:cartomancer",
            &[j("j_cartomancer")],
            &[],
            advance_to_select(),
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            consumable_types: true,
            ..Default::default()
        })),
    );
    out.push(
        Scenario::exotic(
            "exotic:blind:riff_raff",
            &[j("j_riff_raff")],
            &[],
            advance_to_select(),
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            joker_rarities: true,
            allow_random_side_effects: true,
            ..Default::default()
        })),
    );
    out.push(Scenario::exotic(
        "exotic:blind:ceremonial",
        &[j("j_ceremonial"), j("j_joker")],
        &[],
        advance_to_select(),
    ));
    out.push(Scenario::exotic(
        "exotic:blind:madness",
        &[j("j_madness"), j("j_joker")],
        &[],
        advance_to_select(),
    ));
    out.push(
        Scenario::exotic(
            "exotic:blind:certificate",
            &[j("j_certificate")],
            &[],
            vec![
                Step::ClearBlind,
                Step::CashOut,
                Step::NextRound,
                Step::SelectBlind,
                Step::Wait(2000),
                Step::Refresh,
            ],
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            seal_count: true,
            ..Default::default()
        })),
    );

    // --- first hand / first discard -----------------------------------
    out.push(Scenario::exotic(
        "exotic:first:dna",
        &[j("j_dna")],
        &SINGLE_ACE,
        vec![Step::PlayAdded(vec![0])],
    ));
    out.push(
        Scenario::exotic(
            "exotic:first:sixth_sense",
            &[j("j_sixth_sense")],
            &SINGLE_SIX,
            vec![Step::PlayAdded(vec![0])],
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            consumable_types: true,
            ..Default::default()
        })),
    );
    out.push(Scenario::exotic(
        "exotic:first:burnt",
        &[j("j_burnt")],
        &STRAIGHT,
        vec![Step::DiscardAdded(vec![0, 1, 2, 3, 4])],
    ));
    out.push(
        Scenario::exotic(
            "exotic:first:trading",
            &[j("j_trading")],
            &SINGLE_ACE,
            vec![Step::DiscardAdded(vec![0])],
        )
        .with_initial(Some(0), None),
    );
    out.push(
        Scenario::exotic(
            "exotic:discard:faceless",
            &[j("j_faceless")],
            &FACELESS_CARDS,
            vec![Step::DiscardAdded(vec![0, 1, 2])],
        )
        .with_initial(Some(0), None),
    );

    // --- discard-specific / selectors ---------------------------------
    out.push(Scenario::exotic(
        "exotic:green:x2_play_discard",
        &[j("j_green_joker"), j("j_green_joker")],
        &[c("H_A", "BONUS"), c("D_K", "BONUS")],
        vec![Step::PlayAdded(vec![0]), Step::DiscardFirst],
    ));
    out.push(Scenario::exotic(
        "exotic:green:play_discard",
        &[j("j_green_joker")],
        &[c("H_A", "BONUS"), c("D_K", "BONUS")],
        vec![Step::PlayAdded(vec![0]), Step::DiscardFirst],
    ));
    out.push(Scenario::exotic(
        "exotic:discard:ramen",
        &[j("j_ramen")],
        &RAMEN_CARDS,
        vec![Step::DiscardAdded(vec![0, 1, 2, 3, 4])],
    ));
    out.push(Scenario::exotic(
        "exotic:discard:castle",
        &[j("j_castle")],
        &[],
        vec![
            Step::AddSelectorCards {
                key: "j_castle",
                count: 5,
            },
            Step::DiscardSelectorCards {
                key: "j_castle",
                count: 5,
            },
        ],
    ));
    out.push(
        Scenario::exotic(
            "exotic:discard:mail",
            &[j("j_mail")],
            &[],
            vec![
                Step::AddSelectorCards {
                    key: "j_mail",
                    count: 3,
                },
                Step::DiscardSelectorCards {
                    key: "j_mail",
                    count: 3,
                },
            ],
        )
        .with_initial(Some(0), None),
    );

    // --- end of blind / round end -------------------------------------
    out.push(
        Scenario::exotic(
            "exotic:end:golden",
            &[j("j_golden")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:cloud9",
            &[j("j_cloud_9")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:rocket",
            &[j("j_rocket")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:delayed",
            &[j("j_delayed_grat")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic("exotic:end:egg", &[j("j_egg")], &[], vec![Step::ClearBlind])
            .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:turtle",
            &[j("j_turtle_bean")],
            &[],
            vec![Step::ClearBlind],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:popcorn",
            &[j("j_popcorn")],
            &[],
            vec![Step::ClearBlind],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:invisible",
            &[j("j_invisible")],
            &[],
            vec![Step::ClearBlind],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:gift",
            &[j("j_gift"), j("j_joker")],
            &[],
            vec![Step::ClearBlind],
        )
        .with_diff(DiffPolicy::Economy),
    );

    // --- base-scoring condition gaps ----------------------------------
    out.push(
        Scenario::exotic(
            "exotic:condition:mystic_summit",
            &[j("j_mystic_summit")],
            &SINGLE_ACE,
            vec![Step::PlayAdded(vec![0])],
        )
        .with_initial(None, Some(0)),
    );
    out.push(Scenario::exotic(
        "exotic:condition:square",
        &[j("j_square")],
        &FOUR_CARDS,
        vec![Step::PlayAdded(vec![0, 1, 2, 3])],
    ));
    out.push(
        Scenario::exotic(
            "exotic:condition:bootstraps",
            &[j("j_bootstraps")],
            &SINGLE_ACE,
            vec![Step::PlayAdded(vec![0])],
        )
        .with_initial(Some(23), None),
    );
    out.push(Scenario::exotic(
        "exotic:condition:swashbuckler",
        &[j("j_swashbuckler"), j("j_joker")],
        &SINGLE_ACE,
        vec![Step::PlayAdded(vec![0])],
    ));
    out.push(Scenario::exotic(
        "exotic:condition:hiker",
        &[j("j_hiker")],
        &SINGLE_ACE,
        vec![Step::PlayAdded(vec![0])],
    ));

    out
}

fn card_json(spec: &CardSpec) -> JsonValue {
    let mut value = json!({ "key": spec.key });
    if !spec.enhancement.is_empty() {
        value["enhancement"] = json!(spec.enhancement);
    }
    if let Some(edition) = spec.edition {
        value["edition"] = json!(edition);
    }
    if let Some(seal) = spec.seal {
        value["seal"] = json!(seal);
    }
    value
}

fn joker_json(spec: &JokerSpec) -> JsonValue {
    let mut value = json!({ "key": spec.key });
    if let Some(edition) = spec.edition {
        value["edition"] = json!(edition);
    }
    value
}

fn card_from_key(key: &str) -> Option<Card> {
    let (raw_suit, raw_value) = key.split_once('_')?;
    let suit = match raw_suit {
        "S" => Suit::Spade,
        "C" => Suit::Club,
        "H" => Suit::Heart,
        "D" => Suit::Diamond,
        _ => return None,
    };
    let value = match raw_value {
        "2" => Value::Two,
        "3" => Value::Three,
        "4" => Value::Four,
        "5" => Value::Five,
        "6" => Value::Six,
        "7" => Value::Seven,
        "8" => Value::Eight,
        "9" => Value::Nine,
        "T" => Value::Ten,
        "J" => Value::Jack,
        "Q" => Value::Queen,
        "K" => Value::King,
        "A" => Value::Ace,
        _ => return None,
    };
    Some(Card::new(value, suit))
}

fn expected_card(spec: &CardSpec) -> Option<Card> {
    let mut card = card_from_key(spec.key)?;
    card.enhancement = match spec.enhancement {
        "BONUS" => Some(Enhancement::Bonus),
        "MULT" => Some(Enhancement::Mult),
        "WILD" => Some(Enhancement::Wild),
        "GLASS" => Some(Enhancement::Glass),
        "STEEL" => Some(Enhancement::Steel),
        "STONE" => Some(Enhancement::Stone),
        "GOLD" => Some(Enhancement::Gold),
        "LUCKY" => Some(Enhancement::Lucky),
        _ => None,
    };
    Some(card)
}

async fn ensure_base(bot: &BalatroBot) -> MatrixResult<Game> {
    bot.return_to_menu().await?;
    bot.start_run("WHITE", "RED").await?;
    bot.set(json!({ "ante": 8, "round": 8 })).await?;
    // `force_blind` requires BLIND_SELECT; keep a base at that stage too.
    bot.save(BASE_SELECT_SAVE).await?;
    let game = bot.select_blind().await?;
    if game.required_score() < 10_000.0 {
        return Err(format!(
            "base blind target is only {}; expected a high ante target",
            game.required_score()
        )
        .into());
    }
    bot.save(BASE_SAVE).await?;
    Ok(game)
}

async fn run_boss(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    let boss = scenario.boss.ok_or("boss scenario without a boss blind")?;
    // Finishers only exist at ante 8; other bosses use their minimum ante.
    let ante = if boss.is_finisher() {
        8
    } else {
        boss.min_ante().max(1) as usize
    };

    bot.load(BASE_SELECT_SAVE).await?;
    let select_state = bot
        .set(json!({
            "ante": ante,
            "round": 8,
            "ante_scaling": 1.0,
            "boss": boss.id(),
        }))
        .await?;
    // The panes are built from the saved ante/boss choices; rebuild them so
    // force_blind selects the requested boss instead of the base's old pick.
    bot.save(BOSS_SELECT_SAVE).await?;
    bot.load(BOSS_SELECT_SAVE).await?;

    // Amber Acorn hides and shuffles the Joker lineup at blind start, so its
    // scenario Jokers must exist before the blind is forced. The client uses
    // `G.jokers:shuffle('aajk')`, which the simulator cannot reproduce
    // seed-exactly; this row mirrors the observed live hidden set/order into
    // the sim for differential validation and compares score/money and the
    // hidden-id set, never the permutation.
    let jokers_before_blind = boss == BossBlind::AmberAcorn && !scenario.jokers.is_empty();
    if jokers_before_blind {
        for joker in &scenario.jokers {
            bot.add(joker_json(joker)).await?;
        }
    }

    let mut live = bot.force_blind("Boss", Some(boss.id())).await?;
    if jokers_before_blind {
        // Amber flips the Jokers immediately but shuffles them in delayed
        // E_MANAGER events (~1s total). Read the settled lineup so the score
        // comparison and the differential mirror use the final order.
        sleep(Duration::from_millis(1200)).await;
        live = bot.get_gamestate().await?;
    }
    if let Some(money) = scenario.initial_money {
        live = bot.set(json!({ "money": money })).await?;
    }
    let target = live.required_score();

    // Drive the simulator to the same boss from the same blind-select base.
    // `select_blind` is private to the engine and needs the Small/Big rounds
    // cleared first, so mirror the Boss-selection state it establishes.
    let mut sim = select_state;
    sim.required_score_override = None;
    sim.current_boss = Some(boss);
    sim.blind = Some(Blind::Boss);
    sim.stage = Stage::Blind(Blind::Boss);
    sim.plays = sim.plays_per_round();
    if sim.active_boss() == Some(BossBlind::Needle) {
        sim.plays = 1;
    }
    sim.discards_remaining = sim.discards_per_round();
    if sim.active_boss() == Some(BossBlind::Water) {
        sim.discards_remaining = 0;
    }
    // The client picks Cerulean Bell's forced card during the deal, which is
    // not replayed when the simulator is driven to the blind manually.
    sim.forced_card_id = live.forced_card_id;
    sim.boss_start_most_played_hand = Some(sim.most_played_hand_rank());
    if let Some(money) = scenario.initial_money {
        sim.money = money.max(0) as usize;
        sim.debt = (-money).max(0) as usize;
    }
    // Differential-only mirror: the client has already shuffled the hidden
    // lineup, and its `aajk` stream has no seed parity in the simulator.
    if jokers_before_blind {
        sim.jokers = live.jokers.clone();
        sim.set_hidden_jokers(live.hidden_joker_ids().clone());
        sim.register_jokers();
    }

    let mut start_failures = diff_state(&live, &sim, DiffPolicy::Boss);
    if jokers_before_blind && live.hidden_joker_ids().len() != live.jokers.len() {
        start_failures.push(format!(
            "amber_hidden_set: {} of {} Jokers hidden",
            live.hidden_joker_ids().len(),
            live.jokers.len()
        ));
    }

    if scenario.steps.is_empty() {
        let detail = if start_failures.is_empty() {
            format!("state matches ({:?})", scenario.diff)
        } else {
            let first = start_failures[0]
                .split(':')
                .next()
                .unwrap_or("unknown")
                .to_string();
            format!("first divergence: {first}; {}", start_failures.join("; "))
        };

        return Ok(Row {
            name: scenario.name.clone(),
            status: if start_failures.is_empty() {
                "OK".to_string()
            } else {
                "FAIL".to_string()
            },
            prediction: None,
            actual_score: 0.0,
            actual_money: 0,
            detail,
            boss: Some(format!("{} ({})", boss.name(), boss.id())),
            target: Some(target),
        });
    }

    // Action scenarios must agree on the forced state before playing.
    if !start_failures.is_empty() {
        return Ok(Row {
            name: scenario.name.clone(),
            status: "FAIL".to_string(),
            prediction: None,
            actual_score: 0.0,
            actual_money: 0,
            detail: format!("start state: {}", start_failures.join("; ")),
            boss: Some(format!("{} ({})", boss.name(), boss.id())),
            target: Some(target),
        });
    }

    // Clone the live forced state so card ids line up, then drive both sides
    // through the same steps.
    let mut live = live;
    // Scenario Jokers join the forced boss state before any action so their
    // live ids are mirrored by the simulator clone below. Amber Acorn's Jokers
    // were already added before `force_blind` so the client could hide them.
    if !jokers_before_blind {
        for joker in &scenario.jokers {
            live = bot.add(joker_json(joker)).await?;
        }
    }
    // Scenario cards are deterministic fixtures for rows that need a
    // particular card class (for example The Mark's face cards). They join
    // the post-deal hand before the simulator clone so both sides share ids.
    for card in &scenario.cards {
        live = bot.add(card_json(card)).await?;
    }
    let mut sim = live.clone();
    let before_score = live.score;
    let before_money = live.available_money();
    let mut prediction: Option<ScoreEvaluation> = None;
    // Score/money when the predicted play starts; earlier steps (a Joker
    // sale) are outside what the play prediction models.
    let mut play_before: Option<(f64, i64)> = None;

    for (index, step) in scenario.steps.iter().enumerate() {
        if let Some(played) = step_play_cards(step, &live) {
            play_before = Some((live.score, live.available_money()));
            prediction = live.calc_score_pure(&played);
        }
        if let Err(error) = execute_step(bot, step, &mut live, &mut sim, &[]).await {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!("ERROR: step {}: {error}", index + 1),
                prediction: None,
                actual_score: 0.0,
                actual_money: 0,
                detail: String::new(),
                boss: Some(format!("{} ({})", boss.name(), boss.id())),
                target: Some(target),
            });
        }
        // The client re-picks Cerulean Bell's forced card on every draw from
        // its own RNG stream. Mirror its observed choice; the simulator's own
        // re-pick is covered by unit tests.
        if live.active_boss() == Some(BossBlind::CeruleanBell) {
            match live.forced_card_id {
                Some(id) => sim.set_forced_card_id(id),
                None => sim.clear_forced_card_id(),
            }
        }
    }

    let actual_score = live.score - before_score;
    let actual_money = live.available_money() - before_money;
    let sim_score = sim.score - before_score;
    let sim_money = sim.available_money() - before_money;
    let mut failures = diff_state(&live, &sim, DiffPolicy::BossAction);
    if sim_score != actual_score {
        failures.push(format!("score_delta: live {actual_score}, sim {sim_score}"));
    }
    if sim_money != actual_money {
        failures.push(format!(
            "money_delta: live {actual_money:+}, sim {sim_money:+}"
        ));
    }
    // These hands are deterministic, so the stored prediction must equal the
    // played hand's delta exactly unless a probabilistic trigger was reported.
    if let Some(evaluation) = prediction.as_ref() {
        let score_before_play = play_before.map_or(before_score, |(score, _)| score);
        let played_score = play_before.map_or(actual_score, |(score, _)| live.score - score);
        let played_money =
            play_before.map_or(actual_money, |(_, money)| live.available_money() - money);
        let score_ok = if evaluation.exact && evaluation.triggers == 0 {
            score_delta_matches(score_before_play, evaluation.score, played_score)
        } else {
            score_delta_in_range(
                score_before_play,
                played_score,
                evaluation.min_score,
                evaluation.max_score,
            )
        };
        if !score_ok {
            failures.push(format!(
                "predicted_score: expected {} ({}..{}), live {played_score}",
                evaluation.score, evaluation.min_score, evaluation.max_score
            ));
        }
        let money_ok = if evaluation.exact && evaluation.triggers == 0 {
            evaluation.money_delta == played_money as f64
        } else {
            true
        };
        if !money_ok {
            failures.push(format!(
                "predicted_money: expected {:+.2}, live {:+.2}",
                evaluation.money_delta, played_money
            ));
        }
    }
    let detail = if failures.is_empty() {
        format!("state matches ({:?})", scenario.diff)
    } else {
        let first = failures[0]
            .split(':')
            .next()
            .unwrap_or("unknown")
            .to_string();
        format!("first divergence: {first}; {}", failures.join("; "))
    };

    Ok(Row {
        name: scenario.name.clone(),
        status: if failures.is_empty() {
            "OK".to_string()
        } else {
            "FAIL".to_string()
        },
        prediction: prediction.map(|evaluation| {
            (
                evaluation.score,
                evaluation.min_score,
                evaluation.max_score,
                evaluation.money_delta,
                evaluation.triggers,
            )
        }),
        actual_score,
        actual_money,
        detail,
        boss: Some(format!("{} ({})", boss.name(), boss.id())),
        target: Some(target),
    })
}

fn live_only_row(scenario: &Scenario, status: &str, detail: String, target: Option<f64>) -> Row {
    let boss = BossBlind::Pillar;
    Row {
        name: scenario.name.clone(),
        status: status.to_string(),
        prediction: None,
        actual_score: 0.0,
        actual_money: 0,
        detail,
        boss: Some(format!("{} ({})", boss.name(), boss.id())),
        target,
    }
}

/// Play a fresh ante through Small and Big, then force The Pillar and assert
/// that exactly the two cards played in those blinds are debuffed. The client
/// is the source of truth here: the differential simulator cannot cheaply
/// replay the cross-blind ante (RNG, deck order, and shop transitions), so this
/// row is a live-only assertion rather than a sim comparison.
async fn run_pillar(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    let boss = BossBlind::Pillar;
    bot.return_to_menu().await?;
    // The menu transition is asynchronous; starting immediately can race the
    // client's state and return INVALID_STATE. Let it settle, then retry once.
    sleep(Duration::from_millis(1000)).await;
    let mut live = match bot.start_run("WHITE", "RED").await {
        Ok(game) => game,
        Err(first) => {
            sleep(Duration::from_millis(1000)).await;
            match bot.start_run("WHITE", "RED").await {
                Ok(game) => game,
                Err(second) => {
                    return Err(format!("start failed after retry: {first}; {second}").into());
                }
            }
        }
    };
    if !matches!(live.stage, Stage::PreBlind()) {
        return Ok(live_only_row(
            scenario,
            "FAIL",
            format!(
                "fresh run did not start at BLIND_SELECT (got {:?})",
                live.stage
            ),
            None,
        ));
    }

    // Set the Boss choice before the first blind is forced. The current
    // blind-select panes were already built, but the panes for the following
    // blinds are rebuilt from `blind_choices`, so Small/Big still work and the
    // final Boss pane selects The Pillar.
    bot.set(json!({ "boss": boss.id() })).await?;

    let mut markers = Vec::with_capacity(2);
    let mut target = None;
    for (blind, label) in [("Small", "small"), ("Big", "big")] {
        live = bot.force_blind(blind, None).await?;
        let Some(card) = live.available.cards().first().copied() else {
            return Ok(live_only_row(
                scenario,
                "FAIL",
                format!("{label}: no cards dealt"),
                target,
            ));
        };
        let marker = card.id;
        markers.push(marker);

        let required = live.required_score();
        target = Some(required);
        live = bot
            .set(json!({ "chips": (required - 1.0).max(0.0) }))
            .await?;
        if live.available.cards().first().map(|card| card.id) != Some(marker) {
            return Ok(live_only_row(
                scenario,
                "FAIL",
                format!("{label}: hand changed after setting chips (marker {marker} moved)"),
                target,
            ));
        }
        live = bot.play_hand(&[0]).await?;
        if !matches!(live.stage, Stage::PostBlind()) {
            return Ok(live_only_row(
                scenario,
                "FAIL",
                format!(
                    "{label}: marker {marker} did not clear the blind (got {:?})",
                    live.stage
                ),
                target,
            ));
        }

        bot.cash_out().await?;
        live = bot.next_round().await?;
        if !matches!(live.stage, Stage::PreBlind()) {
            return Ok(live_only_row(
                scenario,
                "FAIL",
                format!(
                    "{label}: expected BLIND_SELECT after cash out (got {:?})",
                    live.stage
                ),
                target,
            ));
        }
    }

    live = bot.force_blind("Boss", Some(boss.id())).await?;
    if live.current_boss != Some(boss) {
        return Ok(live_only_row(
            scenario,
            "FAIL",
            format!("boss: expected {}, got {:?}", boss.id(), live.current_boss),
            target,
        ));
    }

    let boss_target = live.required_score();
    let mut debuffed: Vec<usize> = live.debuffed_card_ids().iter().copied().collect();
    debuffed.sort_unstable();

    let mut issues = Vec::new();
    for marker in &markers {
        if !live.debuffed_card_ids().contains(marker) {
            issues.push(format!("marker {marker} not debuffed"));
        }
    }
    for id in &debuffed {
        if !markers.contains(id) {
            issues.push(format!("unplayed card {id} debuffed"));
        }
    }

    // Any card not played in the ante is a control. With a fresh run only the
    // two markers were played, so a debuffed control would be a real failure.
    let control = live
        .available
        .cards()
        .into_iter()
        .chain(live.deck.cards())
        .chain(live.discarded.iter().copied())
        .map(|card| card.id)
        .find(|id| !markers.contains(id));
    if let Some(control) = control {
        if live.debuffed_card_ids().contains(&control) {
            issues.push(format!("control {control} debuffed"));
        }
    } else {
        issues.push("no control card available".to_string());
    }

    let markers_text = markers
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let debuffed_text = debuffed
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let control_text = control
        .map(|id| id.to_string())
        .unwrap_or_else(|| "-".to_string());
    let detail = if issues.is_empty() {
        format!(
            "live-only: markers [{markers_text}] debuffed [{debuffed_text}]; control {control_text} not debuffed"
        )
    } else {
        format!(
            "live-only: markers [{markers_text}] debuffed [{debuffed_text}]; control {control_text}; {}",
            issues.join("; ")
        )
    };

    Ok(live_only_row(
        scenario,
        if issues.is_empty() { "OK" } else { "FAIL" },
        detail,
        Some(boss_target),
    ))
}

async fn run_scenario(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    if scenario.suite == Suite::Boss {
        return match scenario.runner {
            ScenarioRunner::Boss => run_boss(bot, scenario).await,
            ScenarioRunner::PillarAnte => run_pillar(bot, scenario).await,
            ScenarioRunner::TagShop => unreachable!("tag-shop rows are macro scenarios"),
        };
    }
    if scenario.suite == Suite::Macro {
        return match scenario.runner {
            ScenarioRunner::TagShop => run_tag_shop(bot, scenario).await,
            ScenarioRunner::Boss | ScenarioRunner::PillarAnte => run_macro(bot, scenario).await,
        };
    }
    for joker in &scenario.jokers {
        match Jokers::from_id(joker.key) {
            Some(parsed) if parsed.is_implemented() => {}
            Some(_) => {
                return Ok(Row {
                    name: scenario.name.clone(),
                    status: "SKIP: unimplemented joker".to_string(),
                    prediction: None,
                    actual_score: 0.0,
                    actual_money: 0,
                    detail: String::new(),
                    ..Row::default()
                });
            }
            None => {
                return Ok(Row {
                    name: scenario.name.clone(),
                    status: format!("ERROR: unknown joker {}", joker.key),
                    prediction: None,
                    actual_score: 0.0,
                    actual_money: 0,
                    detail: String::new(),
                    ..Row::default()
                });
            }
        }
    }

    bot.load(BASE_SAVE).await?;
    let mut setup = json!({
        "chips": scenario.initial_chips.unwrap_or(0.0),
        "hands": scenario.hands,
        "discards": scenario.initial_discards.unwrap_or(4),
    });
    if let Some(money) = scenario.initial_money {
        setup["money"] = json!(money);
    }
    let mut game = bot.set(setup).await?;

    // Add cards before jokers: hand-size jokers (Turtle Bean) make the client
    // try to refill the hand to the new limit, which can stall the add call.
    for card in &scenario.cards {
        game = bot.add(card_json(card)).await?;
    }
    for joker in &scenario.jokers {
        game = bot.add(joker_json(joker)).await?;
    }

    let hand = game.available.cards();
    let start = hand
        .len()
        .checked_sub(scenario.cards.len())
        .ok_or("hand shorter than the added card block")?;

    for (index, spec) in scenario.cards.iter().enumerate() {
        let expected = expected_card(spec).ok_or("invalid card spec")?;
        let actual = hand[start + index];
        if actual.value != expected.value
            || actual.suit != expected.suit
            || actual.enhancement != expected.enhancement
        {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!(
                    "ERROR: added block mismatch at {} ({} vs {})",
                    index,
                    card_display(&actual),
                    card_display(&expected)
                ),
                prediction: None,
                actual_score: 0.0,
                actual_money: 0,
                detail: String::new(),
                ..Row::default()
            });
        }
    }

    let added_ids: Vec<usize> = hand[start..start + scenario.cards.len()]
        .iter()
        .map(|card| card.id)
        .collect();
    if !scenario.steps.is_empty() {
        return run_exotic(bot, scenario, game, added_ids).await;
    }

    let offsets: Vec<usize> = if scenario.play.is_empty() {
        (0..scenario.cards.len()).collect()
    } else {
        scenario.play.clone()
    };
    if let Some(bad) = offsets
        .iter()
        .find(|offset| **offset >= scenario.cards.len())
    {
        return Ok(Row {
            name: scenario.name.clone(),
            status: format!("ERROR: play offset {bad} out of range"),
            prediction: None,
            actual_score: 0.0,
            actual_money: 0,
            detail: String::new(),
            ..Row::default()
        });
    }
    let indices: Vec<usize> = offsets.iter().map(|offset| start + offset).collect();
    let played: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();

    let Some(prediction) = game.calc_score_pure(&played) else {
        return Ok(Row {
            name: scenario.name.clone(),
            status: "ERROR: illegal play".to_string(),
            prediction: None,
            actual_score: 0.0,
            actual_money: 0,
            detail: String::new(),
            ..Row::default()
        });
    };

    let before_score = game.score;
    let before_money = game.money;
    let after = bot.play_hand(&indices).await?;

    if matches!(after.stage, Stage::PostBlind()) {
        return Ok(Row {
            name: scenario.name.clone(),
            status: "CLEARED".to_string(),
            prediction: Some((
                prediction.score,
                prediction.min_score,
                prediction.max_score,
                prediction.money_delta,
                prediction.triggers,
            )),
            actual_score: 0.0,
            actual_money: 0,
            detail: String::new(),
            ..Row::default()
        });
    }

    let actual_score = after.score - before_score;
    let actual_money = after.money as i64 - before_money as i64;

    let score_ok = if prediction.exact && prediction.triggers == 0 {
        score_delta_matches(before_score, prediction.score, actual_score)
    } else {
        score_delta_in_range(
            before_score,
            actual_score,
            prediction.min_score,
            prediction.max_score,
        )
    };
    let money_ok = if prediction.exact && prediction.triggers == 0 {
        prediction.money_delta == actual_money as f64
    } else {
        true
    };

    if !score_ok || !money_ok {
        eprintln!(
            "TRACE mismatch {}: predicted {:.1} ({}..{}) actual {}",
            scenario.name,
            prediction.score,
            prediction.min_score,
            prediction.max_score,
            actual_score
        );
        eprintln!(
            "  played: {:?}",
            played.iter().map(card_display).collect::<Vec<_>>()
        );
        for joker in &game.jokers {
            eprintln!(
                "  joker {} edition={:?} state={:?}",
                joker.id(),
                joker.edition(),
                joker.state()
            );
        }
        if let Ok(made) = SelectHand::new(played.clone()).best_hand_with_rules(game.hand_rules()) {
            let mut trace_game = game.clone();
            let (trace_score, trace) = trace_game.calc_score_traced(made);
            eprintln!("  sim trace score={trace_score}");
            for step in &trace.0 {
                eprintln!(
                    "    {} (chips {} mult {})",
                    step.describe(),
                    step.chips_after,
                    step.mult_value_after()
                );
            }
        }
    }

    let status = if score_ok && money_ok {
        if prediction.exact && prediction.triggers == 0 {
            "OK".to_string()
        } else {
            "OK(range)".to_string()
        }
    } else if score_ok {
        "MONEY_DIFF".to_string()
    } else {
        "MISMATCH".to_string()
    };

    Ok(Row {
        name: scenario.name.clone(),
        status,
        prediction: Some((
            prediction.score,
            prediction.min_score,
            prediction.max_score,
            prediction.money_delta,
            prediction.triggers,
        )),
        actual_score,
        actual_money,
        detail: String::new(),
        ..Row::default()
    })
}

fn suit_key(suit: Suit) -> &'static str {
    match suit {
        Suit::Spade => "S",
        Suit::Club => "C",
        Suit::Heart => "H",
        Suit::Diamond => "D",
    }
}

fn value_key(value: Value) -> &'static str {
    match value {
        Value::Two => "2",
        Value::Three => "3",
        Value::Four => "4",
        Value::Five => "5",
        Value::Six => "6",
        Value::Seven => "7",
        Value::Eight => "8",
        Value::Nine => "9",
        Value::Ten => "T",
        Value::Jack => "J",
        Value::Queen => "Q",
        Value::King => "K",
        Value::Ace => "A",
    }
}

fn selector_matches(game: &Game, selector: &SelectorValue, card: &Card) -> bool {
    if card.enhancement == Some(Enhancement::Stone) {
        return false;
    }
    match selector {
        SelectorValue::Suit(suit) => game.matches_suit(card, *suit),
        SelectorValue::Value(value) => card.value == *value,
        SelectorValue::RankSuit(value, suit) => {
            card.value == *value && game.matches_suit(card, *suit)
        }
        SelectorValue::HandRank(_) => false,
    }
}

fn resolve_added_ids(added_ids: &[usize], offsets: &[usize]) -> MatrixResult<Vec<usize>> {
    offsets
        .iter()
        .map(|offset| {
            added_ids
                .get(*offset)
                .copied()
                .ok_or_else(|| format!("added card offset {offset} out of range").into())
        })
        .collect()
}

fn ids_to_indices(game: &Game, ids: &[usize]) -> MatrixResult<Vec<usize>> {
    let hand = game.available.cards();
    ids.iter()
        .map(|id| {
            hand.iter()
                .position(|card| card.id == *id)
                .ok_or_else(|| format!("card id {id} is not in hand").into())
        })
        .collect()
}

/// Index of the first card in the live hand matching `predicate`.
fn first_matching_index(game: &Game, predicate: impl Fn(&Card) -> bool) -> Option<usize> {
    game.available
        .cards()
        .iter()
        .position(|card| predicate(card))
}

fn first_face_index(game: &Game) -> Option<usize> {
    first_matching_index(game, Card::is_face_card)
}

fn first_hidden_index(game: &Game) -> Option<usize> {
    first_matching_index(game, |card| game.is_card_hidden(card.id))
}

/// First pack on a shop shelf that the current money can buy, using the same
/// discount the client applies. `None` outside a shop or when nothing is
/// affordable.
fn first_affordable_pack(game: &Game) -> Option<usize> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .packs
        .iter()
        .position(|offer| offer.effective_cost(discount) <= game.money)
}

/// First affordable, unowned voucher.
fn first_affordable_voucher(game: &Game) -> Option<usize> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    game.shop
        .vouchers
        .iter()
        .position(|offer| !offer.owned && offer.effective_cost(0) <= game.money)
}

/// First affordable consumable, when a consumable slot is free.
fn first_affordable_consumable(game: &Game) -> Option<usize> {
    if !matches!(game.stage, Stage::Shop()) || game.consumables.len() >= game.consumable_slots() {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .consumables
        .iter()
        .position(|offer| offer.effective_cost(discount) <= game.money)
}

/// First affordable playing card on the shop shelf.
fn first_affordable_playing_card(game: &Game) -> Option<usize> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .cards
        .iter()
        .position(|offer| offer.effective_cost(discount) <= game.money)
}

/// First owned joker that can be sold (eternal jokers cannot).
fn first_sellable_joker(game: &Game) -> Option<usize> {
    game.jokers
        .iter()
        .position(|joker| !joker.stickers().eternal)
}

/// First owned consumable, if any.
fn first_owned_consumable(game: &Game) -> Option<usize> {
    (!game.consumables.is_empty()).then_some(0)
}

/// Whether the shop can pay for another reroll. Free rerolls (Chaos tag,
/// Reroll Surplus) do not touch the price.
fn can_reroll(game: &Game) -> bool {
    matches!(game.stage, Stage::Shop())
        && (game.free_rerolls > 0 || game.available_money() >= game.reroll_cost as i64)
}

/// Whether a consumable purchase would have a slot to land in.
fn has_free_consumable_slot(game: &Game) -> bool {
    game.consumables.len() < game.consumable_slots()
}

/// First owned consumable whose target requirement fits the current hand.
/// Returns the consumable index and the hand indices to target.
fn first_usable_consumable(game: &Game) -> Option<(usize, Vec<usize>)> {
    let hand_len = game.available.cards().len();
    game.consumables
        .iter()
        .enumerate()
        .find_map(|(index, item)| {
            let (min, _) = consumable_target_range(item);
            if min > 0 && !matches!(game.stage, Stage::Blind(_)) {
                return None;
            }
            if min > hand_len {
                return None;
            }
            Some((index, (0..min).collect()))
        })
}

/// First open-pack card that needs targets, plus hand indices that satisfy
/// its minimum target count.
fn first_target_pack_pick(game: &Game) -> Option<(usize, Vec<usize>)> {
    let hand_len = game.available.cards().len();
    game.open_pack
        .as_ref()?
        .contents
        .iter()
        .enumerate()
        .find_map(|(index, content)| {
            let (min, _) = pack_content_targets(content);
            if min == 0 || min > hand_len {
                return None;
            }
            Some((index, (0..min).collect()))
        })
}

/// Target range of an open pack's content, mirroring `MacroAction`'s rules.
fn pack_content_targets(content: &PackContent) -> (usize, usize) {
    match content {
        PackContent::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets()),
        PackContent::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets()),
        _ => (0, 0),
    }
}

/// First open-pack card that needs no targets.
fn first_pickable_pack_content(game: &Game) -> Option<usize> {
    game.open_pack
        .as_ref()?
        .contents
        .iter()
        .position(|content| pack_content_targets(content) == (0, 0))
}

/// Cards a play-like step will play, for pre-step score prediction.
fn step_play_cards(step: &Step, live: &Game) -> Option<Vec<Card>> {
    let cards = live.available.cards();
    match step {
        Step::PlayIndices(indices) => Some(
            indices
                .iter()
                .filter_map(|index| cards.get(*index).copied())
                .collect(),
        ),
        Step::PlayFirstFace => first_face_index(live).map(|index| vec![cards[index]]),
        Step::PlayFirstHidden => first_hidden_index(live).map(|index| vec![cards[index]]),
        _ => None,
    }
}

/// A dynamic step's eligibility is checked before it runs. When either side
/// lacks the item the step needs, the row is an explicit SKIP rather than a
/// fake parity claim or an error.
fn step_skip_reason(step: &Step, live: &Game, sim: &Game) -> Option<String> {
    fn missing(live_ready: bool, sim_ready: bool, what: &str) -> Option<String> {
        match (live_ready, sim_ready) {
            (true, true) => None,
            (false, true) => Some(format!("no {what} on the live side")),
            (true, false) => Some(format!("no {what} on the sim side")),
            (false, false) => Some(format!("no {what} on either side")),
        }
    }

    match step {
        Step::BuyFirstAffordablePack => missing(
            first_affordable_pack(live).is_some(),
            first_affordable_pack(sim).is_some(),
            "affordable pack",
        ),
        Step::BuyFirstVoucher => missing(
            first_affordable_voucher(live).is_some(),
            first_affordable_voucher(sim).is_some(),
            "affordable voucher",
        ),
        Step::BuyFirstConsumable => missing(
            first_affordable_consumable(live).is_some(),
            first_affordable_consumable(sim).is_some(),
            "affordable consumable (or a free consumable slot)",
        ),
        Step::BuyFirstPlayingCard => {
            if live.shop.cards.is_empty() && sim.shop.cards.is_empty() {
                return Some(
                    "vanilla shops stock no playing cards without the Magic Trick voucher"
                        .to_string(),
                );
            }
            missing(
                first_affordable_playing_card(live).is_some(),
                first_affordable_playing_card(sim).is_some(),
                "affordable playing card",
            )
        }
        Step::SellFirstJoker => missing(
            first_sellable_joker(live).is_some(),
            first_sellable_joker(sim).is_some(),
            "sellable joker",
        ),
        Step::SellFirstConsumable => missing(
            first_owned_consumable(live).is_some(),
            first_owned_consumable(sim).is_some(),
            "consumable to sell",
        ),
        Step::UseFirstConsumable => missing(
            first_usable_consumable(live).is_some(),
            first_usable_consumable(sim).is_some(),
            "usable consumable with valid hand targets",
        ),
        Step::PickTargetPackCard => {
            if !matches!(live.stage, Stage::PackOpen()) || !matches!(sim.stage, Stage::PackOpen()) {
                return Some("no open pack on both sides".to_string());
            }
            if live.available.cards().is_empty() || sim.available.cards().is_empty() {
                return Some(
                    "open pack has no hand target (the client only exposes a hand in SELECTING_HAND)"
                        .to_string(),
                );
            }
            missing(
                first_target_pack_pick(live).is_some(),
                first_target_pack_pick(sim).is_some(),
                "target-bearing pack card with valid hand targets",
            )
        }
        _ => None,
    }
}

async fn play_and_check(bot: &BalatroBot, live: &mut Game, ids: &[usize]) -> MatrixResult<()> {
    let indices = ids_to_indices(live, ids)?;
    let hand = live.available.cards();
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    let prediction = live.calc_score_pure(&cards).ok_or("illegal exotic play")?;
    let before_score = live.score;
    let before_money = live.available_money();
    let after = bot.play_hand(&indices).await?;

    if !matches!(after.stage, Stage::PostBlind()) {
        let actual_score = after.score - before_score;
        let actual_money = after.available_money() - before_money;
        let score_ok = if prediction.exact && prediction.triggers == 0 {
            score_delta_matches(before_score, prediction.score, actual_score)
        } else {
            score_delta_in_range(
                before_score,
                actual_score,
                prediction.min_score,
                prediction.max_score,
            )
        };
        let money_ok = if prediction.exact && prediction.triggers == 0 {
            prediction.money_delta == actual_money as f64
        } else {
            true
        };
        if !score_ok || !money_ok {
            return Err(format!(
                "play mismatch: score {}..{} expected, got {}; money {:+} expected, got {:+}",
                prediction.min_score,
                prediction.max_score,
                actual_score,
                prediction.money_delta,
                actual_money
            )
            .into());
        }
    }

    *live = after;
    Ok(())
}

async fn execute_step(
    bot: &BalatroBot,
    step: &Step,
    live: &mut Game,
    sim: &mut Game,
    added_ids: &[usize],
) -> MatrixResult<()> {
    match step {
        Step::PlayAdded(offsets) => {
            let ids = resolve_added_ids(added_ids, offsets)?;
            play_and_check(bot, live, &ids).await?;
            sim.apply_live_action(LiveAction::Play(ids))?;
        }
        Step::PlayIndices(indices) => {
            let cards = live.available.cards();
            let ids: Vec<usize> = indices
                .iter()
                .map(|index| {
                    cards
                        .get(*index)
                        .map(|card| card.id)
                        .ok_or_else(|| format!("play index {index} out of range"))
                })
                .collect::<Result<_, _>>()?;
            play_and_check(bot, live, &ids).await?;
            sim.apply_live_action(LiveAction::Play(ids))?;
        }
        Step::PlayForcedPlus(indices) => {
            let cards = live.available.cards();
            let forced = live
                .forced_card_id
                .ok_or("Cerulean Bell has no live forced card")?;
            let forced_index = cards
                .iter()
                .position(|card| card.id == forced)
                .ok_or("forced card is not in the live hand")?;
            let mut indices = indices.clone();
            if !indices.contains(&forced_index) {
                indices.push(forced_index);
            }
            if indices.len() < 2 {
                if let Some(other) = (0..cards.len()).find(|index| !indices.contains(index)) {
                    indices.push(other);
                }
            }
            let ids: Vec<usize> = indices
                .iter()
                .map(|index| {
                    cards
                        .get(*index)
                        .map(|card| card.id)
                        .ok_or_else(|| format!("play index {index} out of range"))
                })
                .collect::<Result<_, _>>()?;
            play_and_check(bot, live, &ids).await?;
            sim.apply_live_action(LiveAction::Play(ids))?;
        }
        Step::PlayFirstFace => {
            let index = first_face_index(live).ok_or("no face card in the live hand")?;
            let card = live.available.cards()[index];
            play_and_check(bot, live, &[card.id]).await?;
            sim.apply_live_action(LiveAction::Play(vec![card.id]))?;
        }
        Step::PlayFirstHidden => {
            let index = first_hidden_index(live).ok_or("no hidden card in the live hand")?;
            let card = live.available.cards()[index];
            play_and_check(bot, live, &[card.id]).await?;
            sim.apply_live_action(LiveAction::Play(vec![card.id]))?;
        }
        Step::DiscardFirstFace => {
            let index = first_face_index(live).ok_or("no face card in the live hand")?;
            let card = live.available.cards()[index];
            *live = bot.discard_hand(&[index]).await?;
            sim.apply_live_action(LiveAction::Discard(vec![card.id]))?;
        }
        Step::SetMoney(money) => {
            *live = bot.set(json!({ "money": money })).await?;
            sim.money = (*money).max(0) as usize;
            sim.debt = (-*money).max(0) as usize;
        }
        Step::MirrorLiveCards => {
            // The client's hook-discard stream is not seed-reproducible, so
            // only the card zones are mirrored. Score, money, discard count,
            // and boss state stay the simulator's own.
            sim.available = live.available.clone();
            sim.deck = live.deck.clone();
            sim.discarded = live.discarded.clone();
        }
        Step::SellJoker(index) => {
            // The client's disable event lands a frame after the sale
            // response; re-read until the boss flag catches up.
            sim.apply_live_action(LiveAction::SellJoker(*index))?;
            bot.sell_joker(*index).await?;
            *live = bot.get_gamestate().await?;
            for _ in 0..5 {
                if live.boss_disabled_by_sale() == sim.boss_disabled_by_sale() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                *live = bot.get_gamestate().await?;
            }
        }
        Step::DiscardAdded(offsets) => {
            let ids = resolve_added_ids(added_ids, offsets)?;
            let indices = ids_to_indices(live, &ids)?;
            *live = bot.discard_hand(&indices).await?;
            sim.apply_live_action(LiveAction::Discard(ids))?;
        }
        Step::DiscardFirst => {
            let Some(live_card) = live.available.cards().first().copied() else {
                return Err("no cards to discard".into());
            };
            let Some(sim_card) = sim.available.cards().first().copied() else {
                return Err("sim has no cards to discard".into());
            };
            let indices = ids_to_indices(live, &[live_card.id])?;
            *live = bot.discard_hand(&indices).await?;
            sim.apply_live_action(LiveAction::Discard(vec![sim_card.id]))?;
        }
        Step::AddSelectorCards { key, count } => {
            let selector = live
                .jokers
                .iter()
                .find(|joker| joker.id() == *key)
                .and_then(|joker| joker.state().selector)
                .ok_or_else(|| format!("{key} has no live selector"))?;
            let keys: Vec<String> = match selector {
                SelectorValue::Suit(suit) => ["A", "K", "Q", "J", "9"]
                    .into_iter()
                    .take(*count)
                    .map(|rank| format!("{}_{rank}", suit_key(suit)))
                    .collect(),
                SelectorValue::Value(value) => ["H", "D", "C", "S"]
                    .into_iter()
                    .take(*count)
                    .map(|suit| format!("{suit}_{}", value_key(value)))
                    .collect(),
                SelectorValue::RankSuit(value, suit) => (0..*count)
                    .map(|_| format!("{}_{}", suit_key(suit), value_key(value)))
                    .collect(),
                SelectorValue::HandRank(_) => {
                    return Err(format!("{key} uses a hand-rank selector").into());
                }
            };
            for key in keys {
                *live = bot
                    .add(json!({ "key": key, "enhancement": "BONUS" }))
                    .await?;
                let mut added =
                    card_from_key(&key).ok_or_else(|| format!("invalid added card key {key}"))?;
                added.enhancement = Some(Enhancement::Bonus);
                let mut cards: Vec<(Card, bool)> = sim
                    .available
                    .cards()
                    .into_iter()
                    .map(|card| (card, false))
                    .collect();
                cards.push((added, false));
                sim.available = Available::from_cards(cards);
            }
        }
        Step::DiscardSelectorCards { key, count } => {
            let selector = live
                .jokers
                .iter()
                .find(|joker| joker.id() == *key)
                .and_then(|joker| joker.state().selector)
                .ok_or_else(|| format!("{key} has no live selector"))?;
            let hand = live.available.cards();
            let matching: Vec<(usize, usize)> = hand
                .iter()
                .enumerate()
                .filter(|(_, card)| selector_matches(live, &selector, card))
                .map(|(index, card)| (index, card.id))
                .take(*count)
                .collect();
            if matching.len() < *count {
                return Err(format!(
                    "{key} found {} matching cards, needed {count}",
                    matching.len()
                )
                .into());
            }
            let indices: Vec<usize> = matching.iter().map(|(index, _)| *index).collect();
            let sim_hand = sim.available.cards();
            let sim_matching: Vec<(usize, usize)> = sim_hand
                .iter()
                .enumerate()
                .filter(|(_, card)| selector_matches(sim, &selector, card))
                .map(|(index, card)| (index, card.id))
                .take(*count)
                .collect();
            if sim_matching.len() < *count {
                return Err(format!(
                    "{key} sim found {} matching cards, needed {count}",
                    sim_matching.len()
                )
                .into());
            }
            let sim_ids: Vec<usize> = sim_matching.iter().map(|(_, id)| *id).collect();
            *live = bot.discard_hand(&indices).await.map_err(|error| {
                format!(
                    "live discard failed: {error}; hand={:?}",
                    hand.iter().map(|card| card.id).collect::<Vec<_>>()
                )
            })?;
            sim.apply_live_action(LiveAction::Discard(sim_ids))
                .map_err(|error| format!("sim discard failed: {error}"))?;
        }
        Step::ClearBlind => {
            let target = live.required_score();
            let Some(first) = live.available.cards().first().copied() else {
                return Err("no cards to clear the blind".into());
            };
            // This is a synthetic fast-forward, not a draw-fidelity test. A
            // second clear in the same row can follow different shuffles, so
            // mirror the live pre-play card zones before replaying the play.
            let live_hand = live.available.clone();
            let live_deck = live.deck.clone();
            let live_discarded = live.discarded.clone();
            *live = bot
                .set(json!({
                    "money": 0,
                    "chips": (target - 1.0).max(0.0),
                    "hands": 4,
                    "discards": 4,
                }))
                .await?;
            *live = bot.play_hand(&[0]).await?;
            sim.available = live_hand;
            sim.deck = live_deck;
            sim.discarded = live_discarded;
            sim.money = 0;
            sim.debt = 0;
            sim.score = (target - 1.0).max(0.0);
            sim.plays = 4;
            sim.discards_remaining = 4;
            sim.apply_live_action(LiveAction::Play(vec![first.id]))?;
        }
        Step::CashOut => {
            *live = bot.cash_out().await?;
            sim.apply_live_action(LiveAction::CashOut)?;
        }
        Step::NextRound => {
            *live = bot.next_round().await?;
            sim.apply_live_action(LiveAction::NextRound)?;
        }
        Step::SelectBlind => {
            *live = bot.select_blind().await?;
            sim.apply_live_action(LiveAction::SelectNextBlind)?;
        }
        Step::Micro => {
            let config = Config::load()
                .map(|config| config.micro)
                .unwrap_or_default();
            let plan = Micro::with_config(config).decide(live);
            println!(
                "      plan: play={} fallback={:?} hand_order={:?} order={:?} p={:?} cash={:?}",
                plan.play_count,
                plan.fallback_play,
                plan.hand_order,
                plan.joker_order,
                plan.p_clear,
                plan.expected_cash
            );

            if let Some(order) = &plan.joker_order {
                *live = bot
                    .rearrange_jokers(order)
                    .await
                    .map_err(|error| format!("rearrange jokers {order:?}: {error}"))?;
                // The client may mint new ids on rearrange; mirror the result.
                sim.jokers = live.jokers.clone();
                sim.register_jokers();
            }

            let mut hand_order_applied = false;
            if let Some(order) = &plan.hand_order {
                *live = bot
                    .rearrange_hand(order)
                    .await
                    .map_err(|error| format!("rearrange hand {order:?}: {error}"))?;
                // Mirror the live hand; the client may mint new card ids.
                sim.available = Available::from_cards(
                    live.available
                        .cards()
                        .into_iter()
                        .map(|card| (card, false))
                        .collect(),
                );
                hand_order_applied = true;
            }

            match &plan.action {
                MicroAction::Play => {
                    let indices: Vec<usize> = if hand_order_applied {
                        (0..plan.play_count).collect()
                    } else {
                        plan.fallback_play.clone()
                    };
                    let cards = live.available.cards();
                    let ids: Vec<usize> = indices
                        .iter()
                        .map(|index| {
                            cards
                                .get(*index)
                                .map(|card| card.id)
                                .ok_or_else(|| format!("planner play index {index} out of range"))
                        })
                        .collect::<Result<_, _>>()?;

                    println!(
                        "      sim kings={} sim hand={:?} predicted={:?}",
                        sim.available
                            .cards()
                            .iter()
                            .filter(|card| card.value == Value::King)
                            .count(),
                        sim.available
                            .cards()
                            .iter()
                            .map(card_display)
                            .collect::<Vec<_>>(),
                        plan.predicted
                            .as_ref()
                            .map(|prediction| (prediction.score, prediction.min_score))
                    );
                    let before_score = live.score;
                    let before_money = live.money as i64;
                    *live = bot
                        .play_hand(&indices)
                        .await
                        .map_err(|error| format!("live play {indices:?}: {error}"))?;
                    sim.apply_live_action(LiveAction::Play(ids.clone()))
                        .map_err(|error| format!("sim play {ids:?}: {error}"))?;

                    if !matches!(live.stage, Stage::PostBlind())
                        && let Some(prediction) = &plan.predicted
                    {
                        let actual_score = live.score - before_score;
                        let actual_money = live.money as i64 - before_money;
                        let score_ok = if prediction.exact && prediction.triggers == 0 {
                            score_delta_matches(before_score, prediction.score, actual_score)
                        } else {
                            score_delta_in_range(
                                before_score,
                                actual_score,
                                prediction.min_score,
                                prediction.max_score,
                            )
                        };
                        let money_ok = (!prediction.exact || prediction.triggers != 0)
                            || (prediction.money_delta - actual_money as f64).abs() < 1e-6;
                        if !score_ok || !money_ok {
                            return Err(format!(
                                "planner mismatch: predicted {:.2} ({}..{}) / {:+.2}$, actual {actual_score} / {actual_money:+}$",
                                prediction.score,
                                prediction.min_score,
                                prediction.max_score,
                                prediction.money_delta
                            )
                            .into());
                        }
                    }
                }
                MicroAction::Discard(indices) => {
                    let cards = live.available.cards();
                    let ids: Vec<usize> = indices.iter().map(|index| cards[*index].id).collect();
                    *live = bot
                        .discard_hand(indices)
                        .await
                        .map_err(|error| format!("live discard {indices:?}: {error}"))?;
                    sim.apply_live_action(LiveAction::Discard(ids.clone()))
                        .map_err(|error| format!("sim discard {ids:?}: {error}"))?;
                }
            }
        }
        Step::Macro(action) => {
            // Validate against the simulator first so a bad plan cannot
            // partially mutate the live client.
            action.execute_sim(sim)?;
            let after = action.execute_live(bot, live).await?;
            *live = after;
        }
        Step::ShopPolicy => {
            // Each side shops its own shelf: the RNG is not seed-identical, so
            // matching indices would buy different items. The policy itself is
            // the same, and the post-shop economy is compared as a
            // distributional field by `run_macro`.
            for _ in 0..64 {
                let sim_next = shop_action(sim);
                let live_next = shop_action(live);
                if sim_next.is_none() && live_next.is_none() {
                    break;
                }
                if let Some(action) = sim_next {
                    action.execute_sim(sim)?;
                }
                if let Some(action) = live_next {
                    let after = action.execute_live(bot, live).await?;
                    *live = after;
                }
            }
            if matches!(sim.stage, Stage::Shop()) {
                MacroAction::LeaveShop.execute_sim(sim)?;
            }
            if matches!(live.stage, Stage::Shop()) {
                let after = MacroAction::LeaveShop.execute_live(bot, live).await?;
                *live = after;
            }
        }
        Step::BuyFirstAffordablePack => {
            let sim_index =
                first_affordable_pack(sim).ok_or("no affordable pack on the sim shelf")?;
            let live_index =
                first_affordable_pack(live).ok_or("no affordable pack on the live shelf")?;
            MacroAction::BuyPack(sim_index).execute_sim(sim)?;
            let after = MacroAction::BuyPack(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::BuyFirstVoucher => {
            let sim_index =
                first_affordable_voucher(sim).ok_or("no affordable voucher on the sim shelf")?;
            let live_index =
                first_affordable_voucher(live).ok_or("no affordable voucher on the live shelf")?;
            MacroAction::BuyVoucher(sim_index).execute_sim(sim)?;
            let after = MacroAction::BuyVoucher(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::BuyFirstConsumable => {
            let sim_index = first_affordable_consumable(sim)
                .ok_or("no affordable consumable on the sim shelf")?;
            let live_index = first_affordable_consumable(live)
                .ok_or("no affordable consumable on the live shelf")?;
            MacroAction::BuyConsumable(sim_index).execute_sim(sim)?;
            let after = MacroAction::BuyConsumable(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::BuyFirstPlayingCard => {
            let sim_index = first_affordable_playing_card(sim)
                .ok_or("no affordable playing card on the sim shelf")?;
            let live_index = first_affordable_playing_card(live)
                .ok_or("no affordable playing card on the live shelf")?;
            MacroAction::BuyPlayingCard(sim_index).execute_sim(sim)?;
            let after = MacroAction::BuyPlayingCard(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::SellFirstJoker => {
            let sim_index = first_sellable_joker(sim).ok_or("no sellable joker on the sim side")?;
            let live_index =
                first_sellable_joker(live).ok_or("no sellable joker on the live side")?;
            MacroAction::SellJoker(sim_index).execute_sim(sim)?;
            let after = MacroAction::SellJoker(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::SellFirstConsumable => {
            let sim_index =
                first_owned_consumable(sim).ok_or("no consumable to sell on the sim side")?;
            let live_index =
                first_owned_consumable(live).ok_or("no consumable to sell on the live side")?;
            MacroAction::SellConsumable(sim_index).execute_sim(sim)?;
            let after = MacroAction::SellConsumable(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::UseFirstConsumable => {
            let (sim_index, sim_targets) =
                first_usable_consumable(sim).ok_or("no usable consumable on the sim side")?;
            let (live_index, live_targets) =
                first_usable_consumable(live).ok_or("no usable consumable on the live side")?;
            MacroAction::UseConsumable {
                index: sim_index,
                targets: sim_targets,
            }
            .execute_sim(sim)?;
            let after = MacroAction::UseConsumable {
                index: live_index,
                targets: live_targets,
            }
            .execute_live(bot, live)
            .await?;
            *live = after;
        }
        Step::PickTargetPackCard => {
            let (sim_index, sim_targets) =
                first_target_pack_pick(sim).ok_or("no target-bearing pack card on the sim side")?;
            let (live_index, live_targets) = first_target_pack_pick(live)
                .ok_or("no target-bearing pack card on the live side")?;
            MacroAction::PickPackCard {
                index: sim_index,
                targets: sim_targets,
            }
            .execute_sim(sim)?;
            let after = MacroAction::PickPackCard {
                index: live_index,
                targets: live_targets,
            }
            .execute_live(bot, live)
            .await?;
            *live = after;
            if matches!(sim.stage, Stage::PackOpen()) {
                MacroAction::SkipPack.execute_sim(sim)?;
            }
            if matches!(live.stage, Stage::PackOpen()) {
                let after = MacroAction::SkipPack.execute_live(bot, live).await?;
                *live = after;
            }
        }
        Step::AddJoker(key) => {
            let joker = Jokers::from_id(key).ok_or_else(|| format!("unknown joker {key}"))?;
            *live = bot.add(json!({ "key": key })).await?;
            sim.jokers.push(joker);
            sim.register_jokers();
        }
        Step::AddConsumable(key) => {
            let consumable =
                Consumable::from_id(key).ok_or_else(|| format!("unknown consumable {key}"))?;
            *live = bot.add(json!({ "key": key })).await?;
            sim.consumables.push(consumable);
        }
        Step::PickFirstPack => {
            // Prefer a card that needs no targets so the pick has a
            // deterministic effect. Fall back to skipping the pack, and skip
            // any remaining pick on a Mega pack so both sides return to Shop.
            match first_pickable_pack_content(sim) {
                Some(index) => MacroAction::PickPackCard {
                    index,
                    targets: Vec::new(),
                }
                .execute_sim(sim)?,
                None => MacroAction::SkipPack.execute_sim(sim)?,
            }
            if matches!(sim.stage, Stage::PackOpen()) {
                MacroAction::SkipPack.execute_sim(sim)?;
            }

            match first_pickable_pack_content(live) {
                Some(index) => {
                    let after = MacroAction::PickPackCard {
                        index,
                        targets: Vec::new(),
                    }
                    .execute_live(bot, live)
                    .await?;
                    *live = after;
                }
                None => {
                    let after = MacroAction::SkipPack.execute_live(bot, live).await?;
                    *live = after;
                }
            }
            if matches!(live.stage, Stage::PackOpen()) {
                let after = MacroAction::SkipPack.execute_live(bot, live).await?;
                *live = after;
            }
        }
        Step::SkipPack => {
            MacroAction::SkipPack.execute_sim(sim)?;
            let after = MacroAction::SkipPack.execute_live(bot, live).await?;
            *live = after;
        }
        Step::Wait(ms) => {
            sleep(Duration::from_millis(*ms)).await;
        }
        Step::Refresh => {
            *live = bot.get_gamestate().await?;
        }
    }
    Ok(())
}

fn card_signature(card: &Card) -> String {
    format!(
        "{:?}|{:?}|{:?}|{:?}|{:?}|{}",
        card.value, card.suit, card.enhancement, card.edition, card.seal, card.bonus_chips
    )
}

fn card_multiset(game: &Game) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for card in game
        .available
        .cards()
        .into_iter()
        .chain(game.deck.cards())
        .chain(game.discarded.iter().copied())
    {
        *map.entry(card_signature(&card)).or_insert(0) += 1;
    }
    map
}

fn joker_rarity_counts(game: &Game) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for joker in &game.jokers {
        *map.entry(format!("{:?}", joker.rarity())).or_insert(0) += 1;
    }
    map
}

fn consumable_type_counts(game: &Game) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for consumable in game
        .consumables
        .iter()
        .chain(game.negative_consumables.iter())
    {
        *map.entry(consumable.type_label().to_string()).or_insert(0) += 1;
    }
    map
}

fn stone_count(game: &Game) -> usize {
    game.available
        .cards()
        .into_iter()
        .chain(game.deck.cards())
        .chain(game.discarded.iter().copied())
        .filter(|card| card.enhancement == Some(Enhancement::Stone))
        .count()
}

fn seal_count(game: &Game) -> usize {
    game.available
        .cards()
        .into_iter()
        .chain(game.deck.cards())
        .chain(game.discarded.iter().copied())
        .filter(|card| card.seal.is_some())
        .count()
}

fn hidden_hand_ids(game: &Game) -> Vec<usize> {
    let mut ids: Vec<usize> = game
        .available
        .cards()
        .into_iter()
        .filter(|card| game.is_card_hidden(card.id))
        .map(|card| card.id)
        .collect();
    ids.sort_unstable();
    ids
}

/// Which macro fields may diverge after a step because the live client and
/// the simulator draw from different shop/pack RNG streams.
#[derive(Clone, Copy)]
struct MacroFlags {
    ante: bool,
    money: bool,
    inventory: bool,
    shop: bool,
    open_pack: bool,
    reroll_cost: bool,
}

impl MacroFlags {
    const ALL: Self = Self {
        ante: true,
        money: true,
        inventory: true,
        shop: true,
        open_pack: true,
        reroll_cost: true,
    };

    fn for_step(step: &Step) -> Self {
        let mut flags = Self::ALL;
        match step {
            Step::ShopPolicy => {
                flags.money = false;
                flags.inventory = false;
                flags.shop = false;
                flags.open_pack = false;
            }
            Step::BuyFirstAffordablePack => {
                flags.money = false;
                flags.shop = false;
            }
            Step::BuyFirstVoucher => {
                // Voucher identity is distributional. Hieroglyph/Petroglyph
                // move the ante and Reroll Surplus/Glut move the reroll price,
                // so those fields cannot be hard after a shelf purchase.
                flags.ante = false;
                flags.reroll_cost = false;
                flags.money = false;
                flags.shop = false;
            }
            Step::BuyFirstConsumable | Step::BuyFirstPlayingCard => {
                flags.money = false;
                flags.shop = false;
            }
            Step::PickFirstPack | Step::SkipPack | Step::PickTargetPackCard => {
                flags.money = false;
                flags.inventory = false;
                flags.shop = false;
                flags.open_pack = false;
            }
            Step::Macro(action) => match action {
                MacroAction::BuyJoker(_)
                | MacroAction::BuyConsumable(_)
                | MacroAction::BuyVoucher(_)
                | MacroAction::BuyPlayingCard(_)
                | MacroAction::BuyPack(_) => {
                    flags.money = false;
                    flags.inventory = false;
                    flags.shop = false;
                }
                MacroAction::Reroll | MacroAction::LeaveShop => {
                    // The price and the money spent are deterministic; the
                    // shelf contents are re-rolled.
                    flags.shop = false;
                }
                MacroAction::CashOut => {
                    // Cashing out generates the shop.
                    flags.shop = false;
                }
                MacroAction::PickPackCard { .. } => {
                    flags.money = false;
                    flags.inventory = false;
                    flags.shop = false;
                    flags.open_pack = false;
                }
                MacroAction::SkipPack => {
                    flags.shop = false;
                    flags.open_pack = false;
                }
                MacroAction::SelectBlind(_)
                | MacroAction::SkipBlind(_)
                | MacroAction::SellJoker(_)
                | MacroAction::SellConsumable(_)
                | MacroAction::UseConsumable { .. } => {}
            },
            Step::CashOut => flags.shop = false,
            _ => {}
        }
        flags
    }
}

/// Compare run-level state, splitting deterministic fields from fields that
/// depend on the live/sim shop or pack RNG streams.
///
/// Returns `(deterministic, distributional)`. A deterministic divergence is a
/// hard failure; a distributional one is reported but does not fail the row.
fn macro_diff(live: &Game, sim: &Game, flags: MacroFlags) -> (Vec<String>, Vec<String>) {
    let mut det = Vec::new();
    let mut dist = Vec::new();
    macro_rules! det_cmp {
        ($label:expr, $live:expr, $sim:expr) => {
            if $live != $sim {
                det.push(format!("{}: live {:?}, sim {:?}", $label, $live, $sim));
            }
        };
    }
    macro_rules! gated_cmp {
        ($flag:expr, $label:expr, $live:expr, $sim:expr) => {
            if $live != $sim {
                let message = format!("{}: live {:?}, sim {:?}", $label, $live, $sim);
                if $flag {
                    det.push(message);
                } else {
                    dist.push(message);
                }
            }
        };
    }

    // Blind progression and run counters.
    det_cmp!(
        "stage",
        format!("{:?}", live.stage),
        format!("{:?}", sim.stage)
    );
    gated_cmp!(
        flags.ante,
        "ante",
        format!("{:?}", live.ante_current),
        format!("{:?}", sim.ante_current)
    ); // `MacroAction::LeaveShop` runs the simulator's `next_round`, which bumps
    // `round` immediately. The client only bumps `G.GAME.round` when the next
    // blind is selected, so the two disagree by one while both sit at
    // BLIND_SELECT. Round is still checked in the shop/post-blind stages.
    let both_pre_blind =
        matches!(live.stage, Stage::PreBlind()) && matches!(sim.stage, Stage::PreBlind());
    if !both_pre_blind {
        det_cmp!("round", live.round, sim.round);
    } else {
        // At BLIND_SELECT the current-blind field is empty on the client, so
        // compare the on-deck blind instead. Older payloads are recovered from
        // the panes' SELECT status by the model import.
        det_cmp!(
            "next_blind",
            format!("{:?}", live.next_blind()),
            format!("{:?}", sim.next_blind())
        );
    }
    // At BLIND_SELECT the client exposes no CURRENT blind, so the imported
    // model is `None` while the simulator keeps the blind it just skipped.
    // The same happens in the shop and pack stages (the client has already
    // moved on). `stage`, `skips`, and the banked tag fields below carry the
    // select-state evidence instead.
    let blind_observable = matches!(live.stage, Stage::Blind(_) | Stage::PostBlind())
        && matches!(sim.stage, Stage::Blind(_) | Stage::PostBlind());
    if blind_observable {
        det_cmp!(
            "blind",
            format!("{:?}", live.blind),
            format!("{:?}", sim.blind)
        );
    }
    det_cmp!(
        "boss",
        format!("{:?}", live.current_boss),
        format!("{:?}", sim.current_boss)
    );
    det_cmp!("skips", live.skips, sim.skips);
    // `packs_skipped` and `rerolls_this_shop` are simulator-only counters the
    // client gamestate does not expose. They are deliberately not compared;
    // the derived money effects (Garbage/D6) are checked through `money` and
    // `reroll_cost` instead. `G.GAME.unused_discards` *is* exposed by the
    // current mod and drives the Garbage tag, so it is a hard field whenever
    // the observation carried it.
    if live.unused_discards_observed {
        det_cmp!("unused_discards", live.unused_discards, sim.unused_discards);
    }
    gated_cmp!(
        flags.reroll_cost,
        "reroll_cost",
        live.reroll_cost,
        sim.reroll_cost
    );
    det_cmp!("free_rerolls", live.free_rerolls, sim.free_rerolls);

    // Banked tags and the queued one-shot effects they produce.
    det_cmp!("tags", live.tags, sim.tags);
    det_cmp!("small_blind_tag", live.small_blind_tag, sim.small_blind_tag);
    det_cmp!("big_blind_tag", live.big_blind_tag, sim.big_blind_tag);
    det_cmp!(
        "next_shop_forced_rarities",
        live.next_shop_forced_rarities,
        sim.next_shop_forced_rarities
    );
    det_cmp!(
        "next_shop_free_initial",
        live.next_shop_free_initial,
        sim.next_shop_free_initial
    );
    det_cmp!(
        "next_shop_free_joker_editions",
        live.next_shop_free_joker_editions,
        sim.next_shop_free_joker_editions
    );
    det_cmp!(
        "next_shop_extra_vouchers",
        live.next_shop_extra_vouchers,
        sim.next_shop_extra_vouchers
    );
    det_cmp!(
        "next_shop_free_packs",
        live.next_shop_free_packs,
        sim.next_shop_free_packs
    );
    det_cmp!(
        "next_shop_free_rerolls",
        live.next_shop_free_rerolls,
        sim.next_shop_free_rerolls
    );
    det_cmp!(
        "next_shop_coupon",
        live.next_shop_coupon,
        sim.next_shop_coupon
    );
    det_cmp!(
        "next_round_hand_size_bonus",
        live.next_round_hand_size_bonus,
        sim.next_round_hand_size_bonus
    );

    // Economy and inventory counts. Purchases move these into the
    // distributional bucket because the shelves differ.
    gated_cmp!(flags.money, "money", live.money, sim.money);
    gated_cmp!(flags.money, "debt", live.debt, sim.debt);
    gated_cmp!(
        flags.inventory,
        "joker_count",
        live.jokers.len(),
        sim.jokers.len()
    );
    gated_cmp!(
        flags.inventory,
        "consumable_count",
        live.consumables.len() + live.negative_consumables.len(),
        sim.consumables.len() + sim.negative_consumables.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_joker_count",
        live.shop.jokers.len(),
        sim.shop.jokers.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_consumable_count",
        live.shop.consumables.len(),
        sim.shop.consumables.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_voucher_count",
        live.shop.vouchers.len(),
        sim.shop.vouchers.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_card_count",
        live.shop.cards.len(),
        sim.shop.cards.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_pack_count",
        live.shop.packs.len(),
        sim.shop.packs.len()
    );
    gated_cmp!(
        flags.open_pack,
        "open_pack",
        live.open_pack.is_some(),
        sim.open_pack.is_some()
    );

    // Identities are always distributional: even a healthy run can roll
    // different Jokers/consumables/packs from the same seed position.
    let live_joker_ids: Vec<String> = live
        .jokers
        .iter()
        .map(|joker| joker.id().to_string())
        .collect();
    let sim_joker_ids: Vec<String> = sim
        .jokers
        .iter()
        .map(|joker| joker.id().to_string())
        .collect();
    if live_joker_ids != sim_joker_ids {
        dist.push(format!(
            "joker_ids: live {:?}, sim {:?}",
            live_joker_ids, sim_joker_ids
        ));
    }
    let live_consumable_ids: Vec<String> = live
        .consumables
        .iter()
        .chain(live.negative_consumables.iter())
        .map(|consumable| consumable.id().to_string())
        .collect();
    let sim_consumable_ids: Vec<String> = sim
        .consumables
        .iter()
        .chain(sim.negative_consumables.iter())
        .map(|consumable| consumable.id().to_string())
        .collect();
    if live_consumable_ids != sim_consumable_ids {
        dist.push(format!(
            "consumable_ids: live {:?}, sim {:?}",
            live_consumable_ids, sim_consumable_ids
        ));
    }

    let live_shop = shop_identity(live);
    let sim_shop = shop_identity(sim);
    if live_shop != sim_shop {
        dist.push(format!(
            "shop_identity: live {:?}, sim {:?}",
            live_shop, sim_shop
        ));
    }

    if let (Some(live_pack), Some(sim_pack)) = (&live.open_pack, &sim.open_pack) {
        let live_pack_id = format!(
            "{}|{}|{}",
            live_pack.description,
            live_pack.picks_remaining,
            live_pack.contents.len()
        );
        let sim_pack_id = format!(
            "{}|{}|{}",
            sim_pack.description,
            sim_pack.picks_remaining,
            sim_pack.contents.len()
        );
        if live_pack_id != sim_pack_id {
            dist.push(format!(
                "open_pack_identity: live {live_pack_id}, sim {sim_pack_id}"
            ));
        }
    }

    (det, dist)
}

/// Identity of every shop shelf, used only for the distributional report.
/// Costs are omitted: they are already part of the deterministic money check
/// when a purchase happens.
fn shop_identity(
    game: &Game,
) -> (
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
) {
    let jokers = game
        .shop
        .jokers
        .iter()
        .map(|offer| offer.item.id().to_string())
        .collect();
    let consumables = game
        .shop
        .consumables
        .iter()
        .map(|offer| offer.item.id().to_string())
        .collect();
    let vouchers = game
        .shop
        .vouchers
        .iter()
        .map(|offer| format!("{:?}", offer.item))
        .collect();
    let cards = game
        .shop
        .cards
        .iter()
        .map(|offer| offer.item.id.to_string())
        .collect();
    let packs = game
        .shop
        .packs
        .iter()
        .map(|offer| format!("{:?}/{:?}", offer.item.category, offer.item.size))
        .collect();
    (jokers, consumables, vouchers, cards, packs)
}

fn diff_state(live: &Game, sim: &Game, policy: DiffPolicy) -> Vec<String> {
    if policy == DiffPolicy::Macro {
        return macro_diff(live, sim, MacroFlags::ALL).0;
    }
    let mut out = Vec::new();
    macro_rules! cmp {
        ($label:expr, $live:expr, $sim:expr) => {
            if $live != $sim {
                out.push(format!("{}: live {:?}, sim {:?}", $label, $live, $sim));
            }
        };
    }

    if matches!(policy, DiffPolicy::Boss | DiffPolicy::BossAction) {
        cmp!("current_boss", live.current_boss, sim.current_boss);
        cmp!(
            "required_score",
            live.required_score(),
            sim.required_score()
        );
        cmp!("plays", live.plays, sim.plays);
        cmp!("discards", live.discards_remaining, sim.discards_remaining);
        cmp!("forced_card_id", live.forced_card_id, sim.forced_card_id);
        if policy == DiffPolicy::BossAction {
            // Action rows must agree on the score and money the played hand
            // produced. `boss_triggered_this_hand` stays excluded because the
            // client gamestate does not expose it.
            cmp!("score", live.score, sim.score);
            cmp!("money", live.money, sim.money);
            cmp!("debt", live.debt, sim.debt);
            // The Fish/House/Mark hiding rules are deterministic, so the hand
            // must stay in sync. The Wheel rolls `pseudoseed('wheel')` per
            // draw in the client; its hidden set is distributionally but not
            // seed-equivalent, so it is excluded from the diff.
            if live.current_boss != Some(BossBlind::Wheel) {
                cmp!(
                    "hidden_hand_ids",
                    hidden_hand_ids(live),
                    hidden_hand_ids(sim)
                );
            }
        }
        // Amber Acorn's client shuffle is not seed-reproducible here, so
        // `run_boss` mirrors the live hidden set/order into the simulator for
        // this row. Comparing the id set still proves every Joker was flipped
        // face down at blind start; the order itself is never compared.
        if live.current_boss == Some(BossBlind::AmberAcorn) {
            let mut live_hidden: Vec<usize> = live.hidden_joker_ids().iter().copied().collect();
            live_hidden.sort_unstable();
            let mut sim_hidden: Vec<usize> = sim.hidden_joker_ids().iter().copied().collect();
            sim_hidden.sort_unstable();
            cmp!("hidden_joker_ids", live_hidden, sim_hidden);
        }
        if policy == DiffPolicy::Boss {
            cmp!(
                "boss_triggered_this_hand",
                live.boss_triggered_this_hand(),
                sim.boss_triggered_this_hand()
            );
        }
        let mut live_jokers: Vec<usize> = live.debuffed_joker_ids().iter().copied().collect();
        live_jokers.sort_unstable();
        let mut sim_jokers: Vec<usize> = sim.debuffed_joker_ids().iter().copied().collect();
        sim_jokers.sort_unstable();
        cmp!("debuffed_joker_ids", live_jokers, sim_jokers);
        cmp!(
            "boss_disabled_by_luchador",
            live.boss_disabled_by_luchador(),
            sim.boss_disabled_by_luchador()
        );
        cmp!(
            "boss_disabled_by_sale",
            live.boss_disabled_by_sale(),
            sim.boss_disabled_by_sale()
        );
        // The client only recomputes `most_played_poker_hand` at the end of a
        // boss round and starts the run with the "High Card" default. Before
        // any hand is recorded that value carries no signal, so compare only
        // once the run has real play counts.
        let has_recorded_plays =
            HandRank::iter().any(|rank| live.planetarium.level(rank).plays > 0);
        if has_recorded_plays {
            cmp!(
                "boss_start_most_played_hand",
                live.boss_start_most_played_hand,
                sim.boss_start_most_played_hand
            );
        }
        return out;
    }

    cmp!("money", live.money, sim.money);
    cmp!("debt", live.debt, sim.debt);
    let allow_random_side_effects = matches!(
        policy,
        DiffPolicy::Invariants(InvariantFlags {
            allow_random_side_effects: true,
            ..
        })
    );
    if policy != DiffPolicy::Economy {
        cmp!("score", live.score, sim.score);
        if !allow_random_side_effects {
            cmp!("plays", live.plays, sim.plays);
            cmp!("discards", live.discards_remaining, sim.discards_remaining);
        }
        cmp!(
            "blind",
            format!("{:?}", live.blind),
            format!("{:?}", sim.blind)
        );
    }
    cmp!(
        "stage",
        format!("{:?}", live.stage),
        format!("{:?}", sim.stage)
    );
    cmp!("round", live.round, sim.round);
    cmp!(
        "ante",
        format!("{:?}", live.ante_current),
        format!("{:?}", sim.ante_current)
    );
    cmp!(
        "boss",
        format!("{:?}", live.current_boss),
        format!("{:?}", sim.current_boss)
    );
    cmp!("joker_count", live.jokers.len(), sim.jokers.len());
    cmp!(
        "consumable_count",
        live.consumables.len() + live.negative_consumables.len(),
        sim.consumables.len() + sim.negative_consumables.len()
    );
    cmp!(
        "hand_count",
        live.available.cards().len(),
        sim.available.cards().len()
    );
    cmp!(
        "deck_count",
        live.deck.cards().len(),
        sim.deck.cards().len()
    );
    cmp!("discard_count", live.discarded.len(), sim.discarded.len());

    for rank in HandRank::iter() {
        cmp!(
            format!("hand_level[{rank:?}]"),
            live.planetarium.level(rank).level,
            sim.planetarium.level(rank).level
        );
    }

    if policy == DiffPolicy::Exact {
        cmp!("cards", card_multiset(live), card_multiset(sim));
        for (index, (live_joker, sim_joker)) in
            live.jokers.iter().zip(sim.jokers.iter()).enumerate()
        {
            cmp!(
                format!("joker[{index}].id"),
                live_joker.id(),
                sim_joker.id()
            );
            cmp!(
                format!("joker[{index}].edition"),
                format!("{:?}", live_joker.edition()),
                format!("{:?}", sim_joker.edition())
            );
            cmp!(
                format!("joker[{index}].stickers"),
                format!("{:?}", live_joker.stickers()),
                format!("{:?}", sim_joker.stickers())
            );
            cmp!(
                format!("joker[{index}].state"),
                format!("{:?}", live_joker.state()),
                format!("{:?}", sim_joker.state())
            );
            cmp!(
                format!("joker[{index}].sell"),
                live_joker.sell_value(),
                sim_joker.sell_value()
            );
        }
        let live_consumables: Vec<&str> = live
            .consumables
            .iter()
            .chain(live.negative_consumables.iter())
            .map(|consumable| consumable.id())
            .collect();
        let sim_consumables: Vec<&str> = sim
            .consumables
            .iter()
            .chain(sim.negative_consumables.iter())
            .map(|consumable| consumable.id())
            .collect();
        cmp!("consumables", live_consumables, sim_consumables);
    } else if let DiffPolicy::Invariants(flags) = policy {
        if flags.joker_rarities {
            cmp!(
                "joker_rarities",
                joker_rarity_counts(live),
                joker_rarity_counts(sim)
            );
        }
        if flags.consumable_types {
            cmp!(
                "consumable_types",
                consumable_type_counts(live),
                consumable_type_counts(sim)
            );
        }
        if flags.stone_count {
            cmp!("stone_count", stone_count(live), stone_count(sim));
        }
        if flags.seal_count {
            cmp!("seal_count", seal_count(live), seal_count(sim));
        }
    }

    out
}

async fn run_exotic(
    bot: &BalatroBot,
    scenario: &Scenario,
    mut live: Game,
    added_ids: Vec<usize>,
) -> MatrixResult<Row> {
    let before_money = live.money as i64;
    let before_score = live.score;
    let mut sim = live.clone();

    for (index, step) in scenario.steps.iter().enumerate() {
        if let Err(error) = execute_step(bot, step, &mut live, &mut sim, &added_ids).await {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!("ERROR: step {}: {error}", index + 1),
                prediction: None,
                actual_score: 0.0,
                actual_money: 0,
                detail: String::new(),
                ..Row::default()
            });
        }
    }

    let failures = diff_state(&live, &sim, scenario.diff);

    let detail = if failures.is_empty() {
        format!("state matches ({:?})", scenario.diff)
    } else {
        failures.join("; ")
    };

    Ok(Row {
        name: scenario.name.clone(),
        status: if failures.is_empty() {
            "OK".to_string()
        } else {
            "FAIL".to_string()
        },
        prediction: None,
        actual_score: live.score - before_score,
        actual_money: live.money as i64 - before_money,
        detail,
        ..Row::default()
    })
}

/// Dynamic steps that need a shop roll may be prepared with rerolls. Both
/// sides reroll in lockstep, so the price, spend, and free-reroll counters
/// stay comparable; the caller's skip check then decides whether the step can
/// actually run. Only `BuyFirstConsumable` uses this: vanilla shops can sell
/// zero consumables on a given shelf, while the sim's roll is independent.
async fn prepare_step(
    bot: &BalatroBot,
    step: &Step,
    live: &mut Game,
    sim: &mut Game,
) -> MatrixResult<()> {
    const MAX_REROLLS: usize = 5;
    if !matches!(step, Step::BuyFirstConsumable) {
        return Ok(());
    }
    if !has_free_consumable_slot(live) || !has_free_consumable_slot(sim) {
        return Ok(());
    }
    for _ in 0..MAX_REROLLS {
        if first_affordable_consumable(live).is_some() && first_affordable_consumable(sim).is_some()
        {
            return Ok(());
        }
        if !can_reroll(live) || !can_reroll(sim) {
            return Ok(());
        }
        MacroAction::Reroll.execute_sim(sim)?;
        *live = MacroAction::Reroll.execute_live(bot, live).await?;
    }
    Ok(())
}

/// Differential run-level (macro) execution.
///
/// Both sides start from the same imported state, then every step is applied
/// through the same `MacroAction` (or the same minimal policy). Live and sim
/// shops are not seed-identical, so shelves are compared as distributional
/// data; blind progression, economy, and tag state must still match exactly
/// at each step boundary.
async fn run_macro(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    bot.load(scenario.base_save).await?;
    let mut live = bot.get_gamestate().await?;
    let mut sim = live.clone();
    let before_money = live.available_money();

    let mut first_det: Option<(usize, String, Vec<String>)> = None;
    let mut first_dist: Option<(usize, String, Vec<String>)> = None;
    // Fields stay deterministic until a step touches shop/pack RNG. Once a
    // field has diverged distributionally, later step deltas on that field are
    // no longer comparable, so the mask is cumulative.
    let mut checked = MacroFlags::ALL;

    for (index, step) in scenario.steps.iter().enumerate() {
        // A dynamic step may need a few shop rerolls before it can find an
        // eligible item. Both sides reroll the same number of times.
        prepare_step(bot, step, &mut live, &mut sim).await?;
        // A dynamic step that cannot find an eligible item on both sides is
        // an explicit SKIP, never a fake parity claim or an error.
        if let Some(reason) = step_skip_reason(step, &live, &sim) {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!("SKIP: {reason}"),
                prediction: None,
                actual_score: 0.0,
                actual_money: live.available_money() - before_money,
                detail: format!("step {}: {reason}", index + 1),
                ..Row::default()
            });
        }

        let flags = MacroFlags::for_step(step);
        checked.ante &= flags.ante;
        checked.money &= flags.money;
        checked.inventory &= flags.inventory;
        checked.shop &= flags.shop;
        checked.open_pack &= flags.open_pack;
        checked.reroll_cost &= flags.reroll_cost;
        if let Err(error) = execute_step(bot, step, &mut live, &mut sim, &[]).await {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!("ERROR: step {}: {error}", index + 1),
                prediction: None,
                actual_score: 0.0,
                actual_money: live.available_money() - before_money,
                detail: String::new(),
                ..Row::default()
            });
        }

        let (det, dist) = macro_diff(&live, &sim, checked);
        if first_det.is_none() && !det.is_empty() {
            first_det = Some((index + 1, first_field(&det[0]).to_string(), det.clone()));
        }
        if first_dist.is_none() && !dist.is_empty() {
            first_dist = Some((index + 1, first_field(&dist[0]).to_string(), dist.clone()));
        }
        if first_det.is_some() {
            // Later steps would address a state the two sides no longer share.
            break;
        }
    }

    let (status, detail) = if let Some((index, field, messages)) = &first_det {
        (
            "FAIL".to_string(),
            format!(
                "step {index}: first divergence: {field}; {}",
                summarize_messages(messages)
            ),
        )
    } else if let Some((index, field, messages)) = &first_dist {
        (
            "OK(range)".to_string(),
            format!(
                "deterministic fields match; step {index}: first divergence: {field} (distributional); {}",
                summarize_messages(messages)
            ),
        )
    } else {
        (
            "OK".to_string(),
            format!("state matches ({:?})", scenario.diff),
        )
    };

    Ok(Row {
        name: scenario.name.clone(),
        status,
        prediction: None,
        actual_score: 0.0,
        actual_money: live.available_money() - before_money,
        detail,
        ..Row::default()
    })
}

/// Live-only tag/shop invariant route. Item identity is never asserted; only
/// the properties each banked tag promises (free rarity, extra voucher, free
/// packs, free initial stock, free rerolls, boss reroll) are checked.
async fn run_tag_shop(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    // Seeds chosen so Small/Big bank the shop-affecting tag families. The
    // seed fixes the ante-1 tags, making the row deterministic. JIMBO6/JIMBO17
    // exercise the free-pack tags; those packs open immediately and the run is
    // abandoned after the pack assertion because balatrobot's `pack` endpoint
    // only returns to SHOP, not BLIND_SELECT.
    const SEEDS: [&str; 7] = [
        "JIMBO5", "JIMBO3", "JIMBO8", "JIMBO16", "JIMBO1", "JIMBO31", "JIMBO6",
    ];

    let mut issues: Vec<String> = Vec::new();
    let mut cases: Vec<String> = Vec::new();

    for seed in SEEDS {
        let mut live = start_seeded_run(bot, seed).await?;
        if !matches!(live.stage, Stage::PreBlind()) {
            issues.push(format!("{seed}: fresh run did not reach BLIND_SELECT"));
            continue;
        }
        let small_tag = live.small_blind_tag;
        let big_tag = live.big_blind_tag;
        let blind_tags = format!("small={small_tag:?}, big={big_tag:?}");
        let mut observed_tags: Vec<TagInstance> = Vec::new();
        let mut opened_packs: Vec<(PackCategory, PackSize)> = Vec::new();

        live = MacroAction::SkipBlind(Blind::Small)
            .execute_live(bot, &live)
            .await
            .map_err(|error| format!("{seed}: skip Small: {error}"))?;
        add_new_tags(&mut observed_tags, &live.tags);
        if has_pack_tag(&observed_tags) {
            match poll_tag_pack(bot).await? {
                Some(kind) => {
                    opened_packs.push(kind);
                    record_pack_case(
                        seed,
                        &observed_tags,
                        &opened_packs,
                        &blind_tags,
                        &mut cases,
                        &mut issues,
                    );
                }
                None => issues.push(format!(
                    "{seed}: pack tag banked but no booster opened (Small)"
                )),
            }
            // The booster is open at BLIND_SELECT; balatrobot's `pack`
            // endpoint only returns to SHOP, so abandon this run.
            continue;
        }
        sleep(Duration::from_millis(350)).await;
        live = MacroAction::SkipBlind(Blind::Big)
            .execute_live(bot, &live)
            .await
            .map_err(|error| format!("{seed}: skip Big: {error}"))?;
        add_new_tags(&mut observed_tags, &live.tags);
        if has_pack_tag(&observed_tags) {
            match poll_tag_pack(bot).await? {
                Some(kind) => {
                    opened_packs.push(kind);
                    record_pack_case(
                        seed,
                        &observed_tags,
                        &opened_packs,
                        &blind_tags,
                        &mut cases,
                        &mut issues,
                    );
                }
                None => issues.push(format!(
                    "{seed}: pack tag banked but no booster opened (Big)"
                )),
            }
            // See the Small-tag case above: abandon the run at the open pack.
            continue;
        }
        sleep(Duration::from_millis(350)).await;
        live = MacroAction::SelectBlind(Blind::Boss)
            .execute_live(bot, &live)
            .await
            .map_err(|error| format!("{seed}: select Boss: {error}"))?;
        if !matches!(live.stage, Stage::Blind(Blind::Boss)) {
            issues.push(format!(
                "{seed}: expected the Boss blind, got {:?}",
                live.stage
            ));
            continue;
        }

        // Clear the Boss again with the matrix's synthetic fast-forward. At
        // ante 1 this advances the ante instead of ending the run. Play up to
        // five cards so bosses with a minimum hand size (The Psychic) clear.
        let target = live.required_score();
        live = bot
            .set(json!({
                "money": 0,
                "chips": (target - 1.0).max(0.0),
                "hands": 4,
                "discards": 4,
            }))
            .await?;
        if live.available.cards().is_empty() {
            issues.push(format!("{seed}: no cards dealt for the Boss"));
            continue;
        }
        let play_count = live.available.cards().len().min(5);
        let indices: Vec<usize> = (0..play_count).collect();
        live = bot.play_hand(&indices).await?;
        if !matches!(live.stage, Stage::PostBlind()) {
            issues.push(format!(
                "{seed}: Boss did not clear (stage {:?})",
                live.stage
            ));
            continue;
        }

        add_new_tags(&mut observed_tags, &live.tags);
        let before_cashout = live.clone();
        live = bot.cash_out().await?;
        if !matches!(live.stage, Stage::Shop()) {
            issues.push(format!("{seed}: cash-out did not reach SHOP"));
            continue;
        }

        let case_issues = tag_shop_issues(&observed_tags, &opened_packs, &before_cashout, &live);
        let tag_names = observed_tags
            .iter()
            .map(|tag| format!("{:?}", tag.tag))
            .collect::<Vec<_>>()
            .join("+");
        let opened = opened_packs
            .iter()
            .map(|(category, size)| format!("{category:?}/{size:?}"))
            .collect::<Vec<_>>()
            .join("+");
        if case_issues.is_empty() {
            cases.push(format!(
                "{seed}: [{tag_names}] ({blind_tags}; opened [{opened}]) -> ok"
            ));
        } else {
            cases.push(format!(
                "{seed}: [{tag_names}] ({blind_tags}) -> {}",
                case_issues.join("; ")
            ));
            issues.extend(
                case_issues
                    .into_iter()
                    .map(|issue| format!("{seed}: {issue}")),
            );
        }
    }

    let detail = format!("live-only: {}", cases.join(" | "));

    Ok(Row {
        name: scenario.name.clone(),
        status: if issues.is_empty() {
            "OK".to_string()
        } else {
            "FAIL".to_string()
        },
        prediction: None,
        actual_score: 0.0,
        actual_money: 0,
        detail,
        ..Row::default()
    })
}

/// Start a fresh seeded run, retrying once for the asynchronous menu
/// transition.
async fn start_seeded_run(bot: &BalatroBot, seed: &str) -> MatrixResult<Game> {
    bot.return_to_menu().await?;
    sleep(Duration::from_millis(1200)).await;
    let game = match bot.start_run_seeded("WHITE", "RED", Some(seed)).await {
        Ok(game) => game,
        Err(first) => {
            sleep(Duration::from_millis(1200)).await;
            bot.start_run_seeded("WHITE", "RED", Some(seed))
                .await
                .map_err(|second| -> Box<dyn Error + Send + Sync> {
                    format!("start {seed} failed after retry: {first}; {second}").into()
                })?
        }
    };
    // The blind-select panes are built a frame after `start` returns; an
    // immediate skip/select can race them.
    sleep(Duration::from_millis(1200)).await;
    Ok(game)
}

/// Add tags that appeared since the previous snapshot. Skip responses include
/// every banked tag, so a simple multiset difference avoids re-counting a tag
/// that was banked earlier and is still waiting for cash-out.
fn add_new_tags(observed: &mut Vec<TagInstance>, latest: &[TagInstance]) {
    let mut remaining = latest.to_vec();
    for old in observed.iter() {
        if let Some(position) = remaining.iter().position(|tag| tag == old) {
            remaining.remove(position);
        }
    }
    observed.extend(remaining);
}

/// The client opens free-pack tags immediately after a skip (the tag is
/// consumed and a booster is opened), then returns to BLIND_SELECT. Drain any
/// such booster so the next blind action does not land in
/// SMODS_BOOSTER_OPENED. Picked cards are skipped: this row asserts the tag
/// opened a pack of the promised category, never its contents.
/// Whether a banked tag opens a free booster immediately.
fn has_pack_tag(tags: &[TagInstance]) -> bool {
    tags.iter().any(|tag| {
        matches!(
            tag.tag,
            Tag::Standard | Tag::Charm | Tag::Meteor | Tag::Buffoon | Tag::Ethereal
        )
    })
}

/// Poll for a booster opened by a skipped pack tag. The client transitions to
/// SMODS_BOOSTER_OPENED a frame or two after `skip` returns to BLIND_SELECT.
/// This deliberately does not dismiss the pack: balatrobot's `pack` endpoint
/// waits for SHOP after closing, while a tag-opened pack returns to
/// BLIND_SELECT.
async fn poll_tag_pack(bot: &BalatroBot) -> MatrixResult<Option<(PackCategory, PackSize)>> {
    for _ in 0..15 {
        sleep(Duration::from_millis(200)).await;
        let raw = bot.get_raw_gamestate().await?;
        let state = raw
            .get("state")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        if state != "SMODS_BOOSTER_OPENED" {
            continue;
        }
        let pack_cards = raw
            .get("pack")
            .and_then(|pack| pack.get("cards"))
            .and_then(serde_json::Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        if pack_cards == 0 {
            continue;
        }
        return Ok(raw_pack_kind(&raw));
    }
    Ok(None)
}

fn record_pack_case(
    seed: &str,
    tags: &[TagInstance],
    opened: &[(PackCategory, PackSize)],
    blind_tags: &str,
    cases: &mut Vec<String>,
    issues: &mut Vec<String>,
) {
    let case_issues = pack_tag_issues(tags, opened);
    let tag_names = tags
        .iter()
        .map(|tag| format!("{:?}", tag.tag))
        .collect::<Vec<_>>()
        .join("+");
    let opened_text = opened
        .iter()
        .map(|(category, size)| format!("{category:?}/{size:?}"))
        .collect::<Vec<_>>()
        .join("+");
    if case_issues.is_empty() {
        cases.push(format!(
            "{seed}: [{tag_names}] ({blind_tags}; opened [{opened_text}]) -> ok"
        ));
    } else {
        cases.push(format!(
            "{seed}: [{tag_names}] ({blind_tags}; opened [{opened_text}]) -> {}",
            case_issues.join("; ")
        ));
        issues.extend(
            case_issues
                .into_iter()
                .map(|issue| format!("{seed}: {issue}")),
        );
    }
}

/// Assert the pack-tag families opened the promised booster category/size.
/// Item contents are never inspected.
fn pack_tag_issues(tags: &[TagInstance], opened: &[(PackCategory, PackSize)]) -> Vec<String> {
    let mut issues = Vec::new();
    let opened_pack = |category: PackCategory, size: PackSize| opened.contains(&(category, size));
    for tag in tags {
        match tag.tag {
            Tag::Standard if !opened_pack(PackCategory::Standard, PackSize::Mega) => {
                issues.push("Standard Tag: did not open a Mega Standard pack".to_string());
            }
            Tag::Charm if !opened_pack(PackCategory::Arcana, PackSize::Mega) => {
                issues.push("Charm Tag: did not open a Mega Arcana pack".to_string());
            }
            Tag::Meteor if !opened_pack(PackCategory::Celestial, PackSize::Mega) => {
                issues.push("Meteor Tag: did not open a Mega Celestial pack".to_string());
            }
            Tag::Buffoon if !opened_pack(PackCategory::Buffoon, PackSize::Mega) => {
                issues.push("Buffoon Tag: did not open a Mega Buffoon pack".to_string());
            }
            Tag::Ethereal if !opened_pack(PackCategory::Spectral, PackSize::Normal) => {
                issues.push("Ethereal Tag: did not open a Spectral pack".to_string());
            }
            _ => {}
        }
    }
    issues
}

/// `p_<category>_<size>_<variant>` -> category and size.
fn pack_kind(key: &str) -> Option<(PackCategory, PackSize)> {
    let rest = key.strip_prefix("p_")?;
    let mut parts = rest.split('_');
    let category = match parts.next()? {
        "arcana" => PackCategory::Arcana,
        "buffoon" => PackCategory::Buffoon,
        "celestial" => PackCategory::Celestial,
        "standard" => PackCategory::Standard,
        "spectral" => PackCategory::Spectral,
        _ => return None,
    };
    let size = match parts.next()? {
        "normal" => PackSize::Normal,
        "jumbo" => PackSize::Jumbo,
        "mega" => PackSize::Mega,
        _ => return None,
    };
    Some((category, size))
}

fn raw_pack_kind(raw: &JsonValue) -> Option<(PackCategory, PackSize)> {
    let key = raw.get("pack")?.get("booster")?.get("key")?.as_str()?;
    pack_kind(key)
}

/// Assert the shop properties promised by banked tags. Only invariants are
/// checked; item identity and exact stock counts are deliberately ignored.
fn tag_shop_issues(
    tags: &[TagInstance],
    opened_packs: &[(PackCategory, PackSize)],
    before_cashout: &Game,
    after: &Game,
) -> Vec<String> {
    let mut issues = Vec::new();

    let free_joker = |rarity: Rarity| {
        after
            .shop
            .jokers
            .iter()
            .any(|offer| offer.free && offer.item.rarity() == rarity)
    };
    let free_pack = |category: PackCategory, size: PackSize| {
        opened_packs.contains(&(category, size))
            || after.shop.packs.iter().any(|offer| {
                offer.free && offer.item.category == category && offer.item.size == size
            })
    };
    let free_jokers = || after.shop.jokers.iter().all(|offer| offer.free);
    let free_consumables = || after.shop.consumables.iter().all(|offer| offer.free);

    let voucher_tags = tags.iter().filter(|tag| tag.tag == Tag::Voucher).count();

    for tag in tags {
        match tag.tag {
            Tag::Uncommon if !free_joker(Rarity::Uncommon) => {
                issues.push("Uncommon Tag: no free Uncommon Joker".to_string());
            }
            Tag::Rare if !free_joker(Rarity::Rare) => {
                issues.push("Rare Tag: no free Rare Joker".to_string());
            }
            Tag::Voucher => {
                let expected = 1 + voucher_tags;
                if after.shop.vouchers.len() < expected {
                    issues.push(format!(
                        "Voucher Tag: {} voucher offer(s), expected at least {expected}",
                        after.shop.vouchers.len()
                    ));
                }
            }
            Tag::Standard if !free_pack(PackCategory::Standard, PackSize::Mega) => {
                issues.push("Standard Tag: no free Mega Standard pack".to_string());
            }
            Tag::Charm if !free_pack(PackCategory::Arcana, PackSize::Mega) => {
                issues.push("Charm Tag: no free Mega Arcana pack".to_string());
            }
            Tag::Meteor if !free_pack(PackCategory::Celestial, PackSize::Mega) => {
                issues.push("Meteor Tag: no free Mega Celestial pack".to_string());
            }
            Tag::Buffoon if !free_pack(PackCategory::Buffoon, PackSize::Mega) => {
                issues.push("Buffoon Tag: no free Mega Buffoon pack".to_string());
            }
            Tag::Ethereal if !free_pack(PackCategory::Spectral, PackSize::Normal) => {
                issues.push("Ethereal Tag: no free Spectral pack".to_string());
            }
            Tag::Coupon => {
                if !free_jokers() {
                    issues.push("Coupon Tag: a shop Joker is not free".to_string());
                }
                if !free_consumables() {
                    issues.push("Coupon Tag: a shop consumable is not free".to_string());
                }
            }
            Tag::Investment => {
                // Live: "After defeating the Boss Blind, gain $25". Cash-out
                // also adds the normal reward/interest, so assert the tag's
                // minimum contribution rather than an exact balance.
                if after.available_money() < before_cashout.available_money() + 25 {
                    issues.push(format!(
                        "Investment Tag: money {} -> {} did not include +$25",
                        before_cashout.available_money(),
                        after.available_money()
                    ));
                }
            }
            Tag::D6 if after.reroll_cost != 0 => {
                issues.push(format!(
                    "D6 Tag: reroll cost is {} instead of 0",
                    after.reroll_cost
                ));
            }
            Tag::Boss if after.current_boss == before_cashout.current_boss => {
                issues.push(format!("Boss Tag: boss stayed {:?}", after.current_boss));
            }
            _ => {}
        }
    }

    issues
}

/// Field name of a `diff` message (`"money: live 5, sim 10"` -> `"money"`).
fn first_field(message: &str) -> &str {
    message.split(':').next().unwrap_or("unknown")
}

/// Join diff messages, keeping the report row readable when a rerolled shop
/// produces several distributional differences at once.
fn summarize_messages(messages: &[String]) -> String {
    const LIMIT: usize = 4;
    if messages.len() <= LIMIT {
        messages.join("; ")
    } else {
        format!(
            "{}; … {} more",
            messages[..LIMIT].join("; "),
            messages.len() - LIMIT
        )
    }
}

/// Compact score text that stays readable in endless mode.
fn score_text(score: f64) -> String {
    if score == 0.0 {
        "0".to_string()
    } else if score.abs() >= 1e15 {
        format!("{score:.3e}")
    } else if score.fract() == 0.0 {
        format!("{score:.0}")
    } else {
        format!("{score:.2}")
    }
}

fn format_score(row: &Row) -> String {
    match &row.prediction {
        Some((score, min, max, _, _)) if min == max => score_text(*score),
        Some((_, min, max, _, _)) => format!("{}..{}", score_text(*min), score_text(*max)),
        None => "-".to_string(),
    }
}

fn format_money(row: &Row) -> String {
    match &row.prediction {
        Some((_, _, _, money, _)) => format!("{money:+.2}"),
        None => "-".to_string(),
    }
}

fn format_triggers(row: &Row) -> String {
    match &row.prediction {
        Some((_, _, _, _, triggers)) => triggers.to_string(),
        None => "-".to_string(),
    }
}

fn format_report(rows: &[Row], skipped: &[String], base_hand: &str) -> String {
    let mut report = String::new();
    report.push_str("# Jimbo differential matrix\n\n");
    report.push_str(
        "Client: vanilla Balatro, Red deck / White stake, \
         ante-8 small blind base save so test hands cannot clear.\n\n",
    );
    report.push_str(&format!("Base hand: {base_hand}\n\n"));

    let count = |prefix: &str| {
        rows.iter()
            .filter(|row| row.status.starts_with(prefix))
            .count()
    };
    let ok = count("OK");
    let fails = count("FAIL");
    let mismatches = count("MISMATCH") + count("MONEY_DIFF");
    let errors = count("ERROR");
    let cleared = count("CLEARED");
    let skips = count("SKIP");

    report.push_str("## Summary\n\n");
    report.push_str(&format!(
        "- scenarios: {}\n- OK: {}\n- FAIL: {}\n- mismatches: {}\n- errors: {}\n- cleared: {}\n- skipped: {}\n",
        rows.len(),
        ok,
        fails,
        mismatches,
        errors,
        cleared,
        skips
    ));
    report.push_str(&format!(
        "- unimplemented jokers skipped: {}\n\n",
        skipped.len()
    ));

    let interesting: Vec<&Row> = rows
        .iter()
        .filter(|row| !row.status.starts_with("OK"))
        .collect();
    if !interesting.is_empty() {
        report.push_str("## Mismatches / errors / skips\n\n");
        report.push_str("| scenario | boss | target | status | predicted score | actual | predicted $ | actual $ | triggers | detail |\n");
        report.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
        for row in interesting {
            report.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {:+} | {} | {} |\n",
                row.name,
                row.boss.as_deref().unwrap_or("-"),
                row.target
                    .map(score_text)
                    .unwrap_or_else(|| "-".to_string()),
                row.status,
                format_score(row),
                score_text(row.actual_score),
                format_money(row),
                row.actual_money,
                format_triggers(row),
                if row.detail.is_empty() {
                    "-"
                } else {
                    &row.detail
                }
            ));
        }
        report.push('\n');
    }

    report.push_str("## All scenarios\n\n");
    report.push_str(
        "| scenario | boss | target | status | predicted score | actual | predicted $ | actual $ | triggers | detail |\n",
    );
    report.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for row in rows {
        report.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {:+} | {} | {} |\n",
            row.name,
            row.boss.as_deref().unwrap_or("-"),
            row.target
                .map(score_text)
                .unwrap_or_else(|| "-".to_string()),
            row.status,
            format_score(row),
            score_text(row.actual_score),
            format_money(row),
            row.actual_money,
            format_triggers(row),
            if row.detail.is_empty() {
                "-"
            } else {
                &row.detail
            }
        ));
    }

    if !skipped.is_empty() {
        report.push_str("\n## Unimplemented jokers (skipped)\n\n");
        report.push_str(&skipped.join(", "));
        report.push('\n');
    }

    report
}

fn parse_boss(value: &str) -> MatrixResult<BossBlind> {
    if let Some(boss) = BossBlind::from_id(value.trim()) {
        return Ok(boss);
    }
    let token = value
        .trim()
        .to_ascii_lowercase()
        .trim_start_matches("the ")
        .replace(' ', "_")
        .replace('-', "_");
    BossBlind::iter()
        .find(|boss| {
            let id_token = boss.id().trim_start_matches("bl_");
            let short_id = id_token.replace("final_", "");
            let name_token = boss
                .name()
                .to_ascii_lowercase()
                .trim_start_matches("the ")
                .replace(' ', "_");
            let debug = format!("{boss:?}").to_ascii_lowercase();
            token == id_token || token == short_id || token == name_token || token == debug
        })
        .ok_or_else(|| format!("unknown boss {value}; expected a bl_* id or short name").into())
}

#[tokio::main]
async fn main() -> MatrixResult<()> {
    pretty_env_logger::formatted_builder()
        .filter_level(log::LevelFilter::Warn)
        .parse_default_env()
        .init();

    let mut filter: Option<String> = None;
    let mut limit = usize::MAX;
    let mut suite = Some(Suite::Score);
    let mut boss_filter: Option<BossBlind> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--filter" => filter = Some(args.next().ok_or("--filter needs a value")?),
            "--limit" => {
                limit = args
                    .next()
                    .ok_or("--limit needs a value")?
                    .parse()
                    .map_err(|_| "--limit must be a number")?;
            }
            "--boss" => {
                let value = args.next().ok_or("--boss needs a value")?;
                boss_filter = Some(parse_boss(&value)?);
            }
            "--suite" => {
                suite = match args.next().ok_or("--suite needs a value")?.as_str() {
                    "score" => Some(Suite::Score),
                    "exotic" => Some(Suite::Exotic),
                    "planner" => Some(Suite::Planner),
                    "boss" => Some(Suite::Boss),
                    "macro" => Some(Suite::Macro),
                    "all" => None,
                    other => {
                        return Err(format!(
                            "unknown suite {other}; expected score, exotic, planner, boss, macro, or all"
                        )
                        .into());
                    }
                };
            }
            "--help" | "-h" => {
                println!(
                    "matrix [--suite score|exotic|planner|boss|macro|all] [--boss bl_id|short_name] [--filter substring] [--limit N]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let bot = BalatroBot::new(DEFAULT_HOST, DEFAULT_PORT);
    let base_game = ensure_base(&bot).await?;
    let base_hand = base_game
        .available
        .cards()
        .iter()
        .map(card_display)
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "base: target {} | hand: {}",
        base_game.required_score(),
        base_hand
    );

    let (all_scenarios, skipped) = scenarios();
    let selected: Vec<&Scenario> = all_scenarios
        .iter()
        .filter(|scenario| {
            suite.is_none_or(|suite| scenario.suite == suite)
                && boss_filter.is_none_or(|boss| {
                    scenario.suite == Suite::Macro || scenario.boss == Some(boss)
                })
                && filter
                    .as_ref()
                    .is_none_or(|needle| scenario.name.contains(needle.as_str()))
        })
        .take(limit)
        .collect();

    let mut rows = Vec::new();
    for (index, scenario) in selected.iter().enumerate() {
        println!("[{}/{}] {:<42}", index + 1, selected.len(), scenario.name);

        match run_scenario(&bot, scenario).await {
            Ok(row) => {
                println!(
                    "    {:<12} pred {:<12} actual {:<8} money pred {:<8} actual {:+}",
                    row.status,
                    format_score(&row),
                    score_text(row.actual_score),
                    format_money(&row),
                    row.actual_money
                );
                if !row.detail.is_empty() {
                    println!("      {}", row.detail);
                }
                rows.push(row);
            }
            Err(error) => {
                println!("    ERROR: {error}");
                rows.push(Row {
                    name: scenario.name.clone(),
                    status: format!("ERROR: {error}"),
                    prediction: None,
                    actual_score: 0.0,
                    actual_money: 0,
                    detail: String::new(),
                    boss: scenario
                        .boss
                        .map(|boss| format!("{} ({})", boss.name(), boss.id())),
                    target: None,
                });
            }
        }
    }

    if suite == Some(Suite::Boss) || suite == Some(Suite::Macro) || boss_filter.is_some() {
        // Leave the client in a usable blind-select state after forcing or
        // after macro rows that end in a shop/pack stage.
        if let Err(error) = bot.load(BASE_SELECT_SAVE).await {
            eprintln!("cleanup: could not restore the blind-select base: {error}");
        }
    }

    let report = format_report(&rows, &skipped, &base_hand);
    if let Some(parent) = std::path::Path::new(REPORT_PATH).parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(REPORT_PATH, &report)?;
    println!("\nreport written to {REPORT_PATH}\n");
    println!("{report}");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::{
        consumable::Consumable, pack::OpenPackState, shop::ShopOffer, tarot::Tarot,
        voucher::Voucher,
    };

    fn macro_seed() -> Game {
        jimbo::engine::run::new_run(7, 1)
    }

    #[test]
    fn target_helpers_skip_empty_hands_and_accept_valid_targets() {
        let mut game = macro_seed();
        game.stage = Stage::Blind(Blind::Small);
        game.consumables = vec![
            Consumable::Tarot(Tarot::Star),
            Consumable::Tarot(Tarot::Hermit),
        ];
        // Star needs a card; Hermit does not.
        assert_eq!(first_usable_consumable(&game), Some((1, vec![])));
        game.available = Available::from_cards(
            [Card::new(Value::Ace, Suit::Spade)]
                .into_iter()
                .map(|card| (card, false))
                .collect(),
        );
        assert_eq!(first_usable_consumable(&game), Some((0, vec![0])));

        game.stage = Stage::PackOpen();
        game.open_pack = Some(OpenPackState {
            contents: vec![
                PackContent::Joker(Jokers::TheJoker(balatro_rs::joker::TheJoker::default())),
                PackContent::Tarot(Tarot::Star),
            ],
            picks_remaining: 1,
            description: "test pack".to_string(),
        });
        assert_eq!(first_target_pack_pick(&game), Some((1, vec![0])));

        game.available = Available::default();
        assert_eq!(first_target_pack_pick(&game), None);
    }

    #[test]
    fn shop_helpers_choose_the_first_affordable_offer() {
        let mut game = macro_seed();
        game.stage = Stage::Shop();
        game.money = 10;
        game.shop.consumables.push(ShopOffer::with_cost(
            Consumable::Tarot(Tarot::Hermit),
            4,
            false,
        ));
        game.shop.cards.push(ShopOffer::with_cost(
            Card::new(Value::Ace, Suit::Spade),
            5,
            false,
        ));
        game.shop
            .vouchers
            .push(ShopOffer::with_cost(Voucher::Grabber, 10, false));

        assert_eq!(first_affordable_consumable(&game), Some(0));
        assert_eq!(first_affordable_playing_card(&game), Some(0));
        assert_eq!(first_affordable_voucher(&game), Some(0));

        game.money = 2;
        assert_eq!(first_affordable_consumable(&game), None);
        assert_eq!(first_affordable_playing_card(&game), None);
        assert_eq!(first_affordable_voucher(&game), None);

        // A full consumable area rejects the purchase even if it is free.
        game.money = 10;
        game.consumables = vec![Consumable::Tarot(Tarot::Hermit); game.consumable_slots()];
        assert_eq!(first_affordable_consumable(&game), None);
    }

    #[test]
    fn macro_scenarios_keep_the_existing_rows_and_add_dynamic_steps() {
        let names: Vec<String> = macro_scenarios()
            .into_iter()
            .map(|scenario| scenario.name)
            .collect();
        for expected in [
            "macro:skip_small",
            "macro:cashout",
            "macro:shop",
            "macro:pack",
            "macro:pack_pick",
            "macro:continue",
            "macro:sell_use",
            "macro:buy_voucher",
            "macro:buy_consumable",
            "macro:buy_playing_card",
            "macro:pack_target",
            "macro:tag_shop",
        ] {
            assert!(
                names.iter().any(|name| name == expected),
                "missing {expected}: {names:?}"
            );
        }
    }

    #[test]
    fn macro_diff_treats_unused_discards_as_hard_only_when_observed() {
        let seed = jimbo::engine::run::new_run(7, 1);
        let mut live = seed.clone();
        let mut sim = seed.clone();
        live.unused_discards = 3;
        sim.unused_discards = 0;

        live.unused_discards_observed = true;
        let (det, _) = macro_diff(&live, &sim, MacroFlags::ALL);
        assert!(
            det.iter()
                .any(|message| message.starts_with("unused_discards:")),
            "observed unused_discards must be hard: {det:?}"
        );

        live.unused_discards_observed = false;
        let (det, _) = macro_diff(&live, &sim, MacroFlags::ALL);
        assert!(
            !det.iter()
                .any(|message| message.starts_with("unused_discards:")),
            "legacy payloads must not compare an unobserved zero: {det:?}"
        );
    }

    #[test]
    fn macro_diff_compares_the_on_deck_blind_at_blind_select() {
        let seed = jimbo::engine::run::new_run(7, 1);
        let mut live = seed.clone();
        let mut sim = seed;
        live.stage = Stage::PreBlind();
        sim.stage = Stage::PreBlind();
        live.blind = None;
        sim.blind = None;
        live.blind_on_deck = Some(Blind::Big);
        sim.blind_on_deck = Some(Blind::Big);
        let (det, _) = macro_diff(&live, &sim, MacroFlags::ALL);
        assert!(!det.iter().any(|message| message.starts_with("next_blind:")));

        sim.blind_on_deck = Some(Blind::Boss);
        let (det, _) = macro_diff(&live, &sim, MacroFlags::ALL);
        assert!(
            det.iter().any(|message| message.starts_with("next_blind:")),
            "different on-deck blinds must be hard: {det:?}"
        );
    }

    #[test]
    fn score_text_keeps_low_scores_plain_and_high_scores_compact() {
        assert_eq!(score_text(0.0), "0");
        assert_eq!(score_text(120.0), "120");
        assert_eq!(score_text(114.5), "114.50");
        assert_eq!(score_text(1e17), "1.000e17");
        assert_eq!(score_text(4.5e288), "4.500e288");
        assert_eq!(score_text(f64::INFINITY), "inf");
    }

    #[test]
    fn format_score_reports_low_and_endless_ranges() {
        let exact = Row {
            prediction: Some((300.0, 300.0, 300.0, 0.0, 0)),
            ..Row::default()
        };
        assert_eq!(format_score(&exact), "300");

        let range = Row {
            prediction: Some((1.5e17, 1e17, 2e17, 0.0, 0)),
            ..Row::default()
        };
        assert_eq!(format_score(&range), "1.000e17..2.000e17");

        assert_eq!(format_score(&Row::default()), "-");
    }

    #[test]
    fn macro_diff_classifies_purchase_money_as_distributional() {
        let seed = jimbo::engine::run::new_run(7, 1);
        let mut live = seed.clone();
        let mut sim = seed.clone();
        live.money = 10;
        sim.money = 7;

        let (det, dist) = macro_diff(&live, &sim, MacroFlags::ALL);
        assert!(
            det.iter().any(|message| message.starts_with("money:")),
            "money must be a hard divergence when checked: {det:?}"
        );
        assert!(dist.is_empty());

        let flags = MacroFlags {
            money: false,
            ..MacroFlags::ALL
        };
        let (det, dist) = macro_diff(&live, &sim, flags);
        assert!(
            !det.iter().any(|message| message.starts_with("money:")),
            "distributional money must not hard-fail: {det:?}"
        );
        assert!(
            dist.iter().any(|message| message.starts_with("money:")),
            "distributional money must still be reported: {dist:?}"
        );
    }

    #[test]
    fn macro_flags_mark_pack_and_shop_steps_as_distributional() {
        let buy = MacroFlags::for_step(&Step::BuyFirstAffordablePack);
        assert!(!buy.money && !buy.shop && buy.inventory);

        let policy = MacroFlags::for_step(&Step::ShopPolicy);
        assert!(!policy.money && !policy.inventory && !policy.shop && !policy.open_pack);

        let reroll = MacroFlags::for_step(&Step::Macro(MacroAction::Reroll));
        assert!(reroll.money, "reroll price and spend stay deterministic");
        assert!(!reroll.shop, "rerolled shelf contents are distributional");

        let voucher = MacroFlags::for_step(&Step::BuyFirstVoucher);
        assert!(!voucher.money && !voucher.shop);
        assert!(
            !voucher.ante && !voucher.reroll_cost,
            "voucher identity can move the ante and reroll price"
        );

        let skip = MacroFlags::for_step(&Step::Macro(MacroAction::SkipBlind(Blind::Small)));
        assert!(skip.money && skip.inventory && skip.shop && skip.open_pack);
    }
}
