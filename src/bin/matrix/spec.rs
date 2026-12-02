//! Scenario specification: card/joker fixtures, suites, steps, and rows.

use balatro_types::BossBlind;
use jimbo::engine::macros::MacroAction;

use super::BASE_SAVE;

#[derive(Clone, Copy)]
pub(crate) struct CardSpec {
    pub(crate) key: &'static str,
    pub(crate) enhancement: &'static str,
    pub(crate) edition: Option<&'static str>,
    pub(crate) seal: Option<&'static str>,
}

pub(crate) const fn c(key: &'static str, enhancement: &'static str) -> CardSpec {
    CardSpec {
        key,
        enhancement,
        edition: None,
        seal: None,
    }
}

pub(crate) const fn ce(
    key: &'static str,
    enhancement: &'static str,
    edition: &'static str,
) -> CardSpec {
    CardSpec {
        key,
        enhancement,
        edition: Some(edition),
        seal: None,
    }
}

pub(crate) const fn cs(
    key: &'static str,
    enhancement: &'static str,
    seal: &'static str,
) -> CardSpec {
    CardSpec {
        key,
        enhancement,
        edition: None,
        seal: Some(seal),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct JokerSpec {
    pub(crate) key: &'static str,
    pub(crate) edition: Option<&'static str>,
}

pub(crate) const fn j(key: &'static str) -> JokerSpec {
    JokerSpec { key, edition: None }
}

pub(crate) const fn je(key: &'static str, edition: &'static str) -> JokerSpec {
    JokerSpec {
        key,
        edition: Some(edition),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Suite {
    Score,
    Exotic,
    Planner,
    Boss,
    Macro,
}

/// Boss rows normally force one blind. The Pillar ante-walk is the exception:
/// it starts at Small and clears through Big to reach the boss.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ScenarioRunner {
    #[default]
    Boss,
    PillarAnte,
    /// Live-only tag/shop invariant route: skip Small and Big, beat the Boss,
    /// cash out, and assert tag-driven shop properties.
    TagShop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct InvariantFlags {
    pub(crate) joker_rarities: bool,
    pub(crate) consumable_types: bool,
    pub(crate) stone_count: bool,
    pub(crate) seal_count: bool,
    /// Randomly created jokers can carry passives that change hand size,
    /// discards, or deal extra cards; skip those downstream fields.
    pub(crate) allow_random_side_effects: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DiffPolicy {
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
pub(crate) enum Step {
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

pub(crate) struct Scenario {
    pub(crate) name: String,
    pub(crate) jokers: Vec<JokerSpec>,
    pub(crate) cards: Vec<CardSpec>,
    pub(crate) play: Vec<usize>,
    pub(crate) hands: usize,
    pub(crate) suite: Suite,
    pub(crate) steps: Vec<Step>,
    pub(crate) initial_money: Option<i64>,
    pub(crate) initial_discards: Option<usize>,
    pub(crate) initial_chips: Option<f64>,
    pub(crate) diff: DiffPolicy,
    /// Set for `Suite::Boss` scenarios: the boss forced on the live client.
    pub(crate) boss: Option<BossBlind>,
    /// Which boss runner executes this row.
    pub(crate) runner: ScenarioRunner,
    /// Save the macro runner loads before the scenario starts.
    pub(crate) base_save: &'static str,
}

impl Scenario {
    pub(crate) fn new(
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

    pub(crate) fn exotic(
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

    pub(crate) fn planner(
        name: impl Into<String>,
        jokers: &[JokerSpec],
        cards: &[CardSpec],
    ) -> Self {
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

    pub(crate) fn with_chips(mut self, chips: f64) -> Self {
        self.initial_chips = Some(chips);
        self
    }

    pub(crate) fn boss(boss: BossBlind) -> Self {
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
    pub(crate) fn boss_steps(boss: BossBlind, name: &str, steps: Vec<Step>) -> Self {
        let mut scenario = Self::boss(boss);
        scenario.name = name.to_string();
        scenario.steps = steps;
        scenario
    }

    /// A live-only ante progression scenario. This cannot be replayed by the
    /// differential simulator, so `run_pillar` asserts the observed client
    /// state directly instead of comparing against a simulated run.
    pub(crate) fn pillar(name: impl Into<String>) -> Self {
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
    /// [`crate::BASE_SELECT_SAVE`].
    pub(crate) fn macro_suite(name: impl Into<String>, steps: Vec<Step>) -> Self {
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

    pub(crate) fn with_base(mut self, save: &'static str) -> Self {
        self.base_save = save;
        self
    }

    /// A live-only tag/shop invariant row. It starts a fresh seeded run,
    /// skips Small and Big, beats the Boss, and inspects the shop generated by
    /// cash-out. Item identity is never asserted.
    pub(crate) fn tag_shop(name: impl Into<String>) -> Self {
        let mut scenario = Self::macro_suite(name, Vec::new());
        scenario.runner = ScenarioRunner::TagShop;
        scenario.diff = DiffPolicy::Macro;
        scenario
    }

    pub(crate) fn with_initial(mut self, money: Option<i64>, discards: Option<usize>) -> Self {
        self.initial_money = money;
        self.initial_discards = discards;
        self
    }

    pub(crate) fn with_jokers(mut self, jokers: &[JokerSpec]) -> Self {
        self.jokers = jokers.to_vec();
        self
    }

    pub(crate) fn with_diff(mut self, diff: DiffPolicy) -> Self {
        self.diff = diff;
        self
    }
}

#[derive(Default)]
pub(crate) struct Row {
    pub(crate) name: String,
    pub(crate) status: String,
    pub(crate) prediction: Option<(f64, f64, f64, f64, usize)>,
    pub(crate) actual_score: f64,
    pub(crate) actual_money: i64,
    pub(crate) detail: String,
    /// Boss name for `Suite::Boss` rows.
    pub(crate) boss: Option<String>,
    /// Required score the forced boss reported.
    pub(crate) target: Option<f64>,
}
