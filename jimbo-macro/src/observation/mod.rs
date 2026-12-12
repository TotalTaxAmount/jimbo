//! Serialisable macro observation.
//!
//! [`MacroObservation`] is the encoder the run controller and the RL pipeline
//! share. It is versioned ([`SCHEMA_VERSION`]), deterministic, and contains no
//! future information:
//!
//! - No draw order. The deck is encoded as composition counts and a sorted,
//!   deduplicated signature multiset.
//! - No future shop stock, pack contents, or tags. Only the current shop shelf,
//!   the currently open pack, and the already-drawn ante tags appear.
//! - Hidden hand cards never expose their true rank, suit, enhancement,
//!   edition, seal, or bonus chips. They are encoded with `hidden: true` and
//!   identity fields set to `null`; the raw hand is read through
//!   `Game::masked_for_planner()`.
//! - Face-down Jokers (Amber Acorn) are encoded as `"hidden"` rather than
//!   leaking which Joker sits in which shuffled position. The player still
//!   knows the Joker *set*; a later belief encoder can add that multiset.
//!
//! Scores and targets reach `f64` range in endless play, so derived fields use
//! `log10(1 + x)` (finite at zero) and clamped ratios instead of raw values.
//!
//! ## Micro context (version 2)
//!
//! Version 2 adds [`MicroContextObs`], the Micro planner's survival estimate
//! for the blind just played and, during a blind, for the current blind. These
//! are belief-aware planner estimates: a probability of clearing, expected
//! cash, and (on a clear) the estimated score margin over the target. They are
//! derived from the planner's sampled belief worlds, so they never reveal
//! hidden hand identities, deck order, or future draws. The current estimate is
//! only exposed while `stage == "blind"`; the last-blind feedback is only
//! exposed at `pre_blind`, `post_blind`, `shop`, and `pack_open`, where it is
//! still relevant to the next decision. Version-1 observations deserialize with
//! an empty context.
//!
//! ## Run setup (version 3)
//!
//! Version 3 adds `deck` and `stake`, the run's starting-deck and difficulty
//! choices encoded as canonical `DeckVariant` / `Stake` names (for example
//! `"Red"` and `"White"`). Version-1 and version-2 observations have no such
//! fields and deserialize as the historical Red Deck / White Stake baseline.
//!
//! ## Public deck set (version 4)
//!
//! Version 4 adds `deck_cards`, the full public known deck as sorted
//! `(rank, suit, enhancement, edition, seal, count)` entries. It is built from
//! the same set as `deck_composition` (draw pile + visible hand + discard) and
//! never includes hidden cards, ids, positions, or draw order. The field is
//! run-length encoded: `count` is the number of physical cards with that
//! signature. Older records lack the field and deserialize with an empty list.
//!
//! ## Blind score audit (optional fields)
//!
//! `last_score` and `last_clear_target` expose the actual final score and
//! captured target of the most recently cleared blind. They are additive,
//! defaulted fields so older records keep deserializing; the values come from
//! `Game::last_score` / `Game::last_clear_target` and can be used to audit
//! blind scoring without changing the observation's decision-relevant data.

mod cards;
mod convert;
mod offers;
mod state;

use balatro_rs::{game::Game, rank::HandRank, stage::Stage};
use balatro_types::{DeckVariant, Stake};
use serde::{Deserialize, Serialize};

pub use self::cards::{CardObs, HandLevelObs, JokerStateObs, RunStatsObs, StickersObs};
pub use self::convert::blind_key;
pub use self::offers::{OpenPackObs, PackContentObs, ShopObs, ShopOfferDetails, ShopOfferObs};
pub use self::state::{ConsumableObs, DeckCardObs, DeckComposition, JokerObs};

use self::cards::{card_obs, hand_levels};
use self::convert::stage_key;
use self::offers::pack_content_obs;
use self::state::{consumable_obs, deck_cards_obs, joker_obs};

/// Version of the observation JSON schema.
///
/// Version 2 adds the optional [`MicroContextObs`] block. Version 3 adds the
/// required `deck` and `stake` run-setup strings. Version 4 adds the optional
/// `deck_cards` public deck set. Version-1 and version-2 records lack the
/// setup fields and deserialize as Red Deck / White Stake; version-1 to
/// version-3 records lack `deck_cards` and deserialize with an empty list.
pub const SCHEMA_VERSION: u32 = 4;

/// Stable schema identifier for logs and dataset manifests.
pub const SCHEMA_NAME: &str = "jimbo.macro.observation";

/// The observation schema version, without importing [`SCHEMA_VERSION`].
pub const fn observation_schema_version() -> u32 {
    SCHEMA_VERSION
}

/// The observation schema name, without importing [`SCHEMA_NAME`].
pub const fn observation_schema_name() -> &'static str {
    SCHEMA_NAME
}

/// Version-1/2 observations have no deck field; they describe the historical
/// Red Deck baseline.
fn default_deck_name() -> String {
    format!("{:?}", DeckVariant::Red)
}

/// Version-1/2 observations have no stake field; they describe the historical
/// White Stake baseline.
fn default_stake_name() -> String {
    format!("{:?}", Stake::White)
}

/// The twelve distinct scoring hand ranks, in `Planetarium` order.
///
/// `RoyalFlush` is omitted because it scores against the `StraightFlush`
/// level; including it would duplicate that entry.
const SCORING_RANKS: [HandRank; 12] = [
    HandRank::HighCard,
    HandRank::OnePair,
    HandRank::TwoPair,
    HandRank::ThreeOfAKind,
    HandRank::Straight,
    HandRank::Flush,
    HandRank::FullHouse,
    HandRank::FourOfAKind,
    HandRank::StraightFlush,
    HandRank::FiveOfAKind,
    HandRank::FlushHouse,
    HandRank::FlushFive,
];

/// The full macro observation at one decision point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MacroObservation {
    pub schema_version: u32,
    pub schema_name: String,

    // --- run setup (version 3) -------------------------------------------
    /// Canonical starting-deck name (`DeckVariant` Debug name, e.g. "Red").
    #[serde(default = "default_deck_name")]
    pub deck: String,
    /// Canonical stake name (`Stake` Debug name, e.g. "White").
    #[serde(default = "default_stake_name")]
    pub stake: String,

    // --- global run / blind state ---------------------------------------
    pub stage: String,
    pub ante: usize,
    pub ante_end: usize,
    pub round: usize,
    pub blind: Option<String>,
    pub next_blind: String,
    pub boss: Option<String>,
    pub blind_target: f64,
    pub score: f64,
    /// Actual score of the most recently cleared blind.
    ///
    /// This is the final score after the last scored hand, not a planner
    /// estimate. It stays at zero until the first blind is cleared and is
    /// intentionally exposed after the blind so telemetry can audit scoring.
    #[serde(default)]
    pub last_score: f64,
    /// Target of the blind that produced [`Self::last_score`].
    ///
    /// Captured before ante progression, so it remains the completed blind's
    /// target even when the next blind has a larger requirement.
    #[serde(default)]
    pub last_clear_target: Option<f64>,
    pub log10p1_target: f64,
    pub log10p1_score: f64,
    /// `score / target`, clamped to `[0, 1]`.
    pub score_ratio: f64,
    pub hands_left: usize,
    pub discards_left: usize,
    pub hands_per_round: usize,
    pub discards_per_round: usize,

    // --- economy ---------------------------------------------------------
    pub money: usize,
    pub debt: usize,
    pub interest_max: usize,
    /// Cash needed for the next $5 interest increment (`1..=5`).
    pub interest_boundary_distance: usize,
    /// `money / interest_max`, clamped to `[0, 1]`.
    pub money_over_interest_cap: f64,
    pub reroll_cost: usize,
    pub free_rerolls: usize,

    // --- limits / resources ---------------------------------------------
    pub deck_size: usize,
    pub draw_pile_size: usize,
    pub hand_count: usize,
    pub hand_size_limit: usize,
    pub discard_pile_size: usize,
    pub joker_slots: usize,
    pub consumable_slots: usize,

    // --- progression -----------------------------------------------------
    pub hand_levels: Vec<HandLevelObs>,
    pub vouchers: Vec<String>,
    pub tags: Vec<String>,
    pub small_blind_tag: String,
    pub big_blind_tag: String,
    pub skips: usize,

    // --- run statistics --------------------------------------------------
    pub run_stats: RunStatsObs,

    // --- entities --------------------------------------------------------
    pub jokers: Vec<JokerObs>,
    pub consumables: Vec<ConsumableObs>,
    pub negative_consumables: Vec<ConsumableObs>,
    pub shop: ShopObs,
    pub open_pack: Option<OpenPackObs>,
    pub deck_composition: DeckComposition,
    /// Sorted, run-length encoded public known deck (version 4).
    ///
    /// Hidden cards are excluded, and entries carry no ids, positions, pile
    /// roles, or draw order. Older records without this field deserialize with
    /// an empty list.
    #[serde(default)]
    pub deck_cards: Vec<DeckCardObs>,
    pub hand: Vec<CardObs>,

    // --- hidden-information flags ---------------------------------------
    pub hidden_hand_count: usize,
    pub hidden_card_count: usize,
    pub hidden_joker_count: usize,

    // --- Micro planner context (version 2) ------------------------------
    /// Phase-gated survival feedback from the Micro planner. Empty at stages
    /// where it is not meaningful.
    #[serde(default)]
    pub micro_context: MicroContextObs,
}

/// Phase-gated Micro planner feedback attached to a macro observation.
///
/// Both halves are optional. The structural plan is:
///
/// | `stage` | `last_blind` | `current_blind` |
/// |---|---|---|
/// | `pre_blind`, `post_blind`, `shop`, `pack_open` | yes | no |
/// | `blind` | no | yes |
/// | `end`, `tarot_hand`, `spectral_hand` | no | no |
///
/// This keeps the past blind's outcome available to the macro decision that
/// follows it without mixing it into the running blind's current estimate.
/// Every value is a belief-aware planner estimate, not a hidden-card reveal.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MicroContextObs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_blind: Option<LastBlindObs>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_blind: Option<CurrentBlindObs>,
}

/// Outcome and estimate for the blind just played.
///
/// `p_clear`, `expected_cash`, and `margin` are planner estimates from before
/// the final Micro decision of that blind. `margin` is the estimated score
/// above the blind target on a clear, clamped at zero. None of them encode
/// hidden identities or future draw order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LastBlindObs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_clear: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_cash: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    #[serde(default)]
    pub cleared: bool,
    #[serde(default)]
    pub ante: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blind: Option<String>,
}

/// Estimate for the blind currently in progress.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CurrentBlindObs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_clear: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_cash: Option<f64>,
}

/// Raw Micro feedback the run loop carries between observations.
///
/// This is the unencoded form of [`MicroContextObs`]; [`MacroObservation`]
/// applies the stage gating when it encodes a state. The raw fields come
/// straight from [`MicroSummary`](super::data::MicroSummary) and
/// [`MicroOutcome`](super::data::MicroOutcome).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MicroContext {
    pub last_blind: Option<LastBlindFeedback>,
    pub current_blind: Option<MicroEstimate>,
}

/// Feedback from the blind that just ended.
#[derive(Debug, Clone, PartialEq)]
pub struct LastBlindFeedback {
    pub p_clear: Option<f64>,
    pub expected_cash: Option<f64>,
    pub margin: Option<f64>,
    pub cleared: bool,
    pub ante: usize,
    pub blind: Option<String>,
}

/// Feedback from a decision inside the current blind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroEstimate {
    pub p_clear: Option<f64>,
    pub expected_cash: Option<f64>,
}

impl MicroContext {
    /// Encode the context for `stage`, applying the phase gate.
    fn observation_for(&self, stage: &Stage) -> MicroContextObs {
        let stage = stage_key(stage);
        let include_last = matches!(stage, "pre_blind" | "post_blind" | "shop" | "pack_open");
        let include_current = stage == "blind";
        MicroContextObs {
            last_blind: if include_last {
                self.last_blind.as_ref().map(LastBlindObs::from)
            } else {
                None
            },
            current_blind: if include_current {
                self.current_blind.as_ref().map(CurrentBlindObs::from)
            } else {
                None
            },
        }
    }
}

impl From<&LastBlindFeedback> for LastBlindObs {
    fn from(feedback: &LastBlindFeedback) -> Self {
        Self {
            p_clear: feedback.p_clear.map(|value| finite(value).clamp(0.0, 1.0)),
            expected_cash: feedback.expected_cash.map(finite),
            margin: feedback.margin.map(finite),
            cleared: feedback.cleared,
            ante: feedback.ante,
            blind: feedback.blind.clone(),
        }
    }
}

impl From<&MicroEstimate> for CurrentBlindObs {
    fn from(estimate: &MicroEstimate) -> Self {
        Self {
            p_clear: estimate.p_clear.map(|value| finite(value).clamp(0.0, 1.0)),
            expected_cash: estimate.expected_cash.map(finite),
        }
    }
}

impl MacroObservation {
    /// Encode `game` for planning and logging.
    ///
    /// Hidden hand identities are masked through `Game::masked_for_planner()`.
    /// This is the context-free form; use [`Self::from_game_with_context`] when
    /// Micro survival feedback is available.
    pub fn from_game(game: &Game) -> Self {
        Self::from_game_with_context(game, None)
    }

    /// Encode `game` with the run loop's current [`MicroContext`].
    ///
    /// `micro_context` is phase-gated here: the current-blind estimate appears
    /// only at `blind`, and last-blind feedback only at the macro stages that
    /// can act on it. Passing `None` is identical to [`Self::from_game`].
    pub fn from_game_with_context(game: &Game, micro_context: Option<&MicroContext>) -> Self {
        let masked = game.masked_for_planner();
        let hand_cards = masked.available.cards();
        let hidden_hand_count = hand_cards
            .iter()
            .filter(|card| game.is_card_hidden(card.id))
            .count();

        let hand: Vec<CardObs> = hand_cards
            .iter()
            .enumerate()
            .map(|(position, card)| {
                let hidden = game.is_card_hidden(card.id);
                card_obs(position, card, hidden, game.is_card_debuffed(card))
            })
            .collect();

        let interest_max = game.interest_max().max(1);
        let target = game.required_score();
        let score = game.score;

        Self {
            schema_version: SCHEMA_VERSION,
            schema_name: SCHEMA_NAME.to_string(),
            deck: format!("{:?}", game.deck_variant),
            stake: format!("{:?}", game.stake),
            stage: stage_key(&game.stage).to_string(),
            ante: game.ante_current.as_usize(),
            ante_end: game.ante_end.as_usize(),
            round: game.round,
            blind: game.blind.map(|blind| blind_key(blind).to_string()),
            next_blind: blind_key(game.next_blind()).to_string(),
            boss: game.current_boss.map(|boss| format!("{boss:?}")),
            blind_target: finite(target),
            score: finite(score),
            last_score: finite(game.last_score),
            last_clear_target: game.last_clear_target.map(finite),
            log10p1_target: log10p1(target),
            log10p1_score: log10p1(score),
            score_ratio: ratio(score, target),
            hands_left: game.plays,
            discards_left: game.discards_remaining,
            hands_per_round: game.plays_per_round(),
            discards_per_round: game.discards_per_round(),
            money: game.money,
            debt: game.debt,
            interest_max,
            interest_boundary_distance: 5 - (game.money % 5),
            money_over_interest_cap: (game.money as f64 / interest_max as f64).clamp(0.0, 1.0),
            reroll_cost: game.reroll_cost,
            free_rerolls: game.free_rerolls,
            deck_size: game.deck.cards().len()
                + game.available.cards().len()
                + game.discarded.len(),
            draw_pile_size: game.deck.cards().len(),
            hand_count: game.available.cards().len(),
            hand_size_limit: game.hand_size(),
            discard_pile_size: game.discarded.len(),
            joker_slots: game.joker_slots(),
            consumable_slots: game.consumable_slots(),
            hand_levels: hand_levels(game),
            vouchers: game
                .vouchers
                .owned()
                .iter()
                .map(|voucher| voucher.id().to_string())
                .collect(),
            tags: game
                .tags
                .iter()
                .map(|instance| instance.tag.id().to_string())
                .collect(),
            small_blind_tag: game.small_blind_tag.id().to_string(),
            big_blind_tag: game.big_blind_tag.id().to_string(),
            skips: game.skips,
            run_stats: RunStatsObs::from_game(game),
            jokers: joker_obs(game),
            consumables: consumable_obs(&game.consumables, false),
            negative_consumables: consumable_obs(&game.negative_consumables, true),
            shop: ShopObs::from_game(game),
            open_pack: game.open_pack.as_ref().map(|open| OpenPackObs {
                description: open.description.clone(),
                picks_remaining: open.picks_remaining,
                contents: open
                    .contents
                    .iter()
                    .enumerate()
                    .map(|(index, content)| pack_content_obs(index, content))
                    .collect(),
            }),
            deck_composition: DeckComposition::from_game(game),
            deck_cards: deck_cards_obs(game),
            hand,
            hidden_hand_count,
            hidden_card_count: game.hidden_card_ids().len(),
            hidden_joker_count: game.hidden_joker_ids().len(),
            micro_context: micro_context
                .map(|context| context.observation_for(&game.stage))
                .unwrap_or_default(),
        }
    }
}

fn ratio(value: f64, target: f64) -> f64 {
    if target <= 0.0 || !target.is_finite() {
        return 0.0;
    }
    (value / target).clamp(0.0, 1.0)
}

/// `log10(1 + x)`, saturated so endless scores stay finite JSON numbers.
fn log10p1(value: f64) -> f64 {
    if !value.is_finite() {
        return 300.0;
    }
    (value.max(0.0) + 1.0).log10()
}

pub(super) fn finite(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else if value.is_sign_negative() {
        -1.0e300
    } else {
        1.0e300
    }
}

#[cfg(test)]
mod tests;
