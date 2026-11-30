//! Serialisable macro observation.
//!
//! [`MacroObservation`] is the encoder the run controller and the RL pipeline
//! share. It is versioned ([`SCHEMA_VERSION`]), deterministic, and contains no
//! future information:
//!
//! - No draw order. The deck is encoded as composition counts only.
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

use std::collections::BTreeMap;

use balatro_rs::{
    card::{Card, Edition, Enhancement, Seal, Suit, Value},
    consumable::Consumable,
    game::Game,
    joker::{JokerState, Jokers, SelectorValue},
    pack::{PackContent, PackSize},
    rank::HandRank,
    shop::ShopOffer,
    stage::{Blind, Stage},
};
use serde::{Deserialize, Serialize};

/// Version of the observation JSON schema.
///
/// Version 2 adds the optional [`MicroContextObs`] block. Version-1 records
/// lack the field and deserialize with an empty context.
pub const SCHEMA_VERSION: u32 = 2;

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
    pub hand: Vec<CardObs>,

    // --- hidden-information flags ---------------------------------------
    pub hidden_hand_count: usize,
    pub hidden_card_count: usize,
    pub hidden_joker_count: usize,

    // --- Micro planner context (version 2) ------------------------------
    /// Phase-gated survival feedback from the Micro planner. Empty for
    /// version-1 records and for stages where it is not meaningful.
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
            stage: stage_key(&game.stage).to_string(),
            ante: game.ante_current.as_usize(),
            ante_end: game.ante_end.as_usize(),
            round: game.round,
            blind: game.blind.map(|blind| blind_key(blind).to_string()),
            next_blind: blind_key(game.next_blind()).to_string(),
            boss: game.current_boss.map(|boss| format!("{boss:?}")),
            blind_target: finite(target),
            score: finite(score),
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
            hand,
            hidden_hand_count,
            hidden_card_count: game.hidden_card_ids().len(),
            hidden_joker_count: game.hidden_joker_ids().len(),
            micro_context: micro_context
                .map(|context| context.observation_for(&game.stage))
                .unwrap_or_default(),
        }
    }

    /// Compact one-line JSON, suitable for JSONL.
    pub fn to_json_line(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

/// One scored hand type's level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HandLevelObs {
    pub rank: String,
    pub level: usize,
    pub chips: f64,
    pub mult: f64,
    pub plays: usize,
}

/// Run-level counters the macro mechanics read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunStatsObs {
    pub total_hands_played: usize,
    pub hands_played_this_round: usize,
    pub unused_discards: usize,
    pub rerolls_this_shop: usize,
    pub packs_skipped: usize,
    pub cards_sold: usize,
    pub jokers_sold: usize,
    pub cards_added: usize,
    pub cards_destroyed: usize,
    pub bosses_defeated: usize,
    pub tarots_used: usize,
    pub planets_used: Vec<String>,
}

impl RunStatsObs {
    fn from_game(game: &Game) -> Self {
        Self {
            total_hands_played: game.total_hands_played,
            hands_played_this_round: game.hands_played_this_round,
            unused_discards: game.unused_discards,
            rerolls_this_shop: game.rerolls_this_shop,
            packs_skipped: game.packs_skipped,
            cards_sold: game.cards_sold,
            jokers_sold: game.jokers_sold,
            cards_added: game.cards_added,
            cards_destroyed: game.cards_destroyed,
            bosses_defeated: game.bosses_defeated,
            tarots_used: game.tarots_used,
            planets_used: game
                .planets_used
                .iter()
                .map(|planet| planet.id().to_string())
                .collect(),
        }
    }
}

/// Sticker flags carried by a Joker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StickersObs {
    pub eternal: bool,
    pub perishable: bool,
    pub rental: bool,
}

/// Per-instance Joker state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JokerStateObs {
    pub counter: f64,
    pub aux: f64,
    pub selector: Option<String>,
    pub sell_bonus: usize,
}

/// One owned Joker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JokerObs {
    pub order: usize,
    pub key: String,
    pub name: String,
    pub hidden: bool,
    pub edition: String,
    pub stickers: StickersObs,
    pub state: Option<JokerStateObs>,
    pub sell_value: usize,
    pub cost: usize,
    pub rarity: String,
}

/// One held consumable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsumableObs {
    pub index: usize,
    pub key: String,
    pub name: String,
    pub kind: String,
    pub sell_value: usize,
    pub min_targets: usize,
    pub max_targets: usize,
    pub negative: bool,
}

/// Current shop shelf.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShopObs {
    pub jokers: Vec<ShopOfferObs>,
    pub consumables: Vec<ShopOfferObs>,
    pub vouchers: Vec<ShopOfferObs>,
    pub playing_cards: Vec<ShopOfferObs>,
    pub packs: Vec<ShopOfferObs>,
}

/// One shelf offer, with the fields a purchase decision needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShopOfferObs {
    pub index: usize,
    pub key: String,
    pub name: String,
    pub listed_cost: usize,
    pub effective_cost: usize,
    pub free: bool,
    pub affordable: bool,
    pub details: ShopOfferDetails,
}

/// Type-specific shop offer details.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShopOfferDetails {
    Joker {
        rarity: String,
        edition: String,
        stickers: StickersObs,
        state: JokerStateObs,
        cost: usize,
    },
    Consumable {
        consumable_kind: String,
        min_targets: usize,
        max_targets: usize,
    },
    Voucher {
        owned: bool,
    },
    PlayingCard {
        card: CardObs,
    },
    Pack {
        category: String,
        size: String,
        picks_allowed: usize,
    },
}

impl ShopObs {
    fn from_game(game: &Game) -> Self {
        let discount = game.vouchers.discount_pct();
        Self {
            jokers: game
                .shop
                .jokers
                .iter()
                .enumerate()
                .map(|(index, offer)| joker_offer_obs(game, index, offer, discount))
                .collect(),
            consumables: game
                .shop
                .consumables
                .iter()
                .enumerate()
                .map(|(index, offer)| consumable_offer_obs(game, index, offer, discount))
                .collect(),
            vouchers: game
                .shop
                .vouchers
                .iter()
                .enumerate()
                .map(|(index, offer)| voucher_offer_obs(game, index, offer))
                .collect(),
            playing_cards: game
                .shop
                .cards
                .iter()
                .enumerate()
                .map(|(index, offer)| card_offer_obs(game, index, offer, discount))
                .collect(),
            packs: game
                .shop
                .packs
                .iter()
                .enumerate()
                .map(|(index, offer)| pack_offer_obs(game, index, offer, discount))
                .collect(),
        }
    }
}

/// The currently open pack. Contents are visible only here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenPackObs {
    pub description: String,
    pub picks_remaining: usize,
    pub contents: Vec<PackContentObs>,
}

/// One visible pack content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackContentObs {
    pub index: usize,
    pub key: String,
    pub name: String,
    pub kind: String,
    pub min_targets: usize,
    pub max_targets: usize,
    pub card: Option<CardObs>,
}

/// One playing card. Identity fields are `None` when `hidden`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CardObs {
    pub position: usize,
    /// Card id, or `None` for a hidden card (ids can correlate with deck
    /// creation order, so they are identity-bearing too).
    pub id: Option<usize>,
    pub hidden: bool,
    pub rank: Option<String>,
    pub suit: Option<String>,
    pub enhancement: Option<String>,
    pub edition: Option<String>,
    pub seal: Option<String>,
    pub debuff: bool,
    pub bonus_chips: i32,
}

/// Known deck composition, never order.
///
/// Counts every card whose identity the player can see: draw pile, discard
/// pile, and visible hand cards. Face-down cards are excluded, so
/// `total` can be smaller than the global `deck_size`; the difference is the
/// hidden count.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeckComposition {
    pub total: usize,
    pub by_rank: BTreeMap<String, usize>,
    pub by_suit: BTreeMap<String, usize>,
    pub by_enhancement: BTreeMap<String, usize>,
    pub by_edition: BTreeMap<String, usize>,
    pub by_seal: BTreeMap<String, usize>,
}

impl DeckComposition {
    fn from_game(game: &Game) -> Self {
        let mut cards: Vec<Card> = game.deck.cards();
        cards.extend(game.available.cards());
        cards.extend(game.discarded.iter().copied());
        cards.retain(|card| !game.is_card_hidden(card.id));

        let mut composition = Self {
            total: cards.len(),
            ..Self::default()
        };
        for card in cards {
            *composition
                .by_rank
                .entry(value_key(card.value).to_string())
                .or_default() += 1;
            *composition
                .by_suit
                .entry(suit_key(card.suit).to_string())
                .or_default() += 1;
            *composition
                .by_enhancement
                .entry(enhancement_key(card.enhancement).to_string())
                .or_default() += 1;
            *composition
                .by_edition
                .entry(edition_key(card.edition).to_string())
                .or_default() += 1;
            *composition
                .by_seal
                .entry(seal_key(card.seal).to_string())
                .or_default() += 1;
        }
        composition
    }
}

// ---------------------------------------------------------------------------
// Encoding helpers
// ---------------------------------------------------------------------------

fn hand_levels(game: &Game) -> Vec<HandLevelObs> {
    SCORING_RANKS
        .iter()
        .map(|rank| {
            let level = game.planetarium.level(*rank);
            HandLevelObs {
                rank: rank.id().to_string(),
                level: level.level,
                chips: finite(level.chips),
                mult: finite(level.mult),
                plays: level.plays,
            }
        })
        .collect()
}

fn joker_obs(game: &Game) -> Vec<JokerObs> {
    game.jokers
        .iter()
        .enumerate()
        .map(|(order, joker)| {
            let hidden = game.is_joker_hidden(joker.instance_id());
            if hidden {
                return JokerObs {
                    order,
                    key: "hidden".to_string(),
                    name: "hidden".to_string(),
                    hidden: true,
                    edition: "hidden".to_string(),
                    stickers: StickersObs {
                        eternal: false,
                        perishable: false,
                        rental: false,
                    },
                    state: None,
                    sell_value: 0,
                    cost: 0,
                    rarity: "hidden".to_string(),
                };
            }
            let stickers = joker.stickers();
            JokerObs {
                order,
                key: joker.id().to_string(),
                name: joker.name().to_string(),
                hidden: false,
                edition: edition_key(joker.edition()).to_string(),
                stickers: StickersObs {
                    eternal: stickers.eternal,
                    perishable: stickers.perishable,
                    rental: stickers.rental,
                },
                state: Some(joker_state_obs(joker.state())),
                sell_value: joker.sell_value(),
                cost: joker.cost(),
                rarity: format!("{:?}", joker.rarity()).to_lowercase(),
            }
        })
        .collect()
}

fn joker_state_obs(state: JokerState) -> JokerStateObs {
    JokerStateObs {
        counter: state.counter as f64,
        aux: state.aux as f64,
        selector: state.selector.map(selector_key),
        sell_bonus: state.sell_bonus,
    }
}

fn selector_key(selector: SelectorValue) -> String {
    match selector {
        SelectorValue::Suit(suit) => format!("suit:{}", suit_key(suit)),
        SelectorValue::Value(value) => format!("value:{}", value_key(value)),
        SelectorValue::RankSuit(value, suit) => {
            format!("rank_suit:{}:{}", value_key(value), suit_key(suit))
        }
        SelectorValue::HandRank(rank) => format!("hand_rank:{}", rank.id()),
    }
}

fn consumable_obs(consumables: &[Consumable], negative: bool) -> Vec<ConsumableObs> {
    consumables
        .iter()
        .enumerate()
        .map(|(index, consumable)| {
            let (min_targets, max_targets) = match consumable {
                Consumable::Planet(_) => (0, 0),
                Consumable::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets()),
                Consumable::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets()),
            };
            ConsumableObs {
                index,
                key: consumable.id().to_string(),
                name: consumable.name().to_string(),
                kind: consumable.type_label().to_string(),
                sell_value: consumable.sell_value(),
                min_targets,
                max_targets,
                negative,
            }
        })
        .collect()
}

fn joker_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<Jokers>,
    discount: usize,
) -> ShopOfferObs {
    let cost = offer.effective_cost(discount);
    let stickers = offer.item.stickers();
    ShopOfferObs {
        index,
        key: offer.item.id().to_string(),
        name: offer.item.name().to_string(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: affordable(game, cost),
        details: ShopOfferDetails::Joker {
            rarity: format!("{:?}", offer.item.rarity()).to_lowercase(),
            edition: edition_key(offer.item.edition()).to_string(),
            stickers: StickersObs {
                eternal: stickers.eternal,
                perishable: stickers.perishable,
                rental: stickers.rental,
            },
            state: joker_state_obs(offer.item.state()),
            cost: offer.item.cost(),
        },
    }
}

fn consumable_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<Consumable>,
    discount: usize,
) -> ShopOfferObs {
    let cost = offer.effective_cost(discount);
    let (min_targets, max_targets) = match &offer.item {
        Consumable::Planet(_) => (0, 0),
        Consumable::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets()),
        Consumable::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets()),
    };
    ShopOfferObs {
        index,
        key: offer.item.id().to_string(),
        name: offer.item.name().to_string(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: affordable(game, cost),
        details: ShopOfferDetails::Consumable {
            consumable_kind: offer.item.type_label().to_string(),
            min_targets,
            max_targets,
        },
    }
}

fn voucher_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<balatro_rs::voucher::Voucher>,
) -> ShopOfferObs {
    // Vouchers are never discounted, and cannot be bought into debt.
    let cost = offer.effective_cost(0);
    ShopOfferObs {
        index,
        key: offer.item.id().to_string(),
        name: offer.item.name().to_string(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: !offer.owned && cost <= game.money,
        details: ShopOfferDetails::Voucher { owned: offer.owned },
    }
}

fn card_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<Card>,
    discount: usize,
) -> ShopOfferObs {
    let cost = offer.effective_cost(discount);
    ShopOfferObs {
        index,
        key: "playing_card".to_string(),
        name: offer.item.to_string(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: affordable(game, cost),
        details: ShopOfferDetails::PlayingCard {
            card: card_obs(index, &offer.item, false, false),
        },
    }
}

fn pack_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<balatro_rs::pack::Pack>,
    discount: usize,
) -> ShopOfferObs {
    let cost = offer.effective_cost(discount);
    ShopOfferObs {
        index,
        key: pack_key(&offer.item),
        name: offer.item.description(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: affordable(game, cost),
        details: ShopOfferDetails::Pack {
            category: pack_category_key(offer.item.category).to_string(),
            size: pack_size_key(offer.item.size).to_string(),
            picks_allowed: offer.item.picks_allowed(),
        },
    }
}

fn pack_content_obs(index: usize, content: &PackContent) -> PackContentObs {
    let (min_targets, max_targets, card) = match content {
        PackContent::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets(), None),
        PackContent::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets(), None),
        PackContent::PlayingCard(card) => (0, 0, Some(card_obs(index, card, false, false))),
        PackContent::Planet(_) | PackContent::Joker(_) => (0, 0, None),
    };
    let key = match content {
        PackContent::Tarot(tarot) => tarot.id().to_string(),
        PackContent::Spectral(spectral) => spectral.id().to_string(),
        PackContent::Planet(planet) => planet.id().to_string(),
        PackContent::Joker(joker) => joker.id().to_string(),
        PackContent::PlayingCard(card) => format!("card:{}", card_display_key(card)),
    };
    PackContentObs {
        index,
        key,
        name: content.name(),
        kind: content.type_label().to_string(),
        min_targets,
        max_targets,
        card,
    }
}

fn card_obs(position: usize, card: &Card, hidden: bool, debuff: bool) -> CardObs {
    if hidden {
        return CardObs {
            position,
            id: None,
            hidden: true,
            rank: None,
            suit: None,
            enhancement: None,
            edition: None,
            seal: None,
            debuff: false,
            bonus_chips: 0,
        };
    }
    CardObs {
        position,
        id: Some(card.id),
        hidden: false,
        rank: Some(value_key(card.value).to_string()),
        suit: Some(suit_key(card.suit).to_string()),
        enhancement: Some(enhancement_key(card.enhancement).to_string()),
        edition: Some(edition_key(card.edition).to_string()),
        seal: Some(seal_key(card.seal).to_string()),
        debuff,
        bonus_chips: card.bonus_chips,
    }
}

fn affordable(game: &Game, cost: usize) -> bool {
    if cost <= game.money {
        return true;
    }
    let shortfall = (cost - game.money) as i64;
    (game.debt as i64 + shortfall) <= game.credit_limit()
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

fn finite(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else if value.is_sign_negative() {
        -1.0e300
    } else {
        1.0e300
    }
}

fn stage_key(stage: &Stage) -> &'static str {
    match stage {
        Stage::PreBlind() => "pre_blind",
        Stage::Blind(_) => "blind",
        Stage::PostBlind() => "post_blind",
        Stage::Shop() => "shop",
        Stage::PackOpen() => "pack_open",
        Stage::TarotHand(_) => "tarot_hand",
        Stage::SpectralHand(_) => "spectral_hand",
        Stage::End(_) => "end",
    }
}

pub(crate) fn blind_key(blind: Blind) -> &'static str {
    match blind {
        Blind::Small => "small",
        Blind::Big => "big",
        Blind::Boss => "boss",
    }
}

fn value_key(value: Value) -> &'static str {
    match value {
        Value::Two => "two",
        Value::Three => "three",
        Value::Four => "four",
        Value::Five => "five",
        Value::Six => "six",
        Value::Seven => "seven",
        Value::Eight => "eight",
        Value::Nine => "nine",
        Value::Ten => "ten",
        Value::Jack => "jack",
        Value::Queen => "queen",
        Value::King => "king",
        Value::Ace => "ace",
    }
}

fn suit_key(suit: Suit) -> &'static str {
    match suit {
        Suit::Spade => "spade",
        Suit::Club => "club",
        Suit::Heart => "heart",
        Suit::Diamond => "diamond",
    }
}

fn enhancement_key(enhancement: Option<Enhancement>) -> &'static str {
    match enhancement {
        None => "none",
        Some(Enhancement::Bonus) => "bonus",
        Some(Enhancement::Mult) => "mult",
        Some(Enhancement::Wild) => "wild",
        Some(Enhancement::Glass) => "glass",
        Some(Enhancement::Steel) => "steel",
        Some(Enhancement::Stone) => "stone",
        Some(Enhancement::Gold) => "gold",
        Some(Enhancement::Lucky) => "lucky",
    }
}

fn edition_key(edition: Edition) -> &'static str {
    match edition {
        Edition::Base => "base",
        Edition::Foil => "foil",
        Edition::Holographic => "holographic",
        Edition::Polychrome => "polychrome",
        Edition::Negative => "negative",
    }
}

fn seal_key(seal: Option<Seal>) -> &'static str {
    match seal {
        None => "none",
        Some(Seal::Gold) => "gold",
        Some(Seal::Red) => "red",
        Some(Seal::Blue) => "blue",
        Some(Seal::Purple) => "purple",
    }
}

fn pack_category_key(category: balatro_rs::pack::PackCategory) -> &'static str {
    category.id()
}

fn pack_size_key(size: PackSize) -> &'static str {
    size.id()
}

fn pack_key(pack: &balatro_rs::pack::Pack) -> String {
    format!(
        "p_{}_{}",
        pack_category_key(pack.category),
        pack_size_key(pack.size)
    )
}

fn card_display_key(card: &Card) -> String {
    format!("{}-{}", value_key(card.value), suit_key(card.suit))
}

#[cfg(test)]
mod tests {
    use balatro_rs::{
        available::Available,
        config::Config,
        deck::Deck,
        joker::{Jokers, TheJoker},
        shop::ShopOffer,
        stage::Blind,
        tarot::Tarot,
        voucher::Voucher,
    };

    use super::*;

    fn blind_game() -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.deck = Deck::new();
        game.available = Available::from_cards(
            [
                Card::new(Value::Ace, Suit::Heart),
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::Queen, Suit::Club),
            ]
            .into_iter()
            .map(|card| (card, false))
            .collect(),
        );
        game
    }

    fn sample_context() -> MicroContext {
        MicroContext {
            last_blind: Some(LastBlindFeedback {
                p_clear: Some(0.75),
                expected_cash: Some(4.0),
                margin: Some(12.5),
                cleared: true,
                ante: 1,
                blind: Some("small".to_string()),
            }),
            current_blind: Some(MicroEstimate {
                p_clear: Some(0.5),
                expected_cash: Some(2.0),
            }),
        }
    }

    fn shop_game() -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Shop();
        game.money = 12;
        game.shop.jokers.push(ShopOffer::with_cost(
            Jokers::TheJoker(TheJoker::default()),
            4,
            false,
        ));
        game.shop
            .vouchers
            .push(ShopOffer::with_cost(Voucher::Grabber, 10, false));
        game.shop.consumables.push(ShopOffer::with_cost(
            Consumable::Tarot(Tarot::Hermit),
            3,
            false,
        ));
        game
    }

    #[test]
    fn observation_round_trips_through_json() {
        let game = shop_game();
        let observation = MacroObservation::from_game(&game);
        let line = observation.to_json_line().expect("serialize");
        let decoded: MacroObservation = serde_json::from_str(&line).expect("deserialize");
        assert_eq!(decoded, observation);
        assert_eq!(observation.schema_version, SCHEMA_VERSION);
        assert_eq!(observation.schema_name, SCHEMA_NAME);
        assert_eq!(observation.micro_context, MicroContextObs::default());
    }

    #[test]
    fn observation_v2_round_trips_with_micro_context() {
        let game = shop_game();
        let observation = MacroObservation::from_game_with_context(&game, Some(&sample_context()));
        assert_eq!(observation.schema_version, 2);
        let last = observation
            .micro_context
            .last_blind
            .as_ref()
            .expect("shop exposes last blind");
        assert_eq!(last.p_clear, Some(0.75));
        assert_eq!(last.expected_cash, Some(4.0));
        assert_eq!(last.margin, Some(12.5));
        assert!(last.cleared);
        assert_eq!(last.ante, 1);
        assert_eq!(last.blind.as_deref(), Some("small"));
        assert!(observation.micro_context.current_blind.is_none());

        let line = observation.to_json_line().expect("serialize");
        let decoded: MacroObservation = serde_json::from_str(&line).expect("deserialize");
        assert_eq!(decoded, observation);
        assert_eq!(
            decoded.micro_context.last_blind,
            observation.micro_context.last_blind
        );
    }

    #[test]
    fn version_one_observation_without_micro_context_is_empty() {
        let game = shop_game();
        let observation = MacroObservation::from_game_with_context(&game, Some(&sample_context()));
        let mut value = serde_json::to_value(&observation).expect("json value");
        value["schema_version"] = serde_json::json!(1);
        value
            .as_object_mut()
            .expect("object")
            .remove("micro_context");

        let decoded: MacroObservation = serde_json::from_value(value).expect("v1 observation");
        assert_eq!(decoded.schema_version, 1);
        assert_eq!(decoded.micro_context, MicroContextObs::default());
        assert!(decoded.micro_context.last_blind.is_none());
        assert!(decoded.micro_context.current_blind.is_none());
    }

    #[test]
    fn micro_context_is_phase_gated() {
        let context = sample_context();

        let shop = MacroObservation::from_game_with_context(&shop_game(), Some(&context));
        assert!(shop.micro_context.last_blind.is_some());
        assert!(shop.micro_context.current_blind.is_none());

        let mut pre_blind_game = Game::new(Config::new());
        pre_blind_game.stage = Stage::PreBlind();
        let pre_blind = MacroObservation::from_game_with_context(&pre_blind_game, Some(&context));
        assert!(pre_blind.micro_context.last_blind.is_some());
        assert!(pre_blind.micro_context.current_blind.is_none());

        let blind = MacroObservation::from_game_with_context(&blind_game(), Some(&context));
        assert!(blind.micro_context.last_blind.is_none());
        let current = blind
            .micro_context
            .current_blind
            .as_ref()
            .expect("blind exposes current estimate");
        assert_eq!(current.p_clear, Some(0.5));
        assert_eq!(current.expected_cash, Some(2.0));

        let mut end_game = shop_game();
        end_game.stage = Stage::End(balatro_rs::stage::End::Lose);
        let end = MacroObservation::from_game_with_context(&end_game, Some(&context));
        assert!(end.micro_context.last_blind.is_none());
        assert!(end.micro_context.current_blind.is_none());
    }

    #[test]
    fn hidden_hand_card_identity_is_absent() {
        let hidden = Card::new(Value::Ace, Suit::Heart);
        let visible = Card::new(Value::Two, Suit::Club);
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.deck = Deck::new();
        game.available = Available::from_cards(vec![(hidden, false), (visible, false)]);
        game.hide_card(hidden.id);

        let observation = MacroObservation::from_game(&game);
        assert_eq!(observation.hidden_hand_count, 1);
        assert!(observation.hand[0].hidden);
        assert!(observation.hand[0].id.is_none());
        assert!(observation.hand[0].rank.is_none());
        assert!(observation.hand[0].suit.is_none());
        // The masked placeholder is a Two of Spades; it must not leak either.
        assert_ne!(observation.hand[0].rank.as_deref(), Some("two"));
        assert_ne!(observation.hand[0].suit.as_deref(), Some("spade"));

        let line = observation.to_json_line().expect("serialize");
        // The hidden Ace of Hearts is the only Ace/Heart in the state.
        assert!(!line.contains("\"ace\""), "leaked rank: {line}");
        assert!(!line.contains("\"heart\""), "leaked suit: {line}");
        // The visible card is still encoded.
        assert_eq!(observation.hand[1].rank.as_deref(), Some("two"));
        assert_eq!(observation.hand[1].suit.as_deref(), Some("club"));
        assert_eq!(observation.deck_composition.total, 1);
    }

    #[test]
    fn shop_observation_carries_key_fields() {
        let observation = MacroObservation::from_game(&shop_game());
        assert_eq!(observation.stage, "shop");
        assert_eq!(observation.ante, 1);
        assert_eq!(observation.money, 12);
        assert_eq!(observation.shop.jokers.len(), 1);
        assert_eq!(observation.shop.vouchers.len(), 1);
        assert_eq!(observation.shop.consumables.len(), 1);
        assert_eq!(observation.shop.jokers[0].effective_cost, 4);
        assert!(observation.shop.jokers[0].affordable);
        assert!(matches!(
            observation.shop.vouchers[0].details,
            ShopOfferDetails::Voucher { owned: false }
        ));
        assert_eq!(observation.hand_levels.len(), SCORING_RANKS.len());
        assert_eq!(observation.hand_levels[0].rank, HandRank::HighCard.id());
    }

    #[test]
    fn blind_observation_carries_target_and_hand() {
        let observation = MacroObservation::from_game(&blind_game());
        assert_eq!(observation.stage, "blind");
        assert_eq!(observation.blind.as_deref(), Some("small"));
        assert_eq!(observation.hand.len(), 3);
        assert_eq!(observation.hand_count, 3);
        assert!(observation.blind_target > 0.0);
        assert!(observation.score_ratio <= 1.0);
        assert!(observation.log10p1_target > 0.0);
        assert_eq!(observation.hidden_hand_count, 0);
        assert_eq!(observation.deck_composition.total, 3);
    }

    #[test]
    fn deck_composition_is_counts_not_order() {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Shop();
        let mut deck = Deck::new();
        deck.push(Card::new(Value::Two, Suit::Spade));
        deck.push(Card::new(Value::Ace, Suit::Diamond));
        deck.push(Card::new(Value::Ace, Suit::Diamond));
        game.deck = deck;

        let observation = MacroObservation::from_game(&game);
        assert_eq!(observation.deck_composition.by_rank.get("ace"), Some(&2));
        assert_eq!(
            observation.deck_composition.by_suit.get("diamond"),
            Some(&2)
        );
        assert_eq!(observation.deck_composition.by_rank.get("two"), Some(&1));
        assert_eq!(observation.deck_composition.total, 3);
        assert_eq!(observation.draw_pile_size, 3);
    }
}
