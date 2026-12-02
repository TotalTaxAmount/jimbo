//! Card, Joker-state, hand-level, and run-stat observation records.

use balatro_rs::{
    card::Card,
    game::Game,
    joker::{JokerState, SelectorValue},
};
use serde::{Deserialize, Serialize};

use super::convert::{edition_key, enhancement_key, seal_key, suit_key, value_key};
use super::{SCORING_RANKS, finite};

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
    pub(super) fn from_game(game: &Game) -> Self {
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

pub(super) fn hand_levels(game: &Game) -> Vec<HandLevelObs> {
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

pub(super) fn joker_state_obs(state: JokerState) -> JokerStateObs {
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

pub(super) fn card_obs(position: usize, card: &Card, hidden: bool, debuff: bool) -> CardObs {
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

pub(super) fn card_display_key(card: &Card) -> String {
    format!("{}-{}", value_key(card.value), suit_key(card.suit))
}
