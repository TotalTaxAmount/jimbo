//! Deck, Joker, and consumable observation records.

use std::collections::BTreeMap;

use balatro_rs::{card::Card, consumable::Consumable, game::Game};
use serde::{Deserialize, Serialize};

use super::cards::{JokerStateObs, StickersObs, joker_state_obs};
use super::convert::{edition_key, enhancement_key, seal_key, suit_key, value_key};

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

/// One public deck signature and its multiplicity.
///
/// `count` is the number of physical cards that share these five identity
/// axes. The entry carries no card id, draw index, pile position, pile role,
/// or draw order, so it is safe to log and replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeckCardObs {
    pub rank: String,
    pub suit: String,
    pub enhancement: String,
    pub edition: String,
    pub seal: String,
    pub count: usize,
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
    pub(super) fn from_game(game: &Game) -> Self {
        let cards = known_deck_cards(game);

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

/// The public known deck: remaining draw pile, visible hand, and discard pile.
///
/// Any card whose identity is hidden is removed, so hidden cards contribute
/// only to the hidden counters and never to a deck signature. Both
/// [`DeckComposition`] and the per-card deck set are built from this one helper
/// so they cannot drift.
pub(super) fn known_deck_cards(game: &Game) -> Vec<Card> {
    let mut cards: Vec<Card> = game.deck.cards();
    cards.extend(game.available.cards());
    cards.extend(game.discarded.iter().copied());
    cards.retain(|card| !game.is_card_hidden(card.id));
    cards
}

/// Run-length encoded public deck, sorted by the five identity axes.
///
/// Duplicate signatures collapse into one entry with `count` equal to the
/// number of physical cards. Sorting is deterministic, which keeps corpus
/// hashes and diffs stable even though the model is permutation-invariant.
pub(super) fn deck_cards_obs(game: &Game) -> Vec<DeckCardObs> {
    let mut counts: BTreeMap<(String, String, String, String, String), usize> = BTreeMap::new();
    for card in known_deck_cards(game) {
        let signature = (
            value_key(card.value).to_string(),
            suit_key(card.suit).to_string(),
            enhancement_key(card.enhancement).to_string(),
            edition_key(card.edition).to_string(),
            seal_key(card.seal).to_string(),
        );
        *counts.entry(signature).or_default() += 1;
    }
    counts
        .into_iter()
        .map(
            |((rank, suit, enhancement, edition, seal), count)| DeckCardObs {
                rank,
                suit,
                enhancement,
                edition,
                seal,
                count,
            },
        )
        .collect()
}

pub(super) fn joker_obs(game: &Game) -> Vec<JokerObs> {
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

pub(super) fn consumable_obs(consumables: &[Consumable], negative: bool) -> Vec<ConsumableObs> {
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
