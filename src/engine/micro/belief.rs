//! Belief state for boss-hidden hands.
//!
//! The client sorts hidden cards together with visible ones, so the resulting
//! hidden/visible pattern constrains the hidden identities. This module models
//! the visible slots, the hidden slot positions, the known unseen multiset,
//! and the observed rank/suit sort patterns. It samples complete hands whose
//! hidden assignments are consistent with those patterns.
//!
//! # Caller contract (no peeking)
//!
//! The module never reads a hidden identity from [`Game`]. Callers must pass:
//!
//! - the observed hand in slot order, normally from
//!   [`Game::masked_for_planner`] so hidden values are the placeholder,
//! - the ids of the hidden slots,
//! - the unseen multiset built from the player-known full deck composition
//!   minus visible/known cards. Use [`unseen_multiset`] or supply it directly.
//!
//! The unseen multiset may contain the true hidden identity; that is expected.
//! It must not be built by reading a hidden slot's value out of the live game.
//! Hidden slot ids are metadata (used only for the client's id tie-break), not
//! identities.

use std::collections::HashSet;
use std::error::Error;

use balatro_rs::{
    action::SortBy,
    available::sorted_ids,
    card::{Card, Edition, Suit, Value},
    game::Game,
};
use balatro_types::BossBlind;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};

use crate::balatrobot::BalatroBot;

/// Default number of rejected assignments allowed per accepted world.
pub const DEFAULT_REJECTION_CAP: usize = 4096;

/// How the active boss constrains hidden hand slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BossContext {
    /// No hidden-hand boss, or a boss with no additional identity constraint.
    #[default]
    None,
    /// The Fish hides replacement draws after a played hand.
    Fish,
    /// The House hides the opening deal; there may be no visible anchors.
    House,
    /// The Mark hides only face cards, so every hidden slot is a face card.
    Mark,
    /// The Wheel hides drawn cards at a fixed probability.
    Wheel,
}

impl BossContext {
    /// Map a boss blind to the belief-relevant hiding rule.
    pub fn from_boss(boss: Option<BossBlind>) -> Self {
        match boss {
            Some(BossBlind::Fish) => Self::Fish,
            Some(BossBlind::House) => Self::House,
            Some(BossBlind::Mark) => Self::Mark,
            Some(BossBlind::Wheel) => Self::Wheel,
            _ => Self::None,
        }
    }

    /// Whether every hidden slot is known to be a face card.
    pub fn hides_only_face_cards(self) -> bool {
        matches!(self, Self::Mark)
    }
}

/// One hand slot. Position is also the index in [`BeliefHand::slots`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    /// Position in the observed hand.
    pub position: usize,
    /// Stable card id. For a hidden slot this is the face-down card's id and
    /// is used only to reproduce the client's creation-order tie-break.
    pub id: usize,
    /// `Some(card)` for a visible slot, `None` for a hidden slot.
    pub visible: Option<Card>,
}

impl Slot {
    pub fn is_hidden(&self) -> bool {
        self.visible.is_none()
    }
}

/// Hidden/visible flags in the order produced by a client hand sort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortPattern {
    /// `true` for a hidden slot, in sorted order.
    pub hidden: Vec<bool>,
}

impl SortPattern {
    pub fn new(hidden: Vec<bool>) -> Self {
        Self { hidden }
    }

    /// Build a pattern from card ids listed in sorted order.
    pub fn from_sorted_ids(ids: &[usize], hidden_ids: &HashSet<usize>) -> Self {
        Self {
            hidden: ids.iter().map(|id| hidden_ids.contains(id)).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.hidden.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hidden.is_empty()
    }

    pub fn matches(&self, other: &Self) -> bool {
        self.hidden == other.hidden
    }
}

/// Compute the hidden/visible pattern left by sorting `cards` with the exact
/// client comparator.
pub fn sort_pattern(cards: &[Card], hidden_ids: &HashSet<usize>, sort_by: SortBy) -> SortPattern {
    SortPattern::from_sorted_ids(&sorted_ids(cards, sort_by), hidden_ids)
}

/// Compute both observed patterns from a complete hand and its hidden ids.
///
/// Use this in simulation where `cards` contains the true hidden values. For
/// live observation use [`observe_sort_patterns`] instead.
pub fn patterns_from_hand(
    cards: &[Card],
    hidden_ids: &HashSet<usize>,
) -> (SortPattern, SortPattern) {
    (
        sort_pattern(cards, hidden_ids, SortBy::Rank),
        sort_pattern(cards, hidden_ids, SortBy::Suit),
    )
}

/// Build the unseen multiset by removing one copy of each known/visible card
/// from an explicit full deck composition.
///
/// Matching ignores ids but treats rank, suit, enhancement, edition, seal, and
/// permanent bonus chips as part of the card identity. Cards in `known` that
/// do not occur in `full` are ignored. The caller is responsible for supplying
/// the full composition from player-known information only.
pub fn unseen_multiset(full: &[Card], known: &[Card]) -> Vec<Card> {
    let mut remaining = full.to_vec();
    for card in known {
        if let Some(index) = remaining
            .iter()
            .position(|candidate| same_identity(candidate, card))
        {
            remaining.remove(index);
        }
    }
    remaining
}

fn same_identity(a: &Card, b: &Card) -> bool {
    a.value == b.value
        && a.suit == b.suit
        && a.enhancement == b.enhancement
        && a.edition == b.edition
        && a.seal == b.seal
        && a.bonus_chips == b.bonus_chips
}

/// A complete hand in observed slot order with hidden identities filled in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BeliefWorld {
    pub hand: Vec<Card>,
}

/// Rejection-sampling limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleOptions {
    /// Maximum assignments tried before giving up on one world.
    pub max_attempts_per_world: usize,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            max_attempts_per_world: DEFAULT_REJECTION_CAP,
        }
    }
}

/// Visible slots, hidden slots, the unseen multiset, and observed patterns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BeliefHand {
    /// Observed hand in slot order. Hidden slots hold no identity.
    pub slots: Vec<Slot>,
    /// Player-known candidate identities for the hidden slots.
    pub unseen: Vec<Card>,
    /// Observed rank-sort pattern, if the hand was sorted by rank.
    pub rank_pattern: Option<SortPattern>,
    /// Observed suit-sort pattern, if the hand was sorted by suit.
    pub suit_pattern: Option<SortPattern>,
    /// Active boss hiding rule.
    pub boss: BossContext,
}

impl BeliefHand {
    /// Build a belief for a game state, optionally with observed patterns.
    ///
    /// Slots come from `game.available` in position order; hidden slots keep
    /// only their ids. The unseen multiset is the hidden hand cards' multiset
    /// plus the draw pile (`game.deck.cards()`), then filtered by the boss
    /// hiding rule. This is **player-known composition, not slot identities**:
    /// a hidden card has to be one of the cards that left the known full deck,
    /// so its identity legitimately appears in the multiset, but no hidden
    /// value is written into a slot. Sampling still shuffles the multiset, so
    /// the belief never asserts which hidden slot holds which card.
    ///
    /// The boss context is derived from `game.current_boss`. Live callers pass
    /// patterns from [`observe_sort_patterns`]; simulation/bench callers can
    /// attach patterns derived from the true hand with
    /// [`Self::with_patterns_from_hand`].
    pub fn from_game(
        game: &Game,
        rank_pattern: Option<SortPattern>,
        suit_pattern: Option<SortPattern>,
    ) -> Self {
        let cards = game.available.cards();
        let hidden_ids = game.hidden_card_ids();
        let mut unseen: Vec<Card> = cards
            .iter()
            .filter(|card| hidden_ids.contains(&card.id))
            .copied()
            .collect();
        unseen.extend(game.deck.cards());

        Self::from_observation(
            &cards,
            hidden_ids,
            unseen,
            BossContext::from_boss(game.current_boss),
        )
        .with_patterns(rank_pattern, suit_pattern)
    }

    /// Build a belief from an observed hand and the hidden slot ids.
    ///
    /// Hidden card values are deliberately discarded: only their ids are kept.
    /// This means passing an unmasked hand cannot leak identities through the
    /// belief. Attach patterns separately with [`Self::with_patterns`] (live)
    /// or [`Self::with_patterns_from_hand`] (simulation).
    pub fn from_observation(
        cards: &[Card],
        hidden_ids: &HashSet<usize>,
        unseen: Vec<Card>,
        boss: BossContext,
    ) -> Self {
        let slots = cards
            .iter()
            .enumerate()
            .map(|(position, card)| Slot {
                position,
                id: card.id,
                visible: (!hidden_ids.contains(&card.id)).then_some(*card),
            })
            .collect();

        Self {
            slots,
            unseen,
            rank_pattern: None,
            suit_pattern: None,
            boss,
        }
    }

    /// Attach patterns obtained from the live client.
    pub fn with_patterns(mut self, rank: Option<SortPattern>, suit: Option<SortPattern>) -> Self {
        self.rank_pattern = rank;
        self.suit_pattern = suit;
        self
    }

    /// Attach patterns from the live sort observation.
    pub fn with_sort_observation(self, observation: &SortObservation) -> Self {
        self.with_patterns(
            Some(observation.rank.clone()),
            Some(observation.suit.clone()),
        )
    }

    /// Fill both patterns by sorting `cards` with the client comparator.
    ///
    /// Simulation only: `cards` must contain the true hidden identities. For
    /// live placeholders the pattern would be meaningless.
    pub fn with_patterns_from_hand(mut self, cards: &[Card], hidden_ids: &HashSet<usize>) -> Self {
        let (rank, suit) = patterns_from_hand(cards, hidden_ids);
        self.rank_pattern = Some(rank);
        self.suit_pattern = Some(suit);
        self
    }

    pub fn hand_len(&self) -> usize {
        self.slots.len()
    }

    pub fn hidden_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_hidden()).count()
    }

    pub fn hidden_positions(&self) -> Vec<usize> {
        self.slots
            .iter()
            .filter(|slot| slot.is_hidden())
            .map(|slot| slot.position)
            .collect()
    }

    pub fn hidden_ids(&self) -> HashSet<usize> {
        self.slots
            .iter()
            .filter(|slot| slot.is_hidden())
            .map(|slot| slot.id)
            .collect()
    }

    /// Whether a complete hand reproduces every observed sort pattern.
    pub fn accepts(&self, hand: &[Card]) -> bool {
        let hidden_ids = self.hidden_ids();
        self.accepts_with(hand, &hidden_ids)
    }

    fn accepts_with(&self, hand: &[Card], hidden_ids: &HashSet<usize>) -> bool {
        if hand.len() != self.slots.len() {
            return false;
        }
        if let Some(pattern) = &self.rank_pattern
            && (pattern.len() != hand.len()
                || *pattern != sort_pattern(hand, hidden_ids, SortBy::Rank))
        {
            return false;
        }
        if let Some(pattern) = &self.suit_pattern
            && (pattern.len() != hand.len()
                || *pattern != sort_pattern(hand, hidden_ids, SortBy::Suit))
        {
            return false;
        }
        true
    }

    /// Sample up to `k` complete hands consistent with the observed patterns.
    ///
    /// Each accepted world is produced by shuffling the unseen multiset,
    /// taking one disjoint assignment for the hidden slots, and rejecting it
    /// if either observed sort pattern differs. Sampling stops early when
    /// [`SampleOptions::max_attempts_per_world`] consecutive rejections occur
    /// for a world. The fallback is therefore an empty or short result: an
    /// empty result means the belief is contradictory or the rejection cap was
    /// exhausted, and the caller must not treat it as a sampled hand.
    pub fn sample_worlds<R: Rng + ?Sized>(&self, k: usize, rng: &mut R) -> Vec<BeliefWorld> {
        self.sample_worlds_with(k, rng, SampleOptions::default())
    }

    pub fn sample_worlds_with<R: Rng + ?Sized>(
        &self,
        k: usize,
        rng: &mut R,
        options: SampleOptions,
    ) -> Vec<BeliefWorld> {
        if k == 0 || self.slots.is_empty() {
            return Vec::new();
        }

        let hidden_count = self.hidden_count();
        if hidden_count == 0 {
            return vec![BeliefWorld {
                hand: self.visible_hand(),
            }];
        }

        let pool: Vec<Card> = self
            .unseen
            .iter()
            .copied()
            .filter(|card| !self.boss.hides_only_face_cards() || card.is_face_card())
            .collect();
        if pool.len() < hidden_count {
            return Vec::new();
        }

        let hidden_ids = self.hidden_ids();
        let mut worlds = Vec::with_capacity(k);
        for _ in 0..k {
            let mut accepted = None;
            for _ in 0..options.max_attempts_per_world {
                let mut assignment = pool.clone();
                assignment.shuffle(rng);
                assignment.truncate(hidden_count);
                let hand = self.assemble_hand(&assignment);
                if self.accepts_with(&hand, &hidden_ids) {
                    accepted = Some(hand);
                    break;
                }
            }
            match accepted {
                Some(hand) => worlds.push(BeliefWorld { hand }),
                None => break,
            }
        }
        worlds
    }

    /// Deterministic convenience wrapper around [`Self::sample_worlds`].
    pub fn sample_worlds_seeded(&self, k: usize, seed: u64) -> Vec<BeliefWorld> {
        self.sample_worlds(k, &mut StdRng::seed_from_u64(seed))
    }

    fn visible_hand(&self) -> Vec<Card> {
        self.slots
            .iter()
            .map(|slot| slot.visible.unwrap_or_else(|| placeholder_card(slot.id)))
            .collect()
    }

    fn assemble_hand(&self, assignment: &[Card]) -> Vec<Card> {
        let mut next = assignment.iter();
        self.slots
            .iter()
            .map(|slot| match slot.visible {
                Some(card) => card,
                None => {
                    let mut card = *next.next().expect("assignment covers every hidden slot");
                    // Keep the face-down slot's observed id so the client's
                    // creation-order tie-break is reproduced exactly.
                    card.id = slot.id;
                    card
                }
            })
            .collect()
    }
}

fn placeholder_card(id: usize) -> Card {
    Card {
        value: Value::Two,
        suit: Suit::Spade,
        id,
        edition: Edition::Base,
        enhancement: None,
        seal: None,
        bonus_chips: 0,
    }
}

/// Both live sort patterns plus the hand restored to its original order.
#[derive(Debug, Clone)]
pub struct SortObservation {
    pub rank: SortPattern,
    pub suit: SortPattern,
    /// Post-rearrange game state, with the hand back in its original order.
    pub restored: Game,
}

/// Obtain the rank and suit hidden/visible patterns from the live client and
/// restore the original hand order.
///
/// This is deliberately not wired into the engine step loop: observing sort
/// patterns costs two extra RPC round-trips and a rearrange. Call it from an
/// explicit hidden-hand preprocessing path, once per decision and from that
/// decision's gamestate, so reveal/redraw changes are re-observed. On an error
/// after sorting, the live hand may be left in the last sorted order; callers
/// should re-read the gamestate before acting.
pub async fn observe_sort_patterns(
    bot: &BalatroBot,
) -> Result<SortObservation, Box<dyn Error + Send + Sync>> {
    let before = bot.get_gamestate().await?;
    observe_sort_patterns_from(bot, &before).await
}

/// [`observe_sort_patterns`] using an already-fetched game state.
pub async fn observe_sort_patterns_from(
    bot: &BalatroBot,
    before: &Game,
) -> Result<SortObservation, Box<dyn Error + Send + Sync>> {
    let original_ids = card_ids(&before.available.cards());
    let hidden_ids = before.hidden_card_ids().clone();

    if hidden_ids.is_empty() {
        let flags = vec![false; original_ids.len()];
        return Ok(SortObservation {
            rank: SortPattern::new(flags.clone()),
            suit: SortPattern::new(flags),
            restored: before.clone(),
        });
    }

    let rank_game = bot.sort_hand(SortBy::Rank).await?;
    let rank = SortPattern::from_sorted_ids(&card_ids(&rank_game.available.cards()), &hidden_ids);

    let suit_game = bot.sort_hand(SortBy::Suit).await?;
    let suit = SortPattern::from_sorted_ids(&card_ids(&suit_game.available.cards()), &hidden_ids);

    let current_ids = card_ids(&suit_game.available.cards());
    let order = restore_order(&original_ids, &current_ids)
        .ok_or("live hand changed while observing sort patterns")?;
    let restored = bot.rearrange_hand(&order).await?;

    Ok(SortObservation {
        rank,
        suit,
        restored,
    })
}

fn card_ids(cards: &[Card]) -> Vec<usize> {
    cards.iter().map(|card| card.id).collect()
}

/// Build the `rearrange` order that puts `current_ids` back into the order of
/// `original_ids`. Each entry is a current index.
fn restore_order(original_ids: &[usize], current_ids: &[usize]) -> Option<Vec<usize>> {
    if original_ids.len() != current_ids.len() {
        return None;
    }
    let mut order = Vec::with_capacity(original_ids.len());
    for id in original_ids {
        let position = current_ids.iter().position(|current| current == id)?;
        order.push(position);
    }
    Some(order)
}

#[cfg(test)]
mod tests;
