//! Suit selection and suit-conversion Tarot scoring.

use balatro_rs::{card::Suit, game::Game, stage::Stage};

use super::jokers::has_joker;

fn suit_index(suit: Suit) -> usize {
    match suit {
        Suit::Spade => 0,
        Suit::Heart => 1,
        Suit::Club => 2,
        Suit::Diamond => 3,
    }
}

/// The suit the run is actually building toward.
///
/// Counts every card the run owns (draw pile, current hand, discard pile) and
/// adds a weight for suit-synergy Jokers. A dedicated suit Joker beats an even
/// deck, but a deck already strongly skewed toward another suit still wins
/// over a single Joker. Ties prefer Spades, then Hearts, Clubs, Diamonds.
pub(crate) fn primary_suit(game: &Game) -> Suit {
    let mut weights = [0_i32; 4];
    let mut add = |suit: Suit, weight: i32| weights[suit_index(suit)] += weight;

    for card in game.deck.cards() {
        add(card.suit, 1);
    }
    for card in game.available.cards() {
        add(card.suit, 1);
    }
    for card in &game.discarded {
        add(card.suit, 1);
    }

    for joker in &game.jokers {
        match joker.id() {
            "j_arrowhead" => add(Suit::Spade, 12),
            "j_bloodstone" => add(Suit::Heart, 12),
            "j_onyx_agate" => add(Suit::Club, 12),
            "j_rough_gem" => add(Suit::Diamond, 12),
            "j_blackboard" => {
                add(Suit::Spade, 8);
                add(Suit::Club, 8);
            }
            _ => {}
        }
    }

    let mut best = Suit::Spade;
    let mut best_weight = weights[suit_index(best)];
    for suit in [Suit::Heart, Suit::Club, Suit::Diamond] {
        let weight = weights[suit_index(suit)];
        if weight > best_weight {
            best = suit;
            best_weight = weight;
        }
    }
    best
}

/// Score a suit-conversion Tarot (Star/Moon/Sun/World).
///
/// The policy commits to one primary suit so repeated conversions reinforce a
/// flush instead of undoing previous deck fixing. The only off-suit exception
/// is a blind where up to three conversions would complete five cards of that
/// suit, which is worth a lot when the current hand cannot clear the blind.
pub(crate) fn suit_tarot_score(game: &Game, suit: Suit) -> i32 {
    if suit == primary_suit(game) {
        return 460;
    }
    if matches!(game.stage, Stage::Blind(_)) {
        let cards = game.available.cards();
        let suited = cards.iter().filter(|card| card.suit == suit).count();
        let off_suit = cards.len() - suited;
        if suited + off_suit.min(3) >= 5 {
            return 320;
        }
    }
    if has_joker(game, "j_fortune_teller") {
        80
    } else {
        0
    }
}
