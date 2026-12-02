//! Run focus: the suit and the hand type the run is building toward, plus
//! suit-conversion Tarot scoring.

use balatro_rs::{card::Suit, game::Game, planet::Planets, rank::HandRank, stage::Stage};

use super::jokers::has_joker;

/// Every Planet, in ascending hand-rank order. Focus ties favor easier hands.
pub(crate) const ALL_PLANETS: [Planets; 12] = [
    Planets::Pluto,
    Planets::Mercury,
    Planets::Uranus,
    Planets::Venus,
    Planets::Saturn,
    Planets::Jupiter,
    Planets::Earth,
    Planets::Mars,
    Planets::Neptune,
    Planets::PlanetX,
    Planets::Ceres,
    Planets::Eris,
];

/// Minimum historical evidence for declaring a focus.
const PRIMARY_HAND_MIN_WEIGHT: i32 = 4;

fn suit_index(suit: Suit) -> usize {
    match suit {
        Suit::Spade => 0,
        Suit::Heart => 1,
        Suit::Club => 2,
        Suit::Diamond => 3,
    }
}

/// Suit counts over every card the run owns (draw pile, hand, discards).
fn owned_suit_counts(game: &Game) -> [i32; 4] {
    let mut counts = [0_i32; 4];
    for card in game.deck.cards() {
        counts[suit_index(card.suit)] += 1;
    }
    for card in game.available.cards() {
        counts[suit_index(card.suit)] += 1;
    }
    for card in &game.discarded {
        counts[suit_index(card.suit)] += 1;
    }
    counts
}

/// Fraction of the owned deck in `suit` (0.25 for an untouched deck).
pub(crate) fn suit_share(game: &Game, suit: Suit) -> f32 {
    let counts = owned_suit_counts(game);
    let total: i32 = counts.iter().sum();
    if total == 0 {
        0.25
    } else {
        counts[suit_index(suit)] as f32 / total as f32
    }
}

/// The suit the run is actually building toward.
///
/// Deck composition plus a weight for suit-synergy Jokers. Ties prefer
/// Spades, then Hearts, Clubs, Diamonds.
pub(crate) fn primary_suit(game: &Game) -> Suit {
    let mut weights = owned_suit_counts(game);
    for joker in &game.jokers {
        match joker.id() {
            "j_arrowhead" | "j_wrathful_joker" => weights[suit_index(Suit::Spade)] += 12,
            "j_bloodstone" | "j_lusty_joker" => weights[suit_index(Suit::Heart)] += 12,
            "j_onyx_agate" | "j_gluttenous_joker" => weights[suit_index(Suit::Club)] += 12,
            "j_rough_gem" | "j_greedy_joker" => weights[suit_index(Suit::Diamond)] += 12,
            "j_blackboard" => {
                weights[suit_index(Suit::Spade)] += 8;
                weights[suit_index(Suit::Club)] += 8;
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

fn hand_plays(game: &Game, planet: Planets) -> i32 {
    game.planetarium.level(planet.hand_rank()).plays as i32
}

fn hand_weight(game: &Game, planet: Planets) -> i32 {
    let level = game.planetarium.level(planet.hand_rank());
    // Do not let one early Planet establish a permanent focus. Played hands
    // carry more evidence, while purchased levels still represent real power.
    level.plays as i32 * 2 + (level.level as i32 - 1).max(0).min(12)
}

/// Total hands played this run.
pub(crate) fn total_plays(game: &Game) -> i32 {
    ALL_PLANETS
        .iter()
        .map(|&planet| hand_plays(game, planet))
        .sum()
}

/// The hand type the run is built around, once there is enough evidence.
/// High Card and Pair are valid builds. Break close ties toward reliable hands.
pub(crate) fn primary_hand(game: &Game) -> Option<HandRank> {
    let mut best: Option<(i32, Planets)> = None;
    for &planet in &ALL_PLANETS {
        let level = game.planetarium.level(planet.hand_rank());
        let plays = level.plays as i32;
        let upgrades = (level.level as i32 - 1).max(0);
        if plays + upgrades < PRIMARY_HAND_MIN_WEIGHT || plays == 0 {
            continue;
        }
        let weight = hand_weight(game, planet);
        if best
            .as_ref()
            .is_none_or(|(best_weight, _)| weight > *best_weight)
        {
            best = Some((weight, planet));
        }
    }
    best.map(|(_, planet)| planet.hand_rank().scoring_rank())
}

/// Fraction of all plays that were `rank`.
pub(crate) fn hand_share(game: &Game, rank: HandRank) -> f32 {
    let total = total_plays(game);
    if total == 0 {
        return 0.0;
    }
    let plays: i32 = ALL_PLANETS
        .iter()
        .filter(|planet| planet.hand_rank().scoring_rank() == rank)
        .map(|&planet| hand_plays(game, planet))
        .sum();
    plays as f32 / total as f32
}

/// Historical frequency of hands that activate a contains-style Joker.
pub(crate) fn hand_trigger_share(game: &Game, required: HandRank) -> f32 {
    let total = total_plays(game);
    if total == 0 {
        return 0.0;
    }
    let plays: i32 = ALL_PLANETS
        .iter()
        .filter(|planet| hand_contains(planet.hand_rank().scoring_rank(), required))
        .map(|&planet| hand_plays(game, planet))
        .sum();
    plays as f32 / total as f32
}

/// Balatro's "contains" relation: does playing `played` trigger an effect that
/// needs `required` (e.g. a Full House contains a Pair)?
pub(crate) fn hand_contains(played: HandRank, required: HandRank) -> bool {
    use HandRank as H;
    if played == required {
        return true;
    }
    match required {
        H::OnePair => matches!(
            played,
            H::TwoPair
                | H::ThreeOfAKind
                | H::FullHouse
                | H::FourOfAKind
                | H::FiveOfAKind
                | H::FlushHouse
                | H::FlushFive
        ),
        H::TwoPair => matches!(played, H::FullHouse | H::FlushHouse),
        H::ThreeOfAKind => matches!(
            played,
            H::FullHouse | H::FourOfAKind | H::FiveOfAKind | H::FlushHouse | H::FlushFive
        ),
        H::FourOfAKind => matches!(played, H::FiveOfAKind | H::FlushFive),
        H::Straight => matches!(played, H::StraightFlush | H::RoyalFlush),
        H::Flush => matches!(
            played,
            H::StraightFlush | H::RoyalFlush | H::FlushHouse | H::FlushFive
        ),
        H::StraightFlush => matches!(played, H::RoyalFlush),
        _ => false,
    }
}

/// True when the run's focus hand needs a Flush.
pub(crate) fn is_flush_run(game: &Game) -> bool {
    primary_hand(game).is_some_and(|primary| hand_contains(primary, HandRank::Flush))
}

/// Score a suit-conversion Tarot (Star/Moon/Sun/World).
///
/// The policy commits to one primary suit so repeated conversions reinforce a
/// flush instead of undoing previous deck fixing. The only off-suit exception
/// is a blind where up to three conversions would complete five cards of that
/// suit.
pub(crate) fn suit_tarot_score(game: &Game, suit: Suit) -> i32 {
    if suit == primary_suit(game) {
        // Concentration is much more valuable for a flush engine.
        if is_flush_run(game) {
            return 520;
        }
        let synergy = match suit {
            Suit::Spade => has_joker(game, "j_arrowhead") || has_joker(game, "j_wrathful_joker"),
            Suit::Heart => has_joker(game, "j_bloodstone") || has_joker(game, "j_lusty_joker"),
            Suit::Club => has_joker(game, "j_onyx_agate") || has_joker(game, "j_gluttenous_joker"),
            Suit::Diamond => has_joker(game, "j_rough_gem") || has_joker(game, "j_greedy_joker"),
        };
        if synergy {
            return 340;
        }
    }
    if matches!(game.stage, Stage::Blind(_)) {
        let cards = game.available.cards();
        let suited = cards.iter().filter(|card| card.suit == suit).count();
        let off_suit = cards.len() - suited;
        if (2..5).contains(&suited) && suited + off_suit.min(3) >= 5 {
            return 320;
        }
    }
    if has_joker(game, "j_fortune_teller") {
        80
    } else {
        0
    }
}

#[cfg(test)]
mod heuristic_regression_tests {
    use super::hand_contains;
    use balatro_rs::rank::HandRank as H;

    #[test]
    fn hand_requirements_include_stronger_compatible_hands() {
        assert!(hand_contains(H::FullHouse, H::OnePair));
        assert!(hand_contains(H::FlushHouse, H::TwoPair));
        assert!(hand_contains(H::StraightFlush, H::Straight));
        assert!(!hand_contains(H::HighCard, H::OnePair));
    }
}
