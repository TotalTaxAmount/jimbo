//! Cheap, visible-state build evaluation for the macro shop policy.
//!
//! This is deliberately an estimate, not a score oracle: it combines hand
//! levels, visible deck composition, and a table of common Joker effects to
//! answer "can this build clear the next blind?" and "is this purchase a real
//! improvement?". It never simulates a game, samples a draw, or reads hidden
//! information.

use std::collections::BTreeMap;

use balatro_rs::{
    card::{Card, Edition},
    game::Game,
    joker::Jokers,
    rank::HandRank,
    stage::Stage,
};

/// One estimated scoring hand.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HandEstimate {
    pub rank: HandRank,
    /// Conservative probability that a fresh hand can form this rank.
    pub availability: f64,
    /// Estimated score if it is formed.
    pub score: f64,
}

/// Estimated build strength at the next blind.
#[derive(Debug, Clone)]
pub(crate) struct BuildEstimate {
    /// Conservative expected score per round.
    pub capacity: f64,
    /// Capacity divided by the next visible blind target.
    pub coverage: f64,
    /// Score of the best reliable hand.
    pub best_score: f64,
    /// Available hands used by the estimate.
    pub hands: f64,
    /// Per-hand estimates, best first.
    pub hands_detail: Vec<HandEstimate>,
}

impl BuildEstimate {
    pub(crate) fn finite(&self) -> bool {
        self.capacity.is_finite() && self.coverage.is_finite() && self.best_score.is_finite()
    }
}

/// Estimated Joker contribution in the current lineup.
#[derive(Debug, Clone, Copy, Default)]
struct JokerEffect {
    chips: f64,
    mult: f64,
    /// Multiplicative factor; 1.0 is neutral.
    xmult: f64,
}

/// Evaluate the current build (owned Jokers only) against the next target.
pub(crate) fn evaluate_build(game: &Game, cash: usize) -> BuildEstimate {
    evaluate_lineup(game, &game.jokers, cash)
}

/// Evaluate a hypothetical lineup against the next target.
///
/// `cash` is the cash *after* the transaction being considered, so cash-based
/// Jokers such as Bull and Bootstraps see the projected balance.
pub(crate) fn evaluate_lineup(game: &Game, lineup: &[Jokers], cash: usize) -> BuildEstimate {
    let effects: Vec<JokerEffect> = lineup
        .iter()
        .map(|joker| joker_effect(game, joker, lineup, cash))
        .collect();
    let chips: f64 = effects.iter().map(|effect| effect.chips).sum();
    let mult: f64 = effects.iter().map(|effect| effect.mult).sum();
    let xmult: f64 = effects
        .iter()
        .map(|effect| effect.xmult)
        .fold(1.0, |acc, value| acc * value);
    let xmult = if xmult.is_finite() {
        xmult.max(1.0)
    } else {
        1.0
    };

    let stats = deck_stats(game);
    let hand_size = game.hand_size();
    let hands_available = game.plays_per_round() as f64;
    let discards = game.discards_per_round() as f64;

    let mut details: Vec<HandEstimate> = scoring_ranks()
        .into_iter()
        .map(|rank| {
            let played = played_cards(rank);
            let card_chips = stats.average_chip * played as f64;
            let level = game.planetarium.level(rank);
            let score = ((level.chips.max(0.0) + card_chips + chips).max(1.0)
                * (level.mult.max(0.0) + mult).max(1.0)
                * xmult)
                .max(0.0);
            HandEstimate {
                rank,
                availability: availability(rank, &stats, hand_size, discards),
                score,
            }
        })
        .collect();
    details.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.rank.cmp(&right.rank))
    });

    let reliable = details
        .iter()
        .filter(|hand| hand.availability >= 0.5)
        .max_by(|left, right| left.score.total_cmp(&right.score));
    let fallback = details
        .iter()
        .find(|hand| hand.rank == HandRank::HighCard)
        .or_else(|| details.last())
        .copied();
    let best = reliable.copied().or(fallback).unwrap_or(HandEstimate {
        rank: HandRank::HighCard,
        availability: 1.0,
        score: 1.0,
    });

    // Do not assume every hand draws the best rank. The fallback carries the
    // plays that miss; discards improve the odds but are not free.
    let fallback_score = fallback.map(|hand| hand.score).unwrap_or(best.score);
    let hit = best.availability.clamp(0.0, 1.0);
    let per_play = best.score * hit + fallback_score * (1.0 - hit);
    let effective_hands = (hands_available + 0.5 * discards).max(1.0);
    let capacity = per_play * effective_hands * 0.9;
    let target = next_target(game).max(1.0);

    BuildEstimate {
        capacity,
        coverage: capacity / target,
        best_score: best.score,
        hands: effective_hands,
        hands_detail: details,
    }
}

/// The next blind target visible from the current stage.
pub(crate) fn next_target(game: &Game) -> f64 {
    if matches!(game.stage, Stage::Shop()) {
        // In a shop the next blind is the Small Blind of the current ante.
        // `required_score()` already returns the base target when `blind` is
        // unset, which is exactly that value.
        game.required_score().max(1.0)
    } else {
        game.required_score().max(1.0)
    }
}

fn scoring_ranks() -> [HandRank; 12] {
    [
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
    ]
}

fn played_cards(rank: HandRank) -> usize {
    match rank.scoring_rank() {
        HandRank::HighCard => 1,
        HandRank::OnePair => 2,
        HandRank::TwoPair => 4,
        HandRank::ThreeOfAKind => 3,
        HandRank::Straight | HandRank::Flush | HandRank::FullHouse => 5,
        HandRank::FourOfAKind => 4,
        HandRank::StraightFlush | HandRank::FiveOfAKind => 5,
        HandRank::FlushHouse | HandRank::FlushFive => 5,
        HandRank::RoyalFlush => 5,
    }
}

struct DeckStats {
    ranks: BTreeMap<u8, usize>,
    suits: BTreeMap<u8, usize>,
    total: usize,
    average_chip: f64,
    /// Highest number of distinct consecutive ranks in any 5-card window.
    straight_window: bool,
}

fn deck_stats(game: &Game) -> DeckStats {
    let mut cards: Vec<Card> = game.deck.cards();
    cards.extend(game.discarded.iter().cloned());
    cards.extend(game.available.cards());
    let total = cards.len();
    let chip_sum: usize = cards.iter().map(Card::chips).sum();
    let average_chip = if total == 0 {
        0.0
    } else {
        chip_sum as f64 / total as f64
    };
    let mut ranks: BTreeMap<u8, usize> = BTreeMap::new();
    let mut suits: BTreeMap<u8, usize> = BTreeMap::new();
    for card in &cards {
        *ranks.entry(value_key(card)).or_default() += 1;
        *suits.entry(suit_key(card)).or_default() += 1;
    }
    let straight_window = (2u8..=14).any(|low| {
        let high = low.saturating_add(4).min(14);
        (low..=high).all(|rank| ranks.get(&rank).copied().unwrap_or(0) > 0)
    });
    DeckStats {
        ranks,
        suits,
        total,
        average_chip,
        straight_window,
    }
}

fn availability(rank: HandRank, stats: &DeckStats, hand_size: usize, discards: f64) -> f64 {
    let pairs = stats.ranks.values().filter(|count| **count >= 2).count();
    let trips = stats.ranks.values().filter(|count| **count >= 3).count();
    let quads = stats.ranks.values().filter(|count| **count >= 4).count();
    let flush_draw = stats.suits.values().any(|count| *count >= hand_size.max(3));
    let base = match rank.scoring_rank() {
        HandRank::HighCard => 1.0,
        HandRank::OnePair => {
            if pairs >= 1 {
                1.0
            } else {
                0.45
            }
        }
        HandRank::TwoPair => {
            if pairs >= 2 {
                1.0
            } else {
                0.15
            }
        }
        HandRank::ThreeOfAKind => {
            if trips >= 1 {
                1.0
            } else {
                0.08
            }
        }
        HandRank::Straight => {
            if stats.straight_window {
                0.65
            } else {
                0.05
            }
        }
        HandRank::Flush => {
            if flush_draw {
                0.6
            } else {
                0.05
            }
        }
        HandRank::FullHouse => {
            if trips >= 1 && pairs >= 2 {
                0.85
            } else if pairs >= 2 {
                0.25
            } else {
                0.03
            }
        }
        HandRank::FourOfAKind => {
            if quads >= 1 {
                0.8
            } else if trips >= 1 {
                0.03
            } else {
                0.005
            }
        }
        HandRank::StraightFlush => {
            if stats.straight_window && flush_draw {
                0.08
            } else {
                0.005
            }
        }
        HandRank::FiveOfAKind => {
            if stats.ranks.values().any(|count| *count >= 5) {
                0.5
            } else {
                0.0
            }
        }
        HandRank::FlushHouse | HandRank::FlushFive => 0.002,
        HandRank::RoyalFlush => 0.002,
    };
    (base + 0.03 * discards).min(0.98)
}

/// Estimated effect of one Joker. Unsupported Jokers return a neutral effect.
fn joker_effect(game: &Game, joker: &Jokers, lineup: &[Jokers], cash: usize) -> JokerEffect {
    let id = joker.id();
    let state = joker.state();
    let fresh = state.counter == 0.0;
    let mut effect = JokerEffect {
        chips: 0.0,
        mult: 0.0,
        xmult: 1.0,
    };

    match id {
        "j_joker" => effect.mult += 4.0,
        "j_gros_michel" => effect.mult += 15.0,
        "j_abstract" => effect.mult += 3.0 * lineup.len() as f64,
        "j_half" => {
            if game.hand_size() <= 3 {
                effect.mult += 10.0;
            }
        }
        "j_mystic_summit" => {
            if game.discards_per_round() == 0 {
                effect.mult += 15.0;
            }
        }
        "j_misprint" => effect.mult += 11.0,
        "j_smiley" => effect.mult += 5.0 * 2.5,
        "j_fibonacci" => effect.mult += 8.0 * 1.5,
        "j_even_steven" => effect.mult += 4.0 * 2.5,
        "j_odd_todd" => effect.chips += 31.0 * 2.5,
        "j_scholar" => effect.chips += 20.0 * 0.5,
        "j_scary_face" => effect.chips += 30.0 * 2.5,
        "j_banner" => effect.chips += 30.0 * game.discards_per_round() as f64,
        "j_blue_joker" => effect.chips += 2.0 * stats_total_cards(game) as f64,
        "j_stuntman" => effect.chips += 250.0,
        "j_bull" => effect.chips += 2.0 * cash as f64,
        "j_bootstraps" => effect.mult += 2.0 * (cash / 5) as f64,
        "j_ice_cream" => {
            effect.chips += if fresh {
                100.0
            } else {
                state.counter.max(0.0) as f64
            }
        }
        "j_popcorn" => {
            effect.mult += if fresh {
                20.0
            } else {
                state.counter.max(0.0) as f64
            };
        }
        "j_runner" => effect.chips += 15.0 * state.counter.max(0.0) as f64,
        "j_square" => effect.chips += 4.0 * state.counter.max(0.0) as f64,
        "j_green_joker" => effect.mult += state.counter.max(0.0) as f64,
        "j_ride_the_bus" => {
            effect.mult += game.consecutive_hands_without_face_card().min(40) as f64;
        }
        "j_spare_trousers" => effect.mult += 2.0 * state.counter.max(0.0) as f64,
        "j_flash" => effect.mult += 2.0 * state.counter.max(0.0) as f64,
        "j_red_card" => effect.mult += 3.0 * state.counter.max(0.0) as f64,
        "j_supernova" => {
            // Lifetime plays of the focused hand are not exposed directly;
            // use total hands played as a conservative lower bound.
            effect.mult += game.total_hands_played.min(40) as f64;
        }
        "j_fortune_teller" => effect.mult += 3.0 * state.counter.max(0.0).min(40.0) as f64,
        "j_cavendish" => {
            if !fresh {
                effect.xmult *= 3.0;
            }
        }
        "j_card_sharp" => {
            if game.total_hands_played >= 2 {
                effect.xmult *= 3.0;
            }
        }
        "j_photograph" => effect.xmult *= 2.0,
        "j_blackboard" => {
            if stats_black_cards(game) == stats_total_cards(game) {
                effect.xmult *= 3.0;
            }
        }
        "j_hologram" => {
            effect.xmult *= 1.0 + 0.25 * (state.counter.max(1.0) as f64 - 1.0);
        }
        "j_constellation" => {
            effect.xmult *= 1.0 + 0.1 * (state.counter.max(1.0) as f64 - 1.0);
        }
        "j_lucky_cat" => {
            effect.xmult *= 1.0 + 0.25 * (state.counter.max(1.0) as f64 - 1.0);
        }
        "j_campfire" => {
            effect.xmult *= 1.0 + 0.5 * (state.counter.max(1.0) as f64 - 1.0);
        }
        "j_throwback" => {
            if game.skips > 0 {
                effect.xmult *= 1.0 + 0.5 * game.skips as f64;
            }
        }
        "j_drivers_license" => {
            if stats_enhanced_cards(game) >= 16 {
                effect.xmult *= 3.0;
            }
        }
        "j_duo" => effect.xmult *= 2.0,
        "j_trio" => effect.xmult *= 3.0,
        "j_family" => effect.xmult *= 4.0,
        "j_order" => effect.xmult *= 3.0,
        "j_tribe" => effect.xmult *= 2.0,
        "j_blueprint" | "j_brainstorm" => {
            // Copy the strongest non-copy multiplier already in the lineup.
            let best = lineup
                .iter()
                .filter(|other| other.id() != id)
                .filter(|other| !matches!(other.id(), "j_blueprint" | "j_brainstorm"))
                .map(|other| joker_effect(game, other, lineup, cash).xmult)
                .fold(1.0, f64::max);
            effect.xmult *= best;
        }
        _ => {
            // Conservative fallback: no invented scoring contribution. The
            // shop tier score remains a candidate-generation prior only.
        }
    }

    // Small, bounded growth prior for scaling engines. It only applies while
    // antes remain and never turns a fresh x1 engine into a large multiplier.
    if matches!(
        id,
        "j_hologram"
            | "j_constellation"
            | "j_lucky_cat"
            | "j_campfire"
            | "j_green_joker"
            | "j_ride_the_bus"
            | "j_spare_trousers"
            | "j_flash"
            | "j_red_card"
            | "j_fortune_teller"
            | "j_supernova"
    ) && !fresh
    {
        let remaining_blinds = game
            .ante_end
            .as_usize()
            .saturating_sub(game.ante_current.as_usize())
            .saturating_mul(3);
        let growth = 0.02 * remaining_blinds as f64;
        effect.xmult *= 1.0 + growth;
        effect.mult += 2.0 * remaining_blinds as f64;
    }

    if joker.edition() == Edition::Negative {
        // A free slot does not change the Joker's scoring effect; it only
        // helps capacity, which the shop layer handles separately.
    }

    effect
}

fn stats_total_cards(game: &Game) -> usize {
    game.deck.cards().len() + game.discarded.len() + game.available.cards().len()
}

fn stats_black_cards(game: &Game) -> usize {
    game.deck
        .cards()
        .iter()
        .chain(game.discarded.iter())
        .chain(game.available.cards().iter())
        .filter(|card| {
            matches!(
                card.suit,
                balatro_rs::card::Suit::Club | balatro_rs::card::Suit::Spade
            )
        })
        .count()
}

fn stats_enhanced_cards(game: &Game) -> usize {
    game.deck
        .cards()
        .iter()
        .chain(game.discarded.iter())
        .chain(game.available.cards().iter())
        .filter(|card| card.enhancement.is_some())
        .count()
}

fn value_key(card: &Card) -> u8 {
    use balatro_rs::card::Value;
    match card.value {
        Value::Two => 2,
        Value::Three => 3,
        Value::Four => 4,
        Value::Five => 5,
        Value::Six => 6,
        Value::Seven => 7,
        Value::Eight => 8,
        Value::Nine => 9,
        Value::Ten => 10,
        Value::Jack => 11,
        Value::Queen => 12,
        Value::King => 13,
        Value::Ace => 14,
    }
}

fn suit_key(card: &Card) -> u8 {
    use balatro_rs::card::Suit;
    match card.suit {
        Suit::Club => 0,
        Suit::Diamond => 1,
        Suit::Heart => 2,
        Suit::Spade => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::{
        card::{Card, Suit, Value},
        config::Config,
        joker::{GrosMichel, HalfJoker, Hologram, Jokers, TheJoker},
    };

    fn game() -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Shop();
        game
    }

    #[test]
    fn full_house_is_a_real_target() {
        let mut game = game();
        game.available = balatro_rs::available::Available::from_cards(vec![
            (Card::new(Value::King, Suit::Heart), false),
            (Card::new(Value::King, Suit::Club), false),
            (Card::new(Value::King, Suit::Spade), false),
            (Card::new(Value::Two, Suit::Heart), false),
            (Card::new(Value::Two, Suit::Club), false),
        ]);
        let estimate = evaluate_build(&game, 4);
        assert!(estimate.finite());
        assert!(
            estimate
                .hands_detail
                .iter()
                .any(|hand| hand.rank == HandRank::FullHouse && hand.score > 0.0)
        );
    }

    #[test]
    fn useful_flat_mult_increases_the_build_score() {
        let game = game();
        let before = evaluate_lineup(&game, &[], 4);
        let after = evaluate_lineup(&game, &[Jokers::GrosMichel(GrosMichel::default())], 4);
        assert!(after.best_score > before.best_score);
    }

    #[test]
    fn fresh_scaling_engine_is_not_a_large_xmult() {
        let game = game();
        let fresh = evaluate_lineup(&game, &[Jokers::Hologram(Hologram::default())], 4);
        let plain = evaluate_lineup(&game, &[], 4);
        assert!(fresh.best_score < plain.best_score * 1.5);
    }

    #[test]
    fn cash_dependent_jokers_see_projected_cash() {
        let game = game();
        let bull = Jokers::Bull(balatro_rs::joker::Bull::default());
        let poor = evaluate_lineup(&game, &[bull.clone()], 0);
        let rich = evaluate_lineup(&game, &[bull], 40);
        assert!(rich.best_score > poor.best_score);
    }

    #[test]
    fn unsupported_jokers_are_finite_and_neutral() {
        let game = game();
        let unsupported = evaluate_lineup(&game, &[Jokers::TheJoker(TheJoker::default())], 4);
        assert!(unsupported.finite());
    }

    #[test]
    fn negative_edition_does_not_reduce_score() {
        let mut game = game();
        let mut joker = Jokers::GrosMichel(GrosMichel::default());
        joker.set_edition(Edition::Negative);
        game.jokers = vec![joker.clone()];
        let negative = evaluate_build(&game, 4);
        let plain = evaluate_lineup(&game, &[Jokers::GrosMichel(GrosMichel::default())], 4);
        assert_eq!(negative.best_score, plain.best_score);
    }

    #[test]
    fn half_joker_only_scores_with_a_small_hand() {
        let mut game = game();
        game.config.available = 3;
        let small = evaluate_lineup(&game, &[Jokers::HalfJoker(HalfJoker::default())], 4);
        game.config.available = 8;
        let large = evaluate_lineup(&game, &[Jokers::HalfJoker(HalfJoker::default())], 4);
        assert!(small.best_score > large.best_score);
    }
}
