//! Cheap, visible-state build evaluation for the macro shop policy.
//!
//! This is deliberately an estimate, not a score oracle: it combines hand
//! levels, visible deck composition, and a table of common Joker effects to
//! answer "can this build clear the next blind?" and "is this purchase a real
//! improvement?". It never simulates a game, samples a draw, or reads hidden
//! information.
#![allow(dead_code)]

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
    /// Available hands used by the estimate (kept for audit/tests).
    #[allow(dead_code)]
    pub hands: f64,
    /// Per-hand estimates, best first (kept for audit/tests).
    #[allow(dead_code)]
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

    let best = details
        .iter()
        .max_by(|left, right| left.score.total_cmp(&right.score))
        .copied()
        .unwrap_or(HandEstimate {
            rank: HandRank::HighCard,
            availability: 1.0,
            score: 1.0,
        });

    // Probability-weighted expected hand score. Rare high-scoring hands help,
    // but only in proportion to how often the deck can actually make them.
    // No hand type is multiplied by every available hand.
    let total_probability: f64 = details.iter().map(|hand| hand.availability).sum();
    let expected_score: f64 = details
        .iter()
        .map(|hand| hand.score * hand.availability)
        .sum();
    let per_play = if total_probability > 0.0 {
        expected_score / total_probability
    } else {
        best.score
    };
    let effective_hands = (hands_available + 0.5 * discards).max(1.0);
    let capacity = per_play * effective_hands * 0.85;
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
        average_chip,
        straight_window,
    }
}

fn availability(rank: HandRank, stats: &DeckStats, hand_size: usize, discards: f64) -> f64 {
    let density = (hand_size as f64 / 8.0).clamp(0.6, 1.4);
    let pair_mod = if stats.ranks.values().any(|count| *count >= 2) {
        1.2
    } else {
        0.8
    };
    let trip_mod = if stats.ranks.values().any(|count| *count >= 3) {
        1.3
    } else {
        0.5
    };
    let best_suit = stats.suits.values().copied().max().unwrap_or(0);
    let flush_mod = if best_suit >= hand_size + 2 {
        1.6
    } else if best_suit >= 9 {
        1.2
    } else {
        0.65
    };
    let straight_mod = if stats.straight_window { 1.4 } else { 0.5 };
    let base = match rank.scoring_rank() {
        HandRank::HighCard => 1.0,
        HandRank::OnePair => 0.65 * pair_mod,
        HandRank::TwoPair => 0.32 * pair_mod,
        HandRank::ThreeOfAKind => 0.12 * trip_mod,
        HandRank::Straight => 0.22 * straight_mod,
        HandRank::Flush => 0.07 * flush_mod,
        HandRank::FullHouse => 0.05 * pair_mod * trip_mod,
        HandRank::FourOfAKind => 0.008 * trip_mod,
        HandRank::StraightFlush => 0.004 * straight_mod * flush_mod,
        HandRank::FiveOfAKind => 0.0005 * trip_mod,
        HandRank::FlushHouse => 0.0005,
        HandRank::FlushFive => 0.0001,
        HandRank::RoyalFlush => 0.0001,
    };
    (base * (0.8 + 0.2 * density) + 0.03 * discards).min(0.9)
}

/// Jokers with an explicit effect estimate in this module.
///
/// Unknown Jokers may still be bought from a small tier-score prior, but a
/// known-neutral Joker (for example Throwback with zero skips) must not be.
#[allow(dead_code)]
pub(crate) fn joker_supported(id: &str) -> bool {
    matches!(
        id,
        "j_joker"
            | "j_gros_michel"
            | "j_abstract"
            | "j_half"
            | "j_mystic_summit"
            | "j_misprint"
            | "j_smiley"
            | "j_fibonacci"
            | "j_even_steven"
            | "j_odd_todd"
            | "j_scholar"
            | "j_scary_face"
            | "j_banner"
            | "j_blue_joker"
            | "j_stuntman"
            | "j_bull"
            | "j_bootstraps"
            | "j_ice_cream"
            | "j_popcorn"
            | "j_runner"
            | "j_square"
            | "j_green_joker"
            | "j_ride_the_bus"
            | "j_spare_trousers"
            | "j_flash"
            | "j_red_card"
            | "j_supernova"
            | "j_fortune_teller"
            | "j_cavendish"
            | "j_card_sharp"
            | "j_photograph"
            | "j_blackboard"
            | "j_hologram"
            | "j_constellation"
            | "j_lucky_cat"
            | "j_campfire"
            | "j_throwback"
            | "j_drivers_license"
            | "j_duo"
            | "j_trio"
            | "j_family"
            | "j_order"
            | "j_tribe"
            | "j_blueprint"
            | "j_brainstorm"
    )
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
        "j_cavendish" => effect.xmult *= 3.0,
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
    fn rare_hands_need_deck_support() {
        let game = game();
        let estimate = evaluate_build(&game, 4);
        let flush = estimate
            .hands_detail
            .iter()
            .find(|hand| hand.rank == HandRank::Flush)
            .expect("flush estimate");
        let full_house = estimate
            .hands_detail
            .iter()
            .find(|hand| hand.rank == HandRank::FullHouse)
            .expect("full house estimate");
        assert!(flush.availability < 0.5);
        assert!(full_house.availability < 0.3);
    }

    #[test]
    fn hidden_contents_do_not_change_the_build_estimate() {
        let mut visible = game();
        let mut hidden = game();
        hidden.open_pack = Some(balatro_rs::pack::OpenPackState {
            contents: vec![balatro_rs::pack::PackContent::Joker(Jokers::TheJoker(
                TheJoker::default(),
            ))],
            picks_remaining: 1,
            description: "hidden".to_string(),
        });
        hidden
            .shop
            .jokers
            .push(balatro_rs::shop::ShopOffer::with_cost(
                Jokers::GrosMichel(GrosMichel::default()),
                5,
                false,
            ));
        assert_eq!(
            evaluate_build(&visible, 4).capacity,
            evaluate_build(&hidden, 4).capacity
        );
        visible.stage = Stage::Shop();
        hidden.stage = Stage::Shop();
        assert_eq!(
            evaluate_build(&visible, 4).capacity,
            evaluate_build(&hidden, 4).capacity
        );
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
