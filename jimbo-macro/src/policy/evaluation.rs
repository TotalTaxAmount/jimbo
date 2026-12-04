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
    joker::{Jokers, Rarity},
    rank::HandRank,
    stage::{Blind, Stage},
};

use super::threats::{ThreatState, threat_state};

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

/// Minimum availability for a hand to count as the representative reliable
/// hand. A fresh deck should not be valued at a theoretical Flush Five.
const RELIABLE_AVAILABILITY: f64 = 0.6;

/// Weight of one full coverage unit relative to Teacher 3 tier points.
/// Coverage is a bounded tie-break/filter, not the sole ranker.
pub(crate) const COVERAGE_WEIGHT: f64 = 40.0;

/// Clamp a coverage delta before weighting so one rare high hand cannot
/// dominate the tier prior.
pub(crate) const MAX_COVERAGE_ADJ: f64 = 1.5;

/// Minimum weighted coverage improvement a coverage-only case must clear
/// before it can replace something the tier prior considers marginal.
pub(crate) const COVERAGE_UPGRADE_MARGIN: f64 = 20.0;

/// Bounded difference between two coverage estimates, in coverage units.
pub(crate) fn coverage_delta_between(before: &BuildEstimate, after: &BuildEstimate) -> f64 {
    if !before.finite() || !after.finite() {
        return 0.0;
    }
    (after.coverage - before.coverage).clamp(-MAX_COVERAGE_ADJ, MAX_COVERAGE_ADJ)
}

/// Coverage contribution of a projected visible state, in tier-point units.
pub(crate) fn projected_coverage_adj(game: &Game, projected: &Game, cash_after: usize) -> f64 {
    let before = evaluate_build(game, game.money);
    let after = evaluate_build(projected, cash_after);
    coverage_delta_between(&before, &after) * COVERAGE_WEIGHT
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
    evaluate_lineup_with_fresh(game, lineup, cash, &[])
}

/// Evaluate a lineup where selected entries are uninitialized shop offers.
///
/// `fresh_offers` is aligned with `lineup`; a missing entry means the Joker is
/// owned. Owned zero counters are real zeroes (a melted Ice Cream), while a
/// fresh offer uses its starting effect.
pub(crate) fn evaluate_lineup_with_fresh(
    game: &Game,
    lineup: &[Jokers],
    cash: usize,
    fresh_offers: &[bool],
) -> BuildEstimate {
    let threat = threat_state(game);
    let has_active_debuff = lineup.iter().enumerate().any(|(index, joker)| {
        !fresh_offers.get(index).copied().unwrap_or(false)
            && game.is_joker_debuffed(joker.instance_id())
    });
    let pending_crimson_heart = threat.crimson_heart && !matches!(game.stage, Stage::Blind(_));
    if !has_active_debuff && !pending_crimson_heart {
        return evaluate_lineup_core(game, lineup, cash, fresh_offers, threat);
    }
    // Active debuffs are authoritative and visible. A disabled Joker must not
    // contribute, and fresh shop offers are never in the debuff set.
    let mut visible: Vec<Jokers> = Vec::with_capacity(lineup.len());
    let mut visible_fresh: Vec<bool> = Vec::with_capacity(lineup.len());
    for (index, joker) in lineup.iter().enumerate() {
        let fresh = fresh_offers.get(index).copied().unwrap_or(false);
        if !fresh && game.is_joker_debuffed(joker.instance_id()) {
            continue;
        }
        visible.push(joker.clone());
        visible_fresh.push(fresh);
    }

    let estimate = evaluate_lineup_core(game, &visible, cash, &visible_fresh, threat);

    // Pending Crimson Heart disables one Joker when the round starts. Value
    // the lineup by its worst plausible disabled variant instead of assuming
    // the boss will pick a harmless Joker.
    if threat.crimson_heart && !matches!(game.stage, Stage::Blind(_)) && !visible.is_empty() {
        let mut worst = estimate;
        for index in 0..visible.len() {
            if visible_fresh.get(index).copied().unwrap_or(false) {
                continue;
            }
            let mut reduced = Vec::with_capacity(visible.len() - 1);
            let mut reduced_fresh = Vec::with_capacity(visible.len() - 1);
            for (other, joker) in visible.iter().enumerate() {
                if other == index {
                    continue;
                }
                reduced.push(joker.clone());
                reduced_fresh.push(visible_fresh.get(other).copied().unwrap_or(false));
            }
            let candidate = evaluate_lineup_core(game, &reduced, cash, &reduced_fresh, threat);
            if candidate.coverage < worst.coverage {
                worst = candidate;
            }
        }
        return worst;
    }

    estimate
}

fn evaluate_lineup_core(
    game: &Game,
    lineup: &[Jokers],
    cash: usize,
    fresh_offers: &[bool],
    threat: ThreatState,
) -> BuildEstimate {
    let effects: Vec<JokerEffect> = lineup
        .iter()
        .enumerate()
        .map(|(index, joker)| {
            joker_effect(
                game,
                joker,
                lineup,
                cash,
                fresh_offers.get(index).copied().unwrap_or(false),
            )
        })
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
    let hand_size = threat.hand_size;
    let hands_available = threat.hands;
    let discards = threat.discards;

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
        .filter(|hand| hand.availability >= RELIABLE_AVAILABILITY)
        .max_by(|left, right| left.score.total_cmp(&right.score))
        .or_else(|| details.first())
        .copied()
        .unwrap_or(HandEstimate {
            rank: HandRank::HighCard,
            availability: 1.0,
            score: 1.0,
        });

    // Use the best reliable hand rather than a probability-weighted average
    // over every hand type. Rare high-scoring hands are not available every
    // hand, and an unnormalized average over overlapping availabilities
    // systematically overstates a fresh deck's capacity.
    let per_play = best.score;
    // In a blind this is the *remaining* hand count; outside a blind it is
    // the next round's allowance including Needle/Water/Manacle.
    let effective_hands = hands_available.max(0.0);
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
    if matches!(game.stage, Stage::Blind(_)) {
        // The active blind's own target is the relevant one.
        return game.required_score().max(1.0);
    }
    // In a shop or pre-blind state, `required_score()` describes the last
    // blind (or the current blind when one is selected). The next blind may
    // be Big (1.5x) or Boss (boss multiplier), so compute it from the public
    // schedule instead.
    let target = match game.next_blind() {
        Blind::Small => game.ante_current.base(),
        Blind::Big => game.ante_current.base() * 1.5,
        Blind::Boss => game.boss_required_score(),
    };
    target.max(1.0)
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

fn known_cards(game: &Game) -> Vec<Card> {
    // A face-down card is identity-bearing: the player knows the count but not
    // the rank/suit/enhancement. Use the engine's fixed placeholder masking so
    // two hidden-card twins with different true identities produce the same
    // estimate without reading the hidden values.
    let masked = game.masked_for_planner();
    let mut cards: Vec<Card> = masked.deck.cards();
    cards.extend(masked.discarded.iter().cloned());
    cards.extend(masked.available.cards());
    cards
}

fn deck_stats(game: &Game) -> DeckStats {
    let cards = known_cards(game);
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

/// Estimated effect of one Joker. Unsupported Jokers return a neutral effect.
fn joker_effect(
    game: &Game,
    joker: &Jokers,
    lineup: &[Jokers],
    cash: usize,
    fresh_offer: bool,
) -> JokerEffect {
    let id = joker.id();
    let state = joker.state();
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
            effect.chips += if fresh_offer {
                100.0
            } else {
                state.counter.max(0.0) as f64
            }
        }
        "j_popcorn" => {
            effect.mult += if fresh_offer {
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
        "j_fortune_teller" => effect.mult += 3.0 * state.counter.clamp(0.0, 40.0) as f64,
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
            // Amber Acorn shuffles the Joker order at blind start, so a
            // position-dependent copy cannot be assumed to find the best
            // target; use the mean multiplier instead of the maximum.
            let multipliers: Vec<f64> = lineup
                .iter()
                .filter(|other| other.id() != id)
                .filter(|other| !matches!(other.id(), "j_blueprint" | "j_brainstorm"))
                .map(|other| joker_effect(game, other, lineup, cash, false).xmult)
                .collect();
            let copy = if multipliers.is_empty() {
                1.0
            } else if threat_state(game).order_unreliable {
                multipliers.iter().sum::<f64>() / multipliers.len() as f64
            } else {
                multipliers.iter().copied().fold(1.0, f64::max)
            };
            effect.xmult *= copy;
        }
        _ => {
            // Conservative fallback: no invented scoring contribution. The
            // shop tier score remains a candidate-generation prior only.
        }
    }

    // Small, bounded growth prior for scaling engines. It only applies while
    // antes remain and never turns a fresh x1 engine into a large multiplier.
    // Do not add flat Mult here: that would double-count xmult-only engines
    // such as Hologram and made a fresh engine look 30x stronger.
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
    ) && !fresh_offer
    {
        let remaining_blinds = game
            .ante_end
            .as_usize()
            .saturating_sub(game.ante_current.as_usize())
            .saturating_mul(3);
        let growth = (0.02 * remaining_blinds as f64).min(0.25);
        effect.xmult *= 1.0 + growth;
    }

    // Baseball Card is a Joker-on-Joker pass: each Uncommon Joker gets one
    // X1.5 Mult per owned Baseball Card at that Uncommon Joker's position.
    // Baseball itself is Rare, so it never multiplies its own effect.
    let baseballs = lineup
        .iter()
        .filter(|other| {
            matches!(other, Jokers::BaseballCard(_)) && !game.is_joker_debuffed(other.instance_id())
        })
        .count();
    if baseballs > 0 && joker.rarity() == Rarity::Uncommon {
        for _ in 0..baseballs {
            effect.xmult *= 1.5;
        }
    }

    if joker.edition() == Edition::Negative {
        // A free slot does not change the Joker's scoring effect; it only
        // helps capacity, which the shop layer handles separately.
    }

    effect
}

fn stats_total_cards(game: &Game) -> usize {
    known_cards(game).len()
}

fn stats_black_cards(game: &Game) -> usize {
    known_cards(game)
        .iter()
        .filter(|card| {
            matches!(
                card.suit,
                balatro_rs::card::Suit::Club | balatro_rs::card::Suit::Spade
            )
        })
        .count()
}

fn stats_enhanced_cards(game: &Game) -> usize {
    known_cards(game)
        .iter()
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
