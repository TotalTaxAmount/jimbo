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
    joker::{Jokers, Rarity},
    rank::HandRank,
    stage::{Blind, Stage},
};

use super::suits::hand_contains;
use super::threats::{ThreatState, threat_state};
use balatro_types::BossBlind;

/// One estimated scoring hand.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HandEstimate {
    pub rank: HandRank,
    /// Heuristic opportunity estimate, not a calibrated probability.
    pub availability: f64,
    /// Estimated score if it is formed.
    pub score: f64,
}

/// Estimated build strength at the next blind.
#[derive(Debug, Clone)]
pub(crate) struct BuildEstimate {
    /// Approximate score capacity per round (not a survival probability).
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
#[derive(Debug, Clone, Copy)]
struct JokerEffect {
    chips: f64,
    mult: f64,
    /// Multiplicative factor; 1.0 is neutral.
    xmult: f64,
}

/// Minimum availability for a hand to supply a reliable fallback.
/// Rarer hands contribute only through discounted opportunity estimates.
const RELIABLE_AVAILABILITY: f64 = 0.6;

/// Weight of one full coverage unit in tier points. Coverage remains
/// bounded so uncertain analytical estimates cannot dominate all decisions.
pub(crate) const COVERAGE_WEIGHT: f64 = 60.0;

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

/// Reserve planning sees the known boss as well as the immediate blind.
/// No lookahead into future shops: this is the current build facing both targets.
pub(crate) fn reserve_coverage(game: &Game) -> f64 {
    let ctx = EvalContext::new(game);
    let next = evaluate_cached(game, &game.jokers, game.money, &[], &ctx).coverage;
    if let Some(threat) = super::threats::upcoming_boss_threat(game) {
        let boss_ctx = EvalContext::for_threat(ctx.stats, threat, game.boss_required_score());
        let boss = evaluate_cached(game, &game.jokers, game.money, &[], &boss_ctx).coverage;
        // Before the Big Blind there is still one shop to improve the build.
        // Treat boss pressure as a modest warning, not a proof of immediate danger.
        next.min(boss * 1.15)
    } else {
        next
    }
}

/// Evaluate a hypothetical lineup against the next target.
///
/// `cash` is the cash *after* the transaction being considered, so cash-based
/// Jokers such as Bull and Bootstraps see the projected balance.
pub(crate) fn evaluate_lineup(game: &Game, lineup: &[Jokers], cash: usize) -> BuildEstimate {
    evaluate_lineup_with_fresh(game, lineup, cash, &[])
}

/// Public deck statistics reused across hypothetical lineups. Rebuild after
/// an actual action changes the game; never cache across observations.
pub(crate) struct EvalContext {
    stats: DeckStats,
    threat: ThreatState,
    target: f64,
    availability: [std::cell::OnceCell<[f64; 12]>; 4],
}

impl EvalContext {
    pub(crate) fn new(game: &Game) -> Self {
        Self::for_threat(deck_stats(game), threat_state(game), next_target(game))
    }

    fn for_threat(stats: DeckStats, threat: ThreatState, target: f64) -> Self {
        // Lazily evaluate only the hand-rule combinations actually seen.
        Self {
            stats,
            threat,
            target,
            availability: std::array::from_fn(|_| std::cell::OnceCell::new()),
        }
    }

    fn availability_for(&self, flags: usize) -> &[f64; 12] {
        self.availability[flags].get_or_init(|| {
            std::array::from_fn(|i| {
                availability(
                    scoring_ranks()[i],
                    &self.stats,
                    self.threat.hand_size,
                    self.threat.discards / self.threat.hands.max(1.0),
                    flags & 1 != 0,
                    flags & 2 != 0,
                )
            })
        })
    }
}

/// Evaluate a lineup where selected entries are uninitialized shop offers.
pub(crate) fn evaluate_lineup_with_fresh(
    game: &Game,
    lineup: &[Jokers],
    cash: usize,
    fresh_offers: &[bool],
) -> BuildEstimate {
    let ctx = EvalContext::new(game);
    evaluate_cached(game, lineup, cash, fresh_offers, &ctx)
}

pub(crate) fn evaluate_cached(
    game: &Game,
    lineup: &[Jokers],
    cash: usize,
    fresh_offers: &[bool],
    ctx: &EvalContext,
) -> BuildEstimate {
    let threat = ctx.threat;
    let has_active_debuff = lineup.iter().enumerate().any(|(index, joker)| {
        !fresh_offers.get(index).copied().unwrap_or(false)
            && game.is_joker_debuffed(joker.instance_id())
    });
    let pending_crimson_heart = threat.crimson_heart && !matches!(game.stage, Stage::Blind(_));
    if !has_active_debuff && !pending_crimson_heart {
        return evaluate_lineup_core(game, lineup, cash, fresh_offers, ctx);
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

    let estimate = evaluate_lineup_core(game, &visible, cash, &visible_fresh, ctx);

    // Pending Crimson Heart disables one Joker when the round starts. Value
    // the lineup by its worst plausible disabled variant instead of assuming
    // the boss will pick a harmless Joker.
    if threat.crimson_heart && !matches!(game.stage, Stage::Blind(_)) && !visible.is_empty() {
        let mut worst = estimate;
        for index in 0..visible.len() {
            let mut reduced = Vec::with_capacity(visible.len() - 1);
            let mut reduced_fresh = Vec::with_capacity(visible.len() - 1);
            for (other, joker) in visible.iter().enumerate() {
                if other == index {
                    continue;
                }
                reduced.push(joker.clone());
                reduced_fresh.push(visible_fresh.get(other).copied().unwrap_or(false));
            }
            let candidate = evaluate_lineup_core(game, &reduced, cash, &reduced_fresh, ctx);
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
    ctx: &EvalContext,
) -> BuildEstimate {
    let threat = ctx.threat;
    let stats = &ctx.stats;
    let hands_available = threat.hands;
    let baseballs = lineup.iter().filter(|j| j.id() == "j_baseball").count();
    let chad = lineup.iter().any(|j| j.id() == "j_hanging_chad");
    let four_fingers = lineup.iter().any(|j| j.id() == "j_four_fingers");
    let shortcut = lineup.iter().any(|j| j.id() == "j_shortcut");
    let flags = four_fingers as usize | ((shortcut as usize) << 1);
    let availability_table = ctx.availability_for(flags);
    let baseball_x = 1.5_f64.powi(
        (baseballs
            * lineup
                .iter()
                .filter(|j| j.rarity() == Rarity::Uncommon)
                .count()) as i32,
    );
    let mut effects = Vec::with_capacity(lineup.len());
    let mut details: Vec<HandEstimate> = scoring_ranks()
        .into_iter()
        .enumerate()
        .map(|(rank_index, rank)| {
            let played = played_cards(rank);
            let face_share = if threat.boss == Some(BossBlind::Plant) {
                0.0
            } else {
                stats.face_share
            };
            let card_chips = stats.average_chip
                * played as f64
                * if chad { 1.0 + 2.0 / played as f64 } else { 1.0 }
                * if threat.boss == Some(BossBlind::Plant) {
                    1.0 - stats.face_share
                } else {
                    1.0
                };
            let level = game.planetarium.level(rank);
            let hc = HandContext {
                rank,
                played,
                face_share,
                threat,
                stats,
                chad,
                hand_plays: level.plays as f64,
            };
            effects.clear();
            for (index, joker) in lineup.iter().enumerate() {
                effects.push(joker_effect(
                    game,
                    joker,
                    lineup,
                    cash,
                    fresh_offers.get(index).copied().unwrap_or(false),
                    &hc,
                ));
            }
            let flint = if threat.boss == Some(BossBlind::Flint) {
                0.5
            } else {
                1.0
            };
            let mut chips = (level.chips * flint).max(0.0) + card_chips;
            let mut mult = (level.mult * flint).max(1.0);
            // Evaluate a sensible additive-before-multiplicative ordering.
            // Copy effects are estimated separately, without copying editions.
            let mut xmult = 1.0;
            for (index, joker) in lineup.iter().enumerate() {
                let mut effect = effects[index];
                if matches!(joker.id(), "j_blueprint" | "j_brainstorm") {
                    effect = copy_effect(lineup, &effects, index, threat.order_unreliable);
                }
                match joker.edition() {
                    Edition::Foil => effect.chips += 50.0,
                    Edition::Holographic => effect.mult += 10.0,
                    Edition::Polychrome => effect.xmult *= 1.5,
                    _ => {}
                }
                chips += effect.chips;
                mult += effect.mult;
                xmult *= effect.xmult;
            }
            xmult *= baseball_x;
            let score = chips.max(1.0) * mult.max(1.0) * xmult.max(1.0);
            HandEstimate {
                rank,
                availability: availability_table[rank_index],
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

    // A reliable fallback plus a discounted chance of improving to a rarer
    // hand. Do not assume that every play has a fresh full discard budget.
    let fallback = details
        .iter()
        .filter(|h| h.availability >= RELIABLE_AVAILABILITY)
        .map(|h| h.score * h.availability)
        .fold(0.0, f64::max);
    let best = details
        .iter()
        .filter(|h| h.availability > 0.0)
        .map(|h| {
            let value = if threat.boss == Some(BossBlind::Mouth) {
                h.score * h.availability
            } else if h.availability >= RELIABLE_AVAILABILITY {
                h.score * h.availability
            } else {
                fallback + (h.score - fallback).max(0.0) * h.availability
            };
            (value, h.score)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap_or((0.0, 0.0));
    let effective_hands = hands_available.max(0.0);
    let capacity = if threat.boss == Some(BossBlind::Eye) {
        let mut values: Vec<f64> = details.iter().map(|h| h.score * h.availability).collect();
        values.sort_by(|a, b| b.total_cmp(a));
        values
            .into_iter()
            .take(effective_hands as usize)
            .sum::<f64>()
            * 0.85
    } else {
        best.0 * effective_hands * 0.85
    };
    let target = ctx.target.max(1.0);

    BuildEstimate {
        capacity,
        coverage: capacity / target,
        best_score: best.1,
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
    total: usize,
    face_share: f64,
    black_share: f64,
    enhanced: usize,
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
    let straight_window = (2u8..=10).any(|low| {
        let high = low + 4;
        (low..=high).all(|rank| ranks.get(&rank).copied().unwrap_or(0) > 0)
    }) || [14u8, 2, 3, 4, 5].iter().all(|r| ranks.contains_key(r));
    let denom = total.max(1) as f64;
    let face_share = (11..=13)
        .map(|r| ranks.get(&r).copied().unwrap_or(0))
        .sum::<usize>() as f64
        / denom;
    let black_share =
        (suits.get(&0).copied().unwrap_or(0) + suits.get(&3).copied().unwrap_or(0)) as f64 / denom;
    let enhanced = cards.iter().filter(|c| c.enhancement.is_some()).count();
    DeckStats {
        total,
        face_share,
        black_share,
        enhanced,
        ranks,
        suits,
        average_chip,
        straight_window,
    }
}

fn availability(
    rank: HandRank,
    stats: &DeckStats,
    hand_size: usize,
    discards: f64,
    four_fingers: bool,
    shortcut: bool,
) -> f64 {
    if hand_size
        < played_cards(rank).saturating_sub(
            if four_fingers
                && matches!(
                    rank,
                    HandRank::Flush | HandRank::Straight | HandRank::StraightFlush
                )
            {
                1
            } else {
                0
            },
        )
        || stats.total == 0
    {
        return 0.0;
    }
    let density = (hand_size as f64 / 8.0).clamp(0.0, 1.5);
    let max_rank = stats.ranks.values().copied().max().unwrap_or(0);
    let pair_ranks = stats.ranks.values().filter(|&&n| n >= 2).count();
    let max_suit = stats.suits.values().copied().max().unwrap_or(0);
    let suit_share = max_suit as f64 / stats.total as f64;
    let concentration = (max_rank as f64 / stats.total as f64 * 13.0).clamp(0.5, 5.0);
    let flush_need = if four_fingers { 4 } else { 5 };
    let straight_mod = if shortcut {
        1.8
    } else if stats.straight_window {
        1.0
    } else if four_fingers {
        0.5
    } else {
        0.0
    };
    let base = match rank.scoring_rank() {
        HandRank::HighCard => return 1.0,
        HandRank::OnePair if max_rank >= 2 => 0.75 * concentration.sqrt(),
        HandRank::TwoPair if pair_ranks >= 2 => 0.32 * concentration,
        HandRank::ThreeOfAKind if max_rank >= 3 => 0.15 * concentration.powi(2),
        HandRank::Straight => 0.22 * straight_mod * if four_fingers { 1.6 } else { 1.0 },
        HandRank::Flush if max_suit >= flush_need => {
            0.09 * (suit_share * 4.0).powi(4) * if four_fingers { 2.0 } else { 1.0 }
        }
        HandRank::FullHouse if max_rank >= 3 && pair_ranks >= 2 => 0.08 * concentration.powi(2),
        HandRank::FourOfAKind if max_rank >= 4 => 0.008 * concentration.powi(3),
        HandRank::StraightFlush if max_suit >= flush_need => {
            0.004 * straight_mod * (suit_share * 4.0).powi(3)
        }
        HandRank::FiveOfAKind if max_rank >= 5 => 0.001 * concentration.powi(4),
        HandRank::FlushHouse if max_rank >= 3 && pair_ranks >= 2 && max_suit >= 5 => {
            0.001 * concentration.powi(2) * (suit_share * 4.0).powi(3)
        }
        HandRank::FlushFive if max_rank >= 5 && max_suit >= 5 => {
            0.0005 * concentration.powi(4) * (suit_share * 4.0).powi(3)
        }
        _ => return 0.0,
    };
    // A bounded opportunity approximation, not a calibrated probability.
    let p = (base * density).clamp(0.0, 0.95);
    1.0 - (1.0 - p).powf(1.0 + 0.65 * discards.max(0.0))
}

struct HandContext<'a> {
    rank: HandRank,
    played: usize,
    face_share: f64,
    threat: ThreatState,
    stats: &'a DeckStats,
    chad: bool,
    hand_plays: f64,
}

fn copy_effect(
    lineup: &[Jokers],
    effects: &[JokerEffect],
    index: usize,
    uncertain: bool,
) -> JokerEffect {
    let neutral = JokerEffect {
        chips: 0.0,
        mult: 0.0,
        xmult: 1.0,
    };
    let is_copy = |i: usize| matches!(lineup[i].id(), "j_blueprint" | "j_brainstorm");
    if uncertain {
        let mut total = neutral;
        let mut n = 0.0;
        for (i, effect) in effects.iter().enumerate() {
            if i != index && !is_copy(i) {
                total.chips += effect.chips;
                total.mult += effect.mult;
                total.xmult += effect.xmult - 1.0;
                n += 1.0;
            }
        }
        return if n == 0.0 {
            neutral
        } else {
            JokerEffect {
                chips: total.chips / n,
                mult: total.mult / n,
                xmult: 1.0 + (total.xmult - 1.0) / n,
            }
        };
    }
    // Current copy target; do not assume arbitrary reorder or copy chains.
    let target = if lineup[index].id() == "j_brainstorm" {
        0
    } else {
        index + 1
    };
    if target >= lineup.len() || target == index || is_copy(target) {
        neutral
    } else {
        effects[target]
    }
}

/// Estimated effect of one Joker. Unsupported Jokers return a neutral effect.
fn joker_effect(
    game: &Game,
    joker: &Jokers,
    lineup: &[Jokers],
    cash: usize,
    fresh_offer: bool,
    ctx: &HandContext<'_>,
) -> JokerEffect {
    let id = joker.id();
    let state = joker.state();
    let played = ctx.played as f64;
    let face = played * ctx.face_share;
    let contains = |required| hand_contains(ctx.rank, required);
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
            if ctx.played <= 3 {
                effect.mult += 20.0;
            }
        }
        "j_mystic_summit" => {
            if ctx.threat.discards == 0.0 {
                effect.mult += 15.0;
            }
        }
        "j_misprint" => effect.mult += 11.0,
        "j_smiley" => effect.mult += 5.0 * face,
        "j_fibonacci" => effect.mult += 8.0 * played * 5.0 / 13.0,
        "j_even_steven" => effect.mult += 4.0 * played * 5.0 / 13.0,
        "j_odd_todd" => effect.chips += 31.0 * played * 5.0 / 13.0,
        "j_scholar" => {
            effect.chips += 20.0 * played / 13.0;
            effect.mult += 4.0 * played / 13.0;
        }
        "j_scary_face" => effect.chips += 30.0 * face,
        "j_banner" => effect.chips += 30.0 * (ctx.threat.discards * 0.5),
        "j_blue_joker" => {
            effect.chips += 2.0
                * if matches!(game.stage, Stage::Blind(_)) {
                    game.deck.cards().len() as f64
                } else {
                    (ctx.stats.total as f64 - ctx.threat.hand_size as f64 - 5.0).max(0.0)
                }
        }
        "j_stuntman" => effect.chips += 250.0,
        "j_bull" => effect.chips += 2.0 * cash as f64,
        "j_bootstraps" => effect.mult += 2.0 * (cash / 5) as f64,
        "j_ice_cream" => {
            effect.chips += if fresh_offer {
                100.0
            } else {
                (state.counter as f64 - 2.5 * (ctx.threat.hands - 1.0).max(0.0)).max(0.0)
            }
        }
        "j_popcorn" => {
            effect.mult += if fresh_offer {
                20.0
            } else {
                state.counter.max(0.0) as f64
            };
        }
        "j_runner" => effect.chips += state.counter.max(0.0) as f64,
        "j_square" => effect.chips += state.counter.max(0.0) as f64,
        "j_green_joker" => effect.mult += state.counter.max(0.0) as f64,
        "j_ride_the_bus" => {
            effect.mult += game.consecutive_hands_without_face_card() as f64
                * (1.0 - ctx.face_share).powf(played);
        }
        "j_spare_trousers" => effect.mult += state.counter.max(0.0) as f64,
        "j_flash" => effect.mult += state.counter.max(0.0) as f64,
        "j_red_card" => effect.mult += state.counter.max(0.0) as f64,
        "j_supernova" => effect.mult += ctx.hand_plays + 1.0,
        "j_fortune_teller" => effect.mult += game.tarots_used as f64,
        "j_cavendish" => effect.xmult *= 3.0,
        "j_card_sharp" => {
            // First play cannot repeat; estimate later repeat opportunities.
            let repeat = if ctx.threat.boss == Some(BossBlind::Eye) {
                0.0
            } else {
                (ctx.threat.hands - 1.0).max(0.0) / ctx.threat.hands.max(1.0)
            };
            effect.xmult *= 1.0 + 2.0 * repeat;
        }
        "j_photograph" => {
            // Approximate first scored face-card probability. Chad can retrigger it.
            let p = 1.0 - (1.0 - ctx.face_share).powf(played);
            effect.xmult *= 1.0 + p + if ctx.chad { 6.0 * ctx.face_share } else { 0.0 };
        }
        "j_blackboard" => {
            let held = ctx.threat.hand_size.saturating_sub(ctx.played) as f64;
            effect.xmult *= 1.0 + 2.0 * ctx.stats.black_share.powf(held);
        }
        "j_hologram" | "j_constellation" | "j_lucky_cat" | "j_campfire" | "j_vampire"
        | "j_glass" => {
            effect.xmult *= state.counter.max(1.0) as f64;
        }
        "j_ramen" => {
            effect.xmult *= if fresh_offer {
                2.0
            } else {
                (state.counter as f64 - 0.025 * ctx.threat.discards).max(1.0)
            }
        }
        "j_acrobat" => effect.xmult *= 1.0 + 2.0 / ctx.threat.hands.max(1.0),
        "j_loyalty_card" => effect.xmult *= 1.0 + 3.0 / 6.0,
        "j_baron" => {
            let held = ctx.threat.hand_size.saturating_sub(ctx.played) as f64;
            let kings = ctx.stats.ranks.get(&13).copied().unwrap_or(0) as f64;
            if ctx.threat.boss != Some(BossBlind::Plant) {
                effect.xmult *= 1.5_f64.powf(held * kings / ctx.stats.total.max(1) as f64);
            }
        }
        "j_jolly" if contains(HandRank::OnePair) => effect.mult += 8.0,
        "j_zany" if contains(HandRank::ThreeOfAKind) => effect.mult += 12.0,
        "j_mad" if contains(HandRank::TwoPair) => effect.mult += 10.0,
        "j_crazy" if contains(HandRank::Straight) => effect.mult += 12.0,
        "j_droll" if contains(HandRank::Flush) => effect.mult += 10.0,
        "j_sly" if contains(HandRank::OnePair) => effect.chips += 50.0,
        "j_wily" if contains(HandRank::ThreeOfAKind) => effect.chips += 100.0,
        "j_clever" if contains(HandRank::TwoPair) => effect.chips += 80.0,
        "j_devious" if contains(HandRank::Straight) => effect.chips += 100.0,
        "j_crafty" if contains(HandRank::Flush) => effect.chips += 80.0,
        "j_throwback" => {
            if game.skips > 0 {
                effect.xmult *= 1.0 + 0.5 * game.skips as f64;
            }
        }
        "j_drivers_license" => {
            if ctx.stats.enhanced >= 16 {
                effect.xmult *= 3.0;
            }
        }
        "j_duo" if contains(HandRank::OnePair) => effect.xmult *= 2.0,
        "j_trio" if contains(HandRank::ThreeOfAKind) => effect.xmult *= 3.0,
        "j_family" if contains(HandRank::FourOfAKind) => effect.xmult *= 4.0,
        "j_order" if contains(HandRank::Straight) => effect.xmult *= 3.0,
        "j_tribe" if contains(HandRank::Flush) => effect.xmult *= 2.0,
        _ => {}
    }
    // No speculative growth multiplier: current coverage is current power.
    effect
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
mod teacher6_regression {
    use super::*;

    fn standard_stats() -> DeckStats {
        DeckStats {
            ranks: (2u8..=14).map(|r| (r, 4usize)).collect(),
            suits: (0u8..=3).map(|s| (s, 13usize)).collect(),
            average_chip: 7.0,
            total: 52,
            face_share: 12.0 / 52.0,
            black_share: 0.5,
            enhanced: 0,
            straight_window: true,
        }
    }

    #[test]
    fn impossible_hands_remain_impossible_after_discards() {
        let stats = standard_stats();
        assert_eq!(
            availability(HandRank::FiveOfAKind, &stats, 8, 4.0, false, false),
            0.0
        );
        assert_eq!(
            availability(HandRank::FlushFive, &stats, 8, 4.0, false, false),
            0.0
        );
        assert_eq!(
            availability(HandRank::HighCard, &stats, 8, 0.0, false, false),
            1.0
        );
    }

    #[test]
    fn hand_size_and_hand_rules_change_availability() {
        let stats = standard_stats();
        assert_eq!(
            availability(HandRank::Flush, &stats, 4, 1.0, false, false),
            0.0
        );
        assert!(availability(HandRank::Flush, &stats, 4, 1.0, true, false) > 0.0);
        assert!(
            availability(HandRank::Straight, &stats, 8, 1.0, false, true)
                > availability(HandRank::Straight, &stats, 8, 1.0, false, false)
        );
    }
}
