//! Booster pack scoring and picks.

use balatro_rs::{
    card::{Card, Edition},
    game::Game,
    joker::Jokers,
    pack::{PackCategory, PackContent, PackSize},
    pool,
};
use balatro_types::Ante;
use log::debug;

use super::consumables::{
    card_keep_value, planet_score, spectral_score, spectral_targets, tarot_score, tarot_targets,
};
use super::evaluation::projected_coverage_adj;
use super::jokers::{
    MIN_JOKER_SCORE, coverage_adj, has_joker, joker_fits, joker_purchase_gain,
    joker_purchase_gain_from_baseline, joker_score, lineup_baseline, unusable_joker_index,
    worst_non_negative_joker,
};
use super::shop::affordable;
use super::suits::{is_flush_run, primary_suit};
use crate::MacroAction;
use crate::legal_actions::pack_content_needs_joker_slot;
use crate::util::deck_has_room;

/// Boosts that make a scaling Joker's favourite pack worth opening.
const HOLOGRAM_STANDARD_PACK_BONUS: i32 = 50;
const FORTUNE_TELLER_ARCANA_PACK_BONUS: i32 = 25;
const CONSTELLATION_CELESTIAL_PACK_BONUS: i32 = 25;

/// A Standard pack's playing card is worth much more when it feeds Hologram.
pub(crate) const HOLOGRAM_PLAYING_CARD_SCORE: i32 = 750;

/// Minimum prior for a speculative pack to be worth its price.
const MIN_PACK_PRIOR: i32 = 55;

/// Public-pool expected-value adjustment for unopened packs.
///
/// The raw EV is in Teacher 3 tier-point units (the same scale as
/// `joker_purchase_gain`, `planet_score`, `tarot_score` and `spectral_score`).
/// A pack whose public EV is roughly [`PACK_EV_REFERENCE`] is treated as
/// neutral; the difference is squashed through `tanh` so the adjustment is
/// bounded to +/-[`PACK_EV_MAX_ADJUSTMENT`] and cannot swamp the category
/// prior. It is a tie-breaker, not a replacement for `pack_score`.
pub(crate) const PACK_EV_ENABLED: bool = true;
const PACK_EV_MAX_ADJUSTMENT: f64 = 30.0;
const PACK_EV_REFERENCE: f64 = 250.0;
const PACK_EV_SCALE: f64 = 800.0;

/// Category offsets used when picking inside an open pack.
const JOKER_OFFSET: i32 = 1000;
const SPECTRAL_OFFSET: i32 = 700;
const PLANET_OFFSET: i32 = 650;
const TAROT_OFFSET: i32 = 500;
const CARD_OFFSET: i32 = 300;

/// A booster pack worth buying.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackCandidate {
    pub(crate) index: usize,
    pub(crate) score: i32,
    /// Reserved for compatibility. Never pre-sell for hidden pack contents.
    pub(crate) replace_joker: Option<usize>,
    /// The visible category is core to the current build.
    pub(crate) core: bool,
}

/// Best pack worth buying at `floor`.
pub(crate) fn best_pack_candidate(game: &Game, floor: usize) -> Option<PackCandidate> {
    pack_candidate(game, floor, false)
}

/// Best *core* pack worth buying at `floor`.
pub(crate) fn best_core_pack_candidate(game: &Game, floor: usize) -> Option<PackCandidate> {
    pack_candidate(game, floor, true)
}

#[cfg(test)]
pub(crate) fn best_pack(game: &Game, floor: usize) -> Option<usize> {
    best_pack_candidate(game, floor).map(|candidate| candidate.index)
}

/// Public-pool values for one `pack_candidate` pass.
///
/// Values are computed once per shop decision and reused for every offered
/// pack. `contents` counts come from the public category/size table; hidden
/// pack contents are never read.
struct PackEv {
    /// `(value, probability)` for one freshly rolled Buffoon Joker.
    buffoon: std::cell::OnceCell<Vec<(f64, f64)>>,
    planets: std::cell::OnceCell<Vec<f64>>,
    tarots: std::cell::OnceCell<Vec<f64>>,
    spectrals: std::cell::OnceCell<Vec<f64>>,
}

impl PackEv {
    fn new() -> Self {
        Self {
            buffoon: std::cell::OnceCell::new(),
            planets: std::cell::OnceCell::new(),
            tarots: std::cell::OnceCell::new(),
            spectrals: std::cell::OnceCell::new(),
        }
    }

    /// Expected best public-pool content value for a pack of this shape.
    ///
    /// `None` only for Standard packs: the simulator's playing cards are
    /// generated from hidden RNG, so there is no credible public card pool.
    /// Hologram's existing category bonus still covers the common Standard
    /// case.
    fn expected_gain(&self, game: &Game, category: PackCategory, size: PackSize) -> Option<f64> {
        let contents = pool::pack_content_count(category, size);
        // Celestial pack generation draws distinct contents. Arcana and
        // Spectral generators draw each content independently; modelling a
        // pack as distinct contents is conservative for those categories
        // because a repeat can only raise the expected maximum.
        match category {
            PackCategory::Standard => None,
            PackCategory::Buffoon => {
                // A Buffoon pack draws without duplicates, but the implemented
                // Joker pool is large (~100) and a pack holds only 2-4
                // contents. Treating the draws as independent is a documented
                // approximation; it slightly overstates duplicate high rolls
                // and is cheap to evaluate.
                Some(expected_best_with_replacement(
                    self.buffoon.get_or_init(|| buffoon_outcomes(game)),
                    contents,
                ))
            }
            PackCategory::Celestial => Some(expected_best_without_replacement(
                self.planets.get_or_init(|| planet_values(game)),
                contents,
            )),
            PackCategory::Arcana => Some(expected_best_without_replacement(
                self.tarots.get_or_init(|| tarot_values(game)),
                contents,
            )),
            PackCategory::Spectral => Some(expected_best_without_replacement(
                self.spectrals.get_or_init(|| spectral_values(game)),
                contents,
            )),
        }
    }

    /// Bounded EV contribution in tier-point units.
    fn adjustment(expected: Option<f64>) -> f64 {
        if !PACK_EV_ENABLED {
            return 0.0;
        }
        let Some(expected) = expected else {
            return 0.0;
        };
        let normalized = ((expected - PACK_EV_REFERENCE) / PACK_EV_SCALE).tanh();
        (normalized * PACK_EV_MAX_ADJUSTMENT).clamp(-PACK_EV_MAX_ADJUSTMENT, PACK_EV_MAX_ADJUSTMENT)
    }
}

/// Public-pool expected gain for an unopened pack.
///
/// The estimate never inspects `Pack::contents` or calls the RNG. It returns
/// `None` only when no credible public pool exists for the category
/// (currently Standard playing cards).
// Test-facing convenience; production uses the once-per-shop cached `PackEv`.
#[cfg(test)]
pub(crate) fn pack_expected_gain(
    game: &Game,
    category: PackCategory,
    size: PackSize,
) -> Option<f64> {
    PackEv::new().expected_gain(game, category, size)
}

/// Weighted `(value, probability)` outcomes for one fresh Buffoon offer.
///
/// Each Joker's probability is its rarity weight share divided by the number
/// of offerable implemented Jokers of that rarity. Owned Jokers (unless
/// Showman is owned) and the pool-gated Cavendish are excluded, matching the
/// public exclusions shop/pack generation applies. Unusable Jokers score zero,
/// which is also the skip value, so a pack can never be worth less than zero.
/// Edition rolls are not modelled; the pool uses base editions, which is
/// conservative for the positive editions a real offer can roll.
fn buffoon_outcomes(game: &Game) -> Vec<(f64, f64)> {
    let baseline = lineup_baseline(game);
    let all = pool::implemented_jokers();
    let rarity_weights = pool::shop_rarity_weights();
    let total_weight: f64 = rarity_weights
        .iter()
        .map(|(_, weight)| *weight as f64)
        .sum();
    let mut outcomes = Vec::new();
    for (rarity, rarity_weight) in rarity_weights {
        let all_of_rarity: Vec<&Jokers> = all
            .iter()
            .filter(|joker| joker.rarity() == rarity)
            .collect();
        let mut candidates: Vec<&Jokers> = all_of_rarity
            .iter()
            .copied()
            .filter(|joker| joker_offerable_public(game, joker))
            .collect();
        // Match generation's empty-exclude fallback rather than dropping a
        // rarity and renormalizing a different distribution. The fallback may
        // reintroduce an owned Joker, but never a pool-gated Cavendish.
        if candidates.is_empty() {
            candidates = all_of_rarity
                .iter()
                .copied()
                .filter(|joker| joker_pool_allowed_public(game, joker))
                .collect();
        }
        if candidates.is_empty() {
            continue;
        }
        let probability = (rarity_weight as f64 / total_weight) / candidates.len() as f64;
        for joker in candidates {
            let value = joker_purchase_gain_from_baseline(game, joker, baseline).max(0) as f64;
            outcomes.push((value, probability));
        }
    }
    outcomes
}

/// Pool-gated Jokers that require run state before they can be offered.
pub(crate) fn joker_pool_allowed_public(game: &Game, joker: &Jokers) -> bool {
    !matches!(joker, Jokers::Cavendish(_)) || game.gros_michel_extinct
}

pub(crate) fn joker_offerable_public(game: &Game, joker: &Jokers) -> bool {
    if !joker_pool_allowed_public(game, joker) {
        return false;
    }
    let owned = game
        .jokers
        .iter()
        .any(|held| std::mem::discriminant(held) == std::mem::discriminant(joker));
    !owned || has_joker(game, "j_showman")
}

fn planet_values(game: &Game) -> Vec<f64> {
    pool::planets()
        .into_iter()
        .filter(|planet| {
            !planet.is_secret() || game.planetarium.level(planet.hand_rank()).plays > 0
        })
        .map(|planet| planet_score(game, planet).max(0) as f64)
        .collect()
}

fn tarot_values(game: &Game) -> Vec<f64> {
    pool::tarots()
        .into_iter()
        .map(|tarot| tarot_score(game, tarot).max(0) as f64)
        .collect()
}

fn spectral_values(game: &Game) -> Vec<f64> {
    pool::spectrals()
        .into_iter()
        // Normal Spectral pack contents never include Soul/Black Hole.
        .filter(|spectral| !spectral.is_rare())
        .map(|spectral| spectral_score(game, spectral).max(0) as f64)
        .collect()
}

/// Expected maximum of `draws` independent weighted draws.
///
/// Sorted ascending, `E[max] = sum_i v_i * (F_i^n - F_{i-1}^n)`. The zero
/// value is included by construction because every content value is floored
/// at zero; skipping is the zero-gain baseline.
pub(crate) fn expected_best_with_replacement(outcomes: &[(f64, f64)], draws: usize) -> f64 {
    if outcomes.is_empty() || draws == 0 {
        return 0.0;
    }
    let mut sorted = outcomes.to_vec();
    sorted.sort_by(|left, right| left.0.total_cmp(&right.0));
    let exponent = draws as i32;
    let mut cumulative = 0.0;
    let mut expected = 0.0;
    for (value, probability) in sorted {
        let next = cumulative + probability;
        expected += value * (next.powi(exponent) - cumulative.powi(exponent));
        cumulative = next;
    }
    expected.max(0.0)
}

/// Exact expected maximum of `draws` distinct contents from `values`.
///
/// For values sorted descending, item `i` (0-based) is the sample maximum
/// with probability `C(m - i - 1, n - 1) / C(m, n)`: it must be selected and
/// the other `n - 1` contents must come from the smaller items below it.
fn expected_best_without_replacement(values: &[f64], draws: usize) -> f64 {
    if values.is_empty() || draws == 0 {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| right.total_cmp(left));
    let available = sorted.len();
    let draws = draws.min(available);
    let denominator = binomial(available, draws);
    if denominator <= 0.0 {
        return 0.0;
    }
    let expected: f64 = sorted
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let below = available - 1 - index;
            value * binomial(below, draws - 1) / denominator
        })
        .sum();
    expected.max(0.0)
}

/// Small, exact binomial coefficient as `f64`. Draw counts are at most 5.
fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    (0..k).fold(1.0, |acc, index| {
        acc * (n - index) as f64 / (index + 1) as f64
    })
}

/// Value unopened packs using public category, size, cost and current build.
/// Do not inspect offer.item.contents: that is hidden until the pack opens.
fn pack_candidate(game: &Game, floor: usize, core_only: bool) -> Option<PackCandidate> {
    if game.shop.packs.is_empty() {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    let empty_slot = game.jokers.len() < game.joker_slots();
    let focused = super::suits::primary_hand(game).is_some();
    // Public pool values are state-dependent but shared by every offer in
    // this shop, so compute them once rather than once per pack. The toggle
    // also avoids the pool scan entirely when the arm is disabled.
    let pack_ev = PACK_EV_ENABLED.then(PackEv::new);
    game.shop
        .packs
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            let category = offer.item.category;
            // Without a verified sell-while-pack-open action, full Buffoon packs
            // are unsafe: never destroy a Joker speculatively to open one.
            if matches!(category, PackCategory::Buffoon) && !empty_slot {
                return None;
            }
            if matches!(category, PackCategory::Standard) && !deck_has_room(game) {
                return None;
            }
            let core = match category {
                PackCategory::Buffoon => empty_slot,
                PackCategory::Celestial => {
                    has_joker(game, "j_constellation")
                        || (focused && game.ante_current >= Ante::Two)
                }
                PackCategory::Standard => has_joker(game, "j_hologram"),
                PackCategory::Arcana => has_joker(game, "j_fortune_teller"),
                PackCategory::Spectral => false,
            };
            if core_only && !core {
                return None;
            }
            let size = offer.item.size;
            let mut score = pack_score(game, category, size);
            match category {
                PackCategory::Buffoon => score += 35,
                PackCategory::Celestial if focused => score += 15,
                PackCategory::Celestial
                    if !has_joker(game, "j_constellation")
                        && super::suits::total_plays(game) == 0 =>
                {
                    score -= 20
                }
                PackCategory::Standard if !has_joker(game, "j_hologram") => score -= 35,
                PackCategory::Spectral if !empty_slot => score -= 10,
                _ => {}
            }
            let expected = pack_ev
                .as_ref()
                .and_then(|ev| ev.expected_gain(game, category, size));
            let adjustment = PackEv::adjustment(expected);
            let prior = score;
            score += adjustment.round() as i32;
            // Prefer inexpensive packs, with a modest extra value for more picks.
            score -= (cost.min(30) as i32) * 4;
            debug!(
                "pack EV: index={index} category={category:?} size={size:?} contents={} expected={expected:?} adjustment={adjustment:.2} prior={prior} cost={cost} score={score}",
                pool::pack_content_count(category, size),
            );
            if score < MIN_PACK_PRIOR {
                return None;
            }
            Some(PackCandidate {
                index,
                score,
                replace_joker: None,
                core,
            })
        })
        .max_by_key(|candidate| (candidate.score, candidate.index))
}

/// Category prior for a booster pack, boosted when the pack feeds an owned
/// scaling Joker.
pub(crate) fn pack_score(game: &Game, category: PackCategory, size: PackSize) -> i32 {
    let base = match category {
        PackCategory::Buffoon => 100,
        PackCategory::Spectral => 88,
        PackCategory::Celestial => 85,
        PackCategory::Arcana => 80,
        PackCategory::Standard => 55,
    };
    let feed = match category {
        PackCategory::Standard if has_joker(game, "j_hologram") => HOLOGRAM_STANDARD_PACK_BONUS,
        PackCategory::Arcana if has_joker(game, "j_fortune_teller") => {
            FORTUNE_TELLER_ARCANA_PACK_BONUS
        }
        PackCategory::Celestial if has_joker(game, "j_constellation") => {
            CONSTELLATION_CELESTIAL_PACK_BONUS
        }
        _ => 0,
    };
    base + feed
        + match size {
            PackSize::Mega => 25,
            PackSize::Jumbo => 10,
            PackSize::Normal => 0,
        }
}

/// One pack pick: the score and the legal target positions it needs.
struct PackChoice {
    score: f64,
    targets: Vec<usize>,
}

/// Value of a single pack item on its own scale (no category offset).
/// `None` means "do not take this": harmful, dead, or deck-diluting.
pub(crate) fn pack_content_raw(game: &Game, content: &PackContent) -> Option<i32> {
    match content {
        PackContent::Joker(joker) => {
            let score = joker_score(game, joker);
            if score < MIN_JOKER_SCORE || !joker_fits(game, joker) {
                return None;
            }
            let gain = joker_purchase_gain(game, joker);
            (gain >= MIN_JOKER_SCORE).then_some(gain)
        }
        PackContent::Planet(planet) => Some(planet_score(game, *planet)),
        PackContent::Tarot(tarot) => {
            let score = tarot_score(game, *tarot);
            (score > 0).then_some(score)
        }
        PackContent::Spectral(spectral) => {
            let score = spectral_score(game, *spectral);
            (score > 0).then_some(score)
        }
        PackContent::PlayingCard(card) => playing_card_value(game, card),
    }
}

/// Open-pack content value with category offset, used to rank visible picks.
pub(crate) fn pack_content_base(game: &Game, content: &PackContent) -> Option<i32> {
    let offset = match content {
        PackContent::Joker(_) => JOKER_OFFSET,
        PackContent::Spectral(_) => SPECTRAL_OFFSET,
        PackContent::Planet(_) => PLANET_OFFSET,
        PackContent::Tarot(_) => TAROT_OFFSET,
        PackContent::PlayingCard(_) => CARD_OFFSET,
    };
    pack_content_raw(game, content).map(|raw| offset + raw)
}

/// A playing card is only worth adding when it brings an enhancement, edition
/// or seal (or feeds Hologram). Plain cards dilute the deck.
fn playing_card_value(game: &Game, card: &Card) -> Option<i32> {
    if !deck_has_room(game) {
        return None;
    }
    if has_joker(game, "j_hologram") {
        return Some(HOLOGRAM_PLAYING_CARD_SCORE);
    }
    let mut value = 0;
    if card.enhancement.is_some() {
        value += 160;
    }
    if card.edition != Edition::Base {
        value += 200;
    }
    if card.seal.is_some() {
        value += 140;
    }
    if value == 0 {
        return None;
    }
    if is_flush_run(game) && card.suit == primary_suit(game) {
        value += 80;
    }
    Some(value + card_keep_value(card))
}

/// Content value plus a concrete, legal target set for the open pack.
fn pack_content_choice(game: &Game, content: &PackContent) -> Option<PackChoice> {
    let base = pack_content_base(game, content)? as f64;
    let coverage = match content {
        PackContent::Joker(joker) => {
            let mut lineup: Vec<&Jokers> = game.jokers.iter().collect();
            lineup.push(joker);
            let mut fresh = vec![false; lineup.len()];
            if let Some(last) = fresh.last_mut() {
                *last = true;
            }
            coverage_adj(game, &lineup, game.money, &fresh)
        }
        PackContent::Planet(planet) => {
            let mut projected = game.clone();
            projected.planetarium.level_up(planet.hand_rank());
            projected_coverage_adj(game, &projected, game.money)
        }
        PackContent::PlayingCard(card) => {
            if !deck_has_room(game) {
                0.0
            } else {
                let mut projected = game.clone();
                projected.deck.push(*card);
                projected_coverage_adj(game, &projected, game.money)
            }
        }
        PackContent::Tarot(_) | PackContent::Spectral(_) => 0.0,
    };
    let (targets, bonus) = match content {
        PackContent::Tarot(tarot) => tarot_targets(game, *tarot)?,
        PackContent::Spectral(spectral) => spectral_targets(game, *spectral)?,
        _ => (Vec::new(), 0),
    };
    Some(PackChoice {
        score: base + coverage + bonus as f64,
        targets,
    })
}

/// Choose a card from the open booster.
///
/// A Joker sale is legal by itself: it does not need a replacement in the
/// pack. The heuristic sells a trap/dead Joker before picking anything, and
/// otherwise sells the worst Joker only when it unlocks a Joker-generating
/// pack card whose value exceeds the sold Joker's score.
pub(crate) fn pack_action(game: &Game) -> Option<MacroAction> {
    let open = game.open_pack.as_ref()?;
    if open.picks_remaining == 0 {
        return Some(MacroAction::SkipPack);
    }

    // Unusable Jokers are sold regardless of whether this pack has a useful
    // replacement, matching the shop policy's treatment of trap Jokers.
    if let Some(index) = unusable_joker_index(game) {
        return Some(MacroAction::SellJoker(index));
    }

    if let Some((score, index, targets)) = best_pack_choice(game, &open.contents)
        && score > 0.0
    {
        return Some(MacroAction::PickPackCard { index, targets });
    }

    if let Some(index) = sell_for_pack_room(game, &open.contents) {
        return Some(MacroAction::SellJoker(index));
    }

    Some(MacroAction::SkipPack)
}

fn best_pack_choice(game: &Game, contents: &[PackContent]) -> Option<(f64, usize, Vec<usize>)> {
    let mut best: Option<(f64, usize, Vec<usize>)> = None;
    for (index, content) in contents.iter().enumerate() {
        let Some(choice) = pack_content_choice(game, content) else {
            continue;
        };
        match &best {
            Some((best_score, _, _)) if choice.score <= *best_score => {}
            _ => best = Some((choice.score, index, choice.targets)),
        }
    }
    best
}

/// Sell one non-negative Joker to unlock a pack card that adds a Joker.
///
/// Returns `None` when no pack content is slot-blocked, when the lineup has no
/// sellable Joker, or when the projected pack value does not exceed the sold
/// Joker's heuristic score. The caller re-evaluates on the next step and then
/// picks the now-legal card.
fn sell_for_pack_room(game: &Game, contents: &[PackContent]) -> Option<usize> {
    let blocked: Vec<&PackContent> = contents
        .iter()
        .filter(|content| pack_content_needs_joker_slot(game, content))
        .collect();
    if blocked.is_empty() {
        return None;
    }

    let (index, sold_score) = worst_non_negative_joker(game)?;
    let mut projected = game.clone();
    projected.money = projected
        .money
        .saturating_add(projected.jokers[index].sell_value());
    projected.jokers.remove(index);
    projected.register_jokers();

    let worthwhile = blocked.iter().any(|content| {
        let Some(raw) = pack_content_raw(&projected, content) else {
            return false;
        };
        if raw <= sold_score {
            return false;
        }
        pack_content_choice(&projected, content).is_some_and(|choice| choice.score > 0.0)
    });
    worthwhile.then_some(index)
}
