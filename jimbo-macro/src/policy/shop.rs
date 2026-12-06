//! Shop purchase, sale, and reroll decisions.

use balatro_types::Ante;
use log::{debug, info};

use balatro_rs::{
    consumable::Consumable,
    game::Game,
    joker::Jokers,
    pool,
    stage::Stage,
    voucher::{Voucher, Vouchers},
};

use super::consumables::{
    CONSTELLATION_PLANET_BONUS, DIRECT_CONSUMABLE_MIN, FORTUNE_TELLER_TAROT_MIN,
    best_direct_consumable, best_primary_planet, best_shop_consumable_use, card_keep_value,
    consumable_keep_value, planet_is_wanted, planet_score, tarot_score, use_reason,
    worst_sellable_consumable,
};
use super::evaluation::{
    COVERAGE_UPGRADE_MARGIN, EvalContext, evaluate_cached, projected_coverage_adj, reserve_coverage,
};
use super::jokers::{
    MIN_JOKER_SCORE, coverage_adj_cached, has_joker, joker_base_score, joker_fits,
    joker_purchase_gain, joker_purchase_gain_from_baseline, joker_score, joker_upgrade_sell,
    lineup_baseline, unusable_joker_index, worst_non_negative_joker,
};
use super::packs::{
    PACK_EV_ENABLED, PackCandidate, best_opening_pack_candidate, best_pack_candidate,
    expected_best_with_replacement, joker_offerable_public, joker_pool_allowed_public,
};
use super::suits::primary_suit;
use crate::MacroAction;
use crate::util::deck_has_room;
use jimbo_types::rng::fnv1a;

/// Identifier for the hand-written macro policy that owns shop decisions.
pub const POLICY_ID: &str = "teacher6";
/// Human-readable policy revision for provenance/dataset manifests.
pub const POLICY_REVISION: &str = "t6.1-off";

/// T6.1 experimental switches. Toggle independently for ablations; the final
/// combination is selected by measured outcomes, not assumed.
pub(crate) const T61_EARLY_CORE: bool = false;
pub(crate) const T61_INTEREST_REROLLS: bool = false;
pub(crate) const T61_OPENING_ROLES: bool = false;
pub(crate) const T61_OPENING_JOKER_LIMIT: usize = 3;

/// Stable hash of the shop-policy tuning, for corpus provenance.
pub fn policy_config_hash() -> u64 {
    fnv1a(
        format!(
            "{POLICY_ID}:{POLICY_REVISION}:bands={CRITICAL_COVERAGE}/{FRAGILE_COVERAGE}/{ADEQUATE_COVERAGE}:floors={CRITICAL_FLOOR}/{FRAGILE_FLOOR}/{ADEQUATE_FLOOR}:interest:pack_ev={PACK_EV_ENABLED}:reroll_ev={REROLL_EV_ENABLED}:t61={T61_EARLY_CORE}/{T61_INTEREST_REROLLS}/{T61_OPENING_ROLES}/{T61_OPENING_JOKER_LIMIT}"
        )
        .as_bytes(),
    )
}

/// Fallback reserve when the coverage estimate is not finite.
pub const INTEREST_FLOOR: usize = 5;

/// Small surplus only for healthy early/mid-game builds.
const REROLL_SURPLUS: usize = 5;
const NORMAL_REROLL_LIMIT: usize = 2;
const URGENT_REROLL_LIMIT: usize = 5;

/// One-shop analytical reroll gate.
///
/// Rerolling is worthwhile only when the expected best offer on the next
/// public-pool shelf clears both a small absolute gain and a cash weight tied
/// to the actual reroll price. The expected gain is in Teacher 3 tier-point
/// units, not dollars; [`REROLL_EV_CASH_WEIGHT`] is the documented conversion
/// used to keep expensive rerolls from being treated as free.
pub(crate) const REROLL_EV_ENABLED: bool = true;
const REROLL_EV_MIN_GAIN: f64 = 80.0;
const REROLL_EV_CASH_WEIGHT: f64 = 12.0;

/// Coverage bands for the Teacher 6 reserve. Development defaults, not
/// calibrated survival probabilities.
const CRITICAL_COVERAGE: f64 = 0.8;
const FRAGILE_COVERAGE: f64 = 1.2;
const ADEQUATE_COVERAGE: f64 = 2.0;
const CRITICAL_FLOOR: usize = 0;
const FRAGILE_FLOOR: usize = INTEREST_FLOOR;
const ADEQUATE_FLOOR: usize = 10;

/// A full lineup whose worst Joker is below this is still worth rerolling for.
const WEAK_JOKER_SCORE: i32 = 130;

#[derive(Debug, Clone, Copy)]
pub(crate) struct ShopReserve {
    pub(crate) floor: usize,
    pub(crate) pressure: bool,
}

/// Shop entry point. The reserve is derived from the visible-state coverage
/// estimate, then the existing shop core spends against it.
pub fn shop_action(game: &Game) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    shop_action_with_reserve(game, coverage_reserve(game))
}

/// Coverage-based reserve for the current game.
fn coverage_reserve(game: &Game) -> ShopReserve {
    let coverage = reserve_coverage(game);
    let target = interest_target(game);
    if coverage.is_finite() {
        ShopReserve {
            floor: coverage_floor_for(coverage, target),
            pressure: coverage_pressure_for(coverage),
        }
    } else {
        // Unknown is not zero value. Keep the historical fallback reserve
        // instead of proving an emergency or proving safety.
        ShopReserve {
            floor: INTEREST_FLOOR,
            pressure: false,
        }
    }
}

/// Reserve floor for a coverage value. Pure and deterministic for tests.
pub(crate) fn coverage_floor_for(coverage: f64, target: usize) -> usize {
    if !coverage.is_finite() {
        return INTEREST_FLOOR;
    }
    if coverage < CRITICAL_COVERAGE {
        CRITICAL_FLOOR
    } else if coverage < FRAGILE_COVERAGE {
        FRAGILE_FLOOR
    } else if coverage < ADEQUATE_COVERAGE {
        ADEQUATE_FLOOR
    } else {
        target
    }
}

/// Whether the build is in the emergency/fragile band. This replaces the old
/// structural pressure counter and only changes reroll limits.
pub(crate) fn coverage_pressure_for(coverage: f64) -> bool {
    coverage.is_finite() && coverage < FRAGILE_COVERAGE
}

/// Cash needed to earn the maximum interest at the config's actual rate.
///
/// Base rules are $5 interest at 20%, so $25. Seed Money (+$5 cap) needs $50,
/// Money Tree (+$10) needs $75, and both need $100.
pub(crate) fn interest_target(game: &Game) -> usize {
    let rate = game.config.interest_rate as f64;
    if !rate.is_finite() || rate <= 0.0 {
        return 0;
    }
    ((game.interest_max() as f64) / rate).ceil() as usize
}

/// Whether the current shop is an opening-development shop for T6.1-A.
pub(crate) fn opening_build(game: &Game) -> bool {
    opening_build_with(game, T61_EARLY_CORE, T61_OPENING_JOKER_LIMIT)
}

/// Testable core of [`opening_build`]. Uses actual inventory length, matching
/// the existing slot convention; Negative Jokers are not special-cased here.
pub(crate) fn opening_build_with(game: &Game, enabled: bool, limit: usize) -> bool {
    enabled
        && game.ante_current <= Ante::Two
        && game.jokers.len() < limit
        && game.jokers.len() < game.joker_slots()
}

/// Whether a paid reroll must preserve the maximum-interest reserve.
pub(crate) fn protect_reroll_interest_with(game: &Game, pressure: bool, enabled: bool) -> bool {
    enabled
        && !pressure
        && game.free_rerolls == 0
        && game.ante_current < Ante::Eight
        && game.jokers.len() >= game.joker_slots()
}

/// Cash floor used for a paid reroll. T6.1-B raises it to the interest target
/// only for a non-pressure full lineup outside the final ante.
fn reroll_floor(game: &Game, luxury: usize, pressure: bool) -> usize {
    reroll_floor_with(game, luxury, pressure, T61_INTEREST_REROLLS)
}

pub(crate) fn reroll_floor_with(
    game: &Game,
    luxury: usize,
    pressure: bool,
    enabled: bool,
) -> usize {
    if protect_reroll_interest_with(game, pressure, enabled) {
        luxury.max(interest_target(game))
    } else {
        luxury
    }
}

/// Shop policy. Decision order:
///
/// 1. Spend useful held consumables (all Planets, valuable targetless
///    Tarot/Spectral).
/// 2. Sell a trap Joker.
/// 3. Buy a fitting Joker, or sell for a positive lineup upgrade.
/// 4. Buy a Planet for the focus hand.
/// 5. Buy a voucher.
/// 6. Buy a booster pack.
/// 7. Buy a playing card for Hologram.
/// 8. Buy other direct consumables.
/// 9. Reroll when a bounded search for scoring upgrades is worthwhile.
///
/// `reserve.floor` is the coverage-based cash reserve. Returning `None` means
/// "leave the shop".
pub(crate) fn shop_action_with_reserve(game: &Game, reserve: ShopReserve) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    let opening = opening_build(game);
    let luxury = reserve.floor;
    let core = if opening { 0 } else { luxury };
    let pressure = reserve.pressure;

    debug!(
        "shop candidates: money={} debt={} reserve={} core={} luxury={} opening={} pressure={} interest={} discount={} reroll_cost={} free_rerolls={} rerolls={} jokers={}/{} consumables={}/{}",
        game.money,
        game.debt,
        reserve.floor,
        core,
        luxury,
        opening,
        pressure,
        interest_target(game),
        game.vouchers.discount_pct(),
        game.reroll_cost,
        game.free_rerolls,
        game.rerolls_this_shop,
        game.jokers.len(),
        game.joker_slots(),
        game.consumables.len(),
        game.consumable_slots(),
    );

    // 1. Spend held consumables so their slots can be refilled.
    if let Some(index) = best_shop_consumable_use(game) {
        let consumable = &game.consumables[index];
        info!(
            "shop: use {} #{} ({}); money {}",
            consumable.name(),
            index,
            use_reason(game, consumable),
            game.money
        );
        return Some(MacroAction::UseConsumable {
            index,
            targets: Vec::new(),
        });
    }

    // 2a. Trap Jokers occupy a slot without helping the run.
    if let Some(index) = unusable_joker_index(game) {
        let joker = &game.jokers[index];
        info!(
            "shop: sell unusable joker #{} {} (score {}); money {}",
            index,
            joker.name(),
            joker_score(game, joker),
            game.money
        );
        return Some(MacroAction::SellJoker(index));
    }

    // 3a. Buy fitting Jokers first, including Negative editions. This avoids
    // selling a slot for an offer that never required one.
    if let Some(index) = best_joker(game, core) {
        let joker = &game.shop.jokers[index].item;
        info!(
            "shop: buy joker #{} {} (marginal score {}); money {}",
            index,
            joker.name(),
            joker_purchase_gain(game, joker),
            game.money
        );
        return Some(MacroAction::BuyJoker(index));
    }

    // 3b. Full lineup: consider the total heuristic gain after replacement.
    if let Some(index) = joker_upgrade_sell(game, luxury) {
        info!(
            "shop: sell joker #{} {} for lineup upgrade; money {}",
            index,
            game.jokers[index].name(),
            game.money
        );
        return Some(MacroAction::SellJoker(index));
    }

    // 4. Focus-hand Planets: cheap, permanent scaling of the hand we play.
    if let Some((index, value)) = best_primary_planet(game, core)
        && let Some(action) = buy_consumable_or_make_room(game, index, value)
    {
        return Some(action);
    }

    // 5. Vouchers. In the final ante, only prioritize immediate effects. A
    // fragile build with almost no Jokers gets more immediate power from a
    // booster pack, so check packs first there instead of spending the last
    // cash on a utility voucher.
    let voucher = best_voucher(game, luxury);
    let buy_voucher = |index: usize| {
        let voucher = game.shop.vouchers[index].item;
        info!(
            "shop: buy voucher #{} {:?} (score {}); money {}",
            index,
            voucher,
            voucher_score(game, voucher),
            game.money
        );
        Some(MacroAction::BuyVoucher(index))
    };
    let pack = best_pack_candidate(game, luxury).or_else(|| {
        if opening && core < luxury {
            best_opening_pack_candidate(game, core)
        } else {
            None
        }
    });
    let prefer_pack = pressure && game.jokers.len() < 2;
    if !prefer_pack && let Some(index) = voucher {
        return buy_voucher(index);
    }

    // 6. Booster packs.
    if let Some(candidate) = pack {
        return Some(pack_step(game, candidate));
    }

    if prefer_pack && let Some(index) = voucher {
        return buy_voucher(index);
    }

    // 7. Feed Hologram with shop playing cards.
    if let Some(index) = hologram_playing_card(game, luxury) {
        info!(
            "shop: buy playing card #{} {:?} of {:?} (Hologram); money {}",
            index, game.shop.cards[index].item.value, game.shop.cards[index].item.suit, game.money
        );
        return Some(MacroAction::BuyPlayingCard(index));
    }

    // 8. Other direct consumables.
    if let Some((index, value)) = best_direct_consumable(game, luxury)
        && let Some(action) = buy_consumable_or_make_room(game, index, value)
    {
        return Some(action);
    }

    // 9. All actionable purchases/upgrades have already been checked. Do not
    // compare shelf score with worst score again: that creates a dead zone.
    // Rerolling an empty shelf is useful, too. Bound paid and free searches.
    let reroll_floor = reroll_floor(game, luxury, pressure);
    let needed = reroll_needed(game, pressure, luxury);
    let legacy_affordable = needed && can_reroll(game, luxury, pressure);
    let protected_affordable = legacy_affordable
        && (game.free_rerolls > 0 || affordable(game.reroll_cost, game.money, reroll_floor));
    let ev_ok = protected_affordable && reroll_ev_worthwhile(game, reroll_floor, pressure);
    if ev_ok {
        info!(
            "shop: reroll (cost {}, free {}, money {}, floor {}); rerolls {}",
            game.reroll_cost, game.free_rerolls, game.money, reroll_floor, game.rerolls_this_shop
        );
        return Some(MacroAction::Reroll);
    }

    let blocker = if !needed {
        "not_needed"
    } else if !legacy_affordable {
        "legacy_affordability"
    } else if !protected_affordable {
        "interest_protection"
    } else {
        "ev_rejected"
    };
    debug!(
        "shop exit: coverage_floor={} core={} luxury={} opening={} pressure={} interest={} reroll_floor={} reroll_needed={} legacy_affordable={} protected_affordable={} ev_evaluated={} ev_ok={} blocker={} reroll_cost={} free_rerolls={} rerolls={} money={}",
        reserve.floor,
        core,
        luxury,
        opening,
        pressure,
        interest_target(game),
        reroll_floor,
        needed,
        legacy_affordable,
        protected_affordable,
        protected_affordable,
        ev_ok,
        blocker,
        game.reroll_cost,
        game.free_rerolls,
        game.rerolls_this_shop,
        game.money,
    );
    info!(
        "shop: leave (money {}, rerolls {}, jokers {}/{}, consumables {}/{}, pressure {})",
        game.money,
        game.rerolls_this_shop,
        game.jokers.len(),
        game.joker_slots(),
        game.consumables.len(),
        game.consumable_slots(),
        pressure
    );
    None
}

fn pack_step(game: &Game, candidate: PackCandidate) -> MacroAction {
    if let Some(index) = candidate.replace_joker {
        let sold = joker_score(game, &game.jokers[index]);
        info!(
            "shop: sell joker #{} (score {sold}) for Buffoon pack #{} (score {}); money {}",
            index, candidate.index, candidate.score, game.money
        );
        return MacroAction::SellJoker(index);
    }
    info!(
        "shop: buy pack #{} ({:?}, score {}, core {}); money {}",
        candidate.index,
        game.shop.packs[candidate.index].item.category,
        candidate.score,
        candidate.core,
        game.money
    );
    MacroAction::BuyPack(candidate.index)
}

/// Buy shop consumable `index`, or sell a junk consumable first when the
/// inventory is full. `None` when there is no room and nothing to sell.
fn buy_consumable_or_make_room(game: &Game, index: usize, value: i32) -> Option<MacroAction> {
    if game.consumables.len() < game.consumable_slots() {
        let consumable = &game.shop.consumables[index].item;
        info!(
            "shop: buy consumable #{} {} (value {value}); money {}",
            index,
            consumable.name(),
            game.money
        );
        return Some(MacroAction::BuyConsumable(index));
    }
    let sell = worst_sellable_consumable(game, value)?;
    let keep = consumable_keep_value(game, &game.consumables[sell]);
    let wanted = game.shop.consumables[index].item.name();
    info!(
        "shop: sell junk consumable #{} {} (value {keep}) for {wanted} (value {value}); money {}",
        sell,
        game.consumables[sell].name(),
        game.money
    );
    Some(MacroAction::SellConsumable(sell))
}

pub(crate) fn affordable(cost: usize, money: usize, floor: usize) -> bool {
    cost == 0 || (cost <= money && money - cost >= floor)
}

pub(crate) fn best_voucher(game: &Game, floor: usize) -> Option<usize> {
    game.shop
        .vouchers
        .iter()
        .enumerate()
        .filter(|(_, offer)| !offer.owned && !game.vouchers.has(offer.item))
        .filter_map(|(index, offer)| {
            // Vouchers are never discounted, and cannot be bought into debt.
            let cost = offer.effective_cost(0);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            let base = voucher_score(game, offer.item);
            if base < 60 {
                return None;
            }
            let utility = voucher_utility(game, offer.item, game.money.saturating_sub(cost));
            (utility >= 60.0).then_some((utility, index))
        })
        .max_by(|(left_utility, left_index), (right_utility, right_index)| {
            left_utility
                .total_cmp(right_utility)
                .then_with(|| right_index.cmp(left_index))
        })
        .map(|(_, index)| index)
}

/// Utility of a voucher: the T3 score plus a bounded coverage contribution
/// from the projected voucher state.
fn voucher_utility(game: &Game, voucher: Voucher, cash_after: usize) -> f64 {
    let mut projected = game.clone();
    let mut owned = game.vouchers.owned().to_vec();
    if !owned.contains(&voucher) {
        owned.push(voucher);
    }
    projected.vouchers = Vouchers::from_owned(owned);
    voucher_score(game, voucher) as f64 + projected_coverage_adj(game, &projected, cash_after)
}

pub(crate) fn voucher_score(game: &Game, voucher: Voucher) -> u8 {
    match voucher {
        // Blank only matters as the gate to Antimatter.
        Voucher::Blank => {
            if game.ante_current >= Ante::Five || game.vouchers.has(Voucher::Antimatter) {
                0
            } else {
                60
            }
        }
        Voucher::Antimatter => 125,
        Voucher::Grabber | Voucher::NachoTong => 95,
        Voucher::Wasteful | Voucher::Recyclomancy => 90,
        // +1 hand size: more cards to find the focus hand with.
        Voucher::PaintBrush | Voucher::Palette => 90,
        // Telescope pairs with the focus-hand Planet strategy.
        Voucher::Telescope => 85,
        Voucher::SeedMoney | Voucher::MoneyTree => {
            if game.ante_current >= Ante::Five {
                40
            } else {
                80
            }
        }
        Voucher::Overstock | Voucher::OverstockPlus => 75,
        Voucher::ClearanceSale | Voucher::Liquidation => 60,
        Voucher::MagicTrick => {
            if has_joker(game, "j_hologram") {
                70
            } else {
                35
            }
        }
        Voucher::RerollSurplus | Voucher::RerollGlut => 75,
        Voucher::Hone | Voucher::GlowUp => 50,
        // Observatory pays for *held* Planets; this policy uses them at once.
        Voucher::Observatory => 40,
        Voucher::TarotMerchant | Voucher::TarotTycoon => {
            if has_joker(game, "j_fortune_teller") {
                75
            } else {
                40
            }
        }
        Voucher::PlanetMerchant | Voucher::PlanetTycoon => {
            if has_joker(game, "j_constellation") {
                85
            } else {
                60
            }
        }
        Voucher::CrystalBall | Voucher::OmenGlobe => 35,
        _ => 20,
    }
}

/// Best affordable Joker on the shop shelf, ignoring whether a slot is free.
#[allow(dead_code)]
pub(crate) fn best_shop_joker_score(game: &Game, floor: usize) -> Option<(i32, usize)> {
    let discount = game.vouchers.discount_pct();
    game.shop
        .jokers
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            let score = joker_score(game, &offer.item);
            (score >= MIN_JOKER_SCORE && affordable(cost, game.money, floor))
                .then_some((score, index))
        })
        .max_by_key(|(score, index)| (*score, *index))
}

pub(crate) fn best_joker(game: &Game, floor: usize) -> Option<usize> {
    let discount = game.vouchers.discount_pct();
    let mut best: Option<(f64, usize)> = None;
    let mut cached = None;
    for (index, offer) in game.shop.jokers.iter().enumerate() {
        let new = &offer.item;
        let cost = offer.effective_cost(discount);
        if !joker_fits(game, new)
            || joker_base_score(new.id()) < MIN_JOKER_SCORE
            || !affordable(cost, game.money, floor)
        {
            continue;
        }
        let tier_gain = joker_purchase_gain(game, new);
        let mut lineup: Vec<&Jokers> = game.jokers.iter().collect();
        lineup.push(new);
        let mut fresh = vec![false; lineup.len()];
        if let Some(last) = fresh.last_mut() {
            *last = true;
        }
        let (ctx, baseline) = cached.get_or_insert_with(|| {
            let ctx = EvalContext::new(game);
            let baseline = evaluate_cached(game, &game.jokers, game.money, &[], &ctx);
            (ctx, baseline)
        });
        let coverage_adj = coverage_adj_cached(
            game,
            &lineup,
            game.money.saturating_sub(cost),
            &fresh,
            ctx,
            baseline,
        );
        let utility = tier_gain as f64 + coverage_adj;
        let net = utility - cost.min(20) as f64;
        if tier_gain < MIN_JOKER_SCORE && coverage_adj < COVERAGE_UPGRADE_MARGIN {
            continue;
        }
        if utility < MIN_JOKER_SCORE as f64 || !joker_fits(game, new) {
            continue;
        }
        let better = best.as_ref().is_none_or(|(best_net, best_index)| {
            net > *best_net || (net == *best_net && index < *best_index)
        });
        if better {
            best = Some((net, index));
        }
    }
    best.map(|(_, index)| index)
}

/// Search for improvement even with a nominally full lineup. Late antes
/// should convert excess cash into upgrades rather than bank it indefinitely.
fn reroll_needed(game: &Game, pressure: bool, luxury: usize) -> bool {
    reroll_needed_with(game, pressure, luxury, T61_INTEREST_REROLLS)
}

pub(crate) fn reroll_needed_with(
    game: &Game,
    pressure: bool,
    luxury: usize,
    enabled: bool,
) -> bool {
    let urgent = pressure || game.ante_current >= Ante::Five;
    let limit = if urgent {
        URGENT_REROLL_LIMIT
    } else {
        NORMAL_REROLL_LIMIT
    };
    if game.rerolls_this_shop >= limit {
        return false;
    }
    if game.free_rerolls > 0 || pressure || game.jokers.len() < game.joker_slots() {
        return true;
    }
    if worst_non_negative_joker(game).is_some_and(|(_, worst)| worst < WEAK_JOKER_SCORE) {
        return true;
    }
    let surplus_floor = reroll_floor_with(game, luxury, pressure, enabled);
    (game.ante_current >= Ante::Five && game.money > surplus_floor)
        || (game.ante_current >= Ante::Three && game.money >= surplus_floor.saturating_add(25))
}

fn can_reroll(game: &Game, floor: usize, pressure: bool) -> bool {
    let surplus = if pressure || game.ante_current >= Ante::Eight {
        0
    } else {
        REROLL_SURPLUS
    };
    game.free_rerolls > 0
        || (game.reroll_cost <= game.money
            && game.money - game.reroll_cost >= floor.saturating_add(surplus).max(2))
}

/// Expected utility of the best affordable offer on the next public-pool
/// shelf.
///
/// This is a one-shop estimate, not a recursive search: it uses the current
/// public shop-category weights, the legal Joker/Tarot/Planet pools, and the
/// current build's scores. It never clones the game, calls `Reroll`, reads
/// the current shelf, or inspects hidden pack contents. `None` means the
/// estimate is unavailable (for example outside a shop), which the caller
/// treats as "do not block the legacy reroll behavior".
///
/// Affordability is checked after paying the reroll and keeping `floor`.
/// Unaffordable or unusable offers still occupy probability mass with zero
/// gain, so a shelf full of dead offers has EV near zero rather than a
/// renormalized high value. Shelf slots are modelled as independent weighted
/// draws; the generator excludes duplicate Jokers/consumables within a
/// shelf, so this is a cheap, slightly optimistic approximation.
pub(crate) fn reroll_expected_gain(game: &Game, floor: usize) -> Option<f64> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    let cash_after = if game.free_rerolls > 0 {
        game.money
    } else {
        game.money.checked_sub(game.reroll_cost)?
    };
    let weights = pool::shop_item_weights(&game.vouchers);
    let total_weight: f64 = weights.iter().sum();
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return None;
    }

    let mut outcomes: Vec<(f64, f64)> = Vec::new();
    add_joker_reroll_outcomes(
        game,
        weights[0] / total_weight,
        cash_after,
        floor,
        &mut outcomes,
    );
    add_tarot_reroll_outcomes(
        game,
        weights[1] / total_weight,
        cash_after,
        floor,
        &mut outcomes,
    );
    add_planet_reroll_outcomes(
        game,
        weights[2] / total_weight,
        cash_after,
        floor,
        &mut outcomes,
    );
    // Magic Trick playing cards have hidden identities. Give their category
    // its true probability mass but zero value: no public card pool exists.
    // The Fast shop-weight table has no Spectral mass; Spectrals only enter a
    // shop on Ghost Deck in Real mode, which this estimate does not model.
    if weights[3] > 0.0 {
        outcomes.push((0.0, weights[3] / total_weight));
    }
    if outcomes.is_empty() {
        return None;
    }

    let slots = 2 + game.vouchers.shop_card_slots_bonus();
    let expected = expected_best_with_replacement(&outcomes, slots);
    expected.is_finite().then_some(expected.max(0.0))
}

fn add_joker_reroll_outcomes(
    game: &Game,
    category_weight: f64,
    cash_after: usize,
    floor: usize,
    outcomes: &mut Vec<(f64, f64)>,
) {
    if category_weight <= 0.0 {
        return;
    }
    let baseline = lineup_baseline(game);
    let all = pool::implemented_jokers();
    let rarity_weights = pool::shop_rarity_weights();
    let total_rarity: f64 = rarity_weights
        .iter()
        .map(|(_, weight)| *weight as f64)
        .sum();
    let full = game.jokers.len() >= game.joker_slots();
    // A full lineup can only improve by replacing its worst non-negative
    // Joker. Subtracting that Joker's score is a conservative approximation:
    // sale proceeds are ignored and synergy changes are not modelled.
    let replacement_score = if full {
        worst_non_negative_joker(game).map(|(_, score)| score)
    } else {
        None
    };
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
        let probability =
            category_weight * (rarity_weight as f64 / total_rarity) / candidates.len() as f64;
        for joker in candidates {
            let cost = game.vouchers.discounted(joker.cost());
            let value = if affordable(cost, cash_after, floor) {
                let gain = joker_purchase_gain_from_baseline(game, joker, baseline);
                if full {
                    replacement_score.map_or(0.0, |worst| (gain - worst).max(0) as f64)
                } else {
                    gain.max(0) as f64
                }
            } else {
                0.0
            };
            outcomes.push((value, probability));
        }
    }
}

fn add_tarot_reroll_outcomes(
    game: &Game,
    category_weight: f64,
    cash_after: usize,
    floor: usize,
    outcomes: &mut Vec<(f64, f64)>,
) {
    if category_weight <= 0.0 {
        return;
    }
    let held: Vec<_> = game
        .consumables
        .iter()
        .filter_map(|consumable| match consumable {
            Consumable::Tarot(tarot) => Some(*tarot),
            _ => None,
        })
        .collect();
    let pool: Vec<_> = pool::tarots()
        .into_iter()
        .filter(|tarot| !held.contains(tarot))
        .collect();
    if pool.is_empty() {
        return;
    }
    let probability = category_weight / pool.len() as f64;
    for tarot in pool {
        let cost = game.vouchers.discounted(tarot.cost());
        let score = tarot_score(game, tarot);
        let min = if has_joker(game, "j_fortune_teller") {
            FORTUNE_TELLER_TAROT_MIN
        } else {
            DIRECT_CONSUMABLE_MIN
        };
        let value = if affordable(cost, cash_after, floor) && score >= min {
            score as f64
        } else {
            0.0
        };
        outcomes.push((value, probability));
    }
}

fn add_planet_reroll_outcomes(
    game: &Game,
    category_weight: f64,
    cash_after: usize,
    floor: usize,
    outcomes: &mut Vec<(f64, f64)>,
) {
    if category_weight <= 0.0 {
        return;
    }
    let held: Vec<_> = game
        .consumables
        .iter()
        .filter_map(|consumable| match consumable {
            Consumable::Planet(planet) => Some(*planet),
            _ => None,
        })
        .collect();
    let pool: Vec<_> = pool::planets()
        .into_iter()
        .filter(|planet| !held.contains(planet))
        .filter(|planet| {
            !planet.is_secret() || game.planetarium.level(planet.hand_rank()).plays > 0
        })
        .collect();
    if pool.is_empty() {
        return;
    }
    let probability = category_weight / pool.len() as f64;
    for planet in pool {
        let cost = game.vouchers.discounted(planet.cost());
        let feed = has_joker(game, "j_constellation");
        let value =
            if affordable(cost, cash_after, floor) && (feed || planet_is_wanted(game, planet)) {
                (planet_score(game, planet) + if feed { CONSTELLATION_PLANET_BONUS } else { 0 })
                    .max(0) as f64
            } else {
                0.0
            };
        outcomes.push((value, probability));
    }
}

/// Whether the next public-pool shelf is worth a reroll under the current
/// search rules.
///
/// Free rerolls pass. A paid reroll must leave `floor` afterwards; once that
/// is true, pressure and an empty Joker slot pass so emergency behavior is
/// unchanged. Outside a shop, or if EV cannot be computed, the gate is
/// permissive (fallback, no dead zone). Otherwise the expected best offer
/// must clear a small absolute threshold and a cash weight tied to the
/// current reroll price.
pub(crate) fn reroll_ev_worthwhile(game: &Game, floor: usize, pressure: bool) -> bool {
    if !REROLL_EV_ENABLED {
        return true;
    }
    if game.free_rerolls > 0 {
        return true;
    }
    // The gate is only meaningful inside a shop. Outside it, or if the EV
    // estimate is unavailable, fall back to the legacy reroll behavior.
    if !matches!(game.stage, Stage::Shop()) {
        return true;
    }
    // A reroll that would breach the reserve is never worthwhile, even in
    // the emergency band. The integration also checks `can_reroll`; keeping
    // this hard here makes the gate safe to call on its own.
    let Some(cash_after) = game.money.checked_sub(game.reroll_cost) else {
        return false;
    };
    if cash_after < floor {
        return false;
    }
    if pressure || game.jokers.len() < game.joker_slots() {
        return true;
    }
    let Some(expected) = reroll_expected_gain(game, floor) else {
        return true;
    };
    let threshold = (game.reroll_cost as f64 * REROLL_EV_CASH_WEIGHT).max(REROLL_EV_MIN_GAIN);
    debug!(
        "shop reroll EV: expected={expected:.2} threshold={threshold:.2} reroll_cost={} floor={floor}",
        game.reroll_cost
    );
    expected >= threshold
}

/// Best affordable shop playing card to feed Hologram, if any.
fn hologram_playing_card(game: &Game, floor: usize) -> Option<usize> {
    if !has_joker(game, "j_hologram") || !deck_has_room(game) {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    let primary = primary_suit(game);
    game.shop
        .cards
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            let suit_bonus = if offer.item.suit == primary { 20 } else { 0 };
            let mut projected = game.clone();
            projected.deck.push(offer.item);
            let coverage =
                projected_coverage_adj(game, &projected, game.money.saturating_sub(cost));
            Some((
                index,
                card_keep_value(&offer.item) + suit_bonus + coverage.round() as i32,
            ))
        })
        .max_by_key(|(index, value)| (*value, *index))
        .map(|(index, _)| index)
}
