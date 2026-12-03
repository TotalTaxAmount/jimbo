//! Shop purchase, sale, and reroll decisions.

use balatro_types::Ante;
use log::{debug, info};

use balatro_rs::{
    game::Game,
    joker::Jokers,
    stage::Stage,
    voucher::{Voucher, Vouchers},
};

use super::consumables::{
    best_direct_consumable_t5, best_primary_planet_t5, best_shop_consumable_use_t5,
    card_keep_value, consumable_keep_value, use_reason, worst_sellable_consumable,
};
use super::evaluation::{COVERAGE_UPGRADE_MARGIN, evaluate_build, projected_coverage_adj};
use super::jokers::{
    MIN_JOKER_SCORE, coverage_adj, has_joker, joker_base_score, joker_fits, joker_purchase_gain,
    joker_score, joker_upgrade_sell, unusable_joker_index, worst_non_negative_joker,
};
use super::packs::{PackCandidate, best_core_pack_candidate, best_pack_candidate};
use super::suits::primary_suit;
use crate::MacroAction;
use crate::util::deck_has_room;
use jimbo_types::rng::fnv1a;

/// Identifier for the hand-written macro policy that owns shop decisions.
pub const POLICY_ID: &str = "teacher5";

/// Stable hash of the shop-policy tuning, for corpus provenance.
pub fn policy_config_hash() -> u64 {
    fnv1a(
        format!(
            "{POLICY_ID}:bands={CRITICAL_COVERAGE}/{FRAGILE_COVERAGE}/{ADEQUATE_COVERAGE}:floors={CRITICAL_FLOOR}/{FRAGILE_FLOOR}/{ADEQUATE_FLOOR}:interest"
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

/// Coverage bands for the Teacher 5 reserve. Development defaults, not
/// calibrated survival probabilities.
const CRITICAL_COVERAGE: f64 = 0.8;
const FRAGILE_COVERAGE: f64 = 1.2;
const ADEQUATE_COVERAGE: f64 = 2.0;
const CRITICAL_FLOOR: usize = 0;
const FRAGILE_FLOOR: usize = INTEREST_FLOOR;
const ADEQUATE_FLOOR: usize = 10;

/// Vouchers at or above this score are core purchases (+hand, +discard,
/// +hand size, +Joker slot).
const CORE_VOUCHER_SCORE: u8 = 90;

/// A full lineup whose worst Joker is below this is still worth rerolling for.
const WEAK_JOKER_SCORE: i32 = 130;

#[derive(Debug, Clone, Copy)]
struct ShopReserve {
    floor: usize,
    pressure: bool,
}

/// Shop entry point. The reserve is derived from the visible-state coverage
/// estimate, then the existing shop core spends against it.
pub fn shop_action(game: &Game) -> Option<MacroAction> {
    shop_action_with_reserve(game, coverage_reserve(game))
}

/// Coverage-based reserve for the current game.
fn coverage_reserve(game: &Game) -> ShopReserve {
    let estimate = evaluate_build(game, game.money);
    let target = interest_target(game);
    if estimate.finite() {
        ShopReserve {
            floor: coverage_floor_for(estimate.coverage, target),
            pressure: coverage_pressure_for(estimate.coverage),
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
fn shop_action_with_reserve(game: &Game, reserve: ShopReserve) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    let core = reserve.floor;
    let luxury = reserve.floor;
    let pressure = reserve.pressure;

    debug!(
        "shop candidates: money={} debt={} reserve={} discount={} reroll_cost={} free_rerolls={} rerolls={} jokers={}/{} consumables={}/{} best_joker={:?} best_pack={:?} best_consumable={:?}",
        game.money,
        game.debt,
        core,
        game.vouchers.discount_pct(),
        game.reroll_cost,
        game.free_rerolls,
        game.rerolls_this_shop,
        game.jokers.len(),
        game.joker_slots(),
        game.consumables.len(),
        game.consumable_slots(),
        best_shop_joker_score(game, core).map(|(score, index)| (
            index,
            game.shop.jokers[index].effective_cost(game.vouchers.discount_pct()),
            score
        )),
        best_pack_candidate(game, luxury).map(|candidate| (
            candidate.index,
            game.shop.packs[candidate.index].effective_cost(game.vouchers.discount_pct()),
            candidate.score
        )),
        best_direct_consumable_t5(game, luxury),
    );

    // 1. Spend held consumables so their slots can be refilled.
    if let Some(index) = best_shop_consumable_use_t5(game) {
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
    if let Some(index) = joker_upgrade_sell(game, core) {
        info!(
            "shop: sell joker #{} {} for lineup upgrade; money {}",
            index,
            game.jokers[index].name(),
            game.money
        );
        return Some(MacroAction::SellJoker(index));
    }

    // 4. Focus-hand Planets: cheap, permanent scaling of the hand we play.
    if let Some((index, value)) = best_primary_planet_t5(game, core)
        && let Some(action) = buy_consumable_or_make_room(game, index, value)
    {
        return Some(action);
    }

    // 5. Vouchers. In the final ante, only prioritize immediate effects.
    let voucher = best_voucher(game, luxury).or_else(|| {
        best_voucher(game, core).filter(|&index| {
            voucher_score(game, game.shop.vouchers[index].item) >= CORE_VOUCHER_SCORE
        })
    });
    if let Some(index) = voucher {
        let voucher = game.shop.vouchers[index].item;
        info!(
            "shop: buy voucher #{} {:?} (score {}); money {}",
            index,
            voucher,
            voucher_score(game, voucher),
            game.money
        );
        return Some(MacroAction::BuyVoucher(index));
    }

    // 6. Booster packs.
    let pack = best_pack_candidate(game, luxury).or_else(|| best_core_pack_candidate(game, core));
    if let Some(candidate) = pack {
        return Some(pack_step(game, candidate));
    }

    // 7. Feed Hologram with shop playing cards.
    if let Some(index) = hologram_playing_card(game, core) {
        info!(
            "shop: buy playing card #{} {:?} of {:?} (Hologram); money {}",
            index, game.shop.cards[index].item.value, game.shop.cards[index].item.suit, game.money
        );
        return Some(MacroAction::BuyPlayingCard(index));
    }

    // 8. Other direct consumables.
    if let Some((index, value)) = best_direct_consumable_t5(game, luxury)
        && let Some(action) = buy_consumable_or_make_room(game, index, value)
    {
        return Some(action);
    }

    // 9. All actionable purchases/upgrades have already been checked. Do not
    // compare shelf score with worst score again: that creates a dead zone.
    // Rerolling an empty shelf is useful, too. Bound paid and free searches.
    if reroll_needed(game, pressure, luxury) && can_reroll(game, luxury, pressure) {
        info!(
            "shop: reroll (cost {}, free {}, money {}); rerolls {}",
            game.reroll_cost, game.free_rerolls, game.money, game.rerolls_this_shop
        );
        return Some(MacroAction::Reroll);
    }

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
    for (index, offer) in game.shop.jokers.iter().enumerate() {
        let new = &offer.item;
        let cost = offer.effective_cost(discount);
        if joker_base_score(new.id()) < MIN_JOKER_SCORE || !affordable(cost, game.money, floor) {
            continue;
        }
        let tier_gain = joker_purchase_gain(game, new);
        let mut lineup: Vec<&Jokers> = game.jokers.iter().collect();
        lineup.push(new);
        let mut fresh = vec![false; lineup.len()];
        if let Some(last) = fresh.last_mut() {
            *last = true;
        }
        let coverage_adj = coverage_adj(game, &lineup, game.money.saturating_sub(cost), &fresh);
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
    game.ante_current >= Ante::Five && game.money > luxury
}

fn can_reroll(game: &Game, floor: usize, pressure: bool) -> bool {
    let surplus = if pressure || game.ante_current >= Ante::Eight {
        0
    } else {
        REROLL_SURPLUS
    };
    game.free_rerolls > 0
        || (game.reroll_cost <= game.money
            && game.money - game.reroll_cost >= floor.saturating_add(surplus))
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
