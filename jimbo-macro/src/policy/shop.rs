//! Shop purchase, sale, and reroll decisions.

use balatro_types::Ante;
use log::{debug, info};

use balatro_rs::{game::Game, stage::Stage, voucher::Voucher};

use super::consumables::{
    best_direct_consumable, best_primary_planet, best_shop_consumable_use, card_keep_value,
    consumable_keep_value, use_reason, worst_sellable_consumable,
};
use super::evaluation::{evaluate_build, joker_supported};
use super::jokers::{
    MIN_JOKER_SCORE, effective_xmult_count, has_joker, joker_fits, joker_purchase_gain,
    joker_score, joker_upgrade_sell, lineup_has_xmult, scoring_source_count, unusable_joker_index,
    worst_non_negative_joker,
};
use super::packs::{PackCandidate, best_core_pack_candidate, best_pack_candidate};
use super::suits::primary_suit;
use crate::MacroAction;
use crate::util::deck_has_room;

/// Base cash reserve for core purchases from ante 2 onward.
pub const INTEREST_FLOOR: usize = 5;

/// Small surplus only for healthy early/mid-game builds.
const REROLL_SURPLUS: usize = 5;
const NORMAL_REROLL_LIMIT: usize = 2;
const URGENT_REROLL_LIMIT: usize = 5;

/// $25 earns the maximum $5 interest in the base game.
const BASE_INTEREST_TARGET: usize = 25;

/// Vouchers at or above this score are core purchases (+hand, +discard,
/// +hand size, +Joker slot).
const CORE_VOUCHER_SCORE: u8 = 90;

/// A full lineup whose worst Joker is below this is still worth rerolling for.
const WEAK_JOKER_SCORE: i32 = 130;

/// Shop entry point. Two cash reserves:
///
/// * **core** – Jokers, focus Planets, top vouchers, Hologram food. Low, so
///   the scoring engine is never starved.
/// * **luxury** – packs, other vouchers/consumables, rerolls. Healthy builds
///   preserve interest; structurally weak builds spend more aggressively.
pub fn shop_action(game: &Game) -> Option<MacroAction> {
    shop_action_with_floor(game, core_floor(game))
}

/// Structural pressure estimate. This intentionally does not predict scores or
/// clear probabilities: the macro policy is heuristic-only.
fn build_under_pressure(game: &Game) -> bool {
    let sources = scoring_source_count(game);
    if game.ante_current < Ante::Two {
        return sources == 0;
    }
    if game.ante_current < Ante::Three {
        return sources < 2;
    }
    if game.ante_current >= Ante::Five {
        return sources < 4 || effective_xmult_count(game) < 2;
    }
    sources < 3 || !lineup_has_xmult(game)
}

pub(crate) fn core_floor(game: &Game) -> usize {
    if game.ante_current >= Ante::Eight {
        return 0;
    }
    let estimate = evaluate_build(game, game.money);
    if !estimate.finite() || estimate.coverage < 1.0 {
        // Critically weak build: spend down to zero rather than bank interest.
        return 0;
    }
    if game.ante_current < Ante::Two && game.jokers.len() < 2 {
        0
    } else {
        INTEREST_FLOOR
    }
}

fn interest_target(game: &Game) -> usize {
    if game.vouchers.has(Voucher::MoneyTree) {
        50
    } else if game.vouchers.has(Voucher::SeedMoney) {
        35
    } else {
        BASE_INTEREST_TARGET
    }
}

/// Reserve for discretionary spending. Healthy builds bank interest; builds
/// missing scoring coverage may spend down to the caller's core floor.
pub(crate) fn luxury_floor(game: &Game, core: usize) -> usize {
    let target = if game.ante_current >= Ante::Eight {
        0
    } else if build_under_pressure(game) {
        if game.ante_current >= Ante::Five {
            0
        } else {
            INTEREST_FLOOR
        }
    } else if game.ante_current < Ante::Two {
        4
    } else if game.ante_current < Ante::Three {
        10
    } else {
        interest_target(game)
    };
    core.max(target)
}

/// Shop policy. Decision order:
///
/// 1. Spend useful held consumables (all Planets, valuable targetless
///    Tarot/Spectral).
/// 2. Sell a trap Joker.
/// 3. Buy a fitting Joker, or sell for a positive lineup upgrade (core reserve).
/// 4. Buy a Planet for the focus hand (core reserve).
/// 5. Buy a voucher (luxury reserve; top vouchers at core reserve).
/// 6. Buy a booster pack (luxury reserve; core packs at core reserve).
/// 7. Buy a playing card for Hologram (core reserve).
/// 8. Buy other direct consumables (luxury reserve).
/// 9. Reroll when a bounded search for scoring upgrades is worthwhile.
///
/// `core` is the core reserve; the luxury reserve is derived from it.
/// Returning `None` means "leave the shop".
pub(crate) fn shop_action_with_floor(game: &Game, core: usize) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    let luxury = luxury_floor(game, core);
    let pressure = build_under_pressure(game);

    debug!(
        "shop candidates: money={} core={} luxury={} reroll_cost={} free_rerolls={} rerolls={} jokers={}/{} consumables={}/{} best_joker={:?} best_pack={:?} best_consumable={:?}",
        game.money,
        core,
        luxury,
        game.reroll_cost,
        game.free_rerolls,
        game.rerolls_this_shop,
        game.jokers.len(),
        game.joker_slots(),
        game.consumables.len(),
        game.consumable_slots(),
        best_shop_joker_score(game, core),
        best_pack_candidate(game, luxury).map(|candidate| candidate.score),
        best_direct_consumable(game, luxury),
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
        let offer = &game.shop.jokers[index];
        let cost = offer.effective_cost(game.vouchers.discount_pct());
        info!(
            "shop: buy joker #{} {} (coverage gain {:.4}); money {}",
            index,
            offer.item.name(),
            joker_purchase_gain(game, &offer.item, game.money.saturating_sub(cost)),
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
    if let Some((index, value)) = best_primary_planet(game, core)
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
    if let Some((index, value)) = best_direct_consumable(game, luxury)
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
            let cost = offer.effective_cost(game.vouchers.discount_pct());
            affordable(cost, game.money, floor).then_some((voucher_score(game, offer.item), index))
        })
        .filter(|(score, _)| *score >= 60)
        .max_by_key(|(score, _)| *score)
        .map(|(_, index)| index)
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
    let before = evaluate_build(game, game.money);
    let threshold = if before.finite() && before.coverage < 1.0 {
        0.0
    } else {
        0.02
    };
    let mut best: Option<(f64, std::cmp::Reverse<usize>, std::cmp::Reverse<usize>)> = None;
    for (index, offer) in game.shop.jokers.iter().enumerate() {
        let cost = offer.effective_cost(discount);
        if !affordable(cost, game.money, floor) || !joker_fits(game, &offer.item) {
            continue;
        }
        let mut gain = joker_purchase_gain(game, &offer.item, game.money.saturating_sub(cost));
        // Unknown Jokers get a small tier-score prior so the policy does not
        // stop buying from the half of the pool the estimator does not model.
        // Known-neutral Jokers (Throwback with no skips, x1 engines) stay at
        // zero and are not bought just for their tier.
        let id = offer.item.id();
        if gain <= 0.0 && !joker_supported(id) {
            gain = (joker_score(game, &offer.item).max(0) as f64) * 0.0002;
        }
        if gain <= threshold {
            continue;
        }
        let candidate = (gain, std::cmp::Reverse(cost), std::cmp::Reverse(index));
        if best.is_none_or(|current| candidate > current) {
            best = Some(candidate);
        }
    }
    best.map(|(_, _, std::cmp::Reverse(index))| index)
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
    if game.rerolls_this_shop as usize >= limit {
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
            Some((index, card_keep_value(&offer.item) + suit_bonus))
        })
        .max_by_key(|(index, value)| (*value, *index))
        .map(|(index, _)| index)
}

#[cfg(test)]
mod heuristic_regression_tests {
    use super::affordable;

    #[test]
    fn floor_allows_spending_last_dollar_when_zero() {
        assert!(affordable(5, 5, 0));
        assert!(!affordable(5, 5, 1));
        assert!(!affordable(6, 5, 0));
        assert!(affordable(0, 0, 5));
    }
}
