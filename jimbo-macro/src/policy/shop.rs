//! Shop purchase, sale, and reroll decisions.

use balatro_types::Ante;
use log::{debug, info};

use balatro_rs::{game::Game, stage::Stage, voucher::Voucher};

use super::consumables::{
    best_direct_consumable, best_shop_consumable_use, card_keep_value, consumable_keep_value,
    use_reason, worst_sellable_consumable,
};
use super::jokers::{
    MIN_JOKER_SCORE, has_joker, joker_fits, joker_score, joker_upgrade_sell, unusable_joker_index,
};
use super::packs::{GOOD_PACK_SCORE, best_pack_candidate};
use super::suits::primary_suit;
use crate::MacroAction;

/// Money the policy tries to keep before discretionary purchases.
pub const INTEREST_FLOOR: usize = 5;

/// Paid rerolls must leave this much cash above the interest floor. Rerolling
/// down to the floor itself burns next-shop buying power for a weak shelf.
const REROLL_SURPLUS: usize = 5;

/// Buy the best available upgrade while preserving the interest floor.
pub fn shop_action(game: &Game) -> Option<MacroAction> {
    if game.ante_current < Ante::Two {
        shop_action_with_floor(game, INTEREST_FLOOR)
    } else {
        shop_action_with_floor(game, INTEREST_FLOOR * 2)
    }
}

/// Shop policy. Decision order:
///
/// 1. Spend useful held consumables (played Planets, valuable targetless
///    Tarot/Spectral).
/// 2. Sell an unusable Joker, or the worst Joker when a full lineup has a
///    clearly better shop replacement.
/// 3. Buy a Joker, voucher, or booster pack. Packs that feed an owned scaling
///    Joker (Standard/Hologram, Arcana/Fortune Teller, Celestial/Constellation)
///    get a category boost.
/// 4. Buy an affordable shop playing card when Hologram is owned; every added
///    card permanently scales it.
/// 5. Buy a direct Planet (played hands only, or any Planet when it feeds
///    Constellation) or valuable Tarot/Spectral (targetless, or target-bearing
///    when it feeds Fortune Teller), selling junk consumables first when the
///    inventory is full.
/// 6. Reroll a weak shop while free rerolls or surplus cash above the reserve
///    last. There is deliberately no per-shop reroll cap.
///
/// Returning `None` means "leave the shop". The caller maps that to
/// `MacroAction::LeaveShop`.
pub(crate) fn shop_action_with_floor(game: &Game, interest_floor: usize) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }

    debug!(
        "shop candidates: money={} reserve={} reroll_cost={} free_rerolls={} rerolls={} jokers={}/{} consumables={}/{} best_joker={:?} best_pack={:?} best_consumable={:?}",
        game.money,
        interest_floor,
        game.reroll_cost,
        game.free_rerolls,
        game.rerolls_this_shop,
        game.jokers.len(),
        game.joker_slots(),
        game.consumables.len(),
        game.consumable_slots(),
        best_shop_joker_score(game, interest_floor),
        best_pack_candidate(game, interest_floor).map(|candidate| candidate.score),
        best_direct_consumable(game, interest_floor),
    );

    // 1. Spend useful held consumables before shopping so their slots can be
    //    refilled. Unplayed Planets stay in hand: they only level a hand the
    //    run actually plays.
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

    // 2a. DNA/Trading Card and other deliberately unusable Jokers occupy a
    //     slot without helping the run. Sell them even without an upgrade so
    //     the next shop can fill the slot.
    if let Some(index) = unusable_joker_index(game) {
        let joker = &game.jokers[index];
        info!(
            "shop: sell unusable joker #{} {} (score {}); money {}",
            index,
            joker.name(),
            joker_score(&game, joker),
            game.money
        );
        return Some(MacroAction::SellJoker(index));
    }

    // 2b. With a full lineup, sell the worst Joker first when the shop has a
    //     clearly better one. The next shop step buys the replacement.
    if let Some(index) = joker_upgrade_sell(game, interest_floor) {
        let sold = joker_score(&game, &game.jokers[index]);
        let best = best_shop_joker_score(game, interest_floor)
            .map(|(score, _)| score)
            .unwrap_or_default();
        info!(
            "shop: sell weak joker #{} (score {sold}) for shop joker {best}; money {}",
            index, game.money
        );
        return Some(MacroAction::SellJoker(index));
    }

    // 3. Jokers first: packs and vouchers compete for the same cash and should
    //    not starve the scoring engine.
    if let Some(index) = best_joker(game, interest_floor) {
        let joker = &game.shop.jokers[index].item;
        info!(
            "shop: buy joker #{} {} (score {}); money {}",
            index,
            joker.name(),
            joker_score(&game, joker),
            game.money
        );
        return Some(MacroAction::BuyJoker(index));
    }

    if let Some(index) = best_voucher(game, interest_floor) {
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

    // 3. Booster packs. Opening a pack needs no inventory slot, so Celestial/
    //    Standard/Arcana/Spectral packs are never slot-gated. A Buffoon pack
    //    with a full Joker lineup is only bought when a current Joker can be
    //    sold for a clearly better pack Joker first.
    if let Some(candidate) = best_pack_candidate(game, interest_floor) {
        if let Some(index) = candidate.replace_joker {
            let sold = joker_score(&game, &game.jokers[index]);
            info!(
                "shop: sell joker #{} (score {sold}) for Buffoon pack #{} (score {}); money {}",
                index, candidate.index, candidate.score, game.money
            );
            return Some(MacroAction::SellJoker(index));
        }
        if game.consumables.len() >= game.consumable_slots()
            && candidate.score >= GOOD_PACK_SCORE
            && let Some(index) = worst_sellable_consumable(game, candidate.score)
        {
            let value = consumable_keep_value(game, &game.consumables[index]);
            info!(
                "shop: sell junk consumable #{} {} (value {value}) for pack #{} (score {}); money {}",
                index,
                game.consumables[index].name(),
                candidate.index,
                candidate.score,
                game.money
            );
            return Some(MacroAction::SellConsumable(index));
        }
        info!(
            "shop: buy pack #{} ({:?}, score {}); money {}",
            candidate.index,
            game.shop.packs[candidate.index].item.category,
            candidate.score,
            game.money
        );
        return Some(MacroAction::BuyPack(candidate.index));
    }

    // 4. Feed Hologram by buying playing cards. Magic Trick shops put cards on
    //    the shelf; every card added to the deck permanently raises Hologram's
    //    xMult. Standard packs above are better value when both are available.
    if let Some(index) = hologram_playing_card(game, interest_floor) {
        info!(
            "shop: buy playing card #{} {:?} of {:?} (Hologram); money {}",
            index, game.shop.cards[index].item.value, game.shop.cards[index].item.suit, game.money
        );
        return Some(MacroAction::BuyPlayingCard(index));
    }

    // 5. Direct consumables. An active Planet or a valuable targetless
    //    Tarot/Spectral is bought for immediate use. With a full inventory the
    //    worst junk consumable is sold first, then the next step buys the card.
    if let Some(action) = direct_consumable_action(game, interest_floor) {
        return Some(action);
    }

    // 6. Reroll a weak shop with free rerolls or surplus cash above the
    //    reserve. No fixed per-shop cap: the loop keeps rerolling until a buy
    //    appears, the cash reserve is reached, or the global step cap ends the
    //    run.
    if shop_has_offers(game)
        && shop_is_weak(game, interest_floor)
        && can_reroll(game, interest_floor)
    {
        info!(
            "shop: reroll (weak shop, cost {}, free {}, money {}); rerolls {}",
            game.reroll_cost, game.free_rerolls, game.money, game.rerolls_this_shop
        );
        return Some(MacroAction::Reroll);
    }

    info!(
        "shop: leave (money {}, rerolls {}, jokers {}/{}, consumables {}/{})",
        game.money,
        game.rerolls_this_shop,
        game.jokers.len(),
        game.joker_slots(),
        game.consumables.len(),
        game.consumable_slots()
    );
    None
}

fn direct_consumable_action(game: &Game, interest_floor: usize) -> Option<MacroAction> {
    let (index, value) = best_direct_consumable(game, interest_floor)?;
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
        // Blank is a dead voucher on its own, but it is the only way to reach
        // Antimatter's extra Joker slot. Value it while that chain is live.
        Voucher::Blank => {
            if game.vouchers.has(Voucher::Antimatter) {
                0
            } else {
                95
            }
        }
        Voucher::Antimatter => 125,
        Voucher::Overstock | Voucher::OverstockPlus => 100,
        Voucher::Grabber | Voucher::NachoTong => 95,
        Voucher::Wasteful | Voucher::Recyclomancy => 90,
        Voucher::Telescope | Voucher::Observatory => 85,
        Voucher::SeedMoney | Voucher::MoneyTree => 80,
        Voucher::RerollSurplus | Voucher::RerollGlut => 75,
        Voucher::MagicTrick => 70,
        Voucher::PaintBrush | Voucher::Palette => 65,
        Voucher::ClearanceSale | Voucher::Liquidation => 60,
        Voucher::Hone | Voucher::GlowUp => 50,
        Voucher::TarotMerchant
        | Voucher::TarotTycoon
        | Voucher::PlanetMerchant
        | Voucher::PlanetTycoon => 40,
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
            let score = joker_score(&game, &offer.item);
            (score >= MIN_JOKER_SCORE && affordable(cost, game.money, floor))
                .then_some((score, index))
        })
        .max_by_key(|(score, index)| (*score, *index))
}

pub(crate) fn best_joker(game: &Game, floor: usize) -> Option<usize> {
    let discount = game.vouchers.discount_pct();
    game.shop
        .jokers
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            let score = joker_score(&game, &offer.item);
            (score >= MIN_JOKER_SCORE
                && affordable(cost, game.money, floor)
                && joker_fits(game, &offer.item))
            .then_some((score, index))
        })
        .max_by_key(|(score, index)| (*score, *index))
        .map(|(_, index)| index)
}

fn shop_has_offers(game: &Game) -> bool {
    !(game.shop.jokers.is_empty()
        && game.shop.consumables.is_empty()
        && game.shop.cards.is_empty()
        && game.shop.packs.is_empty()
        && game.shop.vouchers.is_empty())
}

/// A shop is weak when its best affordable Joker is no better than the worst
/// Joker already owned (or there is nothing worth buying at all).
fn shop_is_weak(game: &Game, floor: usize) -> bool {
    match best_shop_joker_score(game, floor) {
        Some((shop_score, _)) => game
            .jokers
            .iter()
            .map(|j| joker_score(game, j))
            .min()
            .is_some_and(|worst| shop_score < worst),
        None => true,
    }
}

/// Free rerolls are always allowed; paid rerolls must leave the interest
/// reserve plus a small surplus intact. There is intentionally no per-shop
/// reroll cap.
fn can_reroll(game: &Game, floor: usize) -> bool {
    game.free_rerolls > 0
        || (game.reroll_cost <= game.money
            && game.money - game.reroll_cost >= floor.saturating_add(REROLL_SURPLUS))
}

/// Whether `Game::buy_playing_card` can add another card without rejecting the
/// purchase for `NoAvailableSlot`.
fn deck_has_room(game: &Game) -> bool {
    game.deck.cards().len() + game.available.cards().len() + game.discarded.len()
        < game.config.deck_max
}

/// Best affordable shop playing card to feed Hologram, if any.
///
/// Prefer a card in the primary suit so the purchase also improves the deck
/// the run is already fixing; otherwise prefer the card most worth keeping.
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
