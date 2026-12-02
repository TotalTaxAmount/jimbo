//! Minimal run policy used by the CLI and the simulator.

use std::cmp::Reverse;

use balatro_types::Ante;
use log::{debug, info};

use balatro_rs::{
    card::{Card, Edition, Suit},
    consumable::Consumable,
    game::Game,
    joker::{Jokers, Rarity},
    pack::{PackCategory, PackContent, PackSize},
    planet::Planets,
    rank::HandRank,
    spectral::Spectral,
    stage::Stage,
    tarot::Tarot,
    voucher::Voucher,
};

use super::MacroAction;

/// Money the policy tries to keep before discretionary purchases.
pub const INTEREST_FLOOR: usize = 5;

/// Jokers below this score are not worth a shelf slot. This is only used to
/// keep deliberately downweighted Jokers out of the lineup; every ordinary
/// Joker scores well above it.
const MIN_JOKER_SCORE: i32 = 1;

/// How much better a shop Joker must be before a full lineup swaps its worst
/// Joker for it. The required margin grows with the current Joker's value so a
/// strong, synergistic Joker is not churned for a marginal upgrade.
const JOKER_UPGRADE_MARGIN: i32 = 30;

/// Above this score a current Joker counts as strong and needs a large upgrade
/// before it is worth selling.
const STRONG_JOKER_SCORE: i32 = 200;

/// A direct targetless Tarot/Spectral must be at least this valuable before the
/// policy spends an action (and possibly an inventory slot) on it.
const DIRECT_CONSUMABLE_MIN: i32 = 300;

/// Fortune Teller gains Mult from *any* Tarot, so a target-bearing Tarot is
/// worth buying at a lower score than the usual direct-consumable threshold.
const FORTUNE_TELLER_TAROT_MIN: i32 = 150;

/// Extra direct-consumable value for a Planet that feeds Constellation, even
/// when the run has not played that hand yet.
const CONSTELLATION_PLANET_BONUS: i32 = 60;

/// Boosts that make a scaling Joker's favourite pack worth opening.
const HOLOGRAM_STANDARD_PACK_BONUS: i32 = 50;
const FORTUNE_TELLER_ARCANA_PACK_BONUS: i32 = 25;
const CONSTELLATION_CELESTIAL_PACK_BONUS: i32 = 25;

/// A Standard pack's playing card is worth much more when it feeds Hologram.
const HOLOGRAM_PLAYING_CARD_SCORE: i32 = 750;

/// Consumables at or below this keep-value are disposable when the inventory
/// is full and a better shop/pack option needs room. Played/levelled Planets
/// score far above it, so they are protected.
const MAX_SELL_CONSUMABLE_VALUE: i32 = 120;

/// A pack must be at least this good before the policy clears junk consumables
/// out of a full inventory for it.
const GOOD_PACK_SCORE: i32 = 95;

/// Paid rerolls must leave this much cash above the interest floor. Rerolling
/// down to the floor itself burns next-shop buying power for a weak shelf.
const REROLL_SURPLUS: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JokerRole {
    Copy,
    XMult,
    ScalingMult,
    FlatMult,
    Chips,
    Econ,
    Utility,
    Unusable,
}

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
pub(super) fn shop_action_with_floor(game: &Game, interest_floor: usize) -> Option<MacroAction> {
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

fn use_reason(game: &Game, consumable: &Consumable) -> String {
    match consumable {
        Consumable::Planet(planet) => {
            let level = game.planetarium.level(planet.hand_rank());
            format!(
                "hand {:?} played {}x at level {}",
                planet.hand_rank(),
                level.plays,
                level.level
            )
        }
        Consumable::Tarot(tarot) => format!("targetless tarot score {}", tarot_score(game, *tarot)),
        Consumable::Spectral(spectral) => {
            format!(
                "targetless spectral score {}",
                spectral_score(game, *spectral)
            )
        }
    }
}

/// Choose an in-hand Tarot/Spectral to use during a blind.
///
/// Only positive-value effects are considered. A target-bearing card must have
/// a legal target set (the same helper the pack picker uses); a dead effect
/// such as the Fool with nothing to copy or the Hermit at $0 stays unused.
pub(super) fn blind_consumable_action(game: &Game) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Blind(_)) {
        return None;
    }

    let mut best: Option<(i32, MacroAction)> = None;
    for (index, consumable) in game.consumables.iter().enumerate() {
        let choice = match consumable {
            Consumable::Tarot(tarot) => {
                let Some((targets, bonus)) = tarot_targets(game, *tarot) else {
                    continue;
                };
                (tarot_score(game, *tarot) + bonus, targets)
            }
            Consumable::Spectral(spectral) => {
                let Some((targets, bonus)) = spectral_targets(game, *spectral) else {
                    continue;
                };
                (spectral_score(game, *spectral) + bonus, targets)
            }
            Consumable::Planet(_) => continue,
        };
        let (score, targets) = choice;
        if score <= 0 {
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|(best_score, _)| score > *best_score)
        {
            best = Some((score, MacroAction::UseConsumable { index, targets }));
        }
    }
    best.map(|(_, action)| action)
}

fn affordable(cost: usize, money: usize, floor: usize) -> bool {
    cost == 0 || (cost <= money && money - cost >= floor)
}

fn best_voucher(game: &Game, floor: usize) -> Option<usize> {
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

fn voucher_score(game: &Game, voucher: Voucher) -> u8 {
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

/// A booster pack worth buying.
#[derive(Debug, Clone, Copy)]
struct PackCandidate {
    index: usize,
    score: i32,
    /// When Joker slots are full, the current Joker to sell first so the pack's
    /// Joker can be picked. Only set for a Buffoon pack with a clearly better
    /// Joker and no affordable shop Joker competing for the same slot.
    replace_joker: Option<usize>,
}

/// Pick the best pack by category prior plus the best content it can offer.
///
/// Opening a pack never needs an inventory slot. Buffoon packs are the only
/// exception: the simulator rejects a Joker pick when slots are full, so a
/// Buffoon pack is only worth buying when a current Joker can be sold first.
/// (In the real game a Buffoon pack can be opened with full slots; this is a
/// known simulator gap, handled here by selling first.)
fn best_pack_candidate(game: &Game, floor: usize) -> Option<PackCandidate> {
    let discount = game.vouchers.discount_pct();
    let jokers_full = game.jokers.len() >= game.joker_slots();
    // Do not churn the lineup for a pack when the shop itself already offers a
    // Joker that can be bought on the next step.
    let replace_allowed = jokers_full && best_shop_joker_score(game, floor).is_none();
    let worst_joker = replace_allowed
        .then(|| worst_non_negative_joker(game))
        .flatten();

    game.shop
        .packs
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            let mut replace_joker = None;
            let contents = offer
                .item
                .contents
                .iter()
                .filter_map(|content| match content {
                    PackContent::Joker(joker) if jokers_full && !joker_fits(game, joker) => {
                        let (worst_index, worst_score) = worst_joker?;
                        let score = joker_score(&game, joker);
                        if score < MIN_JOKER_SCORE
                            || score < worst_score + upgrade_margin(worst_score)
                        {
                            return None;
                        }
                        replace_joker.get_or_insert(worst_index);
                        Some(1000 + score)
                    }
                    _ => pack_content_base(game, content),
                })
                .max();
            let contents = contents?;
            let bonus = (contents / 50).clamp(0, 20);
            Some(PackCandidate {
                score: pack_score(game, offer.item.category, offer.item.size) + bonus,
                index,
                replace_joker,
            })
        })
        .max_by_key(|candidate| candidate.score)
}

#[cfg(test)]
fn best_pack(game: &Game, floor: usize) -> Option<usize> {
    best_pack_candidate(game, floor).map(|candidate| candidate.index)
}

/// Category prior for a booster pack, boosted when the pack feeds an owned
/// scaling Joker: Standard into Hologram, Arcana into Fortune Teller, and
/// Celestial into Constellation.
fn pack_score(game: &Game, category: PackCategory, size: PackSize) -> i32 {
    let base = match category {
        PackCategory::Buffoon => 100,
        // Spectral cards are run-defining; keep them at least on par with
        // Arcana instead of the old worst-category score.
        PackCategory::Spectral => 88,
        // Celestial packs are pure scaling and Standard packs supply the
        // cards the run needs. Neither is slot-gated; only the contents decide.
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
            PackSize::Mega => 3,
            PackSize::Jumbo => 2,
            PackSize::Normal => 1,
        }
}

/// Best affordable direct consumable as `(shop index, value)`.
///
/// Planets are only considered for hands the run actually plays/levels, unless
/// the run owns Constellation (any Planet feeds it). Targetless Tarots are
/// considered for immediate use from hand; owning Fortune Teller also makes
/// target-bearing Tarots worth buying because the blind step will use them.
fn best_direct_consumable(game: &Game, floor: usize) -> Option<(usize, i32)> {
    let discount = game.vouchers.discount_pct();
    let feed_constellation = has_joker(game, "j_constellation");
    let feed_fortune_teller = has_joker(game, "j_fortune_teller");
    game.shop
        .consumables
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            let value = match offer.item {
                Consumable::Planet(planet) => {
                    if !feed_constellation && !planet_is_active(game, planet) {
                        return None;
                    }
                    let score = planet_score(game, planet);
                    if feed_constellation {
                        score + CONSTELLATION_PLANET_BONUS
                    } else {
                        score
                    }
                }
                Consumable::Tarot(tarot) => {
                    if tarot.requires_hand() && !feed_fortune_teller {
                        return None;
                    }
                    let score = tarot_score(game, tarot);
                    let min = if feed_fortune_teller {
                        FORTUNE_TELLER_TAROT_MIN
                    } else {
                        DIRECT_CONSUMABLE_MIN
                    };
                    if score < min {
                        return None;
                    }
                    score
                }
                Consumable::Spectral(spectral) => {
                    if spectral.requires_hand() {
                        return None;
                    }
                    let score = spectral_score(game, spectral);
                    if score < DIRECT_CONSUMABLE_MIN {
                        return None;
                    }
                    score
                }
            };
            Some((index, value))
        })
        .max_by_key(|(index, value)| (*value, *index))
}

/// Kept for callers/tests that only need the best direct Planet.
#[cfg(test)]
fn best_consumable(game: &Game, floor: usize) -> Option<usize> {
    best_direct_consumable(game, floor).and_then(|(index, _)| {
        matches!(game.shop.consumables[index].item, Consumable::Planet(_)).then_some(index)
    })
}

/// Best affordable Joker on the shop shelf, ignoring whether a slot is free.
fn best_shop_joker_score(game: &Game, floor: usize) -> Option<(i32, usize)> {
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

fn best_joker(game: &Game, floor: usize) -> Option<usize> {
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

fn upgrade_margin(worst_score: i32) -> i32 {
    if worst_score >= STRONG_JOKER_SCORE {
        // A top-tier Joker is only sold for an unmistakable upgrade.
        JOKER_UPGRADE_MARGIN * 2 + 20
    } else if worst_score >= 140 {
        JOKER_UPGRADE_MARGIN + 30
    } else {
        JOKER_UPGRADE_MARGIN
    }
}

fn worst_non_negative_joker(game: &Game) -> Option<(usize, i32)> {
    game.jokers
        .iter()
        .enumerate()
        .filter(|(_, joker)| joker.edition() != Edition::Negative)
        .map(|(index, joker)| (index, joker_score(&game, joker)))
        .min_by_key(|(index, score)| (*score, *index))
}

/// Unusable Jokers (DNA/Trading Card until Setup intents exist) are worth
/// selling even without a shop replacement: an empty slot can be filled by a
/// future shop, a pack, or Judgement.
fn unusable_joker_index(game: &Game) -> Option<usize> {
    game.jokers
        .iter()
        .enumerate()
        .filter(|(_, joker)| {
            joker.edition() != Edition::Negative && joker_score(&game, joker) < MIN_JOKER_SCORE
        })
        .min_by_key(|(index, joker)| (joker_score(&game, joker), *index))
        .map(|(index, _)| index)
}

/// When Joker slots are full, return the worst Joker to sell for a clearly
/// better affordable shop Joker. The next shop step buys the replacement.
fn joker_upgrade_sell(game: &Game, floor: usize) -> Option<usize> {
    if game.jokers.len() < game.joker_slots() {
        return None;
    }
    let (shop_score, _) = best_shop_joker_score(game, floor)?;
    let (worst_index, worst_score) = worst_non_negative_joker(game)?;
    (shop_score >= worst_score + upgrade_margin(worst_score)).then_some(worst_index)
}

/// A Planet is worth using when its hand is part of the run: it has been
/// played at least once or already levelled by a previous Planet.
fn planet_is_active(game: &Game, planet: Planets) -> bool {
    let level = game.planetarium.level(planet.hand_rank());
    level.plays > 0 || level.level > 1
}

/// Best held consumable to spend before shopping.
fn best_shop_consumable_use(game: &Game) -> Option<usize> {
    let mut best: Option<(i32, usize)> = None;
    for (index, consumable) in game.consumables.iter().enumerate() {
        let score = match consumable {
            Consumable::Planet(planet) => {
                if !planet_is_active(game, *planet) {
                    continue;
                }
                planet_score(game, *planet)
            }
            Consumable::Tarot(tarot) => {
                if tarot.requires_hand() {
                    continue;
                }
                tarot_score(game, *tarot)
            }
            Consumable::Spectral(spectral) => {
                if spectral.requires_hand() {
                    continue;
                }
                spectral_score(game, *spectral)
            }
        };
        if score <= 0 {
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|(best_score, best_index)| (score, index) > (*best_score, *best_index))
        {
            best = Some((score, index));
        }
    }
    best.map(|(_, index)| index)
}

/// Rough value of keeping a consumable. Played/levelled Planets are protected
/// by a large constant; unplayed Planets and dead Tarots/Spectrals are cheap.
fn consumable_keep_value(game: &Game, consumable: &Consumable) -> i32 {
    match consumable {
        Consumable::Planet(planet) => {
            if planet_is_active(game, *planet) {
                1000 + planet_score(game, *planet)
            } else {
                planet_score(game, *planet)
            }
        }
        Consumable::Tarot(tarot) => tarot_score(game, *tarot),
        Consumable::Spectral(spectral) => spectral_score(game, *spectral),
    }
}

/// Worst junk consumable to sell when a full inventory is blocking a better
/// option worth `wanted_value`. Returns `None` when the inventory has room or
/// every consumable is valuable enough to keep.
fn worst_sellable_consumable(game: &Game, wanted_value: i32) -> Option<usize> {
    if game.consumables.len() < game.consumable_slots() {
        return None;
    }
    game.consumables
        .iter()
        .enumerate()
        .map(|(index, consumable)| (consumable_keep_value(game, consumable), index))
        .filter(|(value, _)| *value <= MAX_SELL_CONSUMABLE_VALUE && *value + 50 <= wanted_value)
        .min_by_key(|(value, index)| (*value, *index))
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

fn has_joker(game: &Game, id: &str) -> bool {
    game.jokers.iter().any(|joker| joker.id() == id)
}

fn suit_index(suit: Suit) -> usize {
    match suit {
        Suit::Spade => 0,
        Suit::Heart => 1,
        Suit::Club => 2,
        Suit::Diamond => 3,
    }
}

/// The suit the run is actually building toward.
///
/// Counts every card the run owns (draw pile, current hand, discard pile) and
/// adds a weight for suit-synergy Jokers. A dedicated suit Joker beats an even
/// deck, but a deck already strongly skewed toward another suit still wins
/// over a single Joker. Ties prefer Spades, then Hearts, Clubs, Diamonds.
fn primary_suit(game: &Game) -> Suit {
    let mut weights = [0_i32; 4];
    let mut add = |suit: Suit, weight: i32| weights[suit_index(suit)] += weight;

    for card in game.deck.cards() {
        add(card.suit, 1);
    }
    for card in game.available.cards() {
        add(card.suit, 1);
    }
    for card in &game.discarded {
        add(card.suit, 1);
    }

    for joker in &game.jokers {
        match joker.id() {
            "j_arrowhead" => add(Suit::Spade, 12),
            "j_bloodstone" => add(Suit::Heart, 12),
            "j_onyx_agate" => add(Suit::Club, 12),
            "j_rough_gem" => add(Suit::Diamond, 12),
            "j_blackboard" => {
                add(Suit::Spade, 8);
                add(Suit::Club, 8);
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

fn joker_role(id: &str) -> JokerRole {
    match id {
        "j_blueprint" | "j_brainstorm" => JokerRole::Copy,

        // Reliable xMult & scaling xMult
        "j_cavendish" | "j_card_sharp" | "j_blackboard" | "j_hologram" | "j_constellation"
        | "j_triboulet" | "j_yorick" | "j_photograph" | "j_ramen" | "j_acrobat"
        | "j_drivers_license" | "j_duo" | "j_trio" | "j_family" | "j_order" | "j_tribe"
        | "j_throwback" | "j_baseball" | "j_stencil" | "j_campfire" | "j_lucky_cat"
        | "j_steel_joker" | "j_glass" | "j_ancient" | "j_hit_the_road" | "j_loyalty_card" => {
            JokerRole::XMult
        }

        // Scaling +Mult
        "j_green_joker" | "j_spare_trousers" | "j_ride_the_bus" | "j_red_card" | "j_supernova"
        | "j_flash" | "j_fortune_teller" | "j_bootstraps" | "j_swashbuckler" => {
            JokerRole::ScalingMult
        }

        // Flat +Mult
        "j_gros_michel" | "j_abstract" | "j_half" | "j_mystic_summit" | "j_fibonacci"
        | "j_even_steven" | "j_scholar" | "j_popcorn" | "j_smiley" | "j_misprint"
        | "j_raised_fist" | "j_onyx_agate" | "j_bloodstone" | "j_shoot_the_moon" => {
            JokerRole::FlatMult
        }

        // +Chips
        "j_stuntman" | "j_bull" | "j_wee" | "j_runner" | "j_square" | "j_castle"
        | "j_blue_joker" | "j_banner" | "j_scary_face" | "j_odd_todd" | "j_ice_cream"
        | "j_arrowhead" => JokerRole::Chips,

        // Economy
        "j_rocket" | "j_golden" | "j_to_the_moon" | "j_cloud_9" | "j_mail" | "j_business"
        | "j_egg" | "j_midas_mask" | "j_reserved_parking" | "j_delayed_grat" | "j_rough_gem" => {
            JokerRole::Econ
        }

        // Traps / unsupported by current micro planner
        "j_dna" | "j_trading" | "j_ceremonial" | "j_madness" | "j_obelisk" => JokerRole::Unusable,

        _ => JokerRole::Utility,
    }
}

fn joker_base_score(id: &str) -> i32 {
    match id {
        // S-tier: run-winning engines and unconditional xMult
        "j_blueprint" | "j_brainstorm" | "j_cavendish" | "j_triboulet" | "j_yorick"
        | "j_hologram" | "j_constellation" => 220,

        // A-tier: strong xMult, top scaling, and elite retriggers
        "j_card_sharp" | "j_blackboard" | "j_photograph" | "j_hanging_chad" | "j_duo"
        | "j_trio" | "j_family" | "j_drivers_license" | "j_green_joker" | "j_spare_trousers"
        | "j_ride_the_bus" | "j_supernova" | "j_bull" | "j_stuntman" => 175,

        // B-tier: solid scaling, reliable econ, and strong early carries
        "j_ramen" | "j_acrobat" | "j_order" | "j_tribe" | "j_throwback" | "j_baseball"
        | "j_flash" | "j_fortune_teller" | "j_bootstraps" | "j_red_card" | "j_rocket"
        | "j_golden" | "j_to_the_moon" | "j_mail" | "j_cloud_9" | "j_gros_michel"
        | "j_abstract" | "j_fibonacci" | "j_half" | "j_wee" | "j_runner" | "j_riff_raff" => 140,

        // C-tier: decent early/mid-game or conditional/deck-dependent xMult
        "j_business" | "j_egg" | "j_midas_mask" | "j_scary_face" | "j_odd_todd"
        | "j_even_steven" | "j_scholar" | "j_banner" | "j_mystic_summit" | "j_blue_joker"
        | "j_square" | "j_popcorn" | "j_ice_cream" | "j_swashbuckler" | "j_campfire"
        | "j_ancient" | "j_steel_joker" | "j_lucky_cat" | "j_glass" | "j_loyalty_card"
        | "j_hit_the_road" | "j_stencil" => 105,

        // not harmful but not that useful
        "j_credit_card" => 0,

        // Unusable / actively harmful without dedicated micro support
        "j_dna" | "j_trading" | "j_ceremonial" | "j_madness" | "j_obelisk" => -125,

        _ => 65,
    }
}

/// Adjustment for a Joker's per-instance runtime state.
///
/// Shop offers are not initialized until purchase (`counter == 0`), so a zero
/// counter means "fresh offer" and must not be read as a spent decaying Joker.
/// Owned decaying Jokers drop sharply as they run out; scaling Jokers gain
/// value as they accumulate.
fn joker_state_adj(joker: &Jokers) -> i32 {
    match joker {
        // Decaying Jokers: tank their score once they are mostly spent.
        Jokers::IceCream(ice_cream) => match ice_cream.state.counter {
            chips if chips <= 0.0 => 0, // fresh shop offer
            chips if chips <= 35.0 => -90,
            chips if chips <= 60.0 => -40,
            _ => 0,
        },
        Jokers::Popcorn(popcorn) => match popcorn.state.counter {
            mult if mult <= 0.0 => 0,
            mult if mult <= 8.0 => -85,
            mult if mult <= 12.0 => -35,
            _ => 0,
        },
        Jokers::Ramen(ramen) => match ramen.state.counter {
            x_mult if x_mult <= 0.0 => 0,
            x_mult if x_mult <= 1.10 => -85,
            x_mult if x_mult <= 1.30 => -35,
            _ => 0,
        },
        Jokers::Seltzer(seltzer) => match seltzer.state.counter {
            hands if hands <= 0.0 => 0,
            hands if hands <= 1.0 => -70,
            hands if hands <= 3.0 => -30,
            _ => 0,
        },
        Jokers::TurtleBean(bean) => match bean.state.counter {
            hands if hands <= 0.0 => 0,
            hands if hands <= 1.0 => -30,
            hands if hands <= 2.0 => -15,
            _ => 0,
        },
        // Scaling Jokers: protect accumulated value from a fresh replacement.
        Jokers::Hologram(hologram) => ((hologram.state.counter - 1.0).max(0.0) * 80.0) as i32,
        Jokers::Constellation(constellation) => {
            ((constellation.state.counter - 1.0).max(0.0) * 100.0) as i32
        }
        Jokers::FortuneTeller(fortune) => (fortune.state.counter.clamp(0.0, 40.0) * 3.0) as i32,
        Jokers::GreenJoker(green) => (green.state.counter.clamp(0.0, 40.0) * 3.0) as i32,
        Jokers::SpareTrousers(trousers) => (trousers.state.counter.clamp(0.0, 40.0) * 3.0) as i32,
        Jokers::FlashCard(flash) => (flash.state.counter.clamp(0.0, 20.0) * 4.0) as i32,
        Jokers::RedCard(red) => (red.state.counter.clamp(0.0, 20.0) * 3.0) as i32,
        Jokers::LuckyCat(cat) => ((cat.state.counter - 1.0).max(0.0) * 100.0) as i32,
        Jokers::Campfire(campfire) => ((campfire.state.counter - 1.0).max(0.0) * 100.0) as i32,
        Jokers::GlassJoker(glass) => ((glass.state.counter - 1.0).max(0.0) * 60.0) as i32,
        Jokers::Vampire(vampire) => ((vampire.state.counter - 1.0).max(0.0) * 100.0) as i32,
        Jokers::Madness(madness) => ((madness.state.counter - 1.0).max(0.0) * 80.0) as i32,
        _ => 0,
    }
}

fn edition_bonus(edition: Edition) -> i32 {
    match edition {
        Edition::Negative => 120,   // Free slot: almost always worth taking
        Edition::Polychrome => 85,  // Unconditional x1.5 Mult
        Edition::Holographic => 45, // +10 Mult
        Edition::Foil => 25,        // +50 Chips
        _ => 0,
    }
}

#[rustfmt::skip]
fn joker_score(game: &Game, joker: &Jokers) -> i32 {
    let id = joker.id();
    let base = joker_base_score(id);
    if base < MIN_JOKER_SCORE {
        return base;
    }

    let role = joker_role(id);

    // Count roles among *other* owned Jokers (pointer check avoids double-counting
    // when scoring a Joker that is already in `game.jokers`).
    let mut flat_mults = 0;
    let mut scaling_mults = 0;
    let mut chips = 0;
    let mut x_mults = 0;
    let mut econs = 0;
    let mut has_photo = false;
    let mut has_chad = false;

    for owned in &game.jokers {
        if std::ptr::eq(owned, joker) {
            continue;
        }
        match joker_role(owned.id()) {
            JokerRole::FlatMult => flat_mults += 1,
            JokerRole::ScalingMult => scaling_mults += 1,
            JokerRole::Chips => chips += 1,
            JokerRole::XMult => x_mults += 1,
            JokerRole::Econ => econs += 1,
            _ => {}
        }
        if owned.id() == "j_photograph" {
            has_photo = true;
        }
        if owned.id() == "j_hanging_chad" {
            has_chad = true;
        }
    }

    let total_mult_sources = flat_mults + scaling_mults;

    // Balance the lineup: reward missing core roles, penalize stacking redundant ones.
    let role_adj = match role {
        JokerRole::FlatMult => match total_mult_sources {
            0 => 45,
            1 => 10,
            _ => -35,
        },
        JokerRole::ScalingMult => match total_mult_sources {
            0 => 50,
            1 => 20,
            _ => -15,
        },
        JokerRole::Chips => match chips {
            0 => 35,
            1 => 0,
            _ => -30,
        },
        JokerRole::XMult => {
            if total_mult_sources > 0 {
                35 // xMult shines once you have +Mult to multiply
            } else {
                -15 // Don't starve early blinds of base +Mult
            }
        }
        JokerRole::Econ => match econs {
            0 => 35,
            1 => -10,
            _ => -45,
        },
        JokerRole::Copy => {
            // Blueprint/Brainstorm are best when there's already a strong target.
            if x_mults > 0 || total_mult_sources > 0 {
                40
            } else {
                0
            }
        }
        JokerRole::Utility | JokerRole::Unusable => 0,
    };

    // Specific synergies and anti-synergies.
    let mut synergy_adj = 0;
    if (id == "j_photograph" && has_chad) || (id == "j_hanging_chad" && has_photo) {
        synergy_adj += 80; // Photochad is an instant run-winner
    }
    if id == "j_stencil" {
        let other_slots_used = game
            .jokers
            .iter()
            .filter(|o| !std::ptr::eq(*o, joker) && o.edition() != Edition::Negative)
            .count() as i32;
        let empty = (game.joker_slots() as i32 - other_slots_used - 1).max(0);
        synergy_adj += empty * 35 - other_slots_used * 25;
    }

    if id == "j_credit_card" {
      let money = game.money as f32;
      synergy_adj -= (-6.25 * money + 50.0) as i32;
    }

    // Ride the Bus keeps its streak in game-level state rather than JokerState.
    if id == "j_ride_the_bus" {
        synergy_adj += (game.consecutive_hands_without_face_card().min(40) as i32) * 3;
    }

    let rarity = match joker.rarity() {
        Rarity::Legendary => 25,
        Rarity::Rare => 15,
        Rarity::Uncommon => 8,
        Rarity::Common => 0,
    };

    base + role_adj
        + synergy_adj
        + edition_bonus(joker.edition())
        + rarity
        + joker_state_adj(joker)
}

/// Score a Planet for the current run.
///
/// A hand that has actually been played (or levelled) should beat an unplayed
/// hand even when the latter has a stronger base rank. The active bonus keeps
/// Celestial pack picks focused on the run's real hands; unplayed hands only
/// win when the pack has no active Planet at all (a deliberate pivot).
fn planet_score(game: &Game, planet: Planets) -> i32 {
    let rank = planet.hand_rank();
    let level = game.planetarium.level(rank);
    let active = level.plays > 0 || level.level > 1;
    let base = 20;
    let plays = (level.plays.min(10) as i32) * 20;
    let levels = (level.level.saturating_sub(1).min(10) as i32) * 15;
    let active_bonus = if active { 80 } else { 0 };
    base + hand_strength_prior(rank.scoring_rank()) + plays + levels + active_bonus
}

fn hand_strength_prior(rank: HandRank) -> i32 {
    match rank {
        HandRank::HighCard => 0,
        HandRank::OnePair => 3,
        HandRank::TwoPair => 6,
        HandRank::ThreeOfAKind => 9,
        HandRank::Straight => 14,
        HandRank::Flush => 16,
        HandRank::FullHouse => 18,
        HandRank::FourOfAKind => 22,
        HandRank::StraightFlush | HandRank::RoyalFlush => 26,
        HandRank::FiveOfAKind => 30,
        HandRank::FlushHouse => 34,
        HandRank::FlushFive => 38,
    }
}

/// One pack pick: the score and the legal target positions it needs.
struct PackChoice {
    score: i32,
    targets: Vec<usize>,
}

fn joker_fits(game: &Game, joker: &Jokers) -> bool {
    // Negative Jokers raise the slot cap before the capacity check.
    joker.edition() == Edition::Negative || game.jokers.len() < game.joker_slots()
}

/// Context-free content value, used when comparing whole packs in the shop.
///
/// Target-bearing Tarots/Spectrals are included here because their targets
/// only exist once the pack is open (Arcana/Spectral packs draw a hand).
fn pack_content_base(game: &Game, content: &PackContent) -> Option<i32> {
    match content {
        PackContent::Joker(joker) => (joker_score(game, joker) >= MIN_JOKER_SCORE
            && joker_fits(game, joker))
        .then_some(1000 + joker_score(game, joker)),
        PackContent::Planet(planet) => Some(650 + planet_score(game, *planet)),
        PackContent::Tarot(tarot) => {
            let score = tarot_score(game, *tarot);
            (score > 0).then_some(500 + score)
        }
        PackContent::Spectral(spectral) => {
            let score = spectral_score(game, *spectral);
            (score > 0).then_some(700 + score)
        }
        PackContent::PlayingCard(_) => Some(if has_joker(game, "j_hologram") {
            HOLOGRAM_PLAYING_CARD_SCORE
        } else {
            300
        }),
    }
}

/// Content value plus a concrete, legal target set for the open pack.
fn pack_content_choice(game: &Game, content: &PackContent) -> Option<PackChoice> {
    let base = pack_content_base(game, content)?;
    let (targets, bonus) = match content {
        PackContent::Tarot(tarot) => tarot_targets(game, *tarot)?,
        PackContent::Spectral(spectral) => spectral_targets(game, *spectral)?,
        _ => (Vec::new(), 0),
    };
    Some(PackChoice {
        score: base + bonus,
        targets,
    })
}

/// Choose a card from the open booster.
pub(super) fn pack_action(game: &Game) -> Option<MacroAction> {
    let open = game.open_pack.as_ref()?;
    if open.picks_remaining == 0 {
        return Some(MacroAction::SkipPack);
    }
    let mut best: Option<(i32, usize, Vec<usize>)> = None;
    for (index, content) in open.contents.iter().enumerate() {
        let Some(choice) = pack_content_choice(game, content) else {
            continue;
        };
        match &best {
            Some((best_score, _, _)) if choice.score <= *best_score => {}
            _ => best = Some((choice.score, index, choice.targets)),
        }
    }
    match best {
        Some((score, index, targets)) if score > 0 => {
            Some(MacroAction::PickPackCard { index, targets })
        }
        _ => Some(MacroAction::SkipPack),
    }
}

fn tarot_score(game: &Game, tarot: Tarot) -> i32 {
    let slots_free = game.consumables.len() < game.consumable_slots();
    match tarot {
        Tarot::Fool => {
            // The Fool only copies the last Tarot/Planet used. With no prior
            // consumable (or no free slot) it is a no-op.
            if slots_free && fool_has_copy_target(game) {
                380
            } else {
                0
            }
        }
        Tarot::Hermit => {
            let gain = game.money.min(20);
            if gain == 0 { 0 } else { 350 + gain as i32 * 5 }
        }
        Tarot::Temperance => {
            let gain = game
                .jokers
                .iter()
                .map(|joker| joker.sell_value())
                .sum::<usize>()
                .min(50);
            if gain == 0 { 0 } else { 340 + gain as i32 * 4 }
        }
        Tarot::WheelOfFortune => {
            if game.jokers.is_empty() {
                0
            } else {
                360
            }
        }
        Tarot::HighPriestess | Tarot::Emperor => {
            if slots_free {
                370
            } else {
                0
            }
        }
        Tarot::Judgement => {
            if game.jokers.len() < game.joker_slots() {
                430
            } else {
                0
            }
        }
        Tarot::Death => 470,
        Tarot::HangedMan => 420,
        Tarot::Star => suit_tarot_score(game, Suit::Diamond),
        Tarot::Moon => suit_tarot_score(game, Suit::Club),
        Tarot::Sun => suit_tarot_score(game, Suit::Heart),
        Tarot::World => suit_tarot_score(game, Suit::Spade),
        Tarot::Strength => 390,
        Tarot::Chariot | Tarot::Justice | Tarot::Devil => 410,
        Tarot::Magician | Tarot::Empress | Tarot::Hierophant | Tarot::Lovers | Tarot::Tower => 380,
    }
}

/// Score a suit-conversion Tarot (Star/Moon/Sun/World).
///
/// The policy commits to one primary suit so repeated conversions reinforce a
/// flush instead of undoing previous deck fixing. The only off-suit exception
/// is a blind where up to three conversions would complete five cards of that
/// suit, which is worth a lot when the current hand cannot clear the blind.
fn suit_tarot_score(game: &Game, suit: Suit) -> i32 {
    if suit == primary_suit(game) {
        return 460;
    }
    if matches!(game.stage, Stage::Blind(_)) {
        let cards = game.available.cards();
        let suited = cards.iter().filter(|card| card.suit == suit).count();
        let off_suit = cards.len() - suited;
        if suited + off_suit.min(3) >= 5 {
            return 320;
        }
    }
    if has_joker(game, "j_fortune_teller") {
        80
    } else {
        0
    }
}

fn fool_has_copy_target(game: &Game) -> bool {
    game.last_consumable_used.is_some() || game.tarots_used > 0 || !game.planets_used.is_empty()
}

fn spectral_score(game: &Game, spectral: Spectral) -> i32 {
    let joker_slot = game.jokers.len() < game.joker_slots();
    match spectral {
        Spectral::Soul => {
            if joker_slot {
                620
            } else {
                0
            }
        }
        Spectral::BlackHole => 640,
        Spectral::Wraith => {
            if joker_slot {
                470
            } else {
                0
            }
        }
        Spectral::Ankh | Spectral::Hex => {
            if game.jokers.is_empty() {
                0
            } else {
                480
            }
        }
        Spectral::Ectoplasm => {
            if game.jokers.is_empty() {
                0
            } else {
                430
            }
        }
        Spectral::Aura => 500,
        Spectral::Cryptid => 490,
        Spectral::Talisman => 460,
        Spectral::DejaVu | Spectral::Trance | Spectral::Medium => 430,
        Spectral::Familiar | Spectral::Grim | Spectral::Incantation => 470,
        Spectral::Sigil => 400,
        Spectral::Ouija => 380,
        Spectral::Immolate => 300,
    }
}

/// A rough "how much would I lose if this card disappeared" value.
fn card_keep_value(card: &Card) -> i32 {
    let mut value = card.chips() as i32;
    if card.enhancement.is_some() {
        value += 4;
    }
    if card.seal.is_some() {
        value += 3;
    }
    value
        + match card.edition {
            Edition::Base => 0,
            Edition::Foil => 6,
            Edition::Holographic => 8,
            Edition::Polychrome | Edition::Negative => 10,
        }
}

/// Select `count` highest-value cards, optionally avoiding already-enhanced
/// cards when the effect would overwrite that enhancement.
fn top_indices(cards: &[Card], count: usize, prefer_unenhanced: bool) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..cards.len()).collect();
    indices.sort_by_key(|&index| {
        let card = &cards[index];
        let enhanced = i32::from(prefer_unenhanced && card.enhancement.is_some());
        (enhanced, Reverse(card_keep_value(card)))
    });
    indices.truncate(count);
    indices.sort_unstable();
    indices
}

fn tarot_targets(game: &Game, tarot: Tarot) -> Option<(Vec<usize>, i32)> {
    let (min, max) = (tarot.min_targets(), tarot.max_targets());
    if max == 0 {
        return Some((Vec::new(), 0));
    }
    let cards = game.available.cards();
    if cards.is_empty() || min > cards.len() {
        return None;
    }
    match tarot {
        // Death overwrites the first selected card with the second, so order
        // is [destination, source].
        Tarot::Death => {
            if cards.len() < 2 {
                return None;
            }
            let mut best = None;
            for destination in 0..cards.len() {
                for source in 0..cards.len() {
                    if destination == source {
                        continue;
                    }
                    let gain =
                        card_keep_value(&cards[source]) - card_keep_value(&cards[destination]);
                    if best.as_ref().is_none_or(|(_, best_gain)| gain > *best_gain) {
                        best = Some((vec![destination, source], gain));
                    }
                }
            }
            let (targets, gain) = best?;
            Some((targets, (gain * 5).clamp(0, 60) + 10))
        }
        // Destroy the least valuable card. One target is enough to thin the
        // deck without also losing a second useful card.
        Tarot::HangedMan => {
            let target = (0..cards.len()).min_by_key(|&index| card_keep_value(&cards[index]))?;
            let bonus = (20 - card_keep_value(&cards[target])).max(0) * 2;
            Some((vec![target], bonus))
        }
        Tarot::Star => suit_targets(&cards, Suit::Diamond),
        Tarot::Moon => suit_targets(&cards, Suit::Club),
        Tarot::Sun => suit_targets(&cards, Suit::Heart),
        Tarot::World => suit_targets(&cards, Suit::Spade),
        // Strength should raise the highest card that is not already an Ace.
        Tarot::Strength => {
            let target = (0..cards.len())
                .filter(|&index| cards[index].value != balatro_rs::card::Value::Ace)
                .max_by_key(|&index| cards[index].value)
                .unwrap_or(0);
            Some((vec![target], 5))
        }
        // Single-card enhancement/conversion Tarots.
        Tarot::Lovers | Tarot::Chariot | Tarot::Justice | Tarot::Devil | Tarot::Tower => {
            Some((top_indices(&cards, 1, true), 10))
        }
        // Two-card enhancement Tarots.
        Tarot::Magician | Tarot::Empress | Tarot::Hierophant => {
            Some((top_indices(&cards, max.min(cards.len()), true), 8))
        }
        // Legal, sane default for anything else.
        _ => {
            let count = min.clamp(1, max.min(cards.len()));
            Some((top_indices(&cards, count, true), 0))
        }
    }
}

/// Convert up to three off-suit cards into the Tarot's suit. Prefer cards from
/// the least-represented suit so an existing flush suit is not broken up.
fn suit_targets(cards: &[Card], suit: Suit) -> Option<(Vec<usize>, i32)> {
    let mut candidates: Vec<usize> = (0..cards.len())
        .filter(|&index| cards[index].suit != suit)
        .collect();
    let suit_count = cards.iter().filter(|card| card.suit == suit).count() as i32;
    if candidates.is_empty() {
        // Every card is already the target suit. A target is still legal;
        // just do not pretend it improved anything.
        return Some((vec![0], 0));
    }
    candidates.sort_by_key(|&index| {
        let color_count = cards
            .iter()
            .filter(|card| card.suit == cards[index].suit)
            .count();
        (color_count, Reverse(cards[index].value))
    });
    candidates.truncate(3);
    candidates.sort_unstable();
    let bonus = suit_count * 5 + candidates.len() as i32 * 4;
    Some((candidates, bonus))
}

fn spectral_targets(game: &Game, spectral: Spectral) -> Option<(Vec<usize>, i32)> {
    let (min, max) = (spectral.min_targets(), spectral.max_targets());
    if max == 0 {
        return Some((Vec::new(), 0));
    }
    let cards = game.available.cards();
    if cards.is_empty() || min > cards.len() {
        return None;
    }
    let target = match spectral {
        // Copying a card is best on the strongest card in hand.
        Spectral::Cryptid => (0..cards.len()).max_by_key(|&index| card_keep_value(&cards[index])),
        // Seals/editions are wasted on a card that already has one.
        Spectral::Talisman | Spectral::DejaVu | Spectral::Trance | Spectral::Medium => {
            let mut indices: Vec<usize> = (0..cards.len()).collect();
            indices.sort_by_key(|&index| {
                let card = &cards[index];
                (i32::from(card.seal.is_some()), Reverse(card.value))
            });
            indices.first().copied()
        }
        Spectral::Aura => {
            let mut indices: Vec<usize> = (0..cards.len()).collect();
            indices.sort_by_key(|&index| {
                let card = &cards[index];
                (
                    i32::from(card.edition != Edition::Base),
                    Reverse(card.value),
                )
            });
            indices.first().copied()
        }
        _ => (0..cards.len()).max_by_key(|&index| card_keep_value(&cards[index])),
    }?;
    let bonus = 10 + cards[target].value as i32;
    Some((vec![target], bonus))
}

#[cfg(test)]
mod tests;
