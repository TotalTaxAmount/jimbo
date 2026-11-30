//! Minimal run policy used by the CLI and the simulator.

use balatro_rs::{
    consumable::Consumable,
    game::Game,
    joker::{Jokers, Rarity},
    pack::{PackCategory, PackContent, PackSize},
    stage::Stage,
    voucher::Voucher,
};

use super::MacroAction;

/// Money the policy tries to keep before discretionary purchases.
pub const INTEREST_FLOOR: usize = 5;

/// Buy the best available upgrade while preserving the interest floor.
pub fn shop_action(game: &Game) -> Option<MacroAction> {
    shop_action_with_floor(game, INTEREST_FLOOR)
}

pub(super) fn shop_action_with_floor(game: &Game, interest_floor: usize) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }

    // Planets are pure upgrades and cost nothing to use. Spend them before
    // shopping so the slots can be refilled.
    if let Some(index) = game
        .consumables
        .iter()
        .position(|consumable| matches!(consumable, Consumable::Planet(_)))
    {
        return Some(MacroAction::UseConsumable {
            index,
            targets: Vec::new(),
        });
    }

    // Build the Joker lineup first; packs and vouchers compete for the same
    // cash and should not starve the scoring engine.
    if let Some(index) = best_joker(game, interest_floor) {
        return Some(MacroAction::BuyJoker(index));
    }
    if let Some(index) = best_voucher(game, interest_floor) {
        return Some(MacroAction::BuyVoucher(index));
    }
    if let Some(index) = best_pack(game, interest_floor.max(8)) {
        return Some(MacroAction::BuyPack(index));
    }
    if let Some(index) = best_consumable(game, interest_floor) {
        return Some(MacroAction::BuyConsumable(index));
    }
    None
}

fn affordable(cost: usize, money: usize, floor: usize) -> bool {
    cost == 0 || (cost <= money && money - cost >= floor)
}

fn best_voucher(game: &Game, floor: usize) -> Option<usize> {
    game.shop
        .vouchers
        .iter()
        .enumerate()
        .filter(|(_, offer)| !offer.owned)
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(game.vouchers.discount_pct());
            affordable(cost, game.money, floor).then_some((voucher_score(offer.item), index))
        })
        .filter(|(score, _)| *score >= 60)
        .max_by_key(|(score, _)| *score)
        .map(|(_, index)| index)
}

fn voucher_score(voucher: Voucher) -> u8 {
    match voucher {
        Voucher::Overstock | Voucher::OverstockPlus => 100,
        Voucher::Grabber | Voucher::NachoTong => 95,
        Voucher::Wasteful | Voucher::Recyclomancy => 90,
        Voucher::Telescope | Voucher::Observatory => 85,
        Voucher::SeedMoney | Voucher::MoneyTree => 80,
        Voucher::RerollSurplus | Voucher::RerollGlut => 75,
        Voucher::Antimatter | Voucher::MagicTrick => 70,
        Voucher::PaintBrush | Voucher::Palette => 65,
        Voucher::ClearanceSale | Voucher::Liquidation => 60,
        Voucher::Hone | Voucher::GlowUp => 50,
        Voucher::TarotMerchant
        | Voucher::TarotTycoon
        | Voucher::PlanetMerchant
        | Voucher::PlanetTycoon => 40,
        Voucher::CrystalBall | Voucher::OmenGlobe => 35,
        Voucher::Blank => 0,
        _ => 20,
    }
}

fn best_pack(game: &Game, floor: usize) -> Option<usize> {
    let jokers_full = game.jokers.len() >= game.joker_slots();
    let consumables_full = game.consumables.len() >= game.consumable_slots();
    game.shop
        .packs
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let useful = match offer.item.category {
                PackCategory::Buffoon => !jokers_full,
                PackCategory::Celestial | PackCategory::Arcana | PackCategory::Spectral => {
                    !consumables_full
                }
                PackCategory::Standard => true,
            };
            let cost = offer.effective_cost(game.vouchers.discount_pct());
            (useful && affordable(cost, game.money, floor))
                .then_some((pack_score(offer.item.category, offer.item.size), index))
        })
        .max_by_key(|(score, _)| *score)
        .map(|(_, index)| index)
}

fn pack_score(category: PackCategory, size: PackSize) -> u8 {
    let category = match category {
        PackCategory::Buffoon => 100,
        PackCategory::Celestial => 90,
        PackCategory::Arcana => 80,
        PackCategory::Standard => 60,
        PackCategory::Spectral => 50,
    };
    category
        + match size {
            PackSize::Mega => 3,
            PackSize::Jumbo => 2,
            PackSize::Normal => 1,
        }
}

fn best_consumable(game: &Game, floor: usize) -> Option<usize> {
    if game.consumables.len() >= game.consumable_slots() {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .consumables
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let usable = matches!(offer.item, Consumable::Planet(_));
            let cost = offer.effective_cost(discount);
            (usable && affordable(cost, game.money, floor)).then_some((offer.cost, index))
        })
        .max_by_key(|(cost, _)| *cost)
        .map(|(_, index)| index)
}

fn best_joker(game: &Game, floor: usize) -> Option<usize> {
    if game.jokers.len() >= game.joker_slots() {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .jokers
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            affordable(cost, game.money, floor).then_some((joker_score(&offer.item), index))
        })
        .max_by_key(|(score, _)| *score)
        .map(|(_, index)| index)
}

fn joker_score(joker: &Jokers) -> i32 {
    let key = match joker.id() {
        "j_blueprint" | "j_brainstorm" | "j_baron" | "j_mime" | "j_hologram"
        | "j_campfire" | "j_obelisk" | "j_constellation" | "j_flash" | "j_supernova"
        | "j_hit_the_road" | "j_loyalty_card" | "j_lucky_cat" | "j_glass" | "j_steel_joker"
        | "j_ancient" | "j_idol" | "j_triboulet" | "j_yorick" | "j_stencil" => 200,
        "j_egg" | "j_rocket" | "j_to_the_moon" | "j_golden" | "j_business" | "j_bull"
        | "j_bootstraps" | "j_ceremonial" | "j_green_joker" | "j_ride_the_bus"
        | "j_spare_trousers" | "j_fortune_teller" | "j_midas_mask" | "j_trading" => 160,
        "j_stuntman" | "j_abstract" | "j_scary_face" | "j_gros_michel" | "j_odd_todd"
        | "j_even_steven" | "j_scholar" | "j_half" | "j_banner" | "j_mystic_summit"
        | "j_fibonacci" => 120,
        _ => 60,
    };
    let rarity = match joker.rarity() {
        Rarity::Legendary => 4,
        Rarity::Rare => 3,
        Rarity::Uncommon => 2,
        Rarity::Common => 1,
    };
    key + rarity * 20 + joker.cost() as i32
}

/// Choose a card from the open booster.
pub(super) fn pack_action(game: &Game) -> Option<MacroAction> {
    let open = game.open_pack.as_ref()?;
    let joker_slot = game.jokers.len() < game.joker_slots();
    let consumable_slot = game.consumables.len() < game.consumable_slots();
    let mut best: Option<(i32, usize)> = None;
    for (index, content) in open.contents.iter().enumerate() {
        let score = match content {
            PackContent::Joker(joker) if joker_slot => 1000 + joker_score(joker),
            PackContent::Planet(_) if consumable_slot => 800,
            PackContent::Tarot(tarot) if consumable_slot && !tarot.requires_targets() => 600,
            PackContent::Spectral(spectral) if consumable_slot && !spectral.requires_targets() => {
                500
            }
            PackContent::PlayingCard(_) => 300,
            _ => 0,
        };
        match best {
            Some((best_score, _)) if score <= best_score => {}
            _ => best = Some((score, index)),
        }
    }
    match best {
        Some((score, index)) if score > 0 => Some(MacroAction::PickPackCard {
            index,
            targets: Vec::new(),
        }),
        _ => Some(MacroAction::SkipPack),
    }
}
