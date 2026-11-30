//! Minimal run policy used by the CLI and the simulator.

use balatro_rs::{game::Game, stage::Stage};

use super::MacroAction;

/// Money the minimal policy tries to keep before buying a Joker.
pub const INTEREST_FLOOR: usize = 5;

/// Buy the cheapest affordable Joker while preserving the interest floor.
///
/// Only Jokers are considered: packs, vouchers, consumables, and rerolls are
/// ignored until a fuller macro policy exists. Free Jokers are always taken.
pub fn shop_action(game: &Game) -> Option<MacroAction> {
    shop_action_with_floor(game, INTEREST_FLOOR)
}

pub(super) fn shop_action_with_floor(game: &Game, interest_floor: usize) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    if game.jokers.len() >= game.joker_slots() {
        return None;
    }

    let discount = game.vouchers.discount_pct();
    let mut best: Option<(usize, usize)> = None;
    for (index, offer) in game.shop.jokers.iter().enumerate() {
        let cost = offer.effective_cost(discount);
        if cost > game.money {
            continue;
        }
        if cost != 0 && game.money - cost < interest_floor {
            continue;
        }
        match best {
            Some((best_cost, _)) if cost >= best_cost => {}
            _ => best = Some((cost, index)),
        }
    }
    best.map(|(_, index)| MacroAction::BuyJoker(index))
}
