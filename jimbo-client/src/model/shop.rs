//! Shop, voucher, and shop-offer import helpers.

use std::collections::HashMap;

use balatro_rs::{
    game::Game,
    shop::{CardOffer, ConsumableOffer, JokerOffer, VoucherOffer},
    voucher::{Voucher, Vouchers},
};
use log::warn;
use strum::IntoEnumIterator;

use super::cards::{parse_consumable, parse_playing_card};
use super::gamestate::{CardInfo, GameState};
use super::jokers::parse_joker;
use super::packs::{import_open_pack, import_pack_offer};

pub(super) fn parse_vouchers(used: &HashMap<String, String>) -> Vouchers {
    let mut owned = Vec::new();
    for key in used.keys() {
        let voucher =
            Voucher::from_id(key).or_else(|| Voucher::iter().find(|voucher| voucher.name() == key));
        match voucher {
            Some(voucher) => {
                if !owned.contains(&voucher) {
                    owned.push(voucher);
                }
            }
            None => warn!("unknown voucher key {key}"),
        }
    }
    Vouchers::from_owned(owned)
}

/// Import the live shop shelves into `Game.shop`.
///
/// The client's card order is preserved, and each offer keeps the reported
/// buy price. A reported buy price of zero is treated as a free/couponed
/// offer (Coupon tag and similar); the model cannot distinguish a missing
/// price from a zero price, so zero always means free.
pub(super) fn import_shop(game: &mut Game, obs: &GameState) {
    // The client addresses jokers, consumables, and playing cards through one
    // mixed `shop.cards` order, so every imported card offer keeps its index
    // in that order. Vouchers and packs have their own areas and indices.
    // Simulated offers keep `client_index == None`; the live wrappers require
    // an offer imported from a live shop.
    for (index, info) in obs.shop.cards.iter().enumerate() {
        import_shop_card(game, info, index);
    }
    for (index, info) in obs.vouchers.cards.iter().enumerate() {
        import_voucher_offer(game, info, index);
    }
    for (index, info) in obs.packs.cards.iter().enumerate() {
        import_pack_offer(game, info, index);
    }
    import_open_pack(game, obs);
}

fn import_shop_card(game: &mut Game, info: &CardInfo, client_index: usize) {
    let cost = info.cost.buy.max(0) as usize;
    let free = cost == 0;
    // The client classifies the card via `ability.set`; fall back to the key
    // prefix for older payloads that omit it.
    let kind = if info.set.is_empty() {
        if info.key.starts_with("j_") {
            "JOKER"
        } else if info.key.starts_with('c') {
            "CONSUMABLE"
        } else {
            "DEFAULT"
        }
    } else {
        info.set.as_str()
    };

    match kind {
        "JOKER" => match parse_joker(info) {
            Some(joker) => game
                .shop
                .jokers
                .push(JokerOffer::with_cost(joker, cost, free).at_client_index(client_index)),
            None => warn!("skipping unknown shop joker {}", info.key),
        },
        "CONSUMABLE" | "TAROT" | "PLANET" | "SPECTRAL" => match parse_consumable(info) {
            Some(consumable) => game.shop.consumables.push(
                ConsumableOffer::with_cost(consumable, cost, free).at_client_index(client_index),
            ),
            None => warn!("skipping unknown shop consumable {}", info.key),
        },
        "DEFAULT" | "ENHANCED" => match parse_playing_card(info) {
            Some(card) => game
                .shop
                .cards
                .push(CardOffer::with_cost(card, cost, free).at_client_index(client_index)),
            None => warn!("skipping unparseable shop playing card {}", info.key),
        },
        other => warn!("unknown shop card set {other} for key {}", info.key),
    }
}

fn import_voucher_offer(game: &mut Game, info: &CardInfo, client_index: usize) {
    let voucher = Voucher::from_id(&info.key)
        .or_else(|| Voucher::iter().find(|voucher| voucher.name() == info.label));
    let Some(voucher) = voucher else {
        warn!("unknown shop voucher key {}", info.key);
        return;
    };
    let cost = info.cost.buy.max(0) as usize;
    let free = cost == 0;
    // A shop should never re-offer a redeemed voucher, but the client is
    // authoritative: keep the offer and flag it rather than inventing one.
    let owned = game.vouchers.has(voucher);
    game.shop
        .vouchers
        .push(VoucherOffer::with_owned(voucher, cost, free, owned).at_client_index(client_index));
}
