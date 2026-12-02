//! Shop, voucher, offer, and shop-index parsing.

use super::*;

#[test]
fn imports_shop_offers_in_order_with_costs_and_modifiers() {
    let mut state = sample_state();
    state["state"] = json!("SHOP");
    let mut joker = shop_card(50, "j_joker", "JOKER", "Joker", 5);
    joker["modifier"] = json!({
        "edition": "NEGATIVE",
        "eternal": true,
        "perishable": 2,
        "rental": true
    });
    joker["state"] = json!({ "ability": { "extra": 1 } });
    state["shop"]["cards"] = json!([
        joker,
        shop_card(51, "c_mercury", "PLANET", "Mercury", 3),
        shop_card(52, "c_fool", "TAROT", "The Fool", 0),
        shop_card(53, "S_A", "DEFAULT", "Ace of Spades", 1),
        // An unaffordable offer is still imported; the caller decides.
        shop_card(54, "j_blueprint", "JOKER", "Blueprint", 999),
    ]);

    let game = parse_gamestate(state).expect("shop state should parse");

    let jokers: Vec<&str> = game
        .shop
        .jokers
        .iter()
        .map(|offer| offer.item.id())
        .collect();
    assert_eq!(jokers, vec!["j_joker", "j_blueprint"]);
    // The client addresses all shop cards through one mixed order; the
    // imported offers keep their index in `shop.cards`.
    let joker_indices: Vec<Option<usize>> = game
        .shop
        .jokers
        .iter()
        .map(|offer| offer.client_index())
        .collect();
    assert_eq!(joker_indices, vec![Some(0), Some(4)]);
    let offer = &game.shop.jokers[0];
    assert_eq!(offer.item.id(), "j_joker");
    assert_eq!(offer.cost, 5);
    assert!(!offer.free);
    assert_eq!(offer.item.edition(), Edition::Negative);
    let stickers = offer.item.stickers();
    assert!(stickers.eternal);
    assert!(stickers.perishable);
    assert!(stickers.rental);
    assert_eq!(game.shop.jokers[1].cost, 999);
    assert!(!game.shop.jokers[1].free);

    // Shop consumable order is preserved exactly.
    let consumables: Vec<&str> = game
        .shop
        .consumables
        .iter()
        .map(|offer| offer.item.name())
        .collect();
    assert_eq!(consumables, vec!["Mercury", "The Fool"]);
    let consumable_indices: Vec<Option<usize>> = game
        .shop
        .consumables
        .iter()
        .map(|offer| offer.client_index())
        .collect();
    assert_eq!(consumable_indices, vec![Some(1), Some(2)]);
    assert_eq!(game.shop.consumables[0].cost, 3);
    // A zero buy price is the client's signal for a free offer.
    assert_eq!(game.shop.consumables[1].cost, 0);
    assert!(game.shop.consumables[1].free);

    assert_eq!(game.shop.cards.len(), 1);
    assert_eq!(game.shop.cards[0].client_index(), Some(3));
    assert_eq!(game.shop.cards[0].item.value, Value::Ace);
    assert_eq!(game.shop.cards[0].item.suit, Suit::Spade);
    assert_eq!(game.shop.cards[0].cost, 1);
    assert!(!game.shop.cards[0].free);
}

#[test]
fn live_import_does_not_apply_or_consume_pending_shop_tags() {
    let mut state = sample_state();
    state["state"] = json!("SHOP");
    state["tags"] = json!([
        { "name": "Coupon Tag" },
        { "name": "Standard Tag" },
        { "name": "D6 Tag" }
    ]);
    state["round"]["reroll_cost"] = json!(5);
    state["shop"]["cards"] = json!([
        shop_card(90, "j_joker", "JOKER", "Joker", 5),
        shop_card(91, "c_fool", "TAROT", "The Fool", 5),
    ]);
    state["packs"]["cards"] = json!([shop_card(
        92,
        "p_standard_mega_1",
        "BOOSTER",
        "Mega Standard Pack",
        8
    )]);

    let game = parse_gamestate(state).expect("tagged shop state should parse");

    // Banked tags are imported for the next cash-out, but the client
    // already applied them: live import must keep its offers exactly as
    // reported and leave every pending field untouched.
    assert_eq!(
        game.tags,
        vec![
            TagInstance::new(Tag::Coupon),
            TagInstance::new(Tag::Standard),
            TagInstance::new(Tag::D6),
        ]
    );
    assert!(!game.next_shop_coupon);
    assert!(game.next_shop_free_packs.is_empty());
    assert!(!game.next_shop_free_rerolls);
    assert_eq!(game.reroll_cost, 5);

    assert_eq!(game.shop.jokers.len(), 1);
    assert_eq!(game.shop.jokers[0].cost, 5);
    assert!(!game.shop.jokers[0].free);
    assert_eq!(game.shop.consumables.len(), 1);
    assert_eq!(game.shop.consumables[0].cost, 5);
    assert!(!game.shop.consumables[0].free);
    assert_eq!(game.shop.packs.len(), 1);
    assert_eq!(game.shop.packs[0].cost, 8);
    assert!(!game.shop.packs[0].free);
}

#[test]
fn imports_multiple_voucher_offers_with_owned_state() {
    let mut state = sample_state();
    state["state"] = json!("SHOP");
    state["used_vouchers"] = json!({ "v_overstock_norm": "Overstock" });
    state["vouchers"]["cards"] = json!([
        shop_card(60, "v_overstock_norm", "VOUCHER", "Overstock", 10),
        shop_card(61, "v_grabber", "VOUCHER", "Grabber", 10),
    ]);

    let game = parse_gamestate(state).expect("voucher shop state should parse");

    let offers: Vec<(Voucher, usize, bool, bool)> = game
        .shop
        .vouchers
        .iter()
        .map(|offer| (offer.item, offer.cost, offer.free, offer.owned))
        .collect();
    assert_eq!(
        offers,
        vec![
            (Voucher::Overstock, 10, false, true),
            (Voucher::Grabber, 10, false, false),
        ]
    );
    let indices: Vec<Option<usize>> = game
        .shop
        .vouchers
        .iter()
        .map(|offer| offer.client_index())
        .collect();
    assert_eq!(indices, vec![Some(0), Some(1)]);
    assert!(game.vouchers.has(Voucher::Overstock));
}

#[test]
fn skips_unknown_shop_items_without_inventing_them() {
    let mut state = sample_state();
    state["state"] = json!("SHOP");
    state["shop"]["cards"] = json!([
        shop_card(80, "j_not_a_joker", "JOKER", "Mystery Joker", 4),
        shop_card(81, "c_not_a_consumable", "TAROT", "Mystery Tarot", 3),
        shop_card(82, "X_9", "DEFAULT", "Mystery Card", 1),
    ]);
    state["vouchers"]["cards"] =
        json!([shop_card(83, "v_not_a_voucher", "VOUCHER", "Mystery", 10)]);
    state["packs"]["cards"] = json!([shop_card(
        84,
        "p_unknown_normal_1",
        "BOOSTER",
        "Mystery Pack",
        4
    )]);

    let game = parse_gamestate(state).expect("unknown shop items should not fail parsing");
    assert!(game.shop.jokers.is_empty());
    assert!(game.shop.consumables.is_empty());
    assert!(game.shop.cards.is_empty());
    assert!(game.shop.vouchers.is_empty());
    assert!(game.shop.packs.is_empty());
}
