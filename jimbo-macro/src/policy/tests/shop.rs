//! Shop purchases, rerolls, and shop action ordering.

use crate::policy::shop::{reroll_ev_worthwhile, reroll_expected_gain};

use super::*;

#[test]
fn coverage_bands_set_the_reserve() {
    assert_eq!(coverage_floor_for(0.5, 25), 0);
    assert_eq!(coverage_floor_for(0.9, 25), 5);
    assert_eq!(coverage_floor_for(1.3, 25), 10);
    assert_eq!(coverage_floor_for(2.5, 25), 25);
    assert_eq!(coverage_floor_for(f64::NAN, 25), INTEREST_FLOOR);
    assert!(coverage_pressure_for(0.9));
    assert!(!coverage_pressure_for(1.3));
}

#[test]
fn interest_target_accounts_for_cap_vouchers() {
    let mut game = shop_game(0);
    assert_eq!(interest_target(&game), 25);

    game.vouchers = Vouchers::from_owned(vec![Voucher::SeedMoney]);
    assert_eq!(interest_target(&game), 50);

    game.vouchers = Vouchers::from_owned(vec![Voucher::MoneyTree]);
    assert_eq!(interest_target(&game), 75);

    game.vouchers = Vouchers::from_owned(vec![Voucher::SeedMoney, Voucher::MoneyTree]);
    assert_eq!(interest_target(&game), 100);

    game.config.interest_rate = 0.0;
    assert_eq!(interest_target(&game), 0);
}

#[test]
fn blank_is_buyable_while_antimatter_is_top_tier() {
    let game = shop_game(20);
    assert!(voucher_score(&game, Voucher::Blank) >= 60);
    assert!(voucher_score(&game, Voucher::Blank) >= voucher_score(&game, Voucher::ClearanceSale));
    assert!(voucher_score(&game, Voucher::Antimatter) > voucher_score(&game, Voucher::Overstock));

    // Once Antimatter is owned, Blank is a dead offer again.
    let mut redeemed = shop_game(20);
    redeemed.vouchers = Vouchers::from_owned(vec![Voucher::Blank, Voucher::Antimatter]);
    assert_eq!(voucher_score(&redeemed, Voucher::Blank), 0);
}

#[test]
fn blank_is_bought_but_does_not_outrank_a_joker() {
    let mut game = shop_game(20);
    game.shop
        .vouchers
        .push(ShopOffer::with_cost(Voucher::Blank, 10, false));
    assert_eq!(best_voucher(&game, INTEREST_FLOOR), Some(0));
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::GrosMichel(GrosMichel::default()),
        10,
        false,
    ));

    // A real Joker purchase is still checked first in `shop_action`.
    assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(0)));
}

#[test]
fn rerolls_a_weak_shop_with_surplus_cash() {
    let mut game = shop_game(30);
    full_jokers(&mut game, Jokers::Blueprint(Blueprint::default()));

    // The full Blueprint lineup has no scoring target, so the policy rerolls
    // instead of buying or leaving.
    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
}

#[test]
fn does_not_reroll_below_the_interest_reserve() {
    let mut game = shop_game(8);
    game.jokers = vec![
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::TheJoker(TheJoker::default()),
    ];

    // $5 reroll from $8 leaves $3, below the $5 fragile reserve.
    assert_eq!(shop_action(&game), None);

    // Teacher 5's strong coverage target is the full $25 interest reserve.
    // Both $8 and $10 are below it, so neither reroll is affordable.
    game.money = 10;
    assert_eq!(shop_action(&game), None);

    // With a real surplus above the reserve, the same lineup is worth
    // rerolling: $35 - $5 = $30, above the $25 floor plus the $5 surplus.
    game.money = 35;
    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
}

#[test]
fn reroll_search_is_bounded_per_shop() {
    let mut game = shop_game(100);
    game.jokers = vec![
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::TheJoker(TheJoker::default()),
    ];

    // Teacher 3 bounds the paid search: the first two rerolls are allowed...
    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
    game.rerolls_this_shop = 1;
    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));

    // ...and the normal-search cap then stops the bleeding.
    game.rerolls_this_shop = 2;
    assert_eq!(shop_action(&game), None);
}

#[test]
fn free_rerolls_do_not_touch_the_reserve() {
    let mut game = shop_game(1);
    game.free_rerolls = 1;
    full_jokers(&mut game, Jokers::Blueprint(Blueprint::default()));

    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
}

#[test]
fn spends_held_planets_then_buys_and_uses_a_targetless_tarot() {
    let mut game = shop_game(20);
    // A full inventory of unplayed exotic Planets is junk while a valuable
    // targetless Tarot is on the shelf. (Common unplayed Planets are
    // planned pivots and would be used instead.)
    game.consumables = vec![
        Consumable::Planet(Planets::Neptune),
        Consumable::Planet(Planets::Eris),
    ];
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Hermit),
        3,
        false,
    ));

    // Step 1: spend the held Planets first, strongest use first, so their
    // slots are free before shopping.
    assert_eq!(
        shop_action(&game),
        Some(MacroAction::UseConsumable {
            index: 1,
            targets: Vec::new(),
        })
    );
    MacroAction::UseConsumable {
        index: 1,
        targets: Vec::new(),
    }
    .execute_sim(&mut game)
    .expect("spend Eris");
    assert_eq!(
        shop_action(&game),
        Some(MacroAction::UseConsumable {
            index: 0,
            targets: Vec::new(),
        })
    );
    MacroAction::UseConsumable {
        index: 0,
        targets: Vec::new(),
    }
    .execute_sim(&mut game)
    .expect("spend Neptune");
    assert!(game.consumables.is_empty());

    // Step 2: a slot is free, so buy The Hermit.
    assert_eq!(shop_action(&game), Some(MacroAction::BuyConsumable(0)));
    MacroAction::BuyConsumable(0)
        .execute_sim(&mut game)
        .expect("buy The Hermit");

    // Step 3: spend it immediately before shopping.
    let action = shop_action(&game).expect("use The Hermit");
    assert_eq!(
        action,
        MacroAction::UseConsumable {
            index: 0,
            targets: Vec::new(),
        }
    );
    action.execute_sim(&mut game).expect("use The Hermit");
    assert!(game.money > 18, "The Hermit should increase cash");
}

#[test]
fn hologram_buys_shop_playing_cards() {
    let mut game = shop_game(20);
    game.jokers.push(joker_with_state(
        Jokers::Hologram(Hologram::default()),
        1.0,
        0.25,
    ));
    game.register_jokers();
    game.shop.cards.push(ShopOffer::with_cost(
        Card::new(Value::Ace, Suit::Spade),
        4,
        false,
    ));
    let deck_before = game.deck.cards().len();

    assert_eq!(shop_action(&game), Some(MacroAction::BuyPlayingCard(0)));
    MacroAction::BuyPlayingCard(0)
        .execute_sim(&mut game)
        .expect("buy a playing card for Hologram");
    assert_eq!(game.deck.cards().len(), deck_before + 1);
    assert!(game.jokers[0].state().counter > 1.0);

    // Without Hologram the card is not a policy purchase.
    let mut without = shop_game(20);
    without.shop.cards.push(ShopOffer::with_cost(
        Card::new(Value::Ace, Suit::Spade),
        4,
        false,
    ));
    assert!(!matches!(
        shop_action(&without),
        Some(MacroAction::BuyPlayingCard(_))
    ));
}

#[test]
fn known_neutral_joker_is_not_bought_for_its_tier() {
    let mut game = shop_game(20);
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::Throwback(Throwback::default()),
        4,
        false,
    ));
    assert!(
        !matches!(shop_action(&game), Some(MacroAction::BuyJoker(_))),
        "Throwback with zero skips is known to be neutral"
    );
}

#[test]
fn floor_allows_spending_last_dollar_when_zero() {
    assert!(affordable(5, 5, 0));
    assert!(!affordable(5, 5, 1));
    assert!(!affordable(6, 5, 0));
    assert!(affordable(0, 0, 5));
}

#[test]
fn reroll_ev_gate_allows_free_rerolls_and_pressure() {
    let mut game = shop_game(0);
    game.free_rerolls = 1;
    full_jokers(&mut game, Jokers::TheJoker(TheJoker::default()));
    assert!(reroll_ev_worthwhile(&game, INTEREST_FLOOR, false));

    game.free_rerolls = 0;
    game.money = 30;
    assert!(reroll_ev_worthwhile(&game, INTEREST_FLOOR, true));
}

#[test]
fn reroll_ev_gate_respects_the_reserve() {
    let mut game = shop_game(6);
    game.reroll_cost = 5;
    full_jokers(&mut game, Jokers::TheJoker(TheJoker::default()));

    // Paying the reroll would leave $1, below the $5 floor, so every offer
    // is unaffordable and the gate must refuse the gamble.
    assert_eq!(reroll_expected_gain(&game, INTEREST_FLOOR), Some(0.0));
    assert!(!reroll_ev_worthwhile(&game, INTEREST_FLOOR, false));
}

#[test]
fn reroll_ev_gate_falls_back_open_when_ev_is_unavailable() {
    let mut game = test_game();
    full_jokers(&mut game, Jokers::TheJoker(TheJoker::default()));

    assert_eq!(reroll_expected_gain(&game, 0), None);
    assert!(reroll_ev_worthwhile(&game, 0, false));
}

#[test]
fn reroll_ev_uses_public_pool_only() {
    let mut left = shop_game(30);
    full_jokers(&mut left, Jokers::TheJoker(TheJoker::default()));
    let baseline = reroll_expected_gain(&left, INTEREST_FLOOR).expect("shop EV");

    // Hidden unopened-pack contents differ, but every public input is the
    // same. The next-shelf estimate must not peek.
    let mut right = left.clone();
    right.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Celestial,
            vec![PackContent::Joker(Jokers::Blueprint(Blueprint::default()))],
        ),
        4,
        false,
    ));
    assert_eq!(reroll_expected_gain(&right, INTEREST_FLOOR), Some(baseline));

    // The current shelf is also irrelevant to the next shelf's distribution.
    let mut visible_change = left.clone();
    visible_change.shop.jokers.push(ShopOffer::with_cost(
        Jokers::Blueprint(Blueprint::default()),
        4,
        false,
    ));
    assert_eq!(
        reroll_expected_gain(&visible_change, INTEREST_FLOOR),
        Some(baseline)
    );
}

#[test]
fn reroll_ev_gate_keeps_the_per_shop_limit() {
    let mut game = shop_game(100);
    full_jokers(&mut game, Jokers::Blueprint(Blueprint::default()));
    // Blueprint with no copy target is the fragile band, whose urgent cap is
    // five rerolls. At the cap, even a permissive EV estimate must stop.
    game.rerolls_this_shop = 5;

    assert_eq!(shop_action(&game), None);
}

#[test]
fn pressure_buys_a_pack_before_a_utility_voucher() {
    let mut game = shop_game(10);
    game.config.plays = 1;
    game.config.discards = 0;
    game.shop
        .vouchers
        .push(ShopOffer::with_cost(Voucher::Wasteful, 10, false));
    game.shop.packs.push(ShopOffer::with_cost(
        pack(PackCategory::Buffoon, Vec::new()),
        4,
        false,
    ));

    assert_eq!(shop_action(&game), Some(MacroAction::BuyPack(0)));
}
