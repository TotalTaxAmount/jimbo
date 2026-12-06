//! Joker scoring, selling, and state scaling decisions.

use super::*;

#[test]
fn gros_michel_is_prioritized_until_cavendish_unlocks() {
    let gros = Jokers::GrosMichel(balatro_rs::joker::GrosMichel::default());
    let mut game = Game::default();
    let locked = joker_score(&game, &gros);
    game.gros_michel_extinct = true;
    let unlocked = joker_score(&game, &gros);
    assert!(
        locked > unlocked,
        "Gros Michel should be worth more while Cavendish is still locked \
         ({locked} vs {unlocked})"
    );
}

#[test]
fn dna_and_trading_card_are_not_top_tier() {
    let dna = Jokers::Dna(Dna::default());
    let trading = Jokers::TradingCard(TradingCard::default());
    let baseline = Jokers::TheJoker(TheJoker::default());
    let game = Game::default();

    assert!(joker_score(&game, &dna) < joker_score(&game, &baseline));
    assert!(joker_score(&game, &trading) < joker_score(&game, &baseline));
    assert!(joker_score(&game, &dna) < MIN_JOKER_SCORE);
    assert!(joker_score(&game, &trading) < MIN_JOKER_SCORE);

    let mut game = shop_game(20);
    game.shop.jokers.push(ShopOffer::with_cost(dna, 8, false));
    assert_eq!(best_joker(&game, INTEREST_FLOOR), None);
}

#[test]
fn sells_the_worst_joker_for_a_clearly_better_shop_joker() {
    let mut game = shop_game(40);
    full_jokers(&mut game, Jokers::TheJoker(TheJoker::default()));
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::GrosMichel(GrosMichel::default()),
        10,
        false,
    ));

    // The lineup is full of identical Jokers, so any of them is the worst;
    // the exact index is an arbitrary tie-break.
    let action = shop_action(&game).expect("sell a weak joker");
    let MacroAction::SellJoker(sold) = action.clone() else {
        panic!("expected to sell a weak joker, got {action:?}");
    };
    assert!(sold < game.joker_slots());
    assert!(matches!(game.jokers[sold], Jokers::TheJoker(_)));
    action.execute_sim(&mut game).expect("sell weak joker");
    assert_eq!(game.jokers.len(), game.joker_slots() - 1);

    // The next shop step fills the freed slot with the upgrade.
    assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(0)));
}

#[test]
fn does_not_sell_a_strong_joker_for_a_marginal_upgrade() {
    let mut game = shop_game(8);
    full_jokers(&mut game, Jokers::Blueprint(Blueprint::default()));
    // Baron is a top-tier Joker too, but not an unmistakable upgrade over
    // a full Blueprint lineup.
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::Baron(Baron::default()),
        8,
        false,
    ));

    assert!(
        !matches!(shop_action(&game), Some(MacroAction::SellJoker(_))),
        "a strong lineup must not be churned for a marginal Joker"
    );
}

#[test]
fn sells_an_unusable_joker_to_free_a_slot() {
    let mut game = shop_game(10);
    game.jokers = vec![Jokers::Dna(Dna::default())];
    assert!(joker_score(&game, &game.jokers[0]) < MIN_JOKER_SCORE);

    assert_eq!(shop_action(&game), Some(MacroAction::SellJoker(0)));
    MacroAction::SellJoker(0)
        .execute_sim(&mut game)
        .expect("sell unusable joker");
    assert!(game.jokers.is_empty());
}

#[test]
fn spent_ice_cream_is_sold_before_a_healthy_mult_joker() {
    let mut game = shop_game(40);
    game.jokers = vec![
        ice_cream(1.0),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::AbstractJoker(AbstractJoker::default()),
        Jokers::AbstractJoker(AbstractJoker::default()),
        Jokers::AbstractJoker(AbstractJoker::default()),
    ];

    // The nearly dead Ice Cream is the worst Joker, below every healthy
    // +Mult source, so an upgrade must sell it rather than a real Joker.
    assert!(joker_score(&game, &game.jokers[0]) < 60);
    assert!(joker_score(&game, &game.jokers[0]) < joker_score(&game, &game.jokers[1]));

    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::GrosMichel(GrosMichel::default()),
        10,
        false,
    ));
    assert_eq!(shop_action(&game), Some(MacroAction::SellJoker(0)));

    MacroAction::SellJoker(0)
        .execute_sim(&mut game)
        .expect("sell the spent Ice Cream");
    assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(0)));
    assert!(matches!(game.jokers[0], Jokers::GrosMichel(_)));
}

#[test]
fn uninitialized_shop_decayers_are_not_penalized() {
    // Shop offers have counter == 0 until purchase; they must look fresh,
    // not like a spent decaying Joker.
    assert_eq!(joker_state_adj(&ice_cream(0.0)), 0);
    assert_eq!(joker_state_adj(&ice_cream(100.0)), 0);
    assert_eq!(joker_state_adj(&ice_cream(80.0)), 0);
    assert!(joker_state_adj(&ice_cream(50.0)) < 0);
    assert!(joker_state_adj(&ice_cream(30.0)) <= -80);

    let fresh_popcorn = Jokers::Popcorn(Popcorn::default());
    assert_eq!(joker_state_adj(&fresh_popcorn), 0);
    let spent_popcorn = joker_with_state(Jokers::Popcorn(Popcorn::default()), 4.0, 4.0);
    assert!(joker_state_adj(&spent_popcorn) <= -80);

    // A valid fresh Ice Cream must still be buyable.
    let mut game = shop_game(20);
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::IceCream(IceCream::default()),
        5,
        false,
    ));
    assert_eq!(best_joker(&game, INTEREST_FLOOR), Some(0));
}

#[test]
fn scaling_joker_state_is_rewarded() {
    let green = joker_with_state(Jokers::GreenJoker(GreenJoker::default()), 10.0, 1.0);
    let trousers = joker_with_state(Jokers::SpareTrousers(SpareTrousers::default()), 12.0, 2.0);
    // Green Joker's Mult is in `counter`; the old stub read `aux` (1.0).
    assert_eq!(joker_state_adj(&green), 30);
    assert_eq!(joker_state_adj(&trousers), 36);

    let game = test_game();
    let scaled = joker_with_state(Jokers::Hologram(Hologram::default()), 5.0, 0.25);
    let fresh = Jokers::Hologram(Hologram::default());
    assert!(joker_score(&game, &scaled) > joker_score(&game, &fresh) + 250);

    // Ride the Bus keeps its streak outside JokerState; the game-level
    // getter feeds the same protection.
    let mut bus_game = test_game();
    let bus = Jokers::RideTheBus(balatro_rs::joker::RideTheBus::default());
    let base = joker_score(&bus_game, &bus);
    bus_game.set_consecutive_hands_without_face_card(10);
    assert_eq!(joker_score(&bus_game, &bus), base + 30);

    // A full lineup must not sell the scaled Hologram for a fresh one.
    let mut lineup = shop_game(40);
    full_jokers(&mut lineup, Jokers::TheJoker(TheJoker::default()));
    lineup.jokers[0] = scaled;
    lineup.shop.jokers.push(ShopOffer::with_cost(
        Jokers::Hologram(Hologram::default()),
        8,
        false,
    ));
    assert_ne!(shop_action(&lineup), Some(MacroAction::SellJoker(0)));
}

#[test]
fn negative_jokers_are_not_sold_for_a_marginal_replacement() {
    let mut game = shop_game(40);
    let mut negative = Jokers::TheJoker(TheJoker::default());
    negative.set_edition(Edition::Negative);
    game.jokers = vec![
        negative,
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
        Jokers::GrosMichel(GrosMichel::default()),
    ];
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::GrosMichel(GrosMichel::default()),
        10,
        false,
    ));

    assert!(
        !matches!(shop_action(&game), Some(MacroAction::SellJoker(0))),
        "a Negative Joker must not be sold for a marginal replacement"
    );
}

#[test]
fn riff_raff_requires_slots_after_it_is_bought() {
    let riff = Jokers::RiffRaff(RiffRaff::default());
    let empty = shop_game(20);
    let full = {
        let mut game = shop_game(20);
        full_jokers(&mut game, Jokers::TheJoker(TheJoker::default()));
        game
    };

    assert!(joker_purchase_gain(&empty, &riff) > 0);
    assert_eq!(
        joker_purchase_gain(&full, &riff),
        0,
        "Riff Raff has no room to generate Jokers in a full lineup"
    );
}

#[test]
fn riff_raff_is_not_bought_or_sold_for_when_lineup_is_full() {
    let mut game = shop_game(40);
    full_jokers(&mut game, Jokers::TheJoker(TheJoker::default()));
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::RiffRaff(RiffRaff::default()),
        4,
        false,
    ));

    assert_eq!(best_joker(&game, INTEREST_FLOOR), None);
    assert_eq!(joker_upgrade_sell(&game, INTEREST_FLOOR), None);
}

#[test]
fn opening_zero_output_engine_only_caps_verified_stalled_engines() {
    use crate::policy::jokers::opening_zero_output_engine_with;
    use crate::policy::shop::T61_OPENING_ROLES;
    use balatro_types::Ante;

    let mut game = Game::default();
    game.ante_current = Ante::One;

    let runner = Jokers::from_id("j_runner").expect("runner");
    let zero_runner = joker_with_state(runner.clone(), 0.0, 0.0);
    let positive_runner = joker_with_state(runner, 5.0, 0.0);
    assert!(opening_zero_output_engine_with(&game, &zero_runner, true));
    assert!(!opening_zero_output_engine_with(
        &game,
        &positive_runner,
        true
    ));
    assert!(!opening_zero_output_engine_with(&game, &zero_runner, false));

    let green = joker_with_state(
        Jokers::from_id("j_green_joker").expect("green joker"),
        0.0,
        0.0,
    );
    assert!(opening_zero_output_engine_with(&game, &green, true));

    let bus = Jokers::from_id("j_ride_the_bus").expect("ride the bus");
    game.set_consecutive_hands_without_face_card(0);
    assert!(opening_zero_output_engine_with(&game, &bus, true));
    game.set_consecutive_hands_without_face_card(1);
    assert!(!opening_zero_output_engine_with(&game, &bus, true));

    let fortune = Jokers::from_id("j_fortune_teller").expect("fortune teller");
    game.tarots_used = 0;
    assert!(opening_zero_output_engine_with(&game, &fortune, true));
    game.tarots_used = 1;
    assert!(!opening_zero_output_engine_with(&game, &fortune, true));

    // Late antes are outside the narrow C window.
    game.ante_current = Ante::Three;
    assert!(!opening_zero_output_engine_with(&game, &zero_runner, true));

    // Unverified or fresh-effect Jokers are not capped.
    for id in ["j_popcorn", "j_ramen", "j_supernova", "j_golden"] {
        let joker = Jokers::from_id(id).expect(id);
        assert!(
            !opening_zero_output_engine_with(&game, &joker, true),
            "{id}"
        );
    }

    // Once C is enabled, a stalled engine loses its positive role credit,
    // while an edition bonus still applies independently.
    if T61_OPENING_ROLES {
        assert!(joker_score(&game, &zero_runner) < joker_score(&game, &positive_runner));
        let mut foil = zero_runner.clone();
        foil.set_edition(Edition::Foil);
        assert!(joker_score(&game, &foil) > joker_score(&game, &zero_runner));
    }
}
