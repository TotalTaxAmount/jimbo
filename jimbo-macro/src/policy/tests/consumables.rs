//! Planet, Tarot, and Spectral consumable decisions.

use super::*;

#[test]
fn planet_choice_prefers_played_hands_over_unplayed_ones() {
    let mut game = shop_game(20);
    game.planetarium.level_up(HandRank::OnePair);
    game.planetarium.play(HandRank::OnePair);

    assert!(
        planet_score(&game, Planets::Mercury) > planet_score(&game, Planets::Jupiter),
        "a played/levelled pair should beat an unplayed flush"
    );

    // The shop must use the planet score, not the most expensive offer.
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Planet(Planets::Jupiter),
        8,
        false,
    ));
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Planet(Planets::Mercury),
        3,
        false,
    ));
    assert_eq!(
        best_direct_consumable(&game, INTEREST_FLOOR).map(|(index, _)| index),
        Some(1)
    );
}

#[test]
fn uses_a_played_planet_and_still_spends_an_unplayed_one() {
    let mut game = shop_game(10);
    game.consumables = vec![
        Consumable::Planet(Planets::Neptune),
        Consumable::Planet(Planets::Mercury),
    ];
    game.planetarium.play(HandRank::OnePair);

    // The played Pair Planet is the stronger use and goes first.
    assert_eq!(
        shop_action(&game),
        Some(MacroAction::UseConsumable {
            index: 1,
            targets: Vec::new(),
        })
    );

    // The Straight Flush Planet was never played or levelled, but Teacher 3
    // spends every held Planet: a level never hurts, it feeds Constellation,
    // and a held Planet otherwise only blocks a slot.
    let mut unused = shop_game(8);
    unused.consumables = vec![Consumable::Planet(Planets::Neptune)];
    assert_eq!(
        shop_action(&unused),
        Some(MacroAction::UseConsumable {
            index: 0,
            targets: Vec::new(),
        })
    );
}

#[test]
fn direct_planet_purchase_excludes_unplayed_hands() {
    // T6.0's coverage reserve can be the full interest target. Keep enough
    // cash that this test isolates Planet eligibility rather than affordability.
    let mut game = shop_game(30);
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Planet(Planets::Neptune),
        3,
        false,
    ));
    // An unplayed Straight Flush Planet is not a planned pivot.
    assert_eq!(best_direct_consumable(&game, INTEREST_FLOOR), None);
    assert!(!matches!(
        shop_action(&game),
        Some(MacroAction::BuyConsumable(_))
    ));

    // Once the hand is actually played, the same Planet is a valid buy.
    game.planetarium.play(HandRank::StraightFlush);
    assert_eq!(
        best_direct_consumable(&game, INTEREST_FLOOR),
        Some((0, planet_score(&game, Planets::Neptune)))
    );
    assert_eq!(shop_action(&game), Some(MacroAction::BuyConsumable(0)));
}

#[test]
fn fortune_teller_prioritizes_arcana_and_lowers_the_tarot_threshold() {
    let mut game = shop_game(30);
    game.jokers
        .push(Jokers::FortuneTeller(FortuneTeller::default()));
    let vanilla = test_game();

    assert!(
        pack_score(&game, PackCategory::Arcana, PackSize::Normal)
            > pack_score(&vanilla, PackCategory::Arcana, PackSize::Normal)
    );

    // Targeted Tarots can be held until the next blind, so Death is a normal
    // direct purchase; Fortune Teller only makes it more attractive.
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Death),
        3,
        false,
    ));
    assert_eq!(
        best_direct_consumable(&game, INTEREST_FLOOR),
        Some((0, tarot_score(&game, Tarot::Death)))
    );
    assert_eq!(shop_action(&game), Some(MacroAction::BuyConsumable(0)));

    // Even without Fortune Teller, Death clears the normal 300 threshold.
    let mut without = shop_game(30);
    without.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Death),
        3,
        false,
    ));
    assert_eq!(
        best_direct_consumable(&without, INTEREST_FLOOR),
        Some((0, tarot_score(&without, Tarot::Death)))
    );

    // Fortune Teller lowers the bar for marginal Tarots: Wheel of Fortune
    // scores 260 with a plain Joker, below the normal 300 but above the
    // Fortune Teller's 150 threshold.
    let mut wheel = shop_game(30);
    wheel
        .jokers
        .push(Jokers::FortuneTeller(FortuneTeller::default()));
    wheel.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::WheelOfFortune),
        3,
        false,
    ));
    assert_eq!(
        best_direct_consumable(&wheel, INTEREST_FLOOR),
        Some((0, tarot_score(&wheel, Tarot::WheelOfFortune)))
    );

    let mut no_feed = shop_game(30);
    no_feed.jokers.push(Jokers::TheJoker(TheJoker::default()));
    no_feed.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::WheelOfFortune),
        3,
        false,
    ));
    assert_eq!(
        best_direct_consumable(&no_feed, INTEREST_FLOOR),
        None,
        "without the Mult feed, the 260 score is below the normal threshold"
    );

    // An off-suit suit Tarot only scores 80 with Fortune Teller, below the
    // lowered 150 threshold, so the policy still refuses to undo its deck.
    let mut low = shop_game(30);
    low.jokers
        .push(Jokers::FortuneTeller(FortuneTeller::default()));
    low.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Star),
        3,
        false,
    ));
    assert_eq!(best_direct_consumable(&low, INTEREST_FLOOR), None);
}

#[test]
fn constellation_prioritizes_celestial_and_unplayed_planets() {
    // Keep enough cash to clear T6.0's coverage reserve; this test is about
    // the Constellation planet bonus, not affordability.
    let mut game = shop_game(30);
    game.jokers
        .push(Jokers::Constellation(Constellation::default()));
    let vanilla = test_game();

    assert!(
        pack_score(&game, PackCategory::Celestial, PackSize::Normal)
            > pack_score(&vanilla, PackCategory::Celestial, PackSize::Normal)
    );

    // An unplayed Planet normally stays on the shelf; Constellation makes
    // any Planet worth buying for its accumulated xMult.
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Planet(Planets::Neptune),
        3,
        false,
    ));
    let (index, value) =
        best_direct_consumable(&game, INTEREST_FLOOR).expect("Constellation feeds on Planets");
    assert_eq!(index, 0);
    assert_eq!(
        value,
        planet_score(&game, Planets::Neptune) + CONSTELLATION_PLANET_BONUS
    );
    assert_eq!(shop_action(&game), Some(MacroAction::BuyConsumable(0)));

    // A Celestial pack also beats a strong Arcana pack with Constellation.
    let mut packs = shop_game(30);
    packs
        .jokers
        .push(Jokers::Constellation(Constellation::default()));
    packs.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Celestial,
            vec![PackContent::Planet(Planets::Jupiter)],
        ),
        4,
        false,
    ));
    packs.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Arcana,
            vec![PackContent::Tarot(Tarot::Hermit)],
        ),
        4,
        false,
    ));
    assert_eq!(best_pack(&packs, INTEREST_FLOOR), Some(0));
}
