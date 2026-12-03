//! Pack scoring, pack contents, and pack actions.

use super::*;

#[test]
fn spectral_packs_are_not_the_worst_category() {
    let game = test_game();
    assert!(
        pack_score(&game, PackCategory::Spectral, PackSize::Normal)
            > pack_score(&game, PackCategory::Standard, PackSize::Normal)
    );
    assert!(
        pack_score(&game, PackCategory::Spectral, PackSize::Normal)
            >= pack_score(&game, PackCategory::Arcana, PackSize::Normal)
    );
    assert!(
        pack_score(&game, PackCategory::Buffoon, PackSize::Normal)
            > pack_score(&game, PackCategory::Spectral, PackSize::Normal)
    );

    // The shop compares contents too, but a Spectral pack should still beat
    // an obviously worse Standard pack.
    let mut game = shop_game(30);
    game.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Standard,
            vec![PackContent::PlayingCard(Card::new(Value::Two, Suit::Spade))],
        ),
        4,
        false,
    ));
    game.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Spectral,
            vec![PackContent::Spectral(Spectral::Talisman)],
        ),
        4,
        false,
    ));
    assert_eq!(best_pack(&game, INTEREST_FLOOR), Some(1));
}

#[test]
fn pack_action_picks_star_with_legal_targets() {
    // Two extra Diamonds make Diamond the primary suit, and the Flush focus
    // makes suit conversion worth a pack pick instead of undoing the deck.
    let mut game = game_with_hand(vec![
        (Value::Two, Suit::Diamond),
        (Value::King, Suit::Diamond),
        (Value::Three, Suit::Club),
    ]);
    for _ in 0..4 {
        game.planetarium.play(HandRank::Flush);
    }
    open_pack(&mut game, vec![PackContent::Tarot(Tarot::Star)], 1);

    let action = pack_action(&game).expect("The Star is useful");
    let MacroAction::PickPackCard { index, targets } = action.clone() else {
        panic!("expected a pack pick, got {action:?}");
    };
    assert_eq!(index, 0);
    assert_legal_targets(&game, 1, 3, &targets);

    action.execute_sim(&mut game).expect("apply The Star");
    assert_eq!(game.stage, Stage::Shop());
    assert!(game.available.selected().is_empty());
}

#[test]
fn pack_action_picks_talisman_with_one_legal_target() {
    let mut game = game_with_hand(vec![(Value::Two, Suit::Spade), (Value::King, Suit::Heart)]);
    open_pack(
        &mut game,
        vec![PackContent::Spectral(Spectral::Talisman)],
        1,
    );

    let action = pack_action(&game).expect("Talisman is useful");
    let MacroAction::PickPackCard { index, targets } = action.clone() else {
        panic!("expected a pack pick, got {action:?}");
    };
    assert_eq!(index, 0);
    assert_legal_targets(&game, 1, 1, &targets);
    // It should target the strongest card, not an arbitrary one.
    assert_eq!(targets, vec![1]);

    action.execute_sim(&mut game).expect("apply Talisman");
    assert!(
        game.deck
            .cards()
            .iter()
            .any(|card| matches!(card.seal, Some(Seal::Gold)))
    );
}

#[test]
fn death_copies_onto_the_lowest_card_and_takes_two_targets() {
    let mut game = game_with_hand(vec![
        (Value::Two, Suit::Spade),
        (Value::Ace, Suit::Heart),
        (Value::Five, Suit::Club),
    ]);
    open_pack(&mut game, vec![PackContent::Tarot(Tarot::Death)], 1);

    let action = pack_action(&game).expect("Death is useful");
    let MacroAction::PickPackCard { targets, .. } = action else {
        panic!("expected a pack pick");
    };
    assert_legal_targets(&game, 2, 2, &targets);
    // [destination, source]: the Two is overwritten by the Ace.
    assert_eq!(targets, vec![0, 1]);
}

#[test]
fn fool_requires_a_prior_consumable() {
    let mut game = game_with_hand(vec![(Value::Two, Suit::Spade)]);
    open_pack(&mut game, vec![PackContent::Tarot(Tarot::Fool)], 1);
    assert_eq!(pack_action(&game), Some(MacroAction::SkipPack));

    game.last_consumable_used = Some(Consumable::Planet(Planets::Mercury));
    let action = pack_action(&game).expect("Fool can copy Mercury");
    assert!(matches!(action, MacroAction::PickPackCard { index: 0, .. }));
    action.execute_sim(&mut game).expect("apply The Fool");
    assert_eq!(game.consumables, vec![Consumable::Planet(Planets::Mercury)]);
}

#[test]
fn celestial_pack_is_not_skipped_when_slots_are_full() {
    let mut game = game_with_hand(Vec::new());
    // Planet picks apply directly to the Planetarium; they do not consume
    // a slot, so a full inventory must not turn a Celestial pack into a
    // skip.
    game.consumables = (0..game.consumable_slots())
        .map(|_| Consumable::Planet(Planets::Pluto))
        .collect();
    open_pack(&mut game, vec![PackContent::Planet(Planets::Jupiter)], 1);

    let action = pack_action(&game).expect("Celestial pack is useful");
    let MacroAction::PickPackCard { index, targets } = action else {
        panic!("expected a planet pick");
    };
    assert_eq!(index, 0);
    assert!(targets.is_empty());
}

#[test]
fn buffoon_pack_with_only_an_unusable_joker_is_skipped() {
    let mut game = game_with_hand(Vec::new());
    open_pack(
        &mut game,
        vec![PackContent::Joker(Jokers::Dna(Dna::default()))],
        1,
    );
    assert_eq!(pack_action(&game), Some(MacroAction::SkipPack));
}

#[test]
fn multi_pick_pack_takes_the_second_card_while_picks_remain() {
    let mut game = game_with_hand(Vec::new());
    open_pack(
        &mut game,
        vec![
            PackContent::Planet(Planets::Jupiter),
            PackContent::Planet(Planets::Mercury),
        ],
        2,
    );

    let first = pack_action(&game).expect("first pick");
    first.execute_sim(&mut game).expect("apply first pick");
    assert_eq!(game.stage, Stage::PackOpen());
    assert_eq!(game.open_pack.as_ref().unwrap().picks_remaining, 1);

    let second = pack_action(&game).expect("second pick");
    assert!(matches!(second, MacroAction::PickPackCard { .. }));
    second.execute_sim(&mut game).expect("apply second pick");
    assert_eq!(game.stage, Stage::Shop());
    assert!(game.open_pack.is_none());
}

#[test]
fn celestial_pack_can_still_pick_an_unplayed_pivot_planet() {
    let mut game = game_with_hand(Vec::new());
    // No hand has been played yet, but a Celestial pack is still a valid
    // pivot because it applies the Planet directly.
    open_pack(&mut game, vec![PackContent::Planet(Planets::Jupiter)], 1);
    assert!(matches!(
        pack_action(&game),
        Some(MacroAction::PickPackCard { index: 0, .. })
    ));
}

#[test]
fn standard_and_celestial_packs_are_not_slot_gated() {
    // A Standard pack is core with Hologram; its visible category beats a
    // dead Arcana pack whose only Tarot cannot copy anything.
    let mut game = shop_game(30);
    game.jokers.push(Jokers::Hologram(Hologram::default()));
    game.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Standard,
            vec![PackContent::PlayingCard(Card::new(Value::Two, Suit::Spade))],
        ),
        4,
        false,
    ));
    game.shop.packs.push(ShopOffer::with_cost(
        pack(PackCategory::Arcana, vec![PackContent::Tarot(Tarot::Fool)]),
        4,
        false,
    ));
    assert_eq!(best_pack(&game, INTEREST_FLOOR), Some(0));
    assert_eq!(shop_action(&game), Some(MacroAction::BuyPack(0)));

    // A full inventory of target-bearing Tarots cannot be spent in the shop,
    // yet a Celestial pack still wins: Planets apply directly, so no slot is
    // needed and nothing is sold to "open" the pack.
    let mut celestial = shop_game(30);
    celestial
        .jokers
        .push(Jokers::Constellation(Constellation::default()));
    celestial.consumables = vec![
        Consumable::Tarot(Tarot::Star),
        Consumable::Tarot(Tarot::Star),
    ];
    celestial.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Celestial,
            vec![PackContent::Planet(Planets::Jupiter)],
        ),
        4,
        false,
    ));

    assert_eq!(shop_action(&celestial), Some(MacroAction::BuyPack(0)));
    MacroAction::BuyPack(0)
        .execute_sim(&mut celestial)
        .expect("open Celestial pack");
    assert_eq!(celestial.stage, Stage::PackOpen());
    assert_eq!(celestial.consumables.len(), celestial.consumable_slots());
}

#[test]
fn buffoon_pack_with_full_slots_is_left_alone_without_an_upgrade() {
    let mut game = shop_game(8);
    full_jokers(&mut game, Jokers::TheJoker(TheJoker::default()));
    game.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Buffoon,
            vec![PackContent::Joker(Jokers::TheJoker(TheJoker::default()))],
        ),
        4,
        false,
    ));

    // Opening the pack is legal, but the simulator would reject picking
    // the equal Joker, so buying it would waste $4.
    assert_eq!(shop_action(&game), None);
}

#[test]
fn buffoon_pack_does_not_sell_a_joker_for_hidden_contents() {
    let mut game = shop_game(30);
    full_jokers(&mut game, Jokers::TheJoker(TheJoker::default()));
    game.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Buffoon,
            vec![PackContent::Joker(Jokers::Blueprint(Blueprint::default()))],
        ),
        4,
        false,
    ));

    // Unopened pack contents are hidden, so a full lineup must not be sold
    // speculatively. Teacher 5's strong coverage keeps the interest reserve
    // instead of spending $5 on a reroll.
    assert_eq!(best_pack(&game, INTEREST_FLOOR), None);
    assert_eq!(shop_action(&game), None);
}

#[test]
fn buffoon_pack_with_a_weak_lineup_rerolls() {
    let mut game = shop_game(30);
    full_jokers(&mut game, Jokers::Blueprint(Blueprint::default()));
    game.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Buffoon,
            vec![PackContent::Joker(Jokers::Blueprint(Blueprint::default()))],
        ),
        4,
        false,
    ));

    // A full Blueprint lineup with no copy target has no scoring coverage,
    // so the weak coverage band spends on a reroll instead of hoarding.
    assert_eq!(best_pack(&game, INTEREST_FLOOR), None);
    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
}

#[test]
fn hologram_prioritizes_standard_packs_and_playing_cards() {
    let mut game = shop_game(30);
    game.jokers.push(Jokers::Hologram(Hologram::default()));
    let vanilla = test_game();

    assert!(
        pack_score(&game, PackCategory::Standard, PackSize::Normal)
            > pack_score(&vanilla, PackCategory::Standard, PackSize::Normal)
    );
    assert_eq!(
        pack_content_base(
            &game,
            &PackContent::PlayingCard(Card::new(Value::Two, Suit::Spade))
        ),
        // Category offset (300) plus the Hologram playing-card value.
        Some(300 + HOLOGRAM_PLAYING_CARD_SCORE)
    );
    assert_eq!(
        pack_content_base(
            &vanilla,
            &PackContent::PlayingCard(Card::new(Value::Two, Suit::Spade))
        ),
        None,
        "without Hologram a plain card only dilutes the deck"
    );

    game.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Standard,
            vec![PackContent::PlayingCard(Card::new(Value::Two, Suit::Spade))],
        ),
        4,
        false,
    ));
    game.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Arcana,
            vec![PackContent::Tarot(Tarot::Hermit)],
        ),
        4,
        false,
    ));
    assert_eq!(best_pack(&game, INTEREST_FLOOR), Some(0));

    // Without Hologram the same Standard pack is the weaker option.
    let mut without = shop_game(30);
    without.shop.packs = game.shop.packs.clone();
    assert_eq!(best_pack(&without, INTEREST_FLOOR), Some(1));
}

#[test]
fn imported_pack_cost_is_not_discounted_again() {
    // Live offers carry the client's reported buy price. Re-applying the
    // shop-wide discount would make the policy believe a $6 pack costs $4-$5
    // and try to buy it with $5.
    let mut game = shop_game(5);
    game.shop.packs.push(
        ShopOffer::with_cost(
            pack(
                PackCategory::Arcana,
                vec![PackContent::Tarot(Tarot::Hermit)],
            ),
            6,
            false,
        )
        .at_client_index(0),
    );
    assert_eq!(
        game.shop.packs[0].effective_cost(game.vouchers.discount_pct()),
        6
    );
    assert!(!matches!(shop_action(&game), Some(MacroAction::BuyPack(_))));

    // Even with a discount voucher, the imported price is authoritative.
    game.vouchers = Vouchers::from_owned(vec![Voucher::ClearanceSale]);
    assert_eq!(
        game.shop.packs[0].effective_cost(game.vouchers.discount_pct()),
        6
    );
    assert!(!matches!(shop_action(&game), Some(MacroAction::BuyPack(_))));
}

#[test]
fn death_never_targets_a_right_hand_card_as_destination() {
    // A strong Ace to the left of a weak Two is tempting to copy left-to-right,
    // but the client resolves Death in hand order: left is overwritten by
    // right. Only a destination before its source is legal/faithful here.
    let mut game = game_with_hand(vec![
        (Value::Ace, Suit::Spade),
        (Value::Two, Suit::Club),
        (Value::Five, Suit::Heart),
    ]);
    open_pack(&mut game, vec![PackContent::Tarot(Tarot::Death)], 1);

    let action = pack_action(&game).expect("Death is useful");
    let MacroAction::PickPackCard { targets, .. } = action else {
        panic!("expected a pack pick");
    };
    assert_eq!(targets.len(), 2);
    assert!(
        targets[0] < targets[1],
        "destination must precede source: {targets:?}"
    );
}
