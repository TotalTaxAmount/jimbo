use balatro_rs::{
    available::Available,
    card::{Card, Seal, Suit, Value},
    config::Config,
    consumable::Consumable,
    deck::Deck,
    game::Game,
    joker::{
        AbstractJoker, Baron, Blueprint, Constellation, Dna, FortuneTeller, GreenJoker, HalfJoker,
        Hologram, IceCream, Jokers, Popcorn, SpareTrousers, TheJoker, TradingCard,
    },
    pack::{OpenPackState, Pack, PackCategory, PackContent, PackSize},
    planet::Planets,
    rank::HandRank,
    shop::ShopOffer,
    spectral::Spectral,
    stage::{Blind, Stage},
    tarot::Tarot,
    voucher::{Voucher, Vouchers},
};

use crate::MacroAction;

use super::*;

fn test_game() -> Game {
    Game::new(Config::new())
}

fn joker_with_state(joker: Jokers, counter: f32, aux: f32) -> Jokers {
    let mut joker = joker;
    let mut state = joker.state();
    state.counter = counter;
    state.aux = aux;
    joker.set_state(state);
    joker
}

fn ice_cream(chips: f32) -> Jokers {
    joker_with_state(Jokers::IceCream(IceCream::default()), chips, 5.0)
}

fn deck_with_counts(counts: &[(Suit, usize)]) -> Deck {
    let mut cards = Vec::new();
    for &(suit, count) in counts {
        for _ in 0..count {
            cards.push(Card::new(Value::Two, suit));
        }
    }
    Deck::from_cards(cards)
}

fn game_with_hand(cards: Vec<(Value, Suit)>) -> Game {
    let mut game = test_game();
    game.stage = Stage::PackOpen();
    game.available = Available::from_cards(
        cards
            .into_iter()
            .map(|(value, suit)| (Card::new(value, suit), false))
            .collect(),
    );
    game
}

fn open_pack(game: &mut Game, contents: Vec<PackContent>, picks_remaining: usize) {
    game.open_pack = Some(OpenPackState {
        contents,
        picks_remaining,
        description: "test pack".to_string(),
    });
}

fn shop_game(money: usize) -> Game {
    let mut game = test_game();
    game.money = money;
    game.stage = Stage::Shop();
    game
}

fn pack(category: PackCategory, contents: Vec<PackContent>) -> Pack {
    Pack {
        category,
        size: PackSize::Normal,
        contents,
    }
}

fn assert_legal_targets(game: &Game, min: usize, max: usize, targets: &[usize]) {
    assert!(targets.len() >= min && targets.len() <= max);
    let hand_len = game.available.cards().len();
    let unique: std::collections::HashSet<_> = targets.iter().copied().collect();
    assert_eq!(unique.len(), targets.len());
    assert!(targets.iter().all(|target| *target < hand_len));
}

#[test]
fn blank_is_buyable_while_antimatter_is_top_tier() {
    let game = shop_game(20);
    assert!(voucher_score(&game, Voucher::Blank) >= 60);
    assert!(voucher_score(&game, Voucher::Blank) > voucher_score(&game, Voucher::ClearanceSale));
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

    // A real Joker purchase is still checked first in `shop_action`.
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        4,
        false,
    ));
    assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(0)));
}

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
    // Two extra Diamonds make Diamond the primary suit, so The Star is
    // worth converting toward instead of undoing the deck's suit.
    let mut game = game_with_hand(vec![
        (Value::Two, Suit::Diamond),
        (Value::King, Suit::Diamond),
        (Value::Three, Suit::Club),
    ]);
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
    assert_eq!(best_consumable(&game, INTEREST_FLOOR), Some(1));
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

fn full_jokers(game: &mut Game, joker: Jokers) {
    game.jokers = (0..game.joker_slots()).map(|_| joker.clone()).collect();
}

#[test]
fn sells_the_worst_joker_for_a_clearly_better_shop_joker() {
    let mut game = shop_game(40);
    full_jokers(&mut game, Jokers::TheJoker(TheJoker::default()));
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::Blueprint(Blueprint::default()),
        10,
        false,
    ));

    // The lineup is full, so the policy sells the worst Joker first.
    assert_eq!(shop_action(&game), Some(MacroAction::SellJoker(0)));
    MacroAction::SellJoker(0)
        .execute_sim(&mut game)
        .expect("sell weak joker");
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
fn rerolls_a_weak_shop_with_surplus_cash() {
    let mut game = shop_game(30);
    full_jokers(&mut game, Jokers::Blueprint(Blueprint::default()));
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        4,
        false,
    ));

    // The shop Joker is far worse than the lineup, so the policy rerolls
    // instead of buying or leaving.
    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
}

#[test]
fn does_not_reroll_below_the_interest_reserve() {
    let mut game = shop_game(8);
    full_jokers(&mut game, Jokers::Blueprint(Blueprint::default()));
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        4,
        false,
    ));

    // $5 reroll from $8 leaves $3, below the $5 reserve.
    assert_eq!(shop_action(&game), None);

    // A paid reroll must also leave a surplus above the floor, not just
    // reach it: $10 - $5 = $5 is still too tight to burn cash on a weak
    // shelf.
    game.money = 10;
    assert_eq!(shop_action(&game), None);

    // With a real surplus the same weak shop is worth rerolling.
    game.money = 20;
    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
}

#[test]
fn reroll_has_no_fixed_per_shop_cap() {
    let mut game = shop_game(100);
    game.rerolls_this_shop = 50;
    full_jokers(&mut game, Jokers::Blueprint(Blueprint::default()));
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        4,
        false,
    ));

    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
}

#[test]
fn free_rerolls_do_not_touch_the_reserve() {
    let mut game = shop_game(1);
    game.free_rerolls = 1;
    full_jokers(&mut game, Jokers::Blueprint(Blueprint::default()));
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        4,
        false,
    ));

    assert_eq!(shop_action(&game), Some(MacroAction::Reroll));
}

#[test]
fn uses_a_played_planet_but_never_an_unplayed_straight_flush_planet() {
    let mut game = shop_game(10);
    game.consumables = vec![
        Consumable::Planet(Planets::Neptune),
        Consumable::Planet(Planets::Mercury),
    ];
    game.planetarium.play(HandRank::OnePair);

    assert_eq!(
        shop_action(&game),
        Some(MacroAction::UseConsumable {
            index: 1,
            targets: Vec::new(),
        })
    );

    // The Straight Flush Planet was never played or levelled: it is not
    // worth an action on its own.
    let mut unused = shop_game(8);
    unused.consumables = vec![Consumable::Planet(Planets::Neptune)];
    assert_eq!(shop_action(&unused), None);
}

#[test]
fn direct_planet_purchase_excludes_unplayed_hands() {
    let mut game = shop_game(10);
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
fn sells_junk_consumable_then_buys_and_uses_a_targetless_tarot() {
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

    // Step 1: the inventory is full, so sell the worst junk consumable.
    assert_eq!(shop_action(&game), Some(MacroAction::SellConsumable(0)));
    MacroAction::SellConsumable(0)
        .execute_sim(&mut game)
        .expect("sell junk planet");

    // Step 2: a slot is free, so buy The Hermit.
    assert_eq!(shop_action(&game), Some(MacroAction::BuyConsumable(0)));
    MacroAction::BuyConsumable(0)
        .execute_sim(&mut game)
        .expect("buy The Hermit");

    // Step 3: spend it immediately before shopping. The workaround is
    // sell -> buy -> use because `buy_consumable` rejects a full inventory.
    let action = shop_action(&game).expect("use The Hermit");
    assert_eq!(
        action,
        MacroAction::UseConsumable {
            index: 1,
            targets: Vec::new(),
        }
    );
    action.execute_sim(&mut game).expect("use The Hermit");
    assert!(game.money > 18, "The Hermit should increase cash");
}

#[test]
fn standard_and_celestial_packs_are_not_slot_gated() {
    // A Standard pack needs no inventory slot and its useful card beats a
    // dead Arcana pack whose only Tarot cannot copy anything.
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
        pack(PackCategory::Arcana, vec![PackContent::Tarot(Tarot::Fool)]),
        4,
        false,
    ));
    assert_eq!(best_pack(&game, INTEREST_FLOOR), Some(0));
    assert_eq!(shop_action(&game), Some(MacroAction::BuyPack(0)));

    // With a full inventory, a Celestial pack still wins: junk is sold
    // first only to make room, never to "open" the pack.
    let mut celestial = shop_game(30);
    celestial.consumables = vec![
        Consumable::Planet(Planets::Neptune),
        Consumable::Planet(Planets::Eris),
    ];
    celestial.shop.packs.push(ShopOffer::with_cost(
        pack(
            PackCategory::Celestial,
            vec![PackContent::Planet(Planets::Jupiter)],
        ),
        4,
        false,
    ));

    assert_eq!(
        shop_action(&celestial),
        Some(MacroAction::SellConsumable(0))
    );
    MacroAction::SellConsumable(0)
        .execute_sim(&mut celestial)
        .expect("sell junk planet");
    assert_eq!(shop_action(&celestial), Some(MacroAction::BuyPack(0)));
    MacroAction::BuyPack(0)
        .execute_sim(&mut celestial)
        .expect("open Celestial pack");
    assert_eq!(celestial.stage, Stage::PackOpen());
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
fn buffoon_pack_sells_a_joker_first_when_it_has_a_better_pack_joker() {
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

    assert_eq!(shop_action(&game), Some(MacroAction::SellJoker(0)));
    MacroAction::SellJoker(0)
        .execute_sim(&mut game)
        .expect("sell for Buffoon pack");
    assert_eq!(shop_action(&game), Some(MacroAction::BuyPack(0)));
}

#[test]
fn spent_ice_cream_is_sold_before_a_healthy_mult_joker() {
    let mut game = shop_game(40);
    game.jokers = vec![
        ice_cream(30.0),
        Jokers::HalfJoker(HalfJoker::default()),
        Jokers::AbstractJoker(AbstractJoker::default()),
        Jokers::TheJoker(TheJoker::default()),
        Jokers::TheJoker(TheJoker::default()),
    ];

    // The nearly dead Ice Cream is the worst Joker, below every healthy
    // +Mult source, so an upgrade must sell it rather than a real Joker.
    assert!(joker_score(&game, &game.jokers[0]) < 60);
    assert!(joker_score(&game, &game.jokers[0]) < joker_score(&game, &game.jokers[1]));

    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::Blueprint(Blueprint::default()),
        10,
        false,
    ));
    assert_eq!(shop_action(&game), Some(MacroAction::SellJoker(0)));

    MacroAction::SellJoker(0)
        .execute_sim(&mut game)
        .expect("sell the spent Ice Cream");
    assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(0)));
    assert!(matches!(game.jokers[0], Jokers::HalfJoker(_)));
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
        Some(HOLOGRAM_PLAYING_CARD_SCORE)
    );
    assert_eq!(
        pack_content_base(
            &vanilla,
            &PackContent::PlayingCard(Card::new(Value::Two, Suit::Spade))
        ),
        Some(300)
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
fn fortune_teller_prioritizes_arcana_and_target_tarots() {
    let mut game = shop_game(30);
    game.jokers
        .push(Jokers::FortuneTeller(FortuneTeller::default()));
    let vanilla = test_game();

    assert!(
        pack_score(&game, PackCategory::Arcana, PackSize::Normal)
            > pack_score(&vanilla, PackCategory::Arcana, PackSize::Normal)
    );

    // Death needs targets, so it is invisible to the default direct-buy
    // path. Fortune Teller gains Mult from any Tarot, so it is worth it.
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Death),
        3,
        false,
    ));
    assert!(best_direct_consumable(&game, INTEREST_FLOOR).is_some());
    assert_eq!(shop_action(&game), Some(MacroAction::BuyConsumable(0)));

    let mut without = shop_game(30);
    without.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Death),
        3,
        false,
    ));
    assert_eq!(best_direct_consumable(&without, INTEREST_FLOOR), None);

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
    let mut game = shop_game(10);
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

#[test]
fn primary_suit_counts_deck_and_joker_synergy() {
    let mut game = test_game();
    game.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Heart, 4),
        (Suit::Club, 4),
        (Suit::Diamond, 4),
    ]);
    assert_eq!(primary_suit(&game), Suit::Spade);

    game.jokers
        .push(Jokers::Bloodstone(balatro_rs::joker::Bloodstone::default()));
    assert_eq!(primary_suit(&game), Suit::Heart);

    let mut blackboard = test_game();
    blackboard.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Club, 7),
        (Suit::Heart, 4),
        (Suit::Diamond, 4),
    ]);
    blackboard
        .jokers
        .push(Jokers::Blackboard(balatro_rs::joker::Blackboard::default()));
    assert_eq!(primary_suit(&blackboard), Suit::Spade);
}

#[test]
fn suit_tarots_commit_to_primary_suit() {
    let mut game = test_game();
    game.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Heart, 4),
        (Suit::Club, 4),
        (Suit::Diamond, 4),
    ]);

    assert_eq!(tarot_score(&game, Tarot::World), 460);
    assert_eq!(tarot_score(&game, Tarot::Star), 0);

    game.jokers
        .push(Jokers::FortuneTeller(FortuneTeller::default()));
    assert_eq!(tarot_score(&game, Tarot::Star), 80);
}

#[test]
fn suit_tarot_emergency_flush_in_blind() {
    let mut game = test_game();
    game.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Heart, 4),
        (Suit::Club, 4),
        (Suit::Diamond, 4),
    ]);
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.available = Available::from_cards(
        [
            Card::new(Value::Two, Suit::Heart),
            Card::new(Value::Three, Suit::Heart),
            Card::new(Value::Four, Suit::Heart),
            Card::new(Value::Five, Suit::Diamond),
            Card::new(Value::Six, Suit::Diamond),
        ]
        .into_iter()
        .map(|card| (card, false))
        .collect(),
    );

    // Three Hearts plus two converted off-suit cards complete a Flush.
    assert_eq!(tarot_score(&game, Tarot::Sun), 320);
    // Only three Clubs are reachable, so The Moon is still a dead off-suit.
    assert_eq!(tarot_score(&game, Tarot::Moon), 0);
}

#[test]
fn pack_action_skips_off_suit_tarots() {
    let mut game = test_game();
    game.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Heart, 4),
        (Suit::Club, 4),
        (Suit::Diamond, 4),
    ]);
    game.stage = Stage::PackOpen();
    game.available = Available::from_cards(
        [
            Card::new(Value::Two, Suit::Diamond),
            Card::new(Value::Three, Suit::Diamond),
            Card::new(Value::Four, Suit::Heart),
        ]
        .into_iter()
        .map(|card| (card, false))
        .collect(),
    );
    open_pack(
        &mut game,
        vec![
            PackContent::Tarot(Tarot::Star),
            PackContent::Tarot(Tarot::World),
        ],
        1,
    );

    // Star is off-suit, World is the primary suit: pick World.
    let action = pack_action(&game).expect("primary suit tarot is useful");
    let MacroAction::PickPackCard { index, .. } = action else {
        panic!("expected a pack pick, got {action:?}");
    };
    assert_eq!(index, 1);

    // With only the off-suit Star the pack is skipped instead of undoing
    // the deck's suit.
    let mut off_suit = test_game();
    off_suit.deck = game.deck.clone();
    off_suit.stage = Stage::PackOpen();
    off_suit.available = game.available.clone();
    open_pack(&mut off_suit, vec![PackContent::Tarot(Tarot::Star)], 1);
    assert_eq!(pack_action(&off_suit), Some(MacroAction::SkipPack));

    // Fortune Teller makes the same card a cheap Mult feed.
    off_suit
        .jokers
        .push(Jokers::FortuneTeller(FortuneTeller::default()));
    assert!(matches!(
        pack_action(&off_suit),
        Some(MacroAction::PickPackCard { index: 0, .. })
    ));
}
