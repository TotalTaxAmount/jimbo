use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    deck::Deck,
    joker::{Jokers, TheJoker},
    pack::{OpenPackState, Pack, PackCategory, PackSize},
    shop::ShopOffer,
    tarot::Tarot,
    voucher::Voucher,
};

use super::*;

fn shop_game(money: usize) -> Game {
    let mut game = Game::new(Config::new());
    game.money = money;
    game.stage = Stage::Shop();
    game
}

fn blind_game() -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.deck = Deck::new();
    game.available = Available::from_cards(
        [
            Card::new(Value::Ace, Suit::Spade),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Club),
        ]
        .into_iter()
        .map(|card| (card, false))
        .collect(),
    );
    game
}

fn open_pack_game(contents: Vec<PackContent>) -> Game {
    let mut game = blind_game();
    game.stage = Stage::PackOpen();
    game.open_pack = Some(OpenPackState {
        contents,
        picks_remaining: 1,
        description: "test pack".to_string(),
    });
    game
}

#[test]
fn buys_the_offered_joker_by_shelf_index() {
    let mut game = shop_game(20);
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        2,
        false,
    ));
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::JollyJoker(balatro_rs::joker::JollyJoker::default()),
        5,
        false,
    ));

    MacroAction::BuyJoker(1)
        .execute_sim(&mut game)
        .expect("buy the second joker");

    assert_eq!(game.money, 15);
    assert_eq!(game.jokers.len(), 1);
    assert!(matches!(game.jokers[0], Jokers::JollyJoker(_)));
    assert_eq!(game.shop.jokers.len(), 1);
}

#[test]
fn buy_rejects_an_out_of_range_shelf_index() {
    let mut game = shop_game(20);
    let error = MacroAction::BuyJoker(0)
        .execute_sim(&mut game)
        .expect_err("empty shelf");
    assert!(matches!(error, GameError::InvalidAction));
    assert_eq!(game.money, 20);
}

#[test]
fn buys_and_sells_a_consumable() {
    let mut game = shop_game(20);
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Hermit),
        3,
        false,
    ));

    MacroAction::BuyConsumable(0)
        .execute_sim(&mut game)
        .expect("buy consumable");
    assert_eq!(game.money, 17);
    assert_eq!(game.consumables, vec![Consumable::Tarot(Tarot::Hermit)]);
    assert!(game.shop.consumables.is_empty());

    // The shop is still open; selling an owned consumable is allowed.
    MacroAction::SellConsumable(0)
        .execute_sim(&mut game)
        .expect("sell consumable");
    assert_eq!(game.money, 18);
    assert!(game.consumables.is_empty());
}

#[test]
fn buys_a_voucher_and_a_playing_card() {
    let mut game = shop_game(30);
    game.shop
        .vouchers
        .push(ShopOffer::with_cost(Voucher::Grabber, 10, false));
    game.shop.cards.push(ShopOffer::with_cost(
        Card::new(Value::Ace, Suit::Spade),
        4,
        false,
    ));
    game.deck = Deck::new();

    MacroAction::BuyVoucher(0)
        .execute_sim(&mut game)
        .expect("buy voucher");
    assert_eq!(game.money, 20);
    assert!(game.vouchers.has(Voucher::Grabber));

    MacroAction::BuyPlayingCard(0)
        .execute_sim(&mut game)
        .expect("buy playing card");
    assert_eq!(game.money, 16);
    assert_eq!(game.deck.cards().len(), 1);
    assert_eq!(game.deck.cards()[0].value, Value::Ace);
}

#[test]
fn buys_a_pack_and_skips_it() {
    let mut game = shop_game(20);
    let pack = Pack {
        category: PackCategory::Buffoon,
        size: PackSize::Normal,
        contents: vec![PackContent::Joker(Jokers::TheJoker(TheJoker::default()))],
    };
    game.shop.packs.push(ShopOffer::with_cost(pack, 4, false));

    MacroAction::BuyPack(0)
        .execute_sim(&mut game)
        .expect("buy pack");
    assert_eq!(game.money, 16);
    assert_eq!(game.stage, Stage::PackOpen());
    let open = game.open_pack.as_ref().expect("open pack");
    assert_eq!(open.contents.len(), 1);
    assert_eq!(open.picks_remaining, 1);

    MacroAction::SkipPack
        .execute_sim(&mut game)
        .expect("skip pack");
    assert_eq!(game.stage, Stage::Shop());
    assert_eq!(game.packs_skipped, 1);
    assert!(game.open_pack.is_none());
}

#[test]
fn sells_a_joker() {
    let mut game = shop_game(10);
    game.jokers.push(Jokers::TheJoker(TheJoker::default()));
    let sell_value = game.jokers[0].sell_value() + game.consumable_sell_bonus;

    MacroAction::SellJoker(0)
        .execute_sim(&mut game)
        .expect("sell joker");

    assert_eq!(game.money, 10 + sell_value);
    assert!(game.jokers.is_empty());
    assert_eq!(game.jokers_sold, 1);
}

#[test]
fn rerolls_the_shop() {
    let mut game = shop_game(20);
    game.reroll_cost = 5;

    MacroAction::Reroll.execute_sim(&mut game).expect("reroll");

    assert_eq!(game.stage, Stage::Shop());
    assert_eq!(game.money, 15);
    assert_eq!(game.reroll_cost, 6);
    assert_eq!(game.rerolls_this_shop, 1);
}

#[test]
fn leaves_the_shop() {
    let mut game = shop_game(20);
    let round = game.round;

    MacroAction::LeaveShop
        .execute_sim(&mut game)
        .expect("leave shop");

    assert_eq!(game.stage, Stage::PreBlind());
    assert_eq!(game.round, round + 1);
}

#[test]
fn selects_and_skips_the_next_blind() {
    let mut game = Game::new(Config::new());
    let skips = game.skips;
    MacroAction::SkipBlind(Blind::Small)
        .execute_sim(&mut game)
        .expect("skip small blind");
    assert_eq!(game.stage, Stage::PreBlind());
    assert_eq!(game.blind, Some(Blind::Small));
    assert_eq!(game.skips, skips + 1);
    assert!(!game.tags.is_empty());

    MacroAction::SelectBlind(Blind::Big)
        .execute_sim(&mut game)
        .expect("select big blind");
    assert_eq!(game.stage, Stage::Blind(Blind::Big));
    assert_eq!(game.blind, Some(Blind::Big));

    // Boss blinds cannot be skipped.
    let mut game = Game::new(Config::new());
    game.blind = Some(Blind::Big);
    assert!(matches!(
        MacroAction::SkipBlind(Blind::Boss)
            .execute_sim(&mut game)
            .expect_err("boss skip is illegal"),
        GameError::InvalidBlind
    ));
}

#[test]
fn cashes_out_of_a_finished_blind() {
    let mut game = Game::new(Config::new());
    game.stage = Stage::PostBlind();
    game.reward = 3;
    let money = game.money;

    MacroAction::CashOut
        .execute_sim(&mut game)
        .expect("cash out");

    assert_eq!(game.stage, Stage::Shop());
    assert_eq!(game.money, money + 3);
}

#[test]
fn uses_a_target_tarot_on_selected_hand_positions() {
    let mut game = blind_game();
    game.consumables = vec![Consumable::Tarot(Tarot::Star)];

    MacroAction::UseConsumable {
        index: 0,
        targets: vec![0, 2],
    }
    .execute_sim(&mut game)
    .expect("use The Star");

    let cards = game.available.cards();
    assert_eq!(cards[0].suit, Suit::Diamond);
    assert_eq!(cards[1].suit, Suit::Heart);
    assert_eq!(cards[2].suit, Suit::Diamond);
    assert!(game.consumables.is_empty());
    assert!(game.available.selected().is_empty());
    assert_eq!(game.tarots_used, 1);
}

#[test]
fn uses_a_target_spectral_on_a_selected_hand_position() {
    use balatro_rs::{card::Seal, spectral::Spectral};

    let mut game = blind_game();
    game.consumables = vec![Consumable::Spectral(Spectral::Talisman)];

    MacroAction::UseConsumable {
        index: 0,
        targets: vec![1],
    }
    .execute_sim(&mut game)
    .expect("use Talisman");

    let cards = game.available.cards();
    assert!(matches!(cards[1].seal, Some(Seal::Gold)));
    assert!(!matches!(cards[0].seal, Some(Seal::Gold)));
    assert!(game.consumables.is_empty());
    assert!(game.available.selected().is_empty());
}

#[test]
fn picks_a_target_spectral_pack_card_and_applies_it() {
    use balatro_rs::{card::Seal, spectral::Spectral};

    let mut game = open_pack_game(vec![PackContent::Spectral(Spectral::Talisman)]);

    MacroAction::PickPackCard {
        index: 0,
        targets: vec![2],
    }
    .execute_sim(&mut game)
    .expect("pick and apply Talisman");

    assert_eq!(game.stage, Stage::Shop());
    assert!(game.open_pack.is_none());
    assert!(game.available.selected().is_empty());
    assert!(
        game.deck
            .cards()
            .iter()
            .any(|card| matches!(card.seal, Some(Seal::Gold)))
    );
}

#[test]
fn target_validation_rejects_missing_extra_and_duplicate_targets() {
    let mut game = blind_game();
    game.consumables = vec![Consumable::Tarot(Tarot::Star)];

    for targets in [
        vec![],           // The Star needs at least one target.
        vec![0, 1, 2, 0], // Four entries exceeds max_targets.
        vec![0, 3],       // 3 is past the end of the hand.
        vec![1, 1],       // Duplicate position.
    ] {
        assert!(matches!(
            MacroAction::UseConsumable { index: 0, targets }
                .execute_sim(&mut game)
                .expect_err("invalid targets"),
            GameError::InvalidAction
        ));
    }
    assert_eq!(game.consumables.len(), 1);
    assert!(game.available.selected().is_empty());
}

#[test]
fn targets_on_a_card_that_takes_none_are_rejected() {
    let mut game = blind_game();
    game.consumables = vec![Consumable::Tarot(Tarot::Hermit)];

    assert!(matches!(
        MacroAction::UseConsumable {
            index: 0,
            targets: vec![0],
        }
        .execute_sim(&mut game)
        .expect_err("The Hermit takes no targets"),
        GameError::InvalidAction
    ));
    assert_eq!(game.consumables.len(), 1);

    // Without targets it applies normally.
    MacroAction::UseConsumable {
        index: 0,
        targets: vec![],
    }
    .execute_sim(&mut game)
    .expect("use The Hermit");
    assert!(game.consumables.is_empty());
}

#[test]
fn picks_a_target_pack_card_and_applies_it() {
    let mut game = open_pack_game(vec![PackContent::Tarot(Tarot::Star)]);

    MacroAction::PickPackCard {
        index: 0,
        targets: vec![1],
    }
    .execute_sim(&mut game)
    .expect("pick and apply The Star");

    assert_eq!(game.stage, Stage::Shop());
    assert!(game.open_pack.is_none());
    assert!(game.available.cards().is_empty());
    assert!(game.available.selected().is_empty());
    // The drawn hand went back to the deck, so inspect the deck copy.
    assert!(
        game.deck
            .cards()
            .iter()
            .any(|card| card.suit == Suit::Diamond)
    );
}

#[test]
fn picks_a_plain_pack_card_without_targets() {
    let mut game = open_pack_game(vec![PackContent::Joker(Jokers::TheJoker(
        TheJoker::default(),
    ))]);

    MacroAction::PickPackCard {
        index: 0,
        targets: vec![],
    }
    .execute_sim(&mut game)
    .expect("pick the joker");

    assert_eq!(game.stage, Stage::Shop());
    assert_eq!(game.jokers.len(), 1);
    assert!(game.open_pack.is_none());
}

#[test]
fn pack_pick_with_targets_fails_before_spending_the_pick() {
    let mut game = open_pack_game(vec![PackContent::Tarot(Tarot::Star)]);

    assert!(matches!(
        MacroAction::PickPackCard {
            index: 0,
            targets: vec![9],
        }
        .execute_sim(&mut game)
        .expect_err("target past the hand"),
        GameError::InvalidAction
    ));
    // The pack still holds its card and the pick is unspent.
    let open = game.open_pack.as_ref().expect("pack still open");
    assert_eq!(open.contents.len(), 1);
    assert_eq!(open.picks_remaining, 1);
}

#[test]
fn live_shop_indices_require_an_imported_offer() {
    let simulated = vec![ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Hermit),
        3,
        false,
    )];
    let error = live_shop_index(&simulated, 0, "consumable")
        .expect_err("simulated offer has no client index");
    assert!(error.to_string().contains("no client index"));

    let imported =
        vec![ShopOffer::with_cost(Consumable::Tarot(Tarot::Hermit), 3, false).at_client_index(4)];
    assert_eq!(live_shop_index(&imported, 0, "consumable").unwrap(), 4);

    let error = live_shop_index(&imported, 1, "consumable").expect_err("no second offer");
    assert!(error.to_string().contains("does not exist"));
}

#[test]
fn live_blind_actions_name_the_next_blind() {
    let mut game = Game::new(Config::new());
    assert!(require_next_blind(&game, Blind::Small).is_ok());
    assert!(require_next_blind(&game, Blind::Big).is_err());

    game.blind = Some(Blind::Small);
    assert!(require_next_blind(&game, Blind::Big).is_ok());
    assert!(require_next_blind(&game, Blind::Small).is_err());

    // At BLIND_SELECT the client can clear the current blind while the
    // on-deck value remains authoritative.
    game.blind = None;
    game.stage = Stage::PreBlind();
    game.blind_on_deck = Some(Blind::Boss);
    assert!(require_next_blind(&game, Blind::Boss).is_ok());
    assert!(require_next_blind(&game, Blind::Small).is_err());
}
