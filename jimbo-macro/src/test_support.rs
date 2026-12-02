//! Shared test fixtures for the macro crate.

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    consumable::Consumable,
    deck::Deck,
    game::Game,
    joker::{Jokers, TheJoker},
    pack::OpenPackState,
    pack::PackContent,
    planet::Planets,
    shop::ShopOffer,
    stage::{Blind, Stage},
    tarot::Tarot,
    voucher::Voucher,
};

pub(crate) fn shop_game(money: usize) -> Game {
    let mut game = Game::new(Config::new());
    game.money = money;
    game.stage = Stage::Shop();
    game
}

/// A stocked shop with owned items and cash to reroll.
pub(crate) fn stocked_shop_game() -> Game {
    let mut game = shop_game(100);
    game.reroll_cost = 5;
    game.shop.jokers.push(joker_offer(4));
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Planet(Planets::Mercury),
        3,
        false,
    ));
    game.jokers.push(Jokers::TheJoker(TheJoker::default()));
    game.consumables.push(Consumable::Planet(Planets::Mars));
    game
}

/// A small shop with one Joker, one voucher, and one Tarot offer.
pub(crate) fn voucher_shop_game() -> Game {
    let mut game = shop_game(12);
    game.shop.jokers.push(joker_offer(4));
    game.shop
        .vouchers
        .push(ShopOffer::with_cost(Voucher::Grabber, 10, false));
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Hermit),
        3,
        false,
    ));
    game
}

/// A default The Joker offer at `cost`.
pub(crate) fn joker_offer(cost: usize) -> ShopOffer<Jokers> {
    ShopOffer::with_cost(Jokers::TheJoker(TheJoker::default()), cost, false)
}

pub(crate) fn blind_game() -> Game {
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

/// A blind fixture with a two-card hand and an explicit Joker lineup.
pub(crate) fn blind_game_with(jokers: Vec<Jokers>, stage: Stage) -> Game {
    let mut game = Game::new(Config::new());
    game.stage = stage;
    game.blind = Some(Blind::Small);
    game.available = Available::from_cards(vec![
        (Card::new(Value::Ace, Suit::Heart), false),
        (Card::new(Value::King, Suit::Club), false),
    ]);
    game.deck = Deck::new();
    game.jokers = jokers;
    game
}

pub(crate) fn open_pack_game(contents: Vec<PackContent>) -> Game {
    let mut game = blind_game();
    game.stage = Stage::PackOpen();
    game.open_pack = Some(OpenPackState {
        contents,
        picks_remaining: 1,
        description: "test pack".to_string(),
    });
    game
}
