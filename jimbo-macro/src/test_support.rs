//! Shared test fixtures for the macro crate.

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    deck::Deck,
    game::Game,
    pack::OpenPackState,
    pack::PackContent,
    stage::{Blind, Stage},
};

pub(crate) fn shop_game(money: usize) -> Game {
    let mut game = Game::new(Config::new());
    game.money = money;
    game.stage = Stage::Shop();
    game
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
