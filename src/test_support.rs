//! Shared test fixtures for the root crate.

use balatro_rs::{config::Config, game::Game, stage::Stage};

pub(crate) fn shop_game(money: usize) -> Game {
    let mut game = Game::new(Config::new());
    game.money = money;
    game.stage = Stage::Shop();
    game
}
