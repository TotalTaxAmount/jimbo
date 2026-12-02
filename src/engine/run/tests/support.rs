use std::{
    fs,
    path::{Path, PathBuf},
};

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    deck::Deck,
    joker::Jokers,
};

use super::super::*;
pub(crate) use crate::test_support::{
    exploration_shop_game, joker_offer, shop_game, temp_path, tiny_micro, tiny_search,
};

pub(crate) fn temp_log_path() -> PathBuf {
    temp_path("run-transition")
}

pub(crate) fn shop_action(game: &Game) -> Option<MacroAction> {
    Macro::default().shop_action(game)
}

pub(crate) fn logged_records(path: &Path) -> Vec<serde_json::Value> {
    fs::read_to_string(path)
        .expect("read log")
        .lines()
        .map(|line| serde_json::from_str(line).expect("valid JSONL"))
        .collect()
}

pub(crate) fn blind_setup_game(joker: Jokers) -> Game {
    let mut game = Game::new(GameConfig::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.available = Available::from_cards(vec![
        (Card::new(Value::Two, Suit::Club), false),
        (Card::new(Value::King, Suit::Heart), false),
    ]);
    game.deck = Deck::new();
    game.jokers = vec![joker];
    game.effect_registry
        .register_jokers(game.jokers.clone(), &game.clone());
    game.plays = 4;
    game.discards_remaining = game.discards_per_round();
    game
}
