use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    deck::Deck,
    joker::{Jokers, TheJoker},
    shop::ShopOffer,
};

use super::super::*;
pub(crate) use crate::test_support::shop_game;
use crate::{config::MicroConfig, engine::macros::SearchConfig, engine::micro::Micro};

pub(crate) fn tiny_micro() -> Micro {
    Micro::with_config(MicroConfig {
        worlds: 1,
        recursive_depth: 0,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        top_plays: 1,
        joint_candidates: 0,
        rank_candidates: 0,
        root_candidates: 1,
        next_rank_actions: 0,
        parallel: false,
        ..MicroConfig::default()
    })
}
pub(crate) fn tiny_search(rollouts: usize) -> SearchConfig {
    SearchConfig {
        rollouts_per_action: rollouts,
        max_actions: 64,
        max_steps: 2,
        common_random_numbers: true,
        parallel: false,
        ..SearchConfig::default()
    }
}
static NEXT_LOG: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn temp_log_path() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let unique = NEXT_LOG.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "jimbo-run-transition-{}-{nanos}-{unique}.jsonl",
        std::process::id()
    ))
}
pub(crate) fn joker_offer(cost: usize) -> ShopOffer<Jokers> {
    ShopOffer::with_cost(Jokers::TheJoker(TheJoker::default()), cost, false)
}
pub(crate) fn shop_action(game: &Game) -> Option<MacroAction> {
    Macro::default().shop_action(game)
}
pub(crate) fn exploration_shop_game(seed: u64) -> Game {
    let mut game = new_run(seed, 1);
    game.stage = Stage::Shop();
    game.money = 20;
    game.reroll_cost = 3;
    game.jokers.push(Jokers::TheJoker(TheJoker::default()));
    game.shop.jokers.push(joker_offer(4));
    game.shop.jokers.push(joker_offer(5));
    game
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
