//! Shared test fixtures for the root crate.

use std::{
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use balatro_rs::{
    config::Config,
    game::Game,
    joker::{Jokers, TheJoker},
    shop::ShopOffer,
    stage::Stage,
};

use crate::{
    config::MicroConfig,
    engine::{macros::SearchConfig, micro::Micro, run::new_run},
};

static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn shop_game(money: usize) -> Game {
    let mut game = Game::new(Config::new());
    game.money = money;
    game.stage = Stage::Shop();
    game
}

pub(crate) fn joker_offer(cost: usize) -> ShopOffer<Jokers> {
    ShopOffer::with_cost(Jokers::TheJoker(TheJoker::default()), cost, false)
}

/// A shop reached from a seeded run, with one affordable Joker offer.
pub(crate) fn seeded_shop_game(seed: u64) -> Game {
    let mut game = new_run(seed, 1);
    game.stage = Stage::Shop();
    game.money = 20;
    game.reroll_cost = 3;
    game.shop.jokers.push(joker_offer(4));
    game
}

/// A shop with an owned Joker and two offers, used by exploration tests.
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

/// Smallest useful Micro configuration: one world, no recursive search.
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

/// Small search configuration for run-loop tests.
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

/// Unique `.jsonl` path for a transition-log test.
pub(crate) fn temp_path(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let unique = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "jimbo-test-{label}-{}-{nanos}-{unique}.jsonl",
        std::process::id()
    ))
}

/// Unique directory path for a fixture test.
pub(crate) fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let unique = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "jimbo-test-{label}-{}-{nanos}-{unique}",
        std::process::id()
    ))
}
