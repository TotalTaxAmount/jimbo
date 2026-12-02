use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    stage::{Blind, Stage},
};

use super::*;
use crate::engine::run::new_run;

static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);

fn temp_dir() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let unique = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "jimbo-fixture-{}-{nanos}-{unique}",
        std::process::id()
    ))
}

fn blind_game(seed: u64) -> Game {
    let mut game = new_run(seed, 1);
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.available = Available::from_cards(
        [Card::new(Value::King, Suit::Heart)]
            .into_iter()
            .map(|card| (card, false))
            .collect(),
    );
    game
}

#[test]
fn fixture_round_trips_a_blind_state() {
    let dir = temp_dir();
    let path = dir.join("fixture.json");
    let game = blind_game(0x5EED);
    let fixture = RunFixture::from_game("round-trip", 0x5EED, 1, game, "unit test");
    fixture.save(&path).expect("save");

    let loaded = RunFixture::load(&path).expect("load");
    assert_eq!(loaded.name, "round-trip");
    assert_eq!(loaded.seed, 0x5EED);
    assert_eq!(loaded.ante, 1);
    assert_eq!(loaded.cap, 1);
    assert_eq!(loaded.notes, "unit test");
    assert_eq!(loaded.game.ante_current, fixture.game.ante_current);
    assert_eq!(loaded.game.stage, fixture.game.stage);
    assert_eq!(
        loaded.game.available.cards().len(),
        fixture.game.available.cards().len()
    );
    assert_eq!(loaded.game.jokers.len(), fixture.game.jokers.len());

    // A loaded fixture can keep progressing.
    assert!(!matches!(loaded.game.stage, Stage::End(_)));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn missing_fixture_reports_the_path() {
    let path = temp_dir().join("missing.json");
    let error = RunFixture::load(&path).expect_err("missing file");
    assert!(error.contains("read fixture"), "{error}");
    assert!(error.contains("missing.json"), "{error}");
}

#[test]
fn malformed_fixture_is_rejected() {
    let dir = temp_dir();
    fs::create_dir_all(&dir).expect("dir");
    let path = dir.join("bad.json");
    fs::write(&path, "{ not json").expect("write");
    let error = RunFixture::load(&path).expect_err("malformed");
    assert!(error.contains("parse fixture"), "{error}");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn terminal_or_inconsistent_fixtures_are_rejected() {
    let game = blind_game(1);
    let mut fixture = RunFixture::from_game("bad", 1, 1, game, "");
    fixture.ante = 2;
    fixture.cap = 2;
    assert!(fixture.validate().unwrap_err().contains("does not match"));
    fixture.ante = 1;
    fixture.cap = 1;

    let mut game = fixture.game.clone();
    game.stage = Stage::End(balatro_rs::stage::End::Win);
    fixture.game = game;
    assert!(fixture.validate().unwrap_err().contains("terminal"));
}
