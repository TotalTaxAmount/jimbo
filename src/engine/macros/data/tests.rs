use std::{
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    deck::Deck,
    game::Game,
    stage::{Blind, Stage},
};

use super::*;
use crate::engine::macros::actions::legal_macro_actions;

static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);

fn temp_path(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let unique = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "jimbo-transition-{label}-{}-{nanos}-{unique}.jsonl",
        std::process::id()
    ))
}

fn shop_game() -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Shop();
    game.money = 10;
    game
}

fn hidden_hand_game() -> Game {
    let hidden = Card::new(Value::Ace, Suit::Heart);
    let visible = Card::new(Value::Two, Suit::Club);
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.deck = Deck::new();
    game.available = Available::from_cards(vec![(hidden, false), (visible, false)]);
    game.hide_card(hidden.id);
    game
}

fn read_lines(path: &Path) -> Vec<String> {
    fs::read_to_string(path)
        .expect("read log")
        .lines()
        .map(str::to_string)
        .collect()
}

#[test]
fn logger_writes_one_valid_json_object_per_line() {
    let path = temp_path("basic");
    let game = shop_game();
    let observation = MacroObservation::from_game(&game);
    let legal = legal_macro_actions(&game);
    let chosen_index = legal
        .iter()
        .position(|action| *action == MacroAction::LeaveShop);
    let mut record = TransitionRecord::new("run-0", 0x1234, 7, observation, legal);
    record.chosen_action = Some(MacroAction::LeaveShop);
    record.chosen_action_index = chosen_index;

    let mut logger = TransitionLogger::create(&path).expect("create log");
    logger.append(&record).expect("append");
    logger.flush().expect("flush");
    drop(logger);

    let lines = read_lines(&path);
    assert_eq!(lines.len(), 1);
    let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
    assert_eq!(value["schema_version"], SCHEMA_VERSION);
    assert_eq!(value["schema_name"], SCHEMA_NAME);
    assert_eq!(value["stage"], "shop");
    assert_eq!(value["chosen_action"], "LeaveShop");
    assert!(
        value["legal_actions"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );
    assert_eq!(value["reward"], 0.0);
    assert_eq!(value["done"], false);

    fs::remove_file(path).ok();
}

#[test]
fn terminal_record_carries_outcome_and_final_ante() {
    let path = temp_path("terminal");
    let game = shop_game();
    let mut record = TransitionRecord::new(
        "run-0",
        42,
        99,
        MacroObservation::from_game(&game),
        legal_macro_actions(&game),
    );
    record.done = true;
    record.win = Some(false);
    record.reward = -1.0;
    record.final_ante = Some(8);
    record.end_reason = Some("lose".to_string());
    record.ante_cap = Some(8);
    record.won_game = Some(false);

    let mut logger = TransitionLogger::create(&path).expect("create log");
    logger.append(&record).expect("append");
    logger.flush().expect("flush");
    drop(logger);

    let lines = read_lines(&path);
    let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
    assert_eq!(value["done"], true);
    assert_eq!(value["win"], false);
    assert_eq!(value["reward"], -1.0);
    assert_eq!(value["final_ante"], 8);
    assert_eq!(value["end_reason"], "lose");
    assert_eq!(value["ante_cap"], 8);
    assert_eq!(value["won_game"], false);

    fs::remove_file(path).ok();
}

#[test]
fn terminal_v5_labels_round_trip_through_jsonl() {
    let path = temp_path("v5-terminal");
    let game = shop_game();
    let mut record = TransitionRecord::new(
        "run-endless",
        42,
        120,
        MacroObservation::from_game(&game),
        legal_macro_actions(&game),
    );
    record.done = true;
    record.win = Some(false);
    record.reward = -1.0;
    record.final_ante = Some(9);
    record.end_reason = Some("lose".to_string());
    record.ante_cap = Some(10);
    record.won_game = Some(true);

    let mut logger = TransitionLogger::create(&path).expect("create log");
    logger.append(&record).expect("append");
    logger.flush().expect("flush");
    drop(logger);

    let lines = read_lines(&path);
    let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
    assert_eq!(value["schema_version"], 5);
    assert_eq!(value["win"], false);
    assert_eq!(value["final_ante"], 9);
    assert_eq!(value["ante_cap"], 10);
    assert_eq!(value["won_game"], true);

    let decoded: TransitionRecord = serde_json::from_str(&lines[0]).expect("deserialize");
    assert_eq!(decoded, record);

    fs::remove_file(path).ok();
}

#[test]
fn cap_one_win_keeps_cap_relative_win_and_omits_won_game() {
    let path = temp_path("v5-cap-one");
    let game = shop_game();
    let mut record = TransitionRecord::new(
        "run-smoke",
        1,
        2,
        MacroObservation::from_game(&game),
        legal_macro_actions(&game),
    );
    record.done = true;
    record.win = Some(true);
    record.reward = 1.0;
    record.final_ante = Some(1);
    record.end_reason = Some("win".to_string());
    record.ante_cap = Some(1);
    record.won_game = None;

    let mut logger = TransitionLogger::create(&path).expect("create log");
    logger.append(&record).expect("append");
    logger.flush().expect("flush");
    drop(logger);

    let lines = read_lines(&path);
    let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
    assert_eq!(value["win"], true);
    assert_eq!(value["ante_cap"], 1);
    assert!(
        value.get("won_game").is_none(),
        "a masked won_game must be omitted"
    );

    fs::remove_file(path).ok();
}

#[test]
fn version_four_records_deserialize_without_terminal_labels() {
    let game = shop_game();
    let mut record = TransitionRecord::new(
        "run-v4",
        7,
        3,
        MacroObservation::from_game(&game),
        legal_macro_actions(&game),
    );
    record.done = true;
    record.win = Some(false);
    record.reward = -1.0;
    record.final_ante = Some(8);
    record.end_reason = Some("lose".to_string());
    record.ante_cap = Some(8);
    record.won_game = Some(false);

    let mut value = serde_json::to_value(&record).expect("json value");
    value["schema_version"] = serde_json::json!(4);
    value.as_object_mut().expect("object").remove("ante_cap");
    value.as_object_mut().expect("object").remove("won_game");

    let decoded: TransitionRecord = serde_json::from_value(value).expect("v4 record");
    assert_eq!(decoded.schema_version, 4);
    assert_eq!(decoded.ante_cap, None);
    assert_eq!(decoded.won_game, None);
    assert_eq!(decoded.win, Some(false));
    assert_eq!(decoded.final_ante, Some(8));
}

#[test]
fn transition_round_trips_with_next_observation() {
    let before = shop_game();
    let after = hidden_hand_game();
    let mut record = TransitionRecord::new(
        "run-round-trip",
        11,
        4,
        MacroObservation::from_game(&before),
        legal_macro_actions(&before),
    );
    record.next_observation = Some(MacroObservation::from_game(&after));

    let line = record.to_json_line().expect("serialize");
    let decoded: TransitionRecord = serde_json::from_str(&line).expect("deserialize");
    assert_eq!(decoded, record);
    assert_eq!(decoded.schema_version, SCHEMA_VERSION);
    assert_eq!(
        decoded
            .next_observation
            .as_ref()
            .map(|observation| observation.stage.as_str()),
        Some("blind")
    );
}

#[test]
fn exploratory_round_trips_and_legacy_records_default_false() {
    let game = shop_game();
    let mut record = TransitionRecord::new(
        "run-exploratory",
        11,
        4,
        MacroObservation::from_game(&game),
        legal_macro_actions(&game),
    );
    record.chosen_action = Some(MacroAction::LeaveShop);
    record.exploratory = true;

    let line = record.to_json_line().expect("serialize");
    assert!(line.contains("\"exploratory\":true"));
    let decoded: TransitionRecord = serde_json::from_str(&line).expect("deserialize");
    assert!(decoded.exploratory);
    assert_eq!(decoded.schema_version, SCHEMA_VERSION);

    // Version-2 records had no `exploratory` field.
    let mut legacy: serde_json::Value = serde_json::from_str(&line).expect("json value");
    legacy["schema_version"] = serde_json::json!(2);
    legacy
        .as_object_mut()
        .expect("object")
        .remove("exploratory");
    let legacy: TransitionRecord = serde_json::from_value(legacy).expect("legacy record");
    assert_eq!(legacy.schema_version, 2);
    assert!(!legacy.exploratory);
}

fn sample_search_summary(legal: &[MacroAction], chosen: &MacroAction) -> SearchSummary {
    use crate::engine::macros::search::{
        ActionSearchStats, SearchConfig, SearchDecision, SearchSummary,
    };
    let config = SearchConfig {
        rollouts_per_action: 1,
        max_actions: legal.len(),
        ..SearchConfig::default()
    };
    let stats = legal
        .iter()
        .enumerate()
        .map(|(index, action)| ActionSearchStats {
            action: action.clone(),
            key: action.key(),
            legal_index: index,
            trials: 1,
            stage1_trials: 1,
            stage2_trials: 0,
            promoted: true,
            wins: usize::from(action == chosen),
            win_rate: f64::from(action == chosen),
            win_lower_bound: if action == chosen { 0.2 } else { 0.0 },
            mean_final_ante: 1.0,
            mean_final_ante_on_win: if action == chosen { 1.0 } else { 0.0 },
            game_wins: usize::from(action == chosen),
            game_win_rate: f64::from(action == chosen),
            game_win_lower_bound: if action == chosen { 0.2 } else { 0.0 },
            mean_final_ante_on_game_win: if action == chosen { 1.0 } else { 0.0 },
            final_antes: vec![1],
        })
        .collect();
    let decision = SearchDecision {
        chosen: chosen.clone(),
        stats,
        legal_action_count: legal.len(),
        ante_cap: 8,
    };
    SearchSummary::from_decision(&decision, true, &config)
}

#[test]
fn search_summary_round_trips_through_jsonl() {
    let path = temp_path("search");
    let game = shop_game();
    let legal = legal_macro_actions(&game);
    let mut record = TransitionRecord::new(
        "run-search",
        7,
        3,
        MacroObservation::from_game(&game),
        legal.clone(),
    );
    record.chosen_action = Some(MacroAction::LeaveShop);
    record.chosen_action_index = legal
        .iter()
        .position(|action| *action == MacroAction::LeaveShop);
    record.search = Some(sample_search_summary(&legal, &MacroAction::LeaveShop));

    let mut logger = TransitionLogger::create(&path).expect("create log");
    logger.append(&record).expect("append");
    logger.flush().expect("flush");
    drop(logger);

    let line = fs::read_to_string(&path).expect("read log");
    let decoded: TransitionRecord = serde_json::from_str(line.trim()).expect("deserialize");
    assert_eq!(decoded, record);
    assert_eq!(decoded.schema_version, SCHEMA_VERSION);
    let search = decoded.search.expect("search target");
    assert!(search.chosen_by_search);
    assert_eq!(search.chosen, MacroAction::LeaveShop);
    assert_eq!(search.legal_action_count, legal.len());
    assert_eq!(search.evaluated_action_count, legal.len());
    assert_eq!(search.stats.len(), legal.len());
    assert_eq!(
        search
            .stats
            .iter()
            .map(|stats| stats.legal_index)
            .collect::<Vec<_>>(),
        (0..legal.len()).collect::<Vec<_>>()
    );
    assert!(
        search
            .stats
            .iter()
            .all(|stats| stats.key == stats.action.key())
    );
    assert_eq!(search.ante_cap, 8);
    assert_eq!(search.config.game_win_ante, 8);
    let chosen_stats = search
        .stats
        .iter()
        .find(|stats| stats.action == MacroAction::LeaveShop)
        .expect("chosen action stats");
    assert_eq!(chosen_stats.game_wins, 1);
    assert_eq!(chosen_stats.game_win_rate, 1.0);
    assert_eq!(chosen_stats.game_win_lower_bound, 0.2);
    assert_eq!(chosen_stats.mean_final_ante_on_game_win, 1.0);

    fs::remove_file(path).ok();
}

#[test]
fn version_three_records_still_deserialize_without_search() {
    let game = shop_game();
    let record = TransitionRecord::new(
        "run-v3",
        3,
        1,
        MacroObservation::from_game(&game),
        legal_macro_actions(&game),
    );
    let mut value = serde_json::to_value(&record).expect("json value");
    assert!(
        value.get("search").is_none(),
        "plain heuristic records omit the optional search target"
    );
    value["schema_version"] = serde_json::json!(3);
    let decoded: TransitionRecord = serde_json::from_value(value).expect("v3 record");
    assert_eq!(decoded.schema_version, 3);
    assert!(decoded.search.is_none());
}

#[test]
fn sample_jsonl_deserializes_with_provenance() {
    let sample = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/transitions_v3_sample.jsonl"
    ));
    let records: Vec<TransitionRecord> = sample
        .lines()
        .map(|line| serde_json::from_str(line).expect("valid sample record"))
        .collect();
    assert_eq!(records.len(), 4);
    assert!(
        records
            .iter()
            .all(|record| record.schema_version == 3 && record.search.is_none()),
        "the committed v3 sample must stay readable as a pre-v4 record"
    );
    assert!(
        records
            .iter()
            .all(|record| record.ante_cap.is_none() && record.won_game.is_none()),
        "pre-v5 records must default the terminal v5 labels to None"
    );
    assert!(
        records
            .iter()
            .any(|record| record.exploratory && record.chosen_action.is_some()),
        "sample must contain an exploratory macro action"
    );
    assert!(
        records
            .iter()
            .any(|record| record.stage == "blind" && !record.exploratory),
        "blind Micro steps are never exploratory"
    );
    assert!(
        records
            .iter()
            .any(|record| record.done && record.end_reason.as_deref() == Some("lose")),
        "sample must contain a terminal record"
    );
    for record in records {
        if let Some(index) = record.chosen_action_index {
            assert!(
                index < record.legal_actions.len(),
                "chosen index outside the legal set"
            );
            assert_eq!(record.legal_actions[index].index, index);
        }
    }
}

#[test]
fn hidden_hand_identity_is_absent_from_both_observations() {
    let path = temp_path("hidden");
    let game = hidden_hand_game();
    let mut record = TransitionRecord::new(
        "run-hidden",
        7,
        1,
        MacroObservation::from_game(&game),
        legal_macro_actions(&game),
    );
    record.next_observation = Some(MacroObservation::from_game(&game));

    let mut logger = TransitionLogger::create(&path).expect("create log");
    logger.append(&record).expect("append");
    logger.flush().expect("flush");
    drop(logger);

    let text = fs::read_to_string(&path).expect("read");
    assert!(!text.contains("\"ace\""), "leaked rank: {text}");
    assert!(!text.contains("\"heart\""), "leaked suit: {text}");
    let value: serde_json::Value = serde_json::from_str(text.trim()).expect("valid JSON");
    assert_eq!(value["stage"], "blind");
    assert_eq!(value["observation"]["hidden_hand_count"], 1);
    assert_eq!(value["next_observation"]["hidden_hand_count"], 1);
    assert!(value["next_observation"]["hand"][0]["hidden"].as_bool() == Some(true));
    assert!(value["next_observation"]["hand"][0]["rank"].is_null());

    fs::remove_file(path).ok();
}

#[test]
fn step_cap_is_terminal_without_a_win_flag() {
    let path = temp_path("cap");
    let game = shop_game();
    let mut record = TransitionRecord::new(
        "run-cap",
        1,
        2,
        MacroObservation::from_game(&game),
        legal_macro_actions(&game),
    );
    record.done = true;
    record.win = None;
    record.reward = 0.0;
    record.final_ante = Some(1);
    record.end_reason = Some("step_cap".to_string());

    let mut logger = TransitionLogger::create(&path).expect("create log");
    logger.append(&record).expect("append");
    logger.flush().expect("flush");
    drop(logger);

    let lines = read_lines(&path);
    let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
    assert_eq!(value["done"], true);
    assert_eq!(value["end_reason"], "step_cap");
    assert!(value["win"].is_null());

    fs::remove_file(path).ok();
}
