//! End-to-end tests for the `jimbo-env` stepping protocol.
//!
//! These spawn the real binary, so they cover CLI parsing, stdout framing, and
//! the blind/Micro split in addition to the protocol objects.

use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use balatro_rs::stage::{Blind, Stage};
use jimbo::engine::{
    MacroAction,
    fixture::RunFixture,
    macros::{legal_action_records, legal_macro_actions},
    run::new_run,
};
use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_jimbo-env");

const TINY_CONFIG: &str = "\
micro:
  worlds: 1
  recursive_depth: 0
  search_budget_ms: 0
  top_plays: 1
  order_budget_ms: 0
  joint_budget_ms: 0
  joint_max_evals: 100
  joint_candidates: 0
  rank_candidates: 0
  root_candidates: 1
  next_rank_actions: 0
  parallel: false
";

static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let unique = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "jimbo-env-test-{label}-{}-{nanos}-{unique}",
        std::process::id()
    ))
}

fn tiny_config(dir: &PathBuf) -> PathBuf {
    fs::create_dir_all(dir).expect("temp dir");
    let path = dir.join("bench.yaml");
    fs::write(&path, TINY_CONFIG).expect("write config");
    path
}

fn run_env(args: &[&str], stdin: Option<&str>) -> Output {
    let mut command = Command::new(BIN);
    command
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin.is_some() {
        command.stdin(Stdio::piped());
    } else {
        command.stdin(Stdio::null());
    }
    let mut child = command.spawn().expect("spawn jimbo-env");
    if let Some(input) = stdin {
        let mut pipe = child.stdin.take().expect("piped stdin");
        pipe.write_all(input.as_bytes()).expect("write stdin");
        drop(pipe);
    }
    child.wait_with_output().expect("wait for jimbo-env")
}

fn messages(output: &Output) -> Vec<Value> {
    let stdout = String::from_utf8(output.stdout.clone()).expect("utf-8 stdout");
    stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
        .collect()
}

fn done(messages: &[Value]) -> &Value {
    messages
        .iter()
        .find(|message| message["type"] == "done")
        .expect("done message")
}

fn decision(messages: &[Value], index: usize) -> &Value {
    messages
        .iter()
        .filter(|message| message["type"] == "decision")
        .nth(index)
        .expect("decision message")
}

#[test]
fn heuristic_policy_reaches_a_done_with_a_legal_end_reason() {
    let dir = temp_dir("heuristic");
    let config = tiny_config(&dir);

    let output = run_env(
        &[
            "--seed",
            "1",
            "--ante-cap",
            "1",
            "--config",
            config.to_str().expect("path"),
            "--policy",
            "heuristic",
        ],
        None,
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let messages = messages(&output);
    assert_eq!(messages.first().expect("start")["type"], "start");
    assert!(
        messages.iter().all(|message| message["type"] != "decision"),
        "the heuristic policy must not ask for external decisions"
    );

    let done = done(&messages);
    assert!(done["steps"].as_u64().expect("steps") > 0);
    let end_reason = done["end_reason"].as_str().expect("end reason");
    assert!(
        matches!(end_reason, "win" | "lose" | "step_cap"),
        "unexpected end reason {end_reason}"
    );
    assert_eq!(done["win"], end_reason == "win");
    assert!(done["final_ante"].as_u64().expect("final ante") >= 1);

    fs::remove_dir_all(dir).ok();
}

#[test]
fn external_policy_executes_a_legal_action_and_rejects_an_invalid_index() {
    let dir = temp_dir("external");
    let config = tiny_config(&dir);
    let config = config.to_str().expect("path");

    let output = run_env(
        &[
            "--seed",
            "1",
            "--ante-cap",
            "1",
            "--config",
            config,
            "--policy",
            "external",
            "--max-steps",
            "1",
        ],
        Some("{\"action_index\":0}\n"),
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let valid_messages = messages(&output);
    let first_decision = decision(&valid_messages, 0);
    assert_eq!(first_decision["step"], 0);
    assert_eq!(first_decision["legal_actions"][0]["index"], 0);
    let done = done(&valid_messages);
    assert_eq!(done["end_reason"], "step_cap");
    assert_eq!(done["steps"], 1);
    assert_eq!(done["win"], false);

    let output = run_env(
        &[
            "--seed",
            "1",
            "--ante-cap",
            "1",
            "--config",
            config,
            "--policy",
            "external",
            "--max-steps",
            "1",
        ],
        Some("{\"action_index\":999}\n"),
    );
    assert!(!output.status.success(), "invalid index must exit nonzero");
    let invalid_messages = messages(&output);
    let last = invalid_messages.last().expect("error message");
    assert_eq!(last["type"], "error");
    assert!(
        last["message"]
            .as_str()
            .expect("message")
            .contains("out of range"),
        "{last}"
    );

    fs::remove_dir_all(dir).ok();
}

#[test]
fn decision_carries_the_training_observation_legal_actions_and_micro_context() {
    let dir = temp_dir("observation");
    let config = tiny_config(&dir);

    let output = run_env(
        &[
            "--seed",
            "1",
            "--ante-cap",
            "1",
            "--config",
            config.to_str().expect("path"),
            "--policy",
            "external",
            "--max-steps",
            "1",
        ],
        Some("{\"action_index\":0}\n"),
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let messages = messages(&output);
    let first_decision = decision(&messages, 0);

    let observation = &first_decision["observation"];
    assert_eq!(observation["schema_name"], "jimbo.macro.observation");
    assert_eq!(observation["stage"], first_decision["stage"]);
    assert_eq!(observation["stage"], "pre_blind");
    assert_eq!(observation["ante"], first_decision["ante"]);
    assert!(observation["micro_context"].is_object());
    assert!(first_decision["micro_context"].is_object());

    // The emitted legal list is exactly the existing record type for this
    // deterministic start state, including indices, keys, and serialized
    // actions.
    let game = new_run(1, 1);
    let expected = legal_action_records(&legal_macro_actions(&game));
    assert_eq!(
        first_decision["legal_actions"],
        serde_json::to_value(expected).expect("records")
    );
    let legal_len = first_decision["legal_actions"]
        .as_array()
        .expect("legal actions")
        .len();
    let mask = first_decision["legal_mask"].as_array().expect("legal mask");
    assert_eq!(mask.len(), legal_len);
    assert!(mask.iter().all(|value| value == 1));
    assert_eq!(
        first_decision["legal_actions"][0]["key"],
        "select_blind:small"
    );

    fs::remove_dir_all(dir).ok();
}

#[test]
fn blind_stages_are_handled_by_micro_and_never_emitted_as_decisions() {
    let dir = temp_dir("blind");
    let config = tiny_config(&dir);
    let fixture_path = dir.join("blind-start.json");

    let mut game = new_run(0x5EED, 1);
    MacroAction::SelectBlind(game.next_blind())
        .execute_sim(&mut game)
        .expect("select the small blind");
    assert!(matches!(game.stage, Stage::Blind(Blind::Small)));
    RunFixture::from_game("blind-start", 0x5EED, 1, game, "env test")
        .save(&fixture_path)
        .expect("save fixture");

    let responses = "{\"action_index\":0}\n".repeat(200);
    let output = run_env(
        &[
            "--fixture",
            fixture_path.to_str().expect("path"),
            "--config",
            config.to_str().expect("path"),
            "--policy",
            "external",
            "--max-steps",
            "8",
        ],
        Some(&responses),
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let messages = messages(&output);

    let decisions: Vec<&Value> = messages
        .iter()
        .filter(|message| message["type"] == "decision")
        .collect();
    assert!(
        decisions.iter().all(|message| message["stage"] != "blind"),
        "blind decisions belong to Micro, not the external policy"
    );
    assert!(
        decisions
            .iter()
            .all(|message| message["step"].as_u64().unwrap_or(0) > 0),
        "the starting blind is consumed internally before any decision is emitted"
    );
    let done = done(&messages);
    assert_eq!(done["end_reason"], "step_cap");
    assert_eq!(done["steps"], 8, "Micro advanced the blind internally");

    fs::remove_dir_all(dir).ok();
}

#[test]
fn fixture_mode_starts_from_the_fixture_state_and_uses_its_seed_and_cap() {
    let dir = temp_dir("fixture");
    let config = tiny_config(&dir);
    let fixture_path = dir.join("shop-start.json");

    let seed = 0xABCD_1234;
    let mut game = new_run(seed, 3);
    game.stage = Stage::Shop();
    RunFixture::from_game("shop-start", seed, 3, game, "env test")
        .save(&fixture_path)
        .expect("save fixture");
    let path_text = fixture_path.display().to_string();

    let output = run_env(
        &[
            "--seed",
            "1",
            "--ante-cap",
            "8",
            "--fixture",
            &path_text,
            "--config",
            config.to_str().expect("path"),
            "--policy",
            "external",
            "--max-steps",
            "1",
        ],
        Some("{\"action_index\":0}\n"),
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let messages = messages(&output);

    let start = messages.first().expect("start");
    assert_eq!(start["type"], "start");
    assert_eq!(start["seed"], seed);
    assert_eq!(start["ante_cap"], 3, "the fixture cap wins over --ante-cap");
    assert_eq!(start["fixture"], path_text);

    let first_decision = decision(&messages, 0);
    assert_eq!(first_decision["stage"], "shop");
    assert_eq!(first_decision["observation"]["stage"], "shop");
    let done = done(&messages);
    assert_eq!(done["end_reason"], "step_cap");
    assert_eq!(done["final_ante"], 1);

    fs::remove_dir_all(dir).ok();
}

#[test]
fn complete_protocol_lines_are_compact_single_line_json_objects() {
    let dir = temp_dir("framing");
    let config = tiny_config(&dir);
    let output = run_env(
        &[
            "--seed",
            "2",
            "--ante-cap",
            "1",
            "--config",
            config.to_str().expect("path"),
            "--policy",
            "heuristic",
            "--max-steps",
            "1",
        ],
        None,
    );
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    for line in stdout.lines() {
        assert!(line.starts_with('{'), "each protocol line is an object");
        assert!(!line.contains('\r'), "protocol lines use plain LF endings");
        let value: Value = serde_json::from_str(line).expect("JSON line");
        assert!(value.is_object());
        assert!(
            matches!(
                value["type"].as_str(),
                Some("start") | Some("decision") | Some("done") | Some("error")
            ),
            "unexpected protocol type {value}"
        );
    }
    assert!(stdout.ends_with('\n'));
    let messages: Vec<Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON line"))
        .collect();
    assert_eq!(done(&messages)["end_reason"], "step_cap");

    fs::remove_dir_all(dir).ok();
}
