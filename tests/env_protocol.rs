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

fn probes(messages: &[Value]) -> Vec<&Value> {
    messages
        .iter()
        .filter(|message| message["type"] == "probes")
        .flat_map(|message| message["probes"].as_array().expect("probes array").iter())
        .collect()
}

/// A scripted exchange that probes action 0 before every decision and then
/// still sends a normal action line.
fn probe_zero_then_action_input(rounds: usize) -> String {
    let mut input = String::new();
    for _ in 0..rounds {
        input.push_str("{\"probe\":[0]}\n");
        input.push_str("{\"action_index\":0}\n");
    }
    input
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
    let start = messages.first().expect("start");
    assert_eq!(start["type"], "start");
    assert_eq!(start["deck"], "Red");
    assert_eq!(start["stake"], "White");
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
fn start_message_reports_the_selected_deck_and_stake() {
    let dir = temp_dir("setup");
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
            "--max-steps",
            "0",
            "--deck",
            "blue deck",
            "--stake",
            "red",
        ],
        None,
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let messages = messages(&output);
    let start = messages.first().expect("start");
    assert_eq!(start["type"], "start");
    assert_eq!(start["deck"], "Blue");
    assert_eq!(start["stake"], "Red");
    assert_eq!(done(&messages)["end_reason"], "step_cap");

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
fn a_probe_of_all_legal_actions_predicts_each_next_state_without_consuming_the_decision() {
    let dir = temp_dir("probe-all");
    let config = tiny_config(&dir);
    let mut input = String::from("{\"probe\":[0,1]}\n{\"action_index\":0}\n");
    for _ in 0..30 {
        input.push_str("{\"action_index\":0}\n");
    }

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
            "30",
        ],
        Some(&input),
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let messages = messages(&output);
    let responses: Vec<&Value> = messages
        .iter()
        .filter(|message| message["type"] == "probes")
        .collect();
    assert_eq!(responses.len(), 1, "one response per probe request");
    let list = responses[0]["probes"].as_array().expect("probes array");
    assert_eq!(list.len(), 2, "one probe per requested legal index");
    for (index, probe) in list.iter().enumerate() {
        assert_eq!(probe["action_index"], index);
        assert!(probe["done"].is_boolean());
        assert!(probe["stage"].is_string());
        assert_eq!(probe["ante"], 1);
        assert!(probe.get("observation").is_some());
        assert!(probe.get("micro_context").is_some());
        assert!(probe.get("win").is_some());
        assert!(probe.get("final_ante").is_some());
        assert!(probe.get("end_reason").is_some());
        let legal = probe["legal_actions"]
            .as_array()
            .expect("probe legal actions");
        let mask = probe["legal_mask"]
            .as_array()
            .expect("probe legal mask");
        assert_eq!(mask.len(), legal.len());
        assert!(mask.iter().all(|value| value == 1));
    }

    // SelectBlind enters the blind; the probe must run the same Micro loop and
    // stop at the next macro stage with its Micro context.
    let select = &list[0];
    assert_eq!(select["done"], false);
    assert_eq!(select["stage"], "post_blind");
    assert_eq!(select["observation"]["stage"], "post_blind");
    assert_eq!(
        select["observation"]["micro_context"], select["micro_context"],
        "the top-level copy mirrors the observation context"
    );
    assert_eq!(
        select["observation"]["micro_context"]["last_blind"]["blind"],
        "small"
    );
    assert_eq!(
        select["observation"]["micro_context"]["last_blind"]["cleared"],
        true
    );
    assert!(select["win"].is_null());
    assert!(select["final_ante"].is_null());
    assert!(select["end_reason"].is_null());

    // SkipBlind stays at a macro decision stage with the pre-existing context.
    let skip = &list[1];
    assert_eq!(skip["done"], false);
    assert_eq!(skip["stage"], "pre_blind");
    assert!(skip["observation"].is_object());
    assert!(skip["micro_context"].is_object());

    // The main run still accepted the normal action afterwards and advanced.
    let decisions: Vec<&Value> = messages
        .iter()
        .filter(|message| message["type"] == "decision")
        .collect();
    assert!(
        decisions.len() > 1,
        "the unprobed run must continue to another decision"
    );
    assert!(decisions[1]["step"].as_u64().expect("step") > 0);
    assert!(done(&messages)["steps"].as_u64().expect("steps") > 0);

    fs::remove_dir_all(dir).ok();
}

#[test]
fn a_probe_that_ends_the_run_reports_terminal_fields() {
    let dir = temp_dir("probe-terminal");
    let config = tiny_config(&dir);
    let config = config.to_str().expect("path");

    // Action 0 selects the next blind at every PreBlind decision. With these
    // seeds and the tiny Micro config, that speculation reaches the final
    // blind and terminates inside the probe: seed 1 wins, seed 2 loses.
    for (seed, win, reason) in [("1", true, "win"), ("2", false, "lose")] {
        let input = probe_zero_then_action_input(60);
        let output = run_env(
            &[
                "--seed",
                seed,
                "--ante-cap",
                "1",
                "--config",
                config,
                "--policy",
                "external",
                "--max-steps",
                "100",
            ],
            Some(&input),
        );
        assert!(
            output.status.success(),
            "seed {seed} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let messages = messages(&output);
        let terminal: Vec<&Value> = probes(&messages)
            .into_iter()
            .filter(|probe| probe["done"] == true)
            .collect();
        assert!(
            !terminal.is_empty(),
            "seed {seed} should produce at least one terminal probe"
        );
        for probe in terminal {
            assert_eq!(probe["action_index"], 0);
            assert_eq!(probe["stage"], "end");
            assert_eq!(probe["win"], win);
            assert_eq!(probe["final_ante"], 1);
            assert_eq!(probe["end_reason"], reason);
            assert!(probe["observation"].is_null());
            assert!(probe["micro_context"].is_null());
            assert!(probe["legal_actions"].as_array().unwrap().is_empty());
        }
    }

    fs::remove_dir_all(dir).ok();
}

#[test]
fn a_probe_that_reaches_the_step_cap_reports_the_harness_end() {
    let dir = temp_dir("probe-step-cap");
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
        Some("{\"probe\":[0]}\n{\"action_index\":0}\n"),
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let messages = messages(&output);
    let list = probes(&messages);
    assert_eq!(list.len(), 1);
    let probe = &list[0];
    assert_eq!(probe["done"], true);
    assert_eq!(probe["stage"], "blind");
    assert_eq!(probe["win"], false);
    assert_eq!(probe["final_ante"], 1);
    assert_eq!(probe["end_reason"], "step_cap");
    assert!(probe["observation"].is_null());
    assert!(probe["micro_context"].is_null());

    // The main action lands on the identical harness end.
    let done = done(&messages);
    assert_eq!(done["end_reason"], "step_cap");
    assert_eq!(done["steps"], 1);

    fs::remove_dir_all(dir).ok();
}

#[test]
fn probes_do_not_mutate_the_main_run() {
    let dir = temp_dir("probe-nomutate");
    let config = tiny_config(&dir);
    let config = config.to_str().expect("path");
    let args = [
        "--seed",
        "1",
        "--ante-cap",
        "1",
        "--config",
        config,
        "--policy",
        "external",
        "--max-steps",
        "30",
    ];

    let control = run_env(&args, Some(&"{\"action_index\":0}\n".repeat(60)));
    let probed = run_env(&args, Some(&probe_zero_then_action_input(60)));
    assert!(
        control.status.success(),
        "control stderr: {}",
        String::from_utf8_lossy(&control.stderr)
    );
    assert!(
        probed.status.success(),
        "probed stderr: {}",
        String::from_utf8_lossy(&probed.stderr)
    );

    let run_messages = |output: &Output| -> Vec<Value> {
        messages(output)
            .into_iter()
            .filter(|message| message["type"] == "decision" || message["type"] == "done")
            .collect()
    };
    assert_eq!(
        run_messages(&probed),
        run_messages(&control),
        "probing must leave the main decision stream unchanged"
    );

    fs::remove_dir_all(dir).ok();
}

#[test]
fn invalid_probe_indices_are_protocol_errors() {
    let dir = temp_dir("probe-invalid");
    let config = tiny_config(&dir);
    let config = config.to_str().expect("path");
    let args = [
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
    ];

    for (input, expected) in [
        ("{\"probe\":[999]}\n", "out of range"),
        ("{\"probe\":[0,0,0]}\n", "only 2 are legal"),
    ] {
        let output = run_env(&args, Some(input));
        assert!(!output.status.success(), "invalid probe must exit nonzero");
        let messages = messages(&output);
        let last = messages.last().expect("error message");
        assert_eq!(last["type"], "error");
        assert!(
            last["message"]
                .as_str()
                .expect("message")
                .contains(expected),
            "{last}"
        );
    }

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
fn blind_without_macro_actions_goes_straight_to_micro() {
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
    let blind_decisions: Vec<&Value> = decisions
        .iter()
        .copied()
        .filter(|message| message["stage"] == "blind")
        .collect();
    assert_eq!(
        blind_decisions.len(),
        1,
        "a blind with no sell/use still offers one ContinueBlind decision"
    );
    let legal = blind_decisions[0]["legal_actions"]
        .as_array()
        .expect("legal actions");
    assert_eq!(legal.len(), 1);
    assert_eq!(legal[0]["key"], "continue_blind");
    assert_eq!(blind_decisions[0]["step"], 0);
    assert!(decisions.len() > 1, "Micro should advance past the blind");
    assert_eq!(decisions[1]["stage"], "post_blind");
    assert!(
        decisions[1]["step"].as_u64().unwrap_or(0) > 0,
        "Micro owns the blind after ContinueBlind"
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
