use std::fs;

use super::super::*;
use super::*;
use crate::engine::macros::logging::{MicroConfigSummary, MicroOutcome};

#[test]
fn logged_run_writes_shop_blind_and_terminal_records() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = new_run(0x5EED, 1);
    // Start in the shop so the simple policy leaves it immediately.
    game.stage = Stage::Shop();

    let outcome = play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "test-run".to_string(),
            seed: 0x5EED,
        }),
        |game, _intent| {
            game.stage = Stage::End(End::Lose);
            Ok(Some(MicroSummary {
                action: "play".to_string(),
                intent: None,
                predicted: Some(120.0),
                p_clear: Some(0.5),
                expected_cash: Some(3.0),
                config: MicroConfigSummary {
                    worlds: 1,
                    risk_epsilon: 0.0,
                    recursive_depth: 0,
                    search_budget_ms: None,
                    fast_scoring: true,
                },
                outcome: MicroOutcome {
                    cleared_blind: false,
                    lost_run: true,
                    score_delta: None,
                    money_delta: 0,
                    margin: None,
                },
            }))
        },
    )
    .expect("logged run");
    assert_eq!(outcome.end, RunEnd::Lose);
    assert!(outcome.steps > 0);

    logger.flush().expect("flush");
    drop(logger);

    let lines: Vec<String> = fs::read_to_string(&path)
        .expect("read log")
        .lines()
        .map(str::to_string)
        .collect();
    assert!(!lines.is_empty());
    let records: Vec<serde_json::Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("valid JSONL"))
        .collect();
    assert!(
        records
            .iter()
            .all(|record| record["schema_version"] == crate::engine::macros::logging::SCHEMA_VERSION)
    );
    assert!(
        records
            .iter()
            .all(|record| record["next_observation"].is_object()),
        "every executed step must carry a next observation"
    );

    assert!(
        records.iter().all(|record| record["exploratory"] == false),
        "policy and Micro records must not be labeled exploratory"
    );
    assert!(
        records.iter().all(|record| record.get("search").is_none()),
        "plain heuristic runs must not carry search targets"
    );

    let shop = records
        .iter()
        .find(|record| record["stage"] == "shop")
        .expect("shop record");
    assert_eq!(shop["chosen_action"], "LeaveShop");
    assert!(shop["chosen_action_index"].is_u64());
    assert_eq!(shop["next_observation"]["stage"], "pre_blind");

    let blind = records
        .iter()
        .find(|record| record["stage"] == "blind")
        .expect("blind record");
    assert_eq!(blind["micro"]["action"], "play");
    assert_eq!(blind["micro"]["p_clear"], 0.5);
    assert_eq!(blind["next_observation"]["stage"], "end");

    let terminal = records.last().expect("terminal record");
    assert_eq!(terminal["done"], true);
    assert_eq!(terminal["win"], false);
    assert_eq!(terminal["reward"], -1.0);
    assert_eq!(terminal["final_ante"], 1);
    assert_eq!(terminal["end_reason"], "lose");
    assert_eq!(terminal["ante_cap"], 1);
    assert!(
        terminal.get("won_game").is_none(),
        "a cap-1 run cannot establish the real game win"
    );

    fs::remove_file(path).ok();
}
#[test]
fn cleared_blind_feedback_reaches_the_next_shop_observation() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = new_run(0x5EED, 1);
    // Start in the shop so the simple policy leaves it immediately.
    game.stage = Stage::Shop();
    let mut blind_count = 0usize;

    play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "micro-context".to_string(),
            seed: 0x5EED,
        }),
        |game, _intent| {
            blind_count += 1;
            let config = MicroConfigSummary {
                worlds: 1,
                risk_epsilon: 0.0,
                recursive_depth: 0,
                search_budget_ms: None,
                fast_scoring: true,
            };
            if blind_count == 1 {
                game.stage = Stage::PostBlind();
                Ok(Some(MicroSummary {
                    action: "play".to_string(),
                    intent: None,
                    predicted: Some(50.0),
                    p_clear: Some(1.0),
                    expected_cash: Some(3.0),
                    config,
                    outcome: MicroOutcome {
                        cleared_blind: true,
                        lost_run: false,
                        score_delta: None,
                        money_delta: 0,
                        margin: Some(10.0),
                    },
                }))
            } else {
                game.stage = Stage::End(End::Lose);
                Ok(Some(MicroSummary {
                    action: "play".to_string(),
                    intent: None,
                    predicted: None,
                    p_clear: Some(0.0),
                    expected_cash: Some(0.0),
                    config,
                    outcome: MicroOutcome {
                        cleared_blind: false,
                        lost_run: true,
                        score_delta: None,
                        money_delta: 0,
                        margin: None,
                    },
                }))
            }
        },
    )
    .expect("logged run");

    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    let blind = records
        .iter()
        .find(|record| record["stage"] == "blind")
        .expect("first blind record");
    assert!(
        blind["observation"]["micro_context"]["current_blind"].is_null(),
        "the first blind has no prior estimate to show"
    );
    assert!(
        blind["observation"]["micro_context"]["last_blind"].is_null(),
        "blind stages never mix in the previous blind"
    );

    let next = &blind["next_observation"];
    assert_eq!(next["stage"], "post_blind");
    let last = &next["micro_context"]["last_blind"];
    assert_eq!(last["cleared"], true);
    assert_eq!(last["p_clear"], 1.0);
    assert_eq!(last["expected_cash"], 3.0);
    assert_eq!(last["margin"], 10.0);
    assert_eq!(last["ante"], 1);
    assert_eq!(last["blind"], "small");
    assert!(next["micro_context"]["current_blind"].is_null());

    let shop = records
        .iter()
        .find(|record| {
            record["stage"] == "shop"
                && record["observation"]["micro_context"]["last_blind"]["cleared"] == true
        })
        .expect("a shop after the clear sees the feedback");
    assert_eq!(
        shop["observation"]["micro_context"]["last_blind"]["margin"],
        10.0
    );
    assert!(shop["observation"]["micro_context"]["current_blind"].is_null());

    fs::remove_file(path).ok();
}

#[test]
fn terminal_win_is_not_flipped_by_micro_loss_telemetry() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = new_run(0x5EED, 1);
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);

    let outcome = play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "telemetry-win".to_string(),
            seed: 0x5EED,
        }),
        |game, _intent| {
            // The simulator says the run won, but nested Micro telemetry
            // reports a loss. The terminal record must follow the game state.
            game.stage = Stage::End(End::Win);
            Ok(Some(MicroSummary {
                action: "play".to_string(),
                intent: None,
                predicted: Some(1.0),
                p_clear: Some(1.0),
                expected_cash: Some(0.0),
                config: MicroConfigSummary {
                    worlds: 1,
                    risk_epsilon: 0.0,
                    recursive_depth: 0,
                    search_budget_ms: None,
                    fast_scoring: true,
                },
                outcome: MicroOutcome {
                    cleared_blind: false,
                    lost_run: true,
                    score_delta: None,
                    money_delta: 0,
                    margin: None,
                },
            }))
        },
    )
    .expect("logged run");

    assert_eq!(outcome.end, RunEnd::Win);
    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    let terminal = records.last().expect("terminal record");
    assert_eq!(terminal["done"], true);
    assert_eq!(terminal["win"], true);
    assert_eq!(terminal["reward"], 1.0);
    assert_eq!(terminal["end_reason"], "win");
    fs::remove_file(&path).ok();
}
