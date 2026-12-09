use std::fs;

use balatro_rs::{
    consumable::Consumable,
    joker::{Dna, Jokers, TheJoker, TradingCard},
    stage::Blind,
    tarot::Tarot,
};
use balatro_types::BossBlind;

use super::super::*;
use super::*;
use crate::engine::{
    macros::logging::{MicroConfigSummary, MicroOutcome},
    micro::Action as MicroAction,
};

#[test]
fn macro_intent_reaches_the_run_loop_and_round_trips() {
    let micro = tiny_micro();
    for (joker, expected_intent, expected_action, expected_plan) in [
        (
            Jokers::Dna(Dna::default()),
            BlindIntent::Setup {
                play_count: 1,
                discard_count: 0,
            },
            "play",
            "play:1",
        ),
        (
            Jokers::TradingCard(TradingCard::default()),
            BlindIntent::Setup {
                play_count: 0,
                discard_count: 1,
            },
            "discard",
            "discard:1",
        ),
    ] {
        let path = temp_log_path();
        let mut logger = TransitionLogger::create(&path).expect("create log");
        let mut game = blind_setup_game(joker);
        let mut seen_intents = Vec::new();
        let mut seen_plans = Vec::new();

        play_run_logged(
            &mut game,
            &RunConfig::new(1),
            &Macro::default(),
            Exploration::disabled(),
            Some(RunLogging {
                logger: &mut logger,
                run_id: "intent-run".to_string(),
                seed: 1,
            }),
            |state, intent| {
                seen_intents.push(intent);
                let plan = match intent {
                    Some(intent) => micro.decide_with_intent(state, intent),
                    None => micro.decide(state),
                };
                seen_plans.push(match &plan.action {
                    MicroAction::Play => format!("play:{}", plan.play_count),
                    MicroAction::Discard(indices) => format!("discard:{}", indices.len()),
                });
                let action = match &plan.action {
                    MicroAction::Play => "play",
                    MicroAction::Discard(_) => "discard",
                }
                .to_string();

                let applied =
                    apply_micro_plan(state, &plan).map_err(|error| error.message().to_string())?;
                *state = applied.game;
                state.stage = Stage::End(End::Lose);
                Ok(Some(MicroSummary {
                    action,
                    intent,
                    predicted: None,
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

        logger.flush().expect("flush");
        drop(logger);

        assert_eq!(
            seen_intents[0],
            Some(expected_intent),
            "the run loop must pass Macro's intent before the blind step"
        );
        assert_eq!(
            seen_plans[0], expected_plan,
            "Micro must apply the Setup shape the intent requests"
        );

        let records = logged_records(&path);
        let blind = records
            .iter()
            .find(|record| record["stage"] == "blind" && record["micro"].is_object())
            .expect("blind Micro record");
        assert_eq!(blind["micro"]["action"], expected_action);
        assert_eq!(
            blind["micro"]["intent"],
            serde_json::to_value(expected_intent).expect("intent JSON"),
            "the optional intent must round-trip inside the micro mapping"
        );

        fs::remove_file(path).ok();
    }
}
#[test]
fn blind_consumable_runs_before_micro_and_keeps_the_next_step() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = blind_setup_game(Jokers::TheJoker(TheJoker::default()));
    game.consumables = vec![Consumable::Tarot(Tarot::Temperance)];
    let mut micro_calls = 0usize;

    let outcome = play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "blind-consumable-run".to_string(),
            seed: 1,
        }),
        |state, _intent| {
            micro_calls += 1;
            state.stage = Stage::End(End::Lose);
            Ok(None)
        },
    )
    .expect("logged run");

    assert_eq!(outcome.end, RunEnd::Lose);
    assert_eq!(
        micro_calls, 1,
        "the consumable step must not call the Micro callback"
    );
    assert_eq!(outcome.macro_counts.use_consumable, 1);
    assert_eq!(outcome.macro_counts.select_blind, 0);

    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    let first = &records[0];
    assert_eq!(first["stage"], "blind");
    assert_eq!(first["chosen_action"]["UseConsumable"]["index"], 0);
    assert_eq!(first["exploratory"], false);
    assert!(
        first["micro"].is_null(),
        "a macro consumable step has no Micro summary"
    );
    assert!(
        first.get("search").is_none(),
        "a macro consumable step has no search target"
    );
    assert_eq!(first["next_observation"]["stage"], "blind");

    // The chosen index must address one of the logged blind actions. The
    // blind list may also expose Joker sales and the Continue control action.
    let legal = first["legal_actions"].as_array().expect("legal actions");
    assert!(!legal.is_empty());
    assert_eq!(legal.last().expect("last")["key"], "continue_blind");
    assert!(legal.iter().all(|action| {
        action["action"]
            .get("UseConsumable")
            .is_some_and(|value| value.get("index").is_some())
            || action["action"].get("SellJoker").is_some()
            || action["action"].get("SellConsumable").is_some()
            || action["key"] == "continue_blind"
    }));
    let chosen_index = first["chosen_action_index"].as_u64().expect("chosen index") as usize;
    assert_eq!(
        legal[chosen_index]["action"]["UseConsumable"]["index"], 0,
        "chosen_action_index resolves to the executed consumable"
    );

    // The consumable is followed by a fresh Macro prompt, where the policy
    // hands the blind to Micro with ContinueBlind, then Micro's record.
    let second = &records[1];
    assert_eq!(second["stage"], "blind");
    assert_eq!(second["chosen_action"], "ContinueBlind");
    assert!(second["micro"].is_null());
    assert_eq!(second["next_observation"]["stage"], "blind");

    let third = &records[2];
    assert_eq!(third["stage"], "blind");
    assert!(third["chosen_action"].is_null());
    assert!(third["micro"].is_null());
    assert_eq!(third["next_observation"]["stage"], "end");

    fs::remove_file(path).ok();
}

#[test]
fn macro_is_reprompted_after_every_micro_blind_step() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = blind_setup_game(Jokers::TheJoker(TheJoker::default()));
    let mut micro_calls = 0usize;

    let outcome = play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "blind-reprompt-run".to_string(),
            seed: 1,
        }),
        |state, _intent| {
            micro_calls += 1;
            if micro_calls == 1 {
                state.stage = Stage::Blind(Blind::Small);
            } else {
                state.stage = Stage::End(End::Lose);
            }
            Ok(None)
        },
    )
    .expect("logged run");

    assert_eq!(outcome.end, RunEnd::Lose);
    assert_eq!(micro_calls, 2);
    assert_eq!(
        outcome.macro_counts.continue_blind, 2,
        "Macro is asked again after the first Micro step"
    );

    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    assert_eq!(records.len(), 4, "continue + Micro, then continue + Micro");
    assert_eq!(records[0]["chosen_action"], "ContinueBlind");
    assert_eq!(records[1]["chosen_action"], serde_json::Value::Null);
    assert_eq!(records[2]["chosen_action"], "ContinueBlind");
    assert_eq!(records[3]["chosen_action"], serde_json::Value::Null);
    fs::remove_file(path).ok();
}

#[test]
fn macro_blind_continue_is_logged_before_micro() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = blind_setup_game(Jokers::TheJoker(TheJoker::default()));
    let mut micro_calls = 0usize;

    let outcome = play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "blind-continue-run".to_string(),
            seed: 1,
        }),
        |state, _intent| {
            micro_calls += 1;
            state.stage = Stage::End(End::Lose);
            Ok(None)
        },
    )
    .expect("logged run");

    assert_eq!(outcome.end, RunEnd::Lose);
    assert_eq!(outcome.macro_counts.continue_blind, 1);
    assert_eq!(micro_calls, 1);

    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    assert_eq!(records[0]["stage"], "blind");
    assert_eq!(records[0]["chosen_action"], "ContinueBlind");
    assert!(records[0]["micro"].is_null());
    assert_eq!(records[1]["stage"], "blind");
    assert_eq!(
        records.len(),
        2,
        "continue transition then Micro transition"
    );

    fs::remove_file(path).ok();
}

#[test]
fn macro_blind_sale_runs_before_micro_and_logs_a_blind_transition() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = blind_setup_game(Jokers::TheJoker(TheJoker::default()));
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(BossBlind::VerdantLeaf);
    let mut micro_calls = 0usize;

    let outcome = play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "blind-sale-run".to_string(),
            seed: 1,
        }),
        |state, _intent| {
            micro_calls += 1;
            state.stage = Stage::End(End::Lose);
            Ok(None)
        },
    )
    .expect("logged run");

    assert_eq!(outcome.end, RunEnd::Lose);
    assert_eq!(outcome.macro_counts.sell_joker, 1);
    assert_eq!(outcome.macro_counts.continue_blind, 0);
    assert_eq!(
        micro_calls, 1,
        "Micro runs once after the blind sale, not once per loop pass"
    );
    assert!(game.jokers.is_empty(), "the Joker was sold");
    assert!(game.boss_disabled_by_sale());

    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    let first = &records[0];
    assert_eq!(first["stage"], "blind");
    assert_eq!(first["chosen_action"]["SellJoker"], 0);
    assert_eq!(first["exploratory"], false);
    assert!(first["micro"].is_null());
    assert_eq!(first["next_observation"]["stage"], "blind");
    assert_eq!(records.len(), 2, "sale transition then Micro transition");

    fs::remove_file(path).ok();
}
