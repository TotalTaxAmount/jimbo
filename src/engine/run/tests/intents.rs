use std::fs;

use balatro_rs::{
    consumable::Consumable,
    joker::{Dna, Jokers, TheJoker, TradingCard},
    tarot::Tarot,
};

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
            .find(|record| record["stage"] == "blind")
            .expect("blind record");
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

    // The chosen index must address one of the logged blind consumables.
    let legal = first["legal_actions"].as_array().expect("legal actions");
    assert!(!legal.is_empty());
    assert!(legal.iter().all(|action| {
        action["action"]
            .get("UseConsumable")
            .is_some_and(|value| value.get("index").is_some())
    }));
    let chosen_index = first["chosen_action_index"].as_u64().expect("chosen index") as usize;
    assert_eq!(
        legal[chosen_index]["action"]["UseConsumable"]["index"], 0,
        "chosen_action_index resolves to the executed consumable"
    );

    // The next blind record is Micro's, and it still reaches a terminal.
    let second = &records[1];
    assert_eq!(second["stage"], "blind");
    assert!(second["chosen_action"].is_null());
    assert!(second["micro"].is_null());
    assert_eq!(second["next_observation"]["stage"], "end");

    fs::remove_file(path).ok();
}
