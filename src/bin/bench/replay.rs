//! Replay of saved failures and live shadow-mismatch captures.

use std::{
    error::Error,
    fs,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
};

use balatro_rs::card::card_display;
use jimbo::{
    balatrobot::model::parse_gamestate,
    engine::{micro::Micro, score_delta_in_range, score_delta_matches},
};
use serde_json::Value as JsonValue;

use crate::{
    config::boxed,
    fixtures::load_replay_state,
    plan::{
        apply_and_validate, apply_plan_only, evaluate_plan, plan_from_json, plan_signature,
        prediction_mismatch,
    },
    report::panic_message,
};

pub(super) fn replay_failure(
    path: &Path,
    micro: &Micro,
) -> Result<bool, Box<dyn Error + Send + Sync>> {
    let source =
        fs::read_to_string(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let record: JsonValue = serde_json::from_str(&source)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let game = load_replay_state(&record).map_err(boxed)?;
    let stored_plan = record
        .get("plan")
        .filter(|value| !value.is_null())
        .map(plan_from_json)
        .transpose()
        .map_err(boxed)?;

    println!(
        "replay {}: kind={} case={} seed={} ante={} blind={} boss={} target={}",
        path.display(),
        record
            .get("kind")
            .and_then(JsonValue::as_str)
            .unwrap_or("?"),
        record.get("case").and_then(JsonValue::as_u64).unwrap_or(0),
        record
            .get("campaign_seed")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        record
            .get("virtual_ante")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        record
            .get("blind")
            .and_then(JsonValue::as_str)
            .unwrap_or("?"),
        record
            .get("boss")
            .and_then(JsonValue::as_str)
            .unwrap_or("?"),
        record
            .get("target")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0)
    );
    println!(
        "  hand: {}",
        game.available
            .cards()
            .iter()
            .map(card_display)
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "  jokers: {}",
        game.jokers
            .iter()
            .map(|joker| format!("{}#{}", joker.id(), joker.instance_id()))
            .collect::<Vec<_>>()
            .join(", ")
    );

    let fresh = catch_unwind(AssertUnwindSafe(|| micro.decide(&game)));
    let fresh_plan = match fresh {
        Ok(plan) => {
            println!("  fresh plan: {}", plan_signature(&plan));
            Some(plan)
        }
        Err(payload) => {
            println!("  fresh decide panicked: {}", panic_message(payload));
            None
        }
    };
    let stored_signature = stored_plan.as_ref().map(plan_signature);

    let plan = fresh_plan.or(stored_plan);
    let Some(plan) = plan else {
        println!("  no plan to replay");
        return Ok(false);
    };
    if let Some(stored_signature) = stored_signature
        && stored_signature != plan_signature(&plan)
    {
        println!("  note: stored plan differs; replaying with the current planner");
    }

    match catch_unwind(AssertUnwindSafe(|| apply_and_validate(&game, &plan))) {
        Ok(Ok(outcome)) => {
            println!(
                "  replay clean: sim scored {} / {:+#} (cleared={}, lost={})",
                outcome.actual_score, outcome.actual_money, outcome.cleared, outcome.lost
            );
            Ok(true)
        }
        Ok(Err(error)) => {
            println!("  replay FAILED: {}: {}", error.kind(), error.message());
            Ok(false)
        }
        Err(payload) => {
            println!("  replay panicked: {}", panic_message(payload));
            Ok(false)
        }
    }
}

pub(super) fn replay_mismatch(
    path: &Path,
    micro: &Micro,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let source =
        fs::read_to_string(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let record: JsonValue = serde_json::from_str(&source)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;

    let raw = record
        .get("raw_before")
        .filter(|value| !value.is_null())
        .ok_or_else(|| {
            boxed(format!(
                "{} has no raw_before; it was written by an older binary",
                path.display()
            ))
        })?;
    let before =
        parse_gamestate(raw.clone()).map_err(|error| format!("parse raw_before: {error}"))?;
    let plan_value = record
        .get("plan")
        .filter(|value| !value.is_null())
        .ok_or_else(|| boxed("capture has no plan".to_string()))?;
    let plan = plan_from_json(plan_value).map_err(boxed)?;

    let captured_prediction = record.get("predicted_score").and_then(JsonValue::as_f64);
    let captured_live_actual = record.get("actual_score").and_then(JsonValue::as_f64);
    let captured_money = record.get("actual_money").and_then(JsonValue::as_i64);

    println!(
        "replay-mismatch {}: blind={:?} boss={:?} target={} score={} ante={:?} round={}",
        path.display(),
        before.blind,
        before.current_boss,
        before.required_score(),
        before.score,
        before.ante_current,
        before.round
    );
    println!(
        "  jokers: {}",
        before
            .jokers
            .iter()
            .map(|joker| format!("{}#{} {:?}", joker.id(), joker.instance_id(), joker.state()))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "  hand: {}",
        before
            .available
            .cards()
            .iter()
            .map(card_display)
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("  captured plan: {}", plan_signature(&plan));
    let current_evaluation = evaluate_plan(&before, &plan);
    if let Some(evaluation) = &current_evaluation {
        println!(
            "  current evaluation: score {:.2} ({}..{}) / {:+.2}$",
            evaluation.score, evaluation.min_score, evaluation.max_score, evaluation.money_delta
        );
    }

    let sim = catch_unwind(AssertUnwindSafe(|| apply_plan_only(&before, &plan)));
    let mut sim_prediction_error = None;
    let sim_actual = match sim {
        Ok(Ok(outcome)) => {
            println!(
                "  sim: score {} / {:+#} (cleared={}, lost={})",
                outcome.actual_score, outcome.actual_money, outcome.cleared, outcome.lost
            );
            sim_prediction_error = prediction_mismatch(&plan, &outcome);
            if outcome.cleared {
                None
            } else {
                Some(outcome.actual_score)
            }
        }
        Ok(Err(error)) => {
            println!("  sim failed to apply the captured plan: {error}");
            None
        }
        Err(payload) => {
            println!("  sim panicked: {}", panic_message(payload));
            None
        }
    };
    if let Some(error) = &sim_prediction_error {
        println!("  sim does not reproduce the captured prediction: {error}");
    }

    if let Some(prediction) = captured_prediction {
        println!("  captured prediction: {prediction:.2}");
    }
    if let Some(actual) = captured_live_actual {
        println!(
            "  captured live actual: {actual} (money {:+})",
            captured_money.unwrap_or(0)
        );
    }

    let fresh = catch_unwind(AssertUnwindSafe(|| micro.decide(&before)));
    match fresh {
        Ok(fresh_plan) => {
            println!("  fresh plan: {}", plan_signature(&fresh_plan));
            if let Some(prediction) = &fresh_plan.predicted {
                println!("  fresh prediction: {:.2}", prediction.score);
            }
        }
        Err(payload) => {
            println!("  fresh decide panicked: {}", panic_message(payload));
        }
    }

    let sim_matches_prediction = captured_prediction
        .zip(sim_actual)
        .is_some_and(|(prediction, sim)| score_delta_matches(before.score, prediction, sim));
    match (sim_actual, captured_live_actual) {
        (Some(sim), Some(live)) if sim == live && sim_matches_prediction => {
            println!(
                "  verdict: simulator matches both the capture and live; the capture looks stale"
            );
        }
        (Some(sim), Some(live)) if sim == live => {
            println!(
                "  verdict: simulator reproduces the live score; the captured plan prediction was wrong (planner-side)"
            );
        }
        (Some(_sim), Some(live)) if sim_matches_prediction => {
            println!(
                "  verdict: simulator reproduces the captured prediction; live scored {live} (fidelity gap)"
            );
        }
        (Some(sim), Some(live)) => {
            let live_in_current_range = current_evaluation.as_ref().is_some_and(|evaluation| {
                (evaluation.triggers > 0 || !evaluation.exact)
                    && score_delta_in_range(
                        before.score,
                        live,
                        evaluation.min_score,
                        evaluation.max_score,
                    )
            });
            if live_in_current_range {
                println!(
                    "  verdict: live {live} is within the current plan range (probabilistic outcome)"
                );
            } else {
                println!(
                    "  verdict: simulator scored {sim}, live scored {live}; neither matches cleanly"
                );
            }
        }
        (None, _) => {
            println!(
                "  verdict: captured plan clears in the simulator; compare the captured prediction and live score above"
            );
        }
        _ => {}
    }

    Ok(())
}
