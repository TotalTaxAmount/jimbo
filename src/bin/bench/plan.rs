//! Plan validation, application, and JSON round-tripping.

use std::collections::HashSet;

use balatro_rs::{
    card::Card,
    game::{Game, ScoreEvaluation},
};
use jimbo::engine::{
    micro::{Action as MicroAction, Plan},
    run::apply_micro_plan,
    score_delta_in_range, score_delta_matches,
};
use serde_json::{Value as JsonValue, json};

#[derive(Debug)]
pub(super) enum CheckError {
    Invalid(String),
    Apply(String),
    Prediction(String),
}

impl CheckError {
    pub(super) fn kind(&self) -> &'static str {
        match self {
            Self::Invalid(_) => "invalid-plan",
            Self::Apply(_) => "apply",
            Self::Prediction(_) => "prediction",
        }
    }

    pub(super) fn message(&self) -> &str {
        match self {
            Self::Invalid(message) | Self::Apply(message) | Self::Prediction(message) => message,
        }
    }
}

impl std::fmt::Display for CheckError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.message())
    }
}

pub(super) struct ApplyOutcome {
    pub(super) after: Game,
    pub(super) score_before: f64,
    pub(super) actual_score: f64,
    pub(super) actual_money: i64,
    pub(super) cleared: bool,
    pub(super) lost: bool,
}

fn validate_permutation(order: &[usize], len: usize, label: &str) -> Result<(), CheckError> {
    if order.len() != len {
        return Err(CheckError::Invalid(format!(
            "{label} has {} entries for {len} items",
            order.len()
        )));
    }
    let mut seen = vec![false; len];
    for &index in order {
        if index >= len {
            return Err(CheckError::Invalid(format!(
                "{label} index {index} out of range {len}"
            )));
        }
        if seen[index] {
            return Err(CheckError::Invalid(format!(
                "{label} repeats index {index}"
            )));
        }
        seen[index] = true;
    }
    Ok(())
}

fn validate_indices(indices: &[usize], hand_len: usize, label: &str) -> Result<(), CheckError> {
    let mut seen = HashSet::new();
    for &index in indices {
        if index >= hand_len {
            return Err(CheckError::Invalid(format!(
                "{label} index {index} out of range {hand_len}"
            )));
        }
        if !seen.insert(index) {
            return Err(CheckError::Invalid(format!(
                "{label} repeats index {index}"
            )));
        }
    }
    Ok(())
}

fn validate_plan_shape(game: &Game, plan: &Plan) -> Result<(), CheckError> {
    let hand_len = game.available.cards().len();
    if let Some(order) = &plan.joker_order {
        validate_permutation(order, game.jokers.len(), "joker_order")?;
    }

    match &plan.action {
        MicroAction::Play => {
            if plan.play_count == 0 {
                return Err(CheckError::Invalid("play_count is zero".to_string()));
            }
            if plan.play_count > 5 {
                return Err(CheckError::Invalid(format!(
                    "play_count {} exceeds 5",
                    plan.play_count
                )));
            }
            if plan.fallback_play.len() != plan.play_count {
                return Err(CheckError::Invalid(format!(
                    "fallback has {} cards but play_count is {}",
                    plan.fallback_play.len(),
                    plan.play_count
                )));
            }
            validate_indices(&plan.fallback_play, hand_len, "fallback_play")?;
            if let Some(order) = &plan.hand_order {
                validate_permutation(order, hand_len, "hand_order")?;
                if order[..plan.play_count] != plan.fallback_play[..] {
                    return Err(CheckError::Invalid(
                        "hand_order does not start with fallback_play".to_string(),
                    ));
                }
                let selected: HashSet<usize> = plan.fallback_play.iter().copied().collect();
                let expected: Vec<usize> = plan
                    .fallback_play
                    .iter()
                    .copied()
                    .chain((0..hand_len).filter(|index| !selected.contains(index)))
                    .collect();
                if order != &expected {
                    return Err(CheckError::Invalid(
                        "hand_order tail is not the original unselected order".to_string(),
                    ));
                }
            }
            if plan.predicted.is_none() {
                return Err(CheckError::Invalid(
                    "play plan has no prediction".to_string(),
                ));
            }
        }
        MicroAction::Discard(indices) => {
            if indices.is_empty() {
                return Err(CheckError::Invalid("discard plan is empty".to_string()));
            }
            if indices.len() > 5 {
                return Err(CheckError::Invalid(format!(
                    "discard plan has {} cards (max 5)",
                    indices.len()
                )));
            }
            validate_indices(indices, hand_len, "discard")?;
            if game.discards_remaining == 0 {
                return Err(CheckError::Invalid(
                    "discard plan with no discards remaining".to_string(),
                ));
            }
            if plan.hand_order.is_some() {
                return Err(CheckError::Invalid(
                    "discard plan carries a hand_order".to_string(),
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn apply_plan_only(game: &Game, plan: &Plan) -> Result<ApplyOutcome, CheckError> {
    validate_plan_shape(game, plan)?;
    let applied =
        apply_micro_plan(game, plan).map_err(|error| CheckError::Apply(error.to_string()))?;

    if !applied.cleared && !applied.lost {
        match &plan.action {
            MicroAction::Play => {
                if applied.game.plays + 1 != game.plays {
                    return Err(CheckError::Apply(format!(
                        "play counter changed {} -> {}",
                        game.plays, applied.game.plays
                    )));
                }
            }
            MicroAction::Discard(_) => {
                if applied.game.discards_remaining + 1 != game.discards_remaining {
                    return Err(CheckError::Apply(format!(
                        "discard counter changed {} -> {}",
                        game.discards_remaining, applied.game.discards_remaining
                    )));
                }
            }
        }
    }

    Ok(ApplyOutcome {
        after: applied.game,
        score_before: game.score,
        actual_score: applied.score_delta,
        actual_money: applied.money_delta,
        cleared: applied.cleared,
        lost: applied.lost,
    })
}

pub(super) fn prediction_mismatch(plan: &Plan, outcome: &ApplyOutcome) -> Option<String> {
    if outcome.cleared || outcome.lost {
        return None;
    }
    let prediction = plan.predicted.as_ref()?;
    let score_ok = if prediction.exact && prediction.triggers == 0 {
        score_delta_matches(outcome.score_before, prediction.score, outcome.actual_score)
    } else {
        score_delta_in_range(
            outcome.score_before,
            outcome.actual_score,
            prediction.min_score,
            prediction.max_score,
        )
    };
    if !score_ok {
        return Some(format!(
            "predicted {:.2} ({}..{}) but sim scored {}",
            prediction.score, prediction.min_score, prediction.max_score, outcome.actual_score
        ));
    }
    let money_ok = (!prediction.exact || prediction.triggers > 0)
        || (prediction.money_delta - outcome.actual_money as f64).abs() < 1e-6;
    if !money_ok {
        return Some(format!(
            "predicted {:+.2}$ but sim gained {:+}$",
            prediction.money_delta, outcome.actual_money
        ));
    }
    None
}

pub(super) fn apply_and_validate(game: &Game, plan: &Plan) -> Result<ApplyOutcome, CheckError> {
    let outcome = apply_plan_only(game, plan)?;
    if let Some(message) = prediction_mismatch(plan, &outcome) {
        return Err(CheckError::Prediction(message));
    }
    Ok(outcome)
}

pub(super) fn plan_json(plan: &Plan) -> JsonValue {
    let (action, discard) = match &plan.action {
        MicroAction::Play => ("play", JsonValue::Null),
        MicroAction::Discard(indices) => ("discard", json!(indices)),
    };
    json!({
        "action": action,
        "discard": discard,
        "joker_order": plan.joker_order.clone(),
        "hand_order": plan.hand_order.clone(),
        "fallback": plan.fallback_play.clone(),
        "play_count": plan.play_count,
        "predicted": plan.predicted.as_ref().map(|prediction| prediction.score),
        "predicted_min": plan.predicted.as_ref().map(|prediction| prediction.min_score),
        "predicted_max": plan.predicted.as_ref().map(|prediction| prediction.max_score),
        "predicted_money": plan.predicted.as_ref().map(|prediction| prediction.money_delta),
        "triggers": plan.predicted.as_ref().map(|prediction| prediction.triggers),
        "exact": plan.predicted.as_ref().map(|prediction| prediction.exact),
        "p_clear": plan.p_clear,
        "expected_cash": plan.expected_cash,
    })
}

fn parse_usize_vec(value: Option<&JsonValue>) -> Result<Vec<usize>, String> {
    match value {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => items
            .iter()
            .map(|item| {
                item.as_u64()
                    .map(|value| value as usize)
                    .ok_or_else(|| format!("expected an index, got {item}"))
            })
            .collect(),
        Some(other) => Err(format!("expected an index array, got {other}")),
    }
}

fn parse_optional_usize_vec(value: Option<&JsonValue>) -> Result<Option<Vec<usize>>, String> {
    match value {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Array(items)) => Ok(Some(
            items
                .iter()
                .map(|item| {
                    item.as_u64()
                        .map(|value| value as usize)
                        .ok_or_else(|| format!("expected an index, got {item}"))
                })
                .collect::<Result<_, _>>()?,
        )),
        Some(other) => Err(format!("expected an optional index array, got {other}")),
    }
}

pub(super) fn plan_from_json(value: &JsonValue) -> Result<Plan, String> {
    let action = match value.get("action").and_then(JsonValue::as_str) {
        Some("discard") => MicroAction::Discard(parse_usize_vec(value.get("discard"))?),
        _ => MicroAction::Play,
    };
    let fallback_play = parse_usize_vec(value.get("fallback"))?;
    let play_count = value
        .get("play_count")
        .and_then(JsonValue::as_u64)
        .map(|value| value as usize)
        .unwrap_or(fallback_play.len());
    let predicted = value
        .get("predicted")
        .and_then(JsonValue::as_f64)
        .map(|score| ScoreEvaluation {
            score,
            money_delta: value
                .get("predicted_money")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0),
            min_score: value
                .get("predicted_min")
                .and_then(JsonValue::as_f64)
                .unwrap_or(score.max(0.0)),
            max_score: value
                .get("predicted_max")
                .and_then(JsonValue::as_f64)
                .unwrap_or(score.max(0.0)),
            triggers: value
                .get("triggers")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0) as usize,
            exact: value
                .get("exact")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
            jokers_after: Vec::new(),
        });
    Ok(Plan {
        joker_order: parse_optional_usize_vec(value.get("joker_order"))?,
        hand_order: parse_optional_usize_vec(value.get("hand_order"))?,
        action,
        play_count,
        fallback_play,
        predicted,
        p_clear: value.get("p_clear").and_then(JsonValue::as_f64),
        expected_cash: value.get("expected_cash").and_then(JsonValue::as_f64),
    })
}

pub(super) fn evaluate_plan(game: &Game, plan: &Plan) -> Option<ScoreEvaluation> {
    if !matches!(plan.action, MicroAction::Play) {
        return None;
    }
    let mut variant = game.clone();
    if let Some(order) = &plan.joker_order {
        variant.jokers = order
            .iter()
            .map(|index| game.jokers[*index].clone())
            .collect();
        variant.register_jokers();
    }
    let hand = game.available.cards();
    let cards: Vec<Card> = plan
        .fallback_play
        .iter()
        .map(|index| hand.get(*index).copied())
        .collect::<Option<Vec<_>>>()?;
    variant.calc_score_pure(&cards)
}

pub(super) fn plan_signature(plan: &Plan) -> String {
    let action = match &plan.action {
        MicroAction::Play => "play".to_string(),
        MicroAction::Discard(indices) => format!("discard:{indices:?}"),
    };
    let predicted = plan.predicted.as_ref().map(|prediction| {
        (
            prediction.score,
            prediction.min_score,
            prediction.max_score,
            prediction.money_delta,
            prediction.triggers,
        )
    });
    format!(
        "{action}|{:?}|{:?}|{:?}|{}|{predicted:?}",
        plan.joker_order, plan.hand_order, plan.fallback_play, plan.play_count
    )
}
