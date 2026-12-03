//! Applying a Micro plan to a cloned game.

use std::{collections::HashSet, fmt};

use balatro_rs::{
    action::Action,
    available::Available,
    game::Game,
    stage::{End, Stage},
};

use crate::{Action as MicroAction, Plan};

/// Result of applying a Micro [`Plan`] to a cloned game.
#[derive(Debug, Clone)]
pub struct AppliedMicroPlan {
    pub game: Game,
    /// The plan cleared the blind and moved to `PostBlind`, or won the run on
    /// the final Boss.
    pub cleared: bool,
    /// The plan won the run on the final Boss (`End(Win)`).
    pub won: bool,
    /// The plan lost the run (`End(Lose)`).
    pub lost: bool,
    /// Score change caused by the action.
    pub score_delta: f64,
    /// Money change caused by the action.
    pub money_delta: i64,
}

/// A Micro plan could not be applied to this game.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroPlanError {
    message: String,
}

impl MicroPlanError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for MicroPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for MicroPlanError {}

/// Apply a Micro plan exactly as the bench does.
///
/// Joker order is applied first and the Joker registry is rebuilt so copied
/// effects (Blueprint/Brainstorm) see their new positions. A play puts the
/// selected cards first in `available` and then calls the simulator's
/// `Action::Play`; a discard marks the selected positions and calls
/// `Action::Discard`. Card-order plans (`hand_order`) cannot be expressed as a
/// separate simulator action, so the selected-first ordering is the closest
/// equivalent and matches `bench`'s application path.
///
/// The plan is bounds-checked before indexing. `bench` performs its richer
/// shape/prediction validation separately and shares this application step.
pub fn apply_micro_plan(game: &Game, plan: &Plan) -> Result<AppliedMicroPlan, MicroPlanError> {
    let hand_len = game.available.cards().len();
    let mut sim = game.clone();

    if let Some(order) = &plan.joker_order {
        let joker_len = game.jokers.len();
        if order.len() != joker_len {
            return Err(MicroPlanError::new(format!(
                "joker_order has {} entries for {joker_len} jokers",
                order.len()
            )));
        }
        let mut seen = vec![false; joker_len];
        for &index in order {
            if index >= joker_len {
                return Err(MicroPlanError::new(format!(
                    "joker_order index {index} out of range {joker_len}"
                )));
            }
            if seen[index] {
                return Err(MicroPlanError::new(format!(
                    "joker_order repeats index {index}"
                )));
            }
            seen[index] = true;
        }
        sim.jokers = order
            .iter()
            .map(|index| game.jokers[*index].clone())
            .collect();
        sim.register_jokers();
    }

    match &plan.action {
        MicroAction::Play => {
            if plan.play_count == 0 || plan.play_count > 5 {
                return Err(MicroPlanError::new(format!(
                    "play_count {} is outside 1..=5",
                    plan.play_count
                )));
            }
            if plan.fallback_play.len() != plan.play_count {
                return Err(MicroPlanError::new(format!(
                    "fallback has {} cards but play_count is {}",
                    plan.fallback_play.len(),
                    plan.play_count
                )));
            }
            let mut selected = HashSet::new();
            for &index in &plan.fallback_play {
                if index >= hand_len {
                    return Err(MicroPlanError::new(format!(
                        "fallback_play index {index} out of range {hand_len}"
                    )));
                }
                if !selected.insert(index) {
                    return Err(MicroPlanError::new(format!(
                        "fallback_play repeats index {index}"
                    )));
                }
            }

            let hand = game.available.cards();
            let mut ordered: Vec<(balatro_rs::card::Card, bool)> = Vec::with_capacity(hand.len());
            for &index in &plan.fallback_play {
                ordered.push((hand[index], true));
            }
            for (index, card) in hand.iter().enumerate() {
                if !selected.contains(&index) {
                    ordered.push((*card, false));
                }
            }
            sim.available = Available::from_cards(ordered);
            sim.handle_action(Action::Play())
                .map_err(|error| MicroPlanError::new(format!("sim rejected play: {error:?}")))?;
        }
        MicroAction::Discard(indices) => {
            if indices.is_empty() {
                return Err(MicroPlanError::new("discard plan is empty"));
            }
            if indices.len() > 5 {
                return Err(MicroPlanError::new(format!(
                    "discard plan has {} cards (max 5)",
                    indices.len()
                )));
            }
            let mut selected = HashSet::new();
            for &index in indices {
                if index >= hand_len {
                    return Err(MicroPlanError::new(format!(
                        "discard index {index} out of range {hand_len}"
                    )));
                }
                if !selected.insert(index) {
                    return Err(MicroPlanError::new(format!(
                        "discard repeats index {index}"
                    )));
                }
            }

            let hand = game.available.cards();
            let ordered: Vec<(balatro_rs::card::Card, bool)> = hand
                .iter()
                .enumerate()
                .map(|(index, card)| (*card, selected.contains(&index)))
                .collect();
            sim.available = Available::from_cards(ordered);
            sim.handle_action(Action::Discard())
                .map_err(|error| MicroPlanError::new(format!("sim rejected discard: {error:?}")))?;
        }
    }

    let won = matches!(sim.stage, Stage::End(End::Win));
    let lost = matches!(sim.stage, Stage::End(End::Lose));
    let cleared = matches!(sim.stage, Stage::PostBlind()) || won;
    let score_delta = sim.score - game.score;
    let money_delta = sim.money as i64 - game.money as i64;
    Ok(AppliedMicroPlan {
        game: sim,
        cleared,
        won,
        lost,
        score_delta,
        money_delta,
    })
}
