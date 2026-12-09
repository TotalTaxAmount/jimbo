//! Speculative legal-action probes for `jimbo-env`.

use balatro_rs::{
    game::Game,
    stage::{End, Stage},
};
use jimbo::engine::{
    MacroAction,
    macros::{
        MacroObservation, MicroContext, legal_action_records, legal_macro_actions, legal_mask,
    },
    micro::{BlindIntent, Micro},
    run::{RunConfig, RunEnd},
};
use serde_json::{Value as JsonValue, json};

use super::blind::{advance_blind_once, end_reason, terminal_end};

/// Speculatively apply one legal action on a clone and encode the next macro
/// decision or terminal state.
///
/// A blind decision can contain a Joker/consumable sale, a consumable use, or
/// `ContinueBlind`. A non-continue action leaves the next state as another
/// blind Macro decision. `ContinueBlind` runs exactly one Micro play/discard
/// before the next decision, matching the main loop.
///
/// The clone uses the main run's current `steps` as its step-counter baseline,
/// so a probe that reaches the harness cap reports the same `step_cap` end the
/// main loop would. The main game and context are never mutated.
///
/// SAFETY: when a probe lands in a blind it advances through the same Micro
/// helper as the main env, and that helper calls `Micro::decide` /
/// `decide_with_intent`. Those entry points build a simulation belief from the
/// true hidden hand, so the hypothetical outcome is not a public-information
/// rollout. Probe targets must therefore stay behind the Python
/// `--allow-unsafe-probes` gate until a public-belief probe path exists.
#[allow(clippy::too_many_arguments)]
pub(crate) fn probe_action(
    game: &Game,
    micro_context: &MicroContext,
    action_index: usize,
    action: &MacroAction,
    micro: &Micro,
    intent: Option<BlindIntent>,
    run_config: &RunConfig,
    ante_cap: usize,
    steps: usize,
) -> Result<JsonValue, String> {
    let mut simulated = game.clone();
    let mut context = micro_context.clone();
    action.execute_sim(&mut simulated).map_err(|error| {
        format!("probe action {action_index} ({action:?}) failed at step {steps}: {error}")
    })?;

    let mut probe_steps = steps.saturating_add(1);
    let mut end = terminal_end(&simulated);
    // A non-continue Macro action leaves the blind open, so the next state is
    // another Macro decision. ContinueBlind runs exactly one Micro step.
    if end.is_none()
        && matches!(action, &jimbo::engine::MacroAction::ContinueBlind)
        && matches!(simulated.stage, Stage::Blind(_))
    {
        end = advance_blind_once(
            &mut simulated,
            &mut context,
            micro,
            intent,
            run_config,
            ante_cap,
            &mut probe_steps,
        )?;
    }

    // Match the main loop's end-of-iteration ante guard before its step-cap
    // check.
    if end.is_none() && simulated.ante_current.as_usize() > ante_cap {
        end = Some(if matches!(simulated.stage, Stage::End(End::Win)) {
            RunEnd::Win
        } else {
            RunEnd::Lose
        });
    }
    if end.is_none() && probe_steps >= run_config.max_steps {
        end = Some(RunEnd::StepCap);
    }
    if end.is_none()
        && matches!(
            simulated.stage,
            Stage::TarotHand(_) | Stage::SpectralHand(_)
        )
    {
        return Err(format!(
            "probe action {action_index} reached unsupported stage {:?}",
            simulated.stage
        ));
    }

    // Mirror the external policy's artificial blind decision: a blind with no
    // sale/consumable still offers `ContinueBlind` so the next state has at
    // least one legal action for a probe-Q target.
    let mut next_legal = legal_macro_actions(&simulated);
    if next_legal.is_empty() && end.is_none() && matches!(simulated.stage, Stage::Blind(_)) {
        next_legal.push(MacroAction::ContinueBlind);
    }
    let next_legal_records = legal_action_records(&next_legal);
    let next_legal_mask = legal_mask(&next_legal);

    let observation = MacroObservation::from_game_with_context(&simulated, Some(&context));
    let stage = observation.stage.clone();
    let ante = observation.ante;
    let micro_context = serde_json::to_value(&observation.micro_context)
        .map_err(|error| format!("encode probe micro_context: {error}"))?;

    Ok(match end {
        Some(end) => json!({
            "action_index": action_index,
            "done": true,
            "stage": stage,
            "ante": ante,
            "observation": JsonValue::Null,
            "micro_context": JsonValue::Null,
            "legal_actions": next_legal_records,
            "legal_mask": next_legal_mask,
            "win": end == RunEnd::Win,
            "final_ante": simulated.ante_current.as_usize(),
            "end_reason": end_reason(end),
        }),
        None => json!({
            "action_index": action_index,
            "done": false,
            "stage": stage,
            "ante": ante,
            "observation": observation,
            "micro_context": micro_context,
            "legal_actions": next_legal_records,
            "legal_mask": next_legal_mask,
            "win": JsonValue::Null,
            "final_ante": JsonValue::Null,
            "end_reason": JsonValue::Null,
        }),
    })
}
