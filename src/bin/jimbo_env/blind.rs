//! Blind-stage stepping shared by the main env loop and speculative probes.

use balatro_rs::{
    game::Game,
    stage::{Blind, End, Stage},
};
use jimbo::engine::{
    Macro,
    macros::{LastBlindFeedback, MicroContext, MicroEstimate},
    micro::{Micro, Plan},
    run::{AppliedMicroPlan, RunConfig, RunEnd, apply_micro_plan},
};

/// Run Micro (and Macro's in-hand consumable) until the stage is no longer
/// `Blind`, the run ends, or the harness step cap fires.
///
/// This is the single blind-advancement path shared by the main env loop and
/// speculative probes, so a probe predicts exactly what the main run would do.
/// `steps` is the caller's main-run step count; a probe passes its speculative
/// counter.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_blind_until_macro(
    game: &mut Game,
    micro_context: &mut MicroContext,
    micro: &Micro,
    macros: &Macro,
    run_config: &RunConfig,
    ante_cap: usize,
    steps: &mut usize,
) -> Result<Option<RunEnd>, String> {
    let mut blind_steps = 0usize;
    loop {
        if let Some(end) = terminal_end(game) {
            micro_context.current_blind = None;
            return Ok(Some(end));
        }
        if !matches!(game.stage, Stage::Blind(_)) {
            // The current-blind estimate only applies while a blind is in
            // progress; the main loop applies the same clear at this point.
            micro_context.current_blind = None;
            return Ok(None);
        }
        if *steps >= run_config.max_steps {
            return Ok(Some(RunEnd::StepCap));
        }

        blind_steps += 1;
        if blind_steps > run_config.max_blind_steps {
            return Err(format!(
                "blind {:?} did not terminate within {} decisions",
                game.blind, run_config.max_blind_steps
            ));
        }
        blind_step(game, micro_context, micro, macros, *steps)?;
        *steps += 1;

        if game.ante_current.as_usize() > ante_cap {
            // Defensive: a cap mismatch must not walk into endless antes.
            return Ok(Some(if matches!(game.stage, Stage::End(End::Win)) {
                RunEnd::Win
            } else {
                RunEnd::Lose
            }));
        }
    }
}

/// Macro may spend an in-hand consumable, then Micro owns the blind.
fn blind_step(
    game: &mut Game,
    micro_context: &mut MicroContext,
    micro: &Micro,
    macros: &Macro,
    step: usize,
) -> Result<(), String> {
    if let Some(action) = macros.blind_consumable(game) {
        action.execute_sim(game).map_err(|error| {
            format!("blind consumable {action:?} failed at step {step}: {error}")
        })?;
        return Ok(());
    }

    let blind_ante = game.ante_current.as_usize();
    let blind_name = game.blind.map(blind_name);
    let score_before = game.score;
    let required_score = game.required_score();
    let intent = macros.blind_intent(game);
    let plan = match intent {
        Some(intent) => micro.decide_with_intent(game, intent),
        None => micro.decide(game),
    };
    let applied = apply_micro_plan(game, &plan)
        .map_err(|error| format!("apply micro plan at step {step}: {error}"))?;

    let margin = if applied.cleared {
        plan.predicted
            .as_ref()
            .map(|prediction| (score_before + prediction.score - required_score).max(0.0))
    } else {
        None
    };
    update_micro_context(
        micro_context,
        &plan,
        &applied,
        margin,
        blind_ante,
        blind_name,
    );

    *game = applied.game;
    Ok(())
}

fn update_micro_context(
    context: &mut MicroContext,
    plan: &Plan,
    applied: &AppliedMicroPlan,
    margin: Option<f64>,
    ante: usize,
    blind: Option<&'static str>,
) {
    if applied.cleared || applied.lost {
        context.last_blind = Some(LastBlindFeedback {
            p_clear: plan.p_clear,
            expected_cash: plan.expected_cash,
            margin,
            cleared: applied.cleared,
            ante,
            blind: blind.map(str::to_string),
        });
        context.current_blind = None;
    } else {
        context.current_blind = Some(MicroEstimate {
            p_clear: plan.p_clear,
            expected_cash: plan.expected_cash,
        });
    }
}

pub(crate) fn terminal_end(game: &Game) -> Option<RunEnd> {
    match game.stage {
        Stage::End(End::Win) => Some(RunEnd::Win),
        Stage::End(End::Lose) => Some(RunEnd::Lose),
        _ => None,
    }
}

pub(crate) fn end_reason(end: RunEnd) -> &'static str {
    match end {
        RunEnd::Win => "win",
        RunEnd::Lose => "lose",
        RunEnd::StepCap => "step_cap",
    }
}

pub(crate) fn blind_name(blind: Blind) -> &'static str {
    match blind {
        Blind::Small => "small",
        Blind::Big => "big",
        Blind::Boss => "boss",
    }
}
