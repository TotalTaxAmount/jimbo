//! Speculative value probes for the live bridge.
//!
//! A probe clones the imported live game and applies one legal macro action.
//! A non-continue blind action leaves the clone at the next Macro decision;
//! `ContinueBlind` advances exactly one Micro play/discard, matching the live
//! loop. Nothing here touches the live client.

use balatro_rs::{
    game::Game,
    stage::{End, Stage},
};
use jimbo::engine::{
    macros::{LastBlindFeedback, MicroContext, MicroEstimate, observation::blind_key},
    micro::{Micro, Plan},
    run::{AppliedMicroPlan, RunConfig, RunEnd, apply_micro_plan},
};
use serde_json::{Value as JsonValue, json};

/// Probe one legal action from the current live decision state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn probe_action(
    game: &Game,
    micro_context: &MicroContext,
    action_index: usize,
    action: &jimbo::engine::MacroAction,
    micro: &Micro,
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
    // A non-continue action leaves the next state as another blind Macro
    // decision. ContinueBlind runs exactly one Micro play/discard.
    if end.is_none()
        && matches!(action, jimbo::engine::MacroAction::ContinueBlind)
        && matches!(simulated.stage, Stage::Blind(_))
    {
        end = advance_blind_once(
            &mut simulated,
            &mut context,
            micro,
            run_config,
            ante_cap,
            &mut probe_steps,
        )?;
    }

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

    let observation =
        jimbo::engine::macros::MacroObservation::from_game_with_context(&simulated, Some(&context));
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
            "win": JsonValue::Null,
            "final_ante": JsonValue::Null,
            "end_reason": JsonValue::Null,
        }),
    })
}

fn advance_blind_once(
    game: &mut Game,
    micro_context: &mut MicroContext,
    micro: &Micro,
    run_config: &RunConfig,
    ante_cap: usize,
    steps: &mut usize,
) -> Result<Option<RunEnd>, String> {
    if let Some(end) = terminal_end(game) {
        micro_context.current_blind = None;
        return Ok(Some(end));
    }
    if !matches!(game.stage, Stage::Blind(_)) {
        micro_context.current_blind = None;
        return Ok(None);
    }
    if *steps >= run_config.max_steps {
        return Ok(Some(RunEnd::StepCap));
    }

    blind_step(game, micro_context, micro, *steps)?;
    *steps += 1;

    if game.ante_current.as_usize() > ante_cap {
        return Ok(Some(if matches!(game.stage, Stage::End(End::Win)) {
            RunEnd::Win
        } else {
            RunEnd::Lose
        }));
    }
    Ok(None)
}

fn blind_step(
    game: &mut Game,
    micro_context: &mut MicroContext,
    micro: &Micro,
    step: usize,
) -> Result<(), String> {
    let blind_ante = game.ante_current.as_usize();
    let blind_name = game.blind.map(blind_key);
    let score_before = game.score;
    let required_score = game.required_score();
    let plan = micro.decide_with_belief(game, None);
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

fn terminal_end(game: &Game) -> Option<RunEnd> {
    match game.stage {
        Stage::End(End::Win) => Some(RunEnd::Win),
        Stage::End(End::Lose) => Some(RunEnd::Lose),
        _ => None,
    }
}

fn end_reason(end: RunEnd) -> &'static str {
    match end {
        RunEnd::Win => "win",
        RunEnd::Lose => "lose",
        RunEnd::StepCap => "step_cap",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::{
        available::Available,
        card::{Card, Suit, Value},
        config::Config,
        deck::Deck,
        game::Game,
        joker::{Jokers, TheJoker},
        stage::{Blind, Stage},
    };
    use balatro_types::BossBlind;
    use jimbo::engine::{MacroAction, macros::legal_macro_actions};

    fn blind_decision_game(boss: BossBlind) -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Boss);
        game.blind = Some(Blind::Boss);
        game.current_boss = Some(boss);
        game.available = Available::from_cards(vec![(Card::new(Value::Ace, Suit::Heart), false)]);
        game.deck = Deck::new();
        game.jokers = vec![Jokers::TheJoker(TheJoker::default())];
        game.effect_registry
            .register_jokers(game.jokers.clone(), &game.clone());
        game.required_score_override = Some(1.0);
        game.plays = 4;
        game.discards_remaining = 0;
        game
    }

    #[test]
    fn probing_continue_blind_runs_one_micro_step() {
        let game = blind_decision_game(BossBlind::Club);
        let legal = legal_macro_actions(&game);
        let continue_index = legal
            .iter()
            .position(|action| *action == MacroAction::ContinueBlind)
            .expect("blind decision exposes ContinueBlind");
        let micro = Micro::default();
        let run_config = RunConfig {
            max_steps: 3,
            ..RunConfig::new(1)
        };

        let probe = probe_action(
            &game,
            &MicroContext::default(),
            continue_index,
            &legal[continue_index],
            &micro,
            &run_config,
            8,
            0,
        )
        .expect("probe ContinueBlind");

        assert_eq!(probe["action_index"], continue_index);
        assert_eq!(
            probe["stage"], "post_blind",
            "ContinueBlind runs exactly one Micro step"
        );
        assert_eq!(probe["done"], false);
    }

    #[test]
    fn probing_a_blind_sale_reports_the_next_blind_decision() {
        let game = blind_decision_game(BossBlind::VerdantLeaf);
        let legal = legal_macro_actions(&game);
        let sell_index = legal
            .iter()
            .position(|action| *action == MacroAction::SellJoker(0))
            .expect("blind decision exposes the Joker sale");
        let micro = Micro::default();
        let run_config = RunConfig {
            max_steps: 3,
            ..RunConfig::new(1)
        };

        let probe = probe_action(
            &game,
            &MicroContext::default(),
            sell_index,
            &legal[sell_index],
            &micro,
            &run_config,
            8,
            0,
        )
        .expect("probe the blind sale");

        assert_eq!(probe["action_index"], sell_index);
        assert_eq!(
            probe["stage"], "blind",
            "a non-continue blind action does not run Micro"
        );
        assert_eq!(probe["done"], false);
    }
}
