//! Full-run rollout used by macro search trials.
//!
//! Plays a cloned game to the end under the macro policy and the supplied
//! Micro planner. This is search-only: the bench and the live engine drive
//! their own loops.

use balatro_rs::game::Game;

use crate::engine::{
    Macro,
    macros::Exploration,
    micro::Micro,
    run::{
        RunConfig, RunError, RunOutcome, apply_micro_plan, play_run_logged,
    },
};

/// Play `game` to the end with `macros` choosing macro actions and `micro`
/// choosing blind actions.
pub fn rollout(
    game: &Game,
    config: &RunConfig,
    micro: &Micro,
    macros: &Macro,
) -> Result<RunOutcome, RunError> {
    let mut sim = game.clone();
    play_run_logged(
        &mut sim,
        config,
        macros,
        Exploration::disabled(),
        None,
        |state, intent| {
            let plan = match intent {
                Some(intent) => micro.decide_with_intent(state, intent),
                None => micro.decide(state),
            };
            let applied =
                apply_micro_plan(state, &plan).map_err(|error| error.message().to_string())?;
            *state = applied.game;
            Ok(None)
        },
    )
}
