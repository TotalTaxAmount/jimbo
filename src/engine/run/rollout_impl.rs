use super::*;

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
