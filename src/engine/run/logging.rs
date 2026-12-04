use super::*;
use crate::engine::macros::search::GAME_WIN_ANTE;

pub struct RunLogging<'a> {
    pub logger: &'a mut TransitionLogger,
    /// Stable id for this run within the campaign/file.
    pub run_id: String,
    /// The run seed (the value passed to [`new_run`]).
    pub seed: u64,
}

/// One captured pre-action snapshot. Only built when logging is enabled.
pub(super) struct PendingTransition {
    observation: MacroObservation,
    legal: Vec<MacroAction>,
    chosen_index: Option<usize>,
}

/// A macro action choice plus the search target that produced (or lost to
/// exploration) it.
pub(super) struct MacroChoice {
    pub(super) action: Option<MacroAction>,
    pub(super) exploratory: bool,
    pub(super) search: Option<SearchSummary>,
}

impl PendingTransition {
    pub(super) fn capture(
        game: &Game,
        chosen: Option<&MacroAction>,
        micro_context: Option<&MicroContext>,
    ) -> Self {
        let observation = MacroObservation::from_game_with_context(game, micro_context);
        let legal = legal_macro_actions(game);
        let chosen_index = chosen.and_then(|chosen| legal_action_index(&legal, chosen));
        Self {
            observation,
            legal,
            chosen_index,
        }
    }
}

pub(super) fn terminal_end(game: &Game) -> Option<RunEnd> {
    match game.stage {
        Stage::End(End::Win) => Some(RunEnd::Win),
        Stage::End(End::Lose) => Some(RunEnd::Lose),
        _ => None,
    }
}

/// Post-step observation. Only encoded when logging is enabled.
pub(super) fn capture_next_observation(
    logging: &Option<RunLogging<'_>>,
    game: &Game,
    micro_context: Option<&MicroContext>,
) -> Option<MacroObservation> {
    logging
        .as_ref()
        .map(|_| MacroObservation::from_game_with_context(game, micro_context))
}

/// Game-relative win label for a terminal transition.
///
/// The real game is won by clearing the ante-8 Boss Blind. A run that later
/// loses in endless mode still won the game, so any `final_ante > 8` implies
/// the ante-8 win. At exactly ante 8 the outcome is ambiguous (win versus a loss
/// on the Boss), so `end` decides. A configured cap below 8 cannot establish a
/// game win, and a harness step cap is not a game outcome, so both are `None`
/// and downstream labelers mask the win target.
pub(crate) fn won_game(final_ante: usize, ante_cap: usize, end: RunEnd) -> Option<bool> {
    if ante_cap < GAME_WIN_ANTE || end == RunEnd::StepCap {
        return None;
    }
    Some(final_ante > GAME_WIN_ANTE || (final_ante == GAME_WIN_ANTE && end == RunEnd::Win))
}

/// Append one record. A no-op when logging is disabled.
#[allow(clippy::too_many_arguments)]
pub(super) fn log_transition(
    logging: &mut Option<RunLogging<'_>>,
    step: usize,
    pending: Option<PendingTransition>,
    chosen: Option<&MacroAction>,
    exploratory: bool,
    next_observation: Option<MacroObservation>,
    micro: Option<MicroSummary>,
    search: Option<SearchSummary>,
    end: Option<RunEnd>,
    final_ante: usize,
    ante_cap: usize,
) -> Result<(), RunError> {
    let (Some(logging), Some(pending)) = (logging.as_mut(), pending) else {
        return Ok(());
    };
    let mut record = TransitionRecord::new(
        logging.run_id.clone(),
        logging.seed,
        step,
        pending.observation,
        pending.legal,
    );
    record.chosen_action_index = pending.chosen_index;
    record.chosen_action = chosen.cloned();
    record.exploratory = exploratory;
    record.next_observation = next_observation;
    record.micro = micro;
    record.search = search;
    if let Some(end) = end {
        record.done = true;
        record.final_ante = Some(final_ante);
        record.ante_cap = Some(ante_cap);
        record.won_game = won_game(final_ante, ante_cap, end);
        match end {
            RunEnd::Win => {
                record.reward = 1.0;
                record.win = Some(true);
                record.end_reason = Some("win".to_string());
            }
            RunEnd::Lose => {
                record.reward = -1.0;
                record.win = Some(false);
                record.end_reason = Some("lose".to_string());
            }
            RunEnd::StepCap => {
                // Harness termination, not a game outcome.
                record.reward = 0.0;
                record.win = None;
                record.end_reason = Some("step_cap".to_string());
            }
        }
    }
    logging
        .logger
        .append(&record)
        .map_err(|error| RunError::Logging(error.to_string()))
}
