use super::*;

use super::logging::{
    MacroChoice, PendingTransition, capture_next_observation, log_transition, terminal_end,
};

pub(super) fn play_run_inner(
    game: &mut Game,
    config: &RunConfig,
    macros: &Macro,
    exploration: Exploration,
    mut logging: Option<RunLogging<'_>>,
    search: Option<&MacroSearch<'_>>,
    mut apply_blind_step: impl FnMut(
        &mut Game,
        Option<BlindIntent>,
    ) -> Result<Option<MicroSummary>, String>,
) -> Result<RunOutcome, RunError> {
    let started = Instant::now();
    let log_search = logging.is_some();
    let choose_macro = |game: &Game, step: usize| -> MacroChoice {
        let choice = exploration.choose_labeled(game, macros.run_action(game), step);
        if choice.exploratory {
            // Data generation wants a search target even when exploration
            // overrode the recommendation. Skip the extra search when nothing
            // will be logged.
            let search_summary = if log_search {
                search.and_then(|search| {
                    search.choose(game).map(|decision| {
                        SearchSummary::from_decision(&decision, false, search.config())
                    })
                })
            } else {
                None
            };
            return MacroChoice {
                action: choice.action,
                exploratory: true,
                search: search_summary,
            };
        }
        let searchable = search.is_some_and(|search| {
            !search.config().hard_only
                || choice
                    .action
                    .as_ref()
                    .is_some_and(MacroAction::is_hard_decision)
        });
        match search.filter(|_| searchable) {
            Some(search) => match search.choose(game) {
                Some(decision) => {
                    let shadow = search.config().shadow;
                    let summary = SearchSummary::from_decision(&decision, !shadow, search.config());
                    let action = if shadow {
                        choice.action.clone().or(Some(decision.chosen))
                    } else {
                        Some(decision.chosen)
                    };
                    MacroChoice {
                        action,
                        exploratory: false,
                        search: Some(summary),
                    }
                }
                None => MacroChoice {
                    action: choice.action,
                    exploratory: false,
                    search: None,
                },
            },
            None => MacroChoice {
                action: choice.action,
                exploratory: false,
                search: None,
            },
        }
    };
    let mut macro_counts = MacroCounts::default();
    let mut steps = 0usize;
    let mut shops = 0usize;
    let mut blind_steps = 0usize;
    let mut blind_macro_done = false;
    let mut micro_context = MicroContext::default();

    let end = 'run: loop {
        // The current-blind estimate is only meaningful while a blind is in
        // progress. Any other stage clears it; last-blind feedback persists.
        if !matches!(game.stage, Stage::Blind(_)) {
            micro_context.current_blind = None;
            blind_macro_done = false;
        }

        if steps >= config.max_steps {
            if logging.is_some() {
                let pending = PendingTransition::capture(game, None, Some(&micro_context));
                log_transition(
                    &mut logging,
                    steps,
                    Some(pending),
                    None,
                    false,
                    None,
                    None,
                    None,
                    Some(RunEnd::StepCap),
                    game.ante_current.as_usize(),
                    config.ante_cap,
                )?;
            }
            break RunEnd::StepCap;
        }

        if matches!(game.stage, Stage::Blind(_)) {
            blind_steps += 1;
            if blind_steps > config.max_blind_steps {
                return Err(RunError::BlindStepCap {
                    blind: game.blind.unwrap_or(Blind::Small),
                    steps: blind_steps,
                });
            }
        } else {
            blind_steps = 0;
        }

        match game.stage {
            Stage::Blind(_) => {
                // Macro gets exactly one in-blind decision before Micro owns
                // the hand: a Joker sale (Verdant Leaf/Luchador) or an
                // in-hand consumable use. `ContinueBlind` is a no-op that
                // falls through to Micro. This uses no hand or discard, so
                // Micro's last-blind context is untouched.
                if !blind_macro_done {
                    blind_macro_done = true;
                    // Only log/ask when there is a real choice. A blind with
                    // no sellable Joker and no usable consumable goes straight
                    // to Micro and must not manufacture an empty decision.
                    if !legal_macro_actions(game).is_empty() {
                        let action = macros
                            .blind_action(game)
                            .unwrap_or(MacroAction::ContinueBlind);
                        capture_decision(config, &logging, game, steps + 1)?;
                        let pending = logging.is_some().then(|| {
                            PendingTransition::capture(game, Some(&action), Some(&micro_context))
                        });
                        perform(game, action.clone(), &mut macro_counts)?;
                        steps += 1;
                        let end = terminal_end(game);
                        let next = capture_next_observation(&logging, game, Some(&micro_context));
                        log_transition(
                            &mut logging,
                            steps,
                            pending,
                            Some(&action),
                            false,
                            next,
                            None,
                            None,
                            end,
                            game.ante_current.as_usize(),
                            config.ante_cap,
                        )?;
                        if let Some(end) = end {
                            break end;
                        }
                        continue;
                    }
                }
                let pending = logging
                    .is_some()
                    .then(|| PendingTransition::capture(game, None, Some(&micro_context)));
                let blind_ante = game.ante_current.as_usize();
                let blind_name = game.blind.map(|blind| blind_key(blind).to_string());
                let intent = macros.blind_intent(game);
                let micro = apply_blind_step(game, intent).map_err(RunError::BlindFailed)?;
                if let Some(summary) = micro.as_ref() {
                    if summary.outcome.cleared_blind || summary.outcome.lost_run {
                        micro_context.last_blind = Some(LastBlindFeedback {
                            p_clear: summary.p_clear,
                            expected_cash: summary.expected_cash,
                            margin: summary.outcome.margin,
                            cleared: summary.outcome.cleared_blind,
                            ante: blind_ante,
                            blind: blind_name,
                        });
                        micro_context.current_blind = None;
                    } else {
                        micro_context.current_blind = Some(MicroEstimate {
                            p_clear: summary.p_clear,
                            expected_cash: summary.expected_cash,
                        });
                    }
                }
                steps += 1;
                let end = terminal_end(game);
                let next = capture_next_observation(&logging, game, Some(&micro_context));
                log_transition(
                    &mut logging,
                    steps,
                    pending,
                    None,
                    false,
                    next,
                    micro,
                    None,
                    end,
                    game.ante_current.as_usize(),
                    config.ante_cap,
                )?;
                if let Some(end) = end {
                    break end;
                }
            }
            Stage::Shop() => {
                shops += 1;
                loop {
                    if steps >= config.max_steps {
                        if logging.is_some() {
                            let pending =
                                PendingTransition::capture(game, None, Some(&micro_context));
                            log_transition(
                                &mut logging,
                                steps,
                                Some(pending),
                                None,
                                false,
                                None,
                                None,
                                None,
                                Some(RunEnd::StepCap),
                                game.ante_current.as_usize(),
                                config.ante_cap,
                            )?;
                        }
                        break 'run RunEnd::StepCap;
                    }
                    let choice = choose_macro(game, steps);
                    let action = choice.action.unwrap_or(MacroAction::LeaveShop);
                    capture_decision(config, &logging, game, steps + 1)?;
                    let pending = logging.is_some().then(|| {
                        PendingTransition::capture(game, Some(&action), Some(&micro_context))
                    });
                    perform(game, action.clone(), &mut macro_counts)?;
                    steps += 1;
                    let end = terminal_end(game);
                    let next = capture_next_observation(&logging, game, Some(&micro_context));
                    log_transition(
                        &mut logging,
                        steps,
                        pending,
                        Some(&action),
                        choice.exploratory,
                        next,
                        None,
                        choice.search,
                        end,
                        game.ante_current.as_usize(),
                        config.ante_cap,
                    )?;
                    if let Some(end) = end {
                        break 'run end;
                    }
                    // Buying a pack moves to PackOpen; let the outer loop
                    // resolve it instead of leaving the shop from the wrong
                    // stage.
                    if !matches!(game.stage, Stage::Shop()) {
                        break;
                    }
                }
            }
            Stage::End(End::Win) => break RunEnd::Win,
            Stage::End(End::Lose) => break RunEnd::Lose,
            other => {
                let choice = choose_macro(game, steps);
                let Some(action) = choice.action else {
                    return Err(RunError::UnsupportedStage(other));
                };
                capture_decision(config, &logging, game, steps + 1)?;
                let pending = logging
                    .is_some()
                    .then(|| PendingTransition::capture(game, Some(&action), Some(&micro_context)));
                perform(game, action.clone(), &mut macro_counts)?;
                steps += 1;
                let end = terminal_end(game);
                let next = capture_next_observation(&logging, game, Some(&micro_context));
                log_transition(
                    &mut logging,
                    steps,
                    pending,
                    Some(&action),
                    choice.exploratory,
                    next,
                    None,
                    choice.search,
                    end,
                    game.ante_current.as_usize(),
                    config.ante_cap,
                )?;
                if let Some(end) = end {
                    break end;
                }
            }
        }

        if game.ante_current.as_usize() > config.ante_cap {
            // Defensive: a cap mismatch must not let the loop walk into
            // endless antes. Beating the capped Boss normally ends in
            // `Stage::End(Win)` instead.
            let end = if matches!(game.stage, Stage::End(End::Win)) {
                RunEnd::Win
            } else {
                RunEnd::Lose
            };
            if logging.is_some() {
                let pending = PendingTransition::capture(game, None, Some(&micro_context));
                log_transition(
                    &mut logging,
                    steps,
                    Some(pending),
                    None,
                    false,
                    None,
                    None,
                    None,
                    Some(end),
                    game.ante_current.as_usize(),
                    config.ante_cap,
                )?;
            }
            break end;
        }
    };

    if let Some(logging) = logging.as_mut() {
        logging
            .logger
            .flush()
            .map_err(|error| RunError::Logging(error.to_string()))?;
    }

    Ok(RunOutcome {
        end,
        final_ante: game.ante_current.as_usize(),
        money: game.money,
        shops,
        steps,
        macro_counts,
        elapsed: started.elapsed(),
    })
}

fn capture_decision(
    config: &RunConfig,
    logging: &Option<RunLogging<'_>>,
    game: &Game,
    record_step: usize,
) -> Result<(), RunError> {
    let Some(capture) = &config.capture else {
        return Ok(());
    };
    capture
        .write_if_step(
            game,
            record_step,
            config.ante_cap,
            logging.as_ref().map(|logging| logging.run_id.as_str()),
        )
        .map_err(RunError::Fixture)
}

fn perform(
    game: &mut Game,
    action: MacroAction,
    macro_counts: &mut MacroCounts,
) -> Result<(), RunError> {
    let stage = game.stage;
    if let Err(error) = action.clone().execute_sim(game) {
        return Err(RunError::Macro {
            action,
            stage,
            error,
        });
    }
    macro_counts.record(&action);
    Ok(())
}
