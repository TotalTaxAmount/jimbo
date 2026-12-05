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
    let track_search = log_search || config.progress.is_some();
    let choose_macro = |game: &Game, step: usize| -> MacroChoice {
        let choice = exploration.choose_labeled(game, macros.run_action(game), step);
        if choice.exploratory {
            // Data generation wants a search target even when exploration
            // overrode the recommendation. Skip the extra search when nothing
            // will be logged.
            let search_summary = if track_search {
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
    let mut search_states = 0usize;
    let mut search_actions = 0usize;
    let mut search_trials = 0usize;
    let mut last_progress = Instant::now();
    let mut next_progress = config
        .progress
        .as_ref()
        .map(|progress| progress.every.max(1))
        .unwrap_or(usize::MAX);

    let end = 'run: loop {
        // The current-blind estimate is only meaningful while a blind is in
        // progress. Any other stage clears it; last-blind feedback persists.
        if !matches!(game.stage, Stage::Blind(_)) {
            micro_context.current_blind = None;
            blind_macro_done = false;
        }

        maybe_print_progress(
            config.progress.as_ref(),
            game,
            steps,
            &logging,
            started,
            &mut last_progress,
            &mut next_progress,
            search_states,
            search_actions,
            search_trials,
        );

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
                    account_search(
                        &choice,
                        &mut search_states,
                        &mut search_actions,
                        &mut search_trials,
                    );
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
                    maybe_print_progress(
                        config.progress.as_ref(),
                        game,
                        steps,
                        &logging,
                        started,
                        &mut last_progress,
                        &mut next_progress,
                        search_states,
                        search_actions,
                        search_trials,
                    );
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
                account_search(
                    &choice,
                    &mut search_states,
                    &mut search_actions,
                    &mut search_trials,
                );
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

fn account_search(
    choice: &MacroChoice,
    states: &mut usize,
    actions: &mut usize,
    trials: &mut usize,
) {
    let Some(summary) = &choice.search else {
        return;
    };
    *states += 1;
    *actions += summary.evaluated_action_count;
    *trials += summary
        .stats
        .iter()
        .map(|stats| stats.trials)
        .sum::<usize>();
}

#[allow(clippy::too_many_arguments)]
fn maybe_print_progress(
    progress: Option<&RunProgress>,
    game: &Game,
    steps: usize,
    logging: &Option<RunLogging<'_>>,
    started: Instant,
    last_progress: &mut Instant,
    next_progress: &mut usize,
    search_states: usize,
    search_actions: usize,
    search_trials: usize,
) {
    let Some(progress) = progress else {
        return;
    };
    if steps == 0 {
        return;
    }
    if steps < *next_progress && last_progress.elapsed() < Duration::from_secs(60) {
        return;
    }
    let records = if logging.is_some() { steps } else { 0 };
    eprintln!(
        "progress {} steps={} records={} ante={} stage={} money=${} qstates={} qactions={} trials={} elapsed={:.1}s",
        progress.label,
        steps,
        records,
        game.ante_current.as_usize(),
        progress_stage(game),
        game.money,
        search_states,
        search_actions,
        search_trials,
        started.elapsed().as_secs_f64()
    );
    *last_progress = Instant::now();
    *next_progress = steps.saturating_add(progress.every.max(1));
}

fn progress_stage(game: &Game) -> String {
    match game.stage {
        Stage::PreBlind() => "pre-blind".to_string(),
        Stage::Blind(blind) => format!("blind:{blind:?}"),
        Stage::PostBlind() => "post-blind".to_string(),
        Stage::Shop() => "shop".to_string(),
        Stage::End(End::Win) => "win".to_string(),
        Stage::End(End::Lose) => "lose".to_string(),
        Stage::PackOpen() => "pack".to_string(),
        Stage::TarotHand(_) => "tarot".to_string(),
        Stage::SpectralHand(_) => "spectral".to_string(),
    }
}
