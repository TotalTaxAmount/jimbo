//! State, blind, run, and search-fixture execution modes.

use std::{
    error::Error,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    sync::Arc,
    time::Instant,
};

use balatro_rs::{
    game::Game,
    stage::{Blind, Stage},
};
use balatro_types::BossBlind;
use jimbo::engine::{
    Macro,
    fixture::RunFixture,
    macros::{
        Exploration, MacroSearch, MicroConfigSummary, MicroOutcome, MicroSummary, SearchConfig,
        SearchDecision, SuccessiveHalvingConfig, TransitionLogger, fast_micro_config,
        legal_macro_actions,
    },
    micro::{Action as MicroAction, BlindIntent, Micro},
    run::{
        DecisionCapture, MacroCounts, RunConfig, RunEnd, RunError, RunLogging, RunProgress,
        new_run_with_setup, play_run_logged, play_run_searched,
    },
};

use crate::{
    cases::{CaseMeta, case_seed, generate_case},
    cli::Cli,
    config::{BenchConfig, boxed},
    fixtures::{FixtureRun, fixture_name, write_saved_fixture},
    plan::{apply_and_validate, apply_plan_only, plan_signature},
    report::{Summary, panic_message, progress, record_failure},
};

const MAX_BLIND_STEPS: usize = 200;

pub(super) fn run_states(
    config: &BenchConfig,
    micro: &Micro,
    campaign_seed: u64,
    deterministic: bool,
) -> Result<Summary, Box<dyn Error + Send + Sync>> {
    let mut summary = Summary {
        mode: "states",
        ..Summary::default()
    };
    let total = config.cases;

    for index in 0..total {
        let case = generate_case(config, campaign_seed, index).map_err(boxed)?;
        summary.cases += 1;
        let meta = case.meta;
        let mut failed = false;

        let start = Instant::now();
        let decision = catch_unwind(AssertUnwindSafe(|| micro.decide(&case.game)));
        summary.latencies.push(start.elapsed());

        match decision {
            Ok(plan) => {
                if failed_before_validation(deterministic, config, index) {
                    let start = Instant::now();
                    let again = catch_unwind(AssertUnwindSafe(|| micro.decide(&case.game)));
                    summary.latencies.push(start.elapsed());
                    match again {
                        Ok(second) if plan_signature(&plan) != plan_signature(&second) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &case.game,
                                Some(&plan),
                                "determinism",
                                "decide returned a different plan on a rerun",
                            );
                        }
                        Err(payload) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &case.game,
                                Some(&plan),
                                "panic",
                                &format!("decide panicked on rerun: {}", panic_message(payload)),
                            );
                        }
                        _ => {}
                    }
                }

                let outcome =
                    catch_unwind(AssertUnwindSafe(|| apply_and_validate(&case.game, &plan)));
                match outcome {
                    Ok(Ok(_)) => {}
                    Ok(Err(error)) => {
                        failed = true;
                        record_failure(
                            &mut summary,
                            config,
                            meta,
                            &case.game,
                            Some(&plan),
                            error.kind(),
                            error.message(),
                        );
                    }
                    Err(payload) => {
                        failed = true;
                        record_failure(
                            &mut summary,
                            config,
                            meta,
                            &case.game,
                            Some(&plan),
                            "panic",
                            &format!("applying plan panicked: {}", panic_message(payload)),
                        );
                    }
                }
            }
            Err(payload) => {
                failed = true;
                record_failure(
                    &mut summary,
                    config,
                    meta,
                    &case.game,
                    None,
                    "panic",
                    &format!("decide panicked: {}", panic_message(payload)),
                );
            }
        }

        if !failed {
            summary.ok += 1;
        }
        progress(&summary, total);
    }

    Ok(summary)
}

fn failed_before_validation(deterministic: bool, config: &BenchConfig, index: usize) -> bool {
    deterministic && config.determinism_every > 0 && index.is_multiple_of(config.determinism_every)
}

/// Metadata for a full-run failure. Unlike a generated case, a run has no
/// fixed virtual ante or blind, so report the state it failed in.
fn run_meta(campaign_seed: u64, index: usize, game: &Game) -> CaseMeta {
    CaseMeta {
        index,
        seed: campaign_seed,
        case_seed: case_seed(campaign_seed, index),
        deck: game.deck_variant,
        stake: game.stake,
        virtual_ante: game.ante_current.as_usize(),
        blind: game.blind.unwrap_or(Blind::Small),
        boss: game.current_boss.unwrap_or(BossBlind::Hook),
        target: game.required_score(),
        round: game.round,
    }
}

/// Metadata for a run identified by `--run-seed`. There is no campaign case
/// generation, so the exact run seed is both the campaign and case seed.
fn exact_run_meta(run_seed: u64, game: &Game) -> CaseMeta {
    CaseMeta {
        index: 0,
        seed: run_seed,
        case_seed: run_seed,
        ..run_meta(run_seed, 0, game)
    }
}

pub(super) fn build_search_config(cli: &Cli, rollouts: usize) -> SearchConfig {
    let defaults = SuccessiveHalvingConfig::default();
    let successive_halving = (!cli.no_search_halving).then(|| SuccessiveHalvingConfig {
        keep_fraction: cli.search_keep_fraction.unwrap_or(defaults.keep_fraction),
        extra_rollouts: cli.search_extra_rollouts.unwrap_or(defaults.extra_rollouts),
    });
    SearchConfig {
        rollouts_per_action: rollouts.max(1),
        max_actions: cli
            .search_max_actions
            .unwrap_or(SearchConfig::default().max_actions),
        parallel: !cli.search_serial,
        fast_micro: cli.search_fast.then(fast_micro_config),
        successive_halving,
        shadow: cli.search_shadow,
        hard_only: cli.search_hard_only,
        ..SearchConfig::default()
    }
}

/// Human-readable halving schedule for fixture/config output.
pub(super) fn halving_label(config: &SearchConfig) -> String {
    match config.successive_halving {
        Some(halving) => format!(
            "keep={:.2},extra={}",
            halving.keep_fraction, halving.extra_rollouts
        ),
        None => "off".to_string(),
    }
}

/// Outcome of one `--search-fixture` evaluation.
#[derive(Debug)]
pub(super) enum SearchFixtureResult {
    Searched(SearchDecision),
    /// The fixture stage has no macro actions (Blind, TarotHand, SpectralHand,
    /// End). `blind` distinguishes the expected Blind case from an error.
    NoMacroActions {
        blind: bool,
    },
}

/// Evaluate one fixture state with macro search and print the target.
pub(super) fn run_search_fixture(
    fixture: &RunFixture,
    micro: &Micro,
    config: SearchConfig,
) -> Result<SearchFixtureResult, String> {
    let game = &fixture.game;
    println!(
        "search-fixture: {} (seed {}, ante {}, cap {}, {})",
        fixture.name,
        fixture.seed,
        fixture.ante,
        fixture.cap,
        if fixture.notes.trim().is_empty() {
            "no notes"
        } else {
            fixture.notes.trim()
        }
    );
    println!("stage: {:?}", game.stage);
    println!(
        "search config: rollouts_per_action={} max_actions={} parallel={} crn={} fast_micro={} worlds={} halving={}",
        config.rollouts_per_action,
        config.max_actions,
        config.parallel,
        config.common_random_numbers,
        config.fast_micro.is_some(),
        config
            .fast_micro
            .as_ref()
            .map_or_else(|| micro.config().worlds, |fast| fast.worlds),
        halving_label(&config)
    );

    if matches!(game.stage, Stage::Blind(_)) {
        println!(
            "search-fixture: fixture starts in Blind; macro search has no non-blind action at this stage (Micro owns blind decisions)"
        );
        return Ok(SearchFixtureResult::NoMacroActions { blind: true });
    }
    if legal_macro_actions(game).is_empty() {
        println!(
            "search-fixture: no legal macro actions at stage {:?}",
            game.stage
        );
        return Ok(SearchFixtureResult::NoMacroActions { blind: false });
    }

    let macros = Macro::default();
    let search = MacroSearch::new(micro, &macros, config);
    let started = Instant::now();
    let decision = search.choose(game).ok_or_else(|| {
        format!(
            "search returned no decision at stage {:?} despite legal macro actions",
            game.stage
        )
    })?;
    let elapsed = started.elapsed();
    let completed = decision
        .stats
        .iter()
        .map(|stats| stats.trials)
        .sum::<usize>();
    let stage1_completed = decision
        .stats
        .iter()
        .map(|stats| stats.stage1_trials)
        .sum::<usize>();
    let stage2_completed = decision
        .stats
        .iter()
        .map(|stats| stats.stage2_trials)
        .sum::<usize>();
    let promoted = decision.stats.iter().filter(|stats| stats.promoted).count();
    let rate = if elapsed.as_secs_f64() > 0.0 {
        completed as f64 / elapsed.as_secs_f64()
    } else {
        f64::INFINITY
    };

    println!(
        "chosen: {:?} [{}] (legal index {})",
        decision.chosen,
        decision.chosen.key(),
        decision
            .stats
            .iter()
            .find(|stats| stats.action == decision.chosen)
            .map(|stats| stats.legal_index)
            .unwrap_or(0)
    );
    println!(
        "search: {} legal action(s), {} evaluated, {} promoted, {} completed trials (stage 1: {}, stage 2: {}) at cap {} in {:.3}s ({:.2} rollouts/s)",
        decision.legal_action_count,
        decision.stats.len(),
        promoted,
        completed,
        stage1_completed,
        stage2_completed,
        decision.ante_cap,
        elapsed.as_secs_f64(),
        rate
    );
    println!(
        "  {:<5} {:<28} {:>4} {:>4} {:>6} {:>5} {:>8} {:>8} {:>5} {:>9} {:>8} {:>9} {:>9} {:>9} {:<4} antes",
        "index",
        "action",
        "s1",
        "s2",
        "trials",
        "wins",
        "win_rate",
        "lower",
        "gwin",
        "gwin_rate",
        "glower",
        "mean_ante",
        "mean_win",
        "gmean_win",
        "keep"
    );
    println!(
        "  legend: wins/win_rate/lower/mean_win are cap-relative (RunEnd::Win); gwin/gwin_rate/glower/gmean_win are game-relative to the real ante-8 win"
    );
    for stats in &decision.stats {
        println!(
            "  {:<5} {:<28} {:>4} {:>4} {:>6} {:>5} {:>8.3} {:>8.3} {:>5} {:>9.3} {:>8.3} {:>9.2} {:>9.2} {:>9.2} {:<4} {:?}",
            stats.legal_index,
            stats.key,
            stats.stage1_trials,
            stats.stage2_trials,
            stats.trials,
            stats.wins,
            stats.win_rate,
            stats.win_lower_bound,
            stats.game_wins,
            stats.game_win_rate,
            stats.game_win_lower_bound,
            stats.mean_final_ante,
            stats.mean_final_ante_on_win,
            stats.mean_final_ante_on_game_win,
            if stats.promoted { "yes" } else { "no" },
            stats.final_antes
        );
    }

    Ok(SearchFixtureResult::Searched(decision))
}

/// Run full simulated runs from ante 1 (or a saved fixture) to
/// `config.ante_cap`.
///
/// `exact_run_seed` selects the single-run `--run-seed` path: one
/// `new_run_with_setup(seed, ante_cap, deck, stake)` instead of a campaign
/// case derived from `campaign_seed`, with `run-<seed>` as the
/// transition-log run id.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_runs(
    config: &BenchConfig,
    micro: &Micro,
    campaign_seed: u64,
    exact_run_seed: Option<u64>,
    explore: f64,
    search_config: Option<SearchConfig>,
    transition_path: Option<&Path>,
    capture: Option<Arc<DecisionCapture>>,
    fixture_run: FixtureRun<'_>,
) -> Result<Summary, Box<dyn Error + Send + Sync>> {
    let FixtureRun {
        fixture,
        save: save_fixture,
        save_ante: save_fixture_ante,
    } = fixture_run;
    let mut summary = Summary {
        mode: "run",
        ante_cap: config.ante_cap,
        ..Summary::default()
    };
    let total = if fixture.is_some() || exact_run_seed.is_some() {
        1
    } else {
        config.cases
    };
    let mut run_config = RunConfig::new(config.ante_cap);
    run_config.capture = capture;
    let macros = Macro::default();
    let search = search_config.map(|config| MacroSearch::new(micro, &macros, config));
    let save_ante = save_fixture_ante.unwrap_or(config.ante_cap);
    let micro_config = MicroConfigSummary {
        worlds: micro.log_worlds(),
        risk_epsilon: micro.log_risk_epsilon(),
        recursive_depth: micro.log_recursive_depth(),
        search_budget_ms: micro.log_search_budget_ms(),
        fast_scoring: micro.log_fast_scoring(),
    };
    let mut transition_logger = match transition_path {
        Some(path) => Some(
            TransitionLogger::create(path)
                .map_err(|error| format!("create transition log {}: {error}", path.display()))?,
        ),
        None => None,
    };

    if let Some(fixture) = fixture {
        println!(
            "fixture: {} (seed {}, ante {}, cap {}, {})",
            fixture.name,
            fixture.seed,
            fixture.ante,
            fixture.cap,
            if fixture.notes.trim().is_empty() {
                "no notes"
            } else {
                fixture.notes.trim()
            }
        );
    }

    for index in 0..total {
        summary.cases += 1;
        let seed = match (fixture, exact_run_seed) {
            (Some(fixture), _) => fixture.seed,
            (None, Some(run_seed)) => run_seed,
            (None, None) => case_seed(campaign_seed, index),
        };
        let run_id = match (fixture, exact_run_seed) {
            (Some(fixture), _) => format!("fixture-{}-{index}", fixture.name),
            (None, Some(run_seed)) => format!("run-{run_seed}"),
            (None, None) => format!("{campaign_seed}-{index}"),
        };
        run_config.progress = (config.progress_every > 0).then(|| RunProgress {
            every: config.progress_every,
            label: format!("run={run_id} seed={seed}"),
        });
        let meta = |game: &Game| match exact_run_seed {
            Some(run_seed) => exact_run_meta(run_seed, game),
            None => run_meta(campaign_seed, index, game),
        };
        let exploration = Exploration::new(explore, seed, run_id.clone());
        let mut game = match fixture {
            Some(fixture) => fixture.game.clone(),
            None => new_run_with_setup(seed, config.ante_cap, config.deck, config.stake)
                .map_err(|error| boxed(format!("case {index}: {error}")))?,
        };
        let mut save_snapshot: Option<Game> = None;

        let outcome = {
            let mut blind_step = |state: &mut Game,
                                  intent: Option<BlindIntent>|
             -> Result<Option<MicroSummary>, String> {
                if save_fixture.is_some() && state.ante_current.as_usize() >= save_ante {
                    if save_fixture_ante.is_some() {
                        // An explicit ante pins the first state reached there;
                        // the run may later lose.
                        if save_snapshot.is_none() {
                            save_snapshot = Some(state.clone());
                        }
                    } else {
                        // Default: keep the latest state at the cap so a win
                        // saves the winning blind's starting position.
                        save_snapshot = Some(state.clone());
                    }
                }
                let start = Instant::now();
                let decision = catch_unwind(AssertUnwindSafe(|| match intent {
                    Some(intent) => micro.decide_with_intent(state, intent),
                    None => micro.decide(state),
                }));
                summary.latencies.push(start.elapsed());
                let plan = match decision {
                    Ok(plan) => plan,
                    Err(payload) => {
                        let message = format!("decide panicked: {}", panic_message(payload));
                        record_failure(
                            &mut summary,
                            config,
                            meta(state),
                            state,
                            None,
                            "panic",
                            &message,
                        );
                        return Err(message);
                    }
                };

                let applied = catch_unwind(AssertUnwindSafe(|| apply_plan_only(state, &plan)));
                match applied {
                    Ok(Ok(applied)) => {
                        // A clear's margin is the planner's pre-action score
                        // prediction above the blind target, clamped at zero.
                        // It is an estimate, not a hidden-card reveal.
                        let margin = if applied.cleared {
                            let required_score = state.required_score();
                            plan.predicted.as_ref().map(|prediction| {
                                (applied.score_before + prediction.score - required_score).max(0.0)
                            })
                        } else {
                            None
                        };
                        let micro = MicroSummary {
                            action: match &plan.action {
                                MicroAction::Play => "play".to_string(),
                                MicroAction::Discard(_) => "discard".to_string(),
                            },
                            intent,
                            predicted: plan.predicted.as_ref().map(|prediction| prediction.score),
                            p_clear: plan.p_clear,
                            expected_cash: plan.expected_cash,
                            config: micro_config.clone(),
                            outcome: MicroOutcome {
                                cleared_blind: applied.cleared,
                                lost_run: applied.lost,
                                score_delta: (!applied.cleared && !applied.lost)
                                    .then_some(applied.actual_score),
                                money_delta: applied.actual_money,
                                margin,
                            },
                        };
                        *state = applied.after;
                        Ok(Some(micro))
                    }
                    Ok(Err(error)) => {
                        record_failure(
                            &mut summary,
                            config,
                            meta(state),
                            state,
                            Some(&plan),
                            error.kind(),
                            error.message(),
                        );
                        Err(error.message().to_string())
                    }
                    Err(payload) => {
                        let message = format!("applying plan panicked: {}", panic_message(payload));
                        record_failure(
                            &mut summary,
                            config,
                            meta(state),
                            state,
                            Some(&plan),
                            "panic",
                            &message,
                        );
                        Err(message)
                    }
                }
            };
            let logging = transition_logger.as_mut().map(|logger| RunLogging {
                logger,
                run_id,
                seed,
            });
            match &search {
                Some(search) => play_run_searched(
                    &mut game,
                    &run_config,
                    &macros,
                    exploration,
                    logging,
                    search,
                    &mut blind_step,
                ),
                None => play_run_logged(
                    &mut game,
                    &run_config,
                    &macros,
                    exploration,
                    logging,
                    &mut blind_step,
                ),
            }
        };

        match outcome {
            Ok(outcome) => {
                summary.run_antes.push(outcome.final_ante);
                summary.run_ends.push((outcome.final_ante, outcome.end));
                summary.run_time += outcome.elapsed;
                summary.run_decisions += outcome.steps;
                summary.run_shops += outcome.shops;
                summary.macro_counts.merge(outcome.macro_counts);
                summary.money_total += outcome.money as u64;
                summary.money_cases += 1;
                if outcome.shops > 0 {
                    summary.reached_shop += 1;
                }
                let end = match outcome.end {
                    RunEnd::Win => {
                        summary.wins += 1;
                        summary.win_antes.push(outcome.final_ante);
                        "win"
                    }
                    RunEnd::Lose => {
                        summary.losses += 1;
                        "loss"
                    }
                    RunEnd::StepCap => {
                        record_failure(
                            &mut summary,
                            config,
                            meta(&game),
                            &game,
                            None,
                            "invalid-plan",
                            "full run did not terminate within the step cap",
                        );
                        "step-cap"
                    }
                };
                println!(
                    "run {index}: {end}, ante {}, ${}, shops {}, steps {}, {:.2}s, macro [{}]",
                    outcome.final_ante,
                    outcome.money,
                    outcome.shops,
                    outcome.steps,
                    outcome.elapsed.as_secs_f64(),
                    macro_summary(outcome.macro_counts)
                );
                if let Some(path) = save_fixture {
                    let should_save = outcome.end == RunEnd::Win || save_fixture_ante.is_some();
                    match (should_save, save_snapshot.take()) {
                        (true, Some(snapshot)) => {
                            if let Err(error) = write_saved_fixture(
                                path,
                                &fixture_name(path),
                                seed,
                                config.ante_cap,
                                snapshot,
                                outcome.final_ante,
                            ) {
                                return Err(boxed(format!(
                                    "save fixture {}: {error}",
                                    path.display()
                                )));
                            } else {
                                println!(
                                    "saved fixture {} at ante {}",
                                    path.display(),
                                    outcome.final_ante
                                );
                            }
                        }
                        (true, None) => println!(
                            "save-fixture: run ended before reaching ante {save_ante}; nothing written"
                        ),
                        (false, _) => {}
                    }
                }
                if outcome.end != RunEnd::StepCap {
                    summary.ok += 1;
                }
            }
            Err(RunError::BlindFailed(_)) => {
                // The blind step already recorded its own failure.
            }
            Err(error) => {
                record_failure(
                    &mut summary,
                    config,
                    meta(&game),
                    &game,
                    None,
                    "apply",
                    &error.to_string(),
                );
            }
        }

        progress(&summary, total);
    }

    Ok(summary)
}

fn macro_summary(counts: MacroCounts) -> String {
    counts
        .entries()
        .iter()
        .map(|(name, count)| format!("{name}={count}"))
        .chain(std::iter::once(format!("total={}", counts.total())))
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) fn run_blind(
    config: &BenchConfig,
    micro: &Micro,
    campaign_seed: u64,
) -> Result<Summary, Box<dyn Error + Send + Sync>> {
    let mut summary = Summary {
        mode: "blind",
        ..Summary::default()
    };
    let total = config.cases;

    for index in 0..total {
        let case = generate_case(config, campaign_seed, index).map_err(boxed)?;
        summary.cases += 1;
        let meta = case.meta;
        let mut state = case.game;
        let mut failed = false;
        let mut cleared = false;
        let mut lost = false;

        for _step in 0..MAX_BLIND_STEPS {
            match &state.stage {
                Stage::Blind(_) => {
                    let start = Instant::now();
                    let decision = catch_unwind(AssertUnwindSafe(|| micro.decide(&state)));
                    summary.latencies.push(start.elapsed());
                    let plan = match decision {
                        Ok(plan) => plan,
                        Err(payload) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &state,
                                None,
                                "panic",
                                &format!("decide panicked: {}", panic_message(payload)),
                            );
                            break;
                        }
                    };
                    let outcome =
                        catch_unwind(AssertUnwindSafe(|| apply_and_validate(&state, &plan)));
                    match outcome {
                        Ok(Ok(applied)) => {
                            cleared = applied.cleared;
                            lost = applied.lost;
                            state = applied.after;
                            if cleared || lost {
                                break;
                            }
                        }
                        Ok(Err(error)) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &state,
                                Some(&plan),
                                error.kind(),
                                error.message(),
                            );
                            break;
                        }
                        Err(payload) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &state,
                                Some(&plan),
                                "panic",
                                &format!("applying plan panicked: {}", panic_message(payload)),
                            );
                            break;
                        }
                    }
                }
                Stage::PostBlind() => {
                    cleared = true;
                    break;
                }
                Stage::End(_) => {
                    lost = true;
                    break;
                }
                Stage::Shop() => break,
                other => {
                    failed = true;
                    record_failure(
                        &mut summary,
                        config,
                        meta,
                        &state,
                        None,
                        "invalid-plan",
                        &format!("unexpected stage {other:?}"),
                    );
                    break;
                }
            }
        }

        if !failed && !cleared && !lost {
            failed = true;
            record_failure(
                &mut summary,
                config,
                meta,
                &state,
                None,
                "invalid-plan",
                "blind did not terminate within the step cap",
            );
        }

        if !failed {
            if cleared {
                summary.clears += 1;
            } else if lost {
                summary.losses += 1;
            }
        }

        if !failed {
            summary.ok += 1;
        }
        progress(&summary, total);
    }

    Ok(summary)
}
