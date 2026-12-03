//! Rollout evaluation, root selection, and debug logging.

use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use balatro_rs::{card::card_display, game::Game};
use log::debug;
use rayon::prelude::*;

use crate::rollout::{self, Strategy, Trial, TrialStatus, World};
use crate::search::roots::{RootCandidate, RootKind};
use crate::{Micro, TOP_LINE_LOG_LIMIT, search};

#[derive(Default, Clone)]
pub(crate) struct Stats {
    /// Terminal trials that are safe to compare: cleared, won, or lost.
    pub(crate) trials: usize,
    /// Successful terminal trials: ordinary clears plus final wins.
    pub(crate) clears: usize,
    pub(crate) wins: usize,
    pub(crate) losses: usize,
    pub(crate) incomplete: usize,
    pub(crate) horizon: usize,
    pub(crate) deadline: usize,
    pub(crate) invalid: usize,
    pub(crate) cash_sum: f64,
    pub(crate) margin_sum: f64,
    pub(crate) progress_sum: f64,
}

impl Stats {
    pub(crate) fn add(&mut self, trial: Trial) {
        match trial.status {
            TrialStatus::Cleared | TrialStatus::Won => {
                self.trials += 1;
                self.clears += 1;
                if trial.status == TrialStatus::Won {
                    self.wins += 1;
                }
                self.progress_sum += trial.progress;
                self.cash_sum += trial.cash as f64;
                self.margin_sum += trial.margin;
            }
            TrialStatus::Lost => {
                self.trials += 1;
                self.losses += 1;
                self.progress_sum += trial.progress;
            }
            TrialStatus::Horizon => {
                self.incomplete += 1;
                self.horizon += 1;
            }
            TrialStatus::Deadline => {
                self.incomplete += 1;
                self.deadline += 1;
            }
            TrialStatus::Invalid => {
                self.incomplete += 1;
                self.invalid += 1;
            }
        }
    }

    pub(crate) fn p(&self) -> f64 {
        if self.trials == 0 {
            0.0
        } else {
            self.clears as f64 / self.trials as f64
        }
    }

    pub(crate) fn mean_cash(&self) -> f64 {
        if self.clears == 0 {
            0.0
        } else {
            self.cash_sum / self.clears as f64
        }
    }

    pub(crate) fn mean_margin(&self) -> f64 {
        if self.clears == 0 {
            0.0
        } else {
            self.margin_sum / self.clears as f64
        }
    }

    pub(crate) fn mean_progress(&self) -> f64 {
        if self.trials == 0 {
            0.0
        } else {
            self.progress_sum / self.trials as f64
        }
    }
}

impl Micro {
    fn evaluate_root_task(
        &self,
        game: &Game,
        root: &RootCandidate,
        world: &World,
        trial: usize,
        deadline: Option<Instant>,
    ) -> Option<Trial> {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return None;
        }
        let seed = game
            .seed
            .wrapping_add((trial as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        let result = search::evaluate_root(
            game,
            &root.action,
            world,
            &self.inner,
            &Strategy::Rush,
            self.recursive_depth,
            deadline,
            seed,
        );
        // If the budget expired inside the recursive search, skip this task
        // instead of scoring a default failure.
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return None;
        }
        Some(
            result
                .or_else(|| {
                    rollout::simulate(
                        game,
                        &root.action,
                        world,
                        &self.inner,
                        &Strategy::Rush,
                        seed,
                        deadline,
                    )
                })
                .unwrap_or_else(|| {
                    let status = if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                        TrialStatus::Deadline
                    } else {
                        TrialStatus::Invalid
                    };
                    Trial::terminal(status, 0, 0.0, game.score)
                }),
        )
    }
    pub(crate) fn evaluate(
        &self,
        game: &Game,
        roots: &[RootCandidate],
        worlds: &[World],
    ) -> Vec<Stats> {
        let start = Instant::now();
        let deadline = self.search_budget.map(|budget| start + budget);

        // Each independent (root, world) pair is one job. Jobs are listed
        // world-major so reductions add each root's trials in world order,
        // matching the old world-at-a-time accumulation exactly.
        let jobs: Vec<(usize, usize)> = (0..worlds.len())
            .flat_map(|world| (0..roots.len()).map(move |root| (root, world)))
            .collect();
        crate::profile::evaluate_jobs(jobs.len() as u64);
        let admitted: Vec<AtomicU8> = (0..worlds.len()).map(|_| AtomicU8::new(0)).collect();
        let run_job = |job: &(usize, usize)| -> Option<(usize, usize, Trial)> {
            let (root, world) = *job;
            if !admit_world(&admitted[world], deadline) {
                return None;
            }
            // Once a world is admitted, finish all of its roots. The deadline
            // only gates new worlds, so every root keeps the same paired
            // sample count; cutting mid-world would bias the comparison.
            self.evaluate_root_task(game, &roots[root], &worlds[world], world, None)
                .map(|trial| (world, root, trial))
        };

        let outcomes: Vec<Option<(usize, usize, Trial)>> = if self.parallel {
            jobs.par_iter().map(run_job).collect()
        } else {
            jobs.iter().map(run_job).collect()
        };

        // A world is usable only when every root produced a terminal Trial.
        // Horizon/deadline/invalid outcomes remove the whole world, preserving
        // paired samples and a common denominator across roots.
        let mut world_trials: Vec<Vec<Option<Trial>>> = vec![vec![None; roots.len()]; worlds.len()];
        for (world, root, trial) in outcomes.into_iter().flatten() {
            world_trials[world][root] = Some(trial);
        }

        let admitted_flags: Vec<bool> = (0..worlds.len())
            .map(|world| deadline.is_none() || admitted[world].load(Ordering::Acquire) == 1)
            .collect();
        let (stats, report) = aggregate_world_trials(&world_trials, &admitted_flags);
        crate::profile::evaluate_outcomes(
            report.incomplete as u64,
            report.horizon_trials as u64,
            report.deadline_trials as u64,
            report.invalid_count as u64,
        );
        debug!(
            "evaluate: worlds={} admitted={} complete={} incomplete={} rejected={} horizon_trials={} deadline_trials={} invalid_count={} roots={} trials={} took {:.2}s",
            report.requested,
            report.admitted,
            report.complete,
            report.incomplete,
            report.rejected(),
            report.horizon_trials,
            report.deadline_trials,
            report.invalid_count,
            roots.len(),
            stats.first().map_or(0, |stats| stats.trials),
            start.elapsed().as_secs_f64()
        );
        stats
    }
}

#[derive(Default, Debug)]
struct WorldReport {
    requested: usize,
    admitted: usize,
    complete: usize,
    incomplete: usize,
    horizon_trials: usize,
    deadline_trials: usize,
    invalid_count: usize,
}

impl WorldReport {
    fn rejected(&self) -> usize {
        self.requested.saturating_sub(self.admitted)
    }
}

/// Aggregate only complete worlds. A world is complete only when every root
/// produced a terminal `Cleared`/`Won`/`Lost` trial; any horizon, deadline,
/// invalid, or missing trial removes the whole world from every root's Stats.
fn aggregate_world_trials(
    world_trials: &[Vec<Option<Trial>>],
    admitted: &[bool],
) -> (Vec<Stats>, WorldReport) {
    let roots = world_trials.first().map_or(0, Vec::len);
    let mut stats = vec![Stats::default(); roots];
    let mut report = WorldReport {
        requested: world_trials.len(),
        admitted: admitted.iter().filter(|admitted| **admitted).count(),
        ..WorldReport::default()
    };

    for (world, trials) in world_trials.iter().enumerate() {
        if !admitted.get(world).copied().unwrap_or(false) {
            continue;
        }
        if trials.iter().any(Option::is_none) {
            report.incomplete += 1;
            report.invalid_count += 1;
            continue;
        }
        if !trials
            .iter()
            .flatten()
            .all(|trial| trial.status.is_complete())
        {
            report.incomplete += 1;
            for trial in trials.iter().flatten() {
                match trial.status {
                    TrialStatus::Horizon => report.horizon_trials += 1,
                    TrialStatus::Deadline => report.deadline_trials += 1,
                    TrialStatus::Invalid => report.invalid_count += 1,
                    _ => {}
                }
            }
            continue;
        }
        report.complete += 1;
        for (root, trial) in trials.iter().enumerate() {
            if let Some(trial) = trial {
                stats[root].add(trial.clone());
            }
        }
    }

    (stats, report)
}

/// Admit a world exactly once. Unlimited budgets admit every world. With a
/// finite budget the first job to reach a world decides: if the deadline has
/// passed the world is rejected forever, otherwise it is admitted and every
/// root runs without further deadline checks.
///
/// Serial evaluation visits jobs world-major, so this reproduces the old
/// "finish each world, then check the deadline" behaviour. Parallel evaluation
/// may admit several worlds concurrently, so a finite-budget run can complete
/// a different set of worlds than the serial schedule; each completed world is
/// still a full, paired sample.
fn admit_world(state: &AtomicU8, deadline: Option<Instant>) -> bool {
    if deadline.is_none() {
        return true;
    }
    match state.load(Ordering::Acquire) {
        1 => true,
        2 => false,
        _ => {
            let expired = deadline.is_some_and(|deadline| Instant::now() >= deadline);
            let next = if expired { 2 } else { 1 };
            match state.compare_exchange(0, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => !expired,
                Err(1) => true,
                Err(_) => false,
            }
        }
    }
}

pub(crate) fn choose(stats: &[Stats], roots: &[RootCandidate], epsilon: f64) -> Option<usize> {
    let valid: Vec<usize> = (0..stats.len())
        .filter(|index| stats[*index].trials > 0)
        .collect();
    if valid.is_empty() {
        return None;
    }

    let best_p = valid
        .iter()
        .map(|index| stats[*index].p())
        .fold(0.0, f64::max);

    if best_p <= 0.0 {
        return valid.into_iter().max_by(|left, right| {
            stats[*left]
                .mean_progress()
                .partial_cmp(&stats[*right].mean_progress())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let threshold = if best_p >= 1.0 - 1e-9 {
        1.0 - epsilon
    } else {
        best_p - epsilon
    };

    let mut best: Option<(usize, f64, f64, f64, bool)> = None;
    for index in &valid {
        let p = stats[*index].p();
        if p + 1e-9 < threshold {
            continue;
        }
        let cash = stats[*index].mean_cash();
        let margin = stats[*index].mean_margin();
        let is_play = matches!(roots[*index].kind, RootKind::Play { .. });
        let better = best.is_none_or(|(_, best_cash, best_p, best_margin, best_is_play)| {
            cash > best_cash + 1e-9
                || ((cash - best_cash).abs() <= 1e-9
                    && (p > best_p + 1e-9
                        || ((p - best_p).abs() <= 1e-9
                            && (margin > best_margin + 1e-9
                                || ((margin - best_margin).abs() <= 1e-9
                                    && is_play
                                    && !best_is_play)))))
        });
        if better {
            best = Some((*index, cash, p, margin, is_play));
        }
    }

    best.map(|(index, _, _, _, _)| index).or_else(|| {
        valid.into_iter().max_by(|left, right| {
            stats[*left]
                .p()
                .partial_cmp(&stats[*right].p())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    })
}

/// Print the candidate lines the planner found this decision, ranked by the
/// same survival-first objective the chooser uses. Each line shows the action,
/// the actual cards, the score estimate, and the rollout stats.
pub(crate) fn log_top_lines(roots: &[RootCandidate], stats: &[Stats], chosen: Option<usize>) {
    if !log::log_enabled!(log::Level::Debug) {
        return;
    }
    let mut ranked: Vec<usize> = (0..roots.len())
        .filter(|index| stats[*index].trials > 0)
        .collect();
    ranked.sort_by(|left, right| {
        stats[*right]
            .p()
            .total_cmp(&stats[*left].p())
            .then_with(|| {
                stats[*right]
                    .mean_progress()
                    .total_cmp(&stats[*left].mean_progress())
            })
            .then_with(|| {
                stats[*right]
                    .mean_cash()
                    .total_cmp(&stats[*left].mean_cash())
            })
    });

    let chosen_label = chosen
        .and_then(|index| roots.get(index))
        .map(|root| root.label.as_str())
        .unwrap_or("none");
    if ranked.is_empty() {
        debug!(
            "top lines: no completed trials ({} roots, chosen {chosen_label})",
            roots.len()
        );
        return;
    }

    debug!(
        "top lines ({} of {} roots, chosen {chosen_label}):",
        ranked.len().min(TOP_LINE_LOG_LIMIT),
        roots.len()
    );
    for (rank, index) in ranked.into_iter().take(TOP_LINE_LOG_LIMIT).enumerate() {
        let root = &roots[index];
        let stat = &stats[index];
        let cards = match (&root.action.play, &root.action.discard) {
            (Some(cards), _) | (_, Some(cards)) => {
                cards.iter().map(card_display).collect::<Vec<_>>().join(" ")
            }
            _ => String::new(),
        };
        let score = match &root.kind {
            RootKind::Play { evaluation, .. } => format!(
                " score~{:.0} ({}..{})",
                evaluation.score, evaluation.min_score, evaluation.max_score
            ),
            RootKind::Discard { .. } => String::new(),
        };
        let marker = if Some(index) == chosen {
            " <- chosen"
        } else {
            ""
        };
        debug!(
            "  #{} {} cards={}{} p={:.2} cash={:.1} progress={:.0} margin={:.0} trials={}{}",
            rank + 1,
            root.label,
            cards,
            score,
            stat.p(),
            stat.mean_cash(),
            stat.mean_progress(),
            stat.mean_margin(),
            stat.trials,
            marker
        );
    }
}

#[cfg(test)]
mod tests;
