//! Rollout evaluation, root selection, and debug logging.

use std::time::Instant;

use balatro_rs::{card::card_display, game::Game};
use log::debug;
use rayon::prelude::*;

use crate::rollout::{self, Strategy, Trial, World};
use crate::search::roots::{RootCandidate, RootKind};
use crate::{Micro, TOP_LINE_LOG_LIMIT, search};

#[derive(Default, Clone)]
pub(crate) struct Stats {
    pub(crate) trials: usize,
    pub(crate) clears: usize,
    pub(crate) cash_sum: f64,
    pub(crate) margin_sum: f64,
    pub(crate) progress_sum: f64,
}

impl Stats {
    pub(crate) fn add(&mut self, trial: Trial) {
        self.trials += 1;
        self.progress_sum += trial.progress;
        if trial.cleared {
            self.clears += 1;
            self.cash_sum += trial.cash as f64;
            self.margin_sum += trial.margin;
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
                .unwrap_or(Trial {
                    cleared: false,
                    cash: 0,
                    margin: 0.0,
                    progress: game.score,
                }),
        )
    }
    /// Evaluate one complete world. Once a world starts it runs to the end,
    /// so every root keeps the same paired sample count; the budget only
    /// decides whether another world starts.
    fn evaluate_world(
        &self,
        game: &Game,
        roots: &[RootCandidate],
        world: &World,
        trial: usize,
        deadline: Option<Instant>,
    ) -> Option<Vec<Trial>> {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return None;
        }
        // Once a world starts, finish it. The deadline only gates new worlds;
        // cutting inside a world loses paired samples and wastes the work
        // already done for the other roots.
        roots
            .iter()
            .map(|root| self.evaluate_root_task(game, root, world, trial, None))
            .collect()
    }
    pub(crate) fn evaluate(
        &self,
        game: &Game,
        roots: &[RootCandidate],
        worlds: &[World],
    ) -> Vec<Stats> {
        let start = Instant::now();
        let deadline = self.search_budget.map(|budget| start + budget);

        let outcomes: Vec<Option<Vec<Trial>>> = if self.parallel {
            worlds
                .par_iter()
                .enumerate()
                .map(|(trial, world)| self.evaluate_world(game, roots, world, trial, deadline))
                .collect()
        } else {
            worlds
                .iter()
                .enumerate()
                .map(|(trial, world)| self.evaluate_world(game, roots, world, trial, deadline))
                .collect()
        };

        let mut stats = vec![Stats::default(); roots.len()];
        for trials in outcomes.into_iter().flatten() {
            for (index, trial) in trials.into_iter().enumerate() {
                stats[index].add(trial);
            }
        }
        debug!(
            "evaluate: worlds={} roots={} trials={} took {:.2}s",
            worlds.len(),
            roots.len(),
            stats.first().map_or(0, |stats| stats.trials),
            start.elapsed().as_secs_f64()
        );
        stats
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
