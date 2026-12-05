//! One-step Monte Carlo search execution.

use balatro_rs::game::Game;
use rayon::prelude::*;

use crate::{
    config::MicroConfig,
    engine::{
        Macro, MacroAction,
        macros::legal_actions::legal_macro_actions,
        micro::Micro,
        run::{RunConfig, RunEnd},
    },
};

use super::{
    config::SearchConfig,
    rollout,
    stats::{
        ActionSearchStats, SearchDecision, capped_action_indices, promotion_order,
        select_best_index_among,
    },
};

use jimbo_types::rng::splitmix64;

/// One-step macro search evaluator.
pub struct MacroSearch<'a> {
    policy: &'a Macro,
    config: SearchConfig,
    /// Profile used for rollouts. Either `fast_micro` or the planner's config,
    /// cloned once so per-trial world-seed overrides are cheap.
    rollout_micro: MicroConfig,
}

impl<'a> MacroSearch<'a> {
    pub fn new(micro: &Micro, policy: &'a Macro, config: SearchConfig) -> Self {
        let rollout_micro = config
            .fast_micro
            .clone()
            .unwrap_or_else(|| micro.config().clone());
        Self {
            policy,
            config,
            rollout_micro,
        }
    }

    pub fn config(&self) -> &SearchConfig {
        &self.config
    }

    /// Choose a legal macro action, or `None` when this stage has no macro
    /// actions (Blind, TarotHand, SpectralHand, End).
    pub fn choose(&self, game: &Game) -> Option<SearchDecision> {
        let legal = legal_macro_actions(game);
        if legal.is_empty() {
            return None;
        }

        let policy_action = self.policy.run_action(game);
        let capped = capped_action_indices(&legal, policy_action.as_ref(), self.config.max_actions);
        // Prune actions the simulator rejects on a fresh clone. They can never
        // produce a completed trial, so probing once is cheaper than cloning
        // and attempting every trial.
        let actions: Vec<(usize, MacroAction)> = capped
            .into_iter()
            .filter(|(_, action)| can_execute(game, action))
            .collect();
        if actions.is_empty() {
            return None;
        }

        let stage1_rollouts = self.config.rollouts_per_action.max(1);
        let run_config = self.rollout_config(game);
        let ante_cap = run_config.ante_cap;
        let mut per_action: Vec<Vec<(usize, bool)>> = vec![Vec::new(); actions.len()];
        let all_actions: Vec<usize> = (0..actions.len()).collect();

        // Stage 1: every action on the same trial range.
        self.run_stage(
            game,
            &run_config,
            &actions,
            &all_actions,
            0,
            stage1_rollouts,
            &mut per_action,
        );
        let stage1_counts: Vec<usize> = per_action.iter().map(Vec::len).collect();

        // Stage 2: only the survivors, with trial indices continuing after
        // stage 1 so CRN still pairs them.
        let halving = self
            .config
            .successive_halving
            .filter(|halving| halving.runs_stage_two(actions.len()));
        let promoted = halving.map(|halving| {
            let ranked = promotion_order(&actions, &per_action, ante_cap);
            let keep = halving.promoted_count(ranked.len());
            let promoted: Vec<usize> = ranked.into_iter().take(keep).collect();
            if !promoted.is_empty() {
                self.run_stage(
                    game,
                    &run_config,
                    &actions,
                    &promoted,
                    stage1_rollouts,
                    halving.extra_rollouts,
                    &mut per_action,
                );
            }
            promoted
        });

        let stats_with_action: Vec<(usize, ActionSearchStats)> = per_action
            .iter()
            .enumerate()
            .filter_map(|(action_index, outcomes)| {
                let (legal_index, action) = &actions[action_index];
                let stage1_trials = stage1_counts[action_index].min(outcomes.len());
                let promoted_action = promoted
                    .as_ref()
                    .is_none_or(|promoted| promoted.contains(&action_index));
                ActionSearchStats::from_staged_rollouts(
                    action.clone(),
                    *legal_index,
                    outcomes,
                    stage1_trials,
                    promoted_action,
                    ante_cap,
                )
                .map(|stats| (action_index, stats))
            })
            .collect();

        // Only promoted actions may win when halving is active. Non-promoted
        // actions keep their stage-1 stats for logging.
        let mut candidates: Vec<usize> = stats_with_action
            .iter()
            .enumerate()
            .filter(|(_, (_, stats))| stats.promoted)
            .map(|(index, _)| index)
            .collect();
        if candidates.is_empty() {
            candidates.extend(0..stats_with_action.len());
        }
        let stats: Vec<ActionSearchStats> = stats_with_action
            .into_iter()
            .map(|(_, stats)| stats)
            .collect();

        let chosen_index = select_best_index_among(&stats, &candidates, &self.config, ante_cap)?;
        Some(SearchDecision {
            chosen: stats[chosen_index].action.clone(),
            stats,
            legal_action_count: legal.len(),
            ante_cap,
        })
    }

    /// Run `trials` `(action, trial)` jobs for `action_indices`, appending
    /// completed outcomes to `per_action` in deterministic job order.
    #[allow(clippy::too_many_arguments)]
    fn run_stage(
        &self,
        game: &Game,
        run_config: &RunConfig,
        actions: &[(usize, MacroAction)],
        action_indices: &[usize],
        first_trial: usize,
        trials: usize,
        per_action: &mut [Vec<(usize, bool)>],
    ) {
        let mut jobs: Vec<SearchJob<'_>> = Vec::with_capacity(action_indices.len() * trials);
        for &action_index in action_indices {
            let (legal_index, action) = &actions[action_index];
            for offset in 0..trials {
                jobs.push(SearchJob {
                    action_index,
                    legal_index: *legal_index,
                    action,
                    trial: first_trial + offset,
                });
            }
        }
        if jobs.is_empty() {
            return;
        }

        let outcomes: Vec<Option<(usize, bool)>> = if self.config.parallel && jobs.len() > 1 {
            jobs.par_iter()
                .map(|job| self.run_trial(game, run_config, job))
                .collect()
        } else {
            jobs.iter()
                .map(|job| self.run_trial(game, run_config, job))
                .collect()
        };

        for (job, outcome) in jobs.iter().zip(outcomes) {
            if let Some(outcome) = outcome {
                per_action[job.action_index].push(outcome);
            }
        }
    }

    fn run_trial(
        &self,
        game: &Game,
        run_config: &RunConfig,
        job: &SearchJob<'_>,
    ) -> Option<(usize, bool)> {
        let seed = trial_seed(
            game.seed,
            job.action,
            job.legal_index,
            job.trial,
            self.config.common_random_numbers,
        );
        let mut sim = game.clone();
        sim.reseed(seed);
        if job.action.execute_sim(&mut sim).is_err() {
            // A listed action can still be rejected by the simulator
            // (for example after a state import); skip that trial instead of
            // aborting the decision.
            return None;
        }
        let micro = self.micro_for_trial(seed);
        let outcome = rollout(&sim, run_config, &micro, self.policy).ok()?;
        Some((outcome.final_ante, outcome.end == RunEnd::Win))
    }

    /// Micro profile for one trial.
    ///
    /// Common random numbers pair not only the game draw seed but also the
    /// hidden-hand world seed. Pinning that seed also makes parallel rollouts
    /// reproducible: the fork mints card/Joker ids from process-global
    /// counters, so a rollout must not derive its Micro shuffle from those ids.
    fn micro_for_trial(&self, seed: u64) -> Micro {
        let mut config = self.rollout_micro.clone();
        if self.config.common_random_numbers || self.config.parallel {
            config.world_seed = Some(seed);
        }
        Micro::with_config(config)
    }

    fn rollout_config(&self, game: &Game) -> RunConfig {
        let ante_cap = game.ante_end.as_usize().max(game.ante_current.as_usize());
        RunConfig {
            ante_cap,
            max_steps: self.config.max_steps.max(1),
            max_blind_steps: self.config.max_steps.clamp(1, 200),
            capture: None,
            progress: None,
        }
    }
}

/// One `(action, trial)` unit of work. `action` borrows the action list so the
/// job table stays cheap to build and share across Rayon workers.
struct SearchJob<'a> {
    action_index: usize,
    legal_index: usize,
    action: &'a MacroAction,
    trial: usize,
}

pub(crate) fn can_execute(game: &Game, action: &MacroAction) -> bool {
    let mut probe = game.clone();
    action.execute_sim(&mut probe).is_ok()
}

/// Mix a base seed with a candidate action and trial index.
///
/// With common random numbers the seed depends only on the trial, so every
/// action sees the same draw order for trial `n`. Without CRN the action key
/// and legal index separate the streams. The action key is hashed with FNV-1a
/// so the trial stream does not depend on Rust's hasher randomisation.
pub(crate) fn trial_seed(
    base: u64,
    action: &MacroAction,
    action_index: usize,
    trial: usize,
    common_random_numbers: bool,
) -> u64 {
    let trial_mix = (trial as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    if common_random_numbers {
        return splitmix64(base ^ trial_mix);
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in action.key().as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(base ^ hash ^ (action_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ trial_mix)
}
