//! One-step Monte Carlo search over macro actions.
//!
//! This is the bootstrap evaluator: it does **not** use a learned value
//! model. At a macro state it enumerates the legal actions, applies each one
//! to a clone of the game, and rolls the rest of the run out under the
//! baseline [`Macro`] policy plus [`Micro`] for blind decisions. The outcome
//! estimates are then combined lexicographically:
//!
//! 1. Prefer the highest Wilson lower bound on win probability.
//! 2. Within `risk_epsilon` of that bound, prefer the highest mean final ante
//!    among winning rollouts.
//! 3. If two depths are within `depth_tie_epsilon`, fall back to the higher
//!    lower bound, then to enumeration order.
//!
//! When the rollout cap is at least [`GAME_WIN_ANTE`] (8), steps 1-2 use the
//! game-relative win: clearing the real ante-8 Boss counts even if the run
//! later loses inside a higher cap. Caps below 8 keep the cap-relative fields,
//! and at exactly 8 the two classifications coincide for valid outcomes.
//!
//! Actions are deduplicated by their stable key, capped at `max_actions`, and
//! probed once on a clone so an action the simulator rejects never spends
//! trials. Independent `(action, trial)` jobs run in parallel with Rayon; the
//! result vector is collected in trial order, so the decision does not depend
//! on thread scheduling.
//!
//! With common random numbers (the default) every action sees the same draw
//! seed and Micro world seed for trial `n`. That pairs comparisons and also
//! keeps parallel rollouts reproducible even though the simulator mints
//! card/Joker ids from process-global counters. [`SearchConfig::fast_micro`]
//! can swap in a cheap rollout-only [`MicroConfig`], leaving the live planner
//! unchanged.
//!
//! [`SearchConfig::successive_halving`] spends a small first stage on every
//! action and a second stage only on the survivors. Stage 2 trial indices
//! continue after the stage-1 range, so common random numbers still pair the
//! survivors, and only promoted actions are eligible for the final choice.
//! Halving is deterministic: ranking falls back to enumeration order and the
//! parallel and serial paths run the same jobs.
//!
//! Rollouts are seeded deterministically from the game's seed and the action
//! key, so the same state and configuration choose the same action. A Micro
//! configuration with wall-clock budgets (`--quick`) is only approximately
//! reproducible, because timing can cut a search short. Unlimited budgets are
//! deterministic.

use std::collections::HashSet;

use balatro_rs::game::Game;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    config::MicroConfig,
    engine::{
        Macro, MacroAction,
        macros::actions::{legal_action_index, legal_macro_actions},
        micro::Micro,
        run::{RunConfig, RunEnd, rollout},
    },
};

/// Number of standard deviations used by [`wilson_lower_bound`] (95%).
const WILSON_Z: f64 = 1.96;

/// Ante whose Boss Blind wins the real game. A cap at or above this ante is
/// deep enough to observe a game-relative win.
pub const GAME_WIN_ANTE: usize = 8;

/// Hidden-hand worlds used by [`fast_micro_config`].
///
/// One world resolves every rollout against the same hidden deck order, which
/// is a single-draw peek: fragile builds that happen to line up look better
/// than they are. Two is the cheapest setting that averages over more than one
/// belief world without paying the full default profile's cost.
pub const FAST_MICRO_WORLDS: usize = 2;

/// Profile label stored in [`SearchConfigSummary::fast_micro_profile`] when
/// the rollout profile is [`fast_micro_config`].
pub const FAST_MICRO_PROFILE: &str = "fast_micro_worlds2";

/// Deterministic successive halving for macro-search rollouts.
///
/// Stage 1 evaluates every action with
/// [`SearchConfig::rollouts_per_action`] trials. The best
/// `ceil(actions * keep_fraction)` actions (at least one), ranked by Wilson
/// lower bound, then mean final ante, then enumeration order, get
/// [`Self::extra_rollouts`] more trials with continuing common-random-number
/// trial indices. Only promoted actions are eligible for the final choice, so
/// an action pruned on a small sample cannot win on one lucky draw.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SuccessiveHalvingConfig {
    /// Fraction of stage-1 actions promoted to stage 2, clamped to `0.0..=1.0`.
    pub keep_fraction: f64,
    /// Additional rollouts for promoted actions. `0` skips stage 2.
    pub extra_rollouts: usize,
}

impl Default for SuccessiveHalvingConfig {
    fn default() -> Self {
        Self {
            keep_fraction: 0.5,
            extra_rollouts: 2,
        }
    }
}

impl SuccessiveHalvingConfig {
    /// Actions promoted from `actions`: `ceil(actions * keep_fraction)`,
    /// clamped to `1..=actions`. Zero actions promote none.
    pub fn promoted_count(&self, actions: usize) -> usize {
        if actions == 0 {
            return 0;
        }
        let fraction = if self.keep_fraction.is_finite() {
            self.keep_fraction.clamp(0.0, 1.0)
        } else {
            1.0
        };
        ((actions as f64 * fraction).ceil() as usize).clamp(1, actions)
    }

    /// Stage 2 needs at least two actions to compare and extra rollouts to
    /// spend.
    pub fn runs_stage_two(&self, actions: usize) -> bool {
        actions >= 2 && self.extra_rollouts > 0
    }
}

/// Tunables for one macro search decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchConfig {
    /// Stage-1 rollouts per candidate action. At least one trial is always
    /// attempted.
    pub rollouts_per_action: usize,
    /// Maximum actions evaluated at this state. The baseline policy's action
    /// is kept first, then the legal list in its stable order.
    pub max_actions: usize,
    /// Total macro/micro step cap for one rollout.
    pub max_steps: usize,
    /// How much win-lower-bound a candidate may give up to be considered
    /// for a deeper final ante. At a cap of [`GAME_WIN_ANTE`] or above this
    /// applies to the game-relative lower bound.
    pub risk_epsilon: f64,
    /// Final-ante difference treated as a tie when comparing depth. At a cap
    /// of [`GAME_WIN_ANTE`] or above selection compares the mean ante on game
    /// wins.
    pub depth_tie_epsilon: f64,
    /// Pair every action on the same trial seed and Micro world seed, so
    /// differences come from the action rather than rollout luck.
    pub common_random_numbers: bool,
    /// Evaluate independent `(action, trial)` jobs with Rayon. Result order is
    /// still deterministic; trials are collected in trial order.
    pub parallel: bool,
    /// Cheaper Micro profile for rollouts. `None` reuses the planner's own
    /// configuration. A search-only profile keeps live decision quality
    /// unchanged while making data-generation rollouts much faster.
    pub fast_micro: Option<MicroConfig>,
    /// Give every action stage 1 and only the survivors stage 2. `None` gives
    /// every action `rollouts_per_action` trials and chooses among all of them.
    #[serde(default = "default_successive_halving")]
    pub successive_halving: Option<SuccessiveHalvingConfig>,
}

fn default_successive_halving() -> Option<SuccessiveHalvingConfig> {
    Some(SuccessiveHalvingConfig::default())
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            rollouts_per_action: 2,
            max_actions: 8,
            max_steps: 500,
            risk_epsilon: 0.05,
            depth_tie_epsilon: 0.5,
            common_random_numbers: true,
            parallel: true,
            fast_micro: None,
            successive_halving: default_successive_halving(),
        }
    }
}

/// A deliberately small Micro profile for search rollouts.
///
/// It keeps two hidden-hand worlds, no recursive lookahead, and no wall-clock
/// budgets. Two worlds remove the single-draw-order peek of a one-world
/// profile without the full default cost; search quality still improves with
/// more rollouts and a richer Micro profile.
pub fn fast_micro_config() -> MicroConfig {
    MicroConfig {
        worlds: FAST_MICRO_WORLDS,
        recursive_depth: 0,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        top_plays: 1,
        joint_candidates: 0,
        rank_candidates: 0,
        root_candidates: 1,
        next_rank_actions: 0,
        parallel: false,
        ..MicroConfig::default()
    }
}

/// Aggregated rollouts for one candidate action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionSearchStats {
    pub action: MacroAction,
    /// Stable [`MacroAction::key`] for the action.
    pub key: String,
    /// Index in the full legal-action list for the state.
    pub legal_index: usize,
    /// Rollouts that executed the action and finished (terminal or step cap).
    /// Action execution errors are skipped, so this can be below the requested
    /// trial count.
    pub trials: usize,
    /// Completed stage-1 rollouts before any promotion.
    #[serde(default)]
    pub stage1_trials: usize,
    /// Additional stage-2 rollouts after promotion; `0` when not promoted.
    #[serde(default)]
    pub stage2_trials: usize,
    /// Whether the action survived stage-1 promotion and was eligible for the
    /// final choice. Search summaries written before successive halving
    /// default to `true`.
    #[serde(default = "default_promoted")]
    pub promoted: bool,
    /// Cap-relative wins: rollouts that ended with [`RunEnd::Win`].
    pub wins: usize,
    pub win_rate: f64,
    /// 95% Wilson lower bound on `win_rate`.
    pub win_lower_bound: f64,
    /// Mean final ante across all completed rollouts.
    pub mean_final_ante: f64,
    /// Mean final ante among cap-relative winning rollouts; `0.0` when nothing
    /// won.
    pub mean_final_ante_on_win: f64,
    /// Game-relative wins: rollouts that cleared the real ante-8 Boss Blind,
    /// even when the run later lost inside a higher cap. Zero when the decision
    /// cap is below [`GAME_WIN_ANTE`].
    #[serde(default)]
    pub game_wins: usize,
    #[serde(default)]
    pub game_win_rate: f64,
    /// 95% Wilson lower bound on `game_win_rate`.
    #[serde(default)]
    pub game_win_lower_bound: f64,
    /// Mean final ante among game-relative wins; `0.0` when nothing won.
    #[serde(default)]
    pub mean_final_ante_on_game_win: f64,
    /// Final ante for each completed rollout, in trial order.
    pub final_antes: Vec<usize>,
}

fn default_promoted() -> bool {
    true
}

/// The selected action and every evaluated action's statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchDecision {
    pub chosen: MacroAction,
    /// Stats in evaluation order: the policy action first, then legal-list
    /// order, truncated to `max_actions`.
    pub stats: Vec<ActionSearchStats>,
    /// Number of legal macro actions at the decision state before capping.
    pub legal_action_count: usize,
    /// Ante cap used for the rollouts. At [`GAME_WIN_ANTE`] or above, selection
    /// ranks by the game-relative win fields.
    pub ante_cap: usize,
}

/// Config provenance stored on every search-labelled transition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchConfigSummary {
    pub rollouts_per_action: usize,
    pub max_actions: usize,
    pub max_steps: usize,
    pub risk_epsilon: f64,
    pub depth_tie_epsilon: f64,
    pub common_random_numbers: bool,
    pub parallel: bool,
    pub fast_micro: Option<SearchMicroSummary>,
    /// Successive-halving schedule. Missing on pre-halving v4 summaries, so it
    /// deserializes as `None` rather than inventing provenance.
    #[serde(default)]
    pub successive_halving: Option<SuccessiveHalvingConfig>,
    /// Named rollout profile when `fast_micro` is set: `fast_micro_worlds2` for
    /// [`fast_micro_config`], `custom` for another search-only override.
    #[serde(default)]
    pub fast_micro_profile: Option<String>,
    /// Ante whose Boss Blind wins the real game, recorded so old summaries can
    /// be interpreted with today's game-relative rule.
    #[serde(default = "default_game_win_ante")]
    pub game_win_ante: usize,
}

fn default_game_win_ante() -> usize {
    GAME_WIN_ANTE
}

impl From<&SearchConfig> for SearchConfigSummary {
    fn from(config: &SearchConfig) -> Self {
        Self {
            rollouts_per_action: config.rollouts_per_action,
            max_actions: config.max_actions,
            max_steps: config.max_steps,
            risk_epsilon: config.risk_epsilon,
            depth_tie_epsilon: config.depth_tie_epsilon,
            common_random_numbers: config.common_random_numbers,
            parallel: config.parallel,
            fast_micro: config.fast_micro.as_ref().map(SearchMicroSummary::from),
            successive_halving: config.successive_halving,
            fast_micro_profile: fast_micro_profile(config),
            game_win_ante: GAME_WIN_ANTE,
        }
    }
}

/// Readable rollout-profile label: the named fast profile, `custom` for any
/// other search-only Micro override, or `None` when the planner's own
/// configuration is reused.
fn fast_micro_profile(config: &SearchConfig) -> Option<String> {
    config.fast_micro.as_ref().map(|micro| {
        if *micro == fast_micro_config() {
            FAST_MICRO_PROFILE
        } else {
            "custom"
        }
        .to_string()
    })
}

/// The parts of a rollout Micro profile that explain search cost/quality.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchMicroSummary {
    pub worlds: usize,
    pub recursive_depth: usize,
    pub search_budget_ms: Option<u64>,
    pub fast_scoring: bool,
}

impl From<&MicroConfig> for SearchMicroSummary {
    fn from(config: &MicroConfig) -> Self {
        Self {
            worlds: config.worlds,
            recursive_depth: config.recursive_depth,
            search_budget_ms: config
                .search_budget()
                .map(|budget| budget.as_millis().min(u64::MAX as u128) as u64),
            fast_scoring: config.fast_scoring,
        }
    }
}

/// Search targets attached to a logged macro transition.
///
/// `chosen` is the action search recommended. `chosen_by_search` is `false`
/// when exploration overrode that recommendation; the executed action and its
/// provenance remain in the parent [`TransitionRecord`](super::data::TransitionRecord).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchSummary {
    pub chosen: MacroAction,
    pub chosen_key: String,
    pub chosen_index: usize,
    pub chosen_by_search: bool,
    pub legal_action_count: usize,
    pub evaluated_action_count: usize,
    /// Ante cap the search rolled out under. Old v4 summaries default to `0`,
    /// which makes their stats unambiguously cap-relative.
    #[serde(default)]
    pub ante_cap: usize,
    pub config: SearchConfigSummary,
    pub stats: Vec<ActionSearchStats>,
}

impl SearchSummary {
    pub fn from_decision(
        decision: &SearchDecision,
        chosen_by_search: bool,
        config: &SearchConfig,
    ) -> Self {
        let chosen_index = decision
            .stats
            .iter()
            .find(|stats| stats.action == decision.chosen)
            .map(|stats| stats.legal_index)
            .unwrap_or(0);
        Self {
            chosen: decision.chosen.clone(),
            chosen_key: decision.chosen.key(),
            chosen_index,
            chosen_by_search,
            legal_action_count: decision.legal_action_count,
            evaluated_action_count: decision.stats.len(),
            ante_cap: decision.ante_cap,
            config: SearchConfigSummary::from(config),
            stats: decision.stats.clone(),
        }
    }

    /// Total completed trials across every evaluated action.
    pub fn completed_trials(&self) -> usize {
        self.stats.iter().map(|stats| stats.trials).sum()
    }
}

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

fn can_execute(game: &Game, action: &MacroAction) -> bool {
    let mut probe = game.clone();
    action.execute_sim(&mut probe).is_ok()
}

impl ActionSearchStats {
    fn from_rollouts(
        action: MacroAction,
        legal_index: usize,
        outcomes: &[(usize, bool)],
        ante_cap: usize,
    ) -> Option<Self> {
        Self::from_staged_rollouts(
            action,
            legal_index,
            outcomes,
            outcomes.len(),
            true,
            ante_cap,
        )
    }

    /// Aggregate outcomes, recording how many completed before promotion.
    ///
    /// Stage-2 outcomes are appended after stage-1 outcomes, so the first
    /// `stage1_trials` entries are the pre-promotion sample. `outcomes` holds
    /// `(final_ante, cap_win)`; the game-relative win is derived against
    /// `ante_cap`.
    fn from_staged_rollouts(
        action: MacroAction,
        legal_index: usize,
        outcomes: &[(usize, bool)],
        stage1_trials: usize,
        promoted: bool,
        ante_cap: usize,
    ) -> Option<Self> {
        if outcomes.is_empty() {
            return None;
        }
        let trials = outcomes.len();
        let stage1_trials = stage1_trials.min(trials);
        let wins = outcomes.iter().filter(|(_, won)| *won).count();
        let win_rate = wins as f64 / trials as f64;
        let win_antes: Vec<usize> = outcomes
            .iter()
            .filter(|(_, won)| *won)
            .map(|(ante, _)| *ante)
            .collect();
        let game_wins = outcomes
            .iter()
            .filter(|(ante, cap_win)| game_win(*ante, ante_cap, *cap_win))
            .count();
        let game_win_antes: Vec<usize> = outcomes
            .iter()
            .filter(|(ante, cap_win)| game_win(*ante, ante_cap, *cap_win))
            .map(|(ante, _)| *ante)
            .collect();
        let final_antes: Vec<usize> = outcomes.iter().map(|(ante, _)| *ante).collect();
        Some(Self {
            key: action.key(),
            action,
            legal_index,
            trials,
            stage1_trials,
            stage2_trials: trials - stage1_trials,
            promoted,
            wins,
            win_rate,
            win_lower_bound: wilson_lower_bound(wins, trials),
            mean_final_ante: mean(&final_antes),
            mean_final_ante_on_win: if win_antes.is_empty() {
                0.0
            } else {
                mean(&win_antes)
            },
            game_wins,
            game_win_rate: game_wins as f64 / trials as f64,
            game_win_lower_bound: wilson_lower_bound(game_wins, trials),
            mean_final_ante_on_game_win: mean(&game_win_antes),
            final_antes,
        })
    }

    /// Primary risk statistic for a decision at `ante_cap`.
    ///
    /// A cap below [`GAME_WIN_ANTE`] cannot observe a game-relative win, so
    /// selection falls back to the cap-relative bounds.
    fn primary_win_lower_bound(&self, ante_cap: usize) -> f64 {
        if ante_cap >= GAME_WIN_ANTE {
            self.game_win_lower_bound
        } else {
            self.win_lower_bound
        }
    }

    /// Primary depth statistic among winning rollouts at `ante_cap`.
    fn primary_mean_final_ante_on_win(&self, ante_cap: usize) -> f64 {
        if ante_cap >= GAME_WIN_ANTE {
            self.mean_final_ante_on_game_win
        } else {
            self.mean_final_ante_on_win
        }
    }
}

fn mean(values: &[usize]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<usize>() as f64 / values.len() as f64
    }
}

/// Game-relative win for one completed rollout.
///
/// The real game is won by clearing the ante-8 Boss Blind, so reaching an ante
/// beyond 8 already implies the win. At exactly ante 8 the cap-relative
/// terminal event decides whether the Boss was cleared or the run lost. A cap
/// below 8 cannot establish a game win, so every rollout there is a game loss
/// (the full harness label masks the target instead).
fn game_win(final_ante: usize, ante_cap: usize, cap_win: bool) -> bool {
    ante_cap >= GAME_WIN_ANTE
        && (final_ante > GAME_WIN_ANTE || (final_ante == GAME_WIN_ANTE && cap_win))
}

/// 95% Wilson score interval lower bound for `wins / trials`.
pub fn wilson_lower_bound(wins: usize, trials: usize) -> f64 {
    if trials == 0 {
        return 0.0;
    }
    let n = trials as f64;
    let p = wins.min(trials) as f64 / n;
    let z2 = WILSON_Z * WILSON_Z;
    let denominator = 1.0 + z2 / n;
    let centre = p + z2 / (2.0 * n);
    let margin = WILSON_Z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((centre - margin) / denominator).clamp(0.0, 1.0)
}

/// Deterministic evaluation order: the policy action first (when legal), then
/// the legal list's stable order, truncated to `max_actions`.
pub fn capped_actions(
    legal: &[MacroAction],
    policy_action: Option<&MacroAction>,
    max_actions: usize,
) -> Vec<MacroAction> {
    capped_action_indices(legal, policy_action, max_actions)
        .into_iter()
        .map(|(_, action)| action)
        .collect()
}

/// [`capped_actions`] with each action's index in the original legal list.
///
/// The policy action keeps its original legal index even when it moves to the
/// front of the evaluation order.
pub fn capped_action_indices(
    legal: &[MacroAction],
    policy_action: Option<&MacroAction>,
    max_actions: usize,
) -> Vec<(usize, MacroAction)> {
    let limit = max_actions.max(1);
    let mut actions = Vec::with_capacity(legal.len().min(limit));
    let mut seen = HashSet::new();

    if let Some(policy_action) = policy_action {
        if let Some(index) = legal_action_index(legal, policy_action)
            && seen.insert(policy_action.key())
        {
            actions.push((index, policy_action.clone()));
        }
    }
    for (index, action) in legal.iter().enumerate() {
        if actions.len() >= limit {
            break;
        }
        if seen.insert(action.key()) {
            actions.push((index, action.clone()));
        }
    }
    actions.truncate(limit);
    actions
}

/// Rank completed stage-1 actions for promotion.
///
/// At a cap of [`GAME_WIN_ANTE`] or above, the primary key is the
/// game-relative Wilson lower bound. Deeper caps also use the mean final ante
/// among game wins; at exactly the win ante every game win ends at 8, so the
/// old all-rollout mean is kept as the tie-break to leave cap-8 promotion
/// identical to v4. Below the win ante the cap-relative fields are used.
fn promotion_order(
    actions: &[(usize, MacroAction)],
    per_action: &[Vec<(usize, bool)>],
    ante_cap: usize,
) -> Vec<usize> {
    let mut ranked: Vec<(usize, ActionSearchStats)> = per_action
        .iter()
        .enumerate()
        .filter_map(|(action_index, outcomes)| {
            let (legal_index, action) = &actions[action_index];
            ActionSearchStats::from_rollouts(action.clone(), *legal_index, outcomes, ante_cap)
                .map(|stats| (action_index, stats))
        })
        .collect();
    ranked.sort_by(|(left_index, left), (right_index, right)| {
        right
            .primary_win_lower_bound(ante_cap)
            .total_cmp(&left.primary_win_lower_bound(ante_cap))
            .then_with(|| {
                promotion_depth(right, ante_cap).total_cmp(&promotion_depth(left, ante_cap))
            })
            .then_with(|| left_index.cmp(right_index))
    });
    ranked.into_iter().map(|(index, _)| index).collect()
}

/// Depth key used to break promotion ties.
///
/// At a cap above the real win ante, the mean final ante among game wins
/// separates a run that merely won the game from one that kept going. At or
/// below it, the pre-game-relative all-rollout mean is retained so cap-8
/// promotion is unchanged.
fn promotion_depth(stats: &ActionSearchStats, ante_cap: usize) -> f64 {
    if ante_cap > GAME_WIN_ANTE {
        stats.mean_final_ante_on_game_win
    } else {
        stats.mean_final_ante
    }
}

#[cfg(test)]
fn select_best_index(
    stats: &[ActionSearchStats],
    config: &SearchConfig,
    ante_cap: usize,
) -> Option<usize> {
    let candidates: Vec<usize> = (0..stats.len()).collect();
    select_best_index_among(stats, &candidates, config, ante_cap)
}

/// [`select_best_index`] restricted to `candidates` (indices into `stats`).
///
/// At a cap of [`GAME_WIN_ANTE`] or above the risk/depth window ranks by
/// game-relative wins, so a cap-10 run that wins ante 8 and loses at 9 still
/// beats an action that only wins the capped ante without reaching the real
/// game win. Below the win ante the cap-relative fields are used.
fn select_best_index_among(
    stats: &[ActionSearchStats],
    candidates: &[usize],
    config: &SearchConfig,
    ante_cap: usize,
) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }

    let best_bound = candidates
        .iter()
        .map(|&index| stats[index].primary_win_lower_bound(ante_cap))
        .fold(f64::NEG_INFINITY, f64::max);
    if !best_bound.is_finite() {
        return None;
    }

    let risk_window = best_bound - config.risk_epsilon.max(0.0);
    let eligible: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&index| {
            stats[index].primary_win_lower_bound(ante_cap) + f64::EPSILON >= risk_window
        })
        .collect();
    if eligible.is_empty() {
        return candidates.first().copied();
    }

    let best_depth = eligible
        .iter()
        .map(|&index| stats[index].primary_mean_final_ante_on_win(ante_cap))
        .fold(f64::NEG_INFINITY, f64::max);
    let depth_window = best_depth - config.depth_tie_epsilon.max(0.0);
    let mut best: Option<usize> = None;
    for index in eligible {
        if stats[index].primary_mean_final_ante_on_win(ante_cap) + f64::EPSILON < depth_window {
            continue;
        }
        best = match best {
            None => Some(index),
            Some(current) => {
                let candidate = &stats[index];
                let incumbent = &stats[current];
                let candidate_bound = candidate.primary_win_lower_bound(ante_cap);
                let incumbent_bound = incumbent.primary_win_lower_bound(ante_cap);
                let higher_bound = candidate_bound > incumbent_bound + f64::EPSILON;
                let same_bound = (candidate_bound - incumbent_bound).abs() <= f64::EPSILON;
                if higher_bound
                    || (same_bound && candidate.mean_final_ante > incumbent.mean_final_ante)
                {
                    Some(index)
                } else {
                    Some(current)
                }
            }
        };
    }
    best.or_else(|| candidates.first().copied())
}

/// Mix a base seed with a candidate action and trial index.
///
/// With common random numbers the seed depends only on the trial, so every
/// action sees the same draw order for trial `n`. Without CRN the action key
/// and legal index separate the streams. The action key is hashed with FNV-1a
/// so the trial stream does not depend on Rust's hasher randomisation.
fn trial_seed(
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

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut mixed = value;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

#[cfg(test)]
mod tests {
    use balatro_rs::{
        config::Config as GameConfig,
        joker::{Jokers, TheJoker},
        shop::ShopOffer,
        stage::Stage,
    };

    use super::*;
    use crate::{config::MicroConfig, engine::run::new_run};

    fn micro() -> Micro {
        Micro::with_config(MicroConfig {
            worlds: 1,
            recursive_depth: 0,
            search_budget_ms: None,
            joint_budget_ms: None,
            order_budget_ms: None,
            top_plays: 1,
            joint_candidates: 0,
            rank_candidates: 0,
            root_candidates: 1,
            next_rank_actions: 0,
            parallel: false,
            ..MicroConfig::default()
        })
    }

    fn tiny_config(rollouts: usize) -> SearchConfig {
        SearchConfig {
            rollouts_per_action: rollouts,
            max_actions: 4,
            max_steps: 2,
            ..SearchConfig::default()
        }
    }

    fn shop_game(seed: u64) -> Game {
        let mut game = new_run(seed, 1);
        game.stage = Stage::Shop();
        game.money = 20;
        game.reroll_cost = 3;
        game.shop.jokers.push(ShopOffer::with_cost(
            Jokers::TheJoker(TheJoker::default()),
            4,
            false,
        ));
        game
    }

    fn stats(action: MacroAction, lower: f64, mean_win: f64, mean_all: f64) -> ActionSearchStats {
        stats_with_game(action, lower, mean_win, mean_all, lower, mean_win)
    }

    fn stats_with_game(
        action: MacroAction,
        lower: f64,
        mean_win: f64,
        mean_all: f64,
        game_lower: f64,
        game_mean_win: f64,
    ) -> ActionSearchStats {
        ActionSearchStats {
            key: action.key(),
            action,
            legal_index: 0,
            trials: 8,
            stage1_trials: 8,
            stage2_trials: 0,
            promoted: true,
            wins: (lower * 8.0).round() as usize,
            win_rate: lower,
            win_lower_bound: lower,
            mean_final_ante: mean_all,
            mean_final_ante_on_win: mean_win,
            game_wins: (game_lower * 8.0).round() as usize,
            game_win_rate: game_lower,
            game_win_lower_bound: game_lower,
            mean_final_ante_on_game_win: game_mean_win,
            final_antes: vec![mean_all as usize; 8],
        }
    }

    #[test]
    fn wilson_lower_bound_is_zero_for_no_wins_and_below_rate_for_wins() {
        assert_eq!(wilson_lower_bound(0, 8), 0.0);
        let lower = wilson_lower_bound(8, 8);
        assert!(lower > 0.0 && lower <= 1.0);
        assert!(wilson_lower_bound(4, 8) < 0.5);
    }

    #[test]
    fn game_win_is_relative_to_the_real_win_ante() {
        // Ante-8 Boss cleared at a cap of 8: a game win.
        assert!(game_win(8, 8, true));
        // Lost on the ante-8 Boss at a cap of 8: not a game win.
        assert!(!game_win(8, 8, false));
        // A cap above 8 that stops at 8 did not clear the real Boss.
        assert!(!game_win(8, 10, false));
        // Reaching ante 9 implies the ante-8 win even if the run later lost.
        assert!(game_win(9, 10, false));
        // Winning the cap-10 Boss also won the real game.
        assert!(game_win(10, 10, true));
        // A cap below 8 cannot establish a game win.
        assert!(!game_win(1, 1, true));
    }

    #[test]
    fn failed_trials_are_skipped_and_do_not_emit_stats() {
        assert!(
            ActionSearchStats::from_rollouts(MacroAction::LeaveShop, 0, &[], 1).is_none(),
            "an action whose every trial failed must not produce a zero-trial stat"
        );
        let stats = ActionSearchStats::from_rollouts(
            MacroAction::LeaveShop,
            0,
            &[(1, false), (1, true)],
            1,
        )
        .expect("one completed trial");
        assert_eq!(stats.trials, 2);
        assert_eq!(stats.wins, 1);
        assert_eq!(stats.final_antes, vec![1, 1]);
        assert_eq!(stats.mean_final_ante_on_win, 1.0);
    }

    #[test]
    fn cap_ten_loss_at_ante_nine_counts_as_a_game_win() {
        let stats = ActionSearchStats::from_staged_rollouts(
            MacroAction::LeaveShop,
            0,
            &[(9, false), (9, false), (10, true)],
            3,
            true,
            10,
        )
        .expect("completed trials");
        assert_eq!(stats.wins, 1, "only the cap-10 Boss is a cap-relative win");
        assert_eq!(stats.game_wins, 3, "two ante-9 losses still won the game");
        assert!((stats.win_rate - 1.0 / 3.0).abs() < 1e-12);
        assert!((stats.game_win_rate - 1.0).abs() < 1e-12);
        assert!(stats.game_win_rate > stats.win_rate);
        assert!(
            stats.game_win_lower_bound > stats.win_lower_bound,
            "game-relative evidence must raise the lower bound"
        );
        assert!((stats.mean_final_ante_on_win - 10.0).abs() < 1e-12);
        assert!((stats.mean_final_ante_on_game_win - 28.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn cap_eight_game_relative_matches_cap_relative() {
        let stats = ActionSearchStats::from_staged_rollouts(
            MacroAction::LeaveShop,
            0,
            &[(8, true), (8, false), (7, false)],
            3,
            true,
            8,
        )
        .expect("completed trials");
        assert_eq!(stats.wins, stats.game_wins);
        assert_eq!(stats.win_rate, stats.game_win_rate);
        assert_eq!(stats.win_lower_bound, stats.game_win_lower_bound);
        assert_eq!(
            stats.mean_final_ante_on_win,
            stats.mean_final_ante_on_game_win
        );
    }

    #[test]
    fn capped_actions_keeps_policy_first_and_truncates() {
        let legal = vec![
            MacroAction::BuyJoker(0),
            MacroAction::LeaveShop,
            MacroAction::Reroll,
        ];
        let capped = capped_actions(&legal, Some(&MacroAction::LeaveShop), 2);
        assert_eq!(
            capped,
            vec![MacroAction::LeaveShop, MacroAction::BuyJoker(0)]
        );
        assert_eq!(capped_actions(&legal, None, 10), legal);
        assert_eq!(
            capped_action_indices(&legal, Some(&MacroAction::LeaveShop), 2),
            vec![(1, MacroAction::LeaveShop), (0, MacroAction::BuyJoker(0))],
            "the policy action keeps its legal index when moved first"
        );
    }

    #[test]
    fn selection_trades_a_little_win_bound_for_depth() {
        let config = SearchConfig {
            risk_epsilon: 0.05,
            depth_tie_epsilon: 0.5,
            ..SearchConfig::default()
        };
        let candidates = vec![
            stats(MacroAction::BuyJoker(0), 0.90, 2.0, 2.0),
            stats(MacroAction::LeaveShop, 0.86, 5.0, 5.0),
        ];
        assert_eq!(
            select_best_index(&candidates, &config, 1),
            Some(1),
            "depth inside the risk window should win"
        );

        let outside = vec![
            stats(MacroAction::BuyJoker(0), 0.90, 2.0, 2.0),
            stats(MacroAction::LeaveShop, 0.70, 9.0, 9.0),
        ];
        assert_eq!(select_best_index(&outside, &config, 1), Some(0));
    }

    #[test]
    fn selection_prefers_higher_bound_when_depth_ties() {
        let config = SearchConfig::default();
        let candidates = vec![
            stats(MacroAction::BuyJoker(0), 0.60, 4.0, 4.0),
            stats(MacroAction::LeaveShop, 0.80, 4.1, 4.1),
        ];
        assert_eq!(select_best_index(&candidates, &config, 1), Some(1));
    }

    #[test]
    fn cap_ten_selection_prefers_the_action_that_wins_the_game() {
        let config = SearchConfig::default();
        // Action 0 wins the capped Boss often but never reaches ante 8; action
        // 1 loses the cap-10 Boss but reaches ante 9, which won the real game.
        let candidates = vec![
            stats_with_game(MacroAction::BuyJoker(0), 0.90, 3.0, 3.0, 0.10, 0.0),
            stats_with_game(MacroAction::LeaveShop, 0.20, 0.0, 8.0, 0.80, 9.0),
        ];
        assert_eq!(
            select_best_index(&candidates, &config, 10),
            Some(1),
            "game-relative wins must outrank cap-relative wins at cap 10"
        );
        assert_eq!(
            select_best_index(&candidates, &config, 1),
            Some(0),
            "below the win ante selection falls back to cap-relative stats"
        );
    }

    #[test]
    fn cap_ten_promotion_prefers_the_game_win() {
        let legal = vec![(0, MacroAction::BuyJoker(0)), (1, MacroAction::LeaveShop)];
        let per_action = vec![
            // Cap-relative wins at ante 7 never reached the real win ante.
            vec![(7, true), (7, true)],
            // A loss at ante 9 already won the game.
            vec![(9, false), (9, false)],
        ];
        assert_eq!(
            promotion_order(&legal, &per_action, 10),
            vec![1, 0],
            "promotion ranks game-relative wins first at cap 10"
        );
        assert_eq!(
            promotion_order(&legal, &per_action, 1),
            vec![0, 1],
            "below the win ante promotion keeps cap-relative ordering"
        );
    }

    #[test]
    fn search_returns_a_legal_action_with_stats() {
        let game = shop_game(0x5EED);
        let micro = micro();
        let macros = Macro::default();
        let search = MacroSearch::new(&micro, &macros, tiny_config(1));
        let decision = search.choose(&game).expect("shop has legal actions");
        let legal = legal_macro_actions(&game);
        assert!(legal.contains(&decision.chosen));
        assert!(!decision.stats.is_empty());
        assert_eq!(decision.legal_action_count, legal.len());
        for stats in &decision.stats {
            assert!(legal.contains(&stats.action));
            assert_eq!(stats.key, stats.action.key());
            assert_eq!(legal[stats.legal_index], stats.action);
            assert!(stats.trials > 0);
            assert_eq!(stats.final_antes.len(), stats.trials);
            assert!(stats.win_lower_bound >= 0.0 && stats.win_lower_bound <= 1.0);
        }
        assert!(
            decision
                .stats
                .iter()
                .any(|stats| stats.action == decision.chosen)
        );
    }

    #[test]
    fn common_random_numbers_pair_trials_across_actions() {
        let base = 0xC0FFEE;
        let buy = MacroAction::BuyJoker(0);
        let leave = MacroAction::LeaveShop;
        for trial in 0..8 {
            assert_eq!(
                trial_seed(base, &buy, 0, trial, true),
                trial_seed(base, &leave, 4, trial, true),
                "CRN must pair the same trial across actions"
            );
            assert_ne!(
                trial_seed(base, &buy, 0, trial, false),
                trial_seed(base, &leave, 4, trial, false),
                "without CRN each action gets its own stream"
            );
        }
        assert_ne!(
            trial_seed(base, &buy, 0, 0, true),
            trial_seed(base, &buy, 0, 1, true),
            "CRN trials must still differ from each other"
        );
    }

    #[test]
    fn dead_actions_are_pruned_before_rollouts() {
        let game = shop_game(0x5EED);
        assert!(!can_execute(&game, &MacroAction::BuyJoker(9)));
        assert!(can_execute(&game, &MacroAction::LeaveShop));
    }

    #[test]
    fn fast_micro_profile_is_cheaper_than_the_default() {
        let fast = fast_micro_config();
        let default = MicroConfig::default();
        assert_eq!(fast.worlds, FAST_MICRO_WORLDS);
        assert_eq!(
            fast.worlds, 2,
            "two belief worlds replace the one-draw peek"
        );
        assert_eq!(fast.recursive_depth, 0);
        assert_eq!(fast.search_budget_ms, None);
        assert!(fast.worlds < default.worlds);
        assert!(fast.worlds * 2 <= default.worlds);
        assert!(!fast.parallel);
    }

    #[test]
    fn legacy_v4_search_config_summary_deserializes_without_halving_fields() {
        let legacy = serde_json::json!({
            "rollouts_per_action": 8,
            "max_actions": 8,
            "max_steps": 500,
            "risk_epsilon": 0.05,
            "depth_tie_epsilon": 0.5,
            "common_random_numbers": true,
            "parallel": true,
            "fast_micro": null
        });
        let summary: SearchConfigSummary =
            serde_json::from_value(legacy).expect("older v4 summary");
        assert_eq!(summary.rollouts_per_action, 8);
        assert_eq!(summary.successive_halving, None);
        assert_eq!(summary.fast_micro_profile, None);
        assert_eq!(summary.game_win_ante, GAME_WIN_ANTE);
    }

    #[test]
    fn legacy_v4_search_summary_deserializes_with_default_game_fields() {
        let stats = ActionSearchStats::from_staged_rollouts(
            MacroAction::LeaveShop,
            0,
            &[(8, true)],
            1,
            true,
            8,
        )
        .expect("completed trial");
        let decision = SearchDecision {
            chosen: MacroAction::LeaveShop,
            stats: vec![stats],
            legal_action_count: 1,
            ante_cap: 8,
        };
        let modern = SearchSummary::from_decision(&decision, true, &SearchConfig::default());
        let mut legacy = serde_json::to_value(&modern).expect("summary json");
        let summary = legacy.as_object_mut().expect("summary object");
        summary.remove("ante_cap");
        summary["config"]
            .as_object_mut()
            .expect("config object")
            .remove("game_win_ante");
        for stat in summary["stats"].as_array_mut().expect("stats array") {
            let stat = stat.as_object_mut().expect("stat object");
            stat.remove("game_wins");
            stat.remove("game_win_rate");
            stat.remove("game_win_lower_bound");
            stat.remove("mean_final_ante_on_game_win");
        }

        let decoded: SearchSummary =
            serde_json::from_value(legacy).expect("v4 search summary without game fields");
        assert_eq!(decoded.ante_cap, 0, "an old summary has no known cap");
        assert_eq!(decoded.config.game_win_ante, GAME_WIN_ANTE);
        let stat = &decoded.stats[0];
        assert_eq!(stat.wins, 1, "cap-relative fields are preserved");
        assert_eq!(stat.game_wins, 0);
        assert_eq!(stat.game_win_rate, 0.0);
        assert_eq!(stat.game_win_lower_bound, 0.0);
        assert_eq!(stat.mean_final_ante_on_game_win, 0.0);
    }

    #[test]
    fn halving_promoted_count_rounds_up_and_keeps_one() {
        let halving = SuccessiveHalvingConfig::default();
        assert_eq!(halving.promoted_count(0), 0);
        assert_eq!(halving.promoted_count(1), 1);
        assert_eq!(halving.promoted_count(2), 1);
        assert_eq!(halving.promoted_count(3), 2);
        assert_eq!(halving.promoted_count(4), 2);
        assert_eq!(halving.promoted_count(5), 3);
        assert_eq!(
            SuccessiveHalvingConfig {
                keep_fraction: 0.0,
                extra_rollouts: 2
            }
            .promoted_count(4),
            1,
            "at least one action is always promoted"
        );
        assert_eq!(
            SuccessiveHalvingConfig {
                keep_fraction: 2.0,
                extra_rollouts: 2
            }
            .promoted_count(4),
            4,
            "keep_fraction is clamped"
        );
        assert!(SuccessiveHalvingConfig::default().runs_stage_two(2));
        assert!(!SuccessiveHalvingConfig::default().runs_stage_two(1));
        assert!(
            !SuccessiveHalvingConfig {
                keep_fraction: 0.5,
                extra_rollouts: 0,
            }
            .runs_stage_two(8),
            "zero extra rollouts skip stage 2"
        );
    }

    #[test]
    fn promotion_ranks_by_bound_then_depth_then_order() {
        let legal = vec![
            (0, MacroAction::BuyJoker(0)),
            (1, MacroAction::LeaveShop),
            (2, MacroAction::Reroll),
            (3, MacroAction::BuyJoker(1)),
        ];
        // BuyJoker(0): bound 0.5, ante 2. LeaveShop: bound 0.5, ante 5 -> first.
        // Reroll/BuyJoker(1): bound 0.2, tie -> enumeration order.
        let per_action: Vec<Vec<(usize, bool)>> = vec![
            vec![(2, true), (2, false)],
            vec![(5, true), (5, false)],
            vec![(1, true), (1, false)],
            vec![(1, true), (1, false)],
        ];
        assert_eq!(promotion_order(&legal, &per_action, 1), vec![1, 0, 2, 3]);
    }

    #[test]
    fn halving_promotes_the_top_half_and_extends_only_them() {
        let game = shop_game(0x5EED);
        let micro = micro();
        let macros = Macro::default();
        let config = SearchConfig {
            rollouts_per_action: 2,
            max_actions: 4,
            max_steps: 2,
            parallel: false,
            successive_halving: Some(SuccessiveHalvingConfig {
                keep_fraction: 0.5,
                extra_rollouts: 2,
            }),
            ..SearchConfig::default()
        };
        let decision = MacroSearch::new(&micro, &macros, config)
            .choose(&game)
            .expect("shop has legal actions");

        let promoted: Vec<&ActionSearchStats> = decision
            .stats
            .iter()
            .filter(|stats| stats.promoted)
            .collect();
        assert_eq!(promoted.len(), promotion_count_for(&decision, 0.5));
        assert!(promoted.len() >= 1 && promoted.len() < decision.stats.len());
        for stats in &decision.stats {
            assert_eq!(stats.stage1_trials + stats.stage2_trials, stats.trials);
            assert_eq!(stats.final_antes.len(), stats.trials);
            if stats.promoted {
                assert_eq!(stats.stage1_trials, 2, "{}", stats.key);
                assert_eq!(stats.stage2_trials, 2, "{}", stats.key);
                assert_eq!(stats.trials, 4, "{}", stats.key);
            } else {
                assert_eq!(stats.stage1_trials, 2, "{}", stats.key);
                assert_eq!(stats.stage2_trials, 0, "{}", stats.key);
                assert_eq!(stats.trials, 2, "{}", stats.key);
            }
        }

        // The choice comes from the promoted set.
        let chosen = decision
            .stats
            .iter()
            .find(|stats| stats.action == decision.chosen)
            .expect("chosen action is logged");
        assert!(chosen.promoted);
    }

    fn promotion_count_for(decision: &SearchDecision, keep_fraction: f64) -> usize {
        SuccessiveHalvingConfig {
            keep_fraction,
            extra_rollouts: 2,
        }
        .promoted_count(decision.stats.len())
    }

    #[test]
    fn halving_with_zero_extra_rollouts_keeps_stage_one_only() {
        let game = shop_game(0x5EED);
        let micro = micro();
        let macros = Macro::default();
        let config = SearchConfig {
            rollouts_per_action: 2,
            max_actions: 4,
            max_steps: 2,
            parallel: false,
            successive_halving: Some(SuccessiveHalvingConfig {
                keep_fraction: 0.5,
                extra_rollouts: 0,
            }),
            ..SearchConfig::default()
        };
        let decision = MacroSearch::new(&micro, &macros, config)
            .choose(&game)
            .expect("shop has legal actions");
        for stats in &decision.stats {
            assert_eq!(stats.stage2_trials, 0);
            assert_eq!(stats.stage1_trials, stats.trials);
            assert!(
                stats.promoted,
                "no stage 2 means every completed action stays eligible"
            );
        }
    }

    #[test]
    fn halving_disabled_keeps_every_action_eligible() {
        let game = shop_game(0x5EED);
        let micro = micro();
        let macros = Macro::default();
        let config = SearchConfig {
            rollouts_per_action: 1,
            max_actions: 4,
            max_steps: 2,
            parallel: false,
            successive_halving: None,
            ..SearchConfig::default()
        };
        let decision = MacroSearch::new(&micro, &macros, config)
            .choose(&game)
            .expect("shop has legal actions");
        assert!(decision.stats.iter().all(|stats| stats.promoted));
        assert!(decision.stats.iter().all(|stats| stats.stage2_trials == 0));
    }

    #[test]
    fn selection_is_restricted_to_promoted_actions() {
        let config = SearchConfig::default();
        let stats = vec![
            stats(MacroAction::BuyJoker(0), 0.95, 9.0, 9.0),
            stats(MacroAction::LeaveShop, 0.20, 1.0, 1.0),
        ];
        assert_eq!(select_best_index(&stats, &config, 1), Some(0));
        assert_eq!(
            select_best_index_among(&stats, &[1], &config, 1),
            Some(1),
            "a pruned action cannot win even with a much better small sample"
        );
        assert_eq!(select_best_index_among(&stats, &[], &config, 1), None);
    }

    #[test]
    fn search_is_deterministic_with_unlimited_micro_budgets() {
        let game = shop_game(0xCAFE);
        let micro = micro();
        let macros = Macro::default();
        let search = MacroSearch::new(&micro, &macros, tiny_config(2));
        let first = search.choose(&game).expect("first decision");
        let second = search.choose(&game).expect("second decision");
        assert_eq!(first.chosen, second.chosen);
        assert_eq!(first.stats.len(), second.stats.len());
        for (left, right) in first.stats.iter().zip(&second.stats) {
            assert_eq!(left.action, right.action);
            assert_eq!(left.key, right.key);
            assert_eq!(left.legal_index, right.legal_index);
            assert_eq!(left.trials, right.trials);
            assert_eq!(left.wins, right.wins);
            assert_eq!(left.final_antes, right.final_antes);
            assert!((left.win_lower_bound - right.win_lower_bound).abs() < 1e-12);
        }
    }

    #[test]
    fn parallel_and_serial_search_agree_on_deep_rollouts() {
        // Long enough to reach at least one later shop and exercise the
        // fork's global card/Joker id minting.
        let game = shop_game(0x5EED);
        let micro = micro();
        let macros = Macro::default();
        let base = SearchConfig {
            rollouts_per_action: 2,
            max_actions: 4,
            max_steps: 60,
            common_random_numbers: true,
            parallel: true,
            fast_micro: Some(fast_micro_config()),
            ..SearchConfig::default()
        };
        let parallel = MacroSearch::new(&micro, &macros, base.clone())
            .choose(&game)
            .expect("parallel decision");
        let serial = MacroSearch::new(
            &micro,
            &macros,
            SearchConfig {
                parallel: false,
                ..base
            },
        )
        .choose(&game)
        .expect("serial decision");

        assert_eq!(parallel.chosen, serial.chosen);
        assert_eq!(parallel.stats.len(), serial.stats.len());
        assert_eq!(parallel.legal_action_count, serial.legal_action_count);
        for (left, right) in parallel.stats.iter().zip(&serial.stats) {
            assert_eq!(left.action, right.action);
            assert_eq!(left.trials, right.trials);
            assert_eq!(left.stage1_trials, right.stage1_trials);
            assert_eq!(left.stage2_trials, right.stage2_trials);
            assert_eq!(left.promoted, right.promoted);
            assert_eq!(left.wins, right.wins);
            assert_eq!(left.final_antes, right.final_antes);
        }
        assert!(
            parallel.stats.iter().any(|stats| stats.stage2_trials > 0),
            "the default config exercises stage 2"
        );
        assert!(
            parallel.stats.iter().any(|stats| !stats.promoted),
            "the default config prunes at least one action"
        );
    }

    #[test]
    fn common_random_numbers_pair_stage_two_trials_across_survivors() {
        let base = 0xC0FFEE;
        let buy = MacroAction::BuyJoker(0);
        let leave = MacroAction::LeaveShop;
        let stage1_rollouts = SearchConfig::default().rollouts_per_action;
        let extra = SuccessiveHalvingConfig::default().extra_rollouts;
        for offset in 0..extra {
            let trial = stage1_rollouts + offset;
            assert_eq!(
                trial_seed(base, &buy, 0, trial, true),
                trial_seed(base, &leave, 4, trial, true),
                "stage-2 trial {trial} must pair survivors"
            );
            assert_ne!(
                trial_seed(base, &buy, 0, trial, true),
                trial_seed(base, &buy, 0, trial - 1, true),
                "stage-2 trials continue rather than repeat stage 1"
            );
        }
    }

    #[test]
    fn no_legal_actions_returns_none() {
        let mut game = Game::new(GameConfig::new());
        game.stage = Stage::End(balatro_rs::stage::End::Lose);
        let micro = micro();
        let macros = Macro::default();
        let search = MacroSearch::new(&micro, &macros, tiny_config(1));
        assert!(search.choose(&game).is_none());
    }

    #[test]
    fn rollout_uses_micro_without_panicking() {
        let game = shop_game(0x1234);
        let micro = micro();
        let macros = Macro::default();
        let config = RunConfig {
            ante_cap: 1,
            max_steps: 4,
            max_blind_steps: 4,
        };
        let outcome = rollout(&game, &config, &micro, &macros).expect("rollout");
        assert!(outcome.final_ante >= 1);
    }
}
