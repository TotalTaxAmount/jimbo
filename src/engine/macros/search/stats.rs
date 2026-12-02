//! Rollout statistics, Wilson bounds, and action selection.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::engine::{MacroAction, macros::legal_actions::legal_action_index};

use super::config::{GAME_WIN_ANTE, SearchConfig, SearchConfigSummary};

/// Number of standard deviations used by [`wilson_lower_bound`] (95%).
const WILSON_Z: f64 = 1.96;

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
    /// Cap-relative wins: rollouts that ended with
    /// [`RunEnd::Win`](crate::engine::run::RunEnd::Win).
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

/// Search targets attached to a logged macro transition.
///
/// `chosen` is the action search recommended. `chosen_by_search` is `false`
/// when exploration overrode that recommendation; the executed action and its
/// provenance remain in the parent
/// [`TransitionRecord`](super::super::logging::TransitionRecord).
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

impl ActionSearchStats {
    pub(crate) fn from_rollouts(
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
    pub(crate) fn from_staged_rollouts(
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
pub(crate) fn game_win(final_ante: usize, ante_cap: usize, cap_win: bool) -> bool {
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
pub(crate) fn promotion_order(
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
pub(crate) fn select_best_index(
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
pub(crate) fn select_best_index_among(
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
