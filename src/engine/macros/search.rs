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
//! Rollouts are seeded deterministically from the game's seed and the action
//! key, so the same state and configuration choose the same action. A Micro
//! configuration with wall-clock budgets (`--quick`) is only approximately
//! reproducible, because timing can cut a search short. Unlimited budgets are
//! deterministic.

use std::collections::HashSet;

use balatro_rs::game::Game;
use serde::{Deserialize, Serialize};

use crate::engine::{
    Macro, MacroAction,
    macros::actions::{legal_action_index, legal_macro_actions},
    micro::Micro,
    run::{RunConfig, RunEnd, rollout},
};

/// Number of standard deviations used by [`wilson_lower_bound`] (95%).
const WILSON_Z: f64 = 1.96;

/// Tunables for one macro search decision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SearchConfig {
    /// Rollouts per candidate action. At least one trial is always attempted.
    pub rollouts_per_action: usize,
    /// Maximum actions evaluated at this state. The baseline policy's action
    /// is kept first, then the legal list in its stable order.
    pub max_actions: usize,
    /// Total macro/micro step cap for one rollout.
    pub max_steps: usize,
    /// How much win-lower-bound a candidate may give up to be considered
    /// for a deeper final ante.
    pub risk_epsilon: f64,
    /// Final-ante difference treated as a tie when comparing depth.
    pub depth_tie_epsilon: f64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            rollouts_per_action: 8,
            max_actions: 8,
            max_steps: 500,
            risk_epsilon: 0.05,
            depth_tie_epsilon: 0.5,
        }
    }
}

/// Aggregated rollouts for one candidate action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionSearchStats {
    pub action: MacroAction,
    /// Rollouts that executed the action and finished (terminal or step cap).
    /// Action execution errors are skipped, so this can be below the requested
    /// trial count.
    pub trials: usize,
    pub wins: usize,
    pub win_rate: f64,
    /// 95% Wilson lower bound on `win_rate`.
    pub win_lower_bound: f64,
    /// Mean final ante across all completed rollouts.
    pub mean_final_ante: f64,
    /// Mean final ante among winning rollouts; `0.0` when nothing won.
    pub mean_final_ante_on_win: f64,
    /// Final ante for each completed rollout, in trial order.
    pub final_antes: Vec<usize>,
}

/// The selected action and every evaluated action's statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchDecision {
    pub chosen: MacroAction,
    /// Stats in evaluation order: the policy action first, then legal-list
    /// order, truncated to `max_actions`.
    pub stats: Vec<ActionSearchStats>,
}

/// One-step macro search evaluator.
pub struct MacroSearch<'a> {
    micro: &'a Micro,
    policy: &'a Macro,
    config: SearchConfig,
}

impl<'a> MacroSearch<'a> {
    pub fn new(micro: &'a Micro, policy: &'a Macro, config: SearchConfig) -> Self {
        Self {
            micro,
            policy,
            config,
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
        let actions = capped_actions(&legal, policy_action.as_ref(), self.config.max_actions);
        if actions.is_empty() {
            return None;
        }

        let rollouts = self.config.rollouts_per_action.max(1);
        let run_config = self.rollout_config(game);
        let mut stats = Vec::with_capacity(actions.len());

        for (action_index, action) in actions.iter().enumerate() {
            let mut outcomes = Vec::with_capacity(rollouts);
            for trial in 0..rollouts {
                let mut sim = game.clone();
                sim.reseed(trial_seed(game.seed, action, action_index, trial));
                if action.execute_sim(&mut sim).is_err() {
                    // A listed action can still be rejected by the simulator
                    // (for example after a state import); skip that trial
                    // instead of aborting the decision.
                    continue;
                }
                let Ok(outcome) = rollout(&sim, &run_config, self.micro, self.policy) else {
                    continue;
                };
                outcomes.push((outcome.final_ante, outcome.end == RunEnd::Win));
            }

            if let Some(action_stats) = ActionSearchStats::from_rollouts(action.clone(), &outcomes)
            {
                stats.push(action_stats);
            }
        }

        let chosen_index = select_best_index(&stats, &self.config)?;
        Some(SearchDecision {
            chosen: stats[chosen_index].action.clone(),
            stats,
        })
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

impl ActionSearchStats {
    fn from_rollouts(action: MacroAction, outcomes: &[(usize, bool)]) -> Option<Self> {
        if outcomes.is_empty() {
            return None;
        }
        let trials = outcomes.len();
        let wins = outcomes.iter().filter(|(_, won)| *won).count();
        let win_rate = wins as f64 / trials as f64;
        let win_antes: Vec<usize> = outcomes
            .iter()
            .filter(|(_, won)| *won)
            .map(|(ante, _)| *ante)
            .collect();
        let final_antes: Vec<usize> = outcomes.iter().map(|(ante, _)| *ante).collect();
        Some(Self {
            action,
            trials,
            wins,
            win_rate,
            win_lower_bound: wilson_lower_bound(wins, trials),
            mean_final_ante: mean(&final_antes),
            mean_final_ante_on_win: if win_antes.is_empty() {
                0.0
            } else {
                mean(&win_antes)
            },
            final_antes,
        })
    }
}

fn mean(values: &[usize]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<usize>() as f64 / values.len() as f64
    }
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
    let mut actions = Vec::with_capacity(legal.len().min(max_actions.max(1)));
    let mut seen = HashSet::new();

    if let Some(policy_action) = policy_action
        && legal_action_index(legal, policy_action).is_some()
    {
        actions.push(policy_action.clone());
        seen.insert(policy_action.key());
    }
    for action in legal {
        if actions.len() >= max_actions.max(1) {
            break;
        }
        if seen.insert(action.key()) {
            actions.push(action.clone());
        }
    }
    actions.truncate(max_actions.max(1));
    actions
}

fn select_best_index(stats: &[ActionSearchStats], config: &SearchConfig) -> Option<usize> {
    let best_bound = stats
        .iter()
        .map(|stats| stats.win_lower_bound)
        .fold(f64::NEG_INFINITY, f64::max);
    if !best_bound.is_finite() {
        return None;
    }

    let risk_window = best_bound - config.risk_epsilon.max(0.0);
    let eligible: Vec<usize> = stats
        .iter()
        .enumerate()
        .filter(|(_, stats)| stats.win_lower_bound + f64::EPSILON >= risk_window)
        .map(|(index, _)| index)
        .collect();
    if eligible.is_empty() {
        return Some(0);
    }

    let best_depth = eligible
        .iter()
        .map(|index| stats[*index].mean_final_ante_on_win)
        .fold(f64::NEG_INFINITY, f64::max);
    let depth_window = best_depth - config.depth_tie_epsilon.max(0.0);
    let mut best: Option<usize> = None;
    for index in eligible {
        if stats[index].mean_final_ante_on_win + f64::EPSILON < depth_window {
            continue;
        }
        best = match best {
            None => Some(index),
            Some(current) => {
                let candidate = &stats[index];
                let incumbent = &stats[current];
                let higher_bound =
                    candidate.win_lower_bound > incumbent.win_lower_bound + f64::EPSILON;
                let same_bound =
                    (candidate.win_lower_bound - incumbent.win_lower_bound).abs() <= f64::EPSILON;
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
    best.or(Some(0))
}

/// Mix a base seed with a candidate action and trial index. The action key is
/// hashed with FNV-1a so the trial stream does not depend on Rust's hasher
/// randomisation.
fn trial_seed(base: u64, action: &MacroAction, action_index: usize, trial: usize) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in action.key().as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(
        base ^ hash
            ^ (action_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (trial as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
    )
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
        ActionSearchStats {
            action,
            trials: 8,
            wins: (lower * 8.0).round() as usize,
            win_rate: lower,
            win_lower_bound: lower,
            mean_final_ante: mean_all,
            mean_final_ante_on_win: mean_win,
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
    fn failed_trials_are_skipped_and_do_not_emit_stats() {
        assert!(
            ActionSearchStats::from_rollouts(MacroAction::LeaveShop, &[]).is_none(),
            "an action whose every trial failed must not produce a zero-trial stat"
        );
        let stats =
            ActionSearchStats::from_rollouts(MacroAction::LeaveShop, &[(1, false), (1, true)])
                .expect("one completed trial");
        assert_eq!(stats.trials, 2);
        assert_eq!(stats.wins, 1);
        assert_eq!(stats.final_antes, vec![1, 1]);
        assert_eq!(stats.mean_final_ante_on_win, 1.0);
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
            select_best_index(&candidates, &config),
            Some(1),
            "depth inside the risk window should win"
        );

        let outside = vec![
            stats(MacroAction::BuyJoker(0), 0.90, 2.0, 2.0),
            stats(MacroAction::LeaveShop, 0.70, 9.0, 9.0),
        ];
        assert_eq!(select_best_index(&outside, &config), Some(0));
    }

    #[test]
    fn selection_prefers_higher_bound_when_depth_ties() {
        let config = SearchConfig::default();
        let candidates = vec![
            stats(MacroAction::BuyJoker(0), 0.60, 4.0, 4.0),
            stats(MacroAction::LeaveShop, 0.80, 4.1, 4.1),
        ];
        assert_eq!(select_best_index(&candidates, &config), Some(1));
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
        for stats in &decision.stats {
            assert!(legal.contains(&stats.action));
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
            assert_eq!(left.trials, right.trials);
            assert_eq!(left.wins, right.wins);
            assert_eq!(left.final_antes, right.final_antes);
            assert!((left.win_lower_bound - right.win_lower_bound).abs() < 1e-12);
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
