//! Epsilon-greedy exploration for simulated data collection.
//!
//! The hand-coded [`Macro`](super::Macro) policy only buys Jokers, packs, and
//! planets. It never sells, rerolls, uses non-planet consumables, or picks most
//! pack contents (including target-bearing pack cards), so a pure-policy
//! campaign leaves those transitions unrepresented in the RL data. With
//! probability `epsilon` the run loop instead samples uniformly from
//! [`legal_macro_actions`], which is exactly the set of transitions the
//! simulator accepts.
//!
//! Exploration is deterministic. The RNG is re-derived from the run seed, the
//! run id, and the decision step, so the same campaign seed reproduces the same
//! action sequence regardless of how the process is scheduled.
//!
//! Blind stages are never explored: Micro owns those decisions, and
//! `legal_macro_actions` is empty there anyway.

use balatro_rs::{game::Game, stage::Stage};
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::IndexedRandom};

use super::{MacroAction, actions::legal_macro_actions};

/// Exploration settings for one simulated run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Exploration {
    /// Probability of sampling a uniformly random legal macro action.
    pub epsilon: f64,
    /// Run seed, combined with `run_id` and the step for the per-step RNG.
    pub seed: u64,
    /// Stable run id within a campaign (for example `"{campaign}-{index}"`).
    pub run_id: String,
}

/// One exploration decision: the selected action and whether the sampler
/// produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub action: Option<MacroAction>,
    /// True only when the action came from the uniform sampler. A sampled
    /// action that happens to equal the policy's action is still exploratory.
    pub exploratory: bool,
}

impl Choice {
    fn policy(action: Option<MacroAction>) -> Self {
        Self {
            action,
            exploratory: false,
        }
    }
}

impl Exploration {
    /// Build exploration settings. `epsilon` is clamped to `[0, 1]` when used.
    pub fn new(epsilon: f64, seed: u64, run_id: impl Into<String>) -> Self {
        Self {
            epsilon,
            seed,
            run_id: run_id.into(),
        }
    }

    /// No exploration; the policy's action is always used.
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Whether this run may sample random actions.
    pub fn is_active(&self) -> bool {
        self.epsilon > 0.0
    }

    /// RNG for the decision at `step`.
    pub fn rng_for_step(&self, step: usize) -> StdRng {
        exploration_rng(self.seed, &self.run_id, step)
    }

    /// Pick the action for one non-blind decision at `step`.
    ///
    /// When exploration is disabled, on a blind stage, or when the current
    /// stage has no legal macro actions, this returns `policy_action`
    /// unchanged. Otherwise it samples a legal action with probability
    /// `epsilon` and falls back to the policy.
    pub fn choose(
        &self,
        game: &Game,
        policy_action: Option<MacroAction>,
        step: usize,
    ) -> Option<MacroAction> {
        self.choose_labeled(game, policy_action, step).action
    }

    /// [`Self::choose`] plus the provenance of the returned action.
    pub fn choose_labeled(
        &self,
        game: &Game,
        policy_action: Option<MacroAction>,
        step: usize,
    ) -> Choice {
        if !self.is_active() || matches!(game.stage, Stage::Blind(_)) {
            return Choice::policy(policy_action);
        }
        let mut rng = self.rng_for_step(step);
        choose_action_labeled(game, policy_action, self.epsilon, &mut rng)
    }
}

/// Choose a uniformly random legal action with probability `epsilon`.
///
/// `rng` is consumed even when the policy wins the coin flip, so a caller that
/// derives the RNG per step stays reproducible. Samples never come from outside
/// [`legal_macro_actions`]; if that list is empty the policy action wins.
pub fn choose_action(
    game: &Game,
    policy_action: Option<MacroAction>,
    epsilon: f64,
    rng: &mut StdRng,
) -> Option<MacroAction> {
    choose_action_labeled(game, policy_action, epsilon, rng).action
}

/// [`choose_action`] plus whether the action came from the sampler.
pub fn choose_action_labeled(
    game: &Game,
    policy_action: Option<MacroAction>,
    epsilon: f64,
    rng: &mut StdRng,
) -> Choice {
    let epsilon = epsilon.clamp(0.0, 1.0);
    if epsilon <= 0.0 {
        return Choice::policy(policy_action);
    }
    let legal = legal_macro_actions(game);
    if legal.is_empty() || !rng.random_bool(epsilon) {
        return Choice::policy(policy_action);
    }
    match legal.choose(rng).cloned() {
        Some(action) => Choice {
            action: Some(action),
            exploratory: true,
        },
        None => Choice::policy(policy_action),
    }
}

/// Seed for one decision, derived from the run seed, run id, and step.
pub fn exploration_seed(seed: u64, run_id: &str, step: usize) -> u64 {
    let run = fnv1a(run_id.as_bytes());
    splitmix64(seed ^ run.rotate_left(17) ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Deterministic RNG for one decision.
pub fn exploration_rng(seed: u64, run_id: &str, step: usize) -> StdRng {
    StdRng::seed_from_u64(exploration_seed(seed, run_id, step))
}

/// FNV-1a over the run id. Stable across Rust versions and platforms.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// SplitMix64 finalizer.
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests;
