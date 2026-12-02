//! One-step Monte Carlo search over macro actions.
//!
//! This is the bootstrap evaluator: it does **not** use a learned value
//! model. At a macro state it enumerates the legal actions, applies each one
//! to a clone of the game, and rolls the rest of the run out under the
//! baseline [`Macro`](crate::engine::Macro) policy plus
//! [`Micro`](crate::engine::micro::Micro) for blind decisions. The outcome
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
//! can swap in a cheap rollout-only [`MicroConfig`](crate::config::MicroConfig),
//! leaving the live planner unchanged.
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

mod config;
mod engine;
mod run_rollout;
mod stats;

pub(crate) use run_rollout::rollout;

pub use config::{
    FAST_MICRO_PROFILE, FAST_MICRO_WORLDS, GAME_WIN_ANTE, SearchConfig, SearchConfigSummary,
    SearchMicroSummary, SuccessiveHalvingConfig, fast_micro_config,
};
pub use engine::MacroSearch;
pub use stats::{
    ActionSearchStats, SearchDecision, SearchSummary, capped_action_indices, capped_actions,
    wilson_lower_bound,
};

#[cfg(test)]
mod tests;
