//! Search configuration: tunables, rollout profiles, and config provenance.

use serde::{Deserialize, Serialize};

use crate::config::MicroConfig;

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
    /// Log search statistics but keep the baseline action.
    ///
    /// Low-trial search is noisy enough to pick skips and shop exits that the
    /// teacher avoids, so data generation can collect counterfactual Q labels
    /// without letting search steer the run.
    #[serde(default)]
    pub shadow: bool,
    /// Only search when the baseline action is a strategic macro decision.
    #[serde(default)]
    pub hard_only: bool,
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
            shadow: false,
            hard_only: false,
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
    /// Search stats were logged but the baseline action was executed.
    #[serde(default)]
    pub shadow: bool,
    /// Search ran only on strategic macro decisions.
    #[serde(default)]
    pub hard_only: bool,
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
            shadow: config.shadow,
            hard_only: config.hard_only,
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
