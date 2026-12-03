//! Optional profiling counters for the micro planner.
//!
//! Enabled by the `profile` feature, which the root crate forwards through
//! its `micro-profile` feature. When the feature is disabled every entry
//! point here is an inlined no-op: no atomics, mutexes, or `Instant::now()`
//! calls are compiled into the planner.
//!
//! The snapshot is process-wide. Counters are updated with `Relaxed`
//! ordering because they are diagnostics, not synchronization.

#[cfg(feature = "profile")]
use std::sync::Mutex;
#[cfg(feature = "profile")]
use std::time::Instant;

/// A readable snapshot of the micro profiling counters.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// Game clones that set up a root rollout or economy simulation.
    pub clone_root_setup: u64,
    /// Game clones for a recursive child action in `search`.
    pub clone_recursive_child: u64,
    /// Game clones that enter the continuation policy.
    pub clone_continuation_entry: u64,
    /// Clones attributable to `register_jokers` (each rebuild clones the
    /// game state inside the engine).
    pub clone_registration: u64,
    /// Best-play selections and top-play ranking requests.
    pub best_play_calls: u64,
    /// Play subsets enumerated for scoring.
    pub subsets_enumerated: u64,
    /// Calls into the pure scoring summary entry points.
    pub score_calls: u64,
    /// Greedy policy iterations across all rollouts.
    pub policy_steps: u64,
    /// Root/world evaluation jobs scheduled.
    pub evaluate_jobs: u64,
    /// Worlds dropped because at least one root produced no terminal trial.
    pub incomplete_worlds: u64,
    /// Trials that hit the configured horizon.
    pub horizon_trials: u64,
    /// Trials that hit the search deadline.
    pub deadline_trials: u64,
    /// Trials rejected as invalid.
    pub invalid_trials: u64,
    /// `decide_inner` calls recorded.
    pub decisions: u64,
    /// Sum of all recorded decision durations.
    pub decision_total_ms: f64,
    /// Decision latency percentiles in milliseconds.
    pub decision_p50_ms: f64,
    pub decision_p95_ms: f64,
    pub decision_p99_ms: f64,
    pub decision_max_ms: f64,
    /// Inclusive cumulative time in each profiled phase.
    pub best_play_ns: u64,
    pub enumerate_ns: u64,
    pub order_ns: u64,
    pub joint_ns: u64,
    pub policy_loop_ns: u64,
    pub evaluate_root_ns: u64,
    pub search_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    BestPlay,
    Enumerate,
    Order,
    Joint,
    PolicyLoop,
    EvaluateRoot,
    Search,
}

#[cfg(feature = "profile")]
impl Metric {
    const COUNT: usize = 7;
    fn index(self) -> usize {
        match self {
            Self::BestPlay => 0,
            Self::Enumerate => 1,
            Self::Order => 2,
            Self::Joint => 3,
            Self::PolicyLoop => 4,
            Self::EvaluateRoot => 5,
            Self::Search => 6,
        }
    }
}

#[cfg(feature = "profile")]
mod counters {
    use super::Metric;
    use std::sync::atomic::AtomicU64;

    pub(super) static CLONE_ROOT_SETUP: AtomicU64 = AtomicU64::new(0);
    pub(super) static CLONE_RECURSIVE_CHILD: AtomicU64 = AtomicU64::new(0);
    pub(super) static CLONE_CONTINUATION_ENTRY: AtomicU64 = AtomicU64::new(0);
    pub(super) static CLONE_REGISTRATION: AtomicU64 = AtomicU64::new(0);
    pub(super) static BEST_PLAY_CALLS: AtomicU64 = AtomicU64::new(0);
    pub(super) static SUBSETS_ENUMERATED: AtomicU64 = AtomicU64::new(0);
    pub(super) static SCORE_CALLS: AtomicU64 = AtomicU64::new(0);
    pub(super) static POLICY_STEPS: AtomicU64 = AtomicU64::new(0);
    pub(super) static EVALUATE_JOBS: AtomicU64 = AtomicU64::new(0);
    pub(super) static INCOMPLETE_WORLDS: AtomicU64 = AtomicU64::new(0);
    pub(super) static HORIZON_TRIALS: AtomicU64 = AtomicU64::new(0);
    pub(super) static DEADLINE_TRIALS: AtomicU64 = AtomicU64::new(0);
    pub(super) static INVALID_TRIALS: AtomicU64 = AtomicU64::new(0);
    pub(super) static METRIC_NS: [AtomicU64; Metric::COUNT] =
        [const { AtomicU64::new(0) }; Metric::COUNT];
}

#[cfg(feature = "profile")]
static DECISION_TIMES_MS: Mutex<Vec<f64>> = Mutex::new(Vec::new());

#[cfg(feature = "profile")]
#[inline]
pub fn snapshot() -> Snapshot {
    use std::sync::atomic::Ordering::Relaxed;

    let mut times = DECISION_TIMES_MS
        .lock()
        .map(|times| times.clone())
        .unwrap_or_default();
    times.sort_by(f64::total_cmp);
    let total_ms: f64 = times.iter().sum();
    let percentile = |quantile: f64| -> f64 {
        let Some(last) = times.len().checked_sub(1) else {
            return 0.0;
        };
        let index = (quantile * last as f64).round() as usize;
        times[index.min(last)]
    };

    Snapshot {
        clone_root_setup: counters::CLONE_ROOT_SETUP.load(Relaxed),
        clone_recursive_child: counters::CLONE_RECURSIVE_CHILD.load(Relaxed),
        clone_continuation_entry: counters::CLONE_CONTINUATION_ENTRY.load(Relaxed),
        clone_registration: counters::CLONE_REGISTRATION.load(Relaxed),
        best_play_calls: counters::BEST_PLAY_CALLS.load(Relaxed),
        subsets_enumerated: counters::SUBSETS_ENUMERATED.load(Relaxed),
        score_calls: counters::SCORE_CALLS.load(Relaxed),
        policy_steps: counters::POLICY_STEPS.load(Relaxed),
        evaluate_jobs: counters::EVALUATE_JOBS.load(Relaxed),
        incomplete_worlds: counters::INCOMPLETE_WORLDS.load(Relaxed),
        horizon_trials: counters::HORIZON_TRIALS.load(Relaxed),
        deadline_trials: counters::DEADLINE_TRIALS.load(Relaxed),
        invalid_trials: counters::INVALID_TRIALS.load(Relaxed),
        decisions: times.len() as u64,
        decision_total_ms: total_ms,
        decision_p50_ms: percentile(0.50),
        decision_p95_ms: percentile(0.95),
        decision_p99_ms: percentile(0.99),
        decision_max_ms: times.last().copied().unwrap_or(0.0),
        best_play_ns: counters::METRIC_NS[Metric::BestPlay.index()].load(Relaxed),
        enumerate_ns: counters::METRIC_NS[Metric::Enumerate.index()].load(Relaxed),
        order_ns: counters::METRIC_NS[Metric::Order.index()].load(Relaxed),
        joint_ns: counters::METRIC_NS[Metric::Joint.index()].load(Relaxed),
        policy_loop_ns: counters::METRIC_NS[Metric::PolicyLoop.index()].load(Relaxed),
        evaluate_root_ns: counters::METRIC_NS[Metric::EvaluateRoot.index()].load(Relaxed),
        search_ns: counters::METRIC_NS[Metric::Search.index()].load(Relaxed),
    }
}

#[cfg(not(feature = "profile"))]
#[inline]
pub fn snapshot() -> Snapshot {
    Snapshot::default()
}

macro_rules! counter {
    ($(#[$doc:meta])* $name:ident => $static:ident) => {
        $(#[$doc])*
        #[cfg(feature = "profile")]
        #[inline]
        pub fn $name() {
            counters::$static.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }

        $(#[$doc])*
        #[cfg(not(feature = "profile"))]
        #[inline]
        pub fn $name() {}
    };
}

counter!(
    /// One game clone that sets up a root rollout or economy simulation.
    clone_root_setup => CLONE_ROOT_SETUP
);
counter!(
    /// One game clone for a recursive child action.
    clone_recursive_child => CLONE_RECURSIVE_CHILD
);
counter!(
    /// One game clone entering the continuation policy.
    clone_continuation_entry => CLONE_CONTINUATION_ENTRY
);
counter!(
    /// One clone attributable to `register_jokers`.
    clone_registration => CLONE_REGISTRATION
);
counter!(
    /// One best-play selection or top-play ranking request.
    best_play_calls => BEST_PLAY_CALLS
);
counter!(
    /// One call into a pure scoring summary entry point.
    score_calls => SCORE_CALLS
);
counter!(
    /// One greedy policy iteration.
    policy_steps => POLICY_STEPS
);
counter!(
    /// One world dropped for an incomplete root set.
    incomplete_worlds => INCOMPLETE_WORLDS
);
counter!(
    /// One trial that hit the horizon.
    horizon_trials => HORIZON_TRIALS
);
counter!(
    /// One trial that hit the deadline.
    deadline_trials => DEADLINE_TRIALS
);
counter!(
    /// One trial rejected as invalid.
    invalid_trials => INVALID_TRIALS
);

/// Add the number of play subsets enumerated for scoring.
#[cfg(feature = "profile")]
#[inline]
pub fn subsets_enumerated(count: u64) {
    counters::SUBSETS_ENUMERATED.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
}

/// Add the number of play subsets enumerated for scoring.
#[cfg(not(feature = "profile"))]
#[inline]
pub fn subsets_enumerated(_count: u64) {}

/// Add the number of evaluation jobs scheduled.
#[cfg(feature = "profile")]
#[inline]
pub fn evaluate_jobs(count: u64) {
    counters::EVALUATE_JOBS.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
}

/// Add the number of evaluation jobs scheduled.
#[cfg(not(feature = "profile"))]
#[inline]
pub fn evaluate_jobs(_count: u64) {}

/// Add the world/trial outcomes reported by one evaluation pass.
#[cfg(feature = "profile")]
#[inline]
pub fn evaluate_outcomes(incomplete: u64, horizon: u64, deadline: u64, invalid: u64) {
    use std::sync::atomic::Ordering::Relaxed;

    counters::INCOMPLETE_WORLDS.fetch_add(incomplete, Relaxed);
    counters::HORIZON_TRIALS.fetch_add(horizon, Relaxed);
    counters::DEADLINE_TRIALS.fetch_add(deadline, Relaxed);
    counters::INVALID_TRIALS.fetch_add(invalid, Relaxed);
}

/// Add the world/trial outcomes reported by one evaluation pass.
#[cfg(not(feature = "profile"))]
#[inline]
pub fn evaluate_outcomes(_incomplete: u64, _horizon: u64, _deadline: u64, _invalid: u64) {}

/// Records an inclusive phase duration when dropped.
#[cfg(feature = "profile")]
pub struct Timer {
    start: Instant,
    metric: Metric,
}

#[cfg(feature = "profile")]
impl Timer {
    #[inline]
    pub fn new(metric: Metric) -> Self {
        Self {
            start: Instant::now(),
            metric,
        }
    }
}

#[cfg(feature = "profile")]
impl Drop for Timer {
    fn drop(&mut self) {
        let ns = self.start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        counters::METRIC_NS[self.metric.index()]
            .fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }
}

/// No-op timer when profiling is disabled.
#[cfg(not(feature = "profile"))]
pub struct Timer;

#[cfg(not(feature = "profile"))]
impl Timer {
    #[inline]
    pub fn new(_metric: Metric) -> Self {
        Self
    }
}

/// Records one `decide_inner` duration when dropped.
#[cfg(feature = "profile")]
pub struct DecisionTimer {
    start: Instant,
}

#[cfg(feature = "profile")]
impl DecisionTimer {
    #[inline]
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

#[cfg(feature = "profile")]
impl Drop for DecisionTimer {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f64() * 1000.0;
        if let Ok(mut times) = DECISION_TIMES_MS.lock() {
            times.push(ms);
        }
    }
}
