//! Runtime configuration, loaded from `jimbo.yaml`.
//!
//! Environmental overrides exist for experiments and benchmarking; the file is
//! the source of truth for live play.

use std::{env, fmt, fs, io, path::PathBuf, str::FromStr, time::Duration};

use serde::{Deserialize, Serialize};

pub const CONFIG_PATH_ENV: &str = "JIMBO_CONFIG";
pub const DEFAULT_CONFIG_PATH: &str = "jimbo.yaml";

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub micro: MicroConfig,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct MicroConfig {
    /// Sampled draw-pile worlds per decision. A ceiling: the budget can stop
    /// the trial loop early.
    pub worlds: usize,
    /// How much clear probability a line may give up for more cash. With `n`
    /// trials, one clear is worth `1 / n`.
    pub risk_epsilon: f64,
    /// One-ply lookahead after the root action.
    pub recursive_depth: usize,
    /// Rollout wall-clock budget in milliseconds. `null` or `0` disables it.
    pub search_budget_ms: Option<u64>,
    /// Top plays kept before card-order optimisation.
    pub top_plays: usize,
    /// Joker lineups up to this size use exact permutation search; larger
    /// lineups use local move search.
    pub order_exact_limit: usize,
    /// Wall-clock budget per joker-order search. `null` or `0` disables it.
    pub order_budget_ms: Option<u64>,
    /// Exact joint card+joker search is used up to this many jokers.
    pub joint_exact_jokers: usize,
    /// Coordinate-ascent iterations for larger joint searches.
    pub joint_iterations: usize,
    /// Maximum starting orders for the approximate joint search.
    pub joint_starts: usize,
    /// Joint neighbourhood polish passes after coordinate ascent.
    pub joint_polish_passes: usize,
    /// Wall-clock budget per joint play-configuration search. In live play
    /// this is now a total per decision, shared by every joint call.
    pub joint_budget_ms: Option<u64>,
    /// Deterministic cap on exact joint configurations when wall-clock
    /// budgets are disabled (bench/replay). 0 or null means unlimited.
    pub joint_max_evals: Option<usize>,
    /// How many top plays get a joint card+joker search.
    pub joint_candidates: usize,
    /// How many made-hand ranks are added as setup candidates.
    pub rank_candidates: usize,
    /// Maximum number of play/discard roots evaluated per decision.
    pub root_candidates: usize,
    /// How many extra hand ranks the recursive search considers.
    pub next_rank_actions: usize,
    /// Fixed world-shuffle seed; `null` derives it from the state.
    pub world_seed: Option<u64>,
    /// Evaluate worlds on all available cores. Results are aggregated in
    /// world order, so unlimited-budget runs stay deterministic.
    pub parallel: bool,
    /// Use analytic expected scoring for internal ranking. Full predictions
    /// remain bit-exact. Disable to A/B the exact branch enumeration.
    pub fast_scoring: bool,
    /// Allow deliberately low-scoring money hands before the finisher.
    pub allow_farming: bool,
    /// Clear probability a farm / econ-discard line may give up.
    pub farm_risk: f64,
    /// Minimum extra expected cash before a farm hand replaces clearing now.
    pub farm_min_gain: f64,
    /// Maximum number of farm hands evaluated before the finisher.
    pub farm_max_k: usize,
    /// Sampled worlds used by the economy comparison. A subset of `worlds`,
    /// kept small because every `k` line is a full strategy rollout.
    pub farm_worlds: usize,
    /// How many guaranteed clearing lines are tried as finisher/reserve sets.
    pub farm_finishers: usize,
    /// Multiplier applied to cash-out money when comparing lines. 1.0 keeps
    /// the current micro value; macro tuning can raise it later.
    pub money_weight: f64,
    /// Use spare discards for economy when the finisher stays safe.
    pub econ_discards: bool,
    /// Keep the current finisher's cards (and Eye hand type) out of farm
    /// hands and econ discards.
    pub reserve_finisher: bool,
}

impl Default for MicroConfig {
    fn default() -> Self {
        Self {
            worlds: 32,
            risk_epsilon: 1.0 / 32.0,
            recursive_depth: 1,
            search_budget_ms: Some(6_000),
            top_plays: 8,
            order_exact_limit: 6,
            order_budget_ms: None,
            joint_exact_jokers: 5,
            joint_iterations: 3,
            joint_starts: 3,
            joint_polish_passes: 2,
            joint_budget_ms: Some(1_500),
            joint_max_evals: Some(6_000),
            joint_candidates: 4,
            rank_candidates: 5,
            root_candidates: 12,
            next_rank_actions: 2,
            world_seed: None,
            parallel: true,
            fast_scoring: true,
            allow_farming: true,
            farm_risk: 0.0,
            farm_min_gain: 1.0,
            farm_max_k: 3,
            farm_worlds: 16,
            farm_finishers: 2,
            money_weight: 1.0,
            econ_discards: true,
            reserve_finisher: true,
        }
    }
}

impl MicroConfig {
    pub fn search_budget(&self) -> Option<Duration> {
        self.search_budget_ms
            .map(Duration::from_millis)
            .filter(|budget| !budget.is_zero())
    }

    pub fn order_budget(&self) -> Option<Duration> {
        self.order_budget_ms
            .map(Duration::from_millis)
            .filter(|budget| !budget.is_zero())
    }

    pub fn joint_budget(&self) -> Option<Duration> {
        self.joint_budget_ms
            .map(Duration::from_millis)
            .filter(|budget| !budget.is_zero())
    }

    pub fn joint_max_evals(&self) -> Option<usize> {
        self.joint_max_evals.filter(|evals| *evals > 0)
    }

    /// Apply `JIMBO_*` pairs, returning human-readable warnings for bad values.
    pub fn apply_env_pairs<I, K, V>(&mut self, pairs: I) -> Vec<String>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let mut warnings = Vec::new();
        for (key, value) in pairs {
            let key = key.as_ref();
            let value = value.as_ref();
            match key {
                "JIMBO_WORLDS" => set(key, value, &mut self.worlds, &mut warnings),
                "JIMBO_EPSILON" => set(key, value, &mut self.risk_epsilon, &mut warnings),
                "JIMBO_DEPTH" => set(key, value, &mut self.recursive_depth, &mut warnings),
                "JIMBO_BUDGET_MS" => {
                    set_optional(key, value, &mut self.search_budget_ms, &mut warnings)
                }
                "JIMBO_TOP_PLAYS" => set(key, value, &mut self.top_plays, &mut warnings),
                "JIMBO_ORDER_EXACT_LIMIT" => {
                    set(key, value, &mut self.order_exact_limit, &mut warnings)
                }
                "JIMBO_ORDER_BUDGET_MS" => {
                    set_optional(key, value, &mut self.order_budget_ms, &mut warnings)
                }
                "JIMBO_JOINT_EXACT_JOKERS" => {
                    set(key, value, &mut self.joint_exact_jokers, &mut warnings)
                }
                "JIMBO_JOINT_ITERATIONS" => {
                    set(key, value, &mut self.joint_iterations, &mut warnings)
                }
                "JIMBO_JOINT_STARTS" => set(key, value, &mut self.joint_starts, &mut warnings),
                "JIMBO_JOINT_POLISH_PASSES" => {
                    set(key, value, &mut self.joint_polish_passes, &mut warnings)
                }
                "JIMBO_JOINT_BUDGET_MS" => {
                    set_optional(key, value, &mut self.joint_budget_ms, &mut warnings)
                }
                "JIMBO_JOINT_MAX_EVALS" => {
                    set_optional(key, value, &mut self.joint_max_evals, &mut warnings)
                }
                "JIMBO_JOINT_CANDIDATES" => {
                    set(key, value, &mut self.joint_candidates, &mut warnings)
                }
                "JIMBO_RANK_CANDIDATES" => {
                    set(key, value, &mut self.rank_candidates, &mut warnings)
                }
                "JIMBO_ROOT_CANDIDATES" => {
                    set(key, value, &mut self.root_candidates, &mut warnings)
                }
                "JIMBO_NEXT_RANK_ACTIONS" => {
                    set(key, value, &mut self.next_rank_actions, &mut warnings)
                }
                "JIMBO_WORLD_SEED" => set_optional(key, value, &mut self.world_seed, &mut warnings),
                "JIMBO_PARALLEL" => set_bool(key, value, &mut self.parallel, &mut warnings),
                "JIMBO_FAST_SCORING" => set_bool(key, value, &mut self.fast_scoring, &mut warnings),
                "JIMBO_ALLOW_FARMING" => {
                    set_bool(key, value, &mut self.allow_farming, &mut warnings)
                }
                "JIMBO_FARM_RISK" => set(key, value, &mut self.farm_risk, &mut warnings),
                "JIMBO_FARM_MIN_GAIN" => set(key, value, &mut self.farm_min_gain, &mut warnings),
                "JIMBO_FARM_MAX_K" => set(key, value, &mut self.farm_max_k, &mut warnings),
                "JIMBO_FARM_WORLDS" => set(key, value, &mut self.farm_worlds, &mut warnings),
                "JIMBO_FARM_FINISHERS" => set(key, value, &mut self.farm_finishers, &mut warnings),
                "JIMBO_MONEY_WEIGHT" => set(key, value, &mut self.money_weight, &mut warnings),
                "JIMBO_ECON_DISCARDS" => {
                    set_bool(key, value, &mut self.econ_discards, &mut warnings)
                }
                "JIMBO_RESERVE_FINISHER" => {
                    set_bool(key, value, &mut self.reserve_finisher, &mut warnings)
                }
                _ => {}
            }
        }
        warnings
    }

    fn sanitize(&mut self) -> Vec<String> {
        let mut warnings = Vec::new();
        if !(0.0..=1.0).contains(&self.risk_epsilon) {
            warnings.push(format!(
                "risk_epsilon {} is outside 0..=1; clamping",
                self.risk_epsilon
            ));
            self.risk_epsilon = self.risk_epsilon.clamp(0.0, 1.0);
        }
        if !(0.0..=1.0).contains(&self.farm_risk) {
            warnings.push(format!(
                "farm_risk {} is outside 0..=1; clamping",
                self.farm_risk
            ));
            self.farm_risk = self.farm_risk.clamp(0.0, 1.0);
        }
        if self.farm_min_gain < 0.0 {
            warnings.push("farm_min_gain is negative; clamping to 0".to_string());
            self.farm_min_gain = 0.0;
        }
        if self.farm_max_k == 0 {
            warnings.push("farm_max_k is zero; clamping to 1".to_string());
            self.farm_max_k = 1;
        }
        if self.farm_worlds == 0 {
            warnings.push("farm_worlds is zero; clamping to 1".to_string());
            self.farm_worlds = 1;
        }
        if self.farm_finishers == 0 {
            warnings.push("farm_finishers is zero; clamping to 1".to_string());
            self.farm_finishers = 1;
        }
        if self.money_weight < 0.0 {
            warnings.push("money_weight is negative; clamping to 0".to_string());
            self.money_weight = 0.0;
        }
        warnings
    }
}

fn set<T>(key: &str, value: &str, slot: &mut T, warnings: &mut Vec<String>)
where
    T: FromStr,
    T::Err: fmt::Display,
{
    match value.parse() {
        Ok(parsed) => *slot = parsed,
        Err(error) => warnings.push(format!(
            "{key}={value:?} is invalid ({error}); keeping the previous value"
        )),
    }
}

/// Optional values accept an empty string, `none`, or `null` to clear.
fn set_optional<T>(key: &str, value: &str, slot: &mut Option<T>, warnings: &mut Vec<String>)
where
    T: FromStr,
    T::Err: fmt::Display,
{
    if value.is_empty() || value.eq_ignore_ascii_case("none") || value.eq_ignore_ascii_case("null")
    {
        *slot = None;
        return;
    }
    match value.parse::<T>() {
        Ok(parsed) => *slot = Some(parsed),
        Err(error) => warnings.push(format!(
            "{key}={value:?} is invalid ({error}); keeping the previous value"
        )),
    }
}

fn set_bool(key: &str, value: &str, slot: &mut bool, warnings: &mut Vec<String>) {
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => *slot = true,
        "0" | "false" | "no" | "off" => *slot = false,
        _ => warnings.push(format!(
            "{key}={value:?} is invalid; expected true or false"
        )),
    }
}

impl Config {
    pub fn from_yaml(source: &str) -> Result<Self, serde_yaml_ng::Error> {
        serde_yaml_ng::from_str(source)
    }

    /// Load `jimbo.yaml` (or `JIMBO_CONFIG`), apply env overrides, and
    /// sanitize. A missing default file means built-in defaults; a missing
    /// explicitly configured file is an error.
    pub fn load() -> Result<Self, ConfigError> {
        let explicit = env::var(CONFIG_PATH_ENV).ok();
        let path = PathBuf::from(
            explicit
                .clone()
                .unwrap_or_else(|| DEFAULT_CONFIG_PATH.into()),
        );
        let mut config = match fs::read_to_string(&path) {
            Ok(source) => Self::from_yaml(&source).map_err(|source| ConfigError::Parse {
                path: path.display().to_string(),
                source,
            })?,
            Err(error) if error.kind() == io::ErrorKind::NotFound && explicit.is_none() => {
                log::warn!(
                    "config file {} not found; using built-in defaults",
                    path.display()
                );
                Self::default()
            }
            Err(source) => {
                return Err(ConfigError::Read {
                    path: path.display().to_string(),
                    source,
                });
            }
        };

        for warning in config.micro.apply_env_pairs(env::vars()) {
            log::warn!("{warning}");
        }
        for warning in config.micro.sanitize() {
            log::warn!("{warning}");
        }
        Ok(config)
    }
}

#[derive(Debug)]
pub enum ConfigError {
    Read {
        path: String,
        source: io::Error,
    },
    Parse {
        path: String,
        source: serde_yaml_ng::Error,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, source } => {
                write!(formatter, "failed to read config {path}: {source}")
            }
            Self::Parse { path, source } => {
                write!(formatter, "failed to parse config {path}: {source}")
            }
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read { source, .. } => Some(source),
            Self::Parse { source, .. } => Some(source),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_config_parses() {
        let config = Config::from_yaml(include_str!("../jimbo.yaml")).expect("jimbo.yaml parses");
        // The shipped file may tune the code defaults, so only validate it.
        assert!(config.micro.worlds >= 1);
        assert!(config.micro.top_plays >= 1);
        assert!((0.0..=1.0).contains(&config.micro.risk_epsilon));
    }

    #[test]
    fn partial_config_uses_defaults() {
        let config = Config::from_yaml("micro:\n  worlds: 16\n").expect("partial config");
        assert_eq!(config.micro.worlds, 16);
        assert_eq!(config.micro.top_plays, MicroConfig::default().top_plays);
    }

    #[test]
    fn rejects_unknown_fields() {
        assert!(Config::from_yaml("micro:\n  worldz: 4\n").is_err());
        assert!(Config::from_yaml("macro:\n  buy: true\n").is_err());
    }

    #[test]
    fn environment_overrides_values() {
        let mut config = Config::default();
        let warnings = config.micro.apply_env_pairs([
            ("JIMBO_WORLDS", "12"),
            ("JIMBO_EPSILON", "0.25"),
            ("JIMBO_DEPTH", "2"),
            ("JIMBO_BUDGET_MS", "0"),
            ("JIMBO_TOP_PLAYS", "6"),
            ("JIMBO_ORDER_EXACT_LIMIT", "7"),
            ("JIMBO_ORDER_BUDGET_MS", "0"),
            ("JIMBO_WORLD_SEED", "42"),
            ("JIMBO_PARALLEL", "off"),
            ("UNRELATED", "ignored"),
        ]);

        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(config.micro.worlds, 12);
        assert_eq!(config.micro.risk_epsilon, 0.25);
        assert_eq!(config.micro.recursive_depth, 2);
        assert_eq!(config.micro.search_budget(), None);
        assert_eq!(config.micro.top_plays, 6);
        assert_eq!(config.micro.order_exact_limit, 7);
        assert_eq!(config.micro.order_budget(), None);
        assert_eq!(config.micro.world_seed, Some(42));
        assert!(!config.micro.parallel);
    }

    #[test]
    fn invalid_environment_value_warns_and_keeps_value() {
        let mut config = Config::default();
        let before = config.micro.worlds;
        let warnings = config.micro.apply_env_pairs([("JIMBO_WORLDS", "many")]);

        assert_eq!(config.micro.worlds, before);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("JIMBO_WORLDS"));
    }

    #[test]
    fn null_and_zero_budget_mean_unlimited() {
        let mut config = Config::default();
        config.micro.search_budget_ms = Some(0);
        assert_eq!(config.micro.search_budget(), None);

        config.micro.search_budget_ms = None;
        assert_eq!(config.micro.search_budget(), None);

        config.micro.search_budget_ms = Some(250);
        assert_eq!(
            config.micro.search_budget(),
            Some(Duration::from_millis(250))
        );
    }

    #[test]
    fn joint_eval_cap_parses_and_zero_is_unlimited() {
        let config =
            Config::from_yaml("micro:\n  joint_max_evals: 2500\n").expect("joint cap config");
        assert_eq!(config.micro.joint_max_evals(), Some(2500));

        let mut config = MicroConfig::default();
        let warnings = config.apply_env_pairs([
            ("JIMBO_JOINT_MAX_EVALS", "1500"),
            ("JIMBO_JOINT_BUDGET_MS", "0"),
            ("JIMBO_FAST_SCORING", "false"),
        ]);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(config.joint_max_evals(), Some(1500));
        assert_eq!(config.joint_budget(), None);
        assert!(!config.fast_scoring);

        config.joint_max_evals = Some(0);
        assert_eq!(config.joint_max_evals(), None);
    }

    #[test]
    fn economy_settings_parse_from_yaml() {
        let config = Config::from_yaml(
            "micro:\n  allow_farming: false\n  farm_risk: 0.01\n  farm_min_gain: 2.5\n  farm_max_k: 4\n  farm_worlds: 32\n  farm_finishers: 3\n  money_weight: 1.5\n  econ_discards: false\n  reserve_finisher: false\n",
        )
        .expect("economy config");
        assert!(!config.micro.allow_farming);
        assert!((config.micro.farm_risk - 0.01).abs() < 1e-9);
        assert!((config.micro.farm_min_gain - 2.5).abs() < 1e-9);
        assert_eq!(config.micro.farm_max_k, 4);
        assert_eq!(config.micro.farm_worlds, 32);
        assert_eq!(config.micro.farm_finishers, 3);
        assert!((config.micro.money_weight - 1.5).abs() < 1e-9);
        assert!(!config.micro.econ_discards);
        assert!(!config.micro.reserve_finisher);
    }

    #[test]
    fn economy_environment_and_sanitize() {
        let mut config = MicroConfig::default();
        let warnings = config.apply_env_pairs([
            ("JIMBO_ALLOW_FARMING", "false"),
            ("JIMBO_FARM_RISK", "0.05"),
            ("JIMBO_FARM_MIN_GAIN", "2.5"),
            ("JIMBO_FARM_MAX_K", "5"),
            ("JIMBO_FARM_WORLDS", "24"),
            ("JIMBO_FARM_FINISHERS", "4"),
            ("JIMBO_MONEY_WEIGHT", "1.5"),
            ("JIMBO_ECON_DISCARDS", "false"),
            ("JIMBO_RESERVE_FINISHER", "false"),
        ]);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!(!config.allow_farming);
        assert!((config.farm_risk - 0.05).abs() < 1e-9);
        assert!((config.farm_min_gain - 2.5).abs() < 1e-9);
        assert_eq!(config.farm_max_k, 5);
        assert_eq!(config.farm_worlds, 24);
        assert_eq!(config.farm_finishers, 4);
        assert!((config.money_weight - 1.5).abs() < 1e-9);
        assert!(!config.econ_discards);
        assert!(!config.reserve_finisher);

        let mut invalid = MicroConfig {
            farm_risk: 2.0,
            farm_min_gain: -1.0,
            farm_max_k: 0,
            farm_worlds: 0,
            farm_finishers: 0,
            money_weight: -2.0,
            ..MicroConfig::default()
        };
        let warnings = invalid.sanitize();
        assert_eq!(warnings.len(), 6);
        assert_eq!(invalid.farm_risk, 1.0);
        assert_eq!(invalid.farm_min_gain, 0.0);
        assert_eq!(invalid.farm_max_k, 1);
        assert_eq!(invalid.farm_worlds, 1);
        assert_eq!(invalid.farm_finishers, 1);
        assert_eq!(invalid.money_weight, 0.0);
    }

    #[test]
    fn optional_seed_accepts_none() {
        let mut config = MicroConfig {
            world_seed: Some(7),
            ..MicroConfig::default()
        };
        let warnings = config.apply_env_pairs([("JIMBO_WORLD_SEED", "none")]);

        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(config.world_seed, None);
    }
}
