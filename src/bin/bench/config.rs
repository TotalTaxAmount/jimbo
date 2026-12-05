//! Bench configuration types and Micro profile selection.

use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

use balatro_types::{DeckVariant, Stake};
use jimbo::{
    balatrobot::{DEFAULT_HOST, DEFAULT_PORT},
    config::{Config as JimboConfig, MicroConfig},
    engine::{macros::fast_micro_config, run::validate_run_setup},
};
use serde::Deserialize;

use crate::cli::Cli;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum BenchMode {
    States,
    Blind,
    Run,
}

impl BenchMode {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::States => "states",
            Self::Blind => "blind",
            Self::Run => "run",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct BenchConfig {
    pub(super) seed: Option<u64>,
    pub(super) cases: usize,
    pub(super) mode: BenchMode,
    pub(super) deck: DeckVariant,
    pub(super) stake: Stake,
    pub(super) ante_cap: usize,
    pub(super) ante_min: usize,
    pub(super) ante_max: usize,
    pub(super) jokers_min: usize,
    pub(super) jokers_max: usize,
    pub(super) allow_duplicates: bool,
    pub(super) hand_min: usize,
    pub(super) hand_max: usize,
    pub(super) deck_min: usize,
    pub(super) deck_max: usize,
    pub(super) discard_min: usize,
    pub(super) discard_max: usize,
    pub(super) deep: bool,
    pub(super) quick: bool,
    pub(super) determinism_every: usize,
    pub(super) progress_every: usize,
    pub(super) failures: PathBuf,
    pub(super) micro: MicroConfig,
    pub(super) live: LiveConfig,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct LiveConfig {
    pub(super) host: String,
    pub(super) port: u16,
    pub(super) temp_save: String,
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            temp_save: "C:/users/steamuser/AppData/Roaming/Balatro/jimbo_bench_replay.jkr"
                .to_string(),
        }
    }
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            seed: None,
            cases: 1000,
            mode: BenchMode::States,
            deck: DeckVariant::Red,
            stake: Stake::White,
            ante_cap: 8,
            ante_min: 1,
            ante_max: 12,
            jokers_min: 0,
            jokers_max: 8,
            allow_duplicates: true,
            hand_min: 5,
            hand_max: 10,
            deck_min: 10,
            deck_max: 30,
            discard_min: 0,
            discard_max: 10,
            deep: false,
            quick: false,
            determinism_every: 10,
            progress_every: 0,
            failures: PathBuf::from("target/bench_failures"),
            micro: MicroConfig {
                worlds: 8,
                recursive_depth: 1,
                search_budget_ms: None,
                joint_budget_ms: None,
                order_budget_ms: None,
                ..MicroConfig::default()
            },
            live: LiveConfig::default(),
        }
    }
}

impl BenchConfig {
    pub(super) fn load(path: &Path) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let source = fs::read_to_string(path)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        let config: Self = serde_yaml_ng::from_str(&source)
            .map_err(|error| format!("parse {}: {error}", path.display()))?;
        config.validate().map_err(boxed)?;
        Ok(config)
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        validate_run_setup(self.deck, self.stake)?;
        if self.ante_cap == 0 || self.ante_cap > u32::MAX as usize {
            return Err(format!(
                "ante_cap must be within 1..={} (got {})",
                u32::MAX,
                self.ante_cap
            ));
        }
        if self.ante_min == 0 || self.ante_max > u32::MAX as usize || self.ante_min > self.ante_max
        {
            return Err(format!(
                "ante range must be within 1..={} (got {}..={})",
                u32::MAX,
                self.ante_min,
                self.ante_max
            ));
        }
        if self.jokers_min > self.jokers_max || self.jokers_max > 10 {
            return Err(format!(
                "joker range must satisfy {} <= {} <= 10",
                self.jokers_min, self.jokers_max
            ));
        }
        if self.hand_min == 0 || self.hand_min > self.hand_max || self.hand_max > 12 {
            return Err(format!(
                "hand range must be within 1..=12 (got {}..={})",
                self.hand_min, self.hand_max
            ));
        }
        if self.deck_min > self.deck_max {
            return Err("deck_min must be <= deck_max".to_string());
        }
        if self.discard_min > self.discard_max {
            return Err("discard_min must be <= discard_max".to_string());
        }
        Ok(())
    }

    fn apply_quick(&mut self) {
        self.micro.worlds = self.micro.worlds.min(8);
        self.micro.recursive_depth = self.micro.recursive_depth.min(1);
        self.micro.search_budget_ms = Some(100);
        self.micro.joint_budget_ms = Some(100);
        self.micro.order_budget_ms = Some(50);
    }
}

/// Apply the CLI's Micro-profile flags to a loaded config.
///
/// `--quick` keeps its wall-clock budgets. `--micro-fast` replaces the whole
/// planner profile with [`fast_micro_config`] and clears `quick`, so a config
/// file that enabled `quick` cannot leave non-deterministic budgets on.
pub(super) fn apply_micro_flags(cli: &Cli, config: &mut BenchConfig) -> Result<(), String> {
    if cli.quick {
        config.quick = true;
    }
    if cli.deep {
        config.deep = true;
    }
    if cli.quick && cli.micro_fast {
        return Err("--micro-fast and --quick are mutually exclusive".to_string());
    }
    if config.quick && config.deep {
        return Err("--quick and --deep are mutually exclusive".to_string());
    }
    if cli.micro_fast && config.deep {
        return Err("--micro-fast and --deep are mutually exclusive".to_string());
    }
    if cli.micro_fast {
        config.micro = fast_micro_config();
        config.quick = false;
    } else if config.quick {
        config.apply_quick();
    }
    Ok(())
}

pub(super) fn boxed(message: impl Into<String>) -> Box<dyn Error + Send + Sync> {
    Box::new(std::io::Error::other(message.into()))
}

pub(super) fn micro_config(config: &BenchConfig) -> Result<MicroConfig, String> {
    if config.deep {
        JimboConfig::load()
            .map(|loaded| loaded.micro)
            .map_err(|error| format!("load jimbo.yaml for --deep: {error}"))
    } else {
        Ok(config.micro.clone())
    }
}

/// Mismatch replays must use the same tuning the live engine used. `--quick`
/// is the explicit opt-out for fast debugging.
pub(super) fn live_micro_config(config: &BenchConfig) -> Result<MicroConfig, String> {
    if config.quick {
        Ok(config.micro.clone())
    } else {
        JimboConfig::load()
            .map(|loaded| loaded.micro)
            .map_err(|error| format!("load jimbo.yaml for mismatch replay: {error}"))
    }
}

pub(super) fn budgets_unlimited(config: &MicroConfig) -> bool {
    config.search_budget().is_none()
        && config.joint_budget().is_none()
        && config.order_budget().is_none()
}
