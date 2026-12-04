//! Runtime configuration, loaded from `jimbo.yaml`.
//!
//! Environmental overrides exist for experiments and benchmarking; the file is
//! the source of truth for live play.

use std::{
    env, fmt, fs, io,
    path::{Path, PathBuf},
};

use serde::Deserialize;

pub use jimbo_types::MicroConfig;

pub const CONFIG_PATH_ENV: &str = "JIMBO_CONFIG";
pub const DEFAULT_CONFIG_PATH: &str = "jimbo.yaml";
pub const DEFAULT_DATASET_CONFIG_PATH: &str = "datasets/stage3/bench.yaml";
pub const DEFAULT_BENCH_CONFIG_PATH: &str = "bench.yaml";

/// Resolve the YAML file whose `micro` block configures a simulator run.
///
/// An explicit path always wins. Otherwise prefer the generated dataset
/// config and fall back to the repository's `bench.yaml`.
pub fn resolve_micro_config_path(explicit: Option<&Path>) -> PathBuf {
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    let dataset = Path::new(DEFAULT_DATASET_CONFIG_PATH);
    if dataset.is_file() {
        return dataset.to_path_buf();
    }
    PathBuf::from(DEFAULT_BENCH_CONFIG_PATH)
}

/// Load the `micro` block from a dataset/bench YAML file.
pub fn load_micro_config(path: &Path) -> Result<MicroConfig, String> {
    #[derive(Debug, Default, Deserialize)]
    struct DatasetConfig {
        #[serde(default)]
        micro: Option<MicroConfig>,
    }

    let source = fs::read_to_string(path)
        .map_err(|error| format!("read config {}: {error}", path.display()))?;
    let config: DatasetConfig = serde_yaml_ng::from_str(&source)
        .map_err(|error| format!("parse config {}: {error}", path.display()))?;
    Ok(config.micro.unwrap_or_default())
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub micro: MicroConfig,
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
mod tests;
