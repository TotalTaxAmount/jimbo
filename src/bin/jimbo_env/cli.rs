//! Command-line parsing and YAML config loading for `jimbo-env`.

use std::{
    fs,
    path::{Path, PathBuf},
};

use balatro_types::{DeckVariant, Stake};
use jimbo::{
    config::MicroConfig,
    engine::run::{parse_deck_variant, parse_stake},
};
use serde::Deserialize;

const DEFAULT_DATASET_CONFIG: &str = "datasets/stage3/bench.yaml";
const DEFAULT_BENCH_CONFIG: &str = "bench.yaml";
pub(crate) const DEFAULT_ANTE_CAP: usize = 8;

const USAGE: &str = "\
jimbo-env [options]

  --seed <n>                 run seed (decimal or 0x hex); required unless
                             --fixture is given
  --ante-cap <n>             highest ante the run plays (default: 8); the
                             fixture cap wins when --fixture is given
  --deck <name>              starting deck for a new run (default: Red);
                             accepts Red, Red Deck, or b_red,
                             case-insensitively; ignored with --fixture
  --stake <name>             stake for a new run (default: White); accepts
                             White or White Stake, case-insensitively;
                             ignored with --fixture
  --config <path>            YAML file whose `micro` block configures the
                             planner (default: datasets/stage3/bench.yaml,
                             then bench.yaml)
  --policy heuristic|external
                             decision policy (default: heuristic)
  --max-steps <n>            harness step cap; reaching it ends the run with
                             end_reason \"step_cap\" (default: RunConfig::new)
  --fixture <path>           start from a saved RunFixture instead of ante 1
  --help                     show this help
";

/// How non-blind macro decisions are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Policy {
    Heuristic,
    External,
}

impl Policy {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Heuristic => "heuristic",
            Self::External => "external",
        }
    }
}

/// Parsed command line.
#[derive(Debug, Default)]
pub(crate) struct Cli {
    pub(crate) seed: Option<u64>,
    pub(crate) ante_cap: Option<usize>,
    pub(crate) deck: Option<DeckVariant>,
    pub(crate) stake: Option<Stake>,
    pub(crate) config: Option<PathBuf>,
    pub(crate) policy: Option<Policy>,
    pub(crate) max_steps: Option<usize>,
    pub(crate) fixture: Option<PathBuf>,
}

/// The YAML surface we consume. Unknown top-level keys are ignored, while the
/// `micro` block is parsed by `MicroConfig`'s own (strict) serde rules.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct DatasetConfig {
    #[serde(default)]
    pub(crate) micro: Option<MicroConfig>,
}

// ---------------------------------------------------------------------------
// CLI and configuration
// ---------------------------------------------------------------------------

pub(crate) fn parse_cli() -> Result<Cli, String> {
    parse_cli_from(std::env::args().skip(1))
}

pub(crate) fn parse_cli_from<I>(args: I) -> Result<Cli, String>
where
    I: IntoIterator<Item = String>,
{
    let mut cli = Cli::default();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--seed needs a value".to_string())?;
                cli.seed = Some(parse_u64(&value)?);
            }
            "--ante-cap" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--ante-cap needs a value".to_string())?;
                cli.ante_cap = Some(parse_number("--ante-cap", &value)?);
            }
            "--deck" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--deck needs a value".to_string())?;
                cli.deck =
                    Some(parse_deck_variant(&value).map_err(|error| format!("--deck: {error}"))?);
            }
            "--stake" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--stake needs a value".to_string())?;
                cli.stake = Some(parse_stake(&value).map_err(|error| format!("--stake: {error}"))?);
            }
            "--config" => {
                cli.config = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--config needs a path".to_string())?,
                ));
            }
            "--policy" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--policy needs a value".to_string())?;
                cli.policy = Some(match value.as_str() {
                    "heuristic" => Policy::Heuristic,
                    "external" => Policy::External,
                    other => {
                        return Err(format!(
                            "unknown policy {other:?}; expected heuristic or external"
                        ));
                    }
                });
            }
            "--max-steps" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--max-steps needs a value".to_string())?;
                cli.max_steps = Some(parse_number("--max-steps", &value)?);
            }
            "--fixture" => {
                cli.fixture = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--fixture needs a path".to_string())?,
                ));
            }
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n\n{USAGE}")),
        }
    }
    Ok(cli)
}

pub(crate) fn parse_u64(value: &str) -> Result<u64, String> {
    let trimmed = value.trim();
    let parsed = match trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => trimmed.parse(),
    };
    parsed.map_err(|_| format!("--seed must be a number, got {value:?}"))
}

fn parse_number(name: &str, value: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("{name} must be a non-negative number, got {value:?}"))
}

pub(crate) fn resolve_config_path(cli: &Cli) -> Result<PathBuf, String> {
    if let Some(path) = &cli.config {
        return Ok(path.clone());
    }
    let dataset = Path::new(DEFAULT_DATASET_CONFIG);
    if dataset.is_file() {
        return Ok(dataset.to_path_buf());
    }
    Ok(PathBuf::from(DEFAULT_BENCH_CONFIG))
}

pub(crate) fn load_micro_config(path: &Path) -> Result<MicroConfig, String> {
    let source = fs::read_to_string(path)
        .map_err(|error| format!("read config {}: {error}", path.display()))?;
    let config: DatasetConfig = serde_yaml_ng::from_str(&source)
        .map_err(|error| format!("parse config {}: {error}", path.display()))?;
    Ok(config.micro.unwrap_or_default())
}
