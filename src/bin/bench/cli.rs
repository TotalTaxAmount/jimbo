//! Command-line parsing for the bench binary.

use std::path::PathBuf;

use balatro_types::{DeckVariant, Stake};
use jimbo::engine::run::{parse_deck_variant, parse_stake};

use crate::config::{BenchConfig, BenchMode};

const BENCH_CONFIG_ENV: &str = "JIMBO_BENCH_CONFIG";
const DEFAULT_BENCH_CONFIG: &str = "bench.yaml";

#[derive(Debug, Default)]
pub(super) struct Cli {
    pub(super) config_path: PathBuf,
    pub(super) seed: Option<u64>,
    pub(super) run_seed: Option<u64>,
    pub(super) cases: Option<usize>,
    pub(super) mode: Option<BenchMode>,
    pub(super) deck: Option<DeckVariant>,
    pub(super) stake: Option<Stake>,
    pub(super) ante_cap: Option<usize>,
    pub(super) live: bool,
    pub(super) quick: bool,
    pub(super) micro_fast: bool,
    pub(super) deep: bool,
    pub(super) replay: Option<PathBuf>,
    pub(super) replay_mismatch: Option<Option<PathBuf>>,
    pub(super) log_transitions: Option<PathBuf>,
    pub(super) progress_every: Option<usize>,
    pub(super) save_decision_fixture: Option<PathBuf>,
    pub(super) save_decision_step: Option<usize>,
    pub(super) save_decision_run: Option<String>,
    pub(super) explore: Option<f64>,
    pub(super) search_rollouts: Option<usize>,
    pub(super) search_extra_rollouts: Option<usize>,
    pub(super) search_keep_fraction: Option<f64>,
    pub(super) no_search_halving: bool,
    pub(super) search_fixture: Option<PathBuf>,
    pub(super) search_fast: bool,
    pub(super) search_serial: bool,
    pub(super) search_shadow: bool,
    pub(super) search_hard_only: bool,
    pub(super) search_max_actions: Option<usize>,
    pub(super) fixture: Option<PathBuf>,
    pub(super) save_fixture: Option<PathBuf>,
    pub(super) save_fixture_ante: Option<usize>,
    pub(super) seed_suite: bool,
}

const USAGE: &str = "\
bench [options]

  --config <path>              bench config (default: bench.yaml)
  --seed <n>                   campaign seed (decimal or 0x hex)
  --run-seed <n>               with --mode run: play exactly one run from
                               new_run(n, --ante-cap), using the normal
                               heuristic/search/exploration options and
                               writing transitions with --log-transitions;
                               --seed does not affect the run (decimal or
                               0x hex)
  --cases <n>                  number of generated sim cases; --run-seed
                               overrides a config-file case count and rejects
                               an explicit --cases other than 1
  --mode states|blind|run      sim mode (default: states); run plays full
                               runs from ante 1 through --ante-cap
  --deck <name>                starting deck for generated cases and exact
                               runs (default: Red); accepts Red, Red Deck, or
                               b_red, case-insensitively
  --stake <name>               stake for generated cases and exact runs
                               (default: White); accepts White or White Stake,
                               case-insensitively
  --ante-cap <n>               highest ante a full run plays (default: 8);
                               beating that ante's Boss Blind wins
  --quick                      cap search budgets for a faster campaign
                               (wall-clock, so not reproducible)
  --micro-fast                 use the fixed two-world deterministic Micro
                               profile (no lookahead, no wall-clock budgets)
                               for the planner; intended for reproducible
                               --mode run data generation (mutually exclusive
                               with --quick)
  --deep                       use jimbo.yaml's live micro budgets
  --replay <file>              rerun a saved target/bench_failures case
  --replay-mismatch [file]     replay a live shadow mismatch capture
  --log-transitions <path>     with --mode run: append macro/observation/
                               legal-action transition records as JSONL
  --progress-every <n>         with --mode run: print one progress line every
                               n steps (seed/run, records, ante, stage,
                               money, Q states/actions/trials, elapsed)
  --save-decision-fixture <path>
                               with --mode run: write a full-state fixture
                               before the action at --save-decision-step
  --save-decision-step <n>     transition step to capture (1-based)
  --save-decision-run <id>     only capture this run id (requires
                               --log-transitions; campaign ids look like 7-43)
  --explore <epsilon>          with --mode run: sample a uniformly random
                               legal macro action with this probability
                               (default: 0.0, policy only)
  --search-rollouts <n>        with --mode run or --search-fixture: stage-1
                               Monte Carlo rollouts for every legal macro action
                               instead of the baseline heuristic
                               (default: off for runs, 2 for fixtures)
  --search-extra-rollouts <n>  stage-2 rollouts added for the actions promoted
                               after stage 1 (default: 2; 0 skips stage 2)
  --search-keep-fraction <f>   fraction of stage-1 actions promoted to stage 2
                               (default: 0.5, rounded up, at least one)
  --no-search-halving          give every action --search-rollouts trials and
                               skip stage 2; choose among all actions
  --search-fixture <path>      evaluate one fixture state with macro search and
                               print the chosen action plus per-action stats;
                               no full run is played
  --search-fast                use the cheap search-only Micro profile for
                               rollouts (two belief worlds, no lookahead)
  --search-serial              evaluate search trials sequentially instead of
                               with Rayon (useful for timing comparisons)
  --search-shadow              log search stats but execute the baseline
                               policy action (counterfactual Q labels without
                               letting noisy search steer the run)
  --search-hard-only           search only strategic decisions: blind
                               select/skip, shop exit, Joker/consumable
                               inventory changes, and reroll
  --search-actions <n>         maximum macro actions evaluated per search state
                               (default: 8)
  --fixture <path>             with --mode run: start from a saved-run JSON
                               fixture instead of ante 1 (runs once)
  --save-fixture <path>        with --mode run: write a playable blind state as
                               a fixture on a win
  --save-fixture-ante <n>      with --save-fixture: snapshot the first blind at
                               ante n even if the run later loses (default: the
                               ante cap, saving the winning blind)
  --seed-suite                 run the fixed seed suite and print per-seed
                               plus aggregate metrics
  --live                       with --replay/--replay-mismatch: restore the
                               decision in the live game and play it back
  --help                       show this help
";

pub(super) fn parse_cli() -> Result<Cli, String> {
    parse_cli_from(std::env::args().skip(1))
}

pub(super) fn parse_cli_from<I>(args: I) -> Result<Cli, String>
where
    I: IntoIterator<Item = String>,
{
    let mut cli = Cli {
        config_path: std::env::var_os(BENCH_CONFIG_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_BENCH_CONFIG)),
        ..Cli::default()
    };
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => {
                cli.config_path = PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--config needs a value".to_string())?,
                );
            }
            "--seed" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--seed needs a value".to_string())?;
                cli.seed = Some(parse_u64(&value)?);
            }
            "--run-seed" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--run-seed needs a value".to_string())?;
                cli.run_seed = Some(parse_u64(&value)?);
            }
            "--cases" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--cases needs a value".to_string())?;
                cli.cases = Some(
                    value
                        .parse()
                        .map_err(|_| format!("--cases must be a number, got {value}"))?,
                );
            }
            "--mode" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--mode needs a value".to_string())?;
                cli.mode = Some(match value.as_str() {
                    "states" => BenchMode::States,
                    "blind" => BenchMode::Blind,
                    "run" => BenchMode::Run,
                    other => {
                        return Err(format!(
                            "unknown mode {other}; expected states, blind, or run"
                        ));
                    }
                });
            }
            "--ante-cap" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--ante-cap needs a value".to_string())?;
                cli.ante_cap = Some(
                    value
                        .parse()
                        .map_err(|_| format!("--ante-cap must be a number, got {value}"))?,
                );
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
            "--log-transitions" => {
                cli.log_transitions =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        "--log-transitions needs a file".to_string()
                    })?));
            }
            "--progress-every" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--progress-every needs a value".to_string())?;
                let every: usize = value
                    .parse()
                    .map_err(|_| format!("--progress-every must be a number, got {value}"))?;
                if every == 0 {
                    return Err("--progress-every must be at least 1".to_string());
                }
                cli.progress_every = Some(every);
            }
            "--save-decision-fixture" => {
                cli.save_decision_fixture =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        "--save-decision-fixture needs a file".to_string()
                    })?));
            }
            "--save-decision-step" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--save-decision-step needs a value".to_string())?;
                let step: usize = value
                    .parse()
                    .map_err(|_| format!("--save-decision-step must be a number, got {value}"))?;
                if step == 0 {
                    return Err("--save-decision-step must be at least 1".to_string());
                }
                cli.save_decision_step = Some(step);
            }
            "--save-decision-run" => {
                cli.save_decision_run = Some(
                    args.next()
                        .ok_or_else(|| "--save-decision-run needs a run id".to_string())?,
                );
            }
            "--explore" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--explore needs a value".to_string())?;
                let epsilon: f64 = value
                    .parse()
                    .map_err(|_| format!("--explore must be a number, got {value}"))?;
                if !epsilon.is_finite() || !(0.0..=1.0).contains(&epsilon) {
                    return Err(format!("--explore must be within 0.0..=1.0, got {epsilon}"));
                }
                cli.explore = Some(epsilon);
            }
            "--search-rollouts" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--search-rollouts needs a value".to_string())?;
                let rollouts: usize = value
                    .parse()
                    .map_err(|_| format!("--search-rollouts must be a number, got {value}"))?;
                if rollouts == 0 {
                    return Err("--search-rollouts must be at least 1".to_string());
                }
                cli.search_rollouts = Some(rollouts);
            }
            "--search-extra-rollouts" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--search-extra-rollouts needs a value".to_string())?;
                let rollouts: usize = value.parse().map_err(|_| {
                    format!("--search-extra-rollouts must be a number, got {value}")
                })?;
                cli.search_extra_rollouts = Some(rollouts);
            }
            "--search-keep-fraction" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--search-keep-fraction needs a value".to_string())?;
                let fraction: f64 = value
                    .parse()
                    .map_err(|_| format!("--search-keep-fraction must be a number, got {value}"))?;
                if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
                    return Err(format!(
                        "--search-keep-fraction must be within 0.0..=1.0, got {fraction}"
                    ));
                }
                cli.search_keep_fraction = Some(fraction);
            }
            "--no-search-halving" => cli.no_search_halving = true,
            "--search-fixture" => {
                cli.search_fixture =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        "--search-fixture needs a file".to_string()
                    })?));
            }
            "--search-fast" => cli.search_fast = true,
            "--search-serial" => cli.search_serial = true,
            "--search-shadow" => cli.search_shadow = true,
            "--search-hard-only" => cli.search_hard_only = true,
            "--search-actions" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--search-actions needs a value".to_string())?;
                let actions: usize = value
                    .parse()
                    .map_err(|_| format!("--search-actions must be a number, got {value}"))?;
                if actions == 0 {
                    return Err("--search-actions must be at least 1".to_string());
                }
                cli.search_max_actions = Some(actions);
            }
            "--live" => cli.live = true,
            "--quick" => cli.quick = true,
            "--micro-fast" => cli.micro_fast = true,
            "--deep" => cli.deep = true,
            "--seed-suite" => cli.seed_suite = true,
            "--fixture" => {
                cli.fixture = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--fixture needs a file".to_string())?,
                ));
            }
            "--save-fixture" => {
                cli.save_fixture = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--save-fixture needs a file".to_string())?,
                ));
            }
            "--save-fixture-ante" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--save-fixture-ante needs a value".to_string())?;
                cli.save_fixture_ante =
                    Some(value.parse().map_err(|_| {
                        format!("--save-fixture-ante must be a number, got {value}")
                    })?);
            }
            "--replay" => {
                cli.replay = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--replay needs a file".to_string())?,
                ));
            }
            "--replay-mismatch" => {
                let next = args.next();
                let path = match next {
                    Some(value) if !value.starts_with("--") => Some(PathBuf::from(value)),
                    Some(value) => {
                        // Put a flag back by handling it on the next loop pass.
                        // Simple state: only allow the flag at the end or with
                        // an explicit path.
                        return Err(format!(
                            "--replay-mismatch got unexpected flag {value}; pass the path explicitly"
                        ));
                    }
                    None => None,
                };
                cli.replay_mismatch = Some(path);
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

fn parse_u64(value: &str) -> Result<u64, String> {
    let trimmed = value.trim();
    if let Some(hex) = trimmed.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex seed {value}"))
    } else {
        trimmed.parse().map_err(|_| format!("invalid seed {value}"))
    }
}

/// Validate `--run-seed` against the effective mode, cases, and fixture, and
/// pin the invocation to a single exact run.
///
/// A config file's campaign-sized `cases` value is overridden because one
/// exact run has no campaign cases. An explicit `--cases` other than 1 is a
/// user error instead, so a mistyped campaign size cannot silently collapse.
pub(super) fn apply_run_seed_options(
    cli: &Cli,
    config: &mut BenchConfig,
    has_fixture: bool,
) -> Result<(), String> {
    if cli.run_seed.is_none() {
        return Ok(());
    }
    if config.mode != BenchMode::Run {
        return Err("--run-seed requires --mode run".to_string());
    }
    if has_fixture {
        return Err(
            "--run-seed cannot be combined with --fixture; fixtures have their own seed"
                .to_string(),
        );
    }
    if cli.seed_suite {
        return Err("--run-seed cannot be combined with --seed-suite".to_string());
    }
    if cli.search_fixture.is_some() {
        return Err("--run-seed cannot be combined with --search-fixture".to_string());
    }
    if cli.replay.is_some() || cli.replay_mismatch.is_some() {
        return Err("--run-seed cannot be combined with --replay or --replay-mismatch".to_string());
    }
    if let Some(cases) = cli.cases
        && cases != 1
    {
        return Err(format!(
            "--run-seed plays exactly one run; --cases must be 1 (got {cases})"
        ));
    }
    config.cases = 1;
    Ok(())
}
