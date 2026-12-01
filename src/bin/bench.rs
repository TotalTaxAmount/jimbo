//! Seeded fuzzing bench for the micro planner.
//!
//! Generates reproducible random Balatro states, asks `Micro` for a plan,
//! validates the plan and its application against the simulator, and writes a
//! replayable artifact on failure.
//!
//! Modes:
//! - `states` (default): one decision per generated state.
//! - `blind`: play a whole blind from a generated state.
//! - `run`: play full simulated runs from ante 1 through `--ante-cap`,
//!   with a minimal Joker-buying shop policy, and report wins, final ante,
//!   money, time, and macro action counts.
//!
//! Extras:
//! - `--replay <file>`: rerun a saved failure.
//! - `--replay-mismatch [file]`: replay a live shadow mismatch captured in
//!   `target/fidelity_mismatch_latest.json`.
//! - `--live` with either replay flag: restore the decision into the running
//!   Balatro game and play it back visibly.
//!
//! A campaign is reproducible from `bench.yaml` plus `--seed`.

use std::{
    any::Any,
    collections::HashSet,
    error::Error,
    ffi::OsStr,
    fs,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use balatro_rs::{
    available::Available,
    card::{Card, Edition, Enhancement, Seal, Suit, Value, card_display},
    config::Config as GameConfig,
    deck::Deck,
    game::{Game, ScoreEvaluation},
    joker::{JokerEffects, JokerState, Jokers, SelectorValue, Stickers},
    rank::HandRank,
    stage::{Blind, Stage},
};
use balatro_types::{Ante, BossBlind};
use jimbo::{
    balatrobot::{BalatroBot, DEFAULT_HOST, DEFAULT_PORT, model::parse_gamestate},
    config::{Config as JimboConfig, MicroConfig},
    engine::{
        Macro,
        fixture::RunFixture,
        macros::{
            Exploration, MacroSearch, MicroConfigSummary, MicroOutcome, MicroSummary, SearchConfig,
            SearchDecision, SuccessiveHalvingConfig, TransitionLogger, fast_micro_config,
            legal_macro_actions,
        },
        micro::{Action as MicroAction, BlindIntent, Micro, Plan},
        run::{
            MacroCounts, RunConfig, RunEnd, RunError, RunLogging, apply_micro_plan, new_run,
            play_run_logged, play_run_searched,
        },
        score_delta_in_range, score_delta_matches,
    },
};
use log::LevelFilter;
use rand::{
    RngExt, SeedableRng,
    rngs::StdRng,
    seq::{IndexedRandom, SliceRandom},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value as JsonValue, json};
use strum::IntoEnumIterator;

const BENCH_CONFIG_ENV: &str = "JIMBO_BENCH_CONFIG";
const DEFAULT_BENCH_CONFIG: &str = "bench.yaml";
const DEFAULT_MISMATCH_PATH: &str = "target/fidelity_mismatch_latest.json";
const MAX_BLIND_STEPS: usize = 200;

/// Fixed campaign seeds used by `--seed-suite`.
///
/// Documented in `docs/dataset-manifest-2.4c1.md`. Keep this list stable:
/// changing it invalidates comparisons between suite runs.
const SEED_SUITE: [u64; 8] = [
    0x5EED,
    0xC0FFEE,
    0xBADF00D,
    0xFEEDFACE,
    0xDEADBEEF,
    0x1234_5678,
    0x0BAD_CAFE,
    0x5EED_2024,
];

const SUITS: [Suit; 4] = [Suit::Spade, Suit::Club, Suit::Heart, Suit::Diamond];
const VALUES: [Value; 13] = [
    Value::Two,
    Value::Three,
    Value::Four,
    Value::Five,
    Value::Six,
    Value::Seven,
    Value::Eight,
    Value::Nine,
    Value::Ten,
    Value::Jack,
    Value::Queen,
    Value::King,
    Value::Ace,
];

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum BenchMode {
    States,
    Blind,
    Run,
}

impl BenchMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::States => "states",
            Self::Blind => "blind",
            Self::Run => "run",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct BenchConfig {
    seed: Option<u64>,
    cases: usize,
    mode: BenchMode,
    ante_cap: usize,
    ante_min: usize,
    ante_max: usize,
    jokers_min: usize,
    jokers_max: usize,
    allow_duplicates: bool,
    hand_min: usize,
    hand_max: usize,
    deck_min: usize,
    deck_max: usize,
    discard_min: usize,
    discard_max: usize,
    deep: bool,
    quick: bool,
    determinism_every: usize,
    failures: PathBuf,
    micro: MicroConfig,
    live: LiveConfig,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct LiveConfig {
    host: String,
    port: u16,
    temp_save: String,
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
    fn load(path: &Path) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let source = fs::read_to_string(path)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        let config: Self = serde_yaml_ng::from_str(&source)
            .map_err(|error| format!("parse {}: {error}", path.display()))?;
        config.validate().map_err(boxed)?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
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
fn apply_micro_flags(cli: &Cli, config: &mut BenchConfig) -> Result<(), String> {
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

fn boxed(message: impl Into<String>) -> Box<dyn Error + Send + Sync> {
    Box::new(std::io::Error::other(message.into()))
}

fn micro_config(config: &BenchConfig) -> Result<MicroConfig, String> {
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
fn live_micro_config(config: &BenchConfig) -> Result<MicroConfig, String> {
    if config.quick {
        Ok(config.micro.clone())
    } else {
        JimboConfig::load()
            .map(|loaded| loaded.micro)
            .map_err(|error| format!("load jimbo.yaml for mismatch replay: {error}"))
    }
}

fn budgets_unlimited(config: &MicroConfig) -> bool {
    config.search_budget().is_none()
        && config.joint_budget().is_none()
        && config.order_budget().is_none()
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct Cli {
    config_path: PathBuf,
    seed: Option<u64>,
    run_seed: Option<u64>,
    cases: Option<usize>,
    mode: Option<BenchMode>,
    ante_cap: Option<usize>,
    live: bool,
    quick: bool,
    micro_fast: bool,
    deep: bool,
    replay: Option<PathBuf>,
    replay_mismatch: Option<Option<PathBuf>>,
    log_transitions: Option<PathBuf>,
    explore: Option<f64>,
    search_rollouts: Option<usize>,
    search_extra_rollouts: Option<usize>,
    search_keep_fraction: Option<f64>,
    no_search_halving: bool,
    search_fixture: Option<PathBuf>,
    search_fast: bool,
    search_serial: bool,
    search_max_actions: Option<usize>,
    fixture: Option<PathBuf>,
    save_fixture: Option<PathBuf>,
    save_fixture_ante: Option<usize>,
    seed_suite: bool,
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

fn parse_cli() -> Result<Cli, String> {
    parse_cli_from(std::env::args().skip(1))
}

fn parse_cli_from<I>(args: I) -> Result<Cli, String>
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
            "--log-transitions" => {
                cli.log_transitions =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        "--log-transitions needs a file".to_string()
                    })?));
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
fn apply_run_seed_options(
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

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CaseMeta {
    index: usize,
    seed: u64,
    case_seed: u64,
    virtual_ante: usize,
    blind: Blind,
    boss: BossBlind,
    target: f64,
    round: usize,
}

struct GeneratedCase {
    meta: CaseMeta,
    game: Game,
}

struct RestoreSpec {
    ante: usize,
    round: usize,
    blind: Blind,
    boss: BossBlind,
    target: f64,
    score: f64,
    money: usize,
    plays: usize,
    discards: usize,
    skips: usize,
    joker_slots: usize,
    hand_size: usize,
    jokers: Vec<RestoreJoker>,
    cards: Vec<RestoreCard>,
    deck: Vec<RestoreCard>,
    discard: Vec<RestoreCard>,
    only_hand: Option<String>,
    blind_hands: Vec<String>,
    hands_played: usize,
    hand_levels: JsonValue,
}

struct RestoreJoker {
    key: &'static str,
    edition: Edition,
    eternal: bool,
    perishable: bool,
    rental: bool,
    ability: Option<JsonValue>,
}

struct RestoreCard {
    id: usize,
    key: String,
    enhancement: Option<Enhancement>,
    edition: Edition,
    seal: Option<Seal>,
    perma_bonus: i32,
    debuff: bool,
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut mixed = value;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

fn case_seed(campaign_seed: u64, index: usize) -> u64 {
    splitmix64(campaign_seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

fn generate_case(
    config: &BenchConfig,
    campaign_seed: u64,
    index: usize,
) -> Result<GeneratedCase, String> {
    let seed = case_seed(campaign_seed, index);
    let mut rng = StdRng::seed_from_u64(seed);

    let virtual_ante = rng.random_range(config.ante_min..=config.ante_max);
    let blind = *[Blind::Small, Blind::Big, Blind::Boss]
        .choose(&mut rng)
        .expect("blind choices are non-empty");
    let boss = choose_boss(&mut rng, virtual_ante);
    let target = target_for(virtual_ante, blind, boss);
    let round = rng.random_range(1..=36usize);

    let ante_enum = Ante::new(u32::try_from(virtual_ante).unwrap_or(u32::MAX));
    let ante_end = if virtual_ante > 8 {
        Ante::new(u32::MAX)
    } else {
        Ante::Eight
    };

    let mut game_config = GameConfig::new();
    game_config.seed = Some(seed);
    game_config.seed_str = None;
    game_config.ante_start = virtual_ante;
    game_config.ante_end = ante_end.as_usize();
    game_config.round_start = round;
    let mut game = Game::new(game_config);

    game.ante_start = ante_enum;
    game.ante_current = ante_enum;
    game.ante_end = ante_end;
    game.round = round;
    game.blind = Some(blind);
    game.current_boss = Some(boss);
    game.stage = Stage::Blind(blind);
    game.required_score_override = Some(target);

    let score = if rng.random_bool(0.2) {
        (target - 1.0 - rng.random_range(0.0..=target / 3.0)).max(0.0)
    } else {
        rng.random_range(0.0..target)
    };
    game.score = score;
    game.money = if rng.random_bool(0.25) {
        rng.random_range(0..=4usize)
    } else {
        rng.random_range(0..=60usize)
    };
    game.debt = 0;
    game.skips = rng.random_range(0..=6usize);
    game.prob_mult = 1;

    let jokers = generate_jokers(&mut rng, config, virtual_ante);
    let joker_count = jokers.len();
    game.jokers = jokers;
    // Generated states start mid-hand; let the boss pick its disabled Joker
    // before the base hand/play/discard sizes are derived.
    game.reroll_boss_hand_debuff();

    // Generate a hand of the requested size, back-solving the base hand size
    // from the jokers' hand-size modifiers so the initial state is coherent.
    let desired_hand = rng.random_range(config.hand_min..=config.hand_max);
    let hand_delta = game.joker_hand_delta();
    let base_hand =
        (desired_hand as isize - hand_delta).clamp(1, game.config.available_max as isize) as usize;
    game.config.available = base_hand;
    game.config.available_max = 24usize.max(base_hand + 16);
    game.config.joker_slots = joker_count.max(5).min(game.config.joker_slots_max);
    let hand_len = game.hand_size().clamp(1, 12);

    let play_jitter = rng.random_range(-1i64..=1i64);
    let plays = (4i64 + game.joker_play_delta() as i64 + play_jitter).clamp(1, 10) as usize;
    let discard_jitter = rng.random_range(-1i64..=1i64);
    let discards =
        (4i64 + game.joker_discard_delta() as i64 + discard_jitter).clamp(0, 10) as usize;
    game.plays = plays;
    game.discards_remaining = discards;

    let hand_cards: Vec<Card> = (0..hand_len).map(|_| random_card(&mut rng)).collect();
    let deck_len = rng.random_range(config.deck_min..=config.deck_max);
    let deck_cards: Vec<Card> = (0..deck_len).map(|_| random_card(&mut rng)).collect();
    let discard_len = rng.random_range(config.discard_min..=config.discard_max);
    let discarded_cards: Vec<Card> = (0..discard_len).map(|_| random_card(&mut rng)).collect();

    game.available =
        Available::from_cards(hand_cards.into_iter().map(|card| (card, false)).collect());
    game.deck = Deck::from_cards(deck_cards);
    game.discarded = discarded_cards;

    randomize_global_state(&mut game, &mut rng);
    game.register_jokers();

    if game.available.cards().is_empty() {
        return Err(format!("case {index} generated an empty hand"));
    }
    if !matches!(game.stage, Stage::Blind(_)) {
        return Err(format!("case {index} is not in a blind"));
    }

    Ok(GeneratedCase {
        meta: CaseMeta {
            index,
            seed: campaign_seed,
            case_seed: seed,
            virtual_ante,
            blind,
            boss,
            target,
            round,
        },
        game,
    })
}

fn choose_boss(rng: &mut StdRng, virtual_ante: usize) -> BossBlind {
    let boss_ante = virtual_ante.min(8) as i32;
    let eligible: Vec<BossBlind> = BossBlind::iter()
        .filter(|boss| boss.min_ante() <= boss_ante && (!boss.is_finisher() || virtual_ante == 8))
        .collect();
    *eligible
        .choose(rng)
        .expect("boss blind choices are non-empty")
}

fn target_for(virtual_ante: usize, blind: Blind, boss: BossBlind) -> f64 {
    let base = ante_base(virtual_ante);
    match blind {
        Blind::Small => base,
        Blind::Big => base * 1.5,
        Blind::Boss => base * boss_multiplier(boss),
    }
}

fn ante_base(ante: usize) -> f64 {
    Ante::new(u32::try_from(ante).unwrap_or(u32::MAX)).base()
}

fn boss_multiplier(boss: BossBlind) -> f64 {
    match boss {
        BossBlind::Wall => 4.0,
        BossBlind::VioletVessel => 6.0,
        BossBlind::Needle => 1.0,
        _ => 2.0,
    }
}

fn random_value(rng: &mut StdRng) -> Value {
    *VALUES.choose(rng).expect("value choices are non-empty")
}

fn random_suit(rng: &mut StdRng) -> Suit {
    *SUITS.choose(rng).expect("suit choices are non-empty")
}

fn random_card(rng: &mut StdRng) -> Card {
    let mut card = Card::new(random_value(rng), random_suit(rng));
    card.enhancement = match rng.random_range(0..100u32) {
        0..=59 => None,
        60..=64 => Some(Enhancement::Bonus),
        65..=69 => Some(Enhancement::Mult),
        70..=74 => Some(Enhancement::Wild),
        75..=79 => Some(Enhancement::Glass),
        80..=84 => Some(Enhancement::Steel),
        85..=89 => Some(Enhancement::Stone),
        90..=94 => Some(Enhancement::Gold),
        _ => Some(Enhancement::Lucky),
    };
    card.edition = random_card_edition(rng);
    card.seal = match rng.random_range(0..100u32) {
        0..=84 => None,
        85..=88 => Some(Seal::Gold),
        89..=92 => Some(Seal::Red),
        93..=96 => Some(Seal::Blue),
        _ => Some(Seal::Purple),
    };
    if rng.random_bool(0.05) {
        card.bonus_chips = rng.random_range(1..=20i32);
    }
    card
}

fn random_card_edition(rng: &mut StdRng) -> Edition {
    match rng.random_range(0..100u32) {
        0..=79 => Edition::Base,
        80..=86 => Edition::Foil,
        87..=93 => Edition::Holographic,
        _ => Edition::Polychrome,
    }
}

fn random_joker_edition(rng: &mut StdRng, ante: usize) -> Edition {
    let base = 90u32.saturating_sub(ante as u32 * 3);
    match rng.random_range(0..100u32) {
        roll if roll < base => Edition::Base,
        roll if roll < base + 5 => Edition::Foil,
        roll if roll < base + 10 => Edition::Holographic,
        _ => Edition::Polychrome,
    }
}

fn implemented_joker_pool() -> Vec<&'static str> {
    let mut pool: Vec<&'static str> = Jokers::iter()
        .filter(|joker| joker.is_implemented())
        .map(|joker| joker.id())
        .collect();
    pool.sort_unstable();
    pool.dedup();
    pool
}

fn generate_jokers(rng: &mut StdRng, config: &BenchConfig, ante: usize) -> Vec<Jokers> {
    let pool = implemented_joker_pool();
    let count = rng.random_range(config.jokers_min..=config.jokers_max);
    let keys: Vec<&'static str> = if config.allow_duplicates {
        (0..count)
            .map(|_| {
                *pool
                    .choose(rng)
                    .expect("implemented joker pool is non-empty")
            })
            .collect()
    } else {
        let mut shuffled = pool;
        shuffled.shuffle(rng);
        shuffled.into_iter().take(count).collect()
    };

    keys.into_iter()
        .enumerate()
        .map(|(index, key)| {
            let mut joker = Jokers::from_id(key).expect("pool keys parse");
            joker.set_instance_id(index + 1);
            joker.set_edition(random_joker_edition(rng, ante));
            joker.set_stickers(Stickers {
                eternal: rng.random_bool(0.03),
                perishable: rng.random_bool(0.03),
                rental: rng.random_bool(0.03),
            });
            randomize_joker_state(&mut joker, rng, ante);
            joker
        })
        .collect()
}

#[allow(clippy::field_reassign_with_default)]
fn randomize_joker_state(joker: &mut Jokers, rng: &mut StdRng, ante: usize) {
    let key = joker.id();
    let mut state = JokerState::default();

    // Canonical gain/step values, matching the live client's `extra` fields
    // and the fork's unit fixtures. Effects capture `aux` at registration, so
    // this must be set before `register_jokers`.
    state.aux = match key {
        "j_turtle_bean" => 1.0,
        "j_runner" => 15.0,
        "j_ice_cream" => 5.0,
        "j_square" => 4.0,
        "j_popcorn" => 4.0,
        "j_flash" => 2.0,
        "j_red_card" => 3.0,
        "j_fortune_teller" => 1.0,
        "j_constellation" => 0.1,
        "j_hologram" => 0.25,
        "j_vampire" => 0.1,
        "j_glass" => 0.75,
        "j_canio" => 1.0,
        "j_lucky_cat" => 0.25,
        "j_ramen" => 0.01,
        "j_campfire" => 0.25,
        "j_ancient" => 1.5,
        "j_idol" => 2.0,
        "j_loyalty_card" => 5.0,
        "j_egg" => 3.0,
        "j_gift" => 1.0,
        "j_cloud_9" => 1.0,
        "j_golden" => 4.0,
        "j_rocket" => 2.0,
        "j_to_the_moon" => 1.0,
        "j_delayed_grat" => 2.0,
        "j_satellite" => 1.0,
        "j_gros_michel" => 15.0,
        "j_cavendish" => 3.0,
        "j_invisible" => 2.0,
        "j_marble" => 1.0,
        "j_burglar" => 3.0,
        "j_riff_raff" => 2.0,
        "j_eight_ball" => 4.0,
        "j_space" => 4.0,
        "j_vagabond" => 4.0,
        "j_hiker" => 5.0,
        "j_madness" => 0.5,
        "j_hallucination" => 2.0,
        "j_castle" => 3.0,
        "j_green_joker" => 1.0,
        _ => 0.0,
    };

    // Accumulated counters scale with the ante. A fresh Spare Trousers in
    // ante 11 is not a state that occurs in a real run.
    let ante_scale = ante.max(1) as f32;
    let chips_cap = (ante_scale * 40.0).max(40.0);
    let additive_cap = (ante_scale * 3.0).max(3.0);
    let xmult_low = if ante <= 1 {
        1.0
    } else {
        1.0 + (ante_scale - 1.0) * 0.1
    };
    let xmult_high = (1.0 + ante_scale * 0.45).min(8.0);
    state.counter = match key {
        "j_wee" | "j_castle" | "j_runner" | "j_square" => rng.random_range(0.0..=chips_cap).round(),
        "j_ice_cream" => rng.random_range(30.0..=300.0f32).round(),
        "j_spare_trousers" | "j_green_joker" => rng.random_range(0.0..=additive_cap).round(),
        "j_hit_the_road" => rng.random_range(0.0..=(ante_scale * 2.0).max(2.0)).round(),
        "j_popcorn" => rng
            .random_range(0.0..=(20.0 - ante_scale * 2.0).max(0.0))
            .round(),
        "j_flash" => rng.random_range(0.0..=(ante_scale * 4.0).max(4.0)).round(),
        "j_red_card" | "j_fortune_teller" => rng.random_range(0.0..=additive_cap).round(),
        "j_ceremonial" => rng.random_range(0.0..=(ante_scale * 5.0).max(5.0)).round(),
        "j_constellation" | "j_hologram" | "j_vampire" | "j_glass" | "j_canio" | "j_lucky_cat"
        | "j_campfire" | "j_madness" => rng.random_range(xmult_low..=xmult_high),
        "j_ramen" => rng.random_range(1.0..=2.0f32),
        "j_turtle_bean" => rng.random_range(0.0..=5.0f32).round(),
        "j_loyalty_card" => rng.random_range(0.0..=6.0f32).round(),
        "j_invisible" => rng.random_range(0.0..=2.0f32).round(),
        "j_selzer" => rng.random_range(1.0..=10.0f32).round(),
        "j_rocket" => rng.random_range(1.0..=(1.0 + ante_scale / 2.0)).round(),
        "j_to_do_list" => rng.random_range(0.0..=(ante_scale * 2.0).max(2.0)).round(),
        _ => 0.0,
    };

    state.selector = match joker {
        Jokers::Castle(_) | Jokers::AncientJoker(_) => Some(SelectorValue::Suit(random_suit(rng))),
        Jokers::MailInRebate(_) => Some(SelectorValue::Value(random_value(rng))),
        Jokers::TheIdol(_) => Some(SelectorValue::RankSuit(random_value(rng), random_suit(rng))),
        Jokers::ToDoList(_) => {
            let ranks: Vec<HandRank> = HandRank::iter()
                .filter(|rank| *rank != HandRank::RoyalFlush)
                .collect();
            Some(SelectorValue::HandRank(
                *ranks.choose(rng).expect("hand rank choices are non-empty"),
            ))
        }
        _ => None,
    };

    if matches!(joker, Jokers::Egg(_)) {
        state.sell_bonus = rng.random_range(0..=10usize);
    }

    joker.set_state(state);
}

fn randomize_global_state(game: &mut Game, rng: &mut StdRng) {
    game.set_consecutive_hands_without_face_card(rng.random_range(0..=8usize));
    game.set_consecutive_hands_not_most_played_type(rng.random_range(0..=8usize));
    game.set_total_cards_discarded(rng.random_range(0..=60usize));

    let mut played_this_round = HashSet::new();
    let ranks: Vec<HandRank> = HandRank::iter()
        .filter(|rank| *rank != HandRank::RoyalFlush)
        .collect();
    for _ in 0..rng.random_range(0..=6usize) {
        if let Some(rank) = ranks.choose(rng) {
            played_this_round.insert(*rank);
        }
    }
    game.set_hand_ranks_played_this_round(played_this_round);

    for _ in 0..rng.random_range(0..=12usize) {
        if let Some(rank) = ranks.choose(rng) {
            game.planetarium.level_up(*rank);
        }
    }
    for _ in 0..rng.random_range(0..=15usize) {
        if let Some(rank) = ranks.choose(rng) {
            game.planetarium.play(*rank);
        }
    }

    let ids: Vec<usize> = game
        .available
        .cards()
        .iter()
        .chain(game.deck.cards().iter())
        .chain(game.discarded.iter())
        .map(|card| card.id)
        .collect();
    let mut debuffed = HashSet::new();
    for id in ids {
        if rng.random_bool(0.08) {
            debuffed.insert(id);
        }
    }
    game.set_debuffed_cards(debuffed);
}

/// Map sim `JokerState` fields to the live client's `ability` fields. The
/// bench sends these through the mod's `add` endpoint as deep overrides.
fn live_ability(key: &str, state: &JokerState) -> Option<JsonValue> {
    let counter = state.counter;
    let aux = state.aux;
    let value = match key {
        "j_selzer" => json!({ "extra": counter }),
        "j_loyalty_card" => json!({
            "loyalty_remaining": counter,
            "extra": { "every": aux },
        }),
        "j_runner" | "j_ice_cream" | "j_square" => json!({
            "extra": { "chips": counter, "chip_mod": aux },
        }),
        "j_popcorn" | "j_flash" | "j_red_card" | "j_fortune_teller" => json!({
            "mult": counter,
            "extra": aux,
        }),
        "j_constellation" | "j_vampire" | "j_hologram" | "j_lucky_cat" | "j_glass" | "j_ramen"
        | "j_campfire" | "j_madness" => json!({
            "x_mult": counter,
            "extra": aux,
        }),
        "j_caino" => json!({
            "caino_xmult": counter,
            "x_mult": counter,
            "Xmult": counter,
            "extra": aux,
        }),
        "j_turtle_bean" => json!({
            "extra": { "h_size": counter, "h_mod": aux },
        }),
        "j_todo_list" => json!({ "extra": { "dollars": counter } }),
        "j_rocket" => json!({
            "extra": { "dollars": counter, "increase": aux },
        }),
        "j_gros_michel" => json!({ "extra": { "mult": aux } }),
        "j_cavendish" => json!({ "extra": { "Xmult": aux } }),
        "j_invisible" => json!({ "invis_rounds": counter, "extra": aux }),
        "j_ceremonial" => json!({ "mult": counter }),
        "j_green_joker" => json!({
            "mult": counter,
            "extra": { "hand_add": aux },
        }),
        "j_castle" => json!({
            "extra": { "chips": counter, "chip_mod": aux },
        }),
        "j_ancient" | "j_idol" | "j_egg" | "j_gift" | "j_cloud_9" | "j_to_the_moon"
        | "j_delayed_grat" | "j_satellite" | "j_golden" | "j_hallucination" | "j_marble"
        | "j_burglar" | "j_riff_raff" | "j_8_ball" | "j_space" | "j_vagabond" | "j_hiker" => {
            json!({ "extra": aux })
        }
        _ => return None,
    };
    Some(value)
}

fn card_key(value: Value, suit: Suit) -> String {
    let suit = match suit {
        Suit::Spade => "S",
        Suit::Club => "C",
        Suit::Heart => "H",
        Suit::Diamond => "D",
    };
    let value = match value {
        Value::Two => "2",
        Value::Three => "3",
        Value::Four => "4",
        Value::Five => "5",
        Value::Six => "6",
        Value::Seven => "7",
        Value::Eight => "8",
        Value::Nine => "9",
        Value::Ten => "T",
        Value::Jack => "J",
        Value::Queen => "Q",
        Value::King => "K",
        Value::Ace => "A",
    };
    format!("{suit}_{value}")
}

fn enhancement_name(enhancement: Enhancement) -> &'static str {
    match enhancement {
        Enhancement::Bonus => "BONUS",
        Enhancement::Mult => "MULT",
        Enhancement::Wild => "WILD",
        Enhancement::Glass => "GLASS",
        Enhancement::Steel => "STEEL",
        Enhancement::Stone => "STONE",
        Enhancement::Gold => "GOLD",
        Enhancement::Lucky => "LUCKY",
    }
}

fn edition_name(edition: Edition) -> &'static str {
    match edition {
        Edition::Base => "BASE",
        Edition::Foil => "FOIL",
        Edition::Holographic => "HOLO",
        Edition::Polychrome => "POLYCHROME",
        Edition::Negative => "NEGATIVE",
    }
}

fn seal_name(seal: Seal) -> &'static str {
    match seal {
        Seal::Gold => "GOLD",
        Seal::Red => "RED",
        Seal::Blue => "BLUE",
        Seal::Purple => "PURPLE",
    }
}

fn restore_card_json(card: &RestoreCard) -> JsonValue {
    let mut value = json!({ "key": card.key, "id": card.id });
    if let Some(enhancement) = card.enhancement {
        value["enhancement"] = json!(enhancement_name(enhancement));
    }
    if card.edition != Edition::Base {
        value["edition"] = json!(edition_name(card.edition));
    }
    if let Some(seal) = card.seal {
        value["seal"] = json!(seal_name(seal));
    }
    if card.perma_bonus != 0 {
        value["perma_bonus"] = json!(card.perma_bonus);
    }
    if card.debuff {
        value["debuff"] = json!(true);
    }
    value
}

fn restore_joker_json(joker: &RestoreJoker) -> JsonValue {
    let mut value = json!({ "key": joker.key });
    if joker.edition != Edition::Base {
        value["edition"] = json!(edition_name(joker.edition));
    }
    if joker.eternal {
        value["eternal"] = json!(true);
    }
    if joker.perishable {
        value["perishable"] = json!(5);
    }
    if joker.rental {
        value["rental"] = json!(true);
    }
    if let Some(ability) = &joker.ability {
        value["ability"] = ability.clone();
    }
    value
}

fn hand_rank_live_name(rank: HandRank) -> &'static str {
    match rank {
        HandRank::HighCard => "High Card",
        HandRank::OnePair => "Pair",
        HandRank::TwoPair => "Two Pair",
        HandRank::ThreeOfAKind => "Three of a Kind",
        HandRank::Straight => "Straight",
        HandRank::Flush => "Flush",
        HandRank::FullHouse => "Full House",
        HandRank::FourOfAKind => "Four of a Kind",
        HandRank::StraightFlush => "Straight Flush",
        HandRank::RoyalFlush => "Royal Flush",
        HandRank::FiveOfAKind => "Five of a Kind",
        HandRank::FlushHouse => "Flush House",
        HandRank::FlushFive => "Flush Five",
    }
}

fn hand_levels_json(game: &Game) -> Result<JsonValue, String> {
    let state = serde_json::to_value(game)
        .map_err(|error| format!("serialize state for hand history: {error}"))?;
    let played_this_round: Vec<String> = state
        .get("hand_ranks_played_this_round")
        .and_then(JsonValue::as_array)
        .map(|ranks| {
            ranks
                .iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let mut levels = serde_json::Map::new();
    for rank in HandRank::iter().filter(|rank| *rank != HandRank::RoyalFlush) {
        let level = game.planetarium.level(rank);
        levels.insert(
            hand_rank_live_name(rank).to_string(),
            json!({
                "level": level.level,
                "chips": level.chips,
                "mult": level.mult,
                "played": level.plays,
                "played_this_round": usize::from(
                    played_this_round.iter().any(|name| name == &format!("{rank:?}"))
                ),
            }),
        );
    }
    Ok(JsonValue::Object(levels))
}

fn build_restore_spec(game: &Game) -> Result<RestoreSpec, String> {
    let blind = game
        .blind
        .ok_or_else(|| "state has no active blind".to_string())?;
    let boss = game
        .current_boss
        .ok_or_else(|| "state has no boss blind".to_string())?;
    let to_restore_card = |card: &Card| RestoreCard {
        id: card.id,
        key: card_key(card.value, card.suit),
        enhancement: card.enhancement,
        edition: card.edition,
        seal: card.seal,
        perma_bonus: card.bonus_chips,
        debuff: game.is_card_debuffed(card),
    };
    let cards: Vec<RestoreCard> = game.available.cards().iter().map(to_restore_card).collect();
    let deck: Vec<RestoreCard> = game.deck.cards().iter().map(to_restore_card).collect();
    let discard: Vec<RestoreCard> = game.discarded.iter().map(to_restore_card).collect();
    let only_hand = game
        .mouth_only_hand
        .map(|rank| hand_rank_live_name(rank.scoring_rank()).to_string());
    let eye_hands = game
        .eye_hands()
        .unwrap_or_else(|| game.hand_ranks_played_this_round());
    let mut blind_hands: Vec<String> = eye_hands
        .iter()
        .map(|rank| hand_rank_live_name(rank.scoring_rank()).to_string())
        .collect();
    blind_hands.sort();
    blind_hands.dedup();
    let jokers: Vec<RestoreJoker> = game
        .jokers
        .iter()
        .map(|joker| {
            let state = joker.state();
            let stickers = joker.stickers();
            let ability = live_ability(joker.id(), &state);
            if ability.is_none()
                && (state.counter != 0.0 || state.aux != 0.0 || state.selector.is_some())
            {
                eprintln!(
                    "live replay: {} state is not restorable yet (counter {:.2}, aux {:.2}); live will use its fresh state",
                    joker.id(),
                    state.counter,
                    state.aux
                );
            }
            RestoreJoker {
                key: joker.id(),
                edition: joker.edition(),
                eternal: stickers.eternal,
                perishable: stickers.perishable,
                rental: stickers.rental,
                ability,
            }
        })
        .collect();

    Ok(RestoreSpec {
        ante: game.ante_current.as_usize(),
        round: game.round,
        blind,
        boss,
        target: game.required_score(),
        score: game.score,
        money: game.money,
        plays: game.plays,
        discards: game.discards_remaining,
        skips: game.skips,
        joker_slots: game.config.joker_slots.max(jokers.len()).max(5),
        hand_size: game.hand_size().max(cards.len()).max(8),
        jokers,
        cards,
        deck,
        discard,
        only_hand,
        blind_hands,
        hands_played: game.hands_played_this_round,
        hand_levels: hand_levels_json(game)?,
    })
}

// ---------------------------------------------------------------------------
// Plan validation and application
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum CheckError {
    Invalid(String),
    Apply(String),
    Prediction(String),
}

impl CheckError {
    fn kind(&self) -> &'static str {
        match self {
            Self::Invalid(_) => "invalid-plan",
            Self::Apply(_) => "apply",
            Self::Prediction(_) => "prediction",
        }
    }

    fn message(&self) -> &str {
        match self {
            Self::Invalid(message) | Self::Apply(message) | Self::Prediction(message) => message,
        }
    }
}

impl std::fmt::Display for CheckError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.message())
    }
}

struct ApplyOutcome {
    after: Game,
    score_before: f64,
    actual_score: f64,
    actual_money: i64,
    cleared: bool,
    lost: bool,
}

fn validate_permutation(order: &[usize], len: usize, label: &str) -> Result<(), CheckError> {
    if order.len() != len {
        return Err(CheckError::Invalid(format!(
            "{label} has {} entries for {len} items",
            order.len()
        )));
    }
    let mut seen = vec![false; len];
    for &index in order {
        if index >= len {
            return Err(CheckError::Invalid(format!(
                "{label} index {index} out of range {len}"
            )));
        }
        if seen[index] {
            return Err(CheckError::Invalid(format!(
                "{label} repeats index {index}"
            )));
        }
        seen[index] = true;
    }
    Ok(())
}

fn validate_indices(indices: &[usize], hand_len: usize, label: &str) -> Result<(), CheckError> {
    let mut seen = HashSet::new();
    for &index in indices {
        if index >= hand_len {
            return Err(CheckError::Invalid(format!(
                "{label} index {index} out of range {hand_len}"
            )));
        }
        if !seen.insert(index) {
            return Err(CheckError::Invalid(format!(
                "{label} repeats index {index}"
            )));
        }
    }
    Ok(())
}

fn validate_plan_shape(game: &Game, plan: &Plan) -> Result<(), CheckError> {
    let hand_len = game.available.cards().len();
    if let Some(order) = &plan.joker_order {
        validate_permutation(order, game.jokers.len(), "joker_order")?;
    }

    match &plan.action {
        MicroAction::Play => {
            if plan.play_count == 0 {
                return Err(CheckError::Invalid("play_count is zero".to_string()));
            }
            if plan.play_count > 5 {
                return Err(CheckError::Invalid(format!(
                    "play_count {} exceeds 5",
                    plan.play_count
                )));
            }
            if plan.fallback_play.len() != plan.play_count {
                return Err(CheckError::Invalid(format!(
                    "fallback has {} cards but play_count is {}",
                    plan.fallback_play.len(),
                    plan.play_count
                )));
            }
            validate_indices(&plan.fallback_play, hand_len, "fallback_play")?;
            if let Some(order) = &plan.hand_order {
                validate_permutation(order, hand_len, "hand_order")?;
                if order[..plan.play_count] != plan.fallback_play[..] {
                    return Err(CheckError::Invalid(
                        "hand_order does not start with fallback_play".to_string(),
                    ));
                }
                let selected: HashSet<usize> = plan.fallback_play.iter().copied().collect();
                let expected: Vec<usize> = plan
                    .fallback_play
                    .iter()
                    .copied()
                    .chain((0..hand_len).filter(|index| !selected.contains(index)))
                    .collect();
                if order != &expected {
                    return Err(CheckError::Invalid(
                        "hand_order tail is not the original unselected order".to_string(),
                    ));
                }
            }
            if plan.predicted.is_none() {
                return Err(CheckError::Invalid(
                    "play plan has no prediction".to_string(),
                ));
            }
        }
        MicroAction::Discard(indices) => {
            if indices.is_empty() {
                return Err(CheckError::Invalid("discard plan is empty".to_string()));
            }
            if indices.len() > 5 {
                return Err(CheckError::Invalid(format!(
                    "discard plan has {} cards (max 5)",
                    indices.len()
                )));
            }
            validate_indices(indices, hand_len, "discard")?;
            if game.discards_remaining == 0 {
                return Err(CheckError::Invalid(
                    "discard plan with no discards remaining".to_string(),
                ));
            }
            if plan.hand_order.is_some() {
                return Err(CheckError::Invalid(
                    "discard plan carries a hand_order".to_string(),
                ));
            }
        }
    }
    Ok(())
}

fn apply_plan_only(game: &Game, plan: &Plan) -> Result<ApplyOutcome, CheckError> {
    validate_plan_shape(game, plan)?;
    let applied =
        apply_micro_plan(game, plan).map_err(|error| CheckError::Apply(error.to_string()))?;

    if !applied.cleared && !applied.lost {
        match &plan.action {
            MicroAction::Play => {
                if applied.game.plays + 1 != game.plays {
                    return Err(CheckError::Apply(format!(
                        "play counter changed {} -> {}",
                        game.plays, applied.game.plays
                    )));
                }
            }
            MicroAction::Discard(_) => {
                if applied.game.discards_remaining + 1 != game.discards_remaining {
                    return Err(CheckError::Apply(format!(
                        "discard counter changed {} -> {}",
                        game.discards_remaining, applied.game.discards_remaining
                    )));
                }
            }
        }
    }

    Ok(ApplyOutcome {
        after: applied.game,
        score_before: game.score,
        actual_score: applied.score_delta,
        actual_money: applied.money_delta,
        cleared: applied.cleared,
        lost: applied.lost,
    })
}

fn prediction_mismatch(plan: &Plan, outcome: &ApplyOutcome) -> Option<String> {
    if outcome.cleared || outcome.lost {
        return None;
    }
    let prediction = plan.predicted.as_ref()?;
    let score_ok = if prediction.exact && prediction.triggers == 0 {
        score_delta_matches(outcome.score_before, prediction.score, outcome.actual_score)
    } else {
        score_delta_in_range(
            outcome.score_before,
            outcome.actual_score,
            prediction.min_score,
            prediction.max_score,
        )
    };
    if !score_ok {
        return Some(format!(
            "predicted {:.2} ({}..{}) but sim scored {}",
            prediction.score, prediction.min_score, prediction.max_score, outcome.actual_score
        ));
    }
    let money_ok = (!prediction.exact || prediction.triggers > 0)
        || (prediction.money_delta - outcome.actual_money as f64).abs() < 1e-6;
    if !money_ok {
        return Some(format!(
            "predicted {:+.2}$ but sim gained {:+}$",
            prediction.money_delta, outcome.actual_money
        ));
    }
    None
}

fn apply_and_validate(game: &Game, plan: &Plan) -> Result<ApplyOutcome, CheckError> {
    let outcome = apply_plan_only(game, plan)?;
    if let Some(message) = prediction_mismatch(plan, &outcome) {
        return Err(CheckError::Prediction(message));
    }
    Ok(outcome)
}

fn plan_json(plan: &Plan) -> JsonValue {
    let (action, discard) = match &plan.action {
        MicroAction::Play => ("play", JsonValue::Null),
        MicroAction::Discard(indices) => ("discard", json!(indices)),
    };
    json!({
        "action": action,
        "discard": discard,
        "joker_order": plan.joker_order.clone(),
        "hand_order": plan.hand_order.clone(),
        "fallback": plan.fallback_play.clone(),
        "play_count": plan.play_count,
        "predicted": plan.predicted.as_ref().map(|prediction| prediction.score),
        "predicted_min": plan.predicted.as_ref().map(|prediction| prediction.min_score),
        "predicted_max": plan.predicted.as_ref().map(|prediction| prediction.max_score),
        "predicted_money": plan.predicted.as_ref().map(|prediction| prediction.money_delta),
        "triggers": plan.predicted.as_ref().map(|prediction| prediction.triggers),
        "exact": plan.predicted.as_ref().map(|prediction| prediction.exact),
        "p_clear": plan.p_clear,
        "expected_cash": plan.expected_cash,
    })
}

fn parse_usize_vec(value: Option<&JsonValue>) -> Result<Vec<usize>, String> {
    match value {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => items
            .iter()
            .map(|item| {
                item.as_u64()
                    .map(|value| value as usize)
                    .ok_or_else(|| format!("expected an index, got {item}"))
            })
            .collect(),
        Some(other) => Err(format!("expected an index array, got {other}")),
    }
}

fn parse_optional_usize_vec(value: Option<&JsonValue>) -> Result<Option<Vec<usize>>, String> {
    match value {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Array(items)) => Ok(Some(
            items
                .iter()
                .map(|item| {
                    item.as_u64()
                        .map(|value| value as usize)
                        .ok_or_else(|| format!("expected an index, got {item}"))
                })
                .collect::<Result<_, _>>()?,
        )),
        Some(other) => Err(format!("expected an optional index array, got {other}")),
    }
}

fn plan_from_json(value: &JsonValue) -> Result<Plan, String> {
    let action = match value.get("action").and_then(JsonValue::as_str) {
        Some("discard") => MicroAction::Discard(parse_usize_vec(value.get("discard"))?),
        _ => MicroAction::Play,
    };
    let fallback_play = parse_usize_vec(value.get("fallback"))?;
    let play_count = value
        .get("play_count")
        .and_then(JsonValue::as_u64)
        .map(|value| value as usize)
        .unwrap_or(fallback_play.len());
    let predicted = value
        .get("predicted")
        .and_then(JsonValue::as_f64)
        .map(|score| ScoreEvaluation {
            score,
            money_delta: value
                .get("predicted_money")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0),
            min_score: value
                .get("predicted_min")
                .and_then(JsonValue::as_f64)
                .unwrap_or(score.max(0.0)),
            max_score: value
                .get("predicted_max")
                .and_then(JsonValue::as_f64)
                .unwrap_or(score.max(0.0)),
            triggers: value
                .get("triggers")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0) as usize,
            exact: value
                .get("exact")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
            jokers_after: Vec::new(),
        });
    Ok(Plan {
        joker_order: parse_optional_usize_vec(value.get("joker_order"))?,
        hand_order: parse_optional_usize_vec(value.get("hand_order"))?,
        action,
        play_count,
        fallback_play,
        predicted,
        p_clear: value.get("p_clear").and_then(JsonValue::as_f64),
        expected_cash: value.get("expected_cash").and_then(JsonValue::as_f64),
    })
}

fn evaluate_plan(game: &Game, plan: &Plan) -> Option<ScoreEvaluation> {
    if !matches!(plan.action, MicroAction::Play) {
        return None;
    }
    let mut variant = game.clone();
    if let Some(order) = &plan.joker_order {
        variant.jokers = order
            .iter()
            .map(|index| game.jokers[*index].clone())
            .collect();
        variant.register_jokers();
    }
    let hand = game.available.cards();
    let cards: Vec<Card> = plan
        .fallback_play
        .iter()
        .map(|index| hand.get(*index).copied())
        .collect::<Option<Vec<_>>>()?;
    variant.calc_score_pure(&cards)
}

fn plan_signature(plan: &Plan) -> String {
    let action = match &plan.action {
        MicroAction::Play => "play".to_string(),
        MicroAction::Discard(indices) => format!("discard:{indices:?}"),
    };
    let predicted = plan.predicted.as_ref().map(|prediction| {
        (
            prediction.score,
            prediction.min_score,
            prediction.max_score,
            prediction.money_delta,
            prediction.triggers,
        )
    });
    format!(
        "{action}|{:?}|{:?}|{:?}|{}|{predicted:?}",
        plan.joker_order, plan.hand_order, plan.fallback_play, plan.play_count
    )
}

// ---------------------------------------------------------------------------
// Failures and summary
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Summary {
    mode: &'static str,
    cases: usize,
    ok: usize,
    invalid: usize,
    mismatches: usize,
    panics: usize,
    setup_errors: usize,
    clears: usize,
    losses: usize,
    reached_shop: usize,
    money_total: u64,
    money_cases: usize,
    latencies: Vec<Duration>,
    failures: Vec<PathBuf>,
    // Full-run metrics (`--mode run`).
    wins: usize,
    ante_cap: usize,
    run_antes: Vec<usize>,
    /// `(final_ante, end)` for every completed run, including non-wins.
    run_ends: Vec<(usize, RunEnd)>,
    win_antes: Vec<usize>,
    /// Total decisions across completed runs (macro + Micro).
    run_decisions: usize,
    /// Total shop visits across completed runs.
    run_shops: usize,
    macro_counts: MacroCounts,
    run_time: Duration,
}

impl Summary {
    fn fail_count(&self) -> usize {
        self.invalid + self.mismatches + self.panics
    }

    /// Accumulate another summary, used by the seed suite.
    fn merge(&mut self, other: &Self) {
        self.cases += other.cases;
        self.ok += other.ok;
        self.invalid += other.invalid;
        self.mismatches += other.mismatches;
        self.panics += other.panics;
        self.setup_errors += other.setup_errors;
        self.clears += other.clears;
        self.losses += other.losses;
        self.reached_shop += other.reached_shop;
        self.money_total += other.money_total;
        self.money_cases += other.money_cases;
        self.latencies.extend_from_slice(&other.latencies);
        self.failures.extend(other.failures.iter().cloned());
        self.wins += other.wins;
        self.ante_cap = self.ante_cap.max(other.ante_cap);
        self.run_antes.extend_from_slice(&other.run_antes);
        self.run_ends.extend_from_slice(&other.run_ends);
        self.win_antes.extend_from_slice(&other.win_antes);
        self.run_decisions += other.run_decisions;
        self.run_shops += other.run_shops;
        self.macro_counts.merge(other.macro_counts);
        self.run_time += other.run_time;
    }

    fn print(&self) {
        println!();
        println!(
            "bench {}: {} cases, {} ok, {} invalid, {} mismatches, {} panics, {} setup errors",
            self.mode,
            self.cases,
            self.ok,
            self.invalid,
            self.mismatches,
            self.panics,
            self.setup_errors
        );
        if self.mode == "run" {
            self.print_run_metrics();
        } else {
            if self.clears > 0 || self.losses > 0 || self.reached_shop > 0 {
                println!(
                    "blind outcomes: {} clears, {} losses, {} reached shop",
                    self.clears, self.losses, self.reached_shop
                );
            }
            if self.money_cases > 0 {
                println!(
                    "cash-out: {} cases, mean ${:.1} per blind",
                    self.money_cases,
                    self.money_total as f64 / self.money_cases as f64
                );
            }
        }
        if !self.latencies.is_empty() {
            println!(
                "latency: p50 {:.0}ms p95 {:.0}ms max {:.0}ms",
                percentile(&self.latencies, 0.50),
                percentile(&self.latencies, 0.95),
                percentile(&self.latencies, 1.0)
            );
        }
        if !self.failures.is_empty() {
            println!(
                "failures: {} file(s); latest under target/bench_failures (live replays write target/bench_live_replays)",
                self.failures.len()
            );
        }
    }

    fn print_run_metrics(&self) {
        if self.cases == 0 {
            return;
        }
        let runs = self.run_antes.len();
        println!(
            "full runs: {} wins, {} losses, {} reached a shop, {} completed, ante cap {}",
            self.wins, self.losses, self.reached_shop, runs, self.ante_cap
        );

        // Ante-8 win rate. An external cap may differ from 8; never imply a
        // win at a depth the campaign did not play.
        match self.wins_at_ante(8) {
            Some(wins) => println!(
                "ante-8 win rate: {:.1}% ({}/{} runs, cap {})",
                percent(wins, runs),
                wins,
                runs,
                self.ante_cap
            ),
            None => println!(
                "ante-8 win rate: N/A (ante cap {} is below 8)",
                self.ante_cap
            ),
        }

        if !self.run_antes.is_empty() {
            println!(
                "final ante (all {} runs): mean {:.2} median {} p90 {} max {}",
                runs,
                mean_usize(&self.run_antes),
                median_usize(&self.run_antes),
                percentile_usize(&self.run_antes, 0.90),
                self.run_antes.iter().copied().max().unwrap_or(0)
            );
        }
        if !self.win_antes.is_empty() {
            println!(
                "final ante ({} wins): mean {:.2} median {} p90 {} max {}",
                self.win_antes.len(),
                mean_usize(&self.win_antes),
                median_usize(&self.win_antes),
                percentile_usize(&self.win_antes, 0.90),
                self.win_antes.iter().copied().max().unwrap_or(0)
            );
        }

        for ante in [10usize, 15, 20, 30, 38] {
            match self.reached_at_ante(ante) {
                Some(reached) => println!(
                    "depth: P(reach ante {ante}) = {:.2}% ({}/{runs})",
                    percent(reached, runs),
                    reached
                ),
                None => println!(
                    "depth: P(reach ante {ante}) = N/A (ante cap {})",
                    self.ante_cap
                ),
            }
        }

        println!(
            "final money: mean ${:.1} per run",
            self.money_total as f64 / self.money_cases.max(1) as f64
        );
        let mean_run_ms = self.run_time.as_secs_f64() * 1000.0 / runs.max(1) as f64;
        let mean_decision_ms =
            self.run_time.as_secs_f64() * 1000.0 / self.run_decisions.max(1) as f64;
        println!(
            "run time: total {:.2}s, mean {:.1}ms/run, {:.2}ms/decision ({} decisions)",
            self.run_time.as_secs_f64(),
            mean_run_ms,
            mean_decision_ms,
            self.run_decisions
        );

        let rate = |count: usize| count as f64 / runs.max(1) as f64;
        let counts = self.macro_counts;
        println!(
            "shop rates: {:.2} shops/run, {:.2} rerolls/run, {:.2} packs bought/run, {:.2} pack picks/run, {:.2} pack skips/run",
            rate(self.run_shops),
            rate(counts.reroll),
            rate(counts.buy_pack),
            rate(counts.pick_pack),
            rate(counts.skip_pack)
        );

        let entries = counts.entries();
        let body = entries
            .iter()
            .map(|(name, count)| format!("{name} {count}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!("macro actions: {body} ({} total)", counts.total());
    }

    /// Runs that beat `ante`'s Boss Blind.
    fn wins_at_ante(&self, ante: usize) -> Option<usize> {
        if self.ante_cap < ante {
            return None;
        }
        if self.ante_cap == ante {
            // A win at the cap is the only way to beat it.
            Some(
                self.run_ends
                    .iter()
                    .filter(|(final_ante, end)| *final_ante >= ante && *end == RunEnd::Win)
                    .count(),
            )
        } else {
            // With a higher cap, reaching a later ante means this one's Boss
            // was beaten. Ending on `ante` itself means it was not.
            Some(
                self.run_ends
                    .iter()
                    .filter(|(final_ante, _)| *final_ante > ante)
                    .count(),
            )
        }
    }

    /// Runs whose final ante is at least `ante`. `None` when the campaign's
    /// cap never allowed that depth.
    fn reached_at_ante(&self, ante: usize) -> Option<usize> {
        if self.ante_cap < ante || self.run_ends.is_empty() {
            return None;
        }
        Some(
            self.run_ends
                .iter()
                .filter(|(final_ante, _)| *final_ante >= ante)
                .count(),
        )
    }
}

fn percent(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        return 0.0;
    }
    part as f64 / whole as f64 * 100.0
}

fn mean_usize(values: &[usize]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<usize>() as f64 / values.len() as f64
}

fn median_usize(values: &[usize]) -> usize {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

fn percentile_usize(values: &[usize], quantile: f64) -> usize {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let index = ((sorted.len() - 1) as f64 * quantile).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn percentile(latencies: &[Duration], quantile: f64) -> f64 {
    if latencies.is_empty() {
        return 0.0;
    }
    let mut millis: Vec<f64> = latencies
        .iter()
        .map(|latency| latency.as_secs_f64() * 1000.0)
        .collect();
    millis.sort_by(|left, right| left.total_cmp(right));
    let index = ((millis.len() - 1) as f64 * quantile).round() as usize;
    millis[index.min(millis.len() - 1)]
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn write_failure(
    config: &BenchConfig,
    meta: CaseMeta,
    state: &Game,
    plan: Option<&Plan>,
    kind: &str,
    message: &str,
) -> Result<PathBuf, String> {
    fs::create_dir_all(&config.failures)
        .map_err(|error| format!("create {}: {error}", config.failures.display()))?;
    let record = json!({
        "kind": kind,
        "message": message,
        "campaign_seed": meta.seed,
        "case": meta.index,
        "case_seed": meta.case_seed,
        "virtual_ante": meta.virtual_ante,
        "blind": format!("{:?}", meta.blind),
        "boss": format!("{:?}", meta.boss),
        "target": meta.target,
        "round": meta.round,
        "stage": format!("{:?}", state.stage),
        "plan": plan.map(plan_json).unwrap_or(JsonValue::Null),
        "state": serde_json::to_value(state)
            .map_err(|error| format!("serialize state: {error}"))?,
    });
    let pretty = serde_json::to_string_pretty(&record)
        .map_err(|error| format!("serialize failure: {error}"))?;
    let path = config
        .failures
        .join(format!("case_{}_{}.json", meta.seed, meta.index));
    fs::write(&path, &pretty).map_err(|error| format!("write {}: {error}", path.display()))?;
    let latest = config.failures.join("latest.json");
    let _ = fs::write(latest, &pretty);
    Ok(path)
}

fn record_failure(
    summary: &mut Summary,
    config: &BenchConfig,
    meta: CaseMeta,
    state: &Game,
    plan: Option<&Plan>,
    kind: &str,
    message: &str,
) {
    match write_failure(config, meta, state, plan, kind, message) {
        Ok(path) => summary.failures.push(path),
        Err(error) => eprintln!("failed to write bench failure: {error}"),
    }
    match kind {
        "prediction" => summary.mismatches += 1,
        "panic" => summary.panics += 1,
        _ => summary.invalid += 1,
    }
}

fn progress(summary: &Summary, total: usize) {
    let every = (total / 20).max(1);
    if summary.cases.is_multiple_of(every) || summary.cases == total {
        println!(
            "[{}/{}] ok={} invalid={} mismatch={} panic={} p50={:.0}ms",
            summary.cases,
            total,
            summary.ok,
            summary.invalid,
            summary.mismatches,
            summary.panics,
            percentile(&summary.latencies, 0.50)
        );
    }
}

// ---------------------------------------------------------------------------
// Sim modes
// ---------------------------------------------------------------------------

fn run_states(
    config: &BenchConfig,
    micro: &Micro,
    campaign_seed: u64,
    deterministic: bool,
) -> Result<Summary, Box<dyn Error + Send + Sync>> {
    let mut summary = Summary {
        mode: "states",
        ..Summary::default()
    };
    let total = config.cases;

    for index in 0..total {
        let case = generate_case(config, campaign_seed, index).map_err(boxed)?;
        summary.cases += 1;
        let meta = case.meta;
        let mut failed = false;

        let start = Instant::now();
        let decision = catch_unwind(AssertUnwindSafe(|| micro.decide(&case.game)));
        summary.latencies.push(start.elapsed());

        match decision {
            Ok(plan) => {
                if failed_before_validation(deterministic, config, index) {
                    let start = Instant::now();
                    let again = catch_unwind(AssertUnwindSafe(|| micro.decide(&case.game)));
                    summary.latencies.push(start.elapsed());
                    match again {
                        Ok(second) if plan_signature(&plan) != plan_signature(&second) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &case.game,
                                Some(&plan),
                                "determinism",
                                "decide returned a different plan on a rerun",
                            );
                        }
                        Err(payload) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &case.game,
                                Some(&plan),
                                "panic",
                                &format!("decide panicked on rerun: {}", panic_message(payload)),
                            );
                        }
                        _ => {}
                    }
                }

                let outcome =
                    catch_unwind(AssertUnwindSafe(|| apply_and_validate(&case.game, &plan)));
                match outcome {
                    Ok(Ok(_)) => {}
                    Ok(Err(error)) => {
                        failed = true;
                        record_failure(
                            &mut summary,
                            config,
                            meta,
                            &case.game,
                            Some(&plan),
                            error.kind(),
                            error.message(),
                        );
                    }
                    Err(payload) => {
                        failed = true;
                        record_failure(
                            &mut summary,
                            config,
                            meta,
                            &case.game,
                            Some(&plan),
                            "panic",
                            &format!("applying plan panicked: {}", panic_message(payload)),
                        );
                    }
                }
            }
            Err(payload) => {
                failed = true;
                record_failure(
                    &mut summary,
                    config,
                    meta,
                    &case.game,
                    None,
                    "panic",
                    &format!("decide panicked: {}", panic_message(payload)),
                );
            }
        }

        if !failed {
            summary.ok += 1;
        }
        progress(&summary, total);
    }

    Ok(summary)
}

fn failed_before_validation(deterministic: bool, config: &BenchConfig, index: usize) -> bool {
    deterministic && config.determinism_every > 0 && index.is_multiple_of(config.determinism_every)
}

/// Metadata for a full-run failure. Unlike a generated case, a run has no
/// fixed virtual ante or blind, so report the state it failed in.
fn run_meta(campaign_seed: u64, index: usize, game: &Game) -> CaseMeta {
    CaseMeta {
        index,
        seed: campaign_seed,
        case_seed: case_seed(campaign_seed, index),
        virtual_ante: game.ante_current.as_usize(),
        blind: game.blind.unwrap_or(Blind::Small),
        boss: game.current_boss.unwrap_or(BossBlind::Hook),
        target: game.required_score(),
        round: game.round,
    }
}

/// Metadata for a run identified by `--run-seed`. There is no campaign case
/// generation, so the exact run seed is both the campaign and case seed.
fn exact_run_meta(run_seed: u64, game: &Game) -> CaseMeta {
    CaseMeta {
        index: 0,
        seed: run_seed,
        case_seed: run_seed,
        ..run_meta(run_seed, 0, game)
    }
}

fn fixture_name(path: &Path) -> String {
    path.file_stem()
        .and_then(OsStr::to_str)
        .unwrap_or("fixture")
        .to_string()
}

fn write_saved_fixture(
    path: &Path,
    name: &str,
    seed: u64,
    cap: usize,
    game: Game,
    final_ante: usize,
) -> Result<(), String> {
    let notes = format!(
        "Saved by bench --mode run at final ante {final_ante}. Starts at ante {}.",
        game.ante_current.as_usize()
    );
    RunFixture::from_game(name, seed, cap, game, notes).save(path)
}

/// Fixture inputs for one `run_runs` invocation.
#[derive(Clone, Copy, Default)]
struct FixtureRun<'a> {
    /// Start state instead of ante 1.
    fixture: Option<&'a RunFixture>,
    /// Write a playable blind state here.
    save: Option<&'a Path>,
    /// Ante at which to snapshot. Defaults to the ante cap.
    save_ante: Option<usize>,
}

fn build_search_config(cli: &Cli, rollouts: usize) -> SearchConfig {
    let defaults = SuccessiveHalvingConfig::default();
    let successive_halving = (!cli.no_search_halving).then(|| SuccessiveHalvingConfig {
        keep_fraction: cli.search_keep_fraction.unwrap_or(defaults.keep_fraction),
        extra_rollouts: cli.search_extra_rollouts.unwrap_or(defaults.extra_rollouts),
    });
    SearchConfig {
        rollouts_per_action: rollouts.max(1),
        max_actions: cli
            .search_max_actions
            .unwrap_or(SearchConfig::default().max_actions),
        parallel: !cli.search_serial,
        fast_micro: cli.search_fast.then(fast_micro_config),
        successive_halving,
        ..SearchConfig::default()
    }
}

/// Human-readable halving schedule for fixture/config output.
fn halving_label(config: &SearchConfig) -> String {
    match config.successive_halving {
        Some(halving) => format!(
            "keep={:.2},extra={}",
            halving.keep_fraction, halving.extra_rollouts
        ),
        None => "off".to_string(),
    }
}

/// Outcome of one `--search-fixture` evaluation.
#[derive(Debug)]
enum SearchFixtureResult {
    Searched(SearchDecision),
    /// The fixture stage has no macro actions (Blind, TarotHand, SpectralHand,
    /// End). `blind` distinguishes the expected Blind case from an error.
    NoMacroActions {
        blind: bool,
    },
}

/// Evaluate one fixture state with macro search and print the target.
fn run_search_fixture(
    fixture: &RunFixture,
    micro: &Micro,
    config: SearchConfig,
) -> Result<SearchFixtureResult, String> {
    let game = &fixture.game;
    println!(
        "search-fixture: {} (seed {}, ante {}, cap {}, {})",
        fixture.name,
        fixture.seed,
        fixture.ante,
        fixture.cap,
        if fixture.notes.trim().is_empty() {
            "no notes"
        } else {
            fixture.notes.trim()
        }
    );
    println!("stage: {:?}", game.stage);
    println!(
        "search config: rollouts_per_action={} max_actions={} parallel={} crn={} fast_micro={} worlds={} halving={}",
        config.rollouts_per_action,
        config.max_actions,
        config.parallel,
        config.common_random_numbers,
        config.fast_micro.is_some(),
        config
            .fast_micro
            .as_ref()
            .map_or_else(|| micro.config().worlds, |fast| fast.worlds),
        halving_label(&config)
    );

    if matches!(game.stage, Stage::Blind(_)) {
        println!(
            "search-fixture: fixture starts in Blind; macro search has no non-blind action at this stage (Micro owns blind decisions)"
        );
        return Ok(SearchFixtureResult::NoMacroActions { blind: true });
    }
    if legal_macro_actions(game).is_empty() {
        println!(
            "search-fixture: no legal macro actions at stage {:?}",
            game.stage
        );
        return Ok(SearchFixtureResult::NoMacroActions { blind: false });
    }

    let macros = Macro::default();
    let search = MacroSearch::new(micro, &macros, config);
    let started = Instant::now();
    let decision = search.choose(game).ok_or_else(|| {
        format!(
            "search returned no decision at stage {:?} despite legal macro actions",
            game.stage
        )
    })?;
    let elapsed = started.elapsed();
    let completed = decision
        .stats
        .iter()
        .map(|stats| stats.trials)
        .sum::<usize>();
    let stage1_completed = decision
        .stats
        .iter()
        .map(|stats| stats.stage1_trials)
        .sum::<usize>();
    let stage2_completed = decision
        .stats
        .iter()
        .map(|stats| stats.stage2_trials)
        .sum::<usize>();
    let promoted = decision.stats.iter().filter(|stats| stats.promoted).count();
    let rate = if elapsed.as_secs_f64() > 0.0 {
        completed as f64 / elapsed.as_secs_f64()
    } else {
        f64::INFINITY
    };

    println!(
        "chosen: {:?} [{}] (legal index {})",
        decision.chosen,
        decision.chosen.key(),
        decision
            .stats
            .iter()
            .find(|stats| stats.action == decision.chosen)
            .map(|stats| stats.legal_index)
            .unwrap_or(0)
    );
    println!(
        "search: {} legal action(s), {} evaluated, {} promoted, {} completed trials (stage 1: {}, stage 2: {}) at cap {} in {:.3}s ({:.2} rollouts/s)",
        decision.legal_action_count,
        decision.stats.len(),
        promoted,
        completed,
        stage1_completed,
        stage2_completed,
        decision.ante_cap,
        elapsed.as_secs_f64(),
        rate
    );
    println!(
        "  {:<5} {:<28} {:>4} {:>4} {:>6} {:>5} {:>8} {:>8} {:>5} {:>9} {:>8} {:>9} {:>9} {:>9} {:<4} antes",
        "index",
        "action",
        "s1",
        "s2",
        "trials",
        "wins",
        "win_rate",
        "lower",
        "gwin",
        "gwin_rate",
        "glower",
        "mean_ante",
        "mean_win",
        "gmean_win",
        "keep"
    );
    println!(
        "  legend: wins/win_rate/lower/mean_win are cap-relative (RunEnd::Win); gwin/gwin_rate/glower/gmean_win are game-relative to the real ante-8 win"
    );
    for stats in &decision.stats {
        println!(
            "  {:<5} {:<28} {:>4} {:>4} {:>6} {:>5} {:>8.3} {:>8.3} {:>5} {:>9.3} {:>8.3} {:>9.2} {:>9.2} {:>9.2} {:<4} {:?}",
            stats.legal_index,
            stats.key,
            stats.stage1_trials,
            stats.stage2_trials,
            stats.trials,
            stats.wins,
            stats.win_rate,
            stats.win_lower_bound,
            stats.game_wins,
            stats.game_win_rate,
            stats.game_win_lower_bound,
            stats.mean_final_ante,
            stats.mean_final_ante_on_win,
            stats.mean_final_ante_on_game_win,
            if stats.promoted { "yes" } else { "no" },
            stats.final_antes
        );
    }

    Ok(SearchFixtureResult::Searched(decision))
}

/// Run full simulated runs from ante 1 (or a saved fixture) to
/// `config.ante_cap`.
///
/// `exact_run_seed` selects the single-run `--run-seed` path: one
/// `new_run(seed, ante_cap)` instead of a campaign case derived from
/// `campaign_seed`, with `run-<seed>` as the transition-log run id.
fn run_runs(
    config: &BenchConfig,
    micro: &Micro,
    campaign_seed: u64,
    exact_run_seed: Option<u64>,
    explore: f64,
    search_config: Option<SearchConfig>,
    transition_path: Option<&Path>,
    fixture_run: FixtureRun<'_>,
) -> Result<Summary, Box<dyn Error + Send + Sync>> {
    let FixtureRun {
        fixture,
        save: save_fixture,
        save_ante: save_fixture_ante,
    } = fixture_run;
    let mut summary = Summary {
        mode: "run",
        ante_cap: config.ante_cap,
        ..Summary::default()
    };
    let total = if fixture.is_some() || exact_run_seed.is_some() {
        1
    } else {
        config.cases
    };
    let run_config = RunConfig::new(config.ante_cap);
    let macros = Macro::default();
    let search = search_config.map(|config| MacroSearch::new(micro, &macros, config));
    let save_ante = save_fixture_ante.unwrap_or(config.ante_cap);
    let micro_config = MicroConfigSummary {
        worlds: micro.log_worlds(),
        risk_epsilon: micro.log_risk_epsilon(),
        recursive_depth: micro.log_recursive_depth(),
        search_budget_ms: micro.log_search_budget_ms(),
        fast_scoring: micro.log_fast_scoring(),
    };
    let mut transition_logger = match transition_path {
        Some(path) => Some(
            TransitionLogger::create(path)
                .map_err(|error| format!("create transition log {}: {error}", path.display()))?,
        ),
        None => None,
    };

    if let Some(fixture) = fixture {
        println!(
            "fixture: {} (seed {}, ante {}, cap {}, {})",
            fixture.name,
            fixture.seed,
            fixture.ante,
            fixture.cap,
            if fixture.notes.trim().is_empty() {
                "no notes"
            } else {
                fixture.notes.trim()
            }
        );
    }

    for index in 0..total {
        summary.cases += 1;
        let seed = match (fixture, exact_run_seed) {
            (Some(fixture), _) => fixture.seed,
            (None, Some(run_seed)) => run_seed,
            (None, None) => case_seed(campaign_seed, index),
        };
        let run_id = match (fixture, exact_run_seed) {
            (Some(fixture), _) => format!("fixture-{}-{index}", fixture.name),
            (None, Some(run_seed)) => format!("run-{run_seed}"),
            (None, None) => format!("{campaign_seed}-{index}"),
        };
        let meta = |game: &Game| match exact_run_seed {
            Some(run_seed) => exact_run_meta(run_seed, game),
            None => run_meta(campaign_seed, index, game),
        };
        let exploration = Exploration::new(explore, seed, run_id.clone());
        let mut game = match fixture {
            Some(fixture) => fixture.game.clone(),
            None => new_run(seed, config.ante_cap),
        };
        let mut save_snapshot: Option<Game> = None;

        let outcome = {
            let mut blind_step = |state: &mut Game,
                                  intent: Option<BlindIntent>|
             -> Result<Option<MicroSummary>, String> {
                if save_fixture.is_some() && state.ante_current.as_usize() >= save_ante {
                    if save_fixture_ante.is_some() {
                        // An explicit ante pins the first state reached there;
                        // the run may later lose.
                        if save_snapshot.is_none() {
                            save_snapshot = Some(state.clone());
                        }
                    } else {
                        // Default: keep the latest state at the cap so a win
                        // saves the winning blind's starting position.
                        save_snapshot = Some(state.clone());
                    }
                }
                let start = Instant::now();
                let decision = catch_unwind(AssertUnwindSafe(|| match intent {
                    Some(intent) => micro.decide_with_intent(state, intent),
                    None => micro.decide(state),
                }));
                summary.latencies.push(start.elapsed());
                let plan = match decision {
                    Ok(plan) => plan,
                    Err(payload) => {
                        let message = format!("decide panicked: {}", panic_message(payload));
                        record_failure(
                            &mut summary,
                            config,
                            meta(state),
                            state,
                            None,
                            "panic",
                            &message,
                        );
                        return Err(message);
                    }
                };

                let applied = catch_unwind(AssertUnwindSafe(|| apply_plan_only(state, &plan)));
                match applied {
                    Ok(Ok(applied)) => {
                        // A clear's margin is the planner's pre-action score
                        // prediction above the blind target, clamped at zero.
                        // It is an estimate, not a hidden-card reveal.
                        let margin = if applied.cleared {
                            let required_score = state.required_score();
                            plan.predicted.as_ref().map(|prediction| {
                                (applied.score_before + prediction.score - required_score).max(0.0)
                            })
                        } else {
                            None
                        };
                        let micro = MicroSummary {
                            action: match &plan.action {
                                MicroAction::Play => "play".to_string(),
                                MicroAction::Discard(_) => "discard".to_string(),
                            },
                            intent,
                            predicted: plan.predicted.as_ref().map(|prediction| prediction.score),
                            p_clear: plan.p_clear,
                            expected_cash: plan.expected_cash,
                            config: micro_config.clone(),
                            outcome: MicroOutcome {
                                cleared_blind: applied.cleared,
                                lost_run: applied.lost,
                                score_delta: (!applied.cleared && !applied.lost)
                                    .then_some(applied.actual_score),
                                money_delta: applied.actual_money,
                                margin,
                            },
                        };
                        *state = applied.after;
                        Ok(Some(micro))
                    }
                    Ok(Err(error)) => {
                        record_failure(
                            &mut summary,
                            config,
                            meta(state),
                            state,
                            Some(&plan),
                            error.kind(),
                            error.message(),
                        );
                        Err(error.message().to_string())
                    }
                    Err(payload) => {
                        let message = format!("applying plan panicked: {}", panic_message(payload));
                        record_failure(
                            &mut summary,
                            config,
                            meta(state),
                            state,
                            Some(&plan),
                            "panic",
                            &message,
                        );
                        Err(message)
                    }
                }
            };
            let logging = transition_logger.as_mut().map(|logger| RunLogging {
                logger,
                run_id,
                seed,
            });
            match &search {
                Some(search) => play_run_searched(
                    &mut game,
                    &run_config,
                    &macros,
                    exploration,
                    logging,
                    search,
                    &mut blind_step,
                ),
                None => play_run_logged(
                    &mut game,
                    &run_config,
                    &macros,
                    exploration,
                    logging,
                    &mut blind_step,
                ),
            }
        };

        match outcome {
            Ok(outcome) => {
                summary.run_antes.push(outcome.final_ante);
                summary.run_ends.push((outcome.final_ante, outcome.end));
                summary.run_time += outcome.elapsed;
                summary.run_decisions += outcome.steps;
                summary.run_shops += outcome.shops;
                summary.macro_counts.merge(outcome.macro_counts);
                summary.money_total += outcome.money as u64;
                summary.money_cases += 1;
                if outcome.shops > 0 {
                    summary.reached_shop += 1;
                }
                let end = match outcome.end {
                    RunEnd::Win => {
                        summary.wins += 1;
                        summary.win_antes.push(outcome.final_ante);
                        "win"
                    }
                    RunEnd::Lose => {
                        summary.losses += 1;
                        "loss"
                    }
                    RunEnd::StepCap => {
                        record_failure(
                            &mut summary,
                            config,
                            meta(&game),
                            &game,
                            None,
                            "invalid-plan",
                            "full run did not terminate within the step cap",
                        );
                        "step-cap"
                    }
                };
                println!(
                    "run {index}: {end}, ante {}, ${}, shops {}, steps {}, {:.2}s, macro [{}]",
                    outcome.final_ante,
                    outcome.money,
                    outcome.shops,
                    outcome.steps,
                    outcome.elapsed.as_secs_f64(),
                    macro_summary(outcome.macro_counts)
                );
                if let Some(path) = save_fixture {
                    let should_save = outcome.end == RunEnd::Win || save_fixture_ante.is_some();
                    match (should_save, save_snapshot.take()) {
                        (true, Some(snapshot)) => {
                            if let Err(error) = write_saved_fixture(
                                path,
                                &fixture_name(path),
                                seed,
                                config.ante_cap,
                                snapshot,
                                outcome.final_ante,
                            ) {
                                return Err(boxed(format!(
                                    "save fixture {}: {error}",
                                    path.display()
                                )));
                            } else {
                                println!(
                                    "saved fixture {} at ante {}",
                                    path.display(),
                                    outcome.final_ante
                                );
                            }
                        }
                        (true, None) => println!(
                            "save-fixture: run ended before reaching ante {save_ante}; nothing written"
                        ),
                        (false, _) => {}
                    }
                }
                if outcome.end != RunEnd::StepCap {
                    summary.ok += 1;
                }
            }
            Err(RunError::BlindFailed(_)) => {
                // The blind step already recorded its own failure.
            }
            Err(error) => {
                record_failure(
                    &mut summary,
                    config,
                    meta(&game),
                    &game,
                    None,
                    "apply",
                    &error.to_string(),
                );
            }
        }

        progress(&summary, total);
    }

    Ok(summary)
}

fn macro_summary(counts: MacroCounts) -> String {
    counts
        .entries()
        .iter()
        .map(|(name, count)| format!("{name}={count}"))
        .chain(std::iter::once(format!("total={}", counts.total())))
        .collect::<Vec<_>>()
        .join(" ")
}

fn run_blind(
    config: &BenchConfig,
    micro: &Micro,
    campaign_seed: u64,
) -> Result<Summary, Box<dyn Error + Send + Sync>> {
    let mut summary = Summary {
        mode: "blind",
        ..Summary::default()
    };
    let total = config.cases;

    for index in 0..total {
        let case = generate_case(config, campaign_seed, index).map_err(boxed)?;
        summary.cases += 1;
        let meta = case.meta;
        let mut state = case.game;
        let mut failed = false;
        let mut cleared = false;
        let mut lost = false;

        for _step in 0..MAX_BLIND_STEPS {
            match &state.stage {
                Stage::Blind(_) => {
                    let start = Instant::now();
                    let decision = catch_unwind(AssertUnwindSafe(|| micro.decide(&state)));
                    summary.latencies.push(start.elapsed());
                    let plan = match decision {
                        Ok(plan) => plan,
                        Err(payload) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &state,
                                None,
                                "panic",
                                &format!("decide panicked: {}", panic_message(payload)),
                            );
                            break;
                        }
                    };
                    let outcome =
                        catch_unwind(AssertUnwindSafe(|| apply_and_validate(&state, &plan)));
                    match outcome {
                        Ok(Ok(applied)) => {
                            cleared = applied.cleared;
                            lost = applied.lost;
                            state = applied.after;
                            if cleared || lost {
                                break;
                            }
                        }
                        Ok(Err(error)) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &state,
                                Some(&plan),
                                error.kind(),
                                error.message(),
                            );
                            break;
                        }
                        Err(payload) => {
                            failed = true;
                            record_failure(
                                &mut summary,
                                config,
                                meta,
                                &state,
                                Some(&plan),
                                "panic",
                                &format!("applying plan panicked: {}", panic_message(payload)),
                            );
                            break;
                        }
                    }
                }
                Stage::PostBlind() => {
                    cleared = true;
                    break;
                }
                Stage::End(_) => {
                    lost = true;
                    break;
                }
                Stage::Shop() => break,
                other => {
                    failed = true;
                    record_failure(
                        &mut summary,
                        config,
                        meta,
                        &state,
                        None,
                        "invalid-plan",
                        &format!("unexpected stage {other:?}"),
                    );
                    break;
                }
            }
        }

        if !failed && !cleared && !lost {
            failed = true;
            record_failure(
                &mut summary,
                config,
                meta,
                &state,
                None,
                "invalid-plan",
                "blind did not terminate within the step cap",
            );
        }

        if !failed {
            if cleared {
                summary.clears += 1;
            } else if lost {
                summary.losses += 1;
            }
        }

        if !failed {
            summary.ok += 1;
        }
        progress(&summary, total);
    }

    Ok(summary)
}

// ---------------------------------------------------------------------------
// Replay
// ---------------------------------------------------------------------------

fn load_replay_state(record: &JsonValue) -> Result<Game, String> {
    let value = record
        .get("state")
        .ok_or_else(|| "replay file has no state".to_string())?;
    let source = match value {
        JsonValue::String(source) => source.clone(),
        other => serde_json::to_string(other)
            .map_err(|error| format!("serialize replay state: {error}"))?,
    };
    Game::from_json(&source).map_err(|error| format!("parse replay state: {error}"))
}

fn replay_failure(path: &Path, micro: &Micro) -> Result<bool, Box<dyn Error + Send + Sync>> {
    let source =
        fs::read_to_string(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let record: JsonValue = serde_json::from_str(&source)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let game = load_replay_state(&record).map_err(boxed)?;
    let stored_plan = record
        .get("plan")
        .filter(|value| !value.is_null())
        .map(plan_from_json)
        .transpose()
        .map_err(boxed)?;

    println!(
        "replay {}: kind={} case={} seed={} ante={} blind={} boss={} target={}",
        path.display(),
        record
            .get("kind")
            .and_then(JsonValue::as_str)
            .unwrap_or("?"),
        record.get("case").and_then(JsonValue::as_u64).unwrap_or(0),
        record
            .get("campaign_seed")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        record
            .get("virtual_ante")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        record
            .get("blind")
            .and_then(JsonValue::as_str)
            .unwrap_or("?"),
        record
            .get("boss")
            .and_then(JsonValue::as_str)
            .unwrap_or("?"),
        record
            .get("target")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0)
    );
    println!(
        "  hand: {}",
        game.available
            .cards()
            .iter()
            .map(card_display)
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "  jokers: {}",
        game.jokers
            .iter()
            .map(|joker| format!("{}#{}", joker.id(), joker.instance_id()))
            .collect::<Vec<_>>()
            .join(", ")
    );

    let fresh = catch_unwind(AssertUnwindSafe(|| micro.decide(&game)));
    let fresh_plan = match fresh {
        Ok(plan) => {
            println!("  fresh plan: {}", plan_signature(&plan));
            Some(plan)
        }
        Err(payload) => {
            println!("  fresh decide panicked: {}", panic_message(payload));
            None
        }
    };
    let stored_signature = stored_plan.as_ref().map(plan_signature);

    let plan = fresh_plan.or(stored_plan);
    let Some(plan) = plan else {
        println!("  no plan to replay");
        return Ok(false);
    };
    if let Some(stored_signature) = stored_signature
        && stored_signature != plan_signature(&plan)
    {
        println!("  note: stored plan differs; replaying with the current planner");
    }

    match catch_unwind(AssertUnwindSafe(|| apply_and_validate(&game, &plan))) {
        Ok(Ok(outcome)) => {
            println!(
                "  replay clean: sim scored {} / {:+#} (cleared={}, lost={})",
                outcome.actual_score, outcome.actual_money, outcome.cleared, outcome.lost
            );
            Ok(true)
        }
        Ok(Err(error)) => {
            println!("  replay FAILED: {}: {}", error.kind(), error.message());
            Ok(false)
        }
        Err(payload) => {
            println!("  replay panicked: {}", panic_message(payload));
            Ok(false)
        }
    }
}

fn replay_mismatch(path: &Path, micro: &Micro) -> Result<(), Box<dyn Error + Send + Sync>> {
    let source =
        fs::read_to_string(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let record: JsonValue = serde_json::from_str(&source)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;

    let raw = record
        .get("raw_before")
        .filter(|value| !value.is_null())
        .ok_or_else(|| {
            boxed(format!(
                "{} has no raw_before; it was written by an older binary",
                path.display()
            ))
        })?;
    let before =
        parse_gamestate(raw.clone()).map_err(|error| format!("parse raw_before: {error}"))?;
    let plan_value = record
        .get("plan")
        .filter(|value| !value.is_null())
        .ok_or_else(|| boxed("capture has no plan".to_string()))?;
    let plan = plan_from_json(plan_value).map_err(boxed)?;

    let captured_prediction = record.get("predicted_score").and_then(JsonValue::as_f64);
    let captured_live_actual = record.get("actual_score").and_then(JsonValue::as_f64);
    let captured_money = record.get("actual_money").and_then(JsonValue::as_i64);

    println!(
        "replay-mismatch {}: blind={:?} boss={:?} target={} score={} ante={:?} round={}",
        path.display(),
        before.blind,
        before.current_boss,
        before.required_score(),
        before.score,
        before.ante_current,
        before.round
    );
    println!(
        "  jokers: {}",
        before
            .jokers
            .iter()
            .map(|joker| format!("{}#{} {:?}", joker.id(), joker.instance_id(), joker.state()))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "  hand: {}",
        before
            .available
            .cards()
            .iter()
            .map(card_display)
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("  captured plan: {}", plan_signature(&plan));
    let current_evaluation = evaluate_plan(&before, &plan);
    if let Some(evaluation) = &current_evaluation {
        println!(
            "  current evaluation: score {:.2} ({}..{}) / {:+.2}$",
            evaluation.score, evaluation.min_score, evaluation.max_score, evaluation.money_delta
        );
    }

    let sim = catch_unwind(AssertUnwindSafe(|| apply_plan_only(&before, &plan)));
    let mut sim_prediction_error = None;
    let sim_actual = match sim {
        Ok(Ok(outcome)) => {
            println!(
                "  sim: score {} / {:+#} (cleared={}, lost={})",
                outcome.actual_score, outcome.actual_money, outcome.cleared, outcome.lost
            );
            sim_prediction_error = prediction_mismatch(&plan, &outcome);
            if outcome.cleared {
                None
            } else {
                Some(outcome.actual_score)
            }
        }
        Ok(Err(error)) => {
            println!("  sim failed to apply the captured plan: {error}");
            None
        }
        Err(payload) => {
            println!("  sim panicked: {}", panic_message(payload));
            None
        }
    };
    if let Some(error) = &sim_prediction_error {
        println!("  sim does not reproduce the captured prediction: {error}");
    }

    if let Some(prediction) = captured_prediction {
        println!("  captured prediction: {prediction:.2}");
    }
    if let Some(actual) = captured_live_actual {
        println!(
            "  captured live actual: {actual} (money {:+})",
            captured_money.unwrap_or(0)
        );
    }

    let fresh = catch_unwind(AssertUnwindSafe(|| micro.decide(&before)));
    match fresh {
        Ok(fresh_plan) => {
            println!("  fresh plan: {}", plan_signature(&fresh_plan));
            if let Some(prediction) = &fresh_plan.predicted {
                println!("  fresh prediction: {:.2}", prediction.score);
            }
        }
        Err(payload) => {
            println!("  fresh decide panicked: {}", panic_message(payload));
        }
    }

    let sim_matches_prediction = captured_prediction
        .zip(sim_actual)
        .is_some_and(|(prediction, sim)| score_delta_matches(before.score, prediction, sim));
    match (sim_actual, captured_live_actual) {
        (Some(sim), Some(live)) if sim == live && sim_matches_prediction => {
            println!(
                "  verdict: simulator matches both the capture and live; the capture looks stale"
            );
        }
        (Some(sim), Some(live)) if sim == live => {
            println!(
                "  verdict: simulator reproduces the live score; the captured plan prediction was wrong (planner-side)"
            );
        }
        (Some(_sim), Some(live)) if sim_matches_prediction => {
            println!(
                "  verdict: simulator reproduces the captured prediction; live scored {live} (fidelity gap)"
            );
        }
        (Some(sim), Some(live)) => {
            let live_in_current_range = current_evaluation.as_ref().is_some_and(|evaluation| {
                (evaluation.triggers > 0 || !evaluation.exact)
                    && score_delta_in_range(
                        before.score,
                        live,
                        evaluation.min_score,
                        evaluation.max_score,
                    )
            });
            if live_in_current_range {
                println!(
                    "  verdict: live {live} is within the current plan range (probabilistic outcome)"
                );
            } else {
                println!(
                    "  verdict: simulator scored {sim}, live scored {live}; neither matches cleanly"
                );
            }
        }
        (None, _) => {
            println!(
                "  verdict: captured plan clears in the simulator; compare the captured prediction and live score above"
            );
        }
        _ => {}
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Live replay (opt-in)
// ---------------------------------------------------------------------------

fn live_ante_scaling(spec: &RestoreSpec) -> f64 {
    let base = ante_base(spec.ante);
    let multiplier = match spec.blind {
        Blind::Small => 1.0,
        Blind::Big => 1.5,
        Blind::Boss => boss_multiplier(spec.boss),
    };
    spec.target / (base * multiplier).max(1.0)
}

async fn live_call<P: Serialize>(
    bot: &BalatroBot,
    method: &str,
    params: P,
    timeout_secs: u64,
) -> Result<JsonValue, String> {
    match tokio::time::timeout(Duration::from_secs(timeout_secs), bot.call(method, params)).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(error.to_string()),
        Err(_) => Err(format!(
            "{method} timed out after {timeout_secs}s; the live client may be in a pack/tag state"
        )),
    }
}

fn restore_json(spec: &RestoreSpec) -> JsonValue {
    json!({
        "ante": spec.ante,
        "round": spec.round,
        "score": spec.score,
        "money": spec.money,
        "hands": spec.plays,
        "discards": spec.discards,
        "skips": spec.skips,
        "joker_slots": spec.joker_slots,
        "hand_size": spec.hand_size,
        "jokers": spec.jokers.iter().map(restore_joker_json).collect::<Vec<_>>(),
        "cards": spec.cards.iter().map(restore_card_json).collect::<Vec<_>>(),
        "deck": spec.deck.iter().map(restore_card_json).collect::<Vec<_>>(),
        "discard": spec.discard.iter().map(restore_card_json).collect::<Vec<_>>(),
        "only_hand": spec.only_hand,
        "blind_hands": spec.blind_hands,
        "hands_played": spec.hands_played,
        "hand_levels": spec.hand_levels.clone(),
    })
}

/// Translate plan indices from the captured hand to the restored live hand.
/// Card ids are preserved by restore; the fingerprint fallback covers older
/// clients that assign fresh ids.
fn map_hand_indices(
    source: &[Card],
    live: &[Card],
    indices: &[usize],
    label: &str,
) -> Result<Vec<usize>, String> {
    let mut used = vec![false; live.len()];
    let mut mapped = Vec::with_capacity(indices.len());
    for &index in indices {
        let card = source
            .get(index)
            .ok_or_else(|| format!("{label}: index {index} is outside the captured hand"))?;
        let mut found = live
            .iter()
            .enumerate()
            .find(|(position, candidate)| !used[*position] && candidate.id == card.id)
            .map(|(position, _)| position);
        if found.is_none() {
            found = live
                .iter()
                .enumerate()
                .find(|(position, candidate)| {
                    !used[*position]
                        && restore_card_fingerprint(candidate) == restore_card_fingerprint(card)
                })
                .map(|(position, _)| position);
        }
        let position = found.ok_or_else(|| {
            format!(
                "{label}: card {} (id {}) is missing from the restored hand",
                card_display(card),
                card.id
            )
        })?;
        used[position] = true;
        mapped.push(position);
    }
    Ok(mapped)
}

/// Older mismatch records lack the full `before` state. Their plan indices
/// refer to `hand_before`, which can be ordered differently from the parsed
/// `raw_before` hand used for restore. Translate the indices by card id.
fn remap_plan_to_hand_before(plan: &mut Plan, hand_before: &JsonValue, game: &Game) {
    let Some(entries) = hand_before.as_array() else {
        return;
    };
    let mut old_ids = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some(id) = entry.get("id").and_then(JsonValue::as_u64) else {
            return;
        };
        old_ids.push(id as usize);
    }
    let new_ids: Vec<usize> = game.available.cards().iter().map(|card| card.id).collect();
    if old_ids == new_ids {
        return;
    }
    let mut mapping = Vec::with_capacity(old_ids.len());
    for id in &old_ids {
        let Some(position) = new_ids.iter().position(|new_id| new_id == id) else {
            eprintln!(
                "live replay: captured hand id {id} is missing from the replay state; keeping plan indices"
            );
            return;
        };
        mapping.push(position);
    }
    let remap = |indices: &[usize]| -> Option<Vec<usize>> {
        indices
            .iter()
            .map(|index| mapping.get(*index).copied())
            .collect()
    };
    if let Some(fallback) = remap(&plan.fallback_play) {
        plan.fallback_play = fallback;
    }
    if let Some(order) = &plan.hand_order
        && let Some(mapped) = remap(order)
    {
        plan.hand_order = Some(mapped);
    }
}

fn same_card_identity(left: &Card, right: &Card) -> bool {
    restore_card_fingerprint(left) == restore_card_fingerprint(right)
}

fn restore_card_fingerprint(card: &Card) -> String {
    format!(
        "{}:{:?}:{:?}:{:?}:{}",
        card_display(card),
        card.enhancement,
        card.seal,
        card.edition,
        card.bonus_chips
    )
}

fn restore_joker_fingerprint(joker: &Jokers) -> String {
    format!(
        "{}:{:?}:{:?}:{:?}",
        joker.id(),
        joker.edition(),
        joker.stickers(),
        joker.state()
    )
}

fn diff_restore(expected: &Game, actual: &Game) -> Vec<String> {
    let mut diffs = Vec::new();
    if expected.ante_current != actual.ante_current {
        diffs.push(format!(
            "ante: expected {:?}, live {:?}",
            expected.ante_current, actual.ante_current
        ));
    }
    if expected.blind != actual.blind {
        diffs.push(format!(
            "blind: expected {:?}, live {:?}",
            expected.blind, actual.blind
        ));
    }
    if expected.current_boss != actual.current_boss {
        diffs.push(format!(
            "boss: expected {:?}, live {:?}",
            expected.current_boss, actual.current_boss
        ));
    }
    if expected.required_score() != actual.required_score() {
        diffs.push(format!(
            "target: expected {}, live {}",
            expected.required_score(),
            actual.required_score()
        ));
    }
    if expected.score != actual.score {
        diffs.push(format!(
            "score: expected {}, live {}",
            expected.score, actual.score
        ));
    }
    if expected.money != actual.money {
        diffs.push(format!(
            "money: expected {}, live {}",
            expected.money, actual.money
        ));
    }
    if expected.plays != actual.plays {
        diffs.push(format!(
            "hands left: expected {}, live {}",
            expected.plays, actual.plays
        ));
    }
    if expected.discards_remaining != actual.discards_remaining {
        diffs.push(format!(
            "discards left: expected {}, live {}",
            expected.discards_remaining, actual.discards_remaining
        ));
    }
    if expected.skips != actual.skips {
        diffs.push(format!(
            "skips: expected {}, live {}",
            expected.skips, actual.skips
        ));
    }

    let expected_hand: Vec<String> = expected
        .available
        .cards()
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    let actual_hand: Vec<String> = actual
        .available
        .cards()
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    if expected_hand != actual_hand {
        diffs.push(format!(
            "hand: expected {expected_hand:?}, live {actual_hand:?}"
        ));
    }
    let expected_deck: Vec<String> = expected
        .deck
        .cards()
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    let actual_deck: Vec<String> = actual
        .deck
        .cards()
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    if expected_deck != actual_deck {
        diffs.push(format!(
            "deck: expected {} cards {expected_deck:?}, live {} cards {actual_deck:?}",
            expected_deck.len(),
            actual_deck.len()
        ));
    }
    let expected_discard: Vec<String> = expected
        .discarded
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    let actual_discard: Vec<String> = actual
        .discarded
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    if expected_discard != actual_discard {
        diffs.push(format!(
            "discard: expected {} cards {expected_discard:?}, live {} cards {actual_discard:?}",
            expected_discard.len(),
            actual_discard.len()
        ));
    }
    if expected.mouth_only_hand.map(|rank| rank.scoring_rank())
        != actual.mouth_only_hand.map(|rank| rank.scoring_rank())
    {
        diffs.push(format!(
            "mouth only_hand: expected {:?}, live {:?}",
            expected.mouth_only_hand, actual.mouth_only_hand
        ));
    }
    if expected.hands_played_this_round != actual.hands_played_this_round {
        diffs.push(format!(
            "hands played this round: expected {}, live {}",
            expected.hands_played_this_round, actual.hands_played_this_round
        ));
    }
    let expected_played: HashSet<HandRank> = expected
        .hand_ranks_played_this_round()
        .iter()
        .map(|rank| rank.scoring_rank())
        .collect();
    let actual_played: HashSet<HandRank> = actual
        .hand_ranks_played_this_round()
        .iter()
        .map(|rank| rank.scoring_rank())
        .collect();
    if expected_played != actual_played {
        diffs.push(format!(
            "hand types played this round: expected {expected_played:?}, live {actual_played:?}"
        ));
    }
    if expected.current_boss == Some(BossBlind::Eye) || actual.current_boss == Some(BossBlind::Eye)
    {
        let expected_eye: HashSet<HandRank> = expected
            .eye_hands()
            .unwrap_or_else(|| expected.hand_ranks_played_this_round())
            .iter()
            .map(|rank| rank.scoring_rank())
            .collect();
        let actual_eye: HashSet<HandRank> = actual
            .eye_hands()
            .unwrap_or_else(|| actual.hand_ranks_played_this_round())
            .iter()
            .map(|rank| rank.scoring_rank())
            .collect();
        if expected_eye != actual_eye {
            diffs.push(format!(
                "The Eye hands: expected {expected_eye:?}, live {actual_eye:?}"
            ));
        }
    }
    for (index, (expected_card, actual_card)) in expected
        .available
        .cards()
        .iter()
        .zip(actual.available.cards().iter())
        .enumerate()
    {
        let expected_debuff = expected.is_card_debuffed(expected_card);
        let actual_debuff = actual.is_card_debuffed(actual_card);
        if expected_debuff != actual_debuff {
            diffs.push(format!(
                "hand[{index}] debuff: expected {expected_debuff}, live {actual_debuff}"
            ));
        }
    }

    let expected_jokers: Vec<String> = expected
        .jokers
        .iter()
        .map(restore_joker_fingerprint)
        .collect();
    let actual_jokers: Vec<String> = actual
        .jokers
        .iter()
        .map(restore_joker_fingerprint)
        .collect();
    if expected_jokers != actual_jokers {
        diffs.push(format!(
            "jokers: expected {expected_jokers:?}, live {actual_jokers:?}"
        ));
    }

    for rank in HandRank::iter().filter(|rank| *rank != HandRank::RoyalFlush) {
        let expected_level = expected.planetarium.level(rank);
        let actual_level = actual.planetarium.level(rank);
        if (
            expected_level.level,
            expected_level.chips,
            expected_level.mult,
            expected_level.plays,
        ) != (
            actual_level.level,
            actual_level.chips,
            actual_level.mult,
            actual_level.plays,
        ) {
            diffs.push(format!(
                "{} level: expected {:?}, live {:?}",
                hand_rank_live_name(rank),
                expected_level,
                actual_level
            ));
        }
    }

    diffs
}

async fn live_replay(
    config: &BenchConfig,
    micro: &Micro,
    game: &Game,
    plan: Option<Plan>,
    source: &str,
) -> Result<bool, Box<dyn Error + Send + Sync>> {
    if game.score >= game.required_score() {
        return Err(boxed(format!(
            "state is already cleared (score {} >= target {}); restore would race round evaluation",
            game.score,
            game.required_score()
        )));
    }
    if game.plays == 0 {
        return Err(boxed(
            "state has no hands left; restore would race round evaluation".to_string(),
        ));
    }
    let spec = build_restore_spec(game).map_err(boxed)?;
    let plan = match plan {
        Some(plan) => plan,
        None => micro.decide(game),
    };

    println!("live replay: {source}");
    println!(
        "  restore: ante {} round {} blind {:?} boss {} target {} score {} money {} hands {} discards {}",
        spec.ante,
        spec.round,
        spec.blind,
        spec.boss.id(),
        spec.target,
        spec.score,
        spec.money,
        spec.plays,
        spec.discards
    );
    println!(
        "  hand: {}",
        game.available
            .cards()
            .iter()
            .map(card_display)
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "  jokers: {}",
        game.jokers
            .iter()
            .map(|joker| format!("{}#{}", joker.id(), joker.instance_id()))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  plan: {}", plan_signature(&plan));

    println!(
        "  run seed: {}",
        game.seed_str.as_deref().unwrap_or("<none; boss forced>")
    );

    let bot = BalatroBot::new(&config.live.host, config.live.port);
    bot.health().await.map_err(|error| {
        format!(
            "live client unavailable at {}:{}: {error}",
            config.live.host, config.live.port
        )
    })?;

    bot.start_run_seeded("WHITE", "RED", game.seed_str.as_deref())
        .await
        .map_err(|error| format!("start live run: {error}"))?;
    let scaling = live_ante_scaling(&spec);
    bot.set(json!({
        "ante": spec.ante,
        "round": spec.round,
        "ante_scaling": scaling,
        "boss": spec.boss.id(),
    }))
    .await
    .map_err(|error| format!("set live blind/target: {error}"))?;

    // A save/load rebuilds the blind-select panes from the saved ante/boss
    // choices. Without it force_blind can select the old random boss pane.
    let saved = live_call(&bot, "save", json!({ "path": config.live.temp_save }), 15).await;
    match saved {
        Ok(_) => {
            if let Err(error) =
                live_call(&bot, "load", json!({ "path": config.live.temp_save }), 30).await
            {
                eprintln!(
                    "live replay: save/load blind refresh failed: {error}; continuing with the seeded/forced choice"
                );
            }
        }
        Err(error) => eprintln!(
            "live replay: save/load blind refresh failed: {error}; continuing with the seeded/forced choice"
        ),
    }

    live_call(
        &bot,
        "force_blind",
        json!({
            "blind": format!("{:?}", spec.blind),
            "boss": spec.boss.id(),
        }),
        20,
    )
    .await
    .map_err(|error| format!("force_blind failed: {error}"))?;
    let selected = bot
        .get_gamestate()
        .await
        .map_err(|error| format!("parse forced live blind: {error}"))?;
    if !matches!(selected.stage, Stage::Blind(_)) {
        return Err(boxed(format!(
            "force_blind left stage {:?}, expected Blind",
            selected.stage
        )));
    }

    live_call(&bot, "restore", restore_json(&spec), 30)
        .await
        .map_err(|error| format!("restore endpoint failed: {error}"))?;
    let before = bot
        .get_gamestate()
        .await
        .map_err(|error| format!("parse restored live state: {error}"))?;

    let diffs = diff_restore(game, &before);
    if diffs.is_empty() {
        println!("  restore clean");
    } else {
        println!("  restore diff:");
        for diff in &diffs {
            println!("    {diff}");
        }
    }

    let raw_before = bot.get_raw_gamestate().await.unwrap_or(JsonValue::Null);
    if let Some(order) = &plan.joker_order {
        bot.rearrange_jokers(order)
            .await
            .map_err(|error| format!("rearrange live jokers {order:?}: {error}"))?;
    }

    // The plan's indices refer to the captured hand. Restore preserves that
    // order and the card ids, but map explicitly so a reordered restore can
    // never play different cards from the plan.
    let source_hand = game.available.cards();
    let live_hand = before.available.cards();
    let mapped_fallback = map_hand_indices(&source_hand, &live_hand, &plan.fallback_play, "play")?;
    let mapped_hand_order = match &plan.hand_order {
        Some(order) => Some(map_hand_indices(
            &source_hand,
            &live_hand,
            order,
            "hand order",
        )?),
        None => None,
    };

    let mut hand_rearranged = false;
    if let Some(order) = &mapped_hand_order {
        if order.len() != live_hand.len() {
            return Err(boxed(format!(
                "hand order has {} entries for a {}-card restored hand",
                order.len(),
                live_hand.len()
            )));
        }
        match bot.rearrange_hand(order).await {
            Ok(_) => {
                // Confirm the live hand now starts with the planned cards
                // before committing to the play.
                let checked = bot
                    .get_gamestate()
                    .await
                    .map_err(|error| format!("parse rearranged live hand: {error}"))?;
                let checked_hand = checked.available.cards();
                let expected: Vec<usize> = order.iter().take(plan.play_count).copied().collect();
                for (position, &source_index) in expected.iter().enumerate() {
                    if position >= checked_hand.len()
                        || !same_card_identity(&source_hand[source_index], &checked_hand[position])
                    {
                        return Err(boxed(format!(
                            "live hand rearrange did not put {} at position {position}",
                            card_display(&source_hand[source_index])
                        )));
                    }
                }
                hand_rearranged = true;
            }
            Err(error) => {
                eprintln!("live replay: hand rearrange failed: {error}; using mapped indices");
            }
        }
    }

    let before_score = before.score;
    let before_money = before.money as i64;
    let after = match &plan.action {
        MicroAction::Play => {
            let indices: Vec<usize> = if hand_rearranged {
                (0..plan.play_count).collect()
            } else {
                mapped_fallback.clone()
            };
            println!("  live action: play {indices:?}");
            bot.play_hand(&indices)
                .await
                .map_err(|error| format!("live play {indices:?}: {error}"))?
        }
        MicroAction::Discard(indices) => {
            let indices = map_hand_indices(&source_hand, &live_hand, indices, "discard")?;
            println!("  live action: discard {indices:?}");
            bot.discard_hand(&indices)
                .await
                .map_err(|error| format!("live discard {indices:?}: {error}"))?
        }
    };

    let live_cleared = matches!(after.stage, Stage::PostBlind());
    let live_lost = matches!(after.stage, Stage::End(_));
    let live_score = after.score - before_score;
    let live_money = after.money as i64 - before_money;

    let sim_outcome = match catch_unwind(AssertUnwindSafe(|| apply_plan_only(&before, &plan))) {
        Ok(Ok(outcome)) => Ok(outcome),
        Ok(Err(error)) => Err(error.to_string()),
        Err(payload) => Err(format!("sim panicked: {}", panic_message(payload))),
    };
    let evaluation = evaluate_plan(game, &plan);

    let mut comparison = None;
    match &plan.action {
        MicroAction::Play => match &sim_outcome {
            Err(error) => comparison = Some(format!("sim apply failed: {error}")),
            Ok(sim) => {
                if sim.cleared != live_cleared || sim.lost != live_lost {
                    comparison = Some(format!(
                        "sim cleared={} lost={}, live cleared={live_cleared} lost={live_lost}",
                        sim.cleared, sim.lost
                    ));
                } else if !live_cleared {
                    if let Some(eval) = &evaluation {
                        let score_ok = if eval.exact && eval.triggers == 0 {
                            score_delta_matches(before.score, eval.score, live_score)
                        } else {
                            score_delta_in_range(
                                before.score,
                                live_score,
                                eval.min_score,
                                eval.max_score,
                            )
                        };
                        let money_ok = (!eval.exact || eval.triggers > 0)
                            || (eval.money_delta - live_money as f64).abs() < 1e-6;
                        if !score_ok || !money_ok {
                            comparison = Some(format!(
                                "current eval {:.2} ({}..{}) / {:+.2}$, live {live_score} / {live_money:+}",
                                eval.score, eval.min_score, eval.max_score, eval.money_delta
                            ));
                        }
                    } else if sim.actual_score != live_score || sim.actual_money != live_money {
                        comparison = Some(format!(
                            "sim {} / {:+}, live {live_score} / {live_money:+}",
                            sim.actual_score, sim.actual_money
                        ));
                    }
                }
            }
        },
        MicroAction::Discard(_) => match &sim_outcome {
            Err(error) => comparison = Some(format!("sim discard failed: {error}")),
            Ok(sim) => {
                if sim.actual_score != live_score
                    || sim.actual_money != live_money
                    || sim.cleared != live_cleared
                    || sim.lost != live_lost
                {
                    comparison = Some(format!(
                        "sim discard {} / {:+}, live {live_score} / {live_money:+}",
                        sim.actual_score, sim.actual_money
                    ));
                }
            }
        },
    }

    if let Some(prediction) = &plan.predicted {
        println!("  stored plan prediction: {:.2}", prediction.score);
    }
    if let Some(eval) = &evaluation {
        println!(
            "  current eval: {:.2} ({}..{}, {:+.2}$)",
            eval.score, eval.min_score, eval.max_score, eval.money_delta
        );
        if let Some(prediction) = &plan.predicted
            && (prediction.score - eval.score).abs() > 1e-6
        {
            println!(
                "  note: stored plan prediction is historical; current evaluation is {:.2}",
                eval.score
            );
        }
    }
    if live_cleared {
        println!("  live: cleared the blind");
    } else if live_lost {
        println!("  live: lost the run");
    } else {
        println!("  live: score {live_score} / money {live_money:+}");
    }
    match &sim_outcome {
        Ok(outcome) => println!(
            "  sim (restored): score {} / money {:+} (cleared={}, lost={})",
            outcome.actual_score, outcome.actual_money, outcome.cleared, outcome.lost
        ),
        Err(error) => println!("  sim (restored) failed: {error}"),
    }

    let directory = PathBuf::from("target/bench_live_replays");
    let _ = fs::create_dir_all(&directory);
    let record = json!({
        "source": source,
        "restore_diff": diffs,
        "plan": plan_json(&plan),
        "stored_prediction": plan.predicted.as_ref().map(|prediction| json!({
            "score": prediction.score,
            "min_score": prediction.min_score,
            "max_score": prediction.max_score,
            "money": prediction.money_delta,
            "triggers": prediction.triggers,
        })),
        "current_evaluation": evaluation.as_ref().map(|evaluation| json!({
            "score": evaluation.score,
            "min_score": evaluation.min_score,
            "max_score": evaluation.max_score,
            "money": evaluation.money_delta,
            "triggers": evaluation.triggers,
        })),
        "live_actual": {
            "score": live_score,
            "money": live_money,
            "cleared": live_cleared,
            "lost": live_lost,
            "stage": format!("{:?}", after.stage),
        },
        "sim_actual": match &sim_outcome {
            Ok(outcome) => json!({
                "score": outcome.actual_score,
                "money": outcome.actual_money,
                "cleared": outcome.cleared,
                "lost": outcome.lost,
            }),
            Err(error) => json!({ "error": error }),
        },
        "comparison": comparison.clone(),
        "restore": restore_json(&spec),
        "before": serde_json::to_value(&before)
            .map_err(|error| format!("serialize restored live state: {error}"))?,
        "raw_before": raw_before,
    });
    let pretty = serde_json::to_string_pretty(&record)
        .map_err(|error| format!("serialize live replay: {error}"))?;
    let path = directory.join("latest.json");
    if let Err(error) = fs::write(&path, &pretty) {
        eprintln!("live replay: failed to write {}: {error}", path.display());
    } else {
        println!("  capture: {}", path.display());
    }

    let matched = comparison.is_none();
    if let Some(message) = comparison {
        println!("  live replay MISMATCH: {message}");
    } else {
        println!("  live replay matched");
    }
    Ok(matched)
}

fn load_bench_replay(
    path: &Path,
) -> Result<(Game, Option<Plan>, JsonValue), Box<dyn Error + Send + Sync>> {
    let source =
        fs::read_to_string(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let record: JsonValue = serde_json::from_str(&source)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let game = load_replay_state(&record).map_err(boxed)?;
    let mut plan = record
        .get("plan")
        .filter(|value| !value.is_null())
        .map(plan_from_json)
        .transpose()
        .map_err(boxed)?;
    if record
        .get("before")
        .filter(|value| !value.is_null())
        .is_none()
        && let Some(hand_before) = record.get("hand_before")
        && let Some(plan) = &mut plan
    {
        remap_plan_to_hand_before(plan, hand_before, &game);
    }
    Ok((game, plan, record))
}

fn load_mismatch_replay(
    path: &Path,
) -> Result<(Game, Option<Plan>, JsonValue), Box<dyn Error + Send + Sync>> {
    let source =
        fs::read_to_string(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let record: JsonValue = serde_json::from_str(&source)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;

    let mut game = if record
        .get("state")
        .filter(|value| !value.is_null())
        .is_some()
    {
        load_replay_state(&record).map_err(boxed)?
    } else if let Some(before) = record.get("before").filter(|value| !value.is_null()) {
        let text = serde_json::to_string(before)
            .map_err(|error| format!("serialize captured before state: {error}"))?;
        Game::from_json(&text).map_err(|error| format!("parse captured before state: {error}"))?
    } else if let Some(raw) = record.get("raw_before").filter(|value| !value.is_null()) {
        parse_gamestate(raw.clone()).map_err(|error| format!("parse raw_before: {error}"))?
    } else {
        return Err(boxed(format!(
            "{} has no state, before, or raw_before",
            path.display()
        )));
    };

    // A captured `before` state serializes the engine's jokers, not the
    // client's transient debuff flags. When `raw_before` exists, use it for
    // the disabled-Joker set so live replay plans see the same Crimson Heart
    // choice as the capture.
    if record
        .get("state")
        .filter(|value| !value.is_null())
        .is_none()
        && let Some(raw) = record.get("raw_before").filter(|value| !value.is_null())
        && let Ok(live) = parse_gamestate(raw.clone())
    {
        game.set_debuffed_jokers(live.debuffed_joker_ids().clone());
        // `Game::from_json` built the effect registry before the overlay.
        game.register_jokers();
    }

    let plan = record
        .get("plan")
        .filter(|value| !value.is_null())
        .map(plan_from_json)
        .transpose()
        .map_err(boxed)?;
    Ok((game, plan, record))
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main_error(error: impl std::fmt::Display) -> ! {
    eprintln!("bench: {error}");
    std::process::exit(1)
}

#[tokio::main]
async fn main() {
    let cli = match parse_cli() {
        Ok(cli) => cli,
        Err(error) => main_error(error),
    };
    let mut config = match BenchConfig::load(&cli.config_path) {
        Ok(config) => config,
        Err(error) => main_error(error),
    };
    if let Some(seed) = cli.seed {
        config.seed = Some(seed);
    }
    if let Some(cases) = cli.cases {
        config.cases = cases;
    }
    if let Some(mode) = cli.mode {
        config.mode = mode;
    }
    if let Some(ante_cap) = cli.ante_cap {
        config.ante_cap = ante_cap;
    }
    if let Err(error) = apply_micro_flags(&cli, &mut config) {
        main_error(error);
    }
    if let Err(error) = config.validate() {
        main_error(error);
    }
    let configured_cases = config.cases;
    if let Err(error) = apply_run_seed_options(&cli, &mut config, cli.fixture.is_some()) {
        main_error(error);
    }
    if let Some(run_seed) = cli.run_seed {
        if cli.cases.is_none() && configured_cases != 1 {
            println!("run-seed: ignoring config cases={configured_cases}; playing one exact run");
        }
        if let Some(seed) = cli.seed {
            println!("run-seed: ignoring --seed {seed}; exact run seed is {run_seed}");
        }
    }

    pretty_env_logger::formatted_builder()
        .filter_level(LevelFilter::Warn)
        .parse_default_env()
        .init();

    let micro_config = match micro_config(&config) {
        Ok(config) => config,
        Err(error) => main_error(error),
    };
    let deterministic = budgets_unlimited(&micro_config);
    let micro = Micro::with_config(micro_config.clone());

    if let Some(path) = &cli.search_fixture {
        let fixture = match RunFixture::load(path) {
            Ok(fixture) => fixture,
            Err(error) => main_error(error),
        };
        let rollouts = cli
            .search_rollouts
            .unwrap_or(SearchConfig::default().rollouts_per_action);
        let search_config = build_search_config(&cli, rollouts);
        match run_search_fixture(&fixture, &micro, search_config) {
            Ok(SearchFixtureResult::Searched(decision)) => {
                println!(
                    "search-fixture: chosen {:?} after evaluating {} action(s)",
                    decision.chosen,
                    decision.stats.len()
                );
            }
            Ok(SearchFixtureResult::NoMacroActions { blind }) => {
                if blind {
                    println!("search-fixture: no search performed at a Blind start");
                }
            }
            Err(error) => main_error(error),
        }
        return;
    }

    let fixture = cli
        .fixture
        .as_ref()
        .map(|path| match RunFixture::load(path) {
            Ok(fixture) => fixture,
            Err(error) => main_error(error),
        });
    if fixture.is_some() && (cli.replay.is_some() || cli.replay_mismatch.is_some()) {
        main_error("--fixture cannot be combined with --replay or --replay-mismatch");
    }
    if fixture.is_some() && config.mode != BenchMode::Run {
        main_error("--fixture requires --mode run");
    }
    if fixture.is_some() && cli.seed.is_some() {
        main_error("--fixture cannot be combined with --seed; the fixture carries its seed");
    }
    if let Some(fixture) = &fixture {
        if let Some(cap) = cli.ante_cap
            && cap != fixture.cap
        {
            main_error(format!(
                "--ante-cap {cap} does not match fixture cap {}",
                fixture.cap
            ));
        }
        config.ante_cap = fixture.cap;
        // A fixture run is one run; repeating the same deterministic state
        // across cases only inflates counts.
        config.cases = 1;
    }
    if cli.seed_suite {
        if cli.seed.is_some() {
            main_error("--seed-suite cannot be combined with --seed");
        }
        if fixture.is_some() {
            main_error("--seed-suite cannot be combined with --fixture");
        }
        if config.mode != BenchMode::Run {
            main_error("--seed-suite requires --mode run");
        }
    }
    if cli.save_fixture.is_some() && config.mode != BenchMode::Run {
        main_error("--save-fixture requires --mode run");
    }
    if cli.save_fixture_ante.is_some() && cli.save_fixture.is_none() {
        main_error("--save-fixture-ante requires --save-fixture");
    }
    if cli.save_fixture_ante == Some(0) {
        main_error("--save-fixture-ante must be at least 1");
    }
    if cli.save_fixture.is_some() && cli.seed_suite {
        main_error("--save-fixture cannot be combined with --seed-suite");
    }
    if (cli.search_rollouts.is_some()
        || cli.search_extra_rollouts.is_some()
        || cli.search_keep_fraction.is_some()
        || cli.no_search_halving)
        && config.mode != BenchMode::Run
        && cli.search_fixture.is_none()
    {
        main_error("search rollout flags require --mode run or --search-fixture");
    }
    if cli.search_fixture.is_some() {
        if cli.fixture.is_some() {
            main_error("--search-fixture cannot be combined with --fixture");
        }
        if cli.replay.is_some() || cli.replay_mismatch.is_some() {
            main_error("--search-fixture cannot be combined with --replay or --replay-mismatch");
        }
        if cli.live {
            main_error("--search-fixture does not use the live client");
        }
        if cli.seed_suite {
            main_error("--search-fixture cannot be combined with --seed-suite");
        }
        if cli.log_transitions.is_some() {
            main_error("--search-fixture does not write transition records; use --mode run");
        }
        if cli.save_fixture.is_some() || cli.save_fixture_ante.is_some() {
            main_error("--search-fixture cannot be combined with --save-fixture");
        }
    }

    if let Some(path) = &cli.replay {
        if cli.live {
            let (game, stored_plan, _) = match load_bench_replay(path) {
                Ok(replay) => replay,
                Err(error) => main_error(error),
            };
            let fresh_plan = micro.decide(&game);
            if let Some(stored) = &stored_plan
                && plan_signature(stored) != plan_signature(&fresh_plan)
            {
                println!("stored plan differs from the current planner; replaying the fresh plan");
            }
            let matched = match live_replay(
                &config,
                &micro,
                &game,
                Some(fresh_plan),
                &path.display().to_string(),
            )
            .await
            {
                Ok(matched) => matched,
                Err(error) => main_error(error),
            };
            if !matched {
                std::process::exit(1);
            }
            return;
        }
        match replay_failure(path, &micro) {
            Ok(true) => return,
            Ok(false) => std::process::exit(1),
            Err(error) => main_error(error),
        }
    }
    if let Some(path) = &cli.replay_mismatch {
        let path = path
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_MISMATCH_PATH));
        if cli.live {
            let (game, plan, _) = match load_mismatch_replay(&path) {
                Ok(replay) => replay,
                Err(error) => main_error(error),
            };
            let matched = match live_replay(
                &config,
                &micro,
                &game,
                plan,
                &path.display().to_string(),
            )
            .await
            {
                Ok(matched) => matched,
                Err(error) => main_error(error),
            };
            if !matched {
                std::process::exit(1);
            }
            return;
        }
        let live_config = match live_micro_config(&config) {
            Ok(config) => config,
            Err(error) => main_error(error),
        };
        let live_micro = Micro::with_config(live_config);
        if let Err(error) = replay_mismatch(&path, &live_micro) {
            main_error(error);
        }
        return;
    }
    if cli.live {
        main_error("--live requires --replay <file> or --replay-mismatch [file]");
    }

    let exact_run_seed = cli.run_seed;
    let campaign_seed = exact_run_seed
        .or_else(|| fixture.as_ref().map(|fixture| fixture.seed))
        .or(config.seed)
        .unwrap_or_else(|| rand::rng().random::<u64>());
    let explore = cli.explore.unwrap_or(0.0);
    let search_config = cli
        .search_rollouts
        .map(|rollouts| build_search_config(&cli, rollouts));
    if cli.seed_suite {
        println!(
            "bench: mode={} seed-suite ({} seeds) cases={} config={}",
            config.mode.as_str(),
            SEED_SUITE.len(),
            config.cases,
            cli.config_path.display()
        );
    } else {
        println!(
            "bench: mode={} seed={} (0x{campaign_seed:x}) cases={} config={}",
            config.mode.as_str(),
            campaign_seed,
            config.cases,
            cli.config_path.display()
        );
    }
    if let Some(run_seed) = exact_run_seed {
        println!(
            "run-seed: exact new_run({run_seed}, ante cap {})",
            config.ante_cap
        );
    }
    println!("micro: {:?}", micro_config);
    println!("deterministic budgets: {deterministic}");
    if explore > 0.0 {
        println!("explore: epsilon={explore}");
    }
    if let Some(search) = &search_config {
        println!(
            "search: rollouts_per_action={} max_actions={} parallel={} crn={} fast_micro={} halving={}",
            search.rollouts_per_action,
            search.max_actions,
            search.parallel,
            search.common_random_numbers,
            search.fast_micro.is_some(),
            halving_label(search)
        );
    }
    if !deterministic {
        println!(
            "note: wall-clock Micro budgets are enabled; action sequences are not guaranteed bit-identical across runs"
        );
    }

    let mut failed = false;

    if cli.seed_suite {
        let mut aggregate = Summary {
            mode: "run",
            ante_cap: config.ante_cap,
            ..Summary::default()
        };
        for seed in SEED_SUITE {
            println!("seed suite: seed={seed} (0x{seed:x})");
            let summary = match run_runs(
                &config,
                &micro,
                seed,
                None,
                explore,
                search_config.clone(),
                cli.log_transitions.as_deref(),
                FixtureRun::default(),
            ) {
                Ok(summary) => summary,
                Err(error) => main_error(error),
            };
            summary.print();
            aggregate.merge(&summary);
        }
        println!("seed suite aggregate ({} seeds):", SEED_SUITE.len());
        aggregate.print();
        failed |= aggregate.fail_count() > 0;
    } else if config.cases > 0 {
        let summary = match config.mode {
            BenchMode::States => run_states(&config, &micro, campaign_seed, deterministic),
            BenchMode::Blind => run_blind(&config, &micro, campaign_seed),
            BenchMode::Run => run_runs(
                &config,
                &micro,
                campaign_seed,
                exact_run_seed,
                explore,
                search_config,
                cli.log_transitions.as_deref(),
                FixtureRun {
                    fixture: fixture.as_ref(),
                    save: cli.save_fixture.as_deref(),
                    save_ante: cli.save_fixture_ante,
                },
            ),
        };
        match summary {
            Ok(summary) => {
                failed |= summary.fail_count() > 0;
                summary.print();
            }
            Err(error) => main_error(error),
        }
    }

    if failed {
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use jimbo::engine::{macros::TransitionRecord, run::play_run};

    use super::*;

    fn card_fingerprint(card: &Card) -> String {
        format!(
            "{}:{:?}:{:?}:{:?}:{}",
            card_display(card),
            card.enhancement,
            card.seal,
            card.edition,
            card.bonus_chips
        )
    }

    fn joker_fingerprint(joker: &Jokers) -> String {
        format!(
            "{}:{:?}:{:?}:{:?}",
            joker.id(),
            joker.edition(),
            joker.stickers(),
            joker.state()
        )
    }

    fn case_fingerprint(case: &GeneratedCase) -> String {
        let game = &case.game;
        let hand: Vec<String> = game
            .available
            .cards()
            .iter()
            .map(card_fingerprint)
            .collect();
        let deck: Vec<String> = game.deck.cards().iter().map(card_fingerprint).collect();
        let discarded: Vec<String> = game.discarded.iter().map(card_fingerprint).collect();
        let jokers: Vec<String> = game.jokers.iter().map(joker_fingerprint).collect();
        format!(
            "ante={:?} blind={:?} boss={:?} target={} score={} money={} plays={} discards={} round={} hand={hand:?} deck={deck:?} discarded={discarded:?} jokers={jokers:?}",
            game.ante_current,
            game.blind,
            game.current_boss,
            game.required_score(),
            game.score,
            game.money,
            game.plays,
            game.discards_remaining,
            game.round
        )
    }

    #[test]
    fn generator_is_deterministic() {
        let config = BenchConfig::default();
        let first = generate_case(&config, 0xDEAD_BEEF, 7).expect("first case");
        let second = generate_case(&config, 0xDEAD_BEEF, 7).expect("second case");
        assert_eq!(case_fingerprint(&first), case_fingerprint(&second));
    }

    #[test]
    fn generated_states_are_well_formed() {
        let config = BenchConfig::default();
        for index in 0..25 {
            let case = generate_case(&config, 1234, index).expect("case");
            assert!(!case.game.available.cards().is_empty());
            assert!(matches!(case.game.stage, Stage::Blind(_)));
            assert!(case.game.blind.is_some());
            assert!(case.game.required_score() > 0.0);
            assert!(case.game.available.cards().len() <= 12);
            let mut ids = HashSet::new();
            for joker in &case.game.jokers {
                assert!(joker.instance_id() > 0);
                assert!(ids.insert(joker.instance_id()));
            }
        }
    }

    #[test]
    fn replay_round_trips_a_generated_case() {
        let config = BenchConfig::default();
        let case = generate_case(&config, 99, 3).expect("case");
        let micro = Micro::with_config(MicroConfig {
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
            ..MicroConfig::default()
        });
        let plan = micro.decide(&case.game);
        apply_and_validate(&case.game, &plan).expect("generated plan applies");

        let directory =
            std::env::temp_dir().join(format!("jimbo-bench-replay-{}", std::process::id()));
        let failure_config = BenchConfig {
            failures: directory.clone(),
            ..BenchConfig::default()
        };
        let path = write_failure(
            &failure_config,
            case.meta,
            &case.game,
            Some(&plan),
            "test",
            "synthetic replay fixture",
        )
        .expect("write failure");
        assert!(replay_failure(&path, &micro).expect("replay"));
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn restore_spec_covers_a_generated_case() {
        let config = BenchConfig::default();
        let case = generate_case(&config, 7, 1).expect("case");
        let spec = build_restore_spec(&case.game).expect("spec");

        assert_eq!(spec.ante, case.game.ante_current.as_usize());
        assert_eq!(spec.target, case.game.required_score());
        assert_eq!(spec.cards.len(), case.game.available.cards().len());
        assert_eq!(spec.deck.len(), case.game.deck.cards().len());
        assert_eq!(spec.discard.len(), case.game.discarded.len());
        assert_eq!(spec.jokers.len(), case.game.jokers.len());
        assert_eq!(spec.cards[0].id, case.game.available.cards()[0].id);
        assert_eq!(spec.hand_levels.as_object().expect("hand levels").len(), 12);

        let scaling = live_ante_scaling(&spec);
        let multiplier = match spec.blind {
            Blind::Small => 1.0,
            Blind::Big => 1.5,
            Blind::Boss => boss_multiplier(spec.boss),
        };
        let live_target = ante_base(spec.ante) * multiplier * scaling;
        assert!((live_target - spec.target).abs() <= 1.0);

        let json = restore_json(&spec);
        assert!(json.get("jokers").expect("jokers").is_array());
        assert!(json.get("cards").expect("cards").is_array());
        assert!(json.get("deck").expect("deck").is_array());
        assert!(json.get("discard").expect("discard").is_array());
        assert!(json.get("blind_hands").expect("blind hands").is_array());
        assert_eq!(
            json["cards"][0]["id"].as_u64(),
            Some(case.game.available.cards()[0].id as u64)
        );
        assert_eq!(edition_name(Edition::Polychrome), "POLYCHROME");
    }

    #[test]
    fn ante_base_uses_the_endless_formula() {
        assert_eq!(ante_base(8), 50_000.0);
        assert_eq!(ante_base(9), 110_000.0);
        assert_eq!(ante_base(10), 560_000.0);
        assert_eq!(ante_base(11), 7_200_000.0);
        assert_eq!(ante_base(12), 300_000_000.0);
        assert_eq!(ante_base(13), 47_000_000_000.0);
    }

    #[test]
    fn generated_targets_stay_finite_through_ante_38() {
        // Ante 15 is past u32 and ante 20 past u64; both must stay exact.
        assert!((ante_base(15) / 7.7e16 - 1.0).abs() < 1e-9);
        assert!(ante_base(20) > usize::MAX as f64);
        assert!((ante_base(20) / 4.3e43 - 1.0).abs() < 1e-6);

        // Boss multipliers stay finite through the last finite ante.
        for blind in [Blind::Small, Blind::Big, Blind::Boss] {
            let target = target_for(38, blind, BossBlind::VioletVessel);
            assert!(target.is_finite(), "ante 38 {blind:?} target: {target:e}");
            assert!(target > 0.0);
        }

        // Ante 39 overflows f64; infinity propagates rather than saturating.
        assert_eq!(ante_base(39), f64::INFINITY);
        assert!(target_for(39, Blind::Big, BossBlind::Wall).is_infinite());
    }

    #[test]
    fn full_run_terminates_within_the_step_cap() {
        let micro = Micro::with_config(MicroConfig {
            worlds: 1,
            recursive_depth: 0,
            search_budget_ms: None,
            joint_budget_ms: None,
            order_budget_ms: None,
            parallel: false,
            ..MicroConfig::default()
        });
        let run_config = RunConfig::new(1);

        let run = |seed: u64| {
            let mut game = new_run(seed, 1);
            play_run(
                &mut game,
                &run_config,
                &Macro::default(),
                |game, _intent| {
                    let plan = micro.decide(game);
                    let applied = apply_plan_only(game, &plan)
                        .map_err(|error| error.message().to_string())?;
                    *game = applied.after;
                    Ok(())
                },
            )
            .expect("full run")
        };

        let first = run(0x5EED_1234);
        assert!(matches!(first.end, RunEnd::Win | RunEnd::Lose));
        assert!(first.steps <= run_config.max_steps);
        assert!(first.steps > 0);
        assert_eq!(first.final_ante, 1);
        assert!(first.macro_counts.select_blind >= 1);
    }

    #[test]
    fn plan_indices_remap_by_card_id() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Spade);
        let source = vec![ace, king];
        let live = vec![king, ace];
        assert_eq!(
            map_hand_indices(&source, &live, &[0, 1], "play").expect("map"),
            vec![1, 0]
        );
    }

    #[test]
    fn restore_diff_is_empty_for_the_same_state() {
        let config = BenchConfig::default();
        let case = generate_case(&config, 11, 4).expect("case");
        assert!(diff_restore(&case.game, &case.game).is_empty());
    }

    #[test]
    fn plan_json_round_trips() {
        let plan = Plan {
            joker_order: Some(vec![2, 0, 1]),
            hand_order: Some(vec![3, 1, 0, 2]),
            action: MicroAction::Play,
            play_count: 2,
            fallback_play: vec![3, 1],
            predicted: Some(ScoreEvaluation {
                score: 123.0,
                money_delta: 2.0,
                min_score: 100.0,
                max_score: 140.0,
                triggers: 2,
                exact: false,
                jokers_after: Vec::new(),
            }),
            p_clear: Some(0.5),
            expected_cash: Some(7.0),
        };
        let json = plan_json(&plan);
        let parsed = plan_from_json(&json).expect("parse");
        assert_eq!(plan_signature(&plan), plan_signature(&parsed));
    }

    #[test]
    fn depth_metrics_respect_the_ante_cap() {
        let summary = Summary {
            ante_cap: 8,
            run_ends: vec![(8, RunEnd::Win), (8, RunEnd::Lose), (5, RunEnd::Lose)],
            ..Summary::default()
        };
        assert_eq!(summary.wins_at_ante(8), Some(1));
        assert_eq!(summary.reached_at_ante(8), Some(2));
        assert_eq!(summary.reached_at_ante(10), None);

        let above = Summary {
            ante_cap: 10,
            run_ends: vec![
                (10, RunEnd::Win),
                (9, RunEnd::Lose),
                (8, RunEnd::Lose),
                (7, RunEnd::Lose),
            ],
            ..Summary::default()
        };
        // Final ante above 8 means the ante-8 Boss was beaten.
        assert_eq!(above.wins_at_ante(8), Some(2));
        assert_eq!(above.reached_at_ante(10), Some(1));
        assert_eq!(above.reached_at_ante(15), None);

        let below = Summary {
            ante_cap: 5,
            ..Summary::default()
        };
        assert_eq!(below.wins_at_ante(8), None);
        assert_eq!(below.reached_at_ante(10), None);
    }

    #[test]
    fn depth_metrics_are_real_above_ante_ten() {
        // A high-cap fixture that wins at the cap reports real depth
        // probabilities for every cap it reaches and N/A past it.
        let summary = Summary {
            ante_cap: 15,
            run_ends: vec![(15, RunEnd::Win), (12, RunEnd::Lose), (10, RunEnd::Lose)],
            ..Summary::default()
        };
        assert_eq!(summary.reached_at_ante(10), Some(3));
        assert_eq!(summary.reached_at_ante(15), Some(1));
        assert_eq!(summary.reached_at_ante(20), None);
        assert_eq!(summary.wins_at_ante(8), Some(3));
    }

    #[test]
    fn summary_merge_accumulates_run_metrics() {
        let first = Summary {
            mode: "run",
            cases: 1,
            ok: 1,
            ante_cap: 8,
            wins: 1,
            run_antes: vec![8],
            run_ends: vec![(8, RunEnd::Win)],
            win_antes: vec![8],
            macro_counts: MacroCounts {
                select_blind: 2,
                ..MacroCounts::default()
            },
            ..Summary::default()
        };
        let second = Summary {
            mode: "run",
            cases: 1,
            ok: 1,
            ante_cap: 10,
            losses: 1,
            run_antes: vec![4],
            run_ends: vec![(4, RunEnd::Lose)],
            macro_counts: MacroCounts {
                select_blind: 3,
                ..MacroCounts::default()
            },
            ..Summary::default()
        };
        let mut merged = Summary::default();
        merged.merge(&first);
        merged.merge(&second);
        assert_eq!(merged.cases, 2);
        assert_eq!(merged.wins, 1);
        assert_eq!(merged.losses, 1);
        assert_eq!(merged.ante_cap, 10);
        assert_eq!(merged.run_ends, vec![(8, RunEnd::Win), (4, RunEnd::Lose)]);
        assert_eq!(merged.macro_counts.select_blind, 5);
        assert_eq!(merged.reached_at_ante(10), Some(0));
        assert_eq!(merged.reached_at_ante(15), None);
    }

    fn deterministic_run_config() -> BenchConfig {
        BenchConfig {
            mode: BenchMode::Run,
            cases: 1,
            ante_cap: 1,
            micro: MicroConfig {
                worlds: 1,
                recursive_depth: 0,
                search_budget_ms: None,
                joint_budget_ms: None,
                order_budget_ms: None,
                parallel: false,
                ..MicroConfig::default()
            },
            ..BenchConfig::default()
        }
    }

    fn transition_log_path(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!("jimbo-bench-{label}-{}.jsonl", std::process::id()))
    }

    fn read_transitions(path: &Path) -> Vec<TransitionRecord> {
        fs::read_to_string(path)
            .expect("read transition log")
            .lines()
            .map(|line| serde_json::from_str(line).expect("parse transition record"))
            .collect()
    }

    #[test]
    fn run_seed_plays_one_exact_logged_run() {
        let config = deterministic_run_config();
        let micro = Micro::with_config(config.micro.clone());
        let path = transition_log_path("exact-run-seed");
        let _ = fs::remove_file(&path);

        let summary = run_runs(
            &config,
            &micro,
            0xDEAD_BEEF,
            Some(3),
            0.0,
            None,
            Some(&path),
            FixtureRun::default(),
        )
        .expect("exact run");

        assert_eq!(summary.cases, 1);
        assert_eq!(summary.run_ends.len(), 1);
        let records = read_transitions(&path);
        assert!(!records.is_empty());
        assert!(
            records.iter().all(|record| record.run_id == "run-3"),
            "--run-seed logs a run-<seed> id"
        );
        assert!(
            records.iter().all(|record| record.seed == 3),
            "the campaign seed does not affect an exact run"
        );
        let terminal = records.last().expect("terminal record");
        assert!(terminal.done, "the last record is terminal");
        assert!(terminal.final_ante.is_some());
        assert!(terminal.end_reason.is_some());
        fs::remove_file(&path).expect("remove transition log");
    }

    #[test]
    fn campaign_runs_keep_case_seed_ids() {
        let config = deterministic_run_config();
        let micro = Micro::with_config(config.micro.clone());
        let campaign_seed = 0x5EED;
        let path = transition_log_path("campaign-run");
        let _ = fs::remove_file(&path);

        let summary = run_runs(
            &config,
            &micro,
            campaign_seed,
            None,
            0.0,
            None,
            Some(&path),
            FixtureRun::default(),
        )
        .expect("campaign run");

        assert_eq!(summary.cases, 1);
        let records = read_transitions(&path);
        assert!(!records.is_empty());
        assert!(
            records
                .iter()
                .all(|record| record.run_id == format!("{campaign_seed}-0")),
            "default campaigns keep <seed>-<index> run ids"
        );
        assert!(
            records
                .iter()
                .all(|record| record.seed == case_seed(campaign_seed, 0)),
            "default campaigns keep case-seed derivation"
        );
        fs::remove_file(&path).expect("remove transition log");
    }

    #[test]
    fn run_seed_requires_run_mode() {
        let cli = parse_cli_from(["--run-seed".to_string(), "3".to_string()]).expect("parse");
        let mut config = BenchConfig::default();
        let error = apply_run_seed_options(&cli, &mut config, false).expect_err("needs run mode");
        assert!(error.contains("--mode run"), "{error}");
    }

    #[test]
    fn run_seed_rejects_a_fixture() {
        let cli = parse_cli_from([
            "--run-seed".to_string(),
            "3".to_string(),
            "--mode".to_string(),
            "run".to_string(),
        ])
        .expect("parse");
        let mut config = BenchConfig {
            mode: BenchMode::Run,
            ..BenchConfig::default()
        };
        let error = apply_run_seed_options(&cli, &mut config, true).expect_err("needs no fixture");
        assert!(error.contains("--fixture"), "{error}");
    }

    #[test]
    fn run_seed_pins_one_case_and_rejects_an_explicit_size() {
        let explicit = parse_cli_from([
            "--run-seed".to_string(),
            "3".to_string(),
            "--mode".to_string(),
            "run".to_string(),
            "--cases".to_string(),
            "2".to_string(),
        ])
        .expect("parse");
        let mut config = BenchConfig {
            mode: BenchMode::Run,
            cases: 1000,
            ..BenchConfig::default()
        };
        let error =
            apply_run_seed_options(&explicit, &mut config, false).expect_err("rejects size");
        assert!(error.contains("--cases"), "{error}");

        let implicit = parse_cli_from([
            "--run-seed".to_string(),
            "3".to_string(),
            "--mode".to_string(),
            "run".to_string(),
        ])
        .expect("parse");
        apply_run_seed_options(&implicit, &mut config, false).expect("override config cases");
        assert_eq!(config.cases, 1);
    }

    #[test]
    fn same_seed_replays_the_action_sequence() {
        let config = deterministic_run_config();
        // A fresh process starts the card-id allocator at zero, so two
        // invocations of the same seed build identical ids. Inside one test
        // process the allocator is monotonic, so clone the same starting
        // state instead of calling `new_run` twice.
        let template = new_run(0x5EED, 1);
        let run = || {
            let micro = Micro::with_config(config.micro.clone());
            let mut game = template.clone();
            let mut sequence = Vec::new();
            let outcome = play_run(
                &mut game,
                &RunConfig::new(1),
                &Macro::default(),
                |state, _intent| {
                    let plan = micro.decide(state);
                    sequence.push(format!(
                        "{}|{:?}|{}",
                        state.ante_current.as_usize(),
                        state.stage,
                        plan_signature(&plan)
                    ));
                    let applied = apply_plan_only(state, &plan)
                        .map_err(|error| error.message().to_string())?;
                    *state = applied.after;
                    Ok(())
                },
            )
            .expect("run");
            (outcome, sequence)
        };

        let (first, first_sequence) = run();
        let (second, second_sequence) = run();
        assert_eq!(first.end, second.end);
        assert_eq!(first.final_ante, second.final_ante);
        assert_eq!(first.money, second.money);
        assert_eq!(first.steps, second.steps);
        assert_eq!(first.macro_counts, second.macro_counts);
        assert_eq!(first_sequence, second_sequence);
        assert!(!first_sequence.is_empty());
    }

    #[test]
    fn committed_endless_fixture_loads() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/engine/macros/fixtures/ante8_flush_five_endless10.json");
        let fixture = RunFixture::load(&path).expect("load endless fixture");
        assert_eq!(fixture.ante, 8);
        assert_eq!(fixture.cap, 10);
        assert!(matches!(fixture.game.stage, Stage::Blind(Blind::Boss)));
    }

    fn fixture_search_micro() -> Micro {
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

    fn fixture_search_config(rollouts: usize) -> SearchConfig {
        SearchConfig {
            rollouts_per_action: rollouts,
            max_actions: 8,
            max_steps: 2,
            parallel: false,
            fast_micro: Some(fast_micro_config()),
            successive_halving: Some(SuccessiveHalvingConfig {
                keep_fraction: 0.5,
                extra_rollouts: 2,
            }),
            ..SearchConfig::default()
        }
    }

    #[test]
    fn micro_fast_parses_and_applies_the_deterministic_profile() {
        let cli = parse_cli_from(["--micro-fast".to_string()]).expect("parse --micro-fast");
        assert!(cli.micro_fast);

        let mut config = BenchConfig::default();
        apply_micro_flags(&cli, &mut config).expect("apply flags");
        assert_eq!(config.micro, fast_micro_config());
        assert_eq!(config.micro.worlds, 2);
        assert_eq!(config.micro.recursive_depth, 0);
        assert_eq!(config.micro.search_budget_ms, None);
        assert_eq!(config.micro.joint_budget_ms, None);
        assert_eq!(config.micro.order_budget_ms, None);
        assert!(!config.micro.parallel);
        assert!(!config.quick, "--micro-fast clears quick");
        assert!(budgets_unlimited(&config.micro), "profile is deterministic");
    }

    #[test]
    fn micro_fast_overrides_a_config_file_quick() {
        let cli = parse_cli_from(["--micro-fast".to_string()]).expect("parse --micro-fast");
        let mut config = BenchConfig {
            quick: true,
            ..BenchConfig::default()
        };
        apply_micro_flags(&cli, &mut config).expect("apply flags");
        assert!(!config.quick);
        assert_eq!(config.micro, fast_micro_config());
        assert!(budgets_unlimited(&config.micro));
    }

    #[test]
    fn quick_and_micro_fast_are_mutually_exclusive() {
        let cli = parse_cli_from(["--quick".to_string(), "--micro-fast".to_string()])
            .expect("parse both flags");
        let mut config = BenchConfig::default();
        let error = apply_micro_flags(&cli, &mut config).expect_err("flags conflict");
        assert!(error.contains("--micro-fast"), "{error}");
        assert!(error.contains("--quick"), "{error}");
    }

    #[test]
    fn quick_still_applies_wall_clock_budgets() {
        let cli = parse_cli_from(["--quick".to_string()]).expect("parse --quick");
        let mut config = BenchConfig::default();
        apply_micro_flags(&cli, &mut config).expect("apply flags");
        assert!(config.quick);
        assert_eq!(config.micro.search_budget_ms, Some(100));
        assert_eq!(config.micro.joint_budget_ms, Some(100));
        assert_eq!(config.micro.order_budget_ms, Some(50));
        assert!(!budgets_unlimited(&config.micro));
    }

    #[test]
    fn search_cli_defaults_match_search_config_defaults() {
        let cli = Cli::default();
        let config = build_search_config(&cli, SearchConfig::default().rollouts_per_action);
        assert_eq!(config.rollouts_per_action, 2, "stage 1 is two rollouts");
        assert_eq!(
            config.successive_halving,
            Some(SuccessiveHalvingConfig {
                keep_fraction: 0.5,
                extra_rollouts: 2
            })
        );
        assert_eq!(halving_label(&config), "keep=0.50,extra=2");
    }

    #[test]
    fn no_search_halving_gives_every_action_stage_one_only() {
        let cli = Cli {
            no_search_halving: true,
            ..Cli::default()
        };
        let config = build_search_config(&cli, 4);
        assert_eq!(config.rollouts_per_action, 4);
        assert!(config.successive_halving.is_none());
        assert_eq!(halving_label(&config), "off");
    }

    #[test]
    fn search_halving_flags_override_defaults() {
        let cli = Cli {
            search_extra_rollouts: Some(3),
            search_keep_fraction: Some(0.25),
            ..Cli::default()
        };
        let config = build_search_config(&cli, 2);
        assert_eq!(
            config.successive_halving,
            Some(SuccessiveHalvingConfig {
                keep_fraction: 0.25,
                extra_rollouts: 3
            })
        );
    }

    #[test]
    fn search_fixture_evaluates_a_shop_state() {
        let mut game = new_run(0x5EED, 1);
        game.stage = Stage::Shop();
        game.money = 20;
        game.reroll_cost = 3;
        let fixture = RunFixture::from_game("shop-eval", 0x5EED, 1, game, "unit test");
        let result =
            run_search_fixture(&fixture, &fixture_search_micro(), fixture_search_config(1))
                .expect("search fixture");
        match result {
            SearchFixtureResult::Searched(decision) => {
                let legal = legal_macro_actions(&fixture.game);
                assert!(legal.contains(&decision.chosen));
                assert!(!decision.stats.is_empty());
                assert_eq!(decision.legal_action_count, legal.len());
                assert_eq!(
                    decision.ante_cap, 1,
                    "the fixture starts and caps at ante 1"
                );
                for stats in &decision.stats {
                    assert_eq!(stats.stage1_trials + stats.stage2_trials, stats.trials);
                    assert_eq!(
                        stats.game_wins, 0,
                        "a cap below the real win ante cannot record a game win"
                    );
                    assert_eq!(stats.game_win_lower_bound, 0.0);
                }
            }
            SearchFixtureResult::NoMacroActions { blind } => {
                panic!("expected a search decision, got no actions (blind={blind})")
            }
        }
    }

    #[test]
    fn search_fixture_reports_a_blind_start_without_searching() {
        let mut game = new_run(0xCAFE, 1);
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        let fixture = RunFixture::from_game("blind-eval", 0xCAFE, 1, game, "unit test");
        let result =
            run_search_fixture(&fixture, &fixture_search_micro(), fixture_search_config(1))
                .expect("blind fixture");
        assert!(matches!(
            result,
            SearchFixtureResult::NoMacroActions { blind: true }
        ));
    }

    #[test]
    fn committed_winning_fixtures_win() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let micro = Micro::with_config(MicroConfig {
            worlds: 1,
            recursive_depth: 0,
            search_budget_ms: None,
            joint_budget_ms: None,
            order_budget_ms: None,
            parallel: false,
            ..MicroConfig::default()
        });
        for name in ["ante8_flush_five_win", "ante8_baron_held_kings_win"] {
            let path = root
                .join("src/engine/macros/fixtures")
                .join(format!("{name}.json"));
            let fixture = RunFixture::load(&path)
                .unwrap_or_else(|error| panic!("load {}: {error}", path.display()));
            assert_eq!(fixture.cap, 8, "{name}");
            let mut game = fixture.game;
            let outcome = play_run(
                &mut game,
                &RunConfig::new(fixture.cap),
                &Macro::default(),
                |state, _intent| {
                    let plan = micro.decide(state);
                    let applied = apply_plan_only(state, &plan)
                        .map_err(|error| error.message().to_string())?;
                    *state = applied.after;
                    Ok(())
                },
            )
            .unwrap_or_else(|error| panic!("run {name}: {error}"));
            assert_eq!(outcome.end, RunEnd::Win, "{name}");
            assert_eq!(outcome.final_ante, 8, "{name}");
        }
    }
}
