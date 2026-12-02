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

mod cases;
mod cli;
mod config;
mod fixtures;
mod live;
mod modes;
mod plan;
mod replay;
mod report;
mod restore;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use jimbo::engine::{
    fixture::RunFixture, macros::SearchConfig, micro::Micro, run::DecisionCapture,
};
use log::LevelFilter;
use rand::RngExt;

use crate::{
    cli::{apply_run_seed_options, parse_cli},
    config::{
        BenchConfig, BenchMode, apply_micro_flags, budgets_unlimited, live_micro_config,
        micro_config,
    },
    fixtures::{DEFAULT_MISMATCH_PATH, FixtureRun, load_bench_replay, load_mismatch_replay},
    live::live_replay,
    modes::{
        SearchFixtureResult, build_search_config, halving_label, run_blind, run_runs,
        run_search_fixture, run_states,
    },
    plan::plan_signature,
    replay::{replay_failure, replay_mismatch},
    report::Summary,
};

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

fn main_error(error: impl std::fmt::Display) -> ! {
    eprintln!("bench: {error}");
    std::process::exit(1)
}

/// Stable FNV-1a hash used for the benchmark configuration fingerprint.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn git_output(args: &[&str], dir: &Path) -> String {
    Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn git_dirty(dir: &Path) -> &'static str {
    if git_output(&["status", "--porcelain"], dir).is_empty() {
        "clean"
    } else {
        "dirty"
    }
}

/// Run-time provenance: unlike the compile-time values, this reflects the
/// checkout the binary is actually launched from.
fn runtime_provenance() -> (String, &'static str, String, &'static str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sim = root.join("third_party").join("balatro-rs");
    (
        git_output(&["rev-parse", "--short", "HEAD"], root),
        git_dirty(root),
        git_output(&["rev-parse", "--short", "HEAD"], &sim),
        git_dirty(&sim),
    )
}

fn config_fingerprint(path: &Path, cli_debug: &str, micro_debug: &str) -> u64 {
    let mut hash = fnv1a(path.to_string_lossy().as_bytes());
    if let Ok(body) = std::fs::read(path) {
        for byte in body {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    for byte in cli_debug.as_bytes().iter().chain(micro_debug.as_bytes()) {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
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
    if let Some(deck) = cli.deck {
        config.deck = deck;
    }
    if let Some(stake) = cli.stake {
        config.stake = stake;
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
    if cli.save_decision_fixture.is_some() && cli.save_decision_step.is_none() {
        main_error("--save-decision-fixture requires --save-decision-step");
    }
    if cli.save_decision_step.is_some() && cli.save_decision_fixture.is_none() {
        main_error("--save-decision-step requires --save-decision-fixture");
    }
    if cli.save_decision_run.is_some() && cli.save_decision_fixture.is_none() {
        main_error("--save-decision-run requires --save-decision-fixture");
    }
    if (cli.save_decision_fixture.is_some()
        || cli.save_decision_step.is_some()
        || cli.save_decision_run.is_some())
        && config.mode != BenchMode::Run
    {
        main_error("decision fixture capture requires --mode run");
    }
    if cli.save_decision_run.is_some() && cli.log_transitions.is_none() {
        main_error("--save-decision-run requires --log-transitions");
    }
    if (cli.search_rollouts.is_some()
        || cli.search_extra_rollouts.is_some()
        || cli.search_keep_fraction.is_some()
        || cli.search_shadow
        || cli.search_hard_only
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
    let decision_capture = cli.save_decision_fixture.as_ref().map(|path| {
        let step = cli
            .save_decision_step
            .expect("--save-decision-fixture validation guarantees a step");
        Arc::new(DecisionCapture::new(
            step,
            cli.save_decision_run.clone(),
            path.clone(),
            format!("decision-step-{step}"),
        ))
    });
    let search_config = cli
        .search_rollouts
        .map(|rollouts| build_search_config(&cli, rollouts));
    if cli.seed_suite {
        println!(
            "bench: mode={} seed-suite ({} seeds) cases={} deck={:?} stake={:?} config={}",
            config.mode.as_str(),
            SEED_SUITE.len(),
            config.cases,
            config.deck,
            config.stake,
            cli.config_path.display()
        );
    } else {
        println!(
            "bench: mode={} seed={} (0x{campaign_seed:x}) cases={} deck={:?} stake={:?} config={}",
            config.mode.as_str(),
            campaign_seed,
            config.cases,
            config.deck,
            config.stake,
            cli.config_path.display()
        );
    }
    if let Some(run_seed) = exact_run_seed {
        println!(
            "run-seed: exact new_run_with_setup({run_seed}, ante cap {}) deck={:?} stake={:?}",
            config.ante_cap, config.deck, config.stake
        );
    }
    println!(
        "build: rev={} dirty={} sim_rev={} sim_dirty={} threads={} config_hash=0x{:016x}",
        env!("JIMBO_GIT_REV"),
        env!("JIMBO_GIT_DIRTY"),
        env!("JIMBO_SIM_REV"),
        env!("JIMBO_SIM_DIRTY"),
        std::thread::available_parallelism()
            .map(|threads| threads.get())
            .unwrap_or(0),
        config_fingerprint(
            &cli.config_path,
            &format!("{config:?}|{search_config:?}"),
            &format!("{micro_config:?}")
        )
    );
    let (rev, dirty, sim_rev, sim_dirty) = runtime_provenance();
    println!("runtime: rev={rev} dirty={dirty} sim_rev={sim_rev} sim_dirty={sim_dirty}");
    println!("micro: {:?}", micro_config);
    println!("deterministic budgets: {deterministic}");
    if explore > 0.0 {
        println!("explore: epsilon={explore}");
    }
    if let Some(search) = &search_config {
        println!(
            "search: rollouts_per_action={} max_actions={} parallel={} crn={} fast_micro={} halving={} shadow={} hard_only={}",
            search.rollouts_per_action,
            search.max_actions,
            search.parallel,
            search.common_random_numbers,
            search.fast_micro.is_some(),
            halving_label(search),
            search.shadow,
            search.hard_only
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
                decision_capture.clone(),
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
                decision_capture,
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
