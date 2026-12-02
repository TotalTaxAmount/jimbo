//! Campaign summary reporting and failure artifacts.

use std::{any::Any, fs, path::PathBuf, time::Duration};

use balatro_rs::game::Game;
use jimbo::engine::run::{MacroCounts, RunEnd};
use serde_json::{Value as JsonValue, json};

use crate::{cases::CaseMeta, config::BenchConfig, plan::plan_json};
use jimbo::engine::micro::Plan;

#[derive(Default)]
pub(super) struct Summary {
    pub(super) mode: &'static str,
    pub(super) cases: usize,
    pub(super) ok: usize,
    pub(super) invalid: usize,
    pub(super) mismatches: usize,
    pub(super) panics: usize,
    pub(super) setup_errors: usize,
    pub(super) clears: usize,
    pub(super) losses: usize,
    pub(super) reached_shop: usize,
    pub(super) money_total: u64,
    pub(super) money_cases: usize,
    pub(super) latencies: Vec<Duration>,
    pub(super) failures: Vec<PathBuf>,
    // Full-run metrics (`--mode run`).
    pub(super) wins: usize,
    pub(super) ante_cap: usize,
    pub(super) run_antes: Vec<usize>,
    /// `(final_ante, end)` for every completed run, including non-wins.
    pub(super) run_ends: Vec<(usize, RunEnd)>,
    pub(super) win_antes: Vec<usize>,
    /// Total decisions across completed runs (macro + Micro).
    pub(super) run_decisions: usize,
    /// Total shop visits across completed runs.
    pub(super) run_shops: usize,
    pub(super) macro_counts: MacroCounts,
    pub(super) run_time: Duration,
}

impl Summary {
    pub(super) fn fail_count(&self) -> usize {
        self.invalid + self.mismatches + self.panics
    }

    /// Accumulate another summary, used by the seed suite.
    pub(super) fn merge(&mut self, other: &Self) {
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

    pub(super) fn print(&self) {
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
    pub(super) fn wins_at_ante(&self, ante: usize) -> Option<usize> {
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
    pub(super) fn reached_at_ante(&self, ante: usize) -> Option<usize> {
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

pub(super) fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

pub(super) fn write_failure(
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
        "deck": format!("{:?}", meta.deck),
        "stake": format!("{:?}", meta.stake),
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

pub(super) fn record_failure(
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

pub(super) fn progress(summary: &Summary, total: usize) {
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
