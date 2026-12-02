//! Differential fidelity matrix against a live (vanilla) Balatro client.
//!
//! It creates a high-ante base save so no test hand can accidentally clear the
//! blind, then for each scenario reloads the base, adds controlled cards and
//! jokers, predicts the play with `calc_score_pure`, executes it, and compares.
//!
//! Run: `cargo run --bin matrix` (the game must be running with balatrobot).
//! Optional: `--filter substring` and `--limit N`.

mod diff;
mod report;
mod runner;
mod scenarios;
mod spec;
mod tag_shop;

use std::error::Error;
use std::fs;

use balatro_rs::card::card_display;
use balatro_types::BossBlind;
use jimbo::balatrobot::{BalatroBot, DEFAULT_HOST, DEFAULT_PORT};
use strum::IntoEnumIterator;

use report::{format_money, format_report, format_score, score_text};
use runner::{ensure_base, run_scenario};
use scenarios::scenarios;
use spec::{Row, Scenario, Suite};

pub(crate) const BASE_SAVE: &str =
    "C:/users/steamuser/AppData/Roaming/Balatro/jimbo_matrix_base.save";
/// Blind-select base used by boss scenarios; `force_blind` requires this state.
pub(crate) const BASE_SELECT_SAVE: &str =
    "C:/users/steamuser/AppData/Roaming/Balatro/jimbo_matrix_base_select.save";
/// Scratch save used to rebuild blind-select panes after changing ante/boss.
pub(crate) const BOSS_SELECT_SAVE: &str =
    "C:/users/steamuser/AppData/Roaming/Balatro/jimbo_matrix_boss_select.save";
const REPORT_PATH: &str = "docs/fidelity-matrix.md";

pub(crate) type MatrixResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

fn parse_boss(value: &str) -> MatrixResult<BossBlind> {
    if let Some(boss) = BossBlind::from_id(value.trim()) {
        return Ok(boss);
    }
    let token = value
        .trim()
        .to_ascii_lowercase()
        .trim_start_matches("the ")
        .replace(' ', "_")
        .replace('-', "_");
    BossBlind::iter()
        .find(|boss| {
            let id_token = boss.id().trim_start_matches("bl_");
            let short_id = id_token.replace("final_", "");
            let name_token = boss
                .name()
                .to_ascii_lowercase()
                .trim_start_matches("the ")
                .replace(' ', "_");
            let debug = format!("{boss:?}").to_ascii_lowercase();
            token == id_token || token == short_id || token == name_token || token == debug
        })
        .ok_or_else(|| format!("unknown boss {value}; expected a bl_* id or short name").into())
}

#[tokio::main]
async fn main() -> MatrixResult<()> {
    pretty_env_logger::formatted_builder()
        .filter_level(log::LevelFilter::Warn)
        .parse_default_env()
        .init();

    let mut filter: Option<String> = None;
    let mut limit = usize::MAX;
    let mut suite = Some(Suite::Score);
    let mut boss_filter: Option<BossBlind> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--filter" => filter = Some(args.next().ok_or("--filter needs a value")?),
            "--limit" => {
                limit = args
                    .next()
                    .ok_or("--limit needs a value")?
                    .parse()
                    .map_err(|_| "--limit must be a number")?;
            }
            "--boss" => {
                let value = args.next().ok_or("--boss needs a value")?;
                boss_filter = Some(parse_boss(&value)?);
            }
            "--suite" => {
                suite = match args.next().ok_or("--suite needs a value")?.as_str() {
                    "score" => Some(Suite::Score),
                    "exotic" => Some(Suite::Exotic),
                    "planner" => Some(Suite::Planner),
                    "boss" => Some(Suite::Boss),
                    "macro" => Some(Suite::Macro),
                    "all" => None,
                    other => {
                        return Err(format!(
                            "unknown suite {other}; expected score, exotic, planner, boss, macro, or all"
                        )
                        .into());
                    }
                };
            }
            "--help" | "-h" => {
                println!(
                    "matrix [--suite score|exotic|planner|boss|macro|all] [--boss bl_id|short_name] [--filter substring] [--limit N]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let bot = BalatroBot::new(DEFAULT_HOST, DEFAULT_PORT);
    let base_game = ensure_base(&bot).await?;
    let base_hand = base_game
        .available
        .cards()
        .iter()
        .map(card_display)
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "base: target {} | hand: {}",
        base_game.required_score(),
        base_hand
    );

    let (all_scenarios, skipped) = scenarios();
    let selected: Vec<&Scenario> = all_scenarios
        .iter()
        .filter(|scenario| {
            suite.is_none_or(|suite| scenario.suite == suite)
                && boss_filter.is_none_or(|boss| {
                    scenario.suite == Suite::Macro || scenario.boss == Some(boss)
                })
                && filter
                    .as_ref()
                    .is_none_or(|needle| scenario.name.contains(needle.as_str()))
        })
        .take(limit)
        .collect();

    let mut rows = Vec::new();
    for (index, scenario) in selected.iter().enumerate() {
        println!("[{}/{}] {:<42}", index + 1, selected.len(), scenario.name);

        match run_scenario(&bot, scenario).await {
            Ok(row) => {
                println!(
                    "    {:<12} pred {:<12} actual {:<8} money pred {:<8} actual {:+}",
                    row.status,
                    format_score(&row),
                    score_text(row.actual_score),
                    format_money(&row),
                    row.actual_money
                );
                if !row.detail.is_empty() {
                    println!("      {}", row.detail);
                }
                rows.push(row);
            }
            Err(error) => {
                println!("    ERROR: {error}");
                rows.push(Row {
                    name: scenario.name.clone(),
                    status: format!("ERROR: {error}"),
                    prediction: None,
                    actual_score: 0.0,
                    actual_money: 0,
                    detail: String::new(),
                    boss: scenario
                        .boss
                        .map(|boss| format!("{} ({})", boss.name(), boss.id())),
                    target: None,
                });
            }
        }
    }

    if suite == Some(Suite::Boss) || suite == Some(Suite::Macro) || boss_filter.is_some() {
        // Leave the client in a usable blind-select state after forcing or
        // after macro rows that end in a shop/pack stage.
        if let Err(error) = bot.load(BASE_SELECT_SAVE).await {
            eprintln!("cleanup: could not restore the blind-select base: {error}");
        }
    }

    let report = format_report(&rows, &skipped, &base_hand);
    if let Some(parent) = std::path::Path::new(REPORT_PATH).parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(REPORT_PATH, &report)?;
    println!("\nreport written to {REPORT_PATH}\n");
    println!("{report}");

    Ok(())
}

#[cfg(test)]
mod tests;
