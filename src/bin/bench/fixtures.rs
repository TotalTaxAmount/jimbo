//! Run fixtures and saved replay/mismatch artifacts.

use std::{error::Error, ffi::OsStr, fs, path::Path};

use balatro_rs::game::Game;
use jimbo::{
    balatrobot::model::parse_gamestate,
    engine::{fixture::RunFixture, micro::Plan},
};
use serde_json::Value as JsonValue;

use crate::{config::boxed, plan::plan_from_json};

pub(super) const DEFAULT_MISMATCH_PATH: &str = "target/fidelity_mismatch_latest.json";

pub(super) fn fixture_name(path: &Path) -> String {
    path.file_stem()
        .and_then(OsStr::to_str)
        .unwrap_or("fixture")
        .to_string()
}

pub(super) fn write_saved_fixture(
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
pub(super) struct FixtureRun<'a> {
    /// Start state instead of ante 1.
    pub(super) fixture: Option<&'a RunFixture>,
    /// Write a playable blind state here.
    pub(super) save: Option<&'a Path>,
    /// Ante at which to snapshot. Defaults to the ante cap.
    pub(super) save_ante: Option<usize>,
}

pub(super) fn load_replay_state(record: &JsonValue) -> Result<Game, String> {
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

pub(super) fn load_bench_replay(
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

pub(super) fn load_mismatch_replay(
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
