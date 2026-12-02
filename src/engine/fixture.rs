//! Saved-run fixtures: a serialized [`Game`] plus the metadata needed to
//! replay it reproducibly.
//!
//! A fixture is a JSON document with a stable schema:
//!
//! ```json
//! {
//!   "schema_version": 1,
//!   "schema_name": "jimbo.run.fixture",
//!   "name": "ante8_flush_five_win",
//!   "seed": 2401234567,
//!   "ante": 8,
//!   "cap": 8,
//!   "notes": "Constructed ante-8 finisher state.",
//!   "game": { ... }
//! }
//! ```
//!
//! `game` is the engine's `Game` serde form. Loading goes through
//! [`Game::from_json`] so joker effects and card-id counters are restored the
//! same way as a replay capture.

use std::{fs, path::Path};

use balatro_rs::{game::Game, stage::Stage};
use serde::{Deserialize, Serialize};

/// Version of the saved-run fixture schema.
pub const FIXTURE_SCHEMA_VERSION: u32 = 1;

/// Stable schema identifier for fixture manifests.
pub const FIXTURE_SCHEMA_NAME: &str = "jimbo.run.fixture";

/// A saved run state that can start a bench run instead of ante 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunFixture {
    pub schema_version: u32,
    pub schema_name: String,
    pub name: String,
    pub seed: u64,
    /// Ante of the saved state. Mirrors `game.ante_current` for convenience.
    pub ante: usize,
    /// Highest ante whose Boss Blind ends this run.
    pub cap: usize,
    #[serde(default)]
    pub notes: String,
    pub game: Game,
}

impl RunFixture {
    /// Build a fixture from a playable game state.
    pub fn from_game(
        name: impl Into<String>,
        seed: u64,
        cap: usize,
        game: Game,
        notes: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: FIXTURE_SCHEMA_VERSION,
            schema_name: FIXTURE_SCHEMA_NAME.to_string(),
            name: name.into(),
            seed,
            ante: game.ante_current.as_usize(),
            cap: cap.max(1),
            notes: notes.into(),
            game,
        }
    }

    /// Load and validate a fixture.
    ///
    /// The saved `Game` is routed through [`Game::from_json`], which rebuilds
    /// the joker effect registry and advances the global card/joker id
    /// counters past the ids in the fixture.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let source = fs::read_to_string(path)
            .map_err(|error| format!("read fixture {}: {error}", path.display()))?;
        let raw: Self = serde_json::from_str(&source)
            .map_err(|error| format!("parse fixture {}: {error}", path.display()))?;
        let game_json = serde_json::to_string(&raw.game)
            .map_err(|error| format!("serialize fixture game {}: {error}", path.display()))?;
        let game = Game::from_json(&game_json)
            .map_err(|error| format!("restore fixture game {}: {error}", path.display()))?;
        let fixture = Self { game, ..raw };
        fixture.validate()?;
        Ok(fixture)
    }

    /// Write the fixture as pretty JSON, creating parent directories.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|error| format!("create fixture dir {}: {error}", parent.display()))?;
        }
        self.validate()?;
        let body = serde_json::to_string_pretty(self)
            .map_err(|error| format!("serialize fixture {}: {error}", path.display()))?;
        fs::write(path, body).map_err(|error| format!("write fixture {}: {error}", path.display()))
    }

    /// Reject fixtures that cannot start a run.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != FIXTURE_SCHEMA_VERSION {
            return Err(format!(
                "fixture schema_version {} is not supported (expected {})",
                self.schema_version, FIXTURE_SCHEMA_VERSION
            ));
        }
        if self.schema_name != FIXTURE_SCHEMA_NAME {
            return Err(format!(
                "fixture schema_name {:?} is not supported (expected {})",
                self.schema_name, FIXTURE_SCHEMA_NAME
            ));
        }
        if self.name.trim().is_empty() {
            return Err("fixture name must not be empty".to_string());
        }
        if self.cap == 0 || self.cap > u32::MAX as usize {
            return Err(format!(
                "fixture cap must be within 1..={} (got {})",
                u32::MAX,
                self.cap
            ));
        }
        if self.ante == 0 || self.ante > u32::MAX as usize {
            return Err(format!(
                "fixture ante must be within 1..={} (got {})",
                u32::MAX,
                self.ante
            ));
        }
        if self.ante > self.cap {
            return Err(format!(
                "fixture ante {} is above its cap {}",
                self.ante, self.cap
            ));
        }
        if self.game.ante_current.as_usize() != self.ante {
            return Err(format!(
                "fixture ante {} does not match game ante {:?}",
                self.ante, self.game.ante_current
            ));
        }
        if self.game.ante_end.as_usize() != self.cap {
            return Err(format!(
                "fixture cap {} does not match game ante_end {:?}",
                self.cap, self.game.ante_end
            ));
        }
        if matches!(self.game.stage, Stage::End(_)) {
            return Err(format!(
                "fixture is already terminal ({:?}); save a playable blind state instead",
                self.game.stage
            ));
        }
        if self.game.required_score() <= 0.0 {
            return Err("fixture has a non-positive score target".to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
