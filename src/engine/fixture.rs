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
mod tests {
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use balatro_rs::{
        available::Available,
        card::{Card, Suit, Value},
        stage::{Blind, Stage},
    };

    use super::*;
    use crate::engine::run::new_run;

    static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir() -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let unique = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "jimbo-fixture-{}-{nanos}-{unique}",
            std::process::id()
        ))
    }

    fn blind_game(seed: u64) -> Game {
        let mut game = new_run(seed, 1);
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.available = Available::from_cards(
            [Card::new(Value::King, Suit::Heart)]
                .into_iter()
                .map(|card| (card, false))
                .collect(),
        );
        game
    }

    #[test]
    fn fixture_round_trips_a_blind_state() {
        let dir = temp_dir();
        let path = dir.join("fixture.json");
        let game = blind_game(0x5EED);
        let fixture = RunFixture::from_game("round-trip", 0x5EED, 1, game, "unit test");
        fixture.save(&path).expect("save");

        let loaded = RunFixture::load(&path).expect("load");
        assert_eq!(loaded.name, "round-trip");
        assert_eq!(loaded.seed, 0x5EED);
        assert_eq!(loaded.ante, 1);
        assert_eq!(loaded.cap, 1);
        assert_eq!(loaded.notes, "unit test");
        assert_eq!(loaded.game.ante_current, fixture.game.ante_current);
        assert_eq!(loaded.game.stage, fixture.game.stage);
        assert_eq!(
            loaded.game.available.cards().len(),
            fixture.game.available.cards().len()
        );
        assert_eq!(loaded.game.jokers.len(), fixture.game.jokers.len());

        // A loaded fixture can keep progressing.
        assert!(!matches!(loaded.game.stage, Stage::End(_)));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_fixture_reports_the_path() {
        let path = temp_dir().join("missing.json");
        let error = RunFixture::load(&path).expect_err("missing file");
        assert!(error.contains("read fixture"), "{error}");
        assert!(error.contains("missing.json"), "{error}");
    }

    #[test]
    fn malformed_fixture_is_rejected() {
        let dir = temp_dir();
        fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("bad.json");
        fs::write(&path, "{ not json").expect("write");
        let error = RunFixture::load(&path).expect_err("malformed");
        assert!(error.contains("parse fixture"), "{error}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn terminal_or_inconsistent_fixtures_are_rejected() {
        let game = blind_game(1);
        let mut fixture = RunFixture::from_game("bad", 1, 1, game, "");
        fixture.ante = 2;
        fixture.cap = 2;
        assert!(fixture.validate().unwrap_err().contains("does not match"));
        fixture.ante = 1;
        fixture.cap = 1;

        let mut game = fixture.game.clone();
        game.stage = Stage::End(balatro_rs::stage::End::Win);
        fixture.game = game;
        assert!(fixture.validate().unwrap_err().contains("terminal"));
    }
}
