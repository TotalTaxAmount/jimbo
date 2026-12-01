//! Versioned transition records and the JSONL logger.
//!
//! A [`TransitionRecord`] captures one macro step: the observation *before*
//! the action, the legal action list and mask, the chosen action, the
//! observation *after* the step, and the reward/terminal metadata. Micro blind
//! steps are recorded too, with no macro action and a [`MicroSummary`] instead.
//!
//! `next_observation` is the post-action state for every executed step,
//! including one that ends the run (`next_observation.stage == "end"`). The
//! only records without a successor are the synthetic harness terminations
//! (`end_reason == "step_cap"` and the defensive ante-cap record): no action
//! ran, so there is no transition to encode and `next_observation` stays
//! `null`. Both observations come from the same masked encoder, so hidden hand
//! and Joker identities never appear in either.
//!
//! ## Reward convention
//!
//! The macro reward is deliberately sparse:
//!
//! | Outcome | Reward | `done` | `win` |
//! |---|---|---|---|
//! | intermediate step | `0.0` | `false` | `null` |
//! | win the run | `+1.0` | `true` | `true` |
//! | lose the run | `-1.0` | `true` | `false` |
//! | harness step cap | `0.0` | `true` | `null` |
//!
//! `win` is **cap-relative**: `true` means the Boss Blind of
//! `RunConfig.ante_cap` was cleared, not necessarily the real game's ante-8
//! win. Version 5 adds `won_game`, a game-relative label that is independent of
//! the configured cap, plus `ante_cap` for provenance. Both are terminal-only.
//!
//! Depth and economy live in the observation and in `final_ante`; they are not
//! folded into the scalar reward. `end_reason` distinguishes a real game
//! outcome from a harness cap.
//!
//! ## Off-policy labeling
//!
//! `exploratory` is `true` only when `chosen_action` came from the epsilon-
//! greedy exploration sampler. A policy action is `false` even when the
//! sampler was active but lost its coin flip, and a Micro blind step is always
//! `false` because no macro action was chosen. Version-2 records lack the
//! field and deserialize as `false`.
//!
//! ## Terminal labels (version 5)
//!
//! Version 5 adds two terminal-only fields:
//!
//! - `ante_cap`: the configured `RunConfig.ante_cap` for the run.
//! - `won_game`: whether the run cleared the real game's ante-8 win, without
//!   regard to the configured cap. It is `Some(true)` when `final_ante > 8`, or
//!   when `final_ante == 8` and `end == RunEnd::Win`. A loss on the ante-8 Boss
//!   is therefore `Some(false)`, while a loss at ante 9 or later is
//!   `Some(true)` because the ante-8 win already happened.
//!
//! A cap below the real win ante cannot establish a game win. For
//! `ante_cap < 8`, and for every harness `step_cap`, `won_game` is `None` so
//! downstream labelers mask it instead of teaching a false loss. `win` keeps
//! its version-1 through version-4 cap-relative meaning for compatibility.
//!
//! ## Search targets
//!
//! Version 4 adds an optional `search` summary on macro steps evaluated by a
//! [`MacroSearch`](super::search::MacroSearch). It records the recommendation,
//! every evaluated action's trials/wins/Wilson bound/depth, the search config,
//! and `chosen_by_search`. The summary holds no observations or hidden card
//! identities; the parent record's `observation` and `next_observation` remain
//! the only encoded states.
//!
//! - Search owned the action: `chosen_by_search == true`.
//! - Exploration overrode search: `chosen_by_search == false`; the executed
//!   action stays in `chosen_action`, and `exploratory` remains `true`.
//! - Plain heuristic run: `search` is absent.
//! - Micro blind step: `search` is absent.
//!
//! ## Micro context (observation v2)
//!
//! Observation version 2 attaches the Micro planner's phase-gated survival
//! feedback to `observation` and `next_observation`: last-blind
//! `p_clear`/`expected_cash`/`margin`/`cleared` at macro stages, and the current
//! blind's estimate while a blind is running. [`MicroOutcome::margin`] records
//! the planner's pre-action estimate of the score above the blind target on a
//! clear. All three values are belief-aware planner estimates, not hidden-card
//! reveals.
//!
//! ## File format
//!
//! One compact JSON object per line, UTF-8, no ordering guarantees across
//! processes. Every record carries [`SCHEMA_VERSION`].

use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use super::{
    MacroAction,
    actions::{LegalActionRecord, legal_action_records, legal_mask},
    observation::MacroObservation,
    search::SearchSummary,
};
use crate::engine::micro::BlindIntent;

/// Version of the transition JSONL schema.
///
/// Version 2 added `next_observation`. Version 3 added `exploratory`. Version 4
/// adds an optional `search` target summary, defaulted to `None`. Version 5 adds
/// the terminal-only `ante_cap` and `won_game` fields, also defaulted to `None`,
/// so version-1 through version-4 records still deserialize. The observation
/// schema is versioned separately; observation v2 adds the optional
/// `micro_context` block, and v1 observations default it to empty.
pub const SCHEMA_VERSION: u32 = 5;

/// Stable schema identifier for dataset manifests.
pub const SCHEMA_NAME: &str = "jimbo.macro.transition";

/// One logged macro/micro step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionRecord {
    pub schema_version: u32,
    pub schema_name: String,
    /// Stable id for one run within a campaign/file.
    pub run_id: String,
    pub seed: u64,
    /// Number of steps completed in the run when this record was written.
    pub step: usize,
    /// Stage the observation was taken in.
    pub stage: String,
    pub ante: usize,
    pub blind: Option<String>,
    pub observation: MacroObservation,
    /// Observation after the executed macro or Micro step. `None` only for a
    /// synthetic harness termination that executed no action. Defaulted so
    /// version-1 records still deserialize.
    #[serde(default)]
    pub next_observation: Option<MacroObservation>,
    pub legal_actions: Vec<LegalActionRecord>,
    /// All-ones mask over `legal_actions`; length is the action-space size.
    pub legal_mask: Vec<u8>,
    pub chosen_action_index: Option<usize>,
    pub chosen_action: Option<MacroAction>,
    /// True only when `chosen_action` came from the epsilon-greedy exploration
    /// sampler. Policy actions and Micro blind steps are `false`. Defaulted so
    /// version-2 records still deserialize.
    #[serde(default)]
    pub exploratory: bool,
    pub reward: f64,
    pub done: bool,
    /// Cap-relative outcome: did the run clear the Boss Blind of
    /// `RunConfig.ante_cap`? Kept as-is for version-1 through version-4
    /// compatibility. A cap-1 smoke win is `true` even though it did not win the
    /// real game; use `won_game` for the game-relative label.
    pub win: Option<bool>,
    /// Set on the terminal record (`done == true`).
    pub final_ante: Option<usize>,
    /// `"win"`, `"lose"`, or `"step_cap"` on the terminal record.
    pub end_reason: Option<String>,
    /// Configured `RunConfig.ante_cap` for the run. Set only on the terminal
    /// record; defaulted and skipped when absent so version-1 through version-4
    /// records still deserialize.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ante_cap: Option<usize>,
    /// Game-relative outcome: did the run clear the real ante-8 win? `None`
    /// when the configured cap was below 8 or the run hit the harness step cap,
    /// because those cannot establish a game win. Set only on the terminal
    /// record; defaulted and skipped when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub won_game: Option<bool>,
    /// Present on blind steps; `None` on run-controller steps.
    pub micro: Option<MicroSummary>,
    /// Search targets attached to a macro step when a [`MacroSearch`] chose or
    /// evaluated the action. Absent for plain heuristic runs and blind steps.
    /// Defaulted so version-1 through version-3 records still deserialize.
    ///
    /// [`MacroSearch`]: super::search::MacroSearch
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<SearchSummary>,
}

impl TransitionRecord {
    /// Build a record from a captured pre-action observation and its legal set.
    pub fn new(
        run_id: impl Into<String>,
        seed: u64,
        step: usize,
        observation: MacroObservation,
        legal_actions: Vec<MacroAction>,
    ) -> Self {
        let chosen_action_index = None;
        let legal_mask = legal_mask(&legal_actions);
        let legal_actions = legal_action_records(&legal_actions);
        Self {
            schema_version: SCHEMA_VERSION,
            schema_name: SCHEMA_NAME.to_string(),
            run_id: run_id.into(),
            seed,
            step,
            stage: observation.stage.clone(),
            ante: observation.ante,
            blind: observation.blind.clone(),
            observation,
            next_observation: None,
            legal_actions,
            legal_mask,
            chosen_action_index,
            chosen_action: None,
            exploratory: false,
            reward: 0.0,
            done: false,
            win: None,
            final_ante: None,
            end_reason: None,
            ante_cap: None,
            won_game: None,
            micro: None,
            search: None,
        }
    }

    /// Compact one-line JSON, suitable for JSONL.
    pub fn to_json_line(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

/// A micro (blind) decision summary attached to a blind-step record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroSummary {
    /// `"play"` or `"discard"`.
    pub action: String,
    /// Macro-selected blind intent that shaped this plan. Absent when Macro
    /// used the existing Micro planner unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent: Option<BlindIntent>,
    pub predicted: Option<f64>,
    pub p_clear: Option<f64>,
    pub expected_cash: Option<f64>,
    pub config: MicroConfigSummary,
    pub outcome: MicroOutcome,
}

/// The Micro configuration used for a decision, so train/eval mismatch is
/// visible in the data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroConfigSummary {
    pub worlds: usize,
    pub risk_epsilon: f64,
    pub recursive_depth: usize,
    pub search_budget_ms: Option<u64>,
    pub fast_scoring: bool,
}

/// Observed result of one Micro decision.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MicroOutcome {
    pub cleared_blind: bool,
    pub lost_run: bool,
    /// Score gained by the hand, when the blind did not end (a cleared blind
    /// resets the running score before this is observable).
    pub score_delta: Option<f64>,
    pub money_delta: i64,
    /// Estimated score above the blind target on a clear, clamped at zero:
    /// `max(0, score_before + predicted.score - required_score)`.
    ///
    /// This is the Micro planner's own prediction from the state before the
    /// final action, not a post-hoc hidden-card reveal. It is `None` on a loss
    /// and when the planner had no score prediction. Defaulted so earlier
    /// records still deserialize.
    #[serde(default)]
    pub margin: Option<f64>,
}

/// Appends [`TransitionRecord`]s to a JSONL file.
#[derive(Debug)]
pub struct TransitionLogger {
    path: PathBuf,
    writer: BufWriter<File>,
}

impl TransitionLogger {
    /// Create or append to `path`, creating parent directories as needed.
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self {
            path,
            writer: BufWriter::new(file),
        })
    }

    /// Path this logger writes to.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one record as a JSON line.
    pub fn append(&mut self, record: &TransitionRecord) -> io::Result<()> {
        self.append_json(record)
    }

    /// Append any serialisable value as one JSON line.
    pub fn append_json<T: Serialize>(&mut self, value: &T) -> io::Result<()> {
        let line = serde_json::to_string(value).map_err(io::Error::other)?;
        debug_assert!(!line.contains('\n'), "JSONL records must be one line");
        self.writer.write_all(line.as_bytes())?;
        self.writer.write_all(b"\n")
    }

    /// Flush buffered bytes to the file.
    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use balatro_rs::{
        available::Available,
        card::{Card, Suit, Value},
        config::Config,
        deck::Deck,
        game::Game,
        stage::{Blind, Stage},
    };

    use super::*;
    use crate::engine::macros::actions::legal_macro_actions;

    static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);

    fn temp_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let unique = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "jimbo-transition-{label}-{}-{nanos}-{unique}.jsonl",
            std::process::id()
        ))
    }

    fn shop_game() -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Shop();
        game.money = 10;
        game
    }

    fn hidden_hand_game() -> Game {
        let hidden = Card::new(Value::Ace, Suit::Heart);
        let visible = Card::new(Value::Two, Suit::Club);
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.deck = Deck::new();
        game.available = Available::from_cards(vec![(hidden, false), (visible, false)]);
        game.hide_card(hidden.id);
        game
    }

    fn read_lines(path: &Path) -> Vec<String> {
        fs::read_to_string(path)
            .expect("read log")
            .lines()
            .map(str::to_string)
            .collect()
    }

    #[test]
    fn logger_writes_one_valid_json_object_per_line() {
        let path = temp_path("basic");
        let game = shop_game();
        let observation = MacroObservation::from_game(&game);
        let legal = legal_macro_actions(&game);
        let chosen_index = legal
            .iter()
            .position(|action| *action == MacroAction::LeaveShop);
        let mut record = TransitionRecord::new("run-0", 0x1234, 7, observation, legal);
        record.chosen_action = Some(MacroAction::LeaveShop);
        record.chosen_action_index = chosen_index;

        let mut logger = TransitionLogger::create(&path).expect("create log");
        logger.append(&record).expect("append");
        logger.flush().expect("flush");
        drop(logger);

        let lines = read_lines(&path);
        assert_eq!(lines.len(), 1);
        let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
        assert_eq!(value["schema_version"], SCHEMA_VERSION);
        assert_eq!(value["schema_name"], SCHEMA_NAME);
        assert_eq!(value["stage"], "shop");
        assert_eq!(value["chosen_action"], "LeaveShop");
        assert!(
            value["legal_actions"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        );
        assert_eq!(value["reward"], 0.0);
        assert_eq!(value["done"], false);

        fs::remove_file(path).ok();
    }

    #[test]
    fn terminal_record_carries_outcome_and_final_ante() {
        let path = temp_path("terminal");
        let game = shop_game();
        let mut record = TransitionRecord::new(
            "run-0",
            42,
            99,
            MacroObservation::from_game(&game),
            legal_macro_actions(&game),
        );
        record.done = true;
        record.win = Some(false);
        record.reward = -1.0;
        record.final_ante = Some(8);
        record.end_reason = Some("lose".to_string());
        record.ante_cap = Some(8);
        record.won_game = Some(false);

        let mut logger = TransitionLogger::create(&path).expect("create log");
        logger.append(&record).expect("append");
        logger.flush().expect("flush");
        drop(logger);

        let lines = read_lines(&path);
        let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
        assert_eq!(value["done"], true);
        assert_eq!(value["win"], false);
        assert_eq!(value["reward"], -1.0);
        assert_eq!(value["final_ante"], 8);
        assert_eq!(value["end_reason"], "lose");
        assert_eq!(value["ante_cap"], 8);
        assert_eq!(value["won_game"], false);

        fs::remove_file(path).ok();
    }

    #[test]
    fn terminal_v5_labels_round_trip_through_jsonl() {
        let path = temp_path("v5-terminal");
        let game = shop_game();
        let mut record = TransitionRecord::new(
            "run-endless",
            42,
            120,
            MacroObservation::from_game(&game),
            legal_macro_actions(&game),
        );
        record.done = true;
        record.win = Some(false);
        record.reward = -1.0;
        record.final_ante = Some(9);
        record.end_reason = Some("lose".to_string());
        record.ante_cap = Some(10);
        record.won_game = Some(true);

        let mut logger = TransitionLogger::create(&path).expect("create log");
        logger.append(&record).expect("append");
        logger.flush().expect("flush");
        drop(logger);

        let lines = read_lines(&path);
        let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
        assert_eq!(value["schema_version"], 5);
        assert_eq!(value["win"], false);
        assert_eq!(value["final_ante"], 9);
        assert_eq!(value["ante_cap"], 10);
        assert_eq!(value["won_game"], true);

        let decoded: TransitionRecord = serde_json::from_str(&lines[0]).expect("deserialize");
        assert_eq!(decoded, record);

        fs::remove_file(path).ok();
    }

    #[test]
    fn cap_one_win_keeps_cap_relative_win_and_omits_won_game() {
        let path = temp_path("v5-cap-one");
        let game = shop_game();
        let mut record = TransitionRecord::new(
            "run-smoke",
            1,
            2,
            MacroObservation::from_game(&game),
            legal_macro_actions(&game),
        );
        record.done = true;
        record.win = Some(true);
        record.reward = 1.0;
        record.final_ante = Some(1);
        record.end_reason = Some("win".to_string());
        record.ante_cap = Some(1);
        record.won_game = None;

        let mut logger = TransitionLogger::create(&path).expect("create log");
        logger.append(&record).expect("append");
        logger.flush().expect("flush");
        drop(logger);

        let lines = read_lines(&path);
        let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
        assert_eq!(value["win"], true);
        assert_eq!(value["ante_cap"], 1);
        assert!(
            value.get("won_game").is_none(),
            "a masked won_game must be omitted"
        );

        fs::remove_file(path).ok();
    }

    #[test]
    fn version_four_records_deserialize_without_terminal_labels() {
        let game = shop_game();
        let mut record = TransitionRecord::new(
            "run-v4",
            7,
            3,
            MacroObservation::from_game(&game),
            legal_macro_actions(&game),
        );
        record.done = true;
        record.win = Some(false);
        record.reward = -1.0;
        record.final_ante = Some(8);
        record.end_reason = Some("lose".to_string());
        record.ante_cap = Some(8);
        record.won_game = Some(false);

        let mut value = serde_json::to_value(&record).expect("json value");
        value["schema_version"] = serde_json::json!(4);
        value.as_object_mut().expect("object").remove("ante_cap");
        value.as_object_mut().expect("object").remove("won_game");

        let decoded: TransitionRecord = serde_json::from_value(value).expect("v4 record");
        assert_eq!(decoded.schema_version, 4);
        assert_eq!(decoded.ante_cap, None);
        assert_eq!(decoded.won_game, None);
        assert_eq!(decoded.win, Some(false));
        assert_eq!(decoded.final_ante, Some(8));
    }

    #[test]
    fn transition_round_trips_with_next_observation() {
        let before = shop_game();
        let after = hidden_hand_game();
        let mut record = TransitionRecord::new(
            "run-round-trip",
            11,
            4,
            MacroObservation::from_game(&before),
            legal_macro_actions(&before),
        );
        record.next_observation = Some(MacroObservation::from_game(&after));

        let line = record.to_json_line().expect("serialize");
        let decoded: TransitionRecord = serde_json::from_str(&line).expect("deserialize");
        assert_eq!(decoded, record);
        assert_eq!(decoded.schema_version, SCHEMA_VERSION);
        assert_eq!(
            decoded
                .next_observation
                .as_ref()
                .map(|observation| observation.stage.as_str()),
            Some("blind")
        );
    }

    #[test]
    fn exploratory_round_trips_and_legacy_records_default_false() {
        let game = shop_game();
        let mut record = TransitionRecord::new(
            "run-exploratory",
            11,
            4,
            MacroObservation::from_game(&game),
            legal_macro_actions(&game),
        );
        record.chosen_action = Some(MacroAction::LeaveShop);
        record.exploratory = true;

        let line = record.to_json_line().expect("serialize");
        assert!(line.contains("\"exploratory\":true"));
        let decoded: TransitionRecord = serde_json::from_str(&line).expect("deserialize");
        assert!(decoded.exploratory);
        assert_eq!(decoded.schema_version, SCHEMA_VERSION);

        // Version-2 records had no `exploratory` field.
        let mut legacy: serde_json::Value = serde_json::from_str(&line).expect("json value");
        legacy["schema_version"] = serde_json::json!(2);
        legacy
            .as_object_mut()
            .expect("object")
            .remove("exploratory");
        let legacy: TransitionRecord = serde_json::from_value(legacy).expect("legacy record");
        assert_eq!(legacy.schema_version, 2);
        assert!(!legacy.exploratory);
    }

    fn sample_search_summary(legal: &[MacroAction], chosen: &MacroAction) -> SearchSummary {
        use crate::engine::macros::search::{
            ActionSearchStats, SearchConfig, SearchDecision, SearchSummary,
        };
        let config = SearchConfig {
            rollouts_per_action: 1,
            max_actions: legal.len(),
            ..SearchConfig::default()
        };
        let stats = legal
            .iter()
            .enumerate()
            .map(|(index, action)| ActionSearchStats {
                action: action.clone(),
                key: action.key(),
                legal_index: index,
                trials: 1,
                stage1_trials: 1,
                stage2_trials: 0,
                promoted: true,
                wins: usize::from(action == chosen),
                win_rate: f64::from(action == chosen),
                win_lower_bound: if action == chosen { 0.2 } else { 0.0 },
                mean_final_ante: 1.0,
                mean_final_ante_on_win: if action == chosen { 1.0 } else { 0.0 },
                game_wins: usize::from(action == chosen),
                game_win_rate: f64::from(action == chosen),
                game_win_lower_bound: if action == chosen { 0.2 } else { 0.0 },
                mean_final_ante_on_game_win: if action == chosen { 1.0 } else { 0.0 },
                final_antes: vec![1],
            })
            .collect();
        let decision = SearchDecision {
            chosen: chosen.clone(),
            stats,
            legal_action_count: legal.len(),
            ante_cap: 8,
        };
        SearchSummary::from_decision(&decision, true, &config)
    }

    #[test]
    fn search_summary_round_trips_through_jsonl() {
        let path = temp_path("search");
        let game = shop_game();
        let legal = legal_macro_actions(&game);
        let mut record = TransitionRecord::new(
            "run-search",
            7,
            3,
            MacroObservation::from_game(&game),
            legal.clone(),
        );
        record.chosen_action = Some(MacroAction::LeaveShop);
        record.chosen_action_index = legal
            .iter()
            .position(|action| *action == MacroAction::LeaveShop);
        record.search = Some(sample_search_summary(&legal, &MacroAction::LeaveShop));

        let mut logger = TransitionLogger::create(&path).expect("create log");
        logger.append(&record).expect("append");
        logger.flush().expect("flush");
        drop(logger);

        let line = fs::read_to_string(&path).expect("read log");
        let decoded: TransitionRecord = serde_json::from_str(line.trim()).expect("deserialize");
        assert_eq!(decoded, record);
        assert_eq!(decoded.schema_version, SCHEMA_VERSION);
        let search = decoded.search.expect("search target");
        assert!(search.chosen_by_search);
        assert_eq!(search.chosen, MacroAction::LeaveShop);
        assert_eq!(search.legal_action_count, legal.len());
        assert_eq!(search.evaluated_action_count, legal.len());
        assert_eq!(search.stats.len(), legal.len());
        assert_eq!(
            search
                .stats
                .iter()
                .map(|stats| stats.legal_index)
                .collect::<Vec<_>>(),
            (0..legal.len()).collect::<Vec<_>>()
        );
        assert!(
            search
                .stats
                .iter()
                .all(|stats| stats.key == stats.action.key())
        );
        assert_eq!(search.ante_cap, 8);
        assert_eq!(search.config.game_win_ante, 8);
        let chosen_stats = search
            .stats
            .iter()
            .find(|stats| stats.action == MacroAction::LeaveShop)
            .expect("chosen action stats");
        assert_eq!(chosen_stats.game_wins, 1);
        assert_eq!(chosen_stats.game_win_rate, 1.0);
        assert_eq!(chosen_stats.game_win_lower_bound, 0.2);
        assert_eq!(chosen_stats.mean_final_ante_on_game_win, 1.0);

        fs::remove_file(path).ok();
    }

    #[test]
    fn version_three_records_still_deserialize_without_search() {
        let game = shop_game();
        let record = TransitionRecord::new(
            "run-v3",
            3,
            1,
            MacroObservation::from_game(&game),
            legal_macro_actions(&game),
        );
        let mut value = serde_json::to_value(&record).expect("json value");
        assert!(
            value.get("search").is_none(),
            "plain heuristic records omit the optional search target"
        );
        value["schema_version"] = serde_json::json!(3);
        let decoded: TransitionRecord = serde_json::from_value(value).expect("v3 record");
        assert_eq!(decoded.schema_version, 3);
        assert!(decoded.search.is_none());
    }

    #[test]
    fn sample_jsonl_deserializes_with_provenance() {
        let sample = include_str!("fixtures/transitions_v3_sample.jsonl");
        let records: Vec<TransitionRecord> = sample
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid sample record"))
            .collect();
        assert_eq!(records.len(), 4);
        assert!(
            records
                .iter()
                .all(|record| record.schema_version == 3 && record.search.is_none()),
            "the committed v3 sample must stay readable as a pre-v4 record"
        );
        assert!(
            records
                .iter()
                .all(|record| record.ante_cap.is_none() && record.won_game.is_none()),
            "pre-v5 records must default the terminal v5 labels to None"
        );
        assert!(
            records
                .iter()
                .any(|record| record.exploratory && record.chosen_action.is_some()),
            "sample must contain an exploratory macro action"
        );
        assert!(
            records
                .iter()
                .any(|record| record.stage == "blind" && !record.exploratory),
            "blind Micro steps are never exploratory"
        );
        assert!(
            records
                .iter()
                .any(|record| record.done && record.end_reason.as_deref() == Some("lose")),
            "sample must contain a terminal record"
        );
        for record in records {
            if let Some(index) = record.chosen_action_index {
                assert!(
                    index < record.legal_actions.len(),
                    "chosen index outside the legal set"
                );
                assert_eq!(record.legal_actions[index].index, index);
            }
        }
    }

    #[test]
    fn hidden_hand_identity_is_absent_from_both_observations() {
        let path = temp_path("hidden");
        let game = hidden_hand_game();
        let mut record = TransitionRecord::new(
            "run-hidden",
            7,
            1,
            MacroObservation::from_game(&game),
            legal_macro_actions(&game),
        );
        record.next_observation = Some(MacroObservation::from_game(&game));

        let mut logger = TransitionLogger::create(&path).expect("create log");
        logger.append(&record).expect("append");
        logger.flush().expect("flush");
        drop(logger);

        let text = fs::read_to_string(&path).expect("read");
        assert!(!text.contains("\"ace\""), "leaked rank: {text}");
        assert!(!text.contains("\"heart\""), "leaked suit: {text}");
        let value: serde_json::Value = serde_json::from_str(text.trim()).expect("valid JSON");
        assert_eq!(value["stage"], "blind");
        assert_eq!(value["observation"]["hidden_hand_count"], 1);
        assert_eq!(value["next_observation"]["hidden_hand_count"], 1);
        assert!(value["next_observation"]["hand"][0]["hidden"].as_bool() == Some(true));
        assert!(value["next_observation"]["hand"][0]["rank"].is_null());

        fs::remove_file(path).ok();
    }

    #[test]
    fn step_cap_is_terminal_without_a_win_flag() {
        let path = temp_path("cap");
        let game = shop_game();
        let mut record = TransitionRecord::new(
            "run-cap",
            1,
            2,
            MacroObservation::from_game(&game),
            legal_macro_actions(&game),
        );
        record.done = true;
        record.win = None;
        record.reward = 0.0;
        record.final_ante = Some(1);
        record.end_reason = Some("step_cap".to_string());

        let mut logger = TransitionLogger::create(&path).expect("create log");
        logger.append(&record).expect("append");
        logger.flush().expect("flush");
        drop(logger);

        let lines = read_lines(&path);
        let value: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid JSON");
        assert_eq!(value["done"], true);
        assert_eq!(value["end_reason"], "step_cap");
        assert!(value["win"].is_null());

        fs::remove_file(path).ok();
    }
}
