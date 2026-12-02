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
//! ## Run setup (observation v3)
//!
//! Observation version 3 adds `deck` and `stake`, the canonical
//! `DeckVariant`/`Stake` names for the run. They are carried on each embedded
//! observation, so `observation` and `next_observation` are self-describing.
//! Older observations deserialize as Red/White.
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
    legal_actions::{LegalActionRecord, legal_action_records, legal_mask},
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
/// `micro_context` block, v3 adds the required `deck` and `stake` run-setup
/// strings, and older observations default to empty context and Red/White.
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
mod tests;
