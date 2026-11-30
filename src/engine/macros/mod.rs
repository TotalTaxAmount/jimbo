//! Run-level (macro) policy and actions.
//!
//! `Macro` chooses run and blind decisions; `action` maps those decisions to
//! the simulator and the live client. It does not execute Micro itself — the
//! engine and the simulation run loop orchestrate the two layers.
//!
//! Around the policy:
//!
//! - `observation` encodes a versioned, hidden-safe macro observation,
//! - `actions` enumerates legal macro actions with stable indices,
//! - `exploration` adds deterministic epsilon-greedy sampling for RL data,
//! - `search` estimates each legal action with Monte Carlo rollouts,
//! - `data` defines the versioned JSONL transition record and logger.

mod action;
pub mod actions;
pub mod data;
pub mod exploration;
pub mod observation;
pub mod policy;
pub mod search;

pub use action::{MacroAction, consumable_target_range};
pub use actions::{
    LegalActionRecord, legal_action_index, legal_action_records, legal_macro_actions, legal_mask,
};
pub use data::{
    MicroConfigSummary, MicroOutcome, MicroSummary, SCHEMA_NAME, SCHEMA_VERSION, TransitionLogger,
    TransitionRecord,
};
pub use exploration::{Choice, Exploration};
pub use observation::{
    CurrentBlindObs, LastBlindFeedback, LastBlindObs, MacroObservation, MicroContext,
    MicroContextObs, MicroEstimate, observation_schema_name, observation_schema_version,
};
pub use policy::shop_action;
pub use search::{
    ActionSearchStats, FAST_MICRO_PROFILE, FAST_MICRO_WORLDS, GAME_WIN_ANTE, MacroSearch,
    SearchConfig, SearchConfigSummary, SearchDecision, SearchMicroSummary, SearchSummary,
    SuccessiveHalvingConfig, capped_action_indices, capped_actions, fast_micro_config,
    wilson_lower_bound,
};

use balatro_rs::{game::Game, stage::Stage};

/// Tunables for the run-level policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MacroConfig {
    /// Keep at least this much money before buying a Joker, unless it is free.
    pub interest_floor: usize,
}

impl Default for MacroConfig {
    fn default() -> Self {
        Self {
            interest_floor: policy::INTEREST_FLOOR,
        }
    }
}

/// Run-level controller. The blind controller will live here as it grows.
#[derive(Debug, Clone, Default)]
pub struct Macro {
    config: MacroConfig,
}

impl Macro {
    pub fn new(config: MacroConfig) -> Self {
        Self { config }
    }

    /// The next non-blind action, if the run policy owns this stage.
    ///
    /// `Blind` and `End` intentionally return `None`: the engine and the
    /// simulation loop hand blind decisions to Micro (and, later, the blind
    /// controller) and stop at End.
    pub fn run_action(&self, game: &Game) -> Option<MacroAction> {
        match game.stage {
            Stage::PreBlind() => Some(MacroAction::SelectBlind(game.next_blind())),
            Stage::PostBlind() => Some(MacroAction::CashOut),
            Stage::Shop() => Some(self.shop_action(game).unwrap_or(MacroAction::LeaveShop)),
            Stage::PackOpen() => Some(policy::pack_action(game).unwrap_or(MacroAction::SkipPack)),
            Stage::Blind(_) | Stage::TarotHand(_) | Stage::SpectralHand(_) | Stage::End(_) => None,
        }
    }

    /// One shop purchase decision, or `None` to leave the shop.
    pub fn shop_action(&self, game: &Game) -> Option<MacroAction> {
        policy::shop_action_with_floor(game, self.config.interest_floor)
    }
}
