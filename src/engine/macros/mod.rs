//! Run-level macro policy facade.
//!
//! The policy, legal-action enumeration, observation encoding, and exploration
//! live in `jimbo-macro`. The transition logger and Monte Carlo search need the
//! root runtime and stay in this crate.

pub use jimbo_macro::*;

pub mod logging;
pub mod search;

pub use logging::{
    MicroConfigSummary, MicroOutcome, MicroSummary, SCHEMA_NAME, SCHEMA_VERSION, TransitionLogger,
    TransitionRecord,
};
pub use search::{
    ActionSearchStats, FAST_MICRO_PROFILE, FAST_MICRO_WORLDS, GAME_WIN_ANTE, MacroSearch,
    SearchConfig, SearchConfigSummary, SearchDecision, SearchMicroSummary, SearchSummary,
    SuccessiveHalvingConfig, capped_action_indices, capped_actions, fast_micro_config,
    wilson_lower_bound,
};
