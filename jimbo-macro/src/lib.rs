//! Run-level (macro) policy and actions.
//!
//! `Macro` chooses run and blind decisions; `macro_action` maps those decisions
//! to the simulator and the live client. It does not execute Micro itself — the
//! engine and the simulation run loop orchestrate the two layers.
//!
//! Around the policy:
//!
//! - `observation` encodes a versioned, hidden-safe macro observation,
//! - `legal_actions` enumerates legal macro actions with stable indices,
//! - `exploration` adds deterministic epsilon-greedy sampling for RL data.
//!
//! The root `jimbo` crate layers the transition logger and Monte Carlo search
//! on top because both need the run loop.

pub mod exploration;
pub mod legal_actions;
mod macro_action;
pub mod observation;
pub mod policy;
#[cfg(test)]
mod test_support;
mod util;

pub use exploration::{Choice, Exploration};
pub use legal_actions::{
    LegalActionRecord, legal_action_index, legal_action_records, legal_macro_actions, legal_mask,
};
pub use macro_action::{MacroAction, consumable_target_range, content_targets, validate_targets};
pub use observation::{
    CurrentBlindObs, LastBlindFeedback, LastBlindObs, MacroObservation, MicroContext,
    MicroContextObs, MicroEstimate, observation_schema_name, observation_schema_version,
};
pub use policy::shop_action;
pub use policy::{POLICY_ID, POLICY_REVISION, policy_config_hash};

use balatro_rs::{game::Game, stage::Stage};

use jimbo_types::BlindIntent;

/// Run-level controller. The blind controller will live here as it grows.
#[derive(Debug, Clone, Default)]
pub struct Macro {
    /// No persistent policy state yet; retire stateful assumptions first.
    _private: (),
}

impl Macro {
    /// The next non-blind action, if the run policy owns this stage.
    ///
    /// `Blind` and `End` intentionally return `None`: the engine calls
    /// [`Self::blind_action`] first and then hands hand decisions to Micro,
    /// and stops at End.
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
        policy::shop_action(game)
    }

    /// One in-blind action Macro wants before Micro plans a hand.
    ///
    /// The caller may ask repeatedly: non-continue sales/uses keep the blind
    /// open, and [`MacroAction::ContinueBlind`] hands exactly one play/discard
    /// to Micro before the next prompt. This is where sales that require macro
    /// judgment happen: the cheapest non-eternal Joker sale against Verdant
    /// Leaf, a Luchador sale that disables the active Boss Blind, or a
    /// positive-value consumable use. `None` means the stage is not a blind.
    /// Inside a blind with nothing to do, the method returns
    /// [`MacroAction::ContinueBlind`], which is a no-op control action.
    pub fn blind_action(&self, game: &Game) -> Option<MacroAction> {
        if !matches!(game.stage, Stage::Blind(_)) {
            return None;
        }
        Some(policy::blind_action(game).unwrap_or(MacroAction::ContinueBlind))
    }

    /// An in-hand Tarot/Spectral Macro wants to use before Micro takes a blind
    /// step.
    ///
    /// Kept as the consumable-only view for callers that specifically ask for
    /// one. New blind orchestration should use [`Self::blind_action`], which
    /// also owns Joker sales and the continue control action.
    pub fn blind_consumable(&self, game: &Game) -> Option<MacroAction> {
        if !matches!(game.stage, Stage::Blind(_)) {
            return None;
        }
        policy::blind_consumable_action(game)
    }

    /// The blind intent Macro wants Micro to plan for, if any.
    ///
    /// `None` means "use the existing Micro planner unchanged". Only the
    /// first-hand DNA and first-discard Trading Card setup rules are wired so
    /// far; clear/farm/dig selection is deliberately left to future work.
    pub fn blind_intent(&self, game: &Game) -> Option<BlindIntent> {
        if !matches!(game.stage, Stage::Blind(_)) {
            return None;
        }
        let has_joker = |id: &str| game.jokers.iter().any(|joker| joker.id() == id);
        let hand_non_empty = !game.available.cards().is_empty();

        // DNA only pays on the first hand, and it must be a play.
        if has_joker("j_dna")
            && game.hands_played_this_round == 0
            && game.plays > 0
            && hand_non_empty
        {
            return Some(BlindIntent::Setup {
                play_count: 1,
                discard_count: 0,
            });
        }

        // Trading Card only pays on the first discard. After the first hand
        // has been consumed the DNA branch no longer applies, so the opening
        // discard can still use this setup.
        if has_joker("j_trading")
            && game.discards_remaining == game.discards_per_round()
            && game.discards_remaining > 0
            && hand_non_empty
        {
            return Some(BlindIntent::Setup {
                play_count: 0,
                discard_count: 1,
            });
        }

        None
    }
}

#[cfg(test)]
mod tests;
