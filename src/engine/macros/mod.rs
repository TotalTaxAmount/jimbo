//! Run-level (macro) policy and actions.
//!
//! `Macro` chooses run and blind decisions; `action` maps those decisions to
//! the simulator and the live client. It does not execute Micro itself — the
//! engine and the simulation run loop orchestrate the two layers.

mod action;
pub mod policy;

pub use action::MacroAction;
pub use policy::shop_action;

use balatro_rs::{
    game::Game,
    stage::{Blind, BlindExt, Stage},
};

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
            Stage::PreBlind() => {
                let blind = game.blind.map(|blind| blind.next()).unwrap_or(Blind::Small);
                Some(MacroAction::SelectBlind(blind))
            }
            Stage::PostBlind() => Some(MacroAction::CashOut),
            Stage::Shop() => Some(self.shop_action(game).unwrap_or(MacroAction::LeaveShop)),
            Stage::PackOpen() => Some(MacroAction::SkipPack),
            Stage::Blind(_) | Stage::TarotHand(_) | Stage::SpectralHand(_) | Stage::End(_) => None,
        }
    }

    /// One shop purchase decision, or `None` to leave the shop.
    pub fn shop_action(&self, game: &Game) -> Option<MacroAction> {
        policy::shop_action_with_floor(game, self.config.interest_floor)
    }
}
