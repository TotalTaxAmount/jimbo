//! Deterministic mapping of run-level (macro) actions.
//!
//! A [`MacroAction`] names one decision the run controller can take — a blind
//! choice, a shop purchase, an inventory sale, a consumable use, a pack pick,
//! or a stage transition. The same value executes against the simulator
//! ([`MacroAction::execute_sim`]) and the live client
//! in the root engine's live layer, so a policy can be written once and moved
//! between the two.
//!
//! This module only maps actions. It contains no policy and makes no shop
//! decisions: callers choose the action, and every call either applies it or
//! returns an error.
//!
//! # Index conventions
//!
//! Every index is a **model** index, never a client index:
//!
//! | Action field | Model source |
//! |---|---|
//! | `Buy*` | `game.shop.{jokers,consumables,vouchers,cards,packs}` |
//! | `Sell*`, `UseConsumable.index` | `game.jokers`, `game.consumables` |
//! | `PickPackCard.index` | `game.open_pack.contents` |
//! | `targets` | 0-based positions in `game.available.cards()` |
//!
//! Live execution maps shop shelf indices through `ShopOffer::client_index`
//! (jokers, consumables, and playing cards share the client's mixed
//! `shop.cards` order; vouchers and packs each use their own area). Imported
//! inventories and pack contents keep the client's order, so their model
//! indices are sent unchanged.
//!
//! # Targets
//!
//! Target-bearing Tarots/Spectrals receive hand positions. The simulator
//! selects exactly those positions (see `Game::select_hand_indices`) before
//! applying and clears the selection afterwards, matching the client's
//! tarot/spectral endpoints, which replace the highlight wholesale. A target
//! list must satisfy the card's `min_targets()`/`max_targets()`, must be free
//! of duplicates, and must be in range; anything else is rejected on both
//! sides instead of being silently dropped.

use std::collections::HashSet;

use balatro_rs::{
    action::Action,
    consumable::Consumable,
    error::GameError,
    game::Game,
    pack::PackContent,
    stage::{Blind, Stage},
};
use log::debug;
use serde::{Deserialize, Serialize};

use super::observation::blind_key;

/// One run-level action, addressable in the simulator and the live client.
///
/// See the [module docs](self) for the index conventions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MacroAction {
    // --- blind select ----------------------------------------------------
    SelectBlind(Blind),
    SkipBlind(Blind),

    // --- shop shelf purchases (model shelf indices) ----------------------
    BuyJoker(usize),
    BuyConsumable(usize),
    BuyAndUseConsumable(usize),
    BuyVoucher(usize),
    BuyPlayingCard(usize),
    BuyPack(usize),

    // --- owned inventory (model inventory indices) -----------------------
    SellJoker(usize),
    SellConsumable(usize),
    UseConsumable {
        index: usize,
        targets: Vec<usize>,
    },

    // --- shop transitions -------------------------------------------------
    Reroll,
    LeaveShop,

    // --- open pack --------------------------------------------------------
    PickPackCard {
        index: usize,
        targets: Vec<usize>,
    },
    SkipPack,

    // --- post blind -------------------------------------------------------
    CashOut,

    // --- in-blind controls -------------------------------------------------
    /// Leave the blind to Micro after Macro has finished its in-blind actions.
    ContinueBlind,
}

impl MacroAction {
    /// Whether this is a strategic macro decision worth spending search
    /// rollouts on.
    ///
    /// Routine, Micro-driven steps (pack picks, cash-out, and shelf buys that
    /// do not change the build) are skipped by `--search-hard-only`; blind
    /// selection, shop exit, Joker/consumable inventory changes, and rerolls
    /// keep search.
    pub fn is_hard_decision(&self) -> bool {
        matches!(
            self,
            Self::SelectBlind(_)
                | Self::SkipBlind(_)
                | Self::BuyJoker(_)
                | Self::SellJoker(_)
                | Self::SellConsumable(_)
                | Self::UseConsumable { .. }
                | Self::Reroll
                | Self::LeaveShop
        )
    }

    /// Stable, human-readable encoding used by logs and dataset manifests.
    ///
    /// The key is independent of Rust's `Debug` output, so it can be compared
    /// across runs and schema versions.
    pub fn key(&self) -> String {
        match self {
            Self::SelectBlind(blind) => format!("select_blind:{}", blind_key(*blind)),
            Self::SkipBlind(blind) => format!("skip_blind:{}", blind_key(*blind)),
            Self::BuyJoker(index) => format!("buy_joker:{index}"),
            Self::BuyConsumable(index) => format!("buy_consumable:{index}"),
            Self::BuyAndUseConsumable(index) => {
                format!("buy_and_use_consumable:{index}")
            }
            Self::BuyVoucher(index) => format!("buy_voucher:{index}"),
            Self::BuyPlayingCard(index) => format!("buy_playing_card:{index}"),
            Self::BuyPack(index) => format!("buy_pack:{index}"),
            Self::SellJoker(index) => format!("sell_joker:{index}"),
            Self::SellConsumable(index) => format!("sell_consumable:{index}"),
            Self::UseConsumable { index, targets } => {
                format!("use_consumable:{index}:{}", target_key(targets))
            }
            Self::Reroll => "reroll".to_string(),
            Self::LeaveShop => "leave_shop".to_string(),
            Self::PickPackCard { index, targets } => {
                format!("pick_pack_card:{index}:{}", target_key(targets))
            }
            Self::SkipPack => "skip_pack".to_string(),
            Self::CashOut => "cash_out".to_string(),
            Self::ContinueBlind => "continue_blind".to_string(),
        }
    }

    /// Apply the action to a simulator game.
    ///
    /// The action is resolved against the current state and handed to
    /// `Game::handle_action`, so stage legality, affordability, and slot
    /// limits are enforced by the same code path the simulator uses for any
    /// other action.
    pub fn execute_sim(&self, game: &mut Game) -> Result<(), GameError> {
        debug!("macro action (sim): {self:?}");
        match self {
            Self::SelectBlind(blind) => game.handle_action(Action::SelectBlind(*blind)),
            Self::SkipBlind(blind) => game.handle_action(Action::SkipBlind(*blind)),

            Self::BuyJoker(index) => {
                let joker = game
                    .shop
                    .jokers
                    .get(*index)
                    .ok_or(GameError::InvalidAction)?
                    .item
                    .clone();
                game.handle_action(Action::BuyJoker(joker))
            }
            Self::BuyConsumable(index) => {
                let consumable = game
                    .shop
                    .consumables
                    .get(*index)
                    .ok_or(GameError::InvalidAction)?
                    .item;
                game.handle_action(Action::BuyConsumable(consumable))
            }
            Self::BuyAndUseConsumable(index) => {
                let consumable = game
                    .shop
                    .consumables
                    .get(*index)
                    .ok_or(GameError::InvalidAction)?
                    .item;
                game.handle_action(Action::BuyAndUseConsumable(consumable))
            }
            Self::BuyVoucher(index) => {
                let voucher = game
                    .shop
                    .vouchers
                    .get(*index)
                    .ok_or(GameError::InvalidAction)?
                    .item;
                game.handle_action(Action::BuyVoucher(voucher))
            }
            Self::BuyPlayingCard(index) => {
                let card = game
                    .shop
                    .cards
                    .get(*index)
                    .ok_or(GameError::InvalidAction)?
                    .item;
                game.handle_action(Action::BuyPlayingCard(card))
            }
            Self::BuyPack(index) => {
                let pack = game
                    .shop
                    .packs
                    .get(*index)
                    .ok_or(GameError::InvalidAction)?
                    .item
                    .clone();
                game.handle_action(Action::BuyPack(pack))
            }

            Self::SellJoker(index) => game.handle_action(Action::SellJoker(*index)),
            Self::SellConsumable(index) => game.handle_action(Action::SellConsumable(*index)),
            Self::UseConsumable { index, targets } => {
                let consumable = *game
                    .consumables
                    .get(*index)
                    .ok_or(GameError::InvalidAction)?;
                validate_targets(
                    game.available.cards().len(),
                    consumable_target_range(&consumable),
                    targets,
                )
                .map_err(|_| GameError::InvalidAction)?;
                if targets.is_empty() {
                    game.handle_action(Action::UseConsumable(consumable))
                } else {
                    game.select_hand_indices(targets)?;
                    let result = game.handle_action(Action::UseConsumable(consumable));
                    game.clear_hand_selection();
                    result
                }
            }

            Self::Reroll => game.handle_action(Action::Reroll()),
            Self::LeaveShop => game.handle_action(Action::NextRound()),

            Self::PickPackCard { index, targets } => {
                let content = game
                    .open_pack
                    .as_ref()
                    .and_then(|open| open.contents.get(*index))
                    .cloned()
                    .ok_or(GameError::InvalidAction)?;
                validate_targets(
                    game.available.cards().len(),
                    content_targets(&content),
                    targets,
                )
                .map_err(|_| GameError::InvalidAction)?;
                if targets.is_empty() {
                    return game.handle_action(Action::PickPackCard(content));
                }
                // Select before consuming the pick so a bad target cannot
                // spend the pack choice. A target-bearing pick moves the
                // stage to TarotHand/SpectralHand; apply it immediately.
                game.select_hand_indices(targets)?;
                let result = game
                    .handle_action(Action::PickPackCard(content))
                    .and_then(|()| match game.stage {
                        Stage::TarotHand(_) => game.handle_action(Action::ApplyTarot()),
                        Stage::SpectralHand(_) => game.handle_action(Action::ApplySpectral()),
                        _ => Err(GameError::InvalidAction),
                    });
                game.clear_hand_selection();
                result
            }
            Self::SkipPack => game.handle_action(Action::SkipPack()),

            Self::CashOut => game.handle_action(Action::CashOut(game.reward)),

            // A control action: it hands the current blind to Micro and does
            // not change simulator state.
            Self::ContinueBlind => Ok(()),
        }
    }
}

fn target_key(targets: &[usize]) -> String {
    let inner = targets
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!("[{inner}]")
}

/// The `(min, max)` target range of a shop/inventory consumable.
pub fn consumable_target_range(consumable: &Consumable) -> (usize, usize) {
    match consumable {
        Consumable::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets()),
        Consumable::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets()),
        Consumable::Planet(_) => (0, 0),
    }
}

/// The `(min, max)` target range of a pack content.
pub fn content_targets(content: &PackContent) -> (usize, usize) {
    match content {
        PackContent::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets()),
        PackContent::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets()),
        _ => (0, 0),
    }
}

/// Validate a target list against a card's range and the current hand.
pub fn validate_targets(
    hand_len: usize,
    (min, max): (usize, usize),
    targets: &[usize],
) -> Result<(), String> {
    if targets.len() < min || targets.len() > max {
        return Err(format!(
            "expected {min}..={max} target card(s), got {}",
            targets.len()
        ));
    }
    let mut seen = HashSet::new();
    for &target in targets {
        if !seen.insert(target) {
            return Err(format!("target card {target} is listed twice"));
        }
        if target >= hand_len {
            return Err(format!(
                "target card {target} is out of range: the hand has {hand_len} card(s)"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
