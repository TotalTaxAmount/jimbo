//! Deterministic mapping of run-level (macro) actions.
//!
//! A [`MacroAction`] names one decision the run controller can take — a blind
//! choice, a shop purchase, an inventory sale, a consumable use, a pack pick,
//! or a stage transition. The same value executes against the simulator
//! ([`MacroAction::execute_sim`]) and the live client
//! ([`MacroAction::execute_live`]), so a policy can be written once and moved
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
    shop::ShopOffer,
    stage::{Blind, Stage},
};
use log::debug;
use serde::{Deserialize, Serialize};

use crate::balatrobot::{BalatroBot, BotResult};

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
    BuyVoucher(usize),
    BuyPlayingCard(usize),
    BuyPack(usize),

    // --- owned inventory (model inventory indices) -----------------------
    SellJoker(usize),
    SellConsumable(usize),
    UseConsumable { index: usize, targets: Vec<usize> },

    // --- shop transitions -------------------------------------------------
    Reroll,
    LeaveShop,

    // --- open pack --------------------------------------------------------
    PickPackCard { index: usize, targets: Vec<usize> },
    SkipPack,

    // --- post blind -------------------------------------------------------
    CashOut,
}

impl MacroAction {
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
        }
    }

    /// Apply the action to the live client and return the post-action state.
    ///
    /// `game` must be the state the action was chosen from (a fresh import):
    /// shop offers are addressed through the `client_index` they carry. The
    /// typed wrappers validate the client's raw gamestate again before
    /// sending, so a stale or mismatched shelf slot is rejected rather than
    /// buying the wrong item.
    pub async fn execute_live(&self, bot: &BalatroBot, game: &Game) -> BotResult<Game> {
        debug!("macro action (live): {self:?}");
        match self {
            Self::SelectBlind(blind) => {
                require_stage(game, "select blind", |stage| {
                    matches!(stage, Stage::PreBlind())
                })?;
                require_next_blind(game, *blind)?;
                bot.select_blind().await
            }
            Self::SkipBlind(blind) => {
                require_stage(game, "skip blind", |stage| {
                    matches!(stage, Stage::PreBlind())
                })?;
                require_next_blind(game, *blind)?;
                bot.skip_blind().await
            }

            Self::BuyJoker(index) => {
                require_stage(game, "buy joker", |stage| matches!(stage, Stage::Shop()))?;
                bot.buy_joker(live_shop_index(&game.shop.jokers, *index, "joker")?)
                    .await
            }
            Self::BuyConsumable(index) => {
                require_stage(game, "buy consumable", |stage| {
                    matches!(stage, Stage::Shop())
                })?;
                bot.buy_consumable(live_shop_index(
                    &game.shop.consumables,
                    *index,
                    "consumable",
                )?)
                .await
            }
            Self::BuyVoucher(index) => {
                require_stage(game, "buy voucher", |stage| matches!(stage, Stage::Shop()))?;
                let offer = game.shop.vouchers.get(*index).ok_or_else(|| {
                    bot_error_string(format!(
                        "buy voucher: shelf index {index} does not exist ({} offered)",
                        game.shop.vouchers.len()
                    ))
                })?;
                if offer.owned {
                    return Err(bot_error_string(format!(
                        "buy voucher: shelf index {index} was already redeemed"
                    )));
                }
                bot.buy_voucher(live_shop_index(&game.shop.vouchers, *index, "voucher")?)
                    .await
            }
            Self::BuyPlayingCard(index) => {
                require_stage(game, "buy playing card", |stage| {
                    matches!(stage, Stage::Shop())
                })?;
                bot.buy_playing_card(live_shop_index(&game.shop.cards, *index, "playing card")?)
                    .await
            }
            Self::BuyPack(index) => {
                require_stage(game, "buy pack", |stage| matches!(stage, Stage::Shop()))?;
                bot.buy_pack(live_shop_index(&game.shop.packs, *index, "pack")?)
                    .await
            }

            // Inventory order is imported unchanged, so the model index is
            // the client's index. Validate it against the model first.
            Self::SellJoker(index) => {
                require_inventory(&game.jokers, *index, "sell joker")?;
                bot.sell_joker(*index).await
            }
            Self::SellConsumable(index) => {
                require_inventory(&game.consumables, *index, "sell consumable")?;
                bot.sell_consumable(*index).await
            }
            Self::UseConsumable { index, targets } => {
                let consumable = *game.consumables.get(*index).ok_or_else(|| {
                    bot_error_string(format!(
                        "use consumable {index}: the model holds {} consumable(s)",
                        game.consumables.len()
                    ))
                })?;
                validate_targets(
                    game.available.cards().len(),
                    consumable_target_range(&consumable),
                    targets,
                )
                .map_err(|reason| bot_error_string(format!("use consumable {index}: {reason}")))?;
                bot.use_consumable(*index, targets).await
            }

            Self::Reroll => {
                require_stage(game, "reroll", |stage| matches!(stage, Stage::Shop()))?;
                bot.reroll().await
            }
            Self::LeaveShop => {
                require_stage(game, "leave shop", |stage| matches!(stage, Stage::Shop()))?;
                bot.next_round().await
            }

            Self::PickPackCard { index, targets } => {
                require_stage(game, "pick pack card", |stage| {
                    matches!(stage, Stage::PackOpen())
                })?;
                let content = game
                    .open_pack
                    .as_ref()
                    .and_then(|open| open.contents.get(*index))
                    .ok_or_else(|| {
                        bot_error_string(format!(
                            "pick pack card {index}: no such card in the open pack"
                        ))
                    })?;
                validate_targets(
                    game.available.cards().len(),
                    content_targets(content),
                    targets,
                )
                .map_err(|reason| bot_error_string(format!("pick pack card {index}: {reason}")))?;
                bot.pick_pack(*index, targets).await
            }
            Self::SkipPack => {
                require_stage(game, "skip pack", |stage| {
                    matches!(stage, Stage::PackOpen())
                })?;
                bot.skip_pack().await
            }

            Self::CashOut => {
                require_stage(game, "cash out", |stage| {
                    matches!(stage, Stage::PostBlind())
                })?;
                bot.cash_out().await
            }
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
pub(crate) fn content_targets(content: &PackContent) -> (usize, usize) {
    match content {
        PackContent::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets()),
        PackContent::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets()),
        _ => (0, 0),
    }
}

/// Validate a target list against a card's range and the current hand.
fn validate_targets(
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

/// Resolve a model shelf index to the client's offer index.
fn live_shop_index<T>(offers: &[ShopOffer<T>], index: usize, kind: &str) -> BotResult<usize> {
    let offer = offers.get(index).ok_or_else(|| {
        bot_error_string(format!(
            "buy {kind}: shelf index {index} does not exist ({} offered)",
            offers.len()
        ))
    })?;
    offer.client_index().ok_or_else(|| {
        bot_error_string(format!(
            "buy {kind}: shelf index {index} has no client index; \
             the offer was not imported from a live shop"
        ))
    })
}

fn require_inventory<T>(items: &[T], index: usize, action: &str) -> BotResult<()> {
    if index < items.len() {
        Ok(())
    } else {
        Err(bot_error_string(format!(
            "{action}: index {index} is out of range ({} held)",
            items.len()
        )))
    }
}

fn require_stage(game: &Game, action: &str, allowed: impl Fn(&Stage) -> bool) -> BotResult<()> {
    if allowed(&game.stage) {
        Ok(())
    } else {
        Err(bot_error_string(format!(
            "{action}: model stage {:?} does not allow this action",
            game.stage
        )))
    }
}

/// The client defines which blind is on deck, so a blind action must name
/// that blind. This prevents a stale plan from skipping or entering the
/// wrong one.
fn require_next_blind(game: &Game, blind: Blind) -> BotResult<()> {
    let expected = game.next_blind();
    if blind == expected {
        Ok(())
    } else {
        Err(bot_error_string(format!(
            "blind action names {blind:?}, but the next blind is {expected:?} \
             (current {:?})",
            game.blind
        )))
    }
}

fn bot_error_string(message: String) -> Box<dyn std::error::Error + Send + Sync> {
    message.into()
}

#[cfg(test)]
mod tests;
