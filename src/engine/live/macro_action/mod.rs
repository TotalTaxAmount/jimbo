//! Live execution for macro actions.

use balatro_rs::{
    game::Game,
    joker::Jokers,
    shop::ShopOffer,
    stage::{Blind, Stage},
};
use jimbo_client::{BalatroBot, BotResult};
use jimbo_macro::{MacroAction, consumable_target_range, content_targets, validate_targets};
use log::debug;

/// Apply a [`MacroAction`] to the live client and return the post-action state.
///
/// The trait is sealed to this workspace; a boxed-future signature would only
/// add noise for the few call sites here.
#[allow(async_fn_in_trait)]
pub trait ExecuteLive {
    async fn execute_live(&self, bot: &BalatroBot, game: &Game) -> BotResult<Game>;
}

impl ExecuteLive for MacroAction {
    /// Apply the action to the live client and return the post-action state.
    ///
    /// `game` must be the state the action was chosen from (a fresh import):
    /// shop offers are addressed through the `client_index` they carry. The
    /// typed wrappers validate the client's raw gamestate again before
    /// sending, so a stale or mismatched shelf slot is rejected rather than
    /// buying the wrong item.
    async fn execute_live(&self, bot: &BalatroBot, game: &Game) -> BotResult<Game> {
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
            Self::BuyAndUseConsumable(index) => {
                require_stage(game, "buy and use consumable", |stage| {
                    matches!(stage, Stage::Shop())
                })?;
                let consumable = game
                    .shop
                    .consumables
                    .get(*index)
                    .ok_or_else(|| {
                        bot_error_string(format!(
                            "buy and use consumable: shelf index {index} does not exist"
                        ))
                    })?
                    .item;
                validate_targets(0, consumable_target_range(&consumable), &[]).map_err(
                    |reason| bot_error_string(format!("buy and use consumable: {reason}")),
                )?;
                if matches!(
                    &consumable,
                    balatro_rs::consumable::Consumable::Spectral(spectral)
                        if spectral.requires_hand()
                ) {
                    return Err(bot_error_string(
                        "buy and use consumable: spectral requires a hand".to_string(),
                    ));
                }
                if !game.consumable_effect_space_ok(&consumable) {
                    return Err(bot_error_string(
                        "buy and use consumable: effect has no space".to_string(),
                    ));
                }
                let client_index = live_shop_index(&game.shop.consumables, *index, "consumable")?;
                if game.consumables.len() < game.consumable_slots() {
                    let after_buy = bot.buy_consumable(client_index).await?;
                    let held_index = after_buy
                        .consumables
                        .iter()
                        .rposition(|held| *held == consumable)
                        .ok_or_else(|| {
                            bot_error_string(
                                "buy and use consumable: purchased item is not in inventory"
                                    .to_string(),
                            )
                        })?;
                    bot.use_consumable(held_index, &[]).await
                } else {
                    bot.buy_and_use_consumable(client_index).await
                }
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
                require_sellable_joker(&game.jokers, *index)?;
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

            // A control action: Micro owns the next live blind step, so there
            // is nothing to send to the client.
            Self::ContinueBlind => Ok(game.clone()),
        }
    }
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

fn require_sellable_joker(jokers: &[Jokers], index: usize) -> BotResult<()> {
    require_inventory(jokers, index, "sell joker")?;
    if jokers[index].stickers().eternal {
        return Err(bot_error_string(format!(
            "sell joker: index {index} is Eternal and cannot be sold"
        )));
    }
    Ok(())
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
