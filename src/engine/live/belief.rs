//! Live hidden-hand sort observation.
//!
//! The client sorts hidden cards together with visible ones, so the resulting
//! hidden/visible pattern constrains the hidden identities. This module owns
//! the RPC calls; the belief model itself lives in `jimbo_micro`.

use std::error::Error;

use balatro_rs::{action::SortBy, card::Card, game::Game};
use jimbo_client::BalatroBot;
use jimbo_micro::belief::{SortObservation, SortPattern};

/// Obtain the rank and suit hidden/visible patterns from the live client and
/// restore the original hand order.
///
/// This is deliberately not wired into the engine step loop: observing sort
/// patterns costs two extra RPC round-trips and a rearrange. Call it from an
/// explicit hidden-hand preprocessing path, once per decision and from that
/// decision's gamestate, so reveal/redraw changes are re-observed. On an error
/// after sorting, the live hand may be left in the last sorted order; callers
/// should re-read the gamestate before acting.
pub async fn observe_sort_patterns(
    bot: &BalatroBot,
) -> Result<SortObservation, Box<dyn Error + Send + Sync>> {
    let before = bot.get_gamestate().await?;
    observe_sort_patterns_from(bot, &before).await
}

/// [`observe_sort_patterns`] using an already-fetched game state.
pub async fn observe_sort_patterns_from(
    bot: &BalatroBot,
    before: &Game,
) -> Result<SortObservation, Box<dyn Error + Send + Sync>> {
    let original_ids = card_ids(&before.available.cards());
    let hidden_ids = before.hidden_card_ids().clone();

    if hidden_ids.is_empty() {
        let flags = vec![false; original_ids.len()];
        return Ok(SortObservation {
            rank: SortPattern::new(flags.clone()),
            suit: SortPattern::new(flags),
            restored: before.clone(),
        });
    }

    let rank_game = bot.sort_hand(SortBy::Rank).await?;
    let rank = SortPattern::from_sorted_ids(&card_ids(&rank_game.available.cards()), &hidden_ids);

    let suit_game = bot.sort_hand(SortBy::Suit).await?;
    let suit = SortPattern::from_sorted_ids(&card_ids(&suit_game.available.cards()), &hidden_ids);

    let current_ids = card_ids(&suit_game.available.cards());
    let order = restore_order(&original_ids, &current_ids)
        .ok_or("live hand changed while observing sort patterns")?;
    let restored = bot.rearrange_hand(&order).await?;

    Ok(SortObservation {
        rank,
        suit,
        restored,
    })
}

fn card_ids(cards: &[Card]) -> Vec<usize> {
    cards.iter().map(|card| card.id).collect()
}

/// Build the `rearrange` order that puts `current_ids` back into the order of
/// `original_ids`. Each entry is a current index.
fn restore_order(original_ids: &[usize], current_ids: &[usize]) -> Option<Vec<usize>> {
    if original_ids.len() != current_ids.len() {
        return None;
    }
    let mut order = Vec::with_capacity(original_ids.len());
    for id in original_ids {
        let position = current_ids.iter().position(|current| current == id)?;
        order.push(position);
    }
    Some(order)
}

#[cfg(test)]
mod tests;
