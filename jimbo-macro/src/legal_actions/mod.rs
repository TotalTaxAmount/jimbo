//! Legal macro-action enumeration.
//!
//! [`legal_macro_actions`] lists every run-controller action that should be
//! accepted by the simulator right now. It is intentionally stage-scoped:
//!
//! | Stage | Actions |
//! |---|---|
//! | `PreBlind` | `SelectBlind(next)`, `SkipBlind(next)` (Boss cannot be skipped) |
//! | `PostBlind` | `CashOut` |
//! | `Shop` | affordable buys, sells, usable consumables, `Reroll`, `LeaveShop` |
//! | `PackOpen` | non-eternal `SellJoker`, `PickPackCard` for each legal pick/target set, `SkipPack` |
//! | `Blind` | non-eternal `SellJoker`, usable consumables + target sets, `ContinueBlind` |
//! | `TarotHand`, `SpectralHand`, `End` | none (Micro/pack controller owns these) |
//!
//! A blind lists `ContinueBlind` only when there is at least one real in-blind
//! macro action. A blind with no sellable Joker and no usable consumable
//! returns an empty list, so callers are not forced to ask Macro on every
//! blind.
//!
//! Order is deterministic: shelf and inventory indices ascend, and the
//! transition actions come last. An action's position in this list is its
//! stable index for a legal mask / one-hot encoding.
//!
//! Legality mirrors the simulator's own checks (`Game::handle_action`):
//! affordability (including Credit Card debt), Joker/consumable/deck capacity,
//! voucher ownership, free/paid rerolls, and target cardinality.

use balatro_rs::{
    consumable::Consumable,
    game::Game,
    joker::Jokers,
    pack::{PackCategory, PackContent},
    spectral::Spectral,
    stage::{Blind, Stage},
    tarot::Tarot,
};
use itertools::Itertools;
use serde::{Deserialize, Serialize};

use super::{
    MacroAction,
    macro_action::{consumable_target_range, content_targets},
};
use crate::util::deck_has_room;

/// One legal action plus its index in the enumerated list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalActionRecord {
    pub index: usize,
    pub key: String,
    pub action: MacroAction,
}

/// Enumerate the run controller's legal actions for the current stage.
pub fn legal_macro_actions(game: &Game) -> Vec<MacroAction> {
    match game.stage {
        Stage::PreBlind() => pre_blind_actions(game),
        Stage::PostBlind() => vec![MacroAction::CashOut],
        Stage::Shop() => shop_actions(game),
        Stage::PackOpen() => pack_actions(game),
        Stage::Blind(_) => blind_actions(game),
        Stage::TarotHand(_) | Stage::SpectralHand(_) | Stage::End(_) => Vec::new(),
    }
}

/// Index/action/key records for a legal-action list.
pub fn legal_action_records(actions: &[MacroAction]) -> Vec<LegalActionRecord> {
    actions
        .iter()
        .enumerate()
        .map(|(index, action)| LegalActionRecord {
            index,
            key: action.key(),
            action: action.clone(),
        })
        .collect()
}

/// Legal mask over the enumerated list. Every listed action is legal, so the
/// mask is all ones; the length is the action-space size for this step.
pub fn legal_mask(actions: &[MacroAction]) -> Vec<u8> {
    vec![1; actions.len()]
}

/// Position of `chosen` in `actions`, if present.
pub fn legal_action_index(actions: &[MacroAction], chosen: &MacroAction) -> Option<usize> {
    actions.iter().position(|action| action == chosen)
}

fn pre_blind_actions(game: &Game) -> Vec<MacroAction> {
    let next = game.next_blind();
    let mut actions = vec![MacroAction::SelectBlind(next)];
    // The client and simulator both refuse to skip a Boss Blind.
    if next != Blind::Boss {
        actions.push(MacroAction::SkipBlind(next));
    }
    actions
}

fn shop_actions(game: &Game) -> Vec<MacroAction> {
    let discount = game.vouchers.discount_pct();
    let mut actions = Vec::new();

    for (index, offer) in game.shop.jokers.iter().enumerate() {
        let cost = offer.effective_cost(discount);
        if joker_slots_after(game, &offer.item) > game.jokers.len() && can_afford(game, cost) {
            actions.push(MacroAction::BuyJoker(index));
        }
    }

    for index in 0..game.shop.consumables.len() {
        let cost = consumable_cost(game, index, discount);
        if game.consumables.len() < game.consumable_slots() && can_afford(game, cost) {
            actions.push(MacroAction::BuyConsumable(index));
        }
    }
    for (index, offer) in game.shop.consumables.iter().enumerate() {
        // Targetless consumables can be bought and used immediately even when
        // the consumable slots are full. Keep this action available alongside
        // BuyConsumable so the policy can choose to hold the item instead.
        let (min_targets, max_targets) = consumable_target_range(&offer.item);
        let requires_hand = matches!(
            &offer.item,
            Consumable::Spectral(spectral) if spectral.requires_hand()
        );
        let cost = consumable_cost(game, index, discount);
        if min_targets == 0
            && max_targets == 0
            && !requires_hand
            && game.consumable_effect_space_ok(&offer.item)
            && can_afford(game, cost)
        {
            actions.push(MacroAction::BuyAndUseConsumable(index));
        }
    }

    for (index, offer) in game.shop.vouchers.iter().enumerate() {
        // Vouchers are never discounted and cannot be bought into debt.
        let cost = offer.effective_cost(0);
        if !offer.owned && !game.vouchers.has(offer.item) && cost <= game.money {
            actions.push(MacroAction::BuyVoucher(index));
        }
    }

    for (index, offer) in game.shop.cards.iter().enumerate() {
        let cost = offer.effective_cost(discount);
        if deck_has_room(game) && can_afford(game, cost) {
            actions.push(MacroAction::BuyPlayingCard(index));
        }
    }

    for (index, offer) in game.shop.packs.iter().enumerate() {
        if can_afford(game, pack_cost(game, index, offer.item.category, discount)) {
            actions.push(MacroAction::BuyPack(index));
        }
    }

    for (index, joker) in game.jokers.iter().enumerate() {
        if !joker.stickers().eternal {
            actions.push(MacroAction::SellJoker(index));
        }
    }
    for index in 0..game.consumables.len() {
        actions.push(MacroAction::SellConsumable(index));
    }
    for (index, consumable) in game.consumables.iter().enumerate() {
        if let Some(action) = usable_consumable(game, index, consumable) {
            actions.push(action);
        }
    }

    if game.free_rerolls > 0 || can_afford(game, game.reroll_cost) {
        actions.push(MacroAction::Reroll);
    }
    actions.push(MacroAction::LeaveShop);
    actions
}

/// In-blind macro actions: Joker and consumable sales, in-hand consumable
/// uses, and the control action that hands the blind to Micro.
///
/// Joker sell indices ascend, then consumable sell indices ascend, then
/// consumable target sets in inventory order. `ContinueBlind` is last so it
/// remains the stable "no state change" choice.
/// A list with no sell and no usable consumable is empty; `ContinueBlind` is
/// only listed when Macro has at least one real alternative.
///
/// Planets are included here because they are legal in a blind and can matter
/// for a focused hand. A target set is enumerated with the same cardinality
/// helper the pack path uses, so the list never contains an out-of-range,
/// duplicate, or wrong-size target.
fn blind_actions(game: &Game) -> Vec<MacroAction> {
    let hand_len = game.available.cards().len();
    let mut actions = Vec::new();
    for (index, joker) in game.jokers.iter().enumerate() {
        if !joker.stickers().eternal {
            actions.push(MacroAction::SellJoker(index));
        }
    }
    for index in 0..game.consumables.len() {
        actions.push(MacroAction::SellConsumable(index));
    }
    for (index, consumable) in game.consumables.iter().enumerate() {
        if !matches!(
            consumable,
            Consumable::Tarot(_) | Consumable::Spectral(_) | Consumable::Planet(_)
        ) || !game.consumable_effect_space_ok(consumable)
        {
            continue;
        }
        let (min_targets, max_targets) = consumable_target_range(consumable);
        let ordered = matches!(consumable, Consumable::Tarot(Tarot::Death));
        for targets in target_combinations(hand_len, min_targets, max_targets, ordered) {
            actions.push(MacroAction::UseConsumable { index, targets });
        }
    }
    if !actions.is_empty() {
        actions.push(MacroAction::ContinueBlind);
    }
    actions
}

fn pack_actions(game: &Game) -> Vec<MacroAction> {
    let Some(open) = game.open_pack.as_ref() else {
        return vec![MacroAction::SkipPack];
    };
    let mut actions = Vec::new();
    let hand_len = game.available.cards().len();

    for (index, content) in open.contents.iter().enumerate() {
        if !pack_content_legal(game, content) {
            continue;
        }
        let (min_targets, max_targets) = content_targets(content);
        let ordered = matches!(content, PackContent::Tarot(Tarot::Death));
        for targets in target_combinations(hand_len, min_targets, max_targets, ordered) {
            actions.push(MacroAction::PickPackCard { index, targets });
        }
    }
    // Selling is legal while a pack is open and does not depend on a
    // replacement being available. Eternal Jokers are never sellable.
    for (index, joker) in game.jokers.iter().enumerate() {
        if !joker.stickers().eternal {
            actions.push(MacroAction::SellJoker(index));
        }
    }
    actions.push(MacroAction::SkipPack);
    actions
}

/// Target combinations in ascending cardinality/lexicographic order.
fn target_combinations(
    hand_len: usize,
    min_targets: usize,
    max_targets: usize,
    ordered: bool,
) -> Vec<Vec<usize>> {
    let max_targets = max_targets.min(hand_len);
    if max_targets == 0 {
        return if min_targets == 0 {
            vec![Vec::new()]
        } else {
            Vec::new()
        };
    }
    if min_targets > max_targets {
        return Vec::new();
    }
    if ordered {
        (min_targets..=max_targets)
            .flat_map(|count| (0..hand_len).permutations(count))
            .collect()
    } else {
        (min_targets..=max_targets)
            .flat_map(|count| (0..hand_len).combinations(count))
            .collect()
    }
}

fn usable_consumable(game: &Game, index: usize, consumable: &Consumable) -> Option<MacroAction> {
    // Shop use is outside a blind: hand-touching Tarots/Spectrals are illegal
    // there. Planets and non-hand Tarots are legal and take no targets.
    let requires_hand = match consumable {
        Consumable::Planet(_) => false,
        Consumable::Tarot(tarot) => tarot.requires_hand(),
        Consumable::Spectral(spectral) => spectral.requires_hand(),
    };
    if requires_hand || !game.consumable_effect_space_ok(consumable) {
        return None;
    }
    let (min_targets, max_targets) = consumable_target_range(consumable);
    (min_targets == 0 && max_targets == 0).then_some(MacroAction::UseConsumable {
        index,
        targets: Vec::new(),
    })
}

fn pack_content_legal(game: &Game, content: &PackContent) -> bool {
    !pack_content_needs_joker_slot(game, content)
}

/// Whether this pack content can add a Joker but the lineup has no free slot.
///
/// Direct Joker cards are gated by the effective slot count, including a
/// Negative Joker's extra slot. Judgement, Soul, and Wraith add a Joker as
/// their effect and otherwise silently do nothing on a full lineup.
pub(crate) fn pack_content_needs_joker_slot(game: &Game, content: &PackContent) -> bool {
    match content {
        PackContent::Joker(joker) => joker_slots_after(game, joker) <= game.jokers.len(),
        PackContent::Tarot(Tarot::Judgement) => game.jokers.len() >= game.joker_slots(),
        PackContent::Spectral(Spectral::Soul | Spectral::Wraith) => {
            game.jokers.len() >= game.joker_slots()
        }
        // A pack playing card is not gated on `deck_max`; only the shop shelf
        // purchase is. Other Tarot/Spectral cards do not add a Joker.
        PackContent::PlayingCard(_)
        | PackContent::Planet(_)
        | PackContent::Tarot(_)
        | PackContent::Spectral(_) => false,
    }
}

fn joker_slots_after(game: &Game, joker: &Jokers) -> usize {
    if joker.edition() != balatro_rs::card::Edition::Negative {
        return game.joker_slots();
    }
    // A Negative Joker still occupies a slot but grants one more. Start from
    // the effective limit so deck deltas (Black +1, Painted -1) apply.
    (game.joker_slots() + 1).min(game.config.joker_slots_max)
}

fn can_afford(game: &Game, cost: usize) -> bool {
    if cost <= game.money {
        return true;
    }
    let shortfall = (cost - game.money) as i64;
    (game.debt as i64 + shortfall) <= game.credit_limit()
}

fn astronomer(game: &Game) -> bool {
    game.jokers.iter().any(|joker| {
        matches!(joker, Jokers::Astronomer(_)) && !game.is_joker_debuffed(joker.instance_id())
    })
}

fn consumable_cost(game: &Game, index: usize, discount: usize) -> usize {
    let offer = &game.shop.consumables[index];
    if astronomer(game) && matches!(offer.item, Consumable::Planet(_)) {
        return 0;
    }
    offer.effective_cost(discount)
}

fn pack_cost(game: &Game, index: usize, category: PackCategory, discount: usize) -> usize {
    if astronomer(game) && category == PackCategory::Celestial {
        return 0;
    }
    game.shop.packs[index].effective_cost(discount)
}

#[cfg(test)]
mod tests;
