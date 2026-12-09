//! Macro-owned in-blind decisions: Joker sales and consumable uses.

use balatro_rs::{game::Game, joker::Jokers, stage::Stage};
use balatro_types::BossBlind;

use super::consumables::blind_consumable_action;
use super::jokers::joker_score;
use crate::MacroAction;

/// One in-blind action Macro wants before Micro takes over.
///
/// The caller may call this repeatedly until it returns `None`. Verdant Leaf
/// makes every playing card score nothing until any Joker is sold, so Macro
/// sells the non-eternal Joker whose loss costs the least. Luchador can
/// otherwise be sold to disable an active Boss Blind. When no sale is useful,
/// a positive-value consumable wins; otherwise `None` means there is nothing
/// more to do and the caller should continue with Micro.
pub(crate) fn blind_action(game: &Game) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Blind(_)) {
        return None;
    }

    if game.active_boss() == Some(BossBlind::VerdantLeaf)
        && let Some(index) = least_damaging_non_eternal_joker(game)
    {
        return Some(MacroAction::SellJoker(index));
    }

    if let Some(index) = luchador_sale(game) {
        return Some(MacroAction::SellJoker(index));
    }

    blind_consumable_action(game)
}

/// Lowest-scoring owned Joker that may legally be sold. Ties go to the lower
/// inventory index so the action is deterministic.
pub(crate) fn least_damaging_non_eternal_joker(game: &Game) -> Option<usize> {
    game.jokers
        .iter()
        .enumerate()
        .filter(|(_, joker)| {
            !joker.stickers().eternal && !game.is_joker_hidden(joker.instance_id())
        })
        .map(|(index, joker)| (joker_score(game, joker), index))
        .min_by_key(|(score, index)| (*score, *index))
        .map(|(_, index)| index)
}

/// Luchador is sellable only while its OnSell effect can still disable the
/// active Boss Blind: it must be owned, not debuffed (Crimson Heart), not
/// eternal, and the boss must still be active.
pub(crate) fn luchador_sale(game: &Game) -> Option<usize> {
    game.active_boss()?;
    game.jokers.iter().enumerate().find_map(|(index, joker)| {
        (matches!(joker, Jokers::Luchador(_))
            && !joker.stickers().eternal
            && !game.is_joker_hidden(joker.instance_id())
            && !game.is_joker_debuffed(joker.instance_id()))
        .then_some(index)
    })
}
