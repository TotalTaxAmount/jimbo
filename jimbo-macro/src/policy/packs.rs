//! Booster pack scoring and picks.

use balatro_rs::{
    game::Game,
    pack::{PackCategory, PackContent, PackSize},
};

use super::consumables::{
    planet_score, spectral_score, spectral_targets, tarot_score, tarot_targets,
};
use super::jokers::{
    MIN_JOKER_SCORE, has_joker, joker_fits, joker_score, upgrade_margin, worst_non_negative_joker,
};
use super::shop::{affordable, best_shop_joker_score};
use crate::MacroAction;

/// Boosts that make a scaling Joker's favourite pack worth opening.
const HOLOGRAM_STANDARD_PACK_BONUS: i32 = 50;
const FORTUNE_TELLER_ARCANA_PACK_BONUS: i32 = 25;
const CONSTELLATION_CELESTIAL_PACK_BONUS: i32 = 25;

/// A Standard pack's playing card is worth much more when it feeds Hologram.
pub(crate) const HOLOGRAM_PLAYING_CARD_SCORE: i32 = 750;

/// A pack must be at least this good before the policy clears junk consumables
/// out of a full inventory for it.
pub(crate) const GOOD_PACK_SCORE: i32 = 95;

/// A booster pack worth buying.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackCandidate {
    pub(crate) index: usize,
    pub(crate) score: i32,
    /// When Joker slots are full, the current Joker to sell first so the pack's
    /// Joker can be picked. Only set for a Buffoon pack with a clearly better
    /// Joker and no affordable shop Joker competing for the same slot.
    pub(crate) replace_joker: Option<usize>,
}

/// Pick the best pack by category prior plus the best content it can offer.
///
/// Opening a pack never needs an inventory slot. Buffoon packs are the only
/// exception: the simulator rejects a Joker pick when slots are full, so a
/// Buffoon pack is only worth buying when a current Joker can be sold first.
/// (In the real game a Buffoon pack can be opened with full slots; this is a
/// known simulator gap, handled here by selling first.)
pub(crate) fn best_pack_candidate(game: &Game, floor: usize) -> Option<PackCandidate> {
    let discount = game.vouchers.discount_pct();
    let jokers_full = game.jokers.len() >= game.joker_slots();
    // Do not churn the lineup for a pack when the shop itself already offers a
    // Joker that can be bought on the next step.
    let replace_allowed = jokers_full && best_shop_joker_score(game, floor).is_none();
    let worst_joker = replace_allowed
        .then(|| worst_non_negative_joker(game))
        .flatten();

    game.shop
        .packs
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            let mut replace_joker = None;
            let contents = offer
                .item
                .contents
                .iter()
                .filter_map(|content| match content {
                    PackContent::Joker(joker) if jokers_full && !joker_fits(game, joker) => {
                        let (worst_index, worst_score) = worst_joker?;
                        let score = joker_score(&game, joker);
                        if score < MIN_JOKER_SCORE
                            || score < worst_score + upgrade_margin(worst_score)
                        {
                            return None;
                        }
                        replace_joker.get_or_insert(worst_index);
                        Some(1000 + score)
                    }
                    _ => pack_content_base(game, content),
                })
                .max();
            let contents = contents?;
            let bonus = (contents / 50).clamp(0, 20);
            Some(PackCandidate {
                score: pack_score(game, offer.item.category, offer.item.size) + bonus,
                index,
                replace_joker,
            })
        })
        .max_by_key(|candidate| candidate.score)
}

#[cfg(test)]
pub(crate) fn best_pack(game: &Game, floor: usize) -> Option<usize> {
    best_pack_candidate(game, floor).map(|candidate| candidate.index)
}

/// Category prior for a booster pack, boosted when the pack feeds an owned
/// scaling Joker: Standard into Hologram, Arcana into Fortune Teller, and
/// Celestial into Constellation.
pub(crate) fn pack_score(game: &Game, category: PackCategory, size: PackSize) -> i32 {
    let base = match category {
        PackCategory::Buffoon => 100,
        // Spectral cards are run-defining; keep them at least on par with
        // Arcana instead of the old worst-category score.
        PackCategory::Spectral => 88,
        // Celestial packs are pure scaling and Standard packs supply the
        // cards the run needs. Neither is slot-gated; only the contents decide.
        PackCategory::Celestial => 85,
        PackCategory::Arcana => 80,
        PackCategory::Standard => 55,
    };
    let feed = match category {
        PackCategory::Standard if has_joker(game, "j_hologram") => HOLOGRAM_STANDARD_PACK_BONUS,
        PackCategory::Arcana if has_joker(game, "j_fortune_teller") => {
            FORTUNE_TELLER_ARCANA_PACK_BONUS
        }
        PackCategory::Celestial if has_joker(game, "j_constellation") => {
            CONSTELLATION_CELESTIAL_PACK_BONUS
        }
        _ => 0,
    };
    base + feed
        + match size {
            PackSize::Mega => 3,
            PackSize::Jumbo => 2,
            PackSize::Normal => 1,
        }
}

/// One pack pick: the score and the legal target positions it needs.
struct PackChoice {
    score: i32,
    targets: Vec<usize>,
}

/// Context-free content value, used when comparing whole packs in the shop.
///
/// Target-bearing Tarots/Spectrals are included here because their targets
/// only exist once the pack is open (Arcana/Spectral packs draw a hand).
pub(crate) fn pack_content_base(game: &Game, content: &PackContent) -> Option<i32> {
    match content {
        PackContent::Joker(joker) => (joker_score(game, joker) >= MIN_JOKER_SCORE
            && joker_fits(game, joker))
        .then_some(1000 + joker_score(game, joker)),
        PackContent::Planet(planet) => Some(650 + planet_score(game, *planet)),
        PackContent::Tarot(tarot) => {
            let score = tarot_score(game, *tarot);
            (score > 0).then_some(500 + score)
        }
        PackContent::Spectral(spectral) => {
            let score = spectral_score(game, *spectral);
            (score > 0).then_some(700 + score)
        }
        PackContent::PlayingCard(_) => Some(if has_joker(game, "j_hologram") {
            HOLOGRAM_PLAYING_CARD_SCORE
        } else {
            300
        }),
    }
}

/// Content value plus a concrete, legal target set for the open pack.
fn pack_content_choice(game: &Game, content: &PackContent) -> Option<PackChoice> {
    let base = pack_content_base(game, content)?;
    let (targets, bonus) = match content {
        PackContent::Tarot(tarot) => tarot_targets(game, *tarot)?,
        PackContent::Spectral(spectral) => spectral_targets(game, *spectral)?,
        _ => (Vec::new(), 0),
    };
    Some(PackChoice {
        score: base + bonus,
        targets,
    })
}

/// Choose a card from the open booster.
pub(crate) fn pack_action(game: &Game) -> Option<MacroAction> {
    let open = game.open_pack.as_ref()?;
    if open.picks_remaining == 0 {
        return Some(MacroAction::SkipPack);
    }
    let mut best: Option<(i32, usize, Vec<usize>)> = None;
    for (index, content) in open.contents.iter().enumerate() {
        let Some(choice) = pack_content_choice(game, content) else {
            continue;
        };
        match &best {
            Some((best_score, _, _)) if choice.score <= *best_score => {}
            _ => best = Some((choice.score, index, choice.targets)),
        }
    }
    match best {
        Some((score, index, targets)) if score > 0 => {
            Some(MacroAction::PickPackCard { index, targets })
        }
        _ => Some(MacroAction::SkipPack),
    }
}
