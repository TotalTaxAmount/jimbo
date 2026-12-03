//! Booster pack scoring and picks.

use balatro_rs::{
    card::{Card, Edition},
    game::Game,
    joker::Jokers,
    pack::{PackCategory, PackContent, PackSize},
};
use balatro_types::Ante;

use super::consumables::{
    card_keep_value, planet_score, spectral_score, spectral_targets, tarot_score, tarot_targets,
};
use super::evaluation::projected_coverage_adj;
use super::jokers::{
    MIN_JOKER_SCORE, coverage_adj, has_joker, joker_fits, joker_purchase_gain, joker_score,
};
use super::shop::affordable;
use super::suits::{is_flush_run, primary_suit};
use crate::MacroAction;
use crate::util::deck_has_room;

/// Boosts that make a scaling Joker's favourite pack worth opening.
const HOLOGRAM_STANDARD_PACK_BONUS: i32 = 50;
const FORTUNE_TELLER_ARCANA_PACK_BONUS: i32 = 25;
const CONSTELLATION_CELESTIAL_PACK_BONUS: i32 = 25;

/// A Standard pack's playing card is worth much more when it feeds Hologram.
pub(crate) const HOLOGRAM_PLAYING_CARD_SCORE: i32 = 750;

/// Minimum prior for a speculative pack to be worth its price.
const MIN_PACK_PRIOR: i32 = 55;

/// Category offsets used when picking inside an open pack.
const JOKER_OFFSET: i32 = 1000;
const SPECTRAL_OFFSET: i32 = 700;
const PLANET_OFFSET: i32 = 650;
const TAROT_OFFSET: i32 = 500;
const CARD_OFFSET: i32 = 300;

/// A booster pack worth buying.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackCandidate {
    pub(crate) index: usize,
    pub(crate) score: i32,
    /// Reserved for compatibility. Never pre-sell for hidden pack contents.
    pub(crate) replace_joker: Option<usize>,
    /// The visible category is core to the current build.
    pub(crate) core: bool,
}

/// Best pack worth buying at `floor`.
pub(crate) fn best_pack_candidate(game: &Game, floor: usize) -> Option<PackCandidate> {
    pack_candidate(game, floor, false)
}

/// Best *core* pack worth buying at `floor`.
pub(crate) fn best_core_pack_candidate(game: &Game, floor: usize) -> Option<PackCandidate> {
    pack_candidate(game, floor, true)
}

#[cfg(test)]
pub(crate) fn best_pack(game: &Game, floor: usize) -> Option<usize> {
    best_pack_candidate(game, floor).map(|candidate| candidate.index)
}

/// Value unopened packs using public category, size, cost and current build.
/// Do not inspect offer.item.contents: that is hidden until the pack opens.
fn pack_candidate(game: &Game, floor: usize, core_only: bool) -> Option<PackCandidate> {
    let discount = game.vouchers.discount_pct();
    let empty_slot = game.jokers.len() < game.joker_slots();
    let focused = super::suits::primary_hand(game).is_some();
    game.shop
        .packs
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            let category = offer.item.category;
            // Without a verified sell-while-pack-open action, full Buffoon packs
            // are unsafe: never destroy a Joker speculatively to open one.
            if matches!(category, PackCategory::Buffoon) && !empty_slot {
                return None;
            }
            if matches!(category, PackCategory::Standard) && !deck_has_room(game) {
                return None;
            }
            let core = match category {
                PackCategory::Buffoon => empty_slot,
                PackCategory::Celestial => {
                    has_joker(game, "j_constellation")
                        || (focused && game.ante_current >= Ante::Two)
                }
                PackCategory::Standard => has_joker(game, "j_hologram"),
                PackCategory::Arcana => has_joker(game, "j_fortune_teller"),
                PackCategory::Spectral => false,
            };
            if core_only && !core {
                return None;
            }
            let mut score = pack_score(game, category, offer.item.size);
            match category {
                PackCategory::Buffoon => score += 35,
                PackCategory::Celestial if focused => score += 15,
                PackCategory::Celestial
                    if !has_joker(game, "j_constellation")
                        && super::suits::total_plays(game) == 0 =>
                {
                    score -= 20
                }
                PackCategory::Standard if !has_joker(game, "j_hologram") => score -= 35,
                PackCategory::Spectral if !empty_slot => score -= 10,
                _ => {}
            }
            // Prefer inexpensive packs, with a modest extra value for more picks.
            score -= (cost.min(30) as i32) * 4;
            if score < MIN_PACK_PRIOR {
                return None;
            }
            Some(PackCandidate {
                index,
                score,
                replace_joker: None,
                core,
            })
        })
        .max_by_key(|candidate| (candidate.score, candidate.index))
}

/// Category prior for a booster pack, boosted when the pack feeds an owned
/// scaling Joker.
pub(crate) fn pack_score(game: &Game, category: PackCategory, size: PackSize) -> i32 {
    let base = match category {
        PackCategory::Buffoon => 100,
        PackCategory::Spectral => 88,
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
            PackSize::Mega => 25,
            PackSize::Jumbo => 10,
            PackSize::Normal => 0,
        }
}

/// One pack pick: the score and the legal target positions it needs.
struct PackChoice {
    score: f64,
    targets: Vec<usize>,
}

/// Value of a single pack item on its own scale (no category offset).
/// `None` means "do not take this": harmful, dead, or deck-diluting.
pub(crate) fn pack_content_raw(game: &Game, content: &PackContent) -> Option<i32> {
    match content {
        PackContent::Joker(joker) => {
            let score = joker_score(game, joker);
            if score < MIN_JOKER_SCORE || !joker_fits(game, joker) {
                return None;
            }
            let gain = joker_purchase_gain(game, joker);
            (gain >= MIN_JOKER_SCORE).then_some(gain)
        }
        PackContent::Planet(planet) => Some(planet_score(game, *planet)),
        PackContent::Tarot(tarot) => {
            let score = tarot_score(game, *tarot);
            (score > 0).then_some(score)
        }
        PackContent::Spectral(spectral) => {
            let score = spectral_score(game, *spectral);
            (score > 0).then_some(score)
        }
        PackContent::PlayingCard(card) => playing_card_value(game, card),
    }
}

/// Open-pack content value with category offset, used to rank visible picks.
pub(crate) fn pack_content_base(game: &Game, content: &PackContent) -> Option<i32> {
    let offset = match content {
        PackContent::Joker(_) => JOKER_OFFSET,
        PackContent::Spectral(_) => SPECTRAL_OFFSET,
        PackContent::Planet(_) => PLANET_OFFSET,
        PackContent::Tarot(_) => TAROT_OFFSET,
        PackContent::PlayingCard(_) => CARD_OFFSET,
    };
    pack_content_raw(game, content).map(|raw| offset + raw)
}

/// A playing card is only worth adding when it brings an enhancement, edition
/// or seal (or feeds Hologram). Plain cards dilute the deck.
fn playing_card_value(game: &Game, card: &Card) -> Option<i32> {
    if !deck_has_room(game) {
        return None;
    }
    if has_joker(game, "j_hologram") {
        return Some(HOLOGRAM_PLAYING_CARD_SCORE);
    }
    let mut value = 0;
    if card.enhancement.is_some() {
        value += 160;
    }
    if card.edition != Edition::Base {
        value += 200;
    }
    if card.seal.is_some() {
        value += 140;
    }
    if value == 0 {
        return None;
    }
    if is_flush_run(game) && card.suit == primary_suit(game) {
        value += 80;
    }
    Some(value + card_keep_value(card))
}

/// Content value plus a concrete, legal target set for the open pack.
fn pack_content_choice(game: &Game, content: &PackContent) -> Option<PackChoice> {
    let base = pack_content_base(game, content)? as f64;
    let coverage = match content {
        PackContent::Joker(joker) => {
            let mut lineup: Vec<&Jokers> = game.jokers.iter().collect();
            lineup.push(joker);
            let mut fresh = vec![false; lineup.len()];
            if let Some(last) = fresh.last_mut() {
                *last = true;
            }
            coverage_adj(game, &lineup, game.money, &fresh)
        }
        PackContent::Planet(planet) => {
            let mut projected = game.clone();
            projected.planetarium.level_up(planet.hand_rank());
            projected_coverage_adj(game, &projected, game.money)
        }
        PackContent::PlayingCard(card) => {
            if !deck_has_room(game) {
                0.0
            } else {
                let mut projected = game.clone();
                projected.deck.push(*card);
                projected_coverage_adj(game, &projected, game.money)
            }
        }
        PackContent::Tarot(_) | PackContent::Spectral(_) => 0.0,
    };
    let (targets, bonus) = match content {
        PackContent::Tarot(tarot) => tarot_targets(game, *tarot)?,
        PackContent::Spectral(spectral) => spectral_targets(game, *spectral)?,
        _ => (Vec::new(), 0),
    };
    Some(PackChoice {
        score: base + coverage + bonus as f64,
        targets,
    })
}

/// Choose a card from the open booster.
pub(crate) fn pack_action(game: &Game) -> Option<MacroAction> {
    let open = game.open_pack.as_ref()?;
    if open.picks_remaining == 0 {
        return Some(MacroAction::SkipPack);
    }
    let mut best: Option<(f64, usize, Vec<usize>)> = None;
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
        Some((score, index, targets)) if score > 0.0 => {
            Some(MacroAction::PickPackCard { index, targets })
        }
        _ => Some(MacroAction::SkipPack),
    }
}
