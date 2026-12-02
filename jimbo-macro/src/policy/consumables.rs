//! Consumable scoring, targets, and held-inventory decisions.

use std::cmp::Reverse;

use balatro_rs::{
    card::{Card, Edition, Suit},
    consumable::Consumable,
    game::Game,
    planet::Planets,
    rank::HandRank,
    spectral::Spectral,
    stage::Stage,
    tarot::Tarot,
};

use super::jokers::has_joker;
use super::shop::affordable;
use super::suits::suit_tarot_score;
use crate::MacroAction;

/// A direct targetless Tarot/Spectral must be at least this valuable before the
/// policy spends an action (and possibly an inventory slot) on it.
const DIRECT_CONSUMABLE_MIN: i32 = 300;

/// Fortune Teller gains Mult from *any* Tarot, so a target-bearing Tarot is
/// worth buying at a lower score than the usual direct-consumable threshold.
const FORTUNE_TELLER_TAROT_MIN: i32 = 150;

/// Extra direct-consumable value for a Planet that feeds Constellation, even
/// when the run has not played that hand yet.
pub(crate) const CONSTELLATION_PLANET_BONUS: i32 = 60;

/// Consumables at or below this keep-value are disposable when the inventory
/// is full and a better shop/pack option needs room. Played/levelled Planets
/// score far above it, so they are protected.
const MAX_SELL_CONSUMABLE_VALUE: i32 = 120;

pub(crate) fn use_reason(game: &Game, consumable: &Consumable) -> String {
    match consumable {
        Consumable::Planet(planet) => {
            let level = game.planetarium.level(planet.hand_rank());
            format!(
                "hand {:?} played {}x at level {}",
                planet.hand_rank(),
                level.plays,
                level.level
            )
        }
        Consumable::Tarot(tarot) => format!("targetless tarot score {}", tarot_score(game, *tarot)),
        Consumable::Spectral(spectral) => {
            format!(
                "targetless spectral score {}",
                spectral_score(game, *spectral)
            )
        }
    }
}

/// Choose an in-hand Tarot/Spectral to use during a blind.
///
/// Only positive-value effects are considered. A target-bearing card must have
/// a legal target set (the same helper the pack picker uses); a dead effect
/// such as the Fool with nothing to copy or the Hermit at $0 stays unused.
pub(crate) fn blind_consumable_action(game: &Game) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Blind(_)) {
        return None;
    }

    let mut best: Option<(i32, MacroAction)> = None;
    for (index, consumable) in game.consumables.iter().enumerate() {
        let choice = match consumable {
            Consumable::Tarot(tarot) => {
                let Some((targets, bonus)) = tarot_targets(game, *tarot) else {
                    continue;
                };
                (tarot_score(game, *tarot) + bonus, targets)
            }
            Consumable::Spectral(spectral) => {
                let Some((targets, bonus)) = spectral_targets(game, *spectral) else {
                    continue;
                };
                (spectral_score(game, *spectral) + bonus, targets)
            }
            Consumable::Planet(_) => continue,
        };
        let (score, targets) = choice;
        if score <= 0 {
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|(best_score, _)| score > *best_score)
        {
            best = Some((score, MacroAction::UseConsumable { index, targets }));
        }
    }
    best.map(|(_, action)| action)
}

/// Best affordable direct consumable as `(shop index, value)`.
///
/// Planets are only considered for hands the run actually plays/levels, unless
/// the run owns Constellation (any Planet feeds it). Targetless Tarots are
/// considered for immediate use from hand; owning Fortune Teller also makes
/// target-bearing Tarots worth buying because the blind step will use them.
pub(crate) fn best_direct_consumable(game: &Game, floor: usize) -> Option<(usize, i32)> {
    let discount = game.vouchers.discount_pct();
    let feed_constellation = has_joker(game, "j_constellation");
    let feed_fortune_teller = has_joker(game, "j_fortune_teller");
    game.shop
        .consumables
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            let value = match offer.item {
                Consumable::Planet(planet) => {
                    if !feed_constellation && !planet_is_active(game, planet) {
                        return None;
                    }
                    let score = planet_score(game, planet);
                    if feed_constellation {
                        score + CONSTELLATION_PLANET_BONUS
                    } else {
                        score
                    }
                }
                Consumable::Tarot(tarot) => {
                    if tarot.requires_hand() && !feed_fortune_teller {
                        return None;
                    }
                    let score = tarot_score(game, tarot);
                    let min = if feed_fortune_teller {
                        FORTUNE_TELLER_TAROT_MIN
                    } else {
                        DIRECT_CONSUMABLE_MIN
                    };
                    if score < min {
                        return None;
                    }
                    score
                }
                Consumable::Spectral(spectral) => {
                    if spectral.requires_hand() {
                        return None;
                    }
                    let score = spectral_score(game, spectral);
                    if score < DIRECT_CONSUMABLE_MIN {
                        return None;
                    }
                    score
                }
            };
            Some((index, value))
        })
        .max_by_key(|(index, value)| (*value, *index))
}

/// Kept for callers/tests that only need the best direct Planet.
#[cfg(test)]
pub(crate) fn best_consumable(game: &Game, floor: usize) -> Option<usize> {
    best_direct_consumable(game, floor).and_then(|(index, _)| {
        matches!(game.shop.consumables[index].item, Consumable::Planet(_)).then_some(index)
    })
}

/// A Planet is worth using when its hand is part of the run: it has been
/// played at least once or already levelled by a previous Planet.
fn planet_is_active(game: &Game, planet: Planets) -> bool {
    let level = game.planetarium.level(planet.hand_rank());
    level.plays > 0 || level.level > 1
}

/// Best held consumable to spend before shopping.
pub(crate) fn best_shop_consumable_use(game: &Game) -> Option<usize> {
    let mut best: Option<(i32, usize)> = None;
    for (index, consumable) in game.consumables.iter().enumerate() {
        let score = match consumable {
            Consumable::Planet(planet) => {
                if !planet_is_active(game, *planet) {
                    continue;
                }
                planet_score(game, *planet)
            }
            Consumable::Tarot(tarot) => {
                if tarot.requires_hand() {
                    continue;
                }
                tarot_score(game, *tarot)
            }
            Consumable::Spectral(spectral) => {
                if spectral.requires_hand() {
                    continue;
                }
                spectral_score(game, *spectral)
            }
        };
        if score <= 0 {
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|(best_score, best_index)| (score, index) > (*best_score, *best_index))
        {
            best = Some((score, index));
        }
    }
    best.map(|(_, index)| index)
}

/// Rough value of keeping a consumable. Played/levelled Planets are protected
/// by a large constant; unplayed Planets and dead Tarots/Spectrals are cheap.
pub(crate) fn consumable_keep_value(game: &Game, consumable: &Consumable) -> i32 {
    match consumable {
        Consumable::Planet(planet) => {
            if planet_is_active(game, *planet) {
                1000 + planet_score(game, *planet)
            } else {
                planet_score(game, *planet)
            }
        }
        Consumable::Tarot(tarot) => tarot_score(game, *tarot),
        Consumable::Spectral(spectral) => spectral_score(game, *spectral),
    }
}

/// Worst junk consumable to sell when a full inventory is blocking a better
/// option worth `wanted_value`. Returns `None` when the inventory has room or
/// every consumable is valuable enough to keep.
pub(crate) fn worst_sellable_consumable(game: &Game, wanted_value: i32) -> Option<usize> {
    if game.consumables.len() < game.consumable_slots() {
        return None;
    }
    game.consumables
        .iter()
        .enumerate()
        .map(|(index, consumable)| (consumable_keep_value(game, consumable), index))
        .filter(|(value, _)| *value <= MAX_SELL_CONSUMABLE_VALUE && *value + 50 <= wanted_value)
        .min_by_key(|(value, index)| (*value, *index))
        .map(|(_, index)| index)
}

/// Score a Planet for the current run.
///
/// A hand that has actually been played (or levelled) should beat an unplayed
/// hand even when the latter has a stronger base rank. The active bonus keeps
/// Celestial pack picks focused on the run's real hands; unplayed hands only
/// win when the pack has no active Planet at all (a deliberate pivot).
pub(crate) fn planet_score(game: &Game, planet: Planets) -> i32 {
    let rank = planet.hand_rank();
    let level = game.planetarium.level(rank);
    let active = level.plays > 0 || level.level > 1;
    let base = 20;
    let plays = (level.plays.min(10) as i32) * 20;
    let levels = (level.level.saturating_sub(1).min(10) as i32) * 15;
    let active_bonus = if active { 80 } else { 0 };
    base + hand_strength_prior(rank.scoring_rank()) + plays + levels + active_bonus
}

fn hand_strength_prior(rank: HandRank) -> i32 {
    match rank {
        HandRank::HighCard => 0,
        HandRank::OnePair => 3,
        HandRank::TwoPair => 6,
        HandRank::ThreeOfAKind => 9,
        HandRank::Straight => 14,
        HandRank::Flush => 16,
        HandRank::FullHouse => 18,
        HandRank::FourOfAKind => 22,
        HandRank::StraightFlush | HandRank::RoyalFlush => 26,
        HandRank::FiveOfAKind => 30,
        HandRank::FlushHouse => 34,
        HandRank::FlushFive => 38,
    }
}

pub(crate) fn tarot_score(game: &Game, tarot: Tarot) -> i32 {
    let slots_free = game.consumables.len() < game.consumable_slots();
    match tarot {
        Tarot::Fool => {
            // The Fool only copies the last Tarot/Planet used. With no prior
            // consumable (or no free slot) it is a no-op.
            if slots_free && fool_has_copy_target(game) {
                380
            } else {
                0
            }
        }
        Tarot::Hermit => {
            let gain = game.money.min(20);
            if gain == 0 { 0 } else { 350 + gain as i32 * 5 }
        }
        Tarot::Temperance => {
            let gain = game
                .jokers
                .iter()
                .map(|joker| joker.sell_value())
                .sum::<usize>()
                .min(50);
            if gain == 0 { 0 } else { 340 + gain as i32 * 4 }
        }
        Tarot::WheelOfFortune => {
            if game.jokers.is_empty() {
                0
            } else {
                360
            }
        }
        Tarot::HighPriestess | Tarot::Emperor => {
            if slots_free {
                370
            } else {
                0
            }
        }
        Tarot::Judgement => {
            if game.jokers.len() < game.joker_slots() {
                430
            } else {
                0
            }
        }
        Tarot::Death => 470,
        Tarot::HangedMan => 420,
        Tarot::Star => suit_tarot_score(game, Suit::Diamond),
        Tarot::Moon => suit_tarot_score(game, Suit::Club),
        Tarot::Sun => suit_tarot_score(game, Suit::Heart),
        Tarot::World => suit_tarot_score(game, Suit::Spade),
        Tarot::Strength => 390,
        Tarot::Chariot | Tarot::Justice | Tarot::Devil => 410,
        Tarot::Magician | Tarot::Empress | Tarot::Hierophant | Tarot::Lovers | Tarot::Tower => 380,
    }
}

fn fool_has_copy_target(game: &Game) -> bool {
    game.last_consumable_used.is_some() || game.tarots_used > 0 || !game.planets_used.is_empty()
}

pub(crate) fn spectral_score(game: &Game, spectral: Spectral) -> i32 {
    let joker_slot = game.jokers.len() < game.joker_slots();
    match spectral {
        Spectral::Soul => {
            if joker_slot {
                620
            } else {
                0
            }
        }
        Spectral::BlackHole => 640,
        Spectral::Wraith => {
            if joker_slot {
                470
            } else {
                0
            }
        }
        Spectral::Ankh | Spectral::Hex => {
            if game.jokers.is_empty() {
                0
            } else {
                480
            }
        }
        Spectral::Ectoplasm => {
            if game.jokers.is_empty() {
                0
            } else {
                430
            }
        }
        Spectral::Aura => 500,
        Spectral::Cryptid => 490,
        Spectral::Talisman => 460,
        Spectral::DejaVu | Spectral::Trance | Spectral::Medium => 430,
        Spectral::Familiar | Spectral::Grim | Spectral::Incantation => 470,
        Spectral::Sigil => 400,
        Spectral::Ouija => 380,
        Spectral::Immolate => 300,
    }
}

/// A rough "how much would I lose if this card disappeared" value.
pub(crate) fn card_keep_value(card: &Card) -> i32 {
    let mut value = card.chips() as i32;
    if card.enhancement.is_some() {
        value += 4;
    }
    if card.seal.is_some() {
        value += 3;
    }
    value
        + match card.edition {
            Edition::Base => 0,
            Edition::Foil => 6,
            Edition::Holographic => 8,
            Edition::Polychrome | Edition::Negative => 10,
        }
}

/// Select `count` highest-value cards, optionally avoiding already-enhanced
/// cards when the effect would overwrite that enhancement.
fn top_indices(cards: &[Card], count: usize, prefer_unenhanced: bool) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..cards.len()).collect();
    indices.sort_by_key(|&index| {
        let card = &cards[index];
        let enhanced = i32::from(prefer_unenhanced && card.enhancement.is_some());
        (enhanced, Reverse(card_keep_value(card)))
    });
    indices.truncate(count);
    indices.sort_unstable();
    indices
}

pub(crate) fn tarot_targets(game: &Game, tarot: Tarot) -> Option<(Vec<usize>, i32)> {
    let (min, max) = (tarot.min_targets(), tarot.max_targets());
    if max == 0 {
        return Some((Vec::new(), 0));
    }
    let cards = game.available.cards();
    if cards.is_empty() || min > cards.len() {
        return None;
    }
    match tarot {
        // Death overwrites the first selected card with the second, so order
        // is [destination, source].
        Tarot::Death => {
            if cards.len() < 2 {
                return None;
            }
            let mut best = None;
            for destination in 0..cards.len() {
                for source in 0..cards.len() {
                    if destination == source {
                        continue;
                    }
                    let gain =
                        card_keep_value(&cards[source]) - card_keep_value(&cards[destination]);
                    if best.as_ref().is_none_or(|(_, best_gain)| gain > *best_gain) {
                        best = Some((vec![destination, source], gain));
                    }
                }
            }
            let (targets, gain) = best?;
            Some((targets, (gain * 5).clamp(0, 60) + 10))
        }
        // Destroy the least valuable card. One target is enough to thin the
        // deck without also losing a second useful card.
        Tarot::HangedMan => {
            let target = (0..cards.len()).min_by_key(|&index| card_keep_value(&cards[index]))?;
            let bonus = (20 - card_keep_value(&cards[target])).max(0) * 2;
            Some((vec![target], bonus))
        }
        Tarot::Star => suit_targets(&cards, Suit::Diamond),
        Tarot::Moon => suit_targets(&cards, Suit::Club),
        Tarot::Sun => suit_targets(&cards, Suit::Heart),
        Tarot::World => suit_targets(&cards, Suit::Spade),
        // Strength should raise the highest card that is not already an Ace.
        Tarot::Strength => {
            let target = (0..cards.len())
                .filter(|&index| cards[index].value != balatro_rs::card::Value::Ace)
                .max_by_key(|&index| cards[index].value)
                .unwrap_or(0);
            Some((vec![target], 5))
        }
        // Single-card enhancement/conversion Tarots.
        Tarot::Lovers | Tarot::Chariot | Tarot::Justice | Tarot::Devil | Tarot::Tower => {
            Some((top_indices(&cards, 1, true), 10))
        }
        // Two-card enhancement Tarots.
        Tarot::Magician | Tarot::Empress | Tarot::Hierophant => {
            Some((top_indices(&cards, max.min(cards.len()), true), 8))
        }
        // Legal, sane default for anything else.
        _ => {
            let count = min.clamp(1, max.min(cards.len()));
            Some((top_indices(&cards, count, true), 0))
        }
    }
}

/// Convert up to three off-suit cards into the Tarot's suit. Prefer cards from
/// the least-represented suit so an existing flush suit is not broken up.
fn suit_targets(cards: &[Card], suit: Suit) -> Option<(Vec<usize>, i32)> {
    let mut candidates: Vec<usize> = (0..cards.len())
        .filter(|&index| cards[index].suit != suit)
        .collect();
    let suit_count = cards.iter().filter(|card| card.suit == suit).count() as i32;
    if candidates.is_empty() {
        // Every card is already the target suit. A target is still legal;
        // just do not pretend it improved anything.
        return Some((vec![0], 0));
    }
    candidates.sort_by_key(|&index| {
        let color_count = cards
            .iter()
            .filter(|card| card.suit == cards[index].suit)
            .count();
        (color_count, Reverse(cards[index].value))
    });
    candidates.truncate(3);
    candidates.sort_unstable();
    let bonus = suit_count * 5 + candidates.len() as i32 * 4;
    Some((candidates, bonus))
}

pub(crate) fn spectral_targets(game: &Game, spectral: Spectral) -> Option<(Vec<usize>, i32)> {
    let (min, max) = (spectral.min_targets(), spectral.max_targets());
    if max == 0 {
        return Some((Vec::new(), 0));
    }
    let cards = game.available.cards();
    if cards.is_empty() || min > cards.len() {
        return None;
    }
    let target = match spectral {
        // Copying a card is best on the strongest card in hand.
        Spectral::Cryptid => (0..cards.len()).max_by_key(|&index| card_keep_value(&cards[index])),
        // Seals/editions are wasted on a card that already has one.
        Spectral::Talisman | Spectral::DejaVu | Spectral::Trance | Spectral::Medium => {
            let mut indices: Vec<usize> = (0..cards.len()).collect();
            indices.sort_by_key(|&index| {
                let card = &cards[index];
                (i32::from(card.seal.is_some()), Reverse(card.value))
            });
            indices.first().copied()
        }
        Spectral::Aura => {
            let mut indices: Vec<usize> = (0..cards.len()).collect();
            indices.sort_by_key(|&index| {
                let card = &cards[index];
                (
                    i32::from(card.edition != Edition::Base),
                    Reverse(card.value),
                )
            });
            indices.first().copied()
        }
        _ => (0..cards.len()).max_by_key(|&index| card_keep_value(&cards[index])),
    }?;
    let bonus = 10 + cards[target].value as i32;
    Some((vec![target], bonus))
}
