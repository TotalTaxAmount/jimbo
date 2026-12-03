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

use super::evaluation::projected_coverage_adj;
use super::jokers::has_joker;
use super::shop::affordable;
use super::suits::{hand_contains, hand_share, is_flush_run, primary_hand, suit_tarot_score};
use crate::MacroAction;

pub(crate) use jimbo_types::cards::card_keep_value;

/// A direct Tarot/Spectral must be at least this valuable before the policy
/// spends money and an inventory slot on it.
const DIRECT_CONSUMABLE_MIN: i32 = 300;

/// Fortune Teller gains Mult from *any* Tarot, so a target-bearing Tarot is
/// worth buying at a lower score than the usual direct-consumable threshold.
const FORTUNE_TELLER_TAROT_MIN: i32 = 150;

/// Extra direct-consumable value for a Planet that feeds Constellation.
pub(crate) const CONSTELLATION_PLANET_BONUS: i32 = 60;

/// Consumables at or below this keep-value are disposable when the inventory
/// is full and a better shop/pack option needs room.
const MAX_SELL_CONSUMABLE_VALUE: i32 = 120;

/// Planet bonuses for the run's focus hand and for a regularly played hand.
const PRIMARY_PLANET_BONUS: i32 = 220;
const SECONDARY_PLANET_BONUS: i32 = 90;
/// Share of all plays a hand needs to count as a secondary hand.
const SECONDARY_HAND_SHARE: f32 = 0.25;

pub(crate) fn use_reason(game: &Game, consumable: &Consumable) -> String {
    match consumable {
        Consumable::Planet(planet) => {
            let level = game.planetarium.level(planet.hand_rank());
            format!(
                "hand {:?} played {}x at level {} (primary {:?})",
                planet.hand_rank(),
                level.plays,
                level.level,
                primary_hand(game)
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

/// Choose a useful held consumable to use during a blind.
///
/// Only positive-value effects are considered. A target-bearing card must have
/// a legal target set; a dead effect stays unused.
pub(crate) fn blind_consumable_action(game: &Game) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Blind(_)) {
        return None;
    }

    let mut best: Option<(i32, MacroAction)> = None;
    for (index, consumable) in game.consumables.iter().enumerate() {
        let choice = match consumable {
            // The Hermit doubles money (cap $20): worth more in the shop after
            // the round's cash-out than mid-blind.
            Consumable::Tarot(Tarot::Hermit) => continue,
            Consumable::Tarot(tarot) => {
                let Some((targets, bonus)) = tarot_targets(game, *tarot) else {
                    continue;
                };
                let base = tarot_score(game, *tarot);
                if base <= 0 {
                    continue;
                }
                (base + bonus, targets)
            }
            Consumable::Spectral(spectral) => {
                let Some((targets, bonus)) = spectral_targets(game, *spectral) else {
                    continue;
                };
                let base = spectral_score(game, *spectral);
                if base <= 0 {
                    continue;
                }
                (base + bonus, targets)
            }
            Consumable::Planet(planet) => (planet_score(game, *planet), Vec::new()),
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

fn planet_rank(planet: Planets) -> HandRank {
    planet.hand_rank().scoring_rank()
}

/// A Planet for the run's focus hand.
pub(crate) fn is_primary_planet(game: &Game, planet: Planets) -> bool {
    primary_hand(game).is_some_and(|primary| primary == planet_rank(planet))
}

/// A Planet worth spending money on. Before the run has a focus hand, any hand
/// it has played qualifies; afterwards only the focus hand and hands that make
/// up a real share of plays.
fn planet_is_wanted(game: &Game, planet: Planets) -> bool {
    if primary_hand(game).is_none() {
        return planet_is_active(game, planet);
    }
    is_primary_planet(game, planet) || hand_share(game, planet_rank(planet)) >= SECONDARY_HAND_SHARE
}

/// Best affordable direct consumable as `(shop index, value)`.
#[cfg(test)]
pub(crate) fn best_direct_consumable(game: &Game, floor: usize) -> Option<(usize, i32)> {
    direct_consumable(game, floor, false)
}

/// Best direct consumable with the visible-state coverage blend.
pub(crate) fn best_direct_consumable_t5(game: &Game, floor: usize) -> Option<(usize, i32)> {
    direct_consumable(game, floor, true)
}

fn direct_consumable(game: &Game, floor: usize, coverage: bool) -> Option<(usize, i32)> {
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
                    if !feed_constellation && !planet_is_wanted(game, planet) {
                        return None;
                    }
                    let score = if coverage {
                        planet_utility(game, planet, game.money.saturating_sub(cost))
                    } else {
                        planet_score(game, planet)
                    };
                    if feed_constellation {
                        score + CONSTELLATION_PLANET_BONUS
                    } else {
                        score
                    }
                }
                Consumable::Tarot(tarot) => {
                    // Targeted Tarots can be held until the next blind.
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
                    let score = spectral_score(game, spectral);
                    let min = if spectral.requires_hand() {
                        420
                    } else {
                        DIRECT_CONSUMABLE_MIN
                    };
                    if score < min {
                        return None;
                    }
                    score
                }
            };
            Some((index, value))
        })
        .max_by_key(|(index, value)| (*value, *index))
}

/// Best focus-hand Planet with the visible-state coverage blend.
pub(crate) fn best_primary_planet_t5(game: &Game, floor: usize) -> Option<(usize, i32)> {
    primary_planet(game, floor, true)
}

fn primary_planet(game: &Game, floor: usize, coverage: bool) -> Option<(usize, i32)> {
    let discount = game.vouchers.discount_pct();
    let feed_constellation = has_joker(game, "j_constellation");
    game.shop
        .consumables
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let Consumable::Planet(planet) = &offer.item else {
                return None;
            };
            if !feed_constellation && !is_primary_planet(game, *planet) {
                return None;
            }
            let cost = offer.effective_cost(discount);
            affordable(cost, game.money, floor).then(|| {
                let value = if coverage {
                    planet_utility(game, *planet, game.money.saturating_sub(cost))
                } else {
                    planet_score(game, *planet)
                };
                (index, value)
            })
        })
        .max_by_key(|(index, value)| (*value, *index))
}

/// Planet value with a bounded coverage contribution.
fn planet_utility(game: &Game, planet: Planets, cash_after: usize) -> i32 {
    let mut projected = game.clone();
    projected.planetarium.level_up(planet.hand_rank());
    planet_score(game, planet) + projected_coverage_adj(game, &projected, cash_after).round() as i32
}

/// Kept for callers/tests that only need the best direct Planet.
#[cfg(test)]
pub(crate) fn best_consumable(game: &Game, floor: usize) -> Option<usize> {
    best_direct_consumable(game, floor).and_then(|(index, _)| {
        matches!(game.shop.consumables[index].item, Consumable::Planet(_)).then_some(index)
    })
}

/// The hand has been played at least once or already levelled.
fn planet_is_active(game: &Game, planet: Planets) -> bool {
    let level = game.planetarium.level(planet.hand_rank());
    level.plays > 0 || level.level > 1
}

/// Best held consumable to spend before shopping, with the visible-state
/// coverage blend for Planets.
pub(crate) fn best_shop_consumable_use_t5(game: &Game) -> Option<usize> {
    shop_consumable_use(game, true)
}

fn shop_consumable_use(game: &Game, coverage: bool) -> Option<usize> {
    let mut best: Option<(i32, usize)> = None;
    for (index, consumable) in game.consumables.iter().enumerate() {
        let score = match consumable {
            Consumable::Planet(planet) => {
                if coverage {
                    planet_utility(game, *planet, game.money)
                } else {
                    planet_score(game, *planet)
                }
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

/// Rough value of keeping a consumable.
pub(crate) fn consumable_keep_value(game: &Game, consumable: &Consumable) -> i32 {
    match consumable {
        Consumable::Planet(planet) => {
            if planet_is_wanted(game, *planet) {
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
/// option worth `wanted_value`.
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
/// The focus hand dominates: levelling one hand repeatedly is how runs reach
/// late-ante score targets. Secondary hands get a smaller bonus; everything
/// else only wins a Celestial pick when nothing better is offered.
pub(crate) fn planet_score(game: &Game, planet: Planets) -> i32 {
    let rank = planet.hand_rank();
    let level = game.planetarium.level(rank);
    let active = level.plays > 0 || level.level > 1;
    let base = 20;
    let plays = (level.plays.min(10) as i32) * 15;
    let levels = (level.level.saturating_sub(1).min(10) as i32) * 10;
    let active_bonus = if active { 80 } else { 0 };
    let focus = if is_primary_planet(game, planet) {
        PRIMARY_PLANET_BONUS
    } else if hand_share(game, planet_rank(planet)) >= SECONDARY_HAND_SHARE {
        SECONDARY_PLANET_BONUS
    } else {
        0
    };
    // Poker rarity is not scoring reliability. Keep the old rank prior as a
    // small tiebreaker only; usage and specialization dominate.
    base + hand_strength_prior(rank.scoring_rank()) / 3 + plays + levels + active_bonus + focus
}

pub(crate) fn hand_strength_prior(rank: HandRank) -> i32 {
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
    // Using a held Tarot releases its own inventory slot. A shop purchase is
    // still subject to the independent inventory capacity checks.
    let slots_free = game.consumables.len() < game.consumable_slots()
        || game.consumables.iter().any(|c| match c {
            Consumable::Tarot(held) => {
                std::mem::discriminant(held) == std::mem::discriminant(&tarot)
            }
            _ => false,
        });
    match tarot {
        Tarot::Fool => {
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
        // 1 in 4 to add an edition, and only to a Joker without one.
        Tarot::WheelOfFortune => {
            if game
                .jokers
                .iter()
                .any(|joker| joker.edition() == Edition::Base)
            {
                260
            } else {
                0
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

/// Score a Spectral. Several Spectrals carry run-destroying downsides, so their
/// value depends on the board:
/// - Hex / Ankh destroy every *other* Joker: only safe with exactly one Joker.
/// - Wraith sets money to $0: only when already broke.
/// - Ectoplasm and Ouija cost a hand-size point permanently.
pub(crate) fn spectral_score(game: &Game, spectral: Spectral) -> i32 {
    let joker_slot = game.jokers.len() < game.joker_slots();
    let joker_count = game.jokers.len();
    let plain_jokers = game
        .jokers
        .iter()
        .filter(|joker| joker.edition() == Edition::Base)
        .count();
    let primary = primary_hand(game);
    let rank_run = primary.is_some_and(|p| hand_contains(p, HandRank::OnePair));
    let kind_run = primary.is_some_and(|p| hand_contains(p, HandRank::ThreeOfAKind));

    match spectral {
        Spectral::Soul => {
            if joker_slot {
                650
            } else {
                0
            }
        }
        Spectral::BlackHole => 700,
        Spectral::Wraith => {
            if joker_slot && game.money <= 4 {
                470 - game.money as i32 * 30
            } else {
                0
            }
        }
        Spectral::Ankh => {
            if joker_count == 1 && joker_slot {
                450
            } else {
                0
            }
        }
        Spectral::Hex => {
            if joker_count == 1 && plain_jokers == 1 {
                430
            } else {
                0
            }
        }
        Spectral::Ectoplasm => {
            if plain_jokers > 0 && !joker_slot {
                380
            } else {
                0
            }
        }
        Spectral::Aura => 500,
        Spectral::Cryptid => {
            if rank_run {
                500
            } else {
                380
            }
        }
        Spectral::Talisman => 440,
        Spectral::DejaVu => 470,
        Spectral::Trance => 400,
        Spectral::Medium => 380,
        Spectral::Familiar | Spectral::Grim | Spectral::Incantation => 330,
        Spectral::Sigil => {
            if is_flush_run(game) {
                480
            } else {
                150
            }
        }
        Spectral::Ouija => {
            if kind_run {
                350
            } else {
                0
            }
        }
        // Cash plus deck thinning are valuable, especially before late antes.
        // The destruction is random; avoid it in an already thin deck.
        Spectral::Immolate => {
            let total =
                game.deck.cards().len() + game.available.cards().len() + game.discarded.len();
            if total <= 25 {
                0
            } else if game.money < 25 {
                540
            } else {
                440
            }
        }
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

/// Select `count` lowest-value cards. Used for effects that belong on cards
/// the run does not want to play: Stone (loses rank/suit), Gold and Steel
/// (pay off while *held* in hand).
fn bottom_indices(cards: &[Card], count: usize, prefer_unenhanced: bool) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..cards.len()).collect();
    indices.sort_by_key(|&index| {
        let card = &cards[index];
        let enhanced = i32::from(prefer_unenhanced && card.enhancement.is_some());
        (enhanced, card_keep_value(card))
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
                    if destination >= source {
                        // The client resolves Death left-to-right in hand
                        // order: the left selected card is overwritten by the
                        // right one. Selection is stored as a set, so targets
                        // above the source would be silently reversed. Only
                        // propose a destination that precedes the source.
                        continue;
                    }
                    let src = &cards[source];
                    let dst = &cards[destination];
                    if src.value == dst.value
                        && src.suit == dst.suit
                        && src.enhancement.is_none()
                        && dst.enhancement.is_none()
                        && src.edition == dst.edition
                        && src.seal.is_none()
                        && dst.seal.is_none()
                    {
                        continue;
                    }
                    let mut gain = card_keep_value(src) - card_keep_value(dst);
                    if is_flush_run(game) {
                        let suit = super::suits::primary_suit(game);
                        gain += 12 * (i32::from(src.suit == suit) - i32::from(dst.suit == suit));
                    }
                    if primary_hand(game).is_some_and(|p| hand_contains(p, HandRank::OnePair)) {
                        let src_count =
                            cards.iter().filter(|c| c.value == src.value).count() as i32;
                        let dst_count =
                            cards.iter().filter(|c| c.value == dst.value).count() as i32;
                        gain += 4 * (src_count - dst_count);
                    }
                    if gain <= 0 {
                        continue;
                    }
                    if best.as_ref().is_none_or(|(_, best_gain)| gain > *best_gain) {
                        best = Some((vec![destination, source], gain));
                    }
                }
            }
            let (targets, gain) = best?;
            Some((targets, (gain * 5).clamp(0, 60) + 10))
        }
        Tarot::HangedMan => {
            let total = game.deck.cards().len() + cards.len() + game.discarded.len();
            if total <= 25 {
                return None;
            }
            let mut plain: Vec<usize> = (0..cards.len())
                .filter(|&i| {
                    cards[i].enhancement.is_none()
                        && cards[i].edition == Edition::Base
                        && cards[i].seal.is_none()
                })
                .collect();
            // Avoid thinning away cards already supporting the build.
            plain.sort_by_key(|&i| (card_keep_value(&cards[i]), i));
            let count = max.min(plain.len()).min(total - 25);
            if count == 0 || count < min {
                return None;
            }
            plain.truncate(count);
            let bonus: i32 = plain
                .iter()
                .map(|&i| (20 - card_keep_value(&cards[i])).max(0) * 2)
                .sum();
            plain.sort_unstable();
            Some((plain, bonus))
        }
        Tarot::Star => suit_targets(&cards, Suit::Diamond),
        Tarot::Moon => suit_targets(&cards, Suit::Club),
        Tarot::Sun => suit_targets(&cards, Suit::Heart),
        Tarot::World => suit_targets(&cards, Suit::Spade),
        // Prefer upgrading a same-rank group together so that existing
        // pairs/triples survive. Avoid Ace wraparound.
        Tarot::Strength => {
            let mut eligible: Vec<usize> = (0..cards.len())
                .filter(|&i| cards[i].value != balatro_rs::card::Value::Ace)
                .collect();
            eligible.sort_by_key(|&i| {
                let same = cards.iter().filter(|c| c.value == cards[i].value).count();
                (Reverse(same), Reverse(cards[i].value), i)
            });
            let first = *eligible.first()?;
            let mut targets = vec![first];
            if max >= 2 {
                if let Some(&second) = eligible
                    .iter()
                    .skip(1)
                    .find(|&&i| cards[i].value == cards[first].value)
                {
                    targets.push(second);
                } else if min >= 2 {
                    targets.push(*eligible.get(1)?);
                }
            }
            if targets.len() < min {
                return None;
            }
            targets.sort_unstable();
            Some((targets, 5))
        }
        // Stone / Gold / Steel go on the cards the run will not play.
        Tarot::Tower | Tarot::Devil | Tarot::Chariot => Some((bottom_indices(&cards, 1, true), 10)),
        // Wild / Glass go on the cards the run does play.
        Tarot::Lovers | Tarot::Justice => Some((top_indices(&cards, 1, true), 10)),
        // Two-card scoring enhancements.
        Tarot::Magician | Tarot::Empress | Tarot::Hierophant => {
            Some((top_indices(&cards, max.min(cards.len()), true), 8))
        }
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
        return None;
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
        Spectral::Cryptid => (0..cards.len()).max_by_key(|&index| card_keep_value(&cards[index])),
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
