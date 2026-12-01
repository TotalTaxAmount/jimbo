//! Minimal run policy used by the CLI and the simulator.

use std::cmp::Reverse;

use balatro_rs::{
    card::{Card, Edition, Suit},
    consumable::Consumable,
    game::Game,
    joker::{Jokers, Rarity},
    pack::{PackCategory, PackContent, PackSize},
    planet::Planets,
    rank::HandRank,
    spectral::Spectral,
    stage::Stage,
    tarot::Tarot,
    voucher::Voucher,
};

use super::MacroAction;

/// Money the policy tries to keep before discretionary purchases.
pub const INTEREST_FLOOR: usize = 5;

/// Jokers below this score are not worth a shelf slot. This is only used to
/// keep deliberately downweighted Jokers out of the lineup; every ordinary
/// Joker scores well above it.
const MIN_JOKER_SCORE: i32 = 1;

/// Buy the best available upgrade while preserving the interest floor.
pub fn shop_action(game: &Game) -> Option<MacroAction> {
    shop_action_with_floor(game, INTEREST_FLOOR)
}

pub(super) fn shop_action_with_floor(game: &Game, interest_floor: usize) -> Option<MacroAction> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }

    // Planets are pure upgrades and cost nothing to use. Spend them before
    // shopping so the slots can be refilled.
    if let Some(index) = game
        .consumables
        .iter()
        .position(|consumable| matches!(consumable, Consumable::Planet(_)))
    {
        return Some(MacroAction::UseConsumable {
            index,
            targets: Vec::new(),
        });
    }

    // Build the Joker lineup first; packs and vouchers compete for the same
    // cash and should not starve the scoring engine.
    if let Some(index) = best_joker(game, interest_floor) {
        return Some(MacroAction::BuyJoker(index));
    }
    if let Some(index) = best_voucher(game, interest_floor) {
        return Some(MacroAction::BuyVoucher(index));
    }
    if let Some(index) = best_pack(game, interest_floor.max(8)) {
        return Some(MacroAction::BuyPack(index));
    }
    if let Some(index) = best_consumable(game, interest_floor) {
        return Some(MacroAction::BuyConsumable(index));
    }
    None
}

/// Choose an in-hand Tarot/Spectral to use during a blind.
///
/// Only positive-value effects are considered. A target-bearing card must have
/// a legal target set (the same helper the pack picker uses); a dead effect
/// such as the Fool with nothing to copy or the Hermit at $0 stays unused.
pub(super) fn blind_consumable_action(game: &Game) -> Option<MacroAction> {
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

fn affordable(cost: usize, money: usize, floor: usize) -> bool {
    cost == 0 || (cost <= money && money - cost >= floor)
}

fn best_voucher(game: &Game, floor: usize) -> Option<usize> {
    game.shop
        .vouchers
        .iter()
        .enumerate()
        .filter(|(_, offer)| !offer.owned && !game.vouchers.has(offer.item))
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(game.vouchers.discount_pct());
            affordable(cost, game.money, floor).then_some((voucher_score(game, offer.item), index))
        })
        .filter(|(score, _)| *score >= 60)
        .max_by_key(|(score, _)| *score)
        .map(|(_, index)| index)
}

fn voucher_score(game: &Game, voucher: Voucher) -> u8 {
    match voucher {
        // Blank is a dead voucher on its own, but it is the only way to reach
        // Antimatter's extra Joker slot. Value it while that chain is live.
        Voucher::Blank => {
            if game.vouchers.has(Voucher::Antimatter) {
                0
            } else {
                95
            }
        }
        Voucher::Antimatter => 125,
        Voucher::Overstock | Voucher::OverstockPlus => 100,
        Voucher::Grabber | Voucher::NachoTong => 95,
        Voucher::Wasteful | Voucher::Recyclomancy => 90,
        Voucher::Telescope | Voucher::Observatory => 85,
        Voucher::SeedMoney | Voucher::MoneyTree => 80,
        Voucher::RerollSurplus | Voucher::RerollGlut => 75,
        Voucher::MagicTrick => 70,
        Voucher::PaintBrush | Voucher::Palette => 65,
        Voucher::ClearanceSale | Voucher::Liquidation => 60,
        Voucher::Hone | Voucher::GlowUp => 50,
        Voucher::TarotMerchant
        | Voucher::TarotTycoon
        | Voucher::PlanetMerchant
        | Voucher::PlanetTycoon => 40,
        Voucher::CrystalBall | Voucher::OmenGlobe => 35,
        _ => 20,
    }
}

fn best_pack(game: &Game, floor: usize) -> Option<usize> {
    let discount = game.vouchers.discount_pct();
    game.shop
        .packs
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            // Category is the prior; the actual contents still decide whether
            // the pack is worth buying and, later, which card to take.
            let contents = offer
                .item
                .contents
                .iter()
                .filter_map(|content| pack_content_base(game, content))
                .max();
            let contents = contents?;
            let bonus = (contents / 50).clamp(0, 20);
            Some((
                pack_score(offer.item.category, offer.item.size) + bonus,
                index,
            ))
        })
        .max_by_key(|(score, _)| *score)
        .map(|(_, index)| index)
}

fn pack_score(category: PackCategory, size: PackSize) -> i32 {
    let category = match category {
        PackCategory::Buffoon => 100,
        // Spectral cards are run-defining; keep them at least on par with
        // Arcana instead of the old worst-category score.
        PackCategory::Spectral => 88,
        PackCategory::Celestial => 85,
        PackCategory::Arcana => 80,
        PackCategory::Standard => 55,
    };
    category
        + match size {
            PackSize::Mega => 3,
            PackSize::Jumbo => 2,
            PackSize::Normal => 1,
        }
}

fn best_consumable(game: &Game, floor: usize) -> Option<usize> {
    if game.consumables.len() >= game.consumable_slots() {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .consumables
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            if !affordable(cost, game.money, floor) {
                return None;
            }
            match offer.item {
                Consumable::Planet(planet) => Some((planet_score(game, planet), index)),
                _ => None,
            }
        })
        .max_by_key(|(score, index)| (*score, *index))
        .map(|(_, index)| index)
}

fn best_joker(game: &Game, floor: usize) -> Option<usize> {
    if game.jokers.len() >= game.joker_slots() {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .jokers
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let cost = offer.effective_cost(discount);
            let score = joker_score(&offer.item);
            (score >= MIN_JOKER_SCORE && affordable(cost, game.money, floor))
                .then_some((score, index))
        })
        .max_by_key(|(score, _)| *score)
        .map(|(_, index)| index)
}

fn joker_score(joker: &Jokers) -> i32 {
    let key = match joker.id() {
        "j_blueprint" | "j_brainstorm" | "j_baron" | "j_mime" | "j_hologram" | "j_campfire"
        | "j_obelisk" | "j_constellation" | "j_flash" | "j_supernova" | "j_hit_the_road"
        | "j_loyalty_card" | "j_lucky_cat" | "j_glass" | "j_steel_joker" | "j_ancient"
        | "j_idol" | "j_triboulet" | "j_yorick" | "j_stencil" => 200,
        "j_egg" | "j_rocket" | "j_to_the_moon" | "j_golden" | "j_business" | "j_bull"
        | "j_bootstraps" | "j_ceremonial" | "j_green_joker" | "j_ride_the_bus"
        | "j_spare_trousers" | "j_fortune_teller" | "j_midas_mask" => 160,
        "j_stuntman" | "j_abstract" | "j_scary_face" | "j_gros_michel" | "j_odd_todd"
        | "j_even_steven" | "j_scholar" | "j_half" | "j_banner" | "j_mystic_summit"
        | "j_fibonacci" => 120,
        // DNA and Trading Card are only good when the Micro planner can force
        // a single-card play/discard. It cannot do that yet, so they are a
        // wasted Joker slot. The Macro `Setup` intent batch will re-enable
        // them once single-card setup exists.
        "j_dna" | "j_trading" => -120,
        _ => 60,
    };
    let rarity = match joker.rarity() {
        Rarity::Legendary => 4,
        Rarity::Rare => 3,
        Rarity::Uncommon => 2,
        Rarity::Common => 1,
    };
    key + rarity * 20 + joker.cost() as i32
}

/// Score a Planet for the current run.
///
/// A hand that has actually been played (or levelled) should beat an unplayed
/// hand even when the latter has a stronger base rank, so both `plays` and
/// `level` dominate the small hand-strength prior.
fn planet_score(game: &Game, planet: Planets) -> i32 {
    let rank = planet.hand_rank();
    let level = game.planetarium.level(rank);
    let base = 20;
    let plays = (level.plays.min(10) as i32) * 15;
    let levels = (level.level.saturating_sub(1).min(10) as i32) * 12;
    base + hand_strength_prior(rank.scoring_rank()) + plays + levels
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

/// One pack pick: the score and the legal target positions it needs.
struct PackChoice {
    score: i32,
    targets: Vec<usize>,
}

fn joker_fits(game: &Game, joker: &Jokers) -> bool {
    // Negative Jokers raise the slot cap before the capacity check.
    joker.edition() == Edition::Negative || game.jokers.len() < game.joker_slots()
}

/// Context-free content value, used when comparing whole packs in the shop.
///
/// Target-bearing Tarots/Spectrals are included here because their targets
/// only exist once the pack is open (Arcana/Spectral packs draw a hand).
fn pack_content_base(game: &Game, content: &PackContent) -> Option<i32> {
    match content {
        PackContent::Joker(joker) => (joker_score(joker) >= MIN_JOKER_SCORE
            && joker_fits(game, joker))
        .then_some(1000 + joker_score(joker)),
        PackContent::Planet(planet) => Some(650 + planet_score(game, *planet)),
        PackContent::Tarot(tarot) => {
            let score = tarot_score(game, *tarot);
            (score > 0).then_some(500 + score)
        }
        PackContent::Spectral(spectral) => {
            let score = spectral_score(game, *spectral);
            (score > 0).then_some(700 + score)
        }
        PackContent::PlayingCard(_) => Some(300),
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
pub(super) fn pack_action(game: &Game) -> Option<MacroAction> {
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

fn tarot_score(game: &Game, tarot: Tarot) -> i32 {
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
        Tarot::Star | Tarot::Moon | Tarot::Sun | Tarot::World => 430,
        Tarot::Strength => 390,
        Tarot::Chariot | Tarot::Justice | Tarot::Devil => 410,
        Tarot::Magician | Tarot::Empress | Tarot::Hierophant | Tarot::Lovers | Tarot::Tower => 380,
    }
}

fn fool_has_copy_target(game: &Game) -> bool {
    game.last_consumable_used.is_some() || game.tarots_used > 0 || !game.planets_used.is_empty()
}

fn spectral_score(game: &Game, spectral: Spectral) -> i32 {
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
fn card_keep_value(card: &Card) -> i32 {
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

fn tarot_targets(game: &Game, tarot: Tarot) -> Option<(Vec<usize>, i32)> {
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

fn spectral_targets(game: &Game, spectral: Spectral) -> Option<(Vec<usize>, i32)> {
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

#[cfg(test)]
mod tests {
    use balatro_rs::{
        available::Available,
        card::{Seal, Suit, Value},
        config::Config,
        joker::{Dna, Jokers, TheJoker, TradingCard},
        pack::{OpenPackState, Pack},
        shop::ShopOffer,
        voucher::Vouchers,
    };

    use super::*;

    fn test_game() -> Game {
        Game::new(Config::new())
    }

    fn game_with_hand(cards: Vec<(Value, Suit)>) -> Game {
        let mut game = test_game();
        game.stage = Stage::PackOpen();
        game.available = Available::from_cards(
            cards
                .into_iter()
                .map(|(value, suit)| (Card::new(value, suit), false))
                .collect(),
        );
        game
    }

    fn open_pack(game: &mut Game, contents: Vec<PackContent>, picks_remaining: usize) {
        game.open_pack = Some(OpenPackState {
            contents,
            picks_remaining,
            description: "test pack".to_string(),
        });
    }

    fn shop_game(money: usize) -> Game {
        let mut game = test_game();
        game.money = money;
        game.stage = Stage::Shop();
        game
    }

    fn pack(category: PackCategory, contents: Vec<PackContent>) -> Pack {
        Pack {
            category,
            size: PackSize::Normal,
            contents,
        }
    }

    fn assert_legal_targets(game: &Game, min: usize, max: usize, targets: &[usize]) {
        assert!(targets.len() >= min && targets.len() <= max);
        let hand_len = game.available.cards().len();
        let unique: std::collections::HashSet<_> = targets.iter().copied().collect();
        assert_eq!(unique.len(), targets.len());
        assert!(targets.iter().all(|target| *target < hand_len));
    }

    #[test]
    fn blank_is_buyable_while_antimatter_is_top_tier() {
        let game = shop_game(20);
        assert!(voucher_score(&game, Voucher::Blank) >= 60);
        assert!(
            voucher_score(&game, Voucher::Blank) > voucher_score(&game, Voucher::ClearanceSale)
        );
        assert!(
            voucher_score(&game, Voucher::Antimatter) > voucher_score(&game, Voucher::Overstock)
        );

        // Once Antimatter is owned, Blank is a dead offer again.
        let mut redeemed = shop_game(20);
        redeemed.vouchers = Vouchers::from_owned(vec![Voucher::Blank, Voucher::Antimatter]);
        assert_eq!(voucher_score(&redeemed, Voucher::Blank), 0);
    }

    #[test]
    fn blank_is_bought_but_does_not_outrank_a_joker() {
        let mut game = shop_game(20);
        game.shop
            .vouchers
            .push(ShopOffer::with_cost(Voucher::Blank, 10, false));
        assert_eq!(best_voucher(&game, INTEREST_FLOOR), Some(0));

        // A real Joker purchase is still checked first in `shop_action`.
        game.shop.jokers.push(ShopOffer::with_cost(
            Jokers::TheJoker(TheJoker::default()),
            4,
            false,
        ));
        assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(0)));
    }

    #[test]
    fn spectral_packs_are_not_the_worst_category() {
        assert!(
            pack_score(PackCategory::Spectral, PackSize::Normal)
                > pack_score(PackCategory::Standard, PackSize::Normal)
        );
        assert!(
            pack_score(PackCategory::Spectral, PackSize::Normal)
                >= pack_score(PackCategory::Arcana, PackSize::Normal)
        );
        assert!(
            pack_score(PackCategory::Buffoon, PackSize::Normal)
                > pack_score(PackCategory::Spectral, PackSize::Normal)
        );

        // The shop compares contents too, but a Spectral pack should still beat
        // an obviously worse Standard pack.
        let mut game = shop_game(30);
        game.shop.packs.push(ShopOffer::with_cost(
            pack(
                PackCategory::Standard,
                vec![PackContent::PlayingCard(Card::new(Value::Two, Suit::Spade))],
            ),
            4,
            false,
        ));
        game.shop.packs.push(ShopOffer::with_cost(
            pack(
                PackCategory::Spectral,
                vec![PackContent::Spectral(Spectral::Talisman)],
            ),
            4,
            false,
        ));
        assert_eq!(best_pack(&game, INTEREST_FLOOR), Some(1));
    }

    #[test]
    fn pack_action_picks_star_with_legal_targets() {
        let mut game = game_with_hand(vec![
            (Value::Two, Suit::Spade),
            (Value::King, Suit::Heart),
            (Value::Three, Suit::Club),
        ]);
        open_pack(&mut game, vec![PackContent::Tarot(Tarot::Star)], 1);

        let action = pack_action(&game).expect("The Star is useful");
        let MacroAction::PickPackCard { index, targets } = action.clone() else {
            panic!("expected a pack pick, got {action:?}");
        };
        assert_eq!(index, 0);
        assert_legal_targets(&game, 1, 3, &targets);

        action.execute_sim(&mut game).expect("apply The Star");
        assert_eq!(game.stage, Stage::Shop());
        assert!(game.available.selected().is_empty());
    }

    #[test]
    fn pack_action_picks_talisman_with_one_legal_target() {
        let mut game = game_with_hand(vec![(Value::Two, Suit::Spade), (Value::King, Suit::Heart)]);
        open_pack(
            &mut game,
            vec![PackContent::Spectral(Spectral::Talisman)],
            1,
        );

        let action = pack_action(&game).expect("Talisman is useful");
        let MacroAction::PickPackCard { index, targets } = action.clone() else {
            panic!("expected a pack pick, got {action:?}");
        };
        assert_eq!(index, 0);
        assert_legal_targets(&game, 1, 1, &targets);
        // It should target the strongest card, not an arbitrary one.
        assert_eq!(targets, vec![1]);

        action.execute_sim(&mut game).expect("apply Talisman");
        assert!(
            game.deck
                .cards()
                .iter()
                .any(|card| matches!(card.seal, Some(Seal::Gold)))
        );
    }

    #[test]
    fn death_copies_onto_the_lowest_card_and_takes_two_targets() {
        let mut game = game_with_hand(vec![
            (Value::Two, Suit::Spade),
            (Value::Ace, Suit::Heart),
            (Value::Five, Suit::Club),
        ]);
        open_pack(&mut game, vec![PackContent::Tarot(Tarot::Death)], 1);

        let action = pack_action(&game).expect("Death is useful");
        let MacroAction::PickPackCard { targets, .. } = action else {
            panic!("expected a pack pick");
        };
        assert_legal_targets(&game, 2, 2, &targets);
        // [destination, source]: the Two is overwritten by the Ace.
        assert_eq!(targets, vec![0, 1]);
    }

    #[test]
    fn fool_requires_a_prior_consumable() {
        let mut game = game_with_hand(vec![(Value::Two, Suit::Spade)]);
        open_pack(&mut game, vec![PackContent::Tarot(Tarot::Fool)], 1);
        assert_eq!(pack_action(&game), Some(MacroAction::SkipPack));

        game.last_consumable_used = Some(Consumable::Planet(Planets::Mercury));
        let action = pack_action(&game).expect("Fool can copy Mercury");
        assert!(matches!(action, MacroAction::PickPackCard { index: 0, .. }));
        action.execute_sim(&mut game).expect("apply The Fool");
        assert_eq!(game.consumables, vec![Consumable::Planet(Planets::Mercury)]);
    }

    #[test]
    fn planet_choice_prefers_played_hands_over_unplayed_ones() {
        let mut game = shop_game(20);
        game.planetarium.level_up(HandRank::OnePair);
        game.planetarium.play(HandRank::OnePair);

        assert!(
            planet_score(&game, Planets::Mercury) > planet_score(&game, Planets::Jupiter),
            "a played/levelled pair should beat an unplayed flush"
        );

        // The shop must use the planet score, not the most expensive offer.
        game.shop.consumables.push(ShopOffer::with_cost(
            Consumable::Planet(Planets::Jupiter),
            8,
            false,
        ));
        game.shop.consumables.push(ShopOffer::with_cost(
            Consumable::Planet(Planets::Mercury),
            3,
            false,
        ));
        assert_eq!(best_consumable(&game, INTEREST_FLOOR), Some(1));
    }

    #[test]
    fn celestial_pack_is_not_skipped_when_slots_are_full() {
        let mut game = game_with_hand(Vec::new());
        // Planet picks apply directly to the Planetarium; they do not consume
        // a slot, so a full inventory must not turn a Celestial pack into a
        // skip.
        game.consumables = (0..game.consumable_slots())
            .map(|_| Consumable::Planet(Planets::Pluto))
            .collect();
        open_pack(&mut game, vec![PackContent::Planet(Planets::Jupiter)], 1);

        let action = pack_action(&game).expect("Celestial pack is useful");
        let MacroAction::PickPackCard { index, targets } = action else {
            panic!("expected a planet pick");
        };
        assert_eq!(index, 0);
        assert!(targets.is_empty());
    }

    #[test]
    fn dna_and_trading_card_are_not_top_tier() {
        let dna = Jokers::Dna(Dna::default());
        let trading = Jokers::TradingCard(TradingCard::default());
        let baseline = Jokers::TheJoker(TheJoker::default());

        assert!(joker_score(&dna) < joker_score(&baseline));
        assert!(joker_score(&trading) < joker_score(&baseline));
        assert!(joker_score(&dna) < MIN_JOKER_SCORE);
        assert!(joker_score(&trading) < MIN_JOKER_SCORE);

        let mut game = shop_game(20);
        game.shop.jokers.push(ShopOffer::with_cost(dna, 8, false));
        assert_eq!(best_joker(&game, INTEREST_FLOOR), None);
    }

    #[test]
    fn buffoon_pack_with_only_an_unusable_joker_is_skipped() {
        let mut game = game_with_hand(Vec::new());
        open_pack(
            &mut game,
            vec![PackContent::Joker(Jokers::Dna(Dna::default()))],
            1,
        );
        assert_eq!(pack_action(&game), Some(MacroAction::SkipPack));
    }

    #[test]
    fn multi_pick_pack_takes_the_second_card_while_picks_remain() {
        let mut game = game_with_hand(Vec::new());
        open_pack(
            &mut game,
            vec![
                PackContent::Planet(Planets::Jupiter),
                PackContent::Planet(Planets::Mercury),
            ],
            2,
        );

        let first = pack_action(&game).expect("first pick");
        first.execute_sim(&mut game).expect("apply first pick");
        assert_eq!(game.stage, Stage::PackOpen());
        assert_eq!(game.open_pack.as_ref().unwrap().picks_remaining, 1);

        let second = pack_action(&game).expect("second pick");
        assert!(matches!(second, MacroAction::PickPackCard { .. }));
        second.execute_sim(&mut game).expect("apply second pick");
        assert_eq!(game.stage, Stage::Shop());
        assert!(game.open_pack.is_none());
    }
}
