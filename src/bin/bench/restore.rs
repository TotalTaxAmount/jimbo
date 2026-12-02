//! Conversion between engine state and the live client's restore format.

use std::collections::HashSet;

use balatro_rs::{
    card::{Card, Edition, Enhancement, Seal, Suit, Value, card_display},
    game::Game,
    joker::{JokerState, Jokers},
    rank::HandRank,
    stage::Blind,
};
use balatro_types::BossBlind;
use serde_json::{Value as JsonValue, json};
use strum::IntoEnumIterator;

use crate::cases::{ante_base, boss_multiplier};

pub(super) struct RestoreSpec {
    pub(super) ante: usize,
    pub(super) round: usize,
    pub(super) blind: Blind,
    pub(super) boss: BossBlind,
    pub(super) target: f64,
    pub(super) score: f64,
    pub(super) money: usize,
    pub(super) plays: usize,
    pub(super) discards: usize,
    pub(super) skips: usize,
    pub(super) joker_slots: usize,
    pub(super) hand_size: usize,
    pub(super) jokers: Vec<RestoreJoker>,
    pub(super) cards: Vec<RestoreCard>,
    pub(super) deck: Vec<RestoreCard>,
    pub(super) discard: Vec<RestoreCard>,
    pub(super) only_hand: Option<String>,
    pub(super) blind_hands: Vec<String>,
    pub(super) hands_played: usize,
    pub(super) hand_levels: JsonValue,
}

pub(super) struct RestoreJoker {
    pub(super) key: &'static str,
    pub(super) edition: Edition,
    pub(super) eternal: bool,
    pub(super) perishable: bool,
    pub(super) rental: bool,
    pub(super) ability: Option<JsonValue>,
}

pub(super) struct RestoreCard {
    pub(super) id: usize,
    pub(super) key: String,
    pub(super) enhancement: Option<Enhancement>,
    pub(super) edition: Edition,
    pub(super) seal: Option<Seal>,
    pub(super) perma_bonus: i32,
    pub(super) debuff: bool,
}

/// Map sim `JokerState` fields to the live client's `ability` fields. The
/// bench sends these through the mod's `add` endpoint as deep overrides.
fn live_ability(key: &str, state: &JokerState) -> Option<JsonValue> {
    let counter = state.counter;
    let aux = state.aux;
    let value = match key {
        "j_selzer" => json!({ "extra": counter }),
        "j_loyalty_card" => json!({
            "loyalty_remaining": counter,
            "extra": { "every": aux },
        }),
        "j_runner" | "j_ice_cream" | "j_square" => json!({
            "extra": { "chips": counter, "chip_mod": aux },
        }),
        "j_popcorn" | "j_flash" | "j_red_card" | "j_fortune_teller" => json!({
            "mult": counter,
            "extra": aux,
        }),
        "j_constellation" | "j_vampire" | "j_hologram" | "j_lucky_cat" | "j_glass" | "j_ramen"
        | "j_campfire" | "j_madness" => json!({
            "x_mult": counter,
            "extra": aux,
        }),
        "j_caino" => json!({
            "caino_xmult": counter,
            "x_mult": counter,
            "Xmult": counter,
            "extra": aux,
        }),
        "j_turtle_bean" => json!({
            "extra": { "h_size": counter, "h_mod": aux },
        }),
        "j_todo_list" => json!({ "extra": { "dollars": counter } }),
        "j_rocket" => json!({
            "extra": { "dollars": counter, "increase": aux },
        }),
        "j_gros_michel" => json!({ "extra": { "mult": aux } }),
        "j_cavendish" => json!({ "extra": { "Xmult": aux } }),
        "j_invisible" => json!({ "invis_rounds": counter, "extra": aux }),
        "j_ceremonial" => json!({ "mult": counter }),
        "j_green_joker" => json!({
            "mult": counter,
            "extra": { "hand_add": aux },
        }),
        "j_castle" => json!({
            "extra": { "chips": counter, "chip_mod": aux },
        }),
        "j_ancient" | "j_idol" | "j_egg" | "j_gift" | "j_cloud_9" | "j_to_the_moon"
        | "j_delayed_grat" | "j_satellite" | "j_golden" | "j_hallucination" | "j_marble"
        | "j_burglar" | "j_riff_raff" | "j_8_ball" | "j_space" | "j_vagabond" | "j_hiker" => {
            json!({ "extra": aux })
        }
        _ => return None,
    };
    Some(value)
}

fn card_key(value: Value, suit: Suit) -> String {
    let suit = match suit {
        Suit::Spade => "S",
        Suit::Club => "C",
        Suit::Heart => "H",
        Suit::Diamond => "D",
    };
    let value = match value {
        Value::Two => "2",
        Value::Three => "3",
        Value::Four => "4",
        Value::Five => "5",
        Value::Six => "6",
        Value::Seven => "7",
        Value::Eight => "8",
        Value::Nine => "9",
        Value::Ten => "T",
        Value::Jack => "J",
        Value::Queen => "Q",
        Value::King => "K",
        Value::Ace => "A",
    };
    format!("{suit}_{value}")
}

fn enhancement_name(enhancement: Enhancement) -> &'static str {
    match enhancement {
        Enhancement::Bonus => "BONUS",
        Enhancement::Mult => "MULT",
        Enhancement::Wild => "WILD",
        Enhancement::Glass => "GLASS",
        Enhancement::Steel => "STEEL",
        Enhancement::Stone => "STONE",
        Enhancement::Gold => "GOLD",
        Enhancement::Lucky => "LUCKY",
    }
}

pub(super) fn edition_name(edition: Edition) -> &'static str {
    match edition {
        Edition::Base => "BASE",
        Edition::Foil => "FOIL",
        Edition::Holographic => "HOLO",
        Edition::Polychrome => "POLYCHROME",
        Edition::Negative => "NEGATIVE",
    }
}

fn seal_name(seal: Seal) -> &'static str {
    match seal {
        Seal::Gold => "GOLD",
        Seal::Red => "RED",
        Seal::Blue => "BLUE",
        Seal::Purple => "PURPLE",
    }
}

fn restore_card_json(card: &RestoreCard) -> JsonValue {
    let mut value = json!({ "key": card.key, "id": card.id });
    if let Some(enhancement) = card.enhancement {
        value["enhancement"] = json!(enhancement_name(enhancement));
    }
    if card.edition != Edition::Base {
        value["edition"] = json!(edition_name(card.edition));
    }
    if let Some(seal) = card.seal {
        value["seal"] = json!(seal_name(seal));
    }
    if card.perma_bonus != 0 {
        value["perma_bonus"] = json!(card.perma_bonus);
    }
    if card.debuff {
        value["debuff"] = json!(true);
    }
    value
}

fn restore_joker_json(joker: &RestoreJoker) -> JsonValue {
    let mut value = json!({ "key": joker.key });
    if joker.edition != Edition::Base {
        value["edition"] = json!(edition_name(joker.edition));
    }
    if joker.eternal {
        value["eternal"] = json!(true);
    }
    if joker.perishable {
        value["perishable"] = json!(5);
    }
    if joker.rental {
        value["rental"] = json!(true);
    }
    if let Some(ability) = &joker.ability {
        value["ability"] = ability.clone();
    }
    value
}

fn hand_rank_live_name(rank: HandRank) -> &'static str {
    match rank {
        HandRank::HighCard => "High Card",
        HandRank::OnePair => "Pair",
        HandRank::TwoPair => "Two Pair",
        HandRank::ThreeOfAKind => "Three of a Kind",
        HandRank::Straight => "Straight",
        HandRank::Flush => "Flush",
        HandRank::FullHouse => "Full House",
        HandRank::FourOfAKind => "Four of a Kind",
        HandRank::StraightFlush => "Straight Flush",
        HandRank::RoyalFlush => "Royal Flush",
        HandRank::FiveOfAKind => "Five of a Kind",
        HandRank::FlushHouse => "Flush House",
        HandRank::FlushFive => "Flush Five",
    }
}

fn hand_levels_json(game: &Game) -> Result<JsonValue, String> {
    let state = serde_json::to_value(game)
        .map_err(|error| format!("serialize state for hand history: {error}"))?;
    let played_this_round: Vec<String> = state
        .get("hand_ranks_played_this_round")
        .and_then(JsonValue::as_array)
        .map(|ranks| {
            ranks
                .iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let mut levels = serde_json::Map::new();
    for rank in HandRank::iter().filter(|rank| *rank != HandRank::RoyalFlush) {
        let level = game.planetarium.level(rank);
        levels.insert(
            hand_rank_live_name(rank).to_string(),
            json!({
                "level": level.level,
                "chips": level.chips,
                "mult": level.mult,
                "played": level.plays,
                "played_this_round": usize::from(
                    played_this_round.iter().any(|name| name == &format!("{rank:?}"))
                ),
            }),
        );
    }
    Ok(JsonValue::Object(levels))
}

pub(super) fn build_restore_spec(game: &Game) -> Result<RestoreSpec, String> {
    let blind = game
        .blind
        .ok_or_else(|| "state has no active blind".to_string())?;
    let boss = game
        .current_boss
        .ok_or_else(|| "state has no boss blind".to_string())?;
    let to_restore_card = |card: &Card| RestoreCard {
        id: card.id,
        key: card_key(card.value, card.suit),
        enhancement: card.enhancement,
        edition: card.edition,
        seal: card.seal,
        perma_bonus: card.bonus_chips,
        debuff: game.is_card_debuffed(card),
    };
    let cards: Vec<RestoreCard> = game.available.cards().iter().map(to_restore_card).collect();
    let deck: Vec<RestoreCard> = game.deck.cards().iter().map(to_restore_card).collect();
    let discard: Vec<RestoreCard> = game.discarded.iter().map(to_restore_card).collect();
    let only_hand = game
        .mouth_only_hand
        .map(|rank| hand_rank_live_name(rank.scoring_rank()).to_string());
    let eye_hands = game
        .eye_hands()
        .unwrap_or_else(|| game.hand_ranks_played_this_round());
    let mut blind_hands: Vec<String> = eye_hands
        .iter()
        .map(|rank| hand_rank_live_name(rank.scoring_rank()).to_string())
        .collect();
    blind_hands.sort();
    blind_hands.dedup();
    let jokers: Vec<RestoreJoker> = game
        .jokers
        .iter()
        .map(|joker| {
            let state = joker.state();
            let stickers = joker.stickers();
            let ability = live_ability(joker.id(), &state);
            if ability.is_none()
                && (state.counter != 0.0 || state.aux != 0.0 || state.selector.is_some())
            {
                eprintln!(
                    "live replay: {} state is not restorable yet (counter {:.2}, aux {:.2}); live will use its fresh state",
                    joker.id(),
                    state.counter,
                    state.aux
                );
            }
            RestoreJoker {
                key: joker.id(),
                edition: joker.edition(),
                eternal: stickers.eternal,
                perishable: stickers.perishable,
                rental: stickers.rental,
                ability,
            }
        })
        .collect();

    Ok(RestoreSpec {
        ante: game.ante_current.as_usize(),
        round: game.round,
        blind,
        boss,
        target: game.required_score(),
        score: game.score,
        money: game.money,
        plays: game.plays,
        discards: game.discards_remaining,
        skips: game.skips,
        joker_slots: game.config.joker_slots.max(jokers.len()).max(5),
        hand_size: game.hand_size().max(cards.len()).max(8),
        jokers,
        cards,
        deck,
        discard,
        only_hand,
        blind_hands,
        hands_played: game.hands_played_this_round,
        hand_levels: hand_levels_json(game)?,
    })
}

pub(super) fn live_ante_scaling(spec: &RestoreSpec) -> f64 {
    let base = ante_base(spec.ante);
    let multiplier = match spec.blind {
        Blind::Small => 1.0,
        Blind::Big => 1.5,
        Blind::Boss => boss_multiplier(spec.boss),
    };
    spec.target / (base * multiplier).max(1.0)
}

pub(super) fn restore_json(spec: &RestoreSpec) -> JsonValue {
    json!({
        "ante": spec.ante,
        "round": spec.round,
        "score": spec.score,
        "money": spec.money,
        "hands": spec.plays,
        "discards": spec.discards,
        "skips": spec.skips,
        "joker_slots": spec.joker_slots,
        "hand_size": spec.hand_size,
        "jokers": spec.jokers.iter().map(restore_joker_json).collect::<Vec<_>>(),
        "cards": spec.cards.iter().map(restore_card_json).collect::<Vec<_>>(),
        "deck": spec.deck.iter().map(restore_card_json).collect::<Vec<_>>(),
        "discard": spec.discard.iter().map(restore_card_json).collect::<Vec<_>>(),
        "only_hand": spec.only_hand,
        "blind_hands": spec.blind_hands,
        "hands_played": spec.hands_played,
        "hand_levels": spec.hand_levels.clone(),
    })
}

/// Translate plan indices from the captured hand to the restored live hand.
/// Card ids are preserved by restore; the fingerprint fallback covers older
/// clients that assign fresh ids.
pub(super) fn map_hand_indices(
    source: &[Card],
    live: &[Card],
    indices: &[usize],
    label: &str,
) -> Result<Vec<usize>, String> {
    let mut used = vec![false; live.len()];
    let mut mapped = Vec::with_capacity(indices.len());
    for &index in indices {
        let card = source
            .get(index)
            .ok_or_else(|| format!("{label}: index {index} is outside the captured hand"))?;
        let mut found = live
            .iter()
            .enumerate()
            .find(|(position, candidate)| !used[*position] && candidate.id == card.id)
            .map(|(position, _)| position);
        if found.is_none() {
            found = live
                .iter()
                .enumerate()
                .find(|(position, candidate)| {
                    !used[*position]
                        && restore_card_fingerprint(candidate) == restore_card_fingerprint(card)
                })
                .map(|(position, _)| position);
        }
        let position = found.ok_or_else(|| {
            format!(
                "{label}: card {} (id {}) is missing from the restored hand",
                card_display(card),
                card.id
            )
        })?;
        used[position] = true;
        mapped.push(position);
    }
    Ok(mapped)
}

pub(super) fn same_card_identity(left: &Card, right: &Card) -> bool {
    restore_card_fingerprint(left) == restore_card_fingerprint(right)
}

pub(super) fn restore_card_fingerprint(card: &Card) -> String {
    format!(
        "{}:{:?}:{:?}:{:?}:{}",
        card_display(card),
        card.enhancement,
        card.seal,
        card.edition,
        card.bonus_chips
    )
}

pub(super) fn restore_joker_fingerprint(joker: &Jokers) -> String {
    format!(
        "{}:{:?}:{:?}:{:?}",
        joker.id(),
        joker.edition(),
        joker.stickers(),
        joker.state()
    )
}

pub(super) fn diff_restore(expected: &Game, actual: &Game) -> Vec<String> {
    let mut diffs = Vec::new();
    if expected.ante_current != actual.ante_current {
        diffs.push(format!(
            "ante: expected {:?}, live {:?}",
            expected.ante_current, actual.ante_current
        ));
    }
    if expected.blind != actual.blind {
        diffs.push(format!(
            "blind: expected {:?}, live {:?}",
            expected.blind, actual.blind
        ));
    }
    if expected.current_boss != actual.current_boss {
        diffs.push(format!(
            "boss: expected {:?}, live {:?}",
            expected.current_boss, actual.current_boss
        ));
    }
    if expected.required_score() != actual.required_score() {
        diffs.push(format!(
            "target: expected {}, live {}",
            expected.required_score(),
            actual.required_score()
        ));
    }
    if expected.score != actual.score {
        diffs.push(format!(
            "score: expected {}, live {}",
            expected.score, actual.score
        ));
    }
    if expected.money != actual.money {
        diffs.push(format!(
            "money: expected {}, live {}",
            expected.money, actual.money
        ));
    }
    if expected.plays != actual.plays {
        diffs.push(format!(
            "hands left: expected {}, live {}",
            expected.plays, actual.plays
        ));
    }
    if expected.discards_remaining != actual.discards_remaining {
        diffs.push(format!(
            "discards left: expected {}, live {}",
            expected.discards_remaining, actual.discards_remaining
        ));
    }
    if expected.skips != actual.skips {
        diffs.push(format!(
            "skips: expected {}, live {}",
            expected.skips, actual.skips
        ));
    }

    let expected_hand: Vec<String> = expected
        .available
        .cards()
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    let actual_hand: Vec<String> = actual
        .available
        .cards()
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    if expected_hand != actual_hand {
        diffs.push(format!(
            "hand: expected {expected_hand:?}, live {actual_hand:?}"
        ));
    }
    let expected_deck: Vec<String> = expected
        .deck
        .cards()
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    let actual_deck: Vec<String> = actual
        .deck
        .cards()
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    if expected_deck != actual_deck {
        diffs.push(format!(
            "deck: expected {} cards {expected_deck:?}, live {} cards {actual_deck:?}",
            expected_deck.len(),
            actual_deck.len()
        ));
    }
    let expected_discard: Vec<String> = expected
        .discarded
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    let actual_discard: Vec<String> = actual
        .discarded
        .iter()
        .map(restore_card_fingerprint)
        .collect();
    if expected_discard != actual_discard {
        diffs.push(format!(
            "discard: expected {} cards {expected_discard:?}, live {} cards {actual_discard:?}",
            expected_discard.len(),
            actual_discard.len()
        ));
    }
    if expected.mouth_only_hand.map(|rank| rank.scoring_rank())
        != actual.mouth_only_hand.map(|rank| rank.scoring_rank())
    {
        diffs.push(format!(
            "mouth only_hand: expected {:?}, live {:?}",
            expected.mouth_only_hand, actual.mouth_only_hand
        ));
    }
    if expected.hands_played_this_round != actual.hands_played_this_round {
        diffs.push(format!(
            "hands played this round: expected {}, live {}",
            expected.hands_played_this_round, actual.hands_played_this_round
        ));
    }
    let expected_played: HashSet<HandRank> = expected
        .hand_ranks_played_this_round()
        .iter()
        .map(|rank| rank.scoring_rank())
        .collect();
    let actual_played: HashSet<HandRank> = actual
        .hand_ranks_played_this_round()
        .iter()
        .map(|rank| rank.scoring_rank())
        .collect();
    if expected_played != actual_played {
        diffs.push(format!(
            "hand types played this round: expected {expected_played:?}, live {actual_played:?}"
        ));
    }
    if expected.current_boss == Some(BossBlind::Eye) || actual.current_boss == Some(BossBlind::Eye)
    {
        let expected_eye: HashSet<HandRank> = expected
            .eye_hands()
            .unwrap_or_else(|| expected.hand_ranks_played_this_round())
            .iter()
            .map(|rank| rank.scoring_rank())
            .collect();
        let actual_eye: HashSet<HandRank> = actual
            .eye_hands()
            .unwrap_or_else(|| actual.hand_ranks_played_this_round())
            .iter()
            .map(|rank| rank.scoring_rank())
            .collect();
        if expected_eye != actual_eye {
            diffs.push(format!(
                "The Eye hands: expected {expected_eye:?}, live {actual_eye:?}"
            ));
        }
    }
    for (index, (expected_card, actual_card)) in expected
        .available
        .cards()
        .iter()
        .zip(actual.available.cards().iter())
        .enumerate()
    {
        let expected_debuff = expected.is_card_debuffed(expected_card);
        let actual_debuff = actual.is_card_debuffed(actual_card);
        if expected_debuff != actual_debuff {
            diffs.push(format!(
                "hand[{index}] debuff: expected {expected_debuff}, live {actual_debuff}"
            ));
        }
    }

    let expected_jokers: Vec<String> = expected
        .jokers
        .iter()
        .map(restore_joker_fingerprint)
        .collect();
    let actual_jokers: Vec<String> = actual
        .jokers
        .iter()
        .map(restore_joker_fingerprint)
        .collect();
    if expected_jokers != actual_jokers {
        diffs.push(format!(
            "jokers: expected {expected_jokers:?}, live {actual_jokers:?}"
        ));
    }

    for rank in HandRank::iter().filter(|rank| *rank != HandRank::RoyalFlush) {
        let expected_level = expected.planetarium.level(rank);
        let actual_level = actual.planetarium.level(rank);
        if (
            expected_level.level,
            expected_level.chips,
            expected_level.mult,
            expected_level.plays,
        ) != (
            actual_level.level,
            actual_level.chips,
            actual_level.mult,
            actual_level.plays,
        ) {
            diffs.push(format!(
                "{} level: expected {:?}, live {:?}",
                hand_rank_live_name(rank),
                expected_level,
                actual_level
            ));
        }
    }

    diffs
}
