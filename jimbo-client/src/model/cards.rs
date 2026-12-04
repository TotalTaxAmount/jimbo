//! Playing-card, enhancement, edition, seal, and hand/planetarium parsing.

use std::collections::{HashMap, HashSet};

use balatro_rs::{
    card::{Card, Edition, Enhancement, Seal, Suit, Value},
    consumable::Consumable,
    planet::Planetarium,
    rank::HandRank,
};
use log::warn;
use serde_json::json;
use strum::IntoEnumIterator;

use super::gamestate::{CardInfo, GameState, HandInfo};

pub(super) fn parse_playing_card(info: &CardInfo) -> Option<Card> {
    let (raw_suit, raw_value) = info.key.split_once('_')?;
    let suit = match raw_suit {
        "S" => Suit::Spade,
        "C" => Suit::Club,
        "H" => Suit::Heart,
        "D" => Suit::Diamond,
        other => {
            warn!("unknown card suit {other} in key {}", info.key);
            return None;
        }
    };
    let value = match raw_value {
        "2" => Value::Two,
        "3" => Value::Three,
        "4" => Value::Four,
        "5" => Value::Five,
        "6" => Value::Six,
        "7" => Value::Seven,
        "8" => Value::Eight,
        "9" => Value::Nine,
        "T" => Value::Ten,
        "J" => Value::Jack,
        "Q" => Value::Queen,
        "K" => Value::King,
        "A" => Value::Ace,
        other => {
            warn!("unknown card value {other} in key {}", info.key);
            return None;
        }
    };

    let mut card = Card::new(value, suit);
    // Keep the client's card identity so per-card state (debuffs, selections,
    // live action replay) can be mapped back to the simulator.
    if info.id > 0 {
        card.id = info.id;
    }
    card.enhancement = info
        .modifier
        .enhancement
        .as_deref()
        .and_then(parse_enhancement);
    card.edition = info
        .modifier
        .edition
        .as_deref()
        .map(parse_edition)
        .unwrap_or(Edition::Base);
    card.seal = info.modifier.seal.as_deref().and_then(parse_seal);
    if let Some(bonus) = info
        .state
        .ability
        .get("perma_bonus")
        .and_then(serde_json::Value::as_i64)
    {
        card.bonus_chips = bonus as i32;
    }
    Some(card)
}

pub(super) fn hand_rank_from_name(name: &str) -> Option<HandRank> {
    // The live client can expose the localization placeholder when the real
    // hand name is not known yet. Treat it as unknown instead of warning on
    // every gamestate parse.
    if matches!(name, "[poker hand]" | "[Poker Hand]") {
        return None;
    }
    HandRank::iter().find(|rank| match rank {
        HandRank::HighCard => name == "High Card",
        HandRank::OnePair => name == "Pair",
        HandRank::TwoPair => name == "Two Pair",
        HandRank::ThreeOfAKind => name == "Three of a Kind",
        HandRank::Straight => name == "Straight",
        HandRank::Flush => name == "Flush",
        HandRank::FullHouse => name == "Full House",
        HandRank::FourOfAKind => name == "Four of a Kind",
        HandRank::StraightFlush => name == "Straight Flush",
        HandRank::RoyalFlush => name == "Royal Flush",
        HandRank::FiveOfAKind => name == "Five of a Kind",
        HandRank::FlushHouse => name == "Flush House",
        HandRank::FlushFive => name == "Flush Five",
    })
}

pub(super) fn parse_consumable(info: &CardInfo) -> Option<Consumable> {
    Consumable::from_id(&info.key).or_else(|| {
        warn!("unknown consumable key {}", info.key);
        None
    })
}

/// The client's effect text is the authoritative description of its ruleset.
/// Glass has been X2 in vanilla Balatro but some versions/modpacks use X1.5,
/// so read the multiplier from any Glass card we can see.
pub(super) fn detect_glass_mult(obs: &GameState) -> Option<f64> {
    let areas = [
        &obs.hand,
        &obs.cards,
        &obs.discard,
        &obs.jokers,
        &obs.consumables,
        &obs.shop,
        &obs.pack,
    ];

    for area in areas {
        for card in &area.cards {
            if card.modifier.enhancement.as_deref() != Some("GLASS") {
                continue;
            }
            let effect = card
                .value
                .effect
                .as_deref()
                .unwrap_or_default()
                .to_ascii_lowercase();
            if effect.contains("x1.5 mult") {
                return Some(1.5);
            }
            if effect.contains("x2 mult") {
                return Some(2.0);
            }
        }
    }

    None
}

fn parse_enhancement(raw: &str) -> Option<Enhancement> {
    match raw {
        "BONUS" => Some(Enhancement::Bonus),
        "MULT" => Some(Enhancement::Mult),
        "WILD" => Some(Enhancement::Wild),
        "GLASS" => Some(Enhancement::Glass),
        "STEEL" => Some(Enhancement::Steel),
        "STONE" => Some(Enhancement::Stone),
        "GOLD" => Some(Enhancement::Gold),
        "LUCKY" => Some(Enhancement::Lucky),
        "" => None,
        other => {
            warn!("unknown enhancement {other}");
            None
        }
    }
}

pub(super) fn parse_edition(raw: &str) -> Edition {
    match raw {
        "" | "BASE" => Edition::Base,
        "FOIL" => Edition::Foil,
        "HOLO" | "HOLOGRAPHIC" => Edition::Holographic,
        "POLY" | "POLYCHROME" => Edition::Polychrome,
        "NEGATIVE" => Edition::Negative,
        other => {
            warn!("unknown edition {other}");
            Edition::Base
        }
    }
}

fn parse_seal(raw: &str) -> Option<Seal> {
    match raw {
        "RED" => Some(Seal::Red),
        "BLUE" => Some(Seal::Blue),
        "GOLD" => Some(Seal::Gold),
        "PURPLE" => Some(Seal::Purple),
        "" => None,
        other => {
            warn!("unknown seal {other}");
            None
        }
    }
}

pub(super) fn planetarium(hands: &HashMap<String, HandInfo>) -> Planetarium {
    const HAND_NAMES: [&str; 12] = [
        "High Card",
        "Pair",
        "Two Pair",
        "Three of a Kind",
        "Straight",
        "Flush",
        "Full House",
        "Four of a Kind",
        "Straight Flush",
        "Five of a Kind",
        "Flush House",
        "Flush Five",
    ];

    if hands.is_empty() {
        return Planetarium::new();
    }
    if let Some(missing) = HAND_NAMES.iter().find(|name| !hands.contains_key(**name)) {
        warn!("client hands object is missing {missing}; using default hand levels");
        return Planetarium::new();
    }

    let level = |name: &str| {
        let hand = hands.get(name);
        json!({
            "level": hand.map(|h| h.level).unwrap_or(1),
            "chips": hand.map(|h| h.chips).unwrap_or(0.0),
            "mult": hand.map(|h| h.mult).unwrap_or(0.0),
            "plays": hand.map(|h| h.played).unwrap_or(0),
        })
    };

    let value = json!({
        "highcard": level("High Card"),
        "onepair": level("Pair"),
        "twopair": level("Two Pair"),
        "threeofkind": level("Three of a Kind"),
        "straight": level("Straight"),
        "flush": level("Flush"),
        "fullhouse": level("Full House"),
        "fourofkind": level("Four of a Kind"),
        "straightflush": level("Straight Flush"),
        "fiveofkind": level("Five of a Kind"),
        "flushhouse": level("Flush House"),
        "flushfive": level("Flush Five"),
    });

    match serde_json::from_value(value) {
        Ok(planetarium) => planetarium,
        Err(error) => {
            warn!("failed to build planetarium from client hands: {error}");
            Planetarium::new()
        }
    }
}

pub(super) fn played_this_round(hands: &HashMap<String, HandInfo>) -> HashSet<HandRank> {
    hands
        .iter()
        .filter(|(_, info)| info.played_this_round > 0)
        .filter_map(|(name, _)| hand_rank(name))
        .collect()
}

/// Old clients do not expose The Mouth's `only_hand`. When one hand type was
/// played strictly more often than every other type this round, it is almost
/// certainly the locked-in type (subsequent legal repeats add to its count,
/// while disallowed types still increment their own). Ambiguous counts return
/// `None` rather than guessing.
pub(super) fn most_played_this_round(hands: &HashMap<String, HandInfo>) -> Option<HandRank> {
    let mut best: Option<(HandRank, usize)> = None;
    let mut tied = false;
    for (name, info) in hands {
        if info.played_this_round == 0 {
            continue;
        }
        let Some(rank) = hand_rank(name) else {
            continue;
        };
        match best {
            None => best = Some((rank, info.played_this_round)),
            Some((best_rank, best_count)) => {
                if info.played_this_round > best_count {
                    best = Some((rank, info.played_this_round));
                    tied = false;
                } else if info.played_this_round == best_count && rank != best_rank {
                    tied = true;
                }
            }
        }
    }
    if tied {
        None
    } else {
        best.map(|(rank, _)| rank)
    }
}

pub(super) fn hand_rank(name: &str) -> Option<HandRank> {
    Some(match name {
        "High Card" => HandRank::HighCard,
        "Pair" => HandRank::OnePair,
        "Two Pair" => HandRank::TwoPair,
        "Three of a Kind" => HandRank::ThreeOfAKind,
        "Straight" => HandRank::Straight,
        "Flush" => HandRank::Flush,
        "Full House" => HandRank::FullHouse,
        "Four of a Kind" => HandRank::FourOfAKind,
        "Straight Flush" => HandRank::StraightFlush,
        "Royal Flush" => HandRank::RoyalFlush,
        "Five of a Kind" => HandRank::FiveOfAKind,
        "Flush House" => HandRank::FlushHouse,
        "Flush Five" => HandRank::FlushFive,
        other => {
            warn!("unknown hand name {other}");
            return None;
        }
    })
}
