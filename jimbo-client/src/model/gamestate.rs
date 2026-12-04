//! Gamestate schema types and client blind/stage/tag mapping.

use std::collections::HashMap;
use std::hash::Hash;

use balatro_rs::{
    ante::Ante,
    stage::{Blind, End, Stage},
    tag::{Tag, TagInstance},
};
use balatro_types::{BossBlind, DeckVariant, Stake};
use log::warn;
use serde::{Deserialize, Deserializer};
use strum::IntoEnumIterator;

use super::cards::hand_rank;
use super::packs::BoosterInfo;

/// The Lua JSON encoder sends some integer-valued fields as JSON floats
/// (especially high-ante scores, which exceed the encoder's integer
/// preference). Parse either an integer or an integral/truncatable float.
mod number {
    use serde::de::{self, Visitor};
    use std::fmt;

    /// Scores stay in `f64` end to end so endless scaling is not truncated.
    ///
    /// Accepted: JSON integers, JSON floats, and numeric strings. A numeric
    /// string above the finite `f64` range (e.g. `"1e400"`) becomes
    /// [`f64::INFINITY`], matching the fork's ante-38 boundary (ante 38
    /// ≈ 4.5e288 is the last finite base; ante 39 and beyond are infinite).
    /// Negatives clamp to 0, and NaN (only reachable through strings like
    /// `"NaN"`) is rejected.
    struct F64Visitor;

    impl Visitor<'_> for F64Visitor {
        type Value = f64;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a non-negative score as a JSON number or numeric string")
        }

        fn visit_u64<E: de::Error>(self, value: u64) -> Result<f64, E> {
            Ok(value as f64)
        }

        fn visit_i64<E: de::Error>(self, value: i64) -> Result<f64, E> {
            Ok((value as f64).max(0.0))
        }

        fn visit_f64<E: de::Error>(self, value: f64) -> Result<f64, E> {
            if value.is_nan() {
                return Err(E::custom("score is NaN"));
            }
            Ok(value.max(0.0))
        }

        fn visit_str<E: de::Error>(self, value: &str) -> Result<f64, E> {
            let parsed = value
                .parse::<f64>()
                .map_err(|_| E::custom("score is not a number"))?;
            self.visit_f64(parsed)
        }
    }

    pub fn f64<'de, D>(deserializer: D) -> Result<f64, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(F64Visitor)
    }

    struct I64Visitor;

    impl Visitor<'_> for I64Visitor {
        type Value = i64;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an integer or integral float")
        }

        fn visit_u64<E: de::Error>(self, value: u64) -> Result<i64, E> {
            i64::try_from(value).map_err(|_| E::custom("value does not fit in i64"))
        }

        fn visit_i64<E: de::Error>(self, value: i64) -> Result<i64, E> {
            Ok(value)
        }

        fn visit_f64<E: de::Error>(self, value: f64) -> Result<i64, E> {
            if !value.is_finite() {
                return Err(E::custom("value is not finite"));
            }
            Ok(value as i64)
        }

        fn visit_str<E: de::Error>(self, value: &str) -> Result<i64, E> {
            let parsed = value
                .parse::<f64>()
                .map_err(|_| E::custom("value is not a number"))?;
            self.visit_f64(parsed)
        }
    }

    pub fn i64<'de, D>(deserializer: D) -> Result<i64, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(I64Visitor)
    }
}

/// The mod's Lua JSON encoder emits `[]` for an empty table, even when the
/// field is conceptually a map. Accept either a JSON object or an empty array.
fn map_or_empty<'de, D, K, V>(deserializer: D) -> std::result::Result<HashMap<K, V>, D::Error>
where
    D: Deserializer<'de>,
    K: Deserialize<'de> + Eq + Hash,
    V: Deserialize<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum MapOrSeq<K: Eq + Hash, V> {
        Map(HashMap<K, V>),
        Seq(Vec<serde_json::Value>),
    }

    match MapOrSeq::deserialize(deserializer)? {
        MapOrSeq::Map(map) => Ok(map),
        MapOrSeq::Seq(items) if items.is_empty() => Ok(HashMap::new()),
        MapOrSeq::Seq(_) => Err(<D::Error as serde::de::Error>::custom(
            "expected a JSON object (or an empty array for an empty map)",
        )),
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ActiveBlind {
    pub key: Option<String>,
    pub name: String,
    #[serde(deserialize_with = "number::f64")]
    pub chips: f64,
    #[serde(deserialize_with = "number::f64")]
    pub mult: f64,
    #[serde(default)]
    pub effect: serde_json::Value,
    /// The Mouth's locked-in hand type, when the client exposes it.
    #[serde(default)]
    pub only_hand: Option<String>,
    /// The Eye's already-played hand types, when the client exposes them.
    #[serde(default)]
    pub hands: Option<HashMap<String, bool>>,
    /// Generic client disable flag for the active blind (Luchador sale,
    /// Verdant Leaf Joker sale, or a modded boss).
    #[serde(default)]
    pub disabled: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct GameState {
    pub state: String,
    pub round_num: usize,
    pub ante_num: usize,
    #[serde(default)]
    pub skips: usize,
    /// The client's `G.GAME.blind_on_deck` at BLIND_SELECT (`Small`, `Big`,
    /// `Boss`). Optional so older payloads keep parsing.
    #[serde(default)]
    pub blind_on_deck: Option<String>,
    /// Run-level unused-discard total (`G.GAME.unused_discards`), used by the
    /// Garbage tag. Optional so older payloads keep parsing.
    #[serde(default)]
    pub unused_discards: Option<usize>,
    /// Run-level consumable usage totals (`G.GAME.consumeable_usage_total`),
    /// e.g. `tarot` for Fortune Teller. Optional for older payloads.
    #[serde(default)]
    pub consumeable_usage_total: HashMap<String, usize>,
    #[serde(deserialize_with = "number::i64")]
    pub money: i64,
    pub deck: Option<String>,
    pub stake: Option<String>,
    pub seed: Option<String>,
    pub won: bool,
    #[serde(default, deserialize_with = "map_or_empty")]
    pub used_vouchers: HashMap<String, String>,
    #[serde(default, deserialize_with = "map_or_empty")]
    pub hands: HashMap<String, HandInfo>,
    pub round: RoundInfo,
    pub blinds: Blinds,
    #[serde(default)]
    pub active_blind: Option<ActiveBlind>,
    #[serde(default)]
    pub tags: Vec<TagInfo>,
    pub jokers: Area,
    pub consumables: Area,
    pub hand: Area,
    pub cards: Area,
    pub discard: Area,
    pub shop: Area,
    pub vouchers: Area,
    pub packs: Area,
    pub pack: Area,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Area {
    pub count: usize,
    pub limit: usize,
    pub highlighted_limit: usize,
    pub cards: Vec<CardInfo>,
    /// Picks remaining in an open booster (`G.GAME.pack_choices`). Mega packs
    /// start at 2 and decrement after each pick. Absent when the client does
    /// not expose the counter or no pack is open.
    pub pack_choices: Option<usize>,
    /// Card count of an open booster (`G.GAME.pack_size`).
    pub pack_size: Option<usize>,
    /// Metadata for the booster that was opened, when the client can report
    /// it (the game itself drops the booster card on open).
    pub booster: Option<BoosterInfo>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CardInfo {
    pub id: usize,
    pub key: String,
    pub set: String,
    pub label: String,
    pub value: CardValue,
    pub modifier: Modifier,
    pub state: CardState,
    pub cost: CardCost,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CardValue {
    pub suit: Option<String>,
    pub rank: Option<String>,
    pub effect: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Modifier {
    pub seal: Option<String>,
    pub edition: Option<String>,
    pub enhancement: Option<String>,
    pub eternal: Option<bool>,
    pub perishable: Option<usize>,
    pub rental: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CardState {
    pub debuff: bool,
    pub hidden: bool,
    pub highlight: bool,
    /// Sanitized `card.ability` scalar fields (joker counters, permanent card
    /// buffs, etc.).
    pub ability: serde_json::Value,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CardCost {
    pub sell: i64,
    pub buy: i64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RoundInfo {
    pub hands_left: usize,
    pub hands_played: usize,
    pub discards_left: usize,
    pub discards_used: usize,
    pub reroll_cost: usize,
    #[serde(deserialize_with = "number::f64")]
    pub chips: f64,
    /// The client's most-played poker hand for The Ox, when exposed.
    #[serde(default)]
    pub most_played_poker_hand: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct HandInfo {
    pub order: usize,
    pub level: usize,
    #[serde(deserialize_with = "number::f64")]
    pub chips: f64,
    #[serde(deserialize_with = "number::f64")]
    pub mult: f64,
    pub played: usize,
    pub played_this_round: usize,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Blinds {
    pub small: BlindInfo,
    pub big: BlindInfo,
    pub boss: BlindInfo,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct BlindInfo {
    #[serde(rename = "type")]
    pub blind_type: String,
    pub status: String,
    pub name: String,
    pub key: Option<String>,
    pub effect: String,
    #[serde(deserialize_with = "number::f64")]
    pub score: f64,
    pub tag_key: Option<String>,
    pub tag_name: String,
    pub tag_effect: String,
}

/// A tag banked in `G.GAME.tags`. `ability` keeps scalar per-instance data;
/// Orbital tags put the chosen poker hand in `ability.orbital_hand`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct TagInfo {
    pub key: Option<String>,
    pub name: String,
    pub effect: String,
    pub ability: serde_json::Value,
}

pub(super) fn current_blind(blinds: &Blinds) -> Option<Blind> {
    if blinds.small.status == "CURRENT" {
        Some(Blind::Small)
    } else if blinds.big.status == "CURRENT" {
        Some(Blind::Big)
    } else if blinds.boss.status == "CURRENT" {
        Some(Blind::Boss)
    } else {
        None
    }
}

/// The blind whose pane is selectable at BLIND_SELECT. This is the fallback
/// for older payloads that do not expose `G.GAME.blind_on_deck`.
pub(super) fn select_blind(blinds: &Blinds) -> Option<Blind> {
    if blinds.small.status == "SELECT" {
        Some(Blind::Small)
    } else if blinds.big.status == "SELECT" {
        Some(Blind::Big)
    } else if blinds.boss.status == "SELECT" {
        Some(Blind::Boss)
    } else {
        None
    }
}

/// Parse `G.GAME.blind_on_deck` (`Small`, `Big`, `Boss`).
pub(super) fn blind_from_client(name: &str) -> Option<Blind> {
    match name.to_ascii_lowercase().as_str() {
        "small" => Some(Blind::Small),
        "big" => Some(Blind::Big),
        "boss" => Some(Blind::Boss),
        _ => None,
    }
}

/// Normalize a client label for tolerant matching: case-insensitive and
/// ignoring spaces, underscores, and hyphens, so `Red Deck`, `red_deck`, and
/// `b_red` all collapse to a compact key.
fn normalize_label(value: &str) -> String {
    value
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Resolve the selected deck from the client's `G.GAME.selected_back`.
///
/// Accepts the client enum (`RED`), the canonical/localized name (`Red Deck`,
/// `Red`), the save-file id (`b_red`), and a 1-based ordinal (`1`..=`15`).
/// Missing or unknown values fall back to the simulator baseline, Red Deck.
pub(super) fn deck_variant_from_client(value: Option<&str>) -> DeckVariant {
    let Some(raw) = value.map(str::trim).filter(|value| !value.is_empty()) else {
        return DeckVariant::default();
    };
    if let Some(deck) = DeckVariant::from_id(&raw.to_ascii_lowercase()) {
        return deck;
    }
    let label = normalize_label(raw);
    if let Some(deck) = DeckVariant::iter().find(|deck| {
        let name = deck.name();
        let short = name.strip_suffix(" Deck").unwrap_or(name);
        normalize_label(name) == label
            || normalize_label(short) == label
            || normalize_label(deck.id()) == label
    }) {
        return deck;
    }
    if let Some(deck) = raw
        .parse::<usize>()
        .ok()
        .and_then(|ordinal| ordinal.checked_sub(1))
        .and_then(|index| DeckVariant::iter().nth(index))
    {
        return deck;
    }
    warn!("unknown deck {raw}; defaulting to Red Deck");
    DeckVariant::default()
}

/// Resolve the selected stake from the client's `G.GAME.stake`.
///
/// Accepts the client enum (`WHITE`), the canonical name (`White Stake`,
/// `White`), and the save-file integer (`1`..=`8`). Missing or unknown values
/// fall back to the simulator baseline, White Stake.
pub(super) fn stake_from_client(value: Option<&str>) -> Stake {
    let Some(raw) = value.map(str::trim).filter(|value| !value.is_empty()) else {
        return Stake::default();
    };
    if let Ok(id) = raw.parse::<u8>()
        && let Some(stake) = Stake::from_id(id)
    {
        return stake;
    }
    let label = normalize_label(raw);
    if let Some(stake) = Stake::iter().find(|stake| {
        let name = stake.name();
        let short = name.strip_suffix(" Stake").unwrap_or(name);
        normalize_label(name) == label || normalize_label(short) == label
    }) {
        return stake;
    }
    warn!("unknown stake {raw}; defaulting to White Stake");
    Stake::default()
}

pub(super) fn current_target(blinds: &Blinds) -> Option<f64> {
    let all = [&blinds.small, &blinds.big, &blinds.boss];
    all.iter()
        .find(|blind| blind.status == "CURRENT")
        .or_else(|| all.iter().find(|blind| blind.status == "SELECT"))
        .map(|blind| blind.score)
}

pub(super) fn stage_for(state: &str, blind: Option<Blind>, won: bool) -> Stage {
    match state {
        "MENU" | "BLIND_SELECT" => Stage::PreBlind(),
        "SELECTING_HAND" => blind.map(Stage::Blind).unwrap_or(Stage::PreBlind()),
        "ROUND_EVAL" => Stage::PostBlind(),
        "SHOP" => Stage::Shop(),
        "SMODS_BOOSTER_OPENED" => Stage::PackOpen(),
        "GAME_OVER" => Stage::End(if won { End::Win } else { End::Lose }),
        other => {
            warn!("unhandled game state {other}; treating as blind");
            blind.map(Stage::Blind).unwrap_or(Stage::PreBlind())
        }
    }
}

pub(super) fn ante(value: usize) -> Ante {
    Ante::new(u32::try_from(value).unwrap_or(u32::MAX))
}

pub(super) fn boss_from_key(key: &Option<String>) -> Option<BossBlind> {
    key.as_deref().and_then(BossBlind::from_id)
}

pub(super) fn boss_from_name(name: &str) -> Option<BossBlind> {
    if name.is_empty() || name == "Boss Blind" {
        return None;
    }
    BossBlind::iter().find(|boss| boss.name() == name)
}

/// Resolve a client tag by its save id, falling back to the localized name
/// for older payloads that only exposed `tag_name`.
pub(super) fn tag_from_client(key: Option<&str>, name: &str) -> Option<Tag> {
    key.and_then(Tag::from_id).or_else(|| tag_from_name(name))
}

fn tag_from_name(name: &str) -> Option<Tag> {
    Some(match name {
        "Uncommon Tag" => Tag::Uncommon,
        "Rare Tag" => Tag::Rare,
        "Negative Tag" => Tag::Negative,
        "Foil Tag" => Tag::Foil,
        "Holographic Tag" => Tag::Holographic,
        "Polychrome Tag" => Tag::Polychrome,
        "Investment Tag" => Tag::Investment,
        "Voucher Tag" => Tag::Voucher,
        "Boss Tag" => Tag::Boss,
        "Standard Tag" => Tag::Standard,
        "Charm Tag" => Tag::Charm,
        "Meteor Tag" => Tag::Meteor,
        "Buffoon Tag" => Tag::Buffoon,
        "Handy Tag" => Tag::Handy,
        "Garbage Tag" => Tag::Garbage,
        "Ethereal Tag" => Tag::Ethereal,
        "Coupon Tag" => Tag::Coupon,
        "Double Tag" => Tag::Double,
        "Juggle Tag" => Tag::Juggle,
        "D6 Tag" => Tag::D6,
        "Top-up Tag" => Tag::TopUp,
        "Speed Tag" => Tag::Speed,
        // Older clients used "Skip Tag" for the same tag key.
        "Skip Tag" => Tag::Speed,
        "Orbital Tag" => Tag::Orbital,
        "Economy Tag" => Tag::Economy,
        "" => return None,
        other => {
            warn!("unknown tag name {other}");
            return None;
        }
    })
}

pub(super) fn tag_instance(info: &TagInfo) -> Option<TagInstance> {
    let tag = tag_from_client(info.key.as_deref(), &info.name)?;
    let orbital_hand = info
        .ability
        .get("orbital_hand")
        .and_then(serde_json::Value::as_str)
        .and_then(hand_rank)
        .map(|rank| rank.scoring_rank());
    Some(TagInstance { tag, orbital_hand })
}
