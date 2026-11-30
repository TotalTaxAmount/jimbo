//! Typed subset of the BalatroBot gamestate, plus conversion into the
//! balatro-rs `Game` used for simulation and scoring.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::hash::Hash;

use balatro_rs::{
    ante::Ante,
    available::Available,
    card::{Card, Edition, Enhancement, Seal, Suit, Value},
    config::Config,
    consumable::Consumable,
    deck::Deck,
    game::Game,
    joker::{JokerEffects, Jokers, Stickers},
    pack::{OpenPackState, Pack, PackCategory, PackContent, PackSize},
    planet::Planetarium,
    rank::HandRank,
    shop::{CardOffer, ConsumableOffer, JokerOffer, PackOffer, VoucherOffer},
    stage::{Blind, End, Stage},
    tag::{Tag, TagInstance},
    voucher::{Voucher, Vouchers},
};
use balatro_types::BossBlind;
use balatro_types::joker::{JokerState, SelectorValue};
use log::{debug, warn};
use serde::{Deserialize, Deserializer};
use serde_json::json;
use strum::IntoEnumIterator;

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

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

/// The booster pack currently open, as recorded when the client opened it.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct BoosterInfo {
    /// Save id, e.g. `p_arcana_mega_1`.
    pub key: Option<String>,
    /// Display name, e.g. `Mega Arcana Pack`.
    pub name: Option<String>,
    /// Number of cards in the pack (`ability.extra`).
    pub size: Option<usize>,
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

/// Parse a raw gamestate response into a simulator `Game`.
pub fn parse_gamestate(raw: serde_json::Value) -> Result<Game> {
    let observation: GameState = serde_json::from_value(raw)?;
    Ok(build_game(observation))
}

fn build_game(obs: GameState) -> Game {
    let is_green = obs.deck.as_deref() == Some("GREEN");

    let mut config = Config::new();
    config.seed_str = obs.seed.clone();
    config.ante_start = obs.ante_num.max(1);
    // Endless runs continue past ante 8; let the simulator advance too.
    config.ante_end = if obs.ante_num > 8 {
        u32::MAX as usize
    } else {
        8
    };
    config.round_start = obs.round_num;
    config.plays = (obs.round.hands_left + obs.round.hands_played).max(1);
    config.discards = obs.round.discards_left + obs.round.discards_used;
    config.available = obs.hand.limit.max(8);
    config.selected_max = obs.hand.highlighted_limit.max(5);
    config.joker_slots = obs.jokers.limit.max(5);
    config.consumable_slots = obs.consumables.limit.max(2);
    config.money_start = obs.money.max(0) as usize;
    config.money_per_hand = if is_green { 2 } else { 1 };
    config.interest_rate = if is_green { 0.0 } else { 0.2 };
    config.interest_max = 5;

    let mut game = Game::new(config);

    let active = obs.active_blind.as_ref();
    let blind = current_blind(&obs.blinds).or_else(|| {
        active.and_then(|blind| match blind.key.as_deref() {
            Some("bl_small") => Some(Blind::Small),
            Some("bl_big") => Some(Blind::Big),
            Some(_) => Some(Blind::Boss),
            None => None,
        })
    });
    let boss = active
        .and_then(|blind| blind.key.as_deref())
        .and_then(BossBlind::from_id)
        .or_else(|| boss_from_key(&obs.blinds.boss.key))
        .or_else(|| active.and_then(|blind| boss_from_name(&blind.name)))
        .or_else(|| boss_from_name(&obs.blinds.boss.name));

    game.money = obs.money.max(0) as usize;
    game.debt = (-obs.money).max(0) as usize;
    game.skips = obs.skips;
    game.round = obs.round_num;
    // Banked tags and the per-ante Small/Big blind tags. The client is
    // authoritative when it exposes a key/name; older payloads leave the
    // simulator's freshly drawn tags in place.
    if let Some(tag) = tag_from_client(
        obs.blinds.small.tag_key.as_deref(),
        &obs.blinds.small.tag_name,
    ) {
        game.small_blind_tag = tag;
    }
    if let Some(tag) = tag_from_client(obs.blinds.big.tag_key.as_deref(), &obs.blinds.big.tag_name)
    {
        game.big_blind_tag = tag;
    }
    game.tags = obs.tags.iter().filter_map(tag_instance).collect();
    game.score = obs.round.chips;
    game.plays = obs.round.hands_left;
    game.discards_remaining = obs.round.discards_left;
    game.hands_played_this_round = obs.round.hands_played;
    game.reroll_cost = obs.round.reroll_cost;
    game.ante_current = ante(obs.ante_num);
    game.blind = blind;
    game.unused_discards = obs.unused_discards.unwrap_or(0);
    game.unused_discards_observed = obs.unused_discards.is_some();
    // Run-level hands played feed the Handy tag. The per-hand `played`
    // counters are the only import source; their sum is the run total.
    game.total_hands_played = obs.hands.values().map(|hand| hand.played).sum();
    game.stage = stage_for(&obs.state, blind, obs.won);
    // The client exposes the on-deck blind directly; older payloads can be
    // recovered from the blind panes' SELECT status. It is only meaningful at
    // BLIND_SELECT, and the simulator derives it from `blind` everywhere else.
    game.blind_on_deck = if matches!(game.stage, Stage::PreBlind()) {
        obs.blind_on_deck
            .as_deref()
            .and_then(blind_from_client)
            .or_else(|| select_blind(&obs.blinds))
    } else {
        None
    };
    game.required_score_override = active
        .map(|blind| blind.chips)
        .filter(|chips| *chips > 0.0)
        .or_else(|| current_target(&obs.blinds));
    game.current_boss = boss;

    // The Ox's target and the generic client boss-disable flag. Both are
    // optional in the payload so older clients keep parsing.
    game.boss_start_most_played_hand = obs
        .round
        .most_played_poker_hand
        .as_deref()
        .and_then(hand_rank_from_name)
        .map(|rank| rank.scoring_rank());
    if active.is_some_and(|blind| blind.disabled) {
        game.set_boss_disabled_by_sale(true);
    }

    // The Mouth locks the round to its first played hand type. Prefer the
    // client's `only_hand`; fall back to inference only when unambiguous.
    let mouth_only_hand = active
        .and_then(|blind| blind.only_hand.as_deref())
        .and_then(hand_rank_from_name)
        .map(|rank| rank.scoring_rank())
        .or_else(|| {
            if boss != Some(BossBlind::Mouth) || obs.round.hands_played == 0 {
                return None;
            }
            let played = played_this_round(&obs.hands);
            if played.len() == 1 {
                played.iter().next().copied().map(|rank| rank.scoring_rank())
            } else if let Some(rank) = most_played_this_round(&obs.hands) {
                debug!(
                    "The Mouth: client does not expose only_hand; inferring {:?} from played_this_round counts",
                    rank
                );
                Some(rank.scoring_rank())
            } else {
                warn!(
                    "The Mouth: client does not expose only_hand and {} hand types were played this round without a clear majority; the restriction cannot be inferred",
                    played.len()
                );
                None
            }
        });
    if boss == Some(BossBlind::Mouth) {
        game.mouth_only_hand = mouth_only_hand;
    }

    game.jokers = obs.jokers.cards.iter().filter_map(parse_joker).collect();
    game.config.joker_slots = obs.jokers.limit.max(game.jokers.len()).max(5);
    // The client is authoritative on disabled Jokers (Crimson Heart's chosen
    // Joker, modded bosses). `parse_joker` uses `info.id + 1` as the engine
    // instance id; keep that convention here. Set this before the effect
    // registry and the base hand/play/discard derivation so boss-aware jokers
    // and passive deltas see the disabled set.
    let debuffed_jokers: HashSet<usize> = obs
        .jokers
        .cards
        .iter()
        .filter(|joker| joker.state.debuff)
        .map(|joker| joker.id + 1)
        .collect();
    game.set_debuffed_jokers(debuffed_jokers);
    // Face-down Jokers (Amber Acorn and modded bosses). `parse_joker` uses
    // `info.id + 1` as the engine instance id; keep that convention here.
    let hidden_jokers: HashSet<usize> = obs
        .jokers
        .cards
        .iter()
        .filter(|joker| joker.state.hidden)
        .map(|joker| joker.id + 1)
        .collect();
    game.set_hidden_jokers(hidden_jokers);
    // Global (game-level) counters that `balatro-rs` keeps outside
    // `JokerState`. They must be seeded before the effect registry is built so
    // imported state scores correctly.
    seed_global_joker_counters(&mut game, &obs);
    game.effect_registry
        .register_jokers(game.jokers.clone(), &game.clone());

    game.consumables = obs
        .consumables
        .cards
        .iter()
        .filter_map(parse_consumable)
        .collect();
    game.config.consumable_slots = obs.consumables.limit.max(2);

    game.vouchers = parse_vouchers(&obs.used_vouchers);
    import_shop(&mut game, &obs);
    // `Game::interest_max()` already adds the voucher bonus on top of the
    // config base, so keep the base at 5 here.
    game.config.interest_max = 5;

    // `Game::{hand_size, plays_per_round, discards_per_round}` add joker and
    // voucher modifiers. The client reports effective totals, so derive the
    // base values by subtracting the known modifiers.
    let manacle =
        if game.blind == Some(Blind::Boss) && game.current_boss == Some(BossBlind::Manacle) {
            1
        } else {
            0
        };
    let hand_base = (obs.hand.limit as isize + manacle)
        - game.vouchers.hand_size_bonus() as isize
        - game.joker_hand_delta();
    game.config.available = hand_base.max(0) as usize;
    let plays_observed = (obs.round.hands_left + obs.round.hands_played) as isize;
    let plays_base = plays_observed - game.vouchers.hands_delta() - game.joker_play_delta();
    game.config.plays = plays_base.max(1) as usize;
    let discards_observed = (obs.round.discards_left + obs.round.discards_used) as isize;
    let discards_base =
        discards_observed - game.vouchers.discards_delta() - game.joker_discard_delta();
    game.config.discards = discards_base.max(0) as usize;
    game.free_rerolls = if game
        .jokers
        .iter()
        .any(|joker| matches!(joker, Jokers::ChaosTheClown(_)))
        && obs.round.reroll_cost <= game.base_reroll_cost()
    {
        1
    } else {
        0
    };

    game.planetarium = planetarium(&obs.hands);
    game.planets_used = balatro_rs::planet::Planets::iter()
        .filter(|planet| game.planetarium.level(planet.hand_rank()).level > 1)
        .collect();
    game.planets_used = balatro_rs::planet::Planets::iter()
        .filter(|planet| game.planetarium.level(planet.hand_rank()).level > 1)
        .collect();
    game.set_hand_ranks_played_this_round(played_this_round(&obs.hands));
    // The Eye's own `hands` set is authoritative (a boss reroll can make it
    // differ from the global played-this-round counters), while Card Sharp /
    // Obelisk still use the global counters.
    if boss == Some(BossBlind::Eye)
        && let Some(hands) = active.and_then(|blind| blind.hands.as_ref())
    {
        let ranks: HashSet<HandRank> = hands
            .iter()
            .filter(|(_, played)| **played)
            .filter_map(|(name, _)| hand_rank(name))
            .map(|rank| rank.scoring_rank())
            .collect();
        game.set_eye_hands(Some(ranks));
    }

    let hand: Vec<(Card, bool)> = obs
        .hand
        .cards
        .iter()
        .filter_map(|card| parse_playing_card(card).map(|parsed| (parsed, card.state.highlight)))
        .collect();
    game.available = Available::from_cards(hand);

    // Cerulean Bell marks one card `ability.forced_selection`; the client keeps
    // it highlighted even when a play/discard asks to clear the selection.
    if let Some(forced) = obs.hand.cards.iter().find(|card| {
        card.state
            .ability
            .get("forced_selection")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    }) {
        game.set_forced_card_id(forced.id);
    }

    // Balatro stores the draw pile bottom-first: the last card in
    // `G.deck.cards` is drawn next (`CardArea:draw_card_from` removes the
    // tail). `Deck` draws from the front, so reverse the reported order.
    let mut deck_cards: Vec<Card> = obs
        .cards
        .cards
        .iter()
        .filter_map(parse_playing_card)
        .collect();
    deck_cards.reverse();
    game.deck = Deck::from_cards(deck_cards);

    game.discarded = obs
        .discard
        .cards
        .iter()
        .filter_map(parse_playing_card)
        .collect();

    // Face-down cards in the hand, draw pile, or discard pile. The client
    // exposes the true identity anyway; the planner masks hidden hand values.
    let hidden_cards: HashSet<usize> = obs
        .hand
        .cards
        .iter()
        .chain(obs.cards.cards.iter())
        .chain(obs.discard.cards.iter())
        .filter(|card| card.state.hidden)
        .map(|card| card.id)
        .collect();
    game.set_hidden_cards(hidden_cards);

    // The client exposes the final per-card debuff state. This is the only
    // way to model bosses whose debuff depends on history (The Pillar) or on
    // modded rules.
    let debuffed_cards: HashSet<usize> = obs
        .hand
        .cards
        .iter()
        .chain(obs.cards.cards.iter())
        .chain(obs.discard.cards.iter())
        .filter(|card| card.state.debuff)
        .map(|card| card.id)
        .collect();
    // A disabled boss applies no debuffs. The client can still report stale
    // flags for a moment after a Verdant Leaf sale, so trust the disable.
    if game.boss_disabled_by_sale() {
        game.set_debuffed_cards(HashSet::new());
    } else {
        game.set_debuffed_cards(debuffed_cards);
    }

    if let Some(max_id) = obs
        .hand
        .cards
        .iter()
        .chain(obs.cards.cards.iter())
        .chain(obs.discard.cards.iter())
        .map(|card| card.id)
        .max()
    {
        balatro_rs::card::ensure_id_counter_past(max_id);
    }

    // Vanilla Balatro never reshuffles the discard pile. The draw pile
    // (`cards`) is exact, so it is the only pile needed for draw/search
    // simulation. The discard pile only matters for full-deck or
    // discard-scaling jokers, which are modeled separately when available.

    if let Some(glass_mult) = detect_glass_mult(&obs) {
        game.glass_x_mult = glass_mult;
        if (glass_mult - 2.0).abs() > f64::EPSILON {
            warn!("client reports Glass as X{glass_mult} Mult; applying the client value");
        }
    }

    debug!(
        "parsed state={} blind={:?} target={:?} hand={} deck={} jokers={}",
        obs.state,
        blind,
        game.required_score_override,
        game.available.cards().len(),
        game.deck.cards().len(),
        game.jokers.len()
    );

    game
}

fn current_blind(blinds: &Blinds) -> Option<Blind> {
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
fn select_blind(blinds: &Blinds) -> Option<Blind> {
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
fn blind_from_client(name: &str) -> Option<Blind> {
    match name.to_ascii_lowercase().as_str() {
        "small" => Some(Blind::Small),
        "big" => Some(Blind::Big),
        "boss" => Some(Blind::Boss),
        _ => None,
    }
}

fn current_target(blinds: &Blinds) -> Option<f64> {
    let all = [&blinds.small, &blinds.big, &blinds.boss];
    all.iter()
        .find(|blind| blind.status == "CURRENT")
        .or_else(|| all.iter().find(|blind| blind.status == "SELECT"))
        .map(|blind| blind.score)
}

fn stage_for(state: &str, blind: Option<Blind>, won: bool) -> Stage {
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

fn ante(value: usize) -> Ante {
    Ante::new(u32::try_from(value).unwrap_or(u32::MAX))
}

fn boss_from_key(key: &Option<String>) -> Option<BossBlind> {
    key.as_deref().and_then(BossBlind::from_id)
}

fn boss_from_name(name: &str) -> Option<BossBlind> {
    if name.is_empty() || name == "Boss Blind" {
        return None;
    }
    BossBlind::iter().find(|boss| boss.name() == name)
}

fn parse_playing_card(info: &CardInfo) -> Option<Card> {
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

/// Reads a scalar from either a nested path (`["extra", "chips"]`) or the
/// first matching top-level alternative (`["x_mult", "Xmult"]`).
fn ability_number(ability: &serde_json::Value, path: &[&str]) -> Option<f32> {
    let mut value = ability;
    let mut nested = true;
    for key in path {
        match value.get(*key) {
            Some(next) => value = next,
            None => {
                nested = false;
                break;
            }
        }
    }
    if nested && let Some(number) = value.as_f64() {
        return Some(number as f32);
    }
    if path.len() > 1 {
        for key in path {
            if let Some(number) = ability.get(*key).and_then(serde_json::Value::as_f64) {
                return Some(number as f32);
            }
        }
    }
    None
}

/// Recovers a step count from a live accumulated value, e.g. Ride the Bus
/// `mult` (base 0, step 1) or Obelisk `x_mult` (base 1, step 0.2). The client
/// only exposes the resulting number, so invert the accumulation.
fn derived_steps(value: f32, base: f32, step: f32) -> usize {
    if !value.is_finite() || !step.is_finite() || step <= 0.0 {
        return 0;
    }
    (((value - base) / step).round().max(0.0)) as usize
}

/// Total cards discarded for a Yorick at `levels` completed cycles with
/// `remaining` cards left on the current countdown. The in-progress part
/// matters because future discards must complete the cycle.
fn yorick_discard_total(levels: usize, cycle: usize, remaining: usize) -> usize {
    levels * cycle + cycle.saturating_sub(remaining)
}

/// Seeds the simulator's game-level joker counters from the client's live
/// ability values. `balatro-rs` keeps these outside `JokerState` because they
/// are shared run/round state, while the client exposes only the resulting
/// numbers (not the counters), so they must be inverted back out.
fn seed_global_joker_counters(game: &mut Game, obs: &GameState) {
    for joker in &obs.jokers.cards {
        let ability = &joker.state.ability;
        match joker.key.as_str() {
            // Ride the Bus: `mult` grows +1 per consecutive non-face hand.
            "j_ride_the_bus" => {
                if let Some(mult) = ability_number(ability, &["mult"]) {
                    let step = ability_number(ability, &["extra"]).unwrap_or(1.0);
                    game.set_consecutive_hands_without_face_card(derived_steps(mult, 0.0, step));
                }
            }
            // Obelisk: `x_mult` grows +0.2 per hand not matching the most
            // played type.
            "j_obelisk" => {
                if let Some(x_mult) = ability_number(ability, &["x_mult", "Xmult"]) {
                    let step = ability_number(ability, &["extra"]).unwrap_or(0.2);
                    game.set_consecutive_hands_not_most_played_type(derived_steps(
                        x_mult, 1.0, step,
                    ));
                }
            }
            // Yorick: `x_mult` grows +1 every 23 cards discarded, and
            // `yorick_discards` is the remaining countdown (1..=23).
            "j_yorick" => {
                let cycle = ability_number(ability, &["extra", "discards"]).unwrap_or(23.0);
                let step = ability_number(ability, &["extra", "xmult"]).unwrap_or(1.0);
                let levels = ability_number(ability, &["x_mult", "Xmult"])
                    .map(|x_mult| derived_steps(x_mult, 1.0, step))
                    .unwrap_or(0);
                let cycle_count = cycle.max(1.0) as usize;
                let remaining = ability_number(ability, &["yorick_discards"])
                    .map(|value| value.max(0.0) as usize)
                    .unwrap_or(cycle_count);
                game.set_total_cards_discarded(yorick_discard_total(
                    levels,
                    cycle_count,
                    remaining,
                ));
            }
            _ => {}
        }
    }
}

fn hand_rank_from_name(name: &str) -> Option<HandRank> {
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

fn suit_from_name(name: &str) -> Option<Suit> {
    match name {
        "Spade" | "Spades" => Some(Suit::Spade),
        "Heart" | "Hearts" => Some(Suit::Heart),
        "Club" | "Clubs" => Some(Suit::Club),
        "Diamond" | "Diamonds" => Some(Suit::Diamond),
        _ => None,
    }
}

fn value_from_name(name: &str) -> Option<Value> {
    match name {
        "2" => Some(Value::Two),
        "3" => Some(Value::Three),
        "4" => Some(Value::Four),
        "5" => Some(Value::Five),
        "6" => Some(Value::Six),
        "7" => Some(Value::Seven),
        "8" => Some(Value::Eight),
        "9" => Some(Value::Nine),
        "10" => Some(Value::Ten),
        "Jack" => Some(Value::Jack),
        "Queen" => Some(Value::Queen),
        "King" => Some(Value::King),
        "Ace" => Some(Value::Ace),
        _ => None,
    }
}

fn selector_from_effect(effect: &str) -> Option<SelectorValue> {
    let suit = ["Spade", "Heart", "Club", "Diamond"]
        .into_iter()
        .find(|name| effect.contains(name))
        .and_then(suit_from_name)?;
    // The Idol text is "Each played <rank> of <suit> ..."; Ancient only
    // mentions a suit.
    for token in effect.split_whitespace() {
        if let Some(value) = value_from_name(token) {
            return Some(SelectorValue::RankSuit(value, suit));
        }
    }
    Some(SelectorValue::Suit(suit))
}

fn suit_from_effect(effect: &str) -> Option<Suit> {
    ["Spade", "Heart", "Club", "Diamond"]
        .into_iter()
        .find(|name| effect.contains(name))
        .and_then(suit_from_name)
}

fn value_from_effect(effect: &str) -> Option<Value> {
    let tail = effect.split("discarded ").nth(1)?;
    let token = tail
        .split(|ch: char| ch == ',' || ch.is_whitespace())
        .next()?;
    value_from_name(token)
}

fn apply_joker_state(joker: &mut Jokers, info: &CardInfo) {
    let ability = &info.state.ability;
    let mut state: JokerState = joker.state();

    match info.key.as_str() {
        "j_selzer" => {
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.counter = value;
            }
        }
        "j_loyalty_card" => {
            if let Some(value) = ability_number(ability, &["loyalty_remaining"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra", "every"]) {
                state.aux = value;
            }
        }
        "j_runner" | "j_ice_cream" | "j_square" | "j_wee" => {
            if let Some(value) = ability_number(ability, &["extra", "chips"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra", "chip_mod"]) {
                state.aux = value;
            }
        }
        "j_popcorn" | "j_flash" | "j_red_card" | "j_fortune_teller" => {
            if let Some(value) = ability_number(ability, &["mult"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_constellation" | "j_vampire" | "j_hologram" | "j_lucky_cat" | "j_glass" | "j_ramen" => {
            // `x_mult` is the live accumulated value; `Xmult` is the stale
            // display/base field in the client data.
            if let Some(value) = ability_number(ability, &["x_mult", "Xmult"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_hit_the_road" => {
            // `x_mult` = 1 + 0.5 * Jacks discarded this round; the simulator
            // keeps the Jack count in `counter` and resets it at round end.
            if let Some(x_mult) = ability_number(ability, &["x_mult", "Xmult"]) {
                let step = ability_number(ability, &["extra"]).unwrap_or(0.5);
                state.counter = derived_steps(x_mult, 1.0, step) as f32;
            }
        }
        "j_campfire" => {
            if let Some(value) = ability_number(ability, &["x_mult"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_caino" => {
            if let Some(value) = ability_number(ability, &["caino_xmult", "x_mult", "Xmult"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_turtle_bean" => {
            if let Some(value) = ability_number(ability, &["extra", "h_size"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra", "h_mod"]) {
                state.aux = value;
            }
        }
        "j_todo_list" => {
            if let Some(value) = ability_number(ability, &["extra", "dollars"]) {
                state.counter = value;
            }
            if let Some(name) = ability.get("to_do_poker_hand").and_then(|v| v.as_str()) {
                state.selector = hand_rank_from_name(name).map(SelectorValue::HandRank);
            }
        }
        "j_ancient" | "j_idol" => {
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
            if let Some(effect) = info.value.effect.as_deref() {
                state.selector = selector_from_effect(effect);
            }
        }
        "j_throwback" => {
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_egg" | "j_gift" | "j_cloud_9" | "j_to_the_moon" | "j_delayed_grat" | "j_satellite" => {
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_golden" => {
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_rocket" => {
            if let Some(value) = ability_number(ability, &["extra", "dollars"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra", "increase"]) {
                state.aux = value;
            }
        }
        "j_gros_michel" => {
            if let Some(value) = ability_number(ability, &["extra", "mult"]) {
                state.aux = value;
            }
        }
        "j_cavendish" => {
            if let Some(value) = ability_number(ability, &["extra", "Xmult"]) {
                state.aux = value;
            }
        }
        "j_invisible" => {
            if let Some(value) = ability_number(ability, &["invis_rounds"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_ceremonial" => {
            if let Some(value) = ability_number(ability, &["mult"]) {
                state.counter = value;
            }
        }
        "j_marble" | "j_burglar" | "j_riff_raff" | "j_8_ball" | "j_space" | "j_vagabond"
        | "j_burnt" | "j_hiker" => {
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_madness" => {
            if let Some(value) = ability_number(ability, &["x_mult", "Xmult"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_green_joker" => {
            if let Some(value) = ability_number(ability, &["mult"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra", "hand_add"]) {
                state.aux = value;
            }
        }
        "j_spare_trousers" => {
            if let Some(value) = ability_number(ability, &["mult"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_hallucination" => {
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
        }
        "j_castle" => {
            if let Some(value) = ability_number(ability, &["extra", "chips"]) {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra", "chip_mod"]) {
                state.aux = value;
            }
            if let Some(effect) = info.value.effect.as_deref() {
                state.selector = suit_from_effect(effect).map(SelectorValue::Suit);
            }
        }
        "j_mail" => {
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
            if let Some(effect) = info.value.effect.as_deref() {
                state.selector = value_from_effect(effect).map(SelectorValue::Value);
            }
        }
        _ => {}
    }

    // The client is authoritative on current sell value.
    let base_sell = std::cmp::max(1, joker.cost() / 2);
    state.sell_bonus = (info.cost.sell.max(0) as usize).saturating_sub(base_sell);

    joker.set_state(state);
}

fn parse_joker(info: &CardInfo) -> Option<Jokers> {
    let Some(mut joker) = Jokers::from_id(&info.key) else {
        warn!("unknown joker key {}", info.key);
        return None;
    };

    joker.set_edition(parse_edition(
        info.modifier.edition.as_deref().unwrap_or("BASE"),
    ));
    joker.set_stickers(Stickers {
        eternal: info.modifier.eternal.unwrap_or(false),
        perishable: info.modifier.perishable.unwrap_or(0) > 0,
        rental: info.modifier.rental.unwrap_or(false),
    });
    // Use the client's stable id so joker state lookups stay consistent.
    joker.set_instance_id(info.id + 1);

    apply_joker_state(&mut joker, info);

    if !joker.is_implemented() {
        warn!(
            "joker {} ({}) is not implemented by balatro-rs; it will score as if absent",
            info.key, info.label
        );
    }

    Some(joker)
}

fn parse_consumable(info: &CardInfo) -> Option<Consumable> {
    Consumable::from_id(&info.key).or_else(|| {
        warn!("unknown consumable key {}", info.key);
        None
    })
}

fn parse_vouchers(used: &HashMap<String, String>) -> Vouchers {
    let mut owned = Vec::new();
    for key in used.keys() {
        let voucher =
            Voucher::from_id(key).or_else(|| Voucher::iter().find(|voucher| voucher.name() == key));
        match voucher {
            Some(voucher) => {
                if !owned.contains(&voucher) {
                    owned.push(voucher);
                }
            }
            None => warn!("unknown voucher key {key}"),
        }
    }
    Vouchers::from_owned(owned)
}

/// Import the live shop shelves into `Game.shop`.
///
/// The client's card order is preserved, and each offer keeps the reported
/// buy price. A reported buy price of zero is treated as a free/couponed
/// offer (Coupon tag and similar); the model cannot distinguish a missing
/// price from a zero price, so zero always means free.
fn import_shop(game: &mut Game, obs: &GameState) {
    // The client addresses jokers, consumables, and playing cards through one
    // mixed `shop.cards` order, so every imported card offer keeps its index
    // in that order. Vouchers and packs have their own areas and indices.
    // Simulated offers keep `client_index == None`; the live wrappers require
    // an offer imported from a live shop.
    for (index, info) in obs.shop.cards.iter().enumerate() {
        import_shop_card(game, info, index);
    }
    for (index, info) in obs.vouchers.cards.iter().enumerate() {
        import_voucher_offer(game, info, index);
    }
    for (index, info) in obs.packs.cards.iter().enumerate() {
        import_pack_offer(game, info, index);
    }
    import_open_pack(game, obs);
}

fn import_shop_card(game: &mut Game, info: &CardInfo, client_index: usize) {
    let cost = info.cost.buy.max(0) as usize;
    let free = cost == 0;
    // The client classifies the card via `ability.set`; fall back to the key
    // prefix for older payloads that omit it.
    let kind = if info.set.is_empty() {
        if info.key.starts_with("j_") {
            "JOKER"
        } else if info.key.starts_with('c') {
            "CONSUMABLE"
        } else {
            "DEFAULT"
        }
    } else {
        info.set.as_str()
    };

    match kind {
        "JOKER" => match parse_joker(info) {
            Some(joker) => game
                .shop
                .jokers
                .push(JokerOffer::with_cost(joker, cost, free).at_client_index(client_index)),
            None => warn!("skipping unknown shop joker {}", info.key),
        },
        "CONSUMABLE" | "TAROT" | "PLANET" | "SPECTRAL" => match parse_consumable(info) {
            Some(consumable) => game.shop.consumables.push(
                ConsumableOffer::with_cost(consumable, cost, free).at_client_index(client_index),
            ),
            None => warn!("skipping unknown shop consumable {}", info.key),
        },
        "DEFAULT" | "ENHANCED" => match parse_playing_card(info) {
            Some(card) => game
                .shop
                .cards
                .push(CardOffer::with_cost(card, cost, free).at_client_index(client_index)),
            None => warn!("skipping unparseable shop playing card {}", info.key),
        },
        other => warn!("unknown shop card set {other} for key {}", info.key),
    }
}

fn import_voucher_offer(game: &mut Game, info: &CardInfo, client_index: usize) {
    let voucher = Voucher::from_id(&info.key)
        .or_else(|| Voucher::iter().find(|voucher| voucher.name() == info.label));
    let Some(voucher) = voucher else {
        warn!("unknown shop voucher key {}", info.key);
        return;
    };
    let cost = info.cost.buy.max(0) as usize;
    let free = cost == 0;
    // A shop should never re-offer a redeemed voucher, but the client is
    // authoritative: keep the offer and flag it rather than inventing one.
    let owned = game.vouchers.has(voucher);
    game.shop
        .vouchers
        .push(VoucherOffer::with_owned(voucher, cost, free, owned).at_client_index(client_index));
}

/// Booster pack center keys are `p_<category>_<size>_<variant>`.
fn pack_kind(key: &str) -> Option<(PackCategory, PackSize)> {
    let rest = key.strip_prefix("p_")?;
    let mut parts = rest.split('_');
    let category = match parts.next()? {
        "arcana" => PackCategory::Arcana,
        "buffoon" => PackCategory::Buffoon,
        "celestial" => PackCategory::Celestial,
        "standard" => PackCategory::Standard,
        "spectral" => PackCategory::Spectral,
        _ => return None,
    };
    let size = match parts.next()? {
        "normal" => PackSize::Normal,
        "jumbo" => PackSize::Jumbo,
        "mega" => PackSize::Mega,
        _ => return None,
    };
    Some((category, size))
}

fn import_pack_offer(game: &mut Game, info: &CardInfo, client_index: usize) {
    let Some((category, size)) = pack_kind(&info.key) else {
        warn!("unknown shop pack key {}", info.key);
        return;
    };
    let cost = info.cost.buy.max(0) as usize;
    let pack = Pack {
        category,
        size,
        // Shelf packs hide their contents until bought/opened.
        contents: Vec::new(),
    };
    game.shop
        .packs
        .push(PackOffer::with_cost(pack, cost, cost == 0).at_client_index(client_index));
}

fn pack_content(info: &CardInfo) -> Option<PackContent> {
    match info.set.as_str() {
        "JOKER" => parse_joker(info).map(PackContent::Joker),
        "TAROT" | "PLANET" | "SPECTRAL" => match parse_consumable(info)? {
            Consumable::Tarot(tarot) => Some(PackContent::Tarot(tarot)),
            Consumable::Planet(planet) => Some(PackContent::Planet(planet)),
            Consumable::Spectral(spectral) => Some(PackContent::Spectral(spectral)),
        },
        "DEFAULT" | "ENHANCED" => parse_playing_card(info).map(PackContent::PlayingCard),
        other => {
            warn!("unknown pack card set {other} for key {}", info.key);
            None
        }
    }
}

/// Import the contents of an open booster (`SMODS_BOOSTER_OPENED`).
///
/// The client exposes the picks-remaining counter as `G.GAME.pack_choices`
/// (Mega packs start at 2 and decrement after each pick) and the content count
/// as `G.GAME.pack_size`. When the client also records which booster was
/// opened, its key supplies the exact size. Older clients expose neither, so
/// the import falls back to the conservative single pick; a Mega pack then
/// reports one pick and the caller must re-read the gamestate after the first
/// pick instead of trusting `picks_remaining` alone.
///
/// Target requirements (hand-touching Tarots/Spectrals) are carried by the
/// imported `Consumable` variants and enforced by the normal pack-pick flow;
/// the client requires target indices for those cards.
fn import_open_pack(game: &mut Game, obs: &GameState) {
    if obs.pack.cards.is_empty() {
        return;
    }
    let contents: Vec<PackContent> = obs.pack.cards.iter().filter_map(pack_content).collect();
    if contents.is_empty() {
        return;
    }

    let booster = obs
        .pack
        .booster
        .as_ref()
        .and_then(|booster| booster.key.as_deref())
        .and_then(pack_kind);
    // `G.GAME.pack_choices` is authoritative; without it, a known Mega
    // booster still implies two picks, otherwise stay conservative.
    let picks_remaining = obs
        .pack
        .pack_choices
        .filter(|picks| *picks > 0)
        .unwrap_or_else(|| {
            if booster.map(|(_, size)| size) == Some(PackSize::Mega) {
                2
            } else {
                1
            }
        });
    let category = booster
        .map(|(category, _)| category)
        .or_else(|| contents.first().map(pack_category));
    let item = category
        .map(pack_item_label)
        .unwrap_or("cards to choose from");
    let description = format!("Choose {picks_remaining} of {} {item}", contents.len());

    game.open_pack = Some(OpenPackState {
        contents,
        picks_remaining,
        description,
    });
}

fn pack_category(content: &PackContent) -> PackCategory {
    match content {
        PackContent::Tarot(_) => PackCategory::Arcana,
        PackContent::Joker(_) => PackCategory::Buffoon,
        PackContent::Planet(_) => PackCategory::Celestial,
        PackContent::PlayingCard(_) => PackCategory::Standard,
        PackContent::Spectral(_) => PackCategory::Spectral,
    }
}

/// The item wording `Pack::description` uses for each category.
fn pack_item_label(category: PackCategory) -> &'static str {
    match category {
        PackCategory::Arcana => "Tarot cards to use immediately",
        PackCategory::Celestial => "Planet cards to use immediately",
        PackCategory::Buffoon => "Jokers",
        PackCategory::Standard => "Playing Cards to add to your deck",
        PackCategory::Spectral => "Spectral cards to use immediately",
    }
}

/// The client's effect text is the authoritative description of its ruleset.
/// Glass has been X2 in vanilla Balatro but some versions/modpacks use X1.5,
/// so read the multiplier from any Glass card we can see.
fn detect_glass_mult(obs: &GameState) -> Option<f64> {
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

fn parse_edition(raw: &str) -> Edition {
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

fn planetarium(hands: &HashMap<String, HandInfo>) -> Planetarium {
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

fn played_this_round(hands: &HashMap<String, HandInfo>) -> HashSet<HandRank> {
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
fn most_played_this_round(hands: &HashMap<String, HandInfo>) -> Option<HandRank> {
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

fn hand_rank(name: &str) -> Option<HandRank> {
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

/// Resolve a client tag by its save id, falling back to the localized name
/// for older payloads that only exposed `tag_name`.
fn tag_from_client(key: Option<&str>, name: &str) -> Option<Tag> {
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

fn tag_instance(info: &TagInfo) -> Option<TagInstance> {
    let tag = tag_from_client(info.key.as_deref(), &info.name)?;
    let orbital_hand = info
        .ability
        .get("orbital_hand")
        .and_then(serde_json::Value::as_str)
        .and_then(hand_rank)
        .map(|rank| rank.scoring_rank());
    Some(TagInstance { tag, orbital_hand })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(id: usize, key: &str) -> serde_json::Value {
        json!({
            "id": id,
            "key": key,
            "set": "DEFAULT",
            "label": "",
            "value": { "effect": "" },
            "modifier": {},
            "state": {},
            "cost": { "sell": 0, "buy": 0 }
        })
    }

    fn shop_card(id: usize, key: &str, set: &str, label: &str, buy: i64) -> serde_json::Value {
        json!({
            "id": id,
            "key": key,
            "set": set,
            "label": label,
            "value": { "effect": "" },
            "modifier": {},
            "state": {},
            "cost": { "sell": 0, "buy": buy }
        })
    }

    fn sample_state() -> serde_json::Value {
        let mut hands = serde_json::Map::new();
        for name in [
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
        ] {
            hands.insert(
                name.to_string(),
                json!({
                    "order": 1,
                    "level": 1,
                    "chips": 5,
                    "mult": 1,
                    "played": 0,
                    "played_this_round": 0
                }),
            );
        }

        json!({
            "state": "SELECTING_HAND",
            "round_num": 3,
            "ante_num": 2,
            "money": 12,
            "deck": "RED",
            "stake": "WHITE",
            "seed": "TEST",
            "won": false,
            "used_vouchers": [],
            "hands": hands,
            "round": {
                "hands_left": 3,
                "hands_played": 1,
                "discards_left": 3,
                "discards_used": 1,
                "reroll_cost": 5,
                "chips": 120
            },
            "blinds": {
                "small": {
                    "type": "SMALL",
                    "status": "CURRENT",
                    "name": "Small Blind",
                    "effect": "",
                    "score": 300,
                    "tag_name": "",
                    "tag_effect": ""
                },
                "big": {
                    "type": "BIG",
                    "status": "UPCOMING",
                    "name": "Big Blind",
                    "effect": "",
                    "score": 450,
                    "tag_name": "",
                    "tag_effect": ""
                },
                "boss": {
                    "type": "BOSS",
                    "status": "UPCOMING",
                    "name": "The Wall",
                    "effect": "",
                    "score": 600,
                    "tag_name": "",
                    "tag_effect": ""
                }
            },
            "jokers": {
                "count": 1,
                "limit": 5,
                "cards": [{
                    "id": 3,
                    "key": "j_joker",
                    "set": "JOKER",
                    "label": "Joker",
                    "value": { "effect": "+4 Mult" },
                    "modifier": { "edition": "BASE" },
                    "state": {},
                    "cost": { "sell": 1, "buy": 2 }
                }]
            },
            "consumables": { "count": 0, "limit": 2, "cards": [] },
            "hand": {
                "count": 8,
                "limit": 8,
                "highlighted_limit": 5,
                "cards": [
                    card(10, "S_A"),
                    card(11, "H_K"),
                    card(12, "D_Q"),
                    card(13, "C_J"),
                    card(14, "S_T"),
                    card(15, "H_9"),
                    card(16, "D_8"),
                    card(17, "C_7")
                ]
            },
            "cards": {
                "count": 3,
                "limit": 52,
                "cards": [
                    card(20, "S_2"),
                    card(21, "H_3"),
                    card(22, "D_4")
                ]
            },
            "discard": { "count": 0, "limit": 52, "cards": [] }
        })
    }

    /// Put the sample state inside an active Crimson Heart round so Joker
    /// debuff flags are meaningful under the boss-gated semantics.
    fn activate_crimson_heart(state: &mut serde_json::Value) {
        state["blinds"]["small"]["status"] = json!("DEFEATED");
        state["blinds"]["big"]["status"] = json!("DEFEATED");
        state["blinds"]["boss"]["status"] = json!("CURRENT");
        state["active_blind"] = json!({
            "key": "bl_final_heart",
            "name": "Crimson Heart",
            "chips": 600,
            "mult": 2,
            "effect": "",
        });
    }

    #[test]
    fn parses_mouth_only_hand_and_hands_played() {
        let mut state = sample_state();
        state["active_blind"] = json!({
            "key": "bl_mouth",
            "name": "The Mouth",
            "chips": 70000,
            "mult": 2,
            "effect": "",
            "only_hand": "Full House"
        });
        state["round"]["hands_played"] = json!(2);

        let game = parse_gamestate(state).expect("mouth state should parse");
        assert_eq!(game.current_boss, Some(BossBlind::Mouth));
        assert_eq!(game.mouth_only_hand, Some(HandRank::FullHouse));
        assert_eq!(game.hands_played_this_round, 2);
    }

    #[test]
    fn parses_high_ante_scores_sent_as_floats() {
        let mut state = sample_state();
        state["active_blind"] = json!({
            "key": "bl_big",
            "name": "Big Blind",
            "chips": 667953313873920.0,
            "mult": 1.5,
            "effect": ""
        });
        state["round"]["chips"] = json!(115500000000000000.0);
        state["blinds"]["boss"]["score"] = json!(77000000000000000.0);
        state["money"] = json!(123.0);

        let game = parse_gamestate(state).expect("high-ante state should parse");
        assert_eq!(game.required_score(), 667953313873920.0);
        assert_eq!(game.score, 1.155e17);
        assert_eq!(game.money, 123);
    }

    #[test]
    fn parses_endless_scripts_beyond_float_precision_and_usize() {
        // Ante 20+ targets exceed `usize::MAX`; parsing must not saturate.
        let mut state = sample_state();
        state["ante_num"] = json!(20);
        state["active_blind"] = json!({
            "key": "bl_big",
            "name": "Big Blind",
            "chips": 1e40,
            "mult": 1.5,
            "effect": ""
        });
        state["round"]["chips"] = json!(1e40);

        let game = parse_gamestate(state).expect("ante-20 state should parse");
        assert_eq!(game.required_score(), 1e40);
        assert_eq!(game.score, 1e40);
        assert!(game.required_score() > usize::MAX as f64);

        // Strings from the JSON encoder are accepted too.
        let mut state = sample_state();
        state["active_blind"] = json!({
            "key": "bl_big",
            "name": "Big Blind",
            "chips": "1e40",
            "mult": 1.5,
            "effect": ""
        });
        state["hands"]["Pair"]["chips"] = json!("1e17");
        let game = parse_gamestate(state).expect("string-encoded score should parse");
        assert_eq!(game.required_score(), 1e40);
        assert_eq!(game.planetarium.level(HandRank::OnePair).chips, 1e17);
    }

    #[test]
    fn parses_out_of_range_scores_as_infinity() {
        // `1e400` overflows f64. The fork treats ante 39+ the same way, so
        // preserve infinity instead of saturating to a bogus finite integer.
        let mut state = sample_state();
        state["active_blind"] = json!({
            "key": "bl_big",
            "name": "Big Blind",
            "chips": "1e400",
            "mult": 1.5,
            "effect": ""
        });
        state["round"]["chips"] = json!("1e400");

        let game = parse_gamestate(state).expect("overflowing score should parse");
        assert!(game.required_score().is_infinite());
        assert!(game.score.is_infinite());
        assert!(game.required_score() > 0.0);
    }

    #[test]
    fn scores_high_ante_levels_without_overflow() {
        let mut state = sample_state();
        state["ante_num"] = json!(38);
        state["active_blind"] = json!({
            "key": "bl_big",
            "name": "Big Blind",
            "chips": 1e288,
            "mult": 1.5,
            "effect": ""
        });
        state["hands"]["High Card"]["chips"] = json!(1e17);
        state["hands"]["High Card"]["mult"] = json!(1e20);

        let mut game = parse_gamestate(state).expect("ante-38 state should parse");
        assert_eq!(game.planetarium.level(HandRank::HighCard).chips, 1e17);
        assert_eq!(game.planetarium.level(HandRank::HighCard).mult, 1e20);
        assert!(game.required_score().is_finite());

        let hand = balatro_rs::hand::SelectHand::new(vec![Card::new(Value::Ace, Suit::Heart)])
            .best_hand()
            .expect("ace high hand");
        let score = game.calc_score(hand);
        assert!(score.is_finite(), "score should stay finite: {score:e}");
        assert!((score / 1e37 - 1.0).abs() < 1e-9, "score {score:e}");

        let serialized = serde_json::to_value(&game).expect("state should serialize");
        assert_eq!(serialized["score"].as_f64(), Some(120.0));
        assert!(serialized["required_score_override"].as_f64().is_some());
    }

    #[test]
    fn rejects_nan_scores() {
        let mut state = sample_state();
        state["active_blind"] = json!({
            "key": "bl_big",
            "name": "Big Blind",
            "chips": "NaN",
            "mult": 1.5,
            "effect": ""
        });
        assert!(parse_gamestate(state).is_err());
    }

    #[test]
    fn parses_endless_ante_without_clamping() {
        let mut state = sample_state();
        state["ante_num"] = json!(9);
        state["active_blind"] = json!({
            "key": "bl_big",
            "name": "Big Blind",
            "chips": 165000,
            "mult": 1.5,
            "effect": ""
        });

        let game = parse_gamestate(state).expect("endless state should parse");
        assert_eq!(game.ante_current.as_usize(), 9);
        assert_eq!(game.ante_end.as_usize(), u32::MAX as usize);
        assert_eq!(game.required_score(), 165000.0);
    }

    #[test]
    fn parses_eye_blind_hands_as_the_authoritative_set() {
        let mut state = sample_state();
        state["active_blind"] = json!({
            "key": "bl_eye",
            "name": "The Eye",
            "chips": 14400000,
            "mult": 2,
            "effect": "",
            "hands": { "Two Pair": true }
        });
        state["round"]["hands_played"] = json!(3);
        state["hands"]["Pair"]["played_this_round"] = json!(1);
        state["hands"]["Full House"]["played_this_round"] = json!(2);

        let game = parse_gamestate(state).expect("eye state should parse");
        assert_eq!(game.current_boss, Some(BossBlind::Eye));
        let eye_hands = game.eye_hands().expect("eye hands");
        assert!(eye_hands.contains(&HandRank::TwoPair));
        assert!(!eye_hands.contains(&HandRank::OnePair));
        assert!(!eye_hands.contains(&HandRank::FullHouse));
        // Global counters still feed Card Sharp / Obelisk.
        assert!(
            game.hand_ranks_played_this_round()
                .contains(&HandRank::OnePair)
        );
        assert!(
            game.hand_ranks_played_this_round()
                .contains(&HandRank::FullHouse)
        );
    }

    #[test]
    fn infers_mouth_only_hand_from_a_played_majority() {
        let mut state = sample_state();
        state["active_blind"] = json!({
            "key": "bl_mouth",
            "name": "The Mouth",
            "chips": 70000,
            "mult": 2,
            "effect": ""
        });
        state["round"]["hands_played"] = json!(3);
        state["hands"]["Two Pair"]["played_this_round"] = json!(2);
        state["hands"]["Full House"]["played_this_round"] = json!(1);

        let game = parse_gamestate(state).expect("mouth state should parse");
        assert_eq!(game.mouth_only_hand, Some(HandRank::TwoPair));
    }

    #[test]
    fn parses_mouth_royal_flush_as_straight_flush() {
        let mut state = sample_state();
        state["active_blind"] = json!({
            "key": "bl_mouth",
            "name": "The Mouth",
            "chips": 70000,
            "mult": 2,
            "effect": "",
            "only_hand": "Royal Flush"
        });
        state["round"]["hands_played"] = json!(1);

        let game = parse_gamestate(state).expect("mouth state should parse");
        assert_eq!(game.mouth_only_hand, Some(HandRank::StraightFlush));
    }

    #[test]
    fn parses_selecting_hand_state() {
        let game = parse_gamestate(sample_state()).expect("sample state should parse");

        assert_eq!(game.score, 120.0);
        assert_eq!(game.required_score(), 300.0);
        assert_eq!(game.plays, 3);
        assert_eq!(game.discards_remaining, 3);
        assert_eq!(game.money, 12);
        assert_eq!(game.round, 3);
        assert_eq!(game.available.cards().len(), 8);
        assert_eq!(game.deck.cards().len(), 3);
        // Live deck arrays are bottom-first; D_4 is the top and draws first.
        assert_eq!(game.deck.cards()[0].value, Value::Four);
        assert_eq!(game.deck.cards()[0].suit, Suit::Diamond);
        assert_eq!(game.jokers.len(), 1);
        assert_eq!(game.jokers[0].id(), "j_joker");
        assert!(matches!(game.stage, Stage::Blind(Blind::Small)));
    }

    #[test]
    fn parses_blind_on_deck_at_blind_select() {
        let mut state = sample_state();
        state["state"] = json!("BLIND_SELECT");
        state["blinds"]["small"]["status"] = json!("DEFEATED");
        state["blinds"]["big"]["status"] = json!("SELECT");
        state["blinds"]["boss"]["status"] = json!("UPCOMING");
        state["blind_on_deck"] = json!("Big");

        let game = parse_gamestate(state).expect("blind select state should parse");
        assert!(matches!(game.stage, Stage::PreBlind()));
        assert_eq!(game.blind, None);
        assert_eq!(game.blind_on_deck, Some(Blind::Big));
        assert_eq!(game.next_blind(), Blind::Big);
    }

    #[test]
    fn derives_blind_on_deck_from_select_panes_for_older_payloads() {
        let mut state = sample_state();
        state["state"] = json!("BLIND_SELECT");
        state["blinds"]["small"]["status"] = json!("SKIPPED");
        state["blinds"]["big"]["status"] = json!("SELECT");
        state["blinds"]["boss"]["status"] = json!("UPCOMING");

        let game = parse_gamestate(state).expect("blind select state should parse");
        assert_eq!(game.blind_on_deck, Some(Blind::Big));
        assert_eq!(game.next_blind(), Blind::Big);

        // Outside BLIND_SELECT the current blind is authoritative.
        let mut state = sample_state();
        state["blind_on_deck"] = json!("Boss");
        let game = parse_gamestate(state).expect("selecting hand state should parse");
        assert!(matches!(game.stage, Stage::Blind(Blind::Small)));
        assert_eq!(game.blind_on_deck, None);
        assert_eq!(game.next_blind(), Blind::Big);
    }

    #[test]
    fn imports_unused_discards_and_total_hands_played() {
        let mut state = sample_state();
        state["unused_discards"] = json!(7);
        state["hands"]["High Card"]["played"] = json!(2);
        state["hands"]["Pair"]["played"] = json!(3);

        let game = parse_gamestate(state).expect("tag counters should parse");
        assert_eq!(game.unused_discards, 7);
        assert!(game.unused_discards_observed);
        assert_eq!(game.total_hands_played, 5);

        // Older payloads omit the counter; keep the value but mark it
        // unobserved so the differential harness does not compare zeros.
        let mut state = sample_state();
        state["unused_discards"] = serde_json::Value::Null;
        let game = parse_gamestate(state).expect("legacy state should parse");
        assert_eq!(game.unused_discards, 0);
        assert!(!game.unused_discards_observed);
    }

    #[test]
    fn parses_boss_from_key_when_name_is_generic() {
        let mut state = sample_state();
        state["blinds"]["boss"]["key"] = json!("bl_wall");
        state["blinds"]["boss"]["name"] = json!("Boss Blind");

        let game = parse_gamestate(state).expect("state with boss key should parse");
        assert_eq!(game.current_boss, Some(BossBlind::Wall));
    }

    #[test]
    fn imports_cerulean_bell_forced_card_from_ability() {
        let mut state = sample_state();
        state["blinds"]["small"]["status"] = json!("DEFEATED");
        state["blinds"]["big"]["status"] = json!("DEFEATED");
        state["blinds"]["boss"]["status"] = json!("CURRENT");
        state["active_blind"] = json!({
            "key": "bl_final_bell",
            "name": "Cerulean Bell",
            "chips": 600,
            "mult": 2,
            "effect": "",
        });
        state["hand"]["cards"][2]["state"]["ability"] = json!({ "forced_selection": true });
        // Defensive: the first forced flag wins if the client reports more.
        state["hand"]["cards"][3]["state"]["ability"] = json!({ "forced_selection": true });

        let game = parse_gamestate(state).expect("Cerulean Bell state should parse");

        assert_eq!(game.current_boss, Some(BossBlind::CeruleanBell));
        assert_eq!(game.forced_card_id, Some(12));
        assert_eq!(game.available.selected().len(), 1);
        assert_eq!(game.available.selected()[0].id, 12);
    }

    #[test]
    fn imports_boss_start_most_played_hand_and_disabled_flag() {
        let mut state = sample_state();
        activate_crimson_heart(&mut state);
        state["round"]["most_played_poker_hand"] = json!("Flush");
        state["active_blind"]["disabled"] = json!(true);

        let game = parse_gamestate(state).expect("boss observation state should parse");
        assert_eq!(game.boss_start_most_played_hand, Some(HandRank::Flush));
        assert!(game.boss_disabled_by_sale());
        assert_eq!(game.active_boss(), None);
    }

    #[test]
    fn leaves_absent_boss_observation_fields_unset() {
        let game = parse_gamestate(sample_state()).expect("sample state should parse");
        assert_eq!(game.boss_start_most_played_hand, None);
        assert!(!game.boss_disabled_by_sale());
    }

    #[test]
    fn parses_discard_pile() {
        let mut state = sample_state();
        state["discard"]["cards"] = json!([card(40, "S_2"), card(41, "H_3")]);

        let game = parse_gamestate(state).expect("state with discard should parse");
        assert_eq!(game.discarded.len(), 2);
        assert_eq!(game.discarded[0].value, Value::Two);
        assert_eq!(game.discarded[1].suit, Suit::Heart);
    }

    #[test]
    fn parses_negative_money_as_debt() {
        let mut state = sample_state();
        state["money"] = json!(-7);
        let game = parse_gamestate(state).expect("negative money should parse");
        assert_eq!(game.money, 0);
        assert_eq!(game.debt, 7);
    }

    #[test]
    fn derives_base_hand_size_from_juggler() {
        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_juggler");
        state["jokers"]["cards"][0]["label"] = json!("Juggler");
        state["jokers"]["cards"][0]["cost"] = json!({ "sell": 2, "buy": 4 });
        state["hand"]["limit"] = json!(9);

        let game = parse_gamestate(state).expect("Juggler state should parse");
        assert_eq!(game.config.available, 8);
        assert_eq!(game.hand_size(), 9);
    }

    #[test]
    fn imports_debuffed_jokers_from_the_client() {
        let mut state = sample_state();
        activate_crimson_heart(&mut state);
        // sample_state's Joker has client id 3; parse_joker maps that to the
        // engine instance id 4.
        state["jokers"]["cards"][0]["state"] = json!({ "debuff": true });

        let game = parse_gamestate(state).expect("debuffed Joker state should parse");
        assert!(game.is_joker_debuffed(4));
        assert_eq!(game.debuffed_joker_ids().len(), 1);
        assert_eq!(game.hand_size(), game.config.available);
    }

    #[test]
    fn a_debuffed_juggler_does_not_inflate_the_derived_base_hand_size() {
        let mut state = sample_state();
        activate_crimson_heart(&mut state);
        state["jokers"]["cards"][0]["key"] = json!("j_juggler");
        state["jokers"]["cards"][0]["label"] = json!("Juggler");
        state["jokers"]["cards"][0]["cost"] = json!({ "sell": 2, "buy": 4 });
        state["jokers"]["cards"][0]["state"] = json!({ "debuff": true });
        state["hand"]["limit"] = json!(8);

        let game = parse_gamestate(state).expect("debuffed Juggler state should parse");
        assert_eq!(game.config.available, 8);
        assert_eq!(game.hand_size(), 8);
    }

    #[test]
    fn imports_hidden_cards_and_jokers_from_the_client() {
        let mut state = sample_state();
        state["hand"]["cards"][0]["state"]["hidden"] = json!(true);
        state["cards"]["cards"][1]["state"]["hidden"] = json!(true);
        state["discard"]["cards"] = json!([card(40, "S_2")]);
        state["discard"]["cards"][0]["state"]["hidden"] = json!(true);
        state["jokers"]["cards"][0]["state"]["hidden"] = json!(true);

        let game = parse_gamestate(state).expect("hidden state should parse");

        // Hand, draw pile, and discard pile are all imported.
        assert!(game.is_card_hidden(10));
        assert!(game.is_card_hidden(21));
        assert!(game.is_card_hidden(40));
        assert_eq!(game.hidden_card_ids().len(), 3);
        // Client id 3 maps to engine instance id 4.
        assert!(game.is_joker_hidden(4));
        assert_eq!(game.hidden_joker_ids().len(), 1);
    }

    #[test]
    fn masked_planner_game_hides_hand_identity_but_keeps_ids_and_flags() {
        let mut state = sample_state();
        state["hand"]["cards"][0]["state"]["hidden"] = json!(true);
        state["cards"]["cards"][0]["state"]["hidden"] = json!(true);

        let game = parse_gamestate(state).expect("hidden state should parse");
        let hand_id = game.available.cards()[0].id;
        assert_eq!(game.available.cards()[0].value, Value::Ace);

        let masked = game.masked_for_planner();
        let card = masked.available.cards()[0];
        assert_eq!(card.id, hand_id);
        assert_ne!(card.value, Value::Ace);
        assert_eq!(masked.available.cards().len(), game.available.cards().len());
        assert!(masked.is_card_hidden(hand_id));
        // Draw-pile identities and Jokers are not secret.
        assert_eq!(masked.deck.cards(), game.deck.cards());
        assert_eq!(masked.jokers.len(), game.jokers.len());
    }

    #[test]
    fn imports_ancient_and_idol_selectors() {
        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_ancient");
        state["jokers"]["cards"][0]["label"] = json!("Ancient Joker");
        state["jokers"]["cards"][0]["value"] = json!({
            "effect": "Each played card with Spade suit gives X1.5 Mult when scored"
        });
        state["jokers"]["cards"][0]["state"] = json!({ "ability": { "extra": 1.5 } });

        let game = parse_gamestate(state).expect("Ancient state should parse");
        assert_eq!(
            game.jokers[0].state().selector,
            Some(SelectorValue::Suit(Suit::Spade))
        );
        assert!((game.jokers[0].state().aux - 1.5).abs() < 1e-6);

        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_idol");
        state["jokers"]["cards"][0]["label"] = json!("The Idol");
        state["jokers"]["cards"][0]["value"] = json!({
            "effect": "Each played 6 of Clubs gives X2 Mult when scored"
        });
        state["jokers"]["cards"][0]["state"] = json!({ "ability": { "extra": 2.0 } });

        let game = parse_gamestate(state).expect("Idol state should parse");
        assert_eq!(
            game.jokers[0].state().selector,
            Some(SelectorValue::RankSuit(Value::Six, Suit::Club))
        );
    }

    #[test]
    fn imports_todo_list_selector() {
        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_todo_list");
        state["jokers"]["cards"][0]["label"] = json!("To Do List");
        state["jokers"]["cards"][0]["state"] = json!({
            "ability": { "extra": { "dollars": 4 }, "to_do_poker_hand": "Full House" }
        });

        let game = parse_gamestate(state).expect("To Do List state should parse");
        assert_eq!(
            game.jokers[0].state().selector,
            Some(SelectorValue::HandRank(HandRank::FullHouse))
        );
        assert!((game.jokers[0].state().counter - 4.0).abs() < 1e-6);
    }

    #[test]
    fn imports_permanent_card_bonus_and_rocket_payout() {
        let mut state = sample_state();
        state["hand"]["cards"][0]["state"] = json!({ "ability": { "perma_bonus": 5 } });
        state["jokers"]["cards"][0]["key"] = json!("j_rocket");
        state["jokers"]["cards"][0]["label"] = json!("Rocket");
        state["jokers"]["cards"][0]["state"] = json!({
            "ability": { "extra": { "dollars": 3, "increase": 2 } }
        });

        let game = parse_gamestate(state).expect("Rocket state should parse");
        assert_eq!(game.available.cards()[0].bonus_chips, 5);
        assert!((game.jokers[0].state().counter - 3.0).abs() < 1e-6);
        assert!((game.jokers[0].state().aux - 2.0).abs() < 1e-6);
    }

    #[test]
    fn imports_alternative_ability_fields() {
        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_madness");
        state["jokers"]["cards"][0]["label"] = json!("Madness");
        state["jokers"]["cards"][0]["state"] = json!({
            "ability": { "x_mult": 1.0, "extra": 0.5 }
        });
        let game = parse_gamestate(state).expect("Madness state should parse");
        assert!((game.jokers[0].state().counter - 1.0).abs() < 1e-6);
        assert!((game.jokers[0].state().aux - 0.5).abs() < 1e-6);
    }

    #[test]
    fn prefers_live_x_mult_over_stale_display_field() {
        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_ramen");
        state["jokers"]["cards"][0]["label"] = json!("Ramen");
        state["jokers"]["cards"][0]["state"] = json!({
            "ability": { "Xmult": 2.0, "x_mult": 1.95, "extra": 0.01 }
        });
        let game = parse_gamestate(state).expect("Ramen state should parse");
        assert!((game.jokers[0].state().counter - 1.95).abs() < 1e-6);
    }

    #[test]
    fn imports_castle_and_mail_selectors() {
        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_castle");
        state["jokers"]["cards"][0]["label"] = json!("Castle");
        state["jokers"]["cards"][0]["value"] = json!({
            "effect": "This Joker gains +3 Chips per discarded Heart card, suit changes every round"
        });
        state["jokers"]["cards"][0]["state"] = json!({
            "ability": { "extra": { "chip_mod": 3, "chips": 0 } }
        });
        let game = parse_gamestate(state).expect("Castle state should parse");
        assert_eq!(
            game.jokers[0].state().selector,
            Some(SelectorValue::Suit(Suit::Heart))
        );
        assert!((game.jokers[0].state().aux - 3.0).abs() < 1e-6);

        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_mail");
        state["jokers"]["cards"][0]["label"] = json!("Mail-In Rebate");
        state["jokers"]["cards"][0]["value"] = json!({
            "effect": "Earn $5 for each discarded 10, rank changes every round"
        });
        state["jokers"]["cards"][0]["state"] = json!({ "ability": { "extra": 5 } });
        let game = parse_gamestate(state).expect("Mail-In Rebate state should parse");
        assert_eq!(
            game.jokers[0].state().selector,
            Some(SelectorValue::Value(Value::Ten))
        );
    }

    #[test]
    fn imports_green_joker_state() {
        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_green_joker");
        state["jokers"]["cards"][0]["label"] = json!("Green Joker");
        state["jokers"]["cards"][0]["state"] = json!({
            "ability": { "mult": 3.0, "extra": { "hand_add": 1, "discard_sub": 1 } }
        });
        let game = parse_gamestate(state).expect("Green Joker state should parse");
        assert!((game.jokers[0].state().counter - 3.0).abs() < 1e-6);
        assert!((game.jokers[0].state().aux - 1.0).abs() < 1e-6);
    }

    #[test]
    fn imports_multiple_instances_of_the_same_joker() {
        let mut state = sample_state();
        let mut first = state["jokers"]["cards"][0].clone();
        first["key"] = json!("j_green_joker");
        first["label"] = json!("Green Joker");
        first["id"] = json!(30);
        first["state"] = json!({
            "ability": { "mult": 2.0, "extra": { "hand_add": 1 } }
        });
        let mut second = first.clone();
        second["id"] = json!(31);
        second["state"] = json!({
            "ability": { "mult": 5.0, "extra": { "hand_add": 1 } }
        });
        state["jokers"]["cards"] = json!([first, second]);

        let game = parse_gamestate(state).expect("two Green Jokers should parse");
        assert_eq!(game.jokers.len(), 2);
        assert_eq!(game.jokers[0].state().counter, 2.0);
        assert_eq!(game.jokers[1].state().counter, 5.0);
        assert_ne!(game.jokers[0].instance_id(), game.jokers[1].instance_id());
    }

    #[test]
    fn parses_menu_state_with_empty_maps_as_arrays() {
        let state = json!({
            "state": "MENU",
            "round_num": 0,
            "ante_num": 1,
            "money": 0,
            "won": false,
            "used_vouchers": [],
            "hands": [],
            "round": {
                "hands_left": 4,
                "hands_played": 0,
                "discards_left": 4,
                "discards_used": 0,
                "reroll_cost": 5,
                "chips": 0
            }
        });

        let game = parse_gamestate(state).expect("menu state should parse");
        assert_eq!(game.stage, Stage::PreBlind());
        assert_eq!(game.money, 0);
        assert!(game.blind.is_none());
    }

    #[test]
    fn calibrates_glass_multiplier_from_client_effect_text() {
        let mut state = sample_state();
        state["hand"]["cards"]
            .as_array_mut()
            .expect("hand cards")
            .push(json!({
                "id": 30,
                "key": "S_K",
                "set": "ENHANCED",
                "label": "Glass Card",
                "value": {
                    "rank": "K",
                    "suit": "S",
                    "effect": "+10 chips X1.5 Mult 1 in 4 chance to destroy card"
                },
                "modifier": { "enhancement": "GLASS" },
                "state": {},
                "cost": { "sell": 1, "buy": 1 }
            }));

        let game = parse_gamestate(state).expect("state with Glass should parse");
        assert!((game.glass_x_mult - 1.5).abs() < 1e-9);
    }

    #[test]
    fn imports_joker_ability_state() {
        let mut state = sample_state();
        state["jokers"]["cards"][0]["key"] = json!("j_selzer");
        state["jokers"]["cards"][0]["label"] = json!("Seltzer");
        state["jokers"]["cards"][0]["state"] = json!({
            "ability": { "extra": 10.0 }
        });

        let game = parse_gamestate(state).expect("state with Seltzer should parse");
        assert_eq!(game.jokers.len(), 1);
        assert_eq!(game.jokers[0].state().counter, 10.0);
    }

    fn joker_card(
        id: usize,
        key: &str,
        label: &str,
        ability: serde_json::Value,
    ) -> serde_json::Value {
        json!({
            "id": id,
            "key": key,
            "set": "JOKER",
            "label": label,
            "value": { "effect": "" },
            "modifier": { "edition": "BASE" },
            "state": { "ability": ability },
            "cost": { "sell": 1, "buy": 2 }
        })
    }

    /// Parses `state` and scores a lone Ace high card, returning the final
    /// score. `calc_score` resets mult afterwards, so the score is the
    /// observable for game-level counters. Base: (5 + 11) * 1 = 16.
    fn ace_high_score(state: serde_json::Value) -> f64 {
        let mut game = parse_gamestate(state).expect("state should parse");
        let hand = balatro_rs::hand::SelectHand::new(vec![Card::new(Value::Ace, Suit::Heart)])
            .best_hand()
            .expect("ace high hand");
        game.calc_score(hand)
    }

    #[test]
    fn seeds_ride_the_bus_streak_from_live_mult() {
        let mut state = sample_state();
        state["jokers"]["cards"] = json!([joker_card(
            3,
            "j_ride_the_bus",
            "Ride the Bus",
            json!({ "extra": 1, "mult": 3 })
        )]);
        // 3 prior face-free hands -> this hand makes 4 -> mult = 1 + 4.
        assert_eq!(ace_high_score(state), 16.0 * 5.0);
    }

    #[test]
    fn seeds_obelisk_streak_from_live_x_mult() {
        let mut state = sample_state();
        state["jokers"]["cards"] = json!([joker_card(
            3,
            "j_obelisk",
            "Obelisk",
            json!({ "extra": 0.2, "Xmult": 1, "x_mult": 1.6 })
        )]);
        // Make the most-played type unambiguous and not High Card so the
        // Obelisk streak advances instead of resetting.
        state["hands"]["Flush Five"]["played"] = json!(9);
        // 3 prior hands -> this one makes 4 -> X(1 + 0.2 * 4) = 1.8.
        assert_eq!(ace_high_score(state), (16.0_f64 * 1.8).floor());
    }

    #[test]
    fn seeds_hit_the_road_jack_count_from_live_x_mult() {
        let state = || {
            let mut state = sample_state();
            state["jokers"]["cards"] = json!([joker_card(
                3,
                "j_hit_the_road",
                "Hit the Road",
                json!({ "extra": 0.5, "x_mult": 2.5 })
            )]);
            state
        };

        let game = parse_gamestate(state()).expect("state with Hit the Road should parse");
        // 2.5 = 1 + 0.5 * 3 Jacks.
        assert_eq!(game.jokers[0].state().counter, 3.0);

        // X2.5: 16 * 2.5 = 40.
        assert_eq!(ace_high_score(state()), 40.0);
    }

    #[test]
    fn seeds_yorick_discard_total_from_live_x_mult() {
        let mut state = sample_state();
        state["jokers"]["cards"] = json!([joker_card(
            3,
            "j_yorick",
            "Yorick",
            json!({
                "extra": { "xmult": 1, "discards": 23 },
                "x_mult": 3,
                "yorick_discards": 23
            })
        )]);
        // 2 completed cycles -> X3: 16 * 3 = 48.
        assert_eq!(ace_high_score(state), 48.0);
    }

    #[test]
    fn yorick_total_includes_the_in_progress_cycle() {
        // 1 completed cycle, 5 cards left -> 23 + 18 = 41 discarded.
        assert_eq!(yorick_discard_total(1, 23, 5), 41);
        assert_eq!(yorick_discard_total(0, 23, 23), 0);
        assert_eq!(yorick_discard_total(2, 23, 1), 68);
    }

    #[test]
    fn parses_banked_tags_and_blind_tag_keys() {
        let mut state = sample_state();
        state["blinds"]["small"]["tag_key"] = json!("tag_handy");
        state["blinds"]["big"]["tag_key"] = json!("tag_orbital");
        state["tags"] = json!([
            {
                "key": "tag_orbital",
                "name": "Orbital Tag",
                "effect": "Upgrades the poker hand type shown on the tag by 3 levels",
                "ability": { "orbital_hand": "Flush" }
            },
            {
                "key": "tag_double",
                "name": "Double Tag",
                "effect": "Doubles the next Tag applied",
                "ability": {}
            }
        ]);

        let game = parse_gamestate(state).expect("tag state should parse");
        assert_eq!(game.small_blind_tag, Tag::Handy);
        assert_eq!(game.big_blind_tag, Tag::Orbital);
        assert_eq!(
            game.tags,
            vec![
                TagInstance::orbital(HandRank::Flush),
                TagInstance::new(Tag::Double)
            ]
        );
    }

    #[test]
    fn parses_blind_tags_and_banked_tags_by_name_for_old_payloads() {
        let mut state = sample_state();
        // No tag_key: older clients only exposed the localized name.
        state["blinds"]["small"]["tag_name"] = json!("Garbage Tag");
        state["blinds"]["big"]["tag_name"] = json!("Speed Tag");
        state["tags"] = json!([
            { "name": "Economy Tag" },
            { "name": "Orbital Tag", "ability": {} }
        ]);

        let game = parse_gamestate(state).expect("name-only tag state should parse");
        assert_eq!(game.small_blind_tag, Tag::Garbage);
        assert_eq!(game.big_blind_tag, Tag::Speed);
        assert_eq!(
            game.tags,
            vec![
                TagInstance::new(Tag::Economy),
                // No orbital_hand in the ability: keep the target unknown so
                // cash-out uses the current most-played hand.
                TagInstance::new(Tag::Orbital),
            ]
        );
    }

    #[test]
    fn imports_shop_offers_in_order_with_costs_and_modifiers() {
        let mut state = sample_state();
        state["state"] = json!("SHOP");
        let mut joker = shop_card(50, "j_joker", "JOKER", "Joker", 5);
        joker["modifier"] = json!({
            "edition": "NEGATIVE",
            "eternal": true,
            "perishable": 2,
            "rental": true
        });
        joker["state"] = json!({ "ability": { "extra": 1 } });
        state["shop"]["cards"] = json!([
            joker,
            shop_card(51, "c_mercury", "PLANET", "Mercury", 3),
            shop_card(52, "c_fool", "TAROT", "The Fool", 0),
            shop_card(53, "S_A", "DEFAULT", "Ace of Spades", 1),
            // An unaffordable offer is still imported; the caller decides.
            shop_card(54, "j_blueprint", "JOKER", "Blueprint", 999),
        ]);

        let game = parse_gamestate(state).expect("shop state should parse");

        let jokers: Vec<&str> = game
            .shop
            .jokers
            .iter()
            .map(|offer| offer.item.id())
            .collect();
        assert_eq!(jokers, vec!["j_joker", "j_blueprint"]);
        // The client addresses all shop cards through one mixed order; the
        // imported offers keep their index in `shop.cards`.
        let joker_indices: Vec<Option<usize>> = game
            .shop
            .jokers
            .iter()
            .map(|offer| offer.client_index())
            .collect();
        assert_eq!(joker_indices, vec![Some(0), Some(4)]);
        let offer = &game.shop.jokers[0];
        assert_eq!(offer.item.id(), "j_joker");
        assert_eq!(offer.cost, 5);
        assert!(!offer.free);
        assert_eq!(offer.item.edition(), Edition::Negative);
        let stickers = offer.item.stickers();
        assert!(stickers.eternal);
        assert!(stickers.perishable);
        assert!(stickers.rental);
        assert_eq!(game.shop.jokers[1].cost, 999);
        assert!(!game.shop.jokers[1].free);

        // Shop consumable order is preserved exactly.
        let consumables: Vec<&str> = game
            .shop
            .consumables
            .iter()
            .map(|offer| offer.item.name())
            .collect();
        assert_eq!(consumables, vec!["Mercury", "The Fool"]);
        let consumable_indices: Vec<Option<usize>> = game
            .shop
            .consumables
            .iter()
            .map(|offer| offer.client_index())
            .collect();
        assert_eq!(consumable_indices, vec![Some(1), Some(2)]);
        assert_eq!(game.shop.consumables[0].cost, 3);
        // A zero buy price is the client's signal for a free offer.
        assert_eq!(game.shop.consumables[1].cost, 0);
        assert!(game.shop.consumables[1].free);

        assert_eq!(game.shop.cards.len(), 1);
        assert_eq!(game.shop.cards[0].client_index(), Some(3));
        assert_eq!(game.shop.cards[0].item.value, Value::Ace);
        assert_eq!(game.shop.cards[0].item.suit, Suit::Spade);
        assert_eq!(game.shop.cards[0].cost, 1);
        assert!(!game.shop.cards[0].free);
    }

    #[test]
    fn live_import_does_not_apply_or_consume_pending_shop_tags() {
        let mut state = sample_state();
        state["state"] = json!("SHOP");
        state["tags"] = json!([
            { "name": "Coupon Tag" },
            { "name": "Standard Tag" },
            { "name": "D6 Tag" }
        ]);
        state["round"]["reroll_cost"] = json!(5);
        state["shop"]["cards"] = json!([
            shop_card(90, "j_joker", "JOKER", "Joker", 5),
            shop_card(91, "c_fool", "TAROT", "The Fool", 5),
        ]);
        state["packs"]["cards"] = json!([shop_card(
            92,
            "p_standard_mega_1",
            "BOOSTER",
            "Mega Standard Pack",
            8
        )]);

        let game = parse_gamestate(state).expect("tagged shop state should parse");

        // Banked tags are imported for the next cash-out, but the client
        // already applied them: live import must keep its offers exactly as
        // reported and leave every pending field untouched.
        assert_eq!(
            game.tags,
            vec![
                TagInstance::new(Tag::Coupon),
                TagInstance::new(Tag::Standard),
                TagInstance::new(Tag::D6),
            ]
        );
        assert!(!game.next_shop_coupon);
        assert!(game.next_shop_free_packs.is_empty());
        assert!(!game.next_shop_free_rerolls);
        assert_eq!(game.reroll_cost, 5);

        assert_eq!(game.shop.jokers.len(), 1);
        assert_eq!(game.shop.jokers[0].cost, 5);
        assert!(!game.shop.jokers[0].free);
        assert_eq!(game.shop.consumables.len(), 1);
        assert_eq!(game.shop.consumables[0].cost, 5);
        assert!(!game.shop.consumables[0].free);
        assert_eq!(game.shop.packs.len(), 1);
        assert_eq!(game.shop.packs[0].cost, 8);
        assert!(!game.shop.packs[0].free);
    }

    #[test]
    fn imports_multiple_voucher_offers_with_owned_state() {
        let mut state = sample_state();
        state["state"] = json!("SHOP");
        state["used_vouchers"] = json!({ "v_overstock_norm": "Overstock" });
        state["vouchers"]["cards"] = json!([
            shop_card(60, "v_overstock_norm", "VOUCHER", "Overstock", 10),
            shop_card(61, "v_grabber", "VOUCHER", "Grabber", 10),
        ]);

        let game = parse_gamestate(state).expect("voucher shop state should parse");

        let offers: Vec<(Voucher, usize, bool, bool)> = game
            .shop
            .vouchers
            .iter()
            .map(|offer| (offer.item, offer.cost, offer.free, offer.owned))
            .collect();
        assert_eq!(
            offers,
            vec![
                (Voucher::Overstock, 10, false, true),
                (Voucher::Grabber, 10, false, false),
            ]
        );
        let indices: Vec<Option<usize>> = game
            .shop
            .vouchers
            .iter()
            .map(|offer| offer.client_index())
            .collect();
        assert_eq!(indices, vec![Some(0), Some(1)]);
        assert!(game.vouchers.has(Voucher::Overstock));
    }

    #[test]
    fn imports_shelf_packs_and_open_pack_contents() {
        let mut state = sample_state();
        state["state"] = json!("SMODS_BOOSTER_OPENED");
        state["packs"]["cards"] = json!([shop_card(
            70,
            "p_arcana_mega_1",
            "BOOSTER",
            "Mega Arcana Pack",
            8
        )]);
        state["pack"]["cards"] = json!([
            shop_card(71, "c_fool", "TAROT", "The Fool", 0),
            shop_card(72, "j_joker", "JOKER", "Joker", 0),
            shop_card(73, "S_A", "DEFAULT", "Ace of Spades", 0),
        ]);

        let game = parse_gamestate(state).expect("open pack state should parse");

        assert_eq!(game.shop.packs.len(), 1);
        let pack = &game.shop.packs[0];
        assert_eq!(pack.client_index(), Some(0));
        assert_eq!(pack.item.category, PackCategory::Arcana);
        assert_eq!(pack.item.size, PackSize::Mega);
        assert_eq!(pack.cost, 8);
        assert!(!pack.free);
        // Shelf packs hide their contents until opened.
        assert!(pack.item.contents.is_empty());

        let open = game.open_pack.as_ref().expect("open pack contents");
        assert_eq!(open.contents.len(), 3);
        assert_eq!(open.contents[0].name(), "The Fool");
        assert!(matches!(open.contents[0], PackContent::Tarot(_)));
        assert!(matches!(open.contents[1], PackContent::Joker(_)));
        assert!(matches!(
            open.contents[2],
            PackContent::PlayingCard(Card {
                value: Value::Ace,
                suit: Suit::Spade,
                ..
            })
        ));
        // This older payload exposes neither `pack_choices` nor the booster
        // key, so the import conservatively allows one pick; the caller must
        // re-read the gamestate after a pick instead of trusting this count.
        assert_eq!(open.picks_remaining, 1);
    }

    #[test]
    fn imports_mega_pack_picks_and_booster_metadata() {
        let mut state = sample_state();
        state["state"] = json!("SMODS_BOOSTER_OPENED");
        state["pack"]["cards"] = json!([
            shop_card(71, "c_fool", "TAROT", "The Fool", 0),
            shop_card(72, "c_magician", "TAROT", "The Magician", 0),
            shop_card(73, "c_hermit", "TAROT", "The Hermit", 0),
            shop_card(74, "c_strength", "TAROT", "Strength", 0),
            shop_card(75, "c_death", "TAROT", "Death", 0),
        ]);
        // The live client exposes `G.GAME.pack_choices` (picks remaining) and
        // the center recorded by the `Card:open` hook.
        state["pack"]["pack_choices"] = json!(2);
        state["pack"]["pack_size"] = json!(5);
        state["pack"]["booster"] = json!({
            "key": "p_arcana_mega_1",
            "name": "Mega Arcana Pack",
            "size": 5,
        });

        let game = parse_gamestate(state).expect("mega pack state should parse");
        let open = game.open_pack.as_ref().expect("open pack contents");
        assert_eq!(open.contents.len(), 5);
        assert_eq!(open.picks_remaining, 2);
        assert_eq!(
            open.description,
            "Choose 2 of 5 Tarot cards to use immediately"
        );

        // After the first pick the client reports one choice left; the pack
        // stays open and can be picked again.
        let mut state = sample_state();
        state["state"] = json!("SMODS_BOOSTER_OPENED");
        state["pack"]["cards"] = json!([
            shop_card(71, "c_fool", "TAROT", "The Fool", 0),
            shop_card(72, "c_magician", "TAROT", "The Magician", 0),
            shop_card(73, "c_hermit", "TAROT", "The Hermit", 0),
            shop_card(74, "c_strength", "TAROT", "Strength", 0),
        ]);
        state["pack"]["pack_choices"] = json!(1);
        state["pack"]["pack_size"] = json!(5);
        state["pack"]["booster"] = json!({
            "key": "p_arcana_mega_1",
            "name": "Mega Arcana Pack",
            "size": 5,
        });
        let game = parse_gamestate(state).expect("mega pack second pick should parse");
        let open = game.open_pack.as_ref().expect("open pack contents");
        assert_eq!(open.picks_remaining, 1);
        assert_eq!(
            open.description,
            "Choose 1 of 4 Tarot cards to use immediately"
        );
    }

    #[test]
    fn infers_mega_picks_from_booster_key_when_choices_are_missing() {
        let mut state = sample_state();
        state["state"] = json!("SMODS_BOOSTER_OPENED");
        state["pack"]["cards"] = json!([
            shop_card(71, "S_A", "DEFAULT", "Ace of Spades", 0),
            shop_card(72, "H_K", "DEFAULT", "King of Hearts", 0),
            shop_card(73, "D_Q", "DEFAULT", "Queen of Diamonds", 0),
            shop_card(74, "C_J", "DEFAULT", "Jack of Clubs", 0),
            shop_card(75, "S_T", "DEFAULT", "Ten of Spades", 0),
        ]);
        state["pack"]["booster"] = json!({
            "key": "p_standard_mega_1",
            "name": "Mega Standard Pack",
            "size": 5,
        });

        let game = parse_gamestate(state).expect("standard mega pack should parse");
        let open = game.open_pack.as_ref().expect("open pack contents");
        assert_eq!(open.picks_remaining, 2);
        assert_eq!(
            open.description,
            "Choose 2 of 5 Playing Cards to add to your deck"
        );
    }

    #[test]
    fn imports_target_bearing_pack_tarots_for_the_targets_flow() {
        let mut state = sample_state();
        state["state"] = json!("SMODS_BOOSTER_OPENED");
        state["pack"]["cards"] = json!([
            shop_card(71, "c_lovers", "TAROT", "The Lovers", 0),
            shop_card(72, "c_hermit", "TAROT", "The Hermit", 0),
        ]);
        state["pack"]["pack_choices"] = json!(1);

        let game = parse_gamestate(state).expect("tarot pack should parse");
        let open = game.open_pack.as_ref().expect("open pack contents");
        // `pick_pack(card, targets)` must supply hand targets for the first
        // card; the second is usable without them.
        match &open.contents[0] {
            PackContent::Tarot(tarot) => {
                assert!(tarot.requires_targets(), "The Lovers takes a target")
            }
            other => panic!("expected a Tarot, got {other:?}"),
        }
        match &open.contents[1] {
            PackContent::Tarot(tarot) => {
                assert!(!tarot.requires_targets(), "The Hermit takes no target")
            }
            other => panic!("expected a Tarot, got {other:?}"),
        }
    }

    #[test]
    fn skips_unknown_shop_items_without_inventing_them() {
        let mut state = sample_state();
        state["state"] = json!("SHOP");
        state["shop"]["cards"] = json!([
            shop_card(80, "j_not_a_joker", "JOKER", "Mystery Joker", 4),
            shop_card(81, "c_not_a_consumable", "TAROT", "Mystery Tarot", 3),
            shop_card(82, "X_9", "DEFAULT", "Mystery Card", 1),
        ]);
        state["vouchers"]["cards"] =
            json!([shop_card(83, "v_not_a_voucher", "VOUCHER", "Mystery", 10)]);
        state["packs"]["cards"] = json!([shop_card(
            84,
            "p_unknown_normal_1",
            "BOOSTER",
            "Mystery Pack",
            4
        )]);

        let game = parse_gamestate(state).expect("unknown shop items should not fail parsing");
        assert!(game.shop.jokers.is_empty());
        assert!(game.shop.consumables.is_empty());
        assert!(game.shop.cards.is_empty());
        assert!(game.shop.vouchers.is_empty());
        assert!(game.shop.packs.is_empty());
    }
}
