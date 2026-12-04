//! Typed subset of the BalatroBot gamestate, plus conversion into the
//! balatro-rs `Game` used for simulation and scoring.

use std::collections::HashSet;
use std::error::Error;

use balatro_rs::{
    available::Available,
    card::Card,
    config::Config,
    deck::Deck,
    game::Game,
    joker::Jokers,
    rank::HandRank,
    stage::{Blind, Stage},
};
use balatro_types::{BossBlind, DeckVariant};
use log::{debug, warn};
use strum::IntoEnumIterator;

mod cards;
mod gamestate;
mod jokers;
mod packs;
mod shop;

pub use gamestate::{
    ActiveBlind, Area, BlindInfo, Blinds, CardCost, CardInfo, CardState, CardValue, GameState,
    HandInfo, Modifier, RoundInfo, TagInfo,
};
pub use packs::BoosterInfo;

use cards::{
    detect_glass_mult, hand_rank, hand_rank_from_name, most_played_this_round, parse_consumable,
    parse_playing_card, planetarium, played_this_round,
};
use gamestate::{
    ante, blind_from_client, boss_from_key, boss_from_name, current_blind, current_target,
    deck_variant_from_client, select_blind, stage_for, stake_from_client, tag_from_client,
    tag_instance,
};
use jokers::{parse_joker, seed_global_joker_counters};
use shop::{import_shop, parse_vouchers};

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Parse a raw gamestate response into a simulator `Game`.
pub fn parse_gamestate(raw: serde_json::Value) -> Result<Game> {
    let observation: GameState = serde_json::from_value(raw)?;
    Ok(build_game(observation))
}

fn build_game(obs: GameState) -> Game {
    let deck_variant = deck_variant_from_client(obs.deck.as_deref());
    let stake = stake_from_client(obs.stake.as_deref());
    let is_green = deck_variant == DeckVariant::Green;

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

    // This is a live mid-run import: record the selected deck/stake after
    // construction so `Game::new` does not apply its starting resources
    // (money, vouchers, consumables, slots) or replace the starting deck with
    // a fresh variant deck. The observed cards are imported below.
    game.config.deck = deck_variant;
    game.config.stake = stake;
    game.deck_variant = deck_variant;
    game.stake = stake;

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
    // Run-level Tarot usage is authoritative for Fortune Teller. Prefer the
    // structured counter over the display-text fallback in `parse_joker`.
    let tarots_used = obs
        .consumeable_usage_total
        .get("tarot")
        .copied()
        .unwrap_or(0);
    game.tarots_used = tarots_used;
    if tarots_used > 0 {
        for joker in game.jokers.iter_mut() {
            if joker.id() == "j_fortune_teller" {
                let mut state = joker.state();
                state.counter = tarots_used as f32;
                joker.set_state(state);
            }
        }
    }
    // `Game::joker_slots()` adds the deck delta on top of `config.joker_slots`.
    // The client limit is already the effective total, so derive the baseline
    // back out while keeping the Red-deck baseline floor.
    let joker_slots_observed = obs.jokers.limit.max(game.jokers.len());
    let joker_slots_baseline = (5isize + game.config.deck_joker_slot_delta()).max(1) as usize;
    game.config.joker_slots = (joker_slots_observed.max(joker_slots_baseline) as isize
        - game.config.deck_joker_slot_delta())
    .max(0) as usize;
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

    // `Game::{hand_size, plays_per_round, discards_per_round}` add deck,
    // stake, voucher, and joker modifiers. The client reports effective
    // totals, so derive the base values by subtracting the known modifiers.
    let manacle =
        if game.blind == Some(Blind::Boss) && game.current_boss == Some(BossBlind::Manacle) {
            1
        } else {
            0
        };
    let hand_base = (obs.hand.limit as isize + manacle)
        - game.config.deck_hand_size_delta()
        - game.vouchers.hand_size_bonus() as isize
        - game.joker_hand_delta();
    game.config.available = hand_base.max(0) as usize;
    let plays_observed = (obs.round.hands_left + obs.round.hands_played) as isize;
    let plays_base = plays_observed
        - game.config.deck_play_delta()
        - game.vouchers.hands_delta()
        - game.joker_play_delta();
    game.config.plays = plays_base.max(1) as usize;
    let discards_observed = (obs.round.discards_left + obs.round.discards_used) as isize;
    let discards_base = discards_observed
        - game.config.deck_discard_delta()
        - game.config.stake_discard_delta()
        - game.vouchers.discards_delta()
        - game.joker_discard_delta();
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

#[cfg(test)]
mod tests;
