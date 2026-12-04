//! Joker effect state, selector effects, and global joker counters.

use balatro_rs::{
    card::{Suit, Value},
    game::Game,
    joker::{JokerEffects, Jokers, Stickers},
};
use balatro_types::joker::{JokerState, SelectorValue};
use log::warn;

use super::cards::{hand_rank_from_name, parse_edition};
use super::gamestate::{CardInfo, GameState};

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
pub(super) fn yorick_discard_total(levels: usize, cycle: usize, remaining: usize) -> usize {
    levels * cycle + cycle.saturating_sub(remaining)
}

/// Seeds the simulator's game-level joker counters from the client's live
/// ability values. `balatro-rs` keeps these outside `JokerState` because they
/// are shared run/round state, while the client exposes only the resulting
/// numbers (not the counters), so they must be inverted back out.
pub(super) fn seed_global_joker_counters(game: &mut Game, obs: &GameState) {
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

/// Parse the live "Currently +N" suffix from a dynamic Joker's display text.
/// Some clients expose the accumulated value only in `value.effect`, while
/// `state.ability` stays at the base value.
fn current_effect_number(effect: &str) -> Option<f32> {
    let tail = effect.split("Currently ").nth(1)?;
    let token: String = tail
        .chars()
        .skip_while(|ch| ch.is_whitespace() || *ch == '+' || *ch == '$')
        .take_while(|ch| ch.is_ascii_digit() || *ch == '.' || *ch == '-')
        .collect();
    token.parse().ok()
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
            // Some clients leave `ability.mult` at 0 and expose the
            // accumulated value only in the display text, e.g.
            // "+1 Mult per Tarot card used this run (Currently +7)".
            if let Some(value) = ability_number(ability, &["mult"]) {
                state.counter = value;
            }
            if state.counter == 0.0
                && let Some(effect) = info.value.effect.as_deref()
                && let Some(value) = current_effect_number(effect)
            {
                state.counter = value;
            }
            if let Some(value) = ability_number(ability, &["extra"]) {
                state.aux = value;
            }
            // A zero counter is ambiguous only when the payload has no
            // display value. Surface a stale exporter/client instead of
            // silently scoring Fortune Teller as +0.
            if info.key == "j_fortune_teller"
                && state.counter == 0.0
                && !info
                    .value
                    .effect
                    .as_deref()
                    .is_some_and(|effect| effect.contains("Currently"))
            {
                warn!(
                    "Fortune Teller current Mult is missing; rebuild/reload the balatrobot exporter or expose value.effect"
                );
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

pub(super) fn parse_joker(info: &CardInfo) -> Option<Jokers> {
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
