//! Shared JSON fixtures and builders for the model parsing tests.

use super::*;

pub(crate) fn card(id: usize, key: &str) -> serde_json::Value {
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

pub(crate) fn shop_card(
    id: usize,
    key: &str,
    set: &str,
    label: &str,
    buy: i64,
) -> serde_json::Value {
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

pub(crate) fn sample_state() -> serde_json::Value {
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
pub(crate) fn activate_crimson_heart(state: &mut serde_json::Value) {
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

pub(crate) fn joker_card(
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
pub(crate) fn ace_high_score(state: serde_json::Value) -> f64 {
    let mut game = parse_gamestate(state).expect("state should parse");
    let hand = balatro_rs::hand::SelectHand::new(vec![Card::new(Value::Ace, Suit::Heart)])
        .best_hand()
        .expect("ace high hand");
    game.calc_score(hand)
}
