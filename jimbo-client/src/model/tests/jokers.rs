//! Joker state, selectors, global counters, debuffs, and stickers.

use super::*;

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
fn imports_fortune_teller_from_consumeable_usage_total() {
    let mut state = sample_state();
    state["jokers"]["cards"][0]["key"] = json!("j_fortune_teller");
    state["jokers"]["cards"][0]["label"] = json!("Fortune Teller");
    state["jokers"]["cards"][0]["state"] = json!({
        "ability": { "mult": 0, "extra": 1 }
    });
    state["consumeable_usage_total"] = json!({ "tarot": 7, "planet": 2 });

    let game = parse_gamestate(state).expect("Fortune Teller state should parse");
    assert_eq!(game.tarots_used, 7);
    assert!((game.jokers[0].state().counter - 7.0).abs() < 1e-6);
}

#[test]
fn imports_fortune_teller_current_mult_from_display_text() {
    let mut state = sample_state();
    state["jokers"]["cards"][0]["key"] = json!("j_fortune_teller");
    state["jokers"]["cards"][0]["label"] = json!("Fortune Teller");
    state["jokers"]["cards"][0]["value"] = json!({
        "effect": "+1 Mult per Tarot card used this run (Currently +7)"
    });
    state["jokers"]["cards"][0]["state"] = json!({
        "ability": { "mult": 0, "extra": 1 }
    });

    let game = parse_gamestate(state).expect("Fortune Teller state should parse");
    assert!((game.jokers[0].state().counter - 7.0).abs() < 1e-6);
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
