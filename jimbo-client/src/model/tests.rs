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

fn joker_card(id: usize, key: &str, label: &str, ability: serde_json::Value) -> serde_json::Value {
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
