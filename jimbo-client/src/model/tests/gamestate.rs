//! Gamestate, stage, blind, round, hand, and tag parsing.

use super::*;

use balatro_types::{DeckVariant, Stake};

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

fn parse_variants(deck: serde_json::Value, stake: serde_json::Value) -> (DeckVariant, Stake) {
    let mut state = sample_state();
    state["deck"] = deck;
    state["stake"] = stake;
    let game = parse_gamestate(state).expect("deck/stake state should parse");
    (game.deck_variant, game.stake)
}

#[test]
fn parses_client_deck_and_stake_enums() {
    assert_eq!(
        parse_variants(json!("RED"), json!("WHITE")),
        (DeckVariant::Red, Stake::White)
    );
}

#[test]
fn parses_save_ids_canonical_names_and_numeric_values() {
    // Deck save id and stake canonical short name.
    assert_eq!(
        parse_variants(json!("b_blue"), json!("Blue")),
        (DeckVariant::Blue, Stake::Blue)
    );
    // Deck canonical short name and stake client enum.
    assert_eq!(
        parse_variants(json!("Blue"), json!("GOLD")),
        (DeckVariant::Blue, Stake::Gold)
    );
    assert_eq!(
        parse_variants(json!("b_red"), json!("Gold Stake")),
        (DeckVariant::Red, Stake::Gold)
    );
    // Canonical full deck name and save-file stake integer.
    assert_eq!(
        parse_variants(json!("Red Deck"), json!("8")),
        (DeckVariant::Red, Stake::Gold)
    );
    // 1-based deck ordinals match the selection screen order.
    assert_eq!(
        parse_variants(json!("15"), json!("1")),
        (DeckVariant::Erratic, Stake::White)
    );
}

#[test]
fn missing_deck_and_stake_default_to_red_and_white() {
    let mut state = sample_state();
    let object = state.as_object_mut().expect("sample state is an object");
    assert!(object.remove("deck").is_some());
    assert!(object.remove("stake").is_some());

    let game = parse_gamestate(state).expect("legacy state should parse");
    assert_eq!(game.deck_variant, DeckVariant::Red);
    assert_eq!(game.config.deck, DeckVariant::Red);
    assert_eq!(game.stake, Stake::White);
    assert_eq!(game.config.stake, Stake::White);
}

#[test]
fn unknown_deck_and_stake_values_fall_back_without_panicking() {
    for deck in ["PURPLE_DECK", "not-a-deck", "999", ""] {
        for stake in ["NOT_A_STAKE", "silver", "99", ""] {
            let (parsed_deck, parsed_stake) = parse_variants(json!(deck), json!(stake));
            assert_eq!(parsed_deck, DeckVariant::Red, "deck {deck:?}");
            assert_eq!(parsed_stake, Stake::White, "stake {stake:?}");
        }
    }

    assert_eq!(
        parse_variants(json!(null), json!(null)),
        (DeckVariant::Red, Stake::White)
    );
}

#[test]
fn imported_game_exposes_selected_deck_and_stake() {
    let mut state = sample_state();
    state["deck"] = json!("b_blue");
    state["stake"] = json!("GOLD");

    let game = parse_gamestate(state).expect("deck/stake state should parse");
    assert_eq!(game.deck_variant, DeckVariant::Blue);
    assert_eq!(game.config.deck, DeckVariant::Blue);
    assert_eq!(game.stake, Stake::Gold);
    assert_eq!(game.config.stake, Stake::Gold);
}

#[test]
fn live_import_keeps_reported_cards_and_money() {
    // Yellow Deck starts with an extra $10; a live import must not apply it
    // or rebuild the deck from the variant.
    let mut state = sample_state();
    state["deck"] = json!("YELLOW");
    state["stake"] = json!("WHITE");

    let game = parse_gamestate(state).expect("deck/stake state should parse");
    assert_eq!(game.deck_variant, DeckVariant::Yellow);
    assert_eq!(game.money, 12);
    assert_eq!(game.deck.cards().len(), 3);
}

#[test]
fn derived_limits_keep_observed_totals_for_deck_and_stake() {
    // Blue Deck: one extra hand (5 total) and the usual non-Red 3 discards.
    let mut state = sample_state();
    state["deck"] = json!("BLUE");
    state["stake"] = json!("WHITE");
    state["round"]["hands_left"] = json!(4);
    state["round"]["hands_played"] = json!(1);
    state["round"]["discards_left"] = json!(2);
    state["round"]["discards_used"] = json!(1);
    let game = parse_gamestate(state.clone()).expect("blue deck state should parse");
    assert_eq!(game.plays_per_round(), 5);
    assert_eq!(game.hand_size(), 8);
    assert_eq!(game.discards_per_round(), 3);

    // Painted Deck (+2 hand size, -1 Joker slot) on Blue Stake (-1 discard).
    state["deck"] = json!("PAINTED");
    state["stake"] = json!("BLUE");
    state["hand"]["limit"] = json!(10);
    state["round"]["discards_left"] = json!(1);
    state["round"]["discards_used"] = json!(1);
    let game = parse_gamestate(state.clone()).expect("painted/blue state should parse");
    assert_eq!(game.hand_size(), 10);
    assert_eq!(game.discards_per_round(), 2);

    // Black Deck's +1 Joker slot must not be added twice.
    state["deck"] = json!("BLACK");
    state["stake"] = json!("WHITE");
    state["jokers"]["limit"] = json!(6);
    let game = parse_gamestate(state).expect("black deck state should parse");
    assert_eq!(game.joker_slots(), 6);
}
