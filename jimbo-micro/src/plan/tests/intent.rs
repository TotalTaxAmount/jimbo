use balatro_rs::{
    card::{Card, Suit, Value},
    stage::Stage,
};

use super::*;
use crate::test_support::*;
use crate::*;

#[test]
fn clear_and_farm_intents_return_valid_plans() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let mut game = deterministic_game();
    game.required_score_override = Some(40.0);
    game.discards_remaining = 2;

    for intent in [BlindIntent::Clear, BlindIntent::Farm { risk_floor: 0.5 }] {
        let plan = micro.decide_with_intent(&game, intent);
        apply_micro_plan(&game, &plan)
            .unwrap_or_else(|error| panic!("{intent:?} produced an invalid plan: {error}"));
    }
}

#[test]
fn setup_play_uses_exactly_one_card() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let mut game = deterministic_game();
    game.required_score_override = Some(99_999.0);
    game.discards_remaining = 2;
    let plays = game.plays;

    let plan = micro.decide_with_intent(
        &game,
        BlindIntent::Setup {
            play_count: 1,
            discard_count: 0,
        },
    );
    assert!(matches!(plan.action, Action::Play));
    assert_eq!(plan.play_count, 1);
    assert_eq!(plan.fallback_play.len(), 1);

    let applied = apply_micro_plan(&game, &plan).expect("valid one-card setup play");
    assert!(matches!(applied.game.stage, Stage::Blind(_)));
    assert_eq!(applied.game.plays, plays - 1);
}

#[test]
fn setup_discard_uses_exactly_one_lowest_value_card() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let hand = vec![
        Card::new(Value::Nine, Suit::Heart),
        Card::new(Value::Two, Suit::Club),
        Card::new(Value::King, Suit::Spade),
        Card::new(Value::Five, Suit::Diamond),
        Card::new(Value::Jack, Suit::Heart),
    ];
    let mut game = game_with(hand, Vec::new());
    game.deck = deterministic_game().deck;
    game.required_score_override = Some(99_999.0);
    game.discards_remaining = 2;
    let discards = game.discards_remaining;
    let two = game
        .available
        .cards()
        .iter()
        .position(|card| card.value == Value::Two)
        .expect("two of clubs in hand");

    let plan = micro.decide_with_intent(
        &game,
        BlindIntent::Setup {
            play_count: 0,
            discard_count: 1,
        },
    );
    match &plan.action {
        Action::Discard(indices) => assert_eq!(indices, &vec![two]),
        Action::Play => panic!("setup discard returned a play"),
    }

    let applied = apply_micro_plan(&game, &plan).expect("valid one-card setup discard");
    assert_eq!(applied.game.discards_remaining, discards - 1);
}

#[test]
fn setup_zero_counts_falls_back_to_clear() {
    let micro = economy_micro();
    let mut game = deterministic_game();
    game.required_score_override = Some(40.0);
    game.discards_remaining = 2;

    let setup = micro.decide_with_intent(
        &game,
        BlindIntent::Setup {
            play_count: 0,
            discard_count: 0,
        },
    );
    let clear = micro.decide_with_intent(&game, BlindIntent::Clear);
    assert_eq!(plan_signature(&setup), plan_signature(&clear));
}

#[test]
fn dig_never_discards_when_none_remain() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let mut game = dig_game();
    game.discards_remaining = 0;

    let plan = micro.decide_with_intent(
        &game,
        BlindIntent::Dig {
            risk_floor: 0.0,
            max_discards: 3,
            max_hands: 2,
        },
    );
    assert!(
        matches!(plan.action, Action::Play),
        "dig must not emit an illegal discard with zero discards left"
    );
    apply_micro_plan(&game, &plan).expect("valid dig fallback play");
}

#[test]
fn dig_respects_the_risk_floor() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let game = dig_game();

    // Neither play nor discard can reach 99,999 in this state, so the
    // rollout clear probability is 0.
    let reckless = micro.decide_with_intent(
        &game,
        BlindIntent::Dig {
            risk_floor: 0.0,
            max_discards: 1,
            max_hands: 3,
        },
    );
    assert!(
        matches!(&reckless.action, Action::Discard(indices) if indices.len() == 1),
        "a zero floor should allow a low-value discard"
    );
    apply_micro_plan(&game, &reckless).expect("valid dig discard plan");

    let cautious = micro.decide_with_intent(
        &game,
        BlindIntent::Dig {
            risk_floor: 1.0,
            max_discards: 1,
            max_hands: 3,
        },
    );
    assert!(
        matches!(cautious.action, Action::Play),
        "a p_clear of 0 cannot satisfy a 1.0 risk floor"
    );
    let p = cautious
        .p_clear
        .expect("dig play reports its rollout p_clear");
    assert!(p < 1.0);
    apply_micro_plan(&game, &cautious).expect("valid dig play plan");
}

#[test]
fn intent_decisions_are_deterministic() {
    let micro = economy_micro();
    let mut game = deterministic_game();
    game.required_score_override = Some(40.0);
    game.discards_remaining = 2;

    for intent in [
        BlindIntent::Clear,
        BlindIntent::Farm { risk_floor: 0.25 },
        BlindIntent::Setup {
            play_count: 1,
            discard_count: 0,
        },
    ] {
        let first = micro.decide_with_intent(&game, intent);
        let second = micro.decide_with_intent(&game, intent);
        assert_eq!(
            plan_signature(&first),
            plan_signature(&second),
            "intent {intent:?} was not deterministic"
        );
    }
}

#[test]
fn exhausted_discards_never_choose_a_discard() {
    let hand = vec![
        Card::new(Value::Two, Suit::Heart),
        Card::new(Value::Five, Suit::Club),
        Card::new(Value::Nine, Suit::Spade),
        Card::new(Value::Jack, Suit::Diamond),
        Card::new(Value::King, Suit::Heart),
    ];
    let mut game = game_with(hand, Vec::new());
    game.discards_remaining = 0;

    let plan = economy_micro().decide(&game);
    assert!(
        matches!(plan.action, Action::Play),
        "a zero-discard state must produce a play plan, never an illegal discard"
    );
}
