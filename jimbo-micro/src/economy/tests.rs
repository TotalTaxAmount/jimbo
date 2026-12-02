use std::collections::HashSet;

use balatro_rs::{
    card::{Card, Enhancement, Suit, Value},
    deck::Deck,
    joker::Jokers,
    rank::HandRank,
    stage::Blind,
};

use super::*;
use crate::economy::farm_rank_allowed;
use crate::test_support::*;
use crate::*;

#[test]
fn farms_money_hands_before_clearing() {
    use balatro_rs::joker::GoldenTicket;

    let mut cards = vec![
        Card::new(Value::Ace, Suit::Spade),
        Card::new(Value::King, Suit::Spade),
        Card::new(Value::Queen, Suit::Spade),
        Card::new(Value::Jack, Suit::Spade),
        Card::new(Value::Ten, Suit::Spade),
    ];
    for (value, suit) in [
        (Value::Two, Suit::Heart),
        (Value::Three, Suit::Club),
        (Value::Four, Suit::Diamond),
    ] {
        let mut card = Card::new(value, suit);
        card.enhancement = Some(Enhancement::Gold);
        cards.push(card);
    }
    let mut game = game_with(
        cards,
        vec![
            Jokers::GoldenTicket(GoldenTicket::default()),
            Jokers::Splash(balatro_rs::joker::Splash::default()),
        ],
    );
    game.required_score_override = Some(100.0);
    game.plays = 5;
    game.blind = Some(Blind::Small);

    let plan = economy_micro().decide(&game);
    assert!(matches!(plan.action, Action::Play));
    assert_eq!(plan.play_count, 3, "play the three Gold cards");
    assert!(
        plan.predicted.as_ref().unwrap().score < 100.0,
        "farm hand must stay below the blind target"
    );
    assert_eq!(plan.p_clear, Some(1.0));
}

#[test]
fn farms_two_hands_when_the_deck_provides_more_gold() {
    use balatro_rs::joker::GoldenTicket;

    let mut cards = vec![
        Card::new(Value::Ace, Suit::Spade),
        Card::new(Value::King, Suit::Spade),
        Card::new(Value::Queen, Suit::Spade),
        Card::new(Value::Jack, Suit::Spade),
        Card::new(Value::Ten, Suit::Spade),
    ];
    for (value, suit) in [
        (Value::Two, Suit::Heart),
        (Value::Three, Suit::Club),
        (Value::Four, Suit::Diamond),
    ] {
        let mut card = Card::new(value, suit);
        card.enhancement = Some(Enhancement::Gold);
        cards.push(card);
    }
    let mut game = game_with(
        cards,
        vec![
            Jokers::GoldenTicket(GoldenTicket::default()),
            Jokers::Splash(balatro_rs::joker::Splash::default()),
        ],
    );
    game.required_score_override = Some(100.0);
    game.plays = 5;
    game.blind = Some(Blind::Small);

    let mut draws = Vec::new();
    for (value, suit) in [
        (Value::Five, Suit::Heart),
        (Value::Six, Suit::Club),
        (Value::Seven, Suit::Diamond),
    ] {
        let mut card = Card::new(value, suit);
        card.enhancement = Some(Enhancement::Gold);
        draws.push(card);
    }
    game.deck = Deck::from_cards(draws);

    let plan = economy_micro().decide(&game);
    assert!(matches!(plan.action, Action::Play));
    assert_eq!(plan.play_count, 3, "play the three Gold cards");
    assert!(
        plan.predicted.as_ref().unwrap().score < 100.0,
        "farm hand must stay below the blind target"
    );
    assert_eq!(plan.p_clear, Some(1.0));
    // One farm is worth about $20; two farms are worth about $33.
    assert!(
        plan.expected_cash.unwrap_or(0.0) >= 30.0,
        "expected cash {:?} should reflect a two-hand farm",
        plan.expected_cash
    );
}

#[test]
fn farm_rank_rules_keep_the_finisher_legal() {
    use balatro_types::BossBlind;

    let mut game = game_with(Vec::new(), Vec::new());
    game.blind = Some(Blind::Boss);

    game.current_boss = Some(BossBlind::Eye);
    assert!(!farm_rank_allowed(
        &game,
        HandRank::TwoPair,
        Some(HandRank::TwoPair)
    ));
    assert!(farm_rank_allowed(
        &game,
        HandRank::Flush,
        Some(HandRank::TwoPair)
    ));

    // An unlocked Mouth locks the first played type, so the farm must use
    // the finisher's type.
    game.current_boss = Some(BossBlind::Mouth);
    game.mouth_only_hand = None;
    assert!(farm_rank_allowed(
        &game,
        HandRank::TwoPair,
        Some(HandRank::TwoPair)
    ));
    assert!(!farm_rank_allowed(
        &game,
        HandRank::Flush,
        Some(HandRank::TwoPair)
    ));
}

#[test]
fn best_farm_play_stays_below_target_and_avoids_reserve() {
    use balatro_rs::joker::GoldenTicket;

    let mut cards = vec![
        Card::new(Value::King, Suit::Spade),
        Card::new(Value::King, Suit::Heart),
    ];
    for (value, suit) in [
        (Value::Two, Suit::Heart),
        (Value::Three, Suit::Club),
        (Value::Four, Suit::Diamond),
    ] {
        let mut card = Card::new(value, suit);
        card.enhancement = Some(Enhancement::Gold);
        cards.push(card);
    }
    let mut game = game_with(
        cards.clone(),
        vec![
            Jokers::GoldenTicket(GoldenTicket::default()),
            Jokers::Splash(balatro_rs::joker::Splash::default()),
        ],
    );
    game.required_score_override = Some(100.0);

    let reserve: HashSet<usize> = cards[..2].iter().map(|card| card.id).collect();
    let farm = CandidateGenerator::new()
        .best_farm_play(&game, &cards, &reserve, Some(HandRank::OnePair))
        .expect("a farm hand");

    assert!(game.score + farm.evaluation.max_score < 100.0);
    assert!(
        !farm
            .indices
            .iter()
            .any(|index| reserve.contains(&cards[*index].id))
    );
    assert_eq!(farm.indices.len(), 3, "play the three Gold cards");
}

#[test]
fn discards_for_gold_only_when_it_pays() {
    let mut cards = vec![
        Card::new(Value::Ace, Suit::Spade),
        Card::new(Value::King, Suit::Spade),
        Card::new(Value::Queen, Suit::Spade),
        Card::new(Value::Jack, Suit::Spade),
        Card::new(Value::Ten, Suit::Spade),
    ];
    let mut held_gold = Card::new(Value::Two, Suit::Heart);
    held_gold.enhancement = Some(Enhancement::Gold);
    cards.push(held_gold);
    cards.push(Card::new(Value::Five, Suit::Club));
    cards.push(Card::new(Value::Six, Suit::Diamond));
    let mut game = game_with(cards, Vec::new());
    game.required_score_override = Some(100.0);
    game.plays = 5;
    game.blind = Some(Blind::Small);
    game.config.discards = 4;
    game.discards_remaining = 4;
    let mut drawn_gold = Card::new(Value::Nine, Suit::Spade);
    drawn_gold.enhancement = Some(Enhancement::Gold);
    game.deck = Deck::from_cards(vec![drawn_gold, Card::new(Value::Seven, Suit::Club)]);

    let plan = economy_micro().decide(&game);
    assert!(
        matches!(plan.action, Action::Discard(_)),
        "dig for the Gold card when the finisher is safe"
    );
    assert_eq!(plan.p_clear, Some(1.0));
}

#[test]
fn does_not_discard_without_an_economy_source() {
    let cards = vec![
        Card::new(Value::Ace, Suit::Spade),
        Card::new(Value::King, Suit::Spade),
        Card::new(Value::Queen, Suit::Spade),
        Card::new(Value::Jack, Suit::Spade),
        Card::new(Value::Ten, Suit::Spade),
        Card::new(Value::Two, Suit::Heart),
        Card::new(Value::Five, Suit::Club),
        Card::new(Value::Six, Suit::Diamond),
    ];
    let mut game = game_with(cards, Vec::new());
    game.required_score_override = Some(100.0);
    game.plays = 5;
    game.blind = Some(Blind::Small);
    game.config.discards = 4;
    game.discards_remaining = 4;
    game.deck = Deck::from_cards(vec![
        Card::new(Value::Nine, Suit::Spade),
        Card::new(Value::Seven, Suit::Club),
    ]);

    let plan = economy_micro().decide(&game);
    assert!(
        matches!(plan.action, Action::Play) && plan.play_count == 5,
        "no random discard without a Gold/discard-economy source"
    );
}
