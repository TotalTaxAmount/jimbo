use balatro_rs::{
    card::{Card, Suit, Value},
    hand::SelectHand,
    rank::HandRank,
    stage::{Blind, Stage},
};

use super::*;
use crate::Action;
use crate::test_support::*;
use crate::*;

#[test]
fn mouth_excludes_disallowed_hand_types_from_search() {
    use balatro_types::BossBlind;

    let hand = vec![
        Card::new(Value::Ace, Suit::Heart),
        Card::new(Value::Ace, Suit::Diamond),
        Card::new(Value::Ace, Suit::Club),
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Two, Suit::Heart),
    ];
    let mut game = game_with(hand.clone(), Vec::new());
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(BossBlind::Mouth);
    game.mouth_only_hand = Some(HandRank::OnePair);

    let generator = CandidateGenerator::new();
    let candidates = generator.enumerate_set(&game, &hand, None).candidates;
    assert!(!candidates.is_empty());
    for candidate in &candidates {
        let cards: Vec<Card> = candidate.indices.iter().map(|index| hand[*index]).collect();
        let made = SelectHand::new(cards)
            .best_hand_with_rules(game.hand_rules())
            .expect("legal selection");
        assert!(!game.hand_debuffs(made.rank));
    }
}

#[test]
fn cerulean_bell_play_candidates_always_include_the_forced_card() {
    use balatro_types::BossBlind;

    let hand = vec![
        Card::new(Value::Ace, Suit::Heart),
        Card::new(Value::King, Suit::Diamond),
        Card::new(Value::Queen, Suit::Club),
        Card::new(Value::Jack, Suit::Spade),
        Card::new(Value::Ten, Suit::Heart),
    ];
    let mut game = game_with(hand.clone(), Vec::new());
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(BossBlind::CeruleanBell);
    let forced = hand[2].id;
    game.set_forced_card_id(forced);

    let generator = CandidateGenerator::new();
    let candidates = generator.enumerate_set(&game, &hand, None).candidates;
    assert!(!candidates.is_empty());
    for candidate in &candidates {
        assert!(
            candidate.indices.contains(&2),
            "play candidate {:?} omits the forced card",
            candidate.indices
        );
    }
}

#[test]
fn eye_excludes_repeated_hand_types_from_search() {
    use balatro_types::BossBlind;

    let hand = vec![
        Card::new(Value::Ace, Suit::Heart),
        Card::new(Value::Ace, Suit::Diamond),
        Card::new(Value::Eight, Suit::Club),
        Card::new(Value::Eight, Suit::Spade),
        Card::new(Value::Three, Suit::Heart),
    ];
    let mut game = game_with(hand.clone(), Vec::new());
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(BossBlind::Eye);
    game.set_hand_ranks_played_this_round([HandRank::TwoPair].into_iter().collect());

    let generator = CandidateGenerator::new();
    let candidates = generator.enumerate_set(&game, &hand, None).candidates;
    assert!(!candidates.is_empty());
    for candidate in &candidates {
        let cards: Vec<Card> = candidate.indices.iter().map(|index| hand[*index]).collect();
        let made = SelectHand::new(cards)
            .best_hand_with_rules(game.hand_rules())
            .expect("legal selection");
        assert!(!game.hand_debuffs(made.rank));
        assert_ne!(made.rank.scoring_rank(), HandRank::TwoPair);
    }
}

#[test]
fn clears_when_pair_can_clear() {
    let king1 = Card::new(Value::King, Suit::Heart);
    let king2 = Card::new(Value::King, Suit::Diamond);
    let mut game = game_with(vec![king1, king2], Vec::new());
    game.required_score_override = Some(10.0);
    game.blind = Some(Blind::Small);

    let plan = Micro::new().decide(&game);

    assert!(plan.p_clear.unwrap_or(0.0) > 0.9);
    assert!(matches!(plan.action, Action::Play));
    assert!(plan.predicted.is_some());
}

#[test]
fn immediate_clear_never_discards_a_winning_hand() {
    let king1 = Card::new(Value::King, Suit::Heart);
    let king2 = Card::new(Value::King, Suit::Diamond);
    let mut game = game_with(vec![king1, king2], Vec::new());
    game.required_score_override = Some(10.0);
    game.blind = Some(Blind::Small);
    game.discards_remaining = 4;

    let plan = Micro::new().decide(&game);

    assert!(matches!(plan.action, Action::Play));
    assert_eq!(plan.p_clear, Some(1.0));
    // $3 base + 3 unused hands (the pair clears on this play).
    assert_eq!(plan.expected_cash, Some(6.0));
}

#[test]
fn psychic_boss_prefers_a_five_card_play() {
    use balatro_types::BossBlind;

    let mut game = game_with(
        vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Diamond),
            Card::new(Value::King, Suit::Club),
            Card::new(Value::Two, Suit::Spade),
            Card::new(Value::Three, Suit::Heart),
        ],
        Vec::new(),
    );
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(BossBlind::Psychic);
    game.required_score_override = Some(10.0);

    let plan = Micro::new().decide(&game);

    // A four-card three-of-a-kind would clear under the old model; The
    // Psychic zeroes it, so the planner must play all five cards.
    assert_eq!(plan.play_count, 5);
    assert_eq!(plan.p_clear, Some(1.0));
}
