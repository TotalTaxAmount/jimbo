use balatro_rs::{
    card::{Card, Enhancement, Suit, Value},
    deck::Deck,
    joker::Jokers,
    stage::Blind,
};
use rand::{SeedableRng, seq::SliceRandom};

use super::*;
use crate::WORLD_DOMAIN;
use crate::test_support::*;
use crate::worlds::splitmix64;
use crate::*;

#[test]
fn world_shuffles_are_deterministic_per_state() {
    let micro = Micro::new();
    let game = deterministic_game();

    let first = world_ids(&micro.rollout_worlds(&game, None));
    let second = world_ids(&micro.rollout_worlds(&game, None));
    assert_eq!(first, second);
    assert_eq!(first.len(), micro.worlds);

    let mut other = game.clone();
    other.score += 1.0;
    assert_ne!(first, world_ids(&micro.rollout_worlds(&other, None)));

    let mut shuffled = first[0].clone();
    shuffled.sort_unstable();
    let mut deck: Vec<usize> = game.deck.cards().iter().map(|card| card.id).collect();
    deck.sort_unstable();
    assert_eq!(shuffled, deck);
}

/// Visible hands keep the draw-pile-only worlds: no belief hand is paired
/// and every deck is the exact seeded shuffle the old path produced.
#[test]
fn visible_rollout_worlds_leave_the_hand_visible() {
    let micro = Micro::new();
    let game = deterministic_game();

    let base = micro.world_base_seed(&game);
    let worlds = micro.rollout_worlds(&game, None);
    assert_eq!(worlds.len(), micro.worlds);
    for (trial, world) in worlds.iter().enumerate() {
        assert!(world.hand.is_none(), "visible hands must not sample a hand");
        let mut rng =
            rand::rngs::StdRng::seed_from_u64(splitmix64(base ^ WORLD_DOMAIN ^ trial as u64));
        let mut deck = game.deck.cards();
        deck.shuffle(&mut rng);
        assert_eq!(world.deck, deck);
    }
}

#[test]
fn decide_is_reproducible_for_a_fixed_seed() {
    let micro = Micro::new();
    let mut game = deterministic_game();
    game.required_score_override = Some(40.0);
    game.discards_remaining = 2;

    let first = micro.decide(&game);
    let second = micro.decide(&game);

    assert_eq!(first.play_count, second.play_count);
    assert_eq!(first.fallback_play, second.fallback_play);
    assert_eq!(first.p_clear, second.p_clear);
    assert_eq!(first.expected_cash, second.expected_cash);
    match (&first.action, &second.action) {
        (Action::Play, Action::Play) => {}
        (Action::Discard(left), Action::Discard(right)) => assert_eq!(left, right),
        _ => panic!("action kind changed between runs"),
    }
}

#[test]
fn parallel_worlds_match_serial_results() {
    let serial = MicroConfig {
        parallel: false,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        joint_max_evals: Some(200),
        worlds: 4,
        ..MicroConfig::default()
    };
    let parallel = MicroConfig {
        parallel: true,
        ..serial.clone()
    };

    let mut game = deterministic_game();
    game.required_score_override = Some(40.0);
    game.discards_remaining = 2;

    let serial_plan = Micro::with_config(serial).decide(&game);
    let parallel_plan = Micro::with_config(parallel.clone()).decide(&game);
    let repeated = Micro::with_config(parallel).decide(&game);

    assert_eq!(plan_signature(&serial_plan), plan_signature(&parallel_plan));
    assert_eq!(plan_signature(&parallel_plan), plan_signature(&repeated));
}

#[test]
fn fast_scoring_preserves_the_plan_on_independent_probabilities() {
    use balatro_rs::joker::{Bloodstone, Misprint};

    let mut first = Card::new(Value::King, Suit::Heart);
    first.enhancement = Some(Enhancement::Lucky);
    let mut second = Card::new(Value::King, Suit::Diamond);
    second.enhancement = Some(Enhancement::Lucky);
    let hand = vec![
        first,
        second,
        Card::new(Value::Queen, Suit::Club),
        Card::new(Value::Jack, Suit::Diamond),
        Card::new(Value::Nine, Suit::Spade),
    ];
    let mut game = game_with(
        hand,
        vec![
            Jokers::Bloodstone(Bloodstone::default()),
            Jokers::Misprint(Misprint::default()),
        ],
    );
    game.blind = Some(Blind::Small);
    game.required_score_override = Some(50_000.0);
    game.discards_remaining = 1;
    game.deck = Deck::from_cards(vec![
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Three, Suit::Spade),
        Card::new(Value::Four, Suit::Spade),
        Card::new(Value::Five, Suit::Spade),
        Card::new(Value::Six, Suit::Spade),
        Card::new(Value::Seven, Suit::Spade),
    ]);

    let base = MicroConfig {
        parallel: false,
        worlds: 2,
        recursive_depth: 0,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        joint_max_evals: Some(200),
        top_plays: 4,
        joint_candidates: 2,
        rank_candidates: 1,
        root_candidates: 3,
        next_rank_actions: 0,
        fast_scoring: true,
        ..MicroConfig::default()
    };
    let fast = Micro::with_config(base.clone()).decide(&game);
    let exact = Micro::with_config(MicroConfig {
        fast_scoring: false,
        ..base
    })
    .decide(&game);

    assert_eq!(plan_signature(&fast), plan_signature(&exact));
}

#[test]
fn parallel_candidate_and_joint_search_match_serial() {
    use balatro_rs::joker::{JollyJoker, Photograph, SmileyFace, TheDuo, TheJoker};

    let cards = vec![
        Card::new(Value::Ace, Suit::Heart),
        Card::new(Value::King, Suit::Heart),
        Card::new(Value::Queen, Suit::Heart),
        Card::new(Value::Jack, Suit::Heart),
        Card::new(Value::Ten, Suit::Heart),
        Card::new(Value::Nine, Suit::Diamond),
        Card::new(Value::Eight, Suit::Club),
    ];
    let jokers = vec![
        Jokers::TheJoker(TheJoker::default()),
        Jokers::TheDuo(TheDuo::default()),
        Jokers::SmileyFace(SmileyFace::default()),
        Jokers::Photograph(Photograph::default()),
        Jokers::JollyJoker(JollyJoker::default()),
    ];
    let mut game = game_with(cards, jokers);
    game.deck = Deck::from_cards(vec![
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Three, Suit::Spade),
        Card::new(Value::Four, Suit::Spade),
        Card::new(Value::Five, Suit::Spade),
        Card::new(Value::Six, Suit::Spade),
        Card::new(Value::Seven, Suit::Spade),
        Card::new(Value::Eight, Suit::Spade),
        Card::new(Value::Nine, Suit::Spade),
    ]);
    game.blind = Some(Blind::Small);
    game.required_score_override = Some(50_000.0);
    game.discards_remaining = 1;

    let serial = MicroConfig {
        parallel: false,
        worlds: 2,
        recursive_depth: 0,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        joint_max_evals: Some(200),
        top_plays: 4,
        joint_candidates: 2,
        rank_candidates: 2,
        root_candidates: 4,
        next_rank_actions: 1,
        ..MicroConfig::default()
    };
    let parallel = MicroConfig {
        parallel: true,
        ..serial.clone()
    };

    let serial_plan = Micro::with_config(serial).decide(&game);
    let parallel_plan = Micro::with_config(parallel.clone()).decide(&game);
    let repeated = Micro::with_config(parallel).decide(&game);

    assert_eq!(plan_signature(&serial_plan), plan_signature(&parallel_plan));
    assert_eq!(plan_signature(&parallel_plan), plan_signature(&repeated));
}
