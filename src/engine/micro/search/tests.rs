use super::*;
use balatro_rs::{
    available::Available,
    card::{Enhancement, Suit, Value},
    config::Config,
    hand::SelectHand,
    rank::HandRank,
    stage::{Blind, Stage},
};
use itertools::Itertools;

fn pair_game(plays: usize) -> Game {
    let king1 = Card::new(Value::King, Suit::Heart);
    let king2 = Card::new(Value::King, Suit::Diamond);
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.plays = plays;
    game.required_score_override = Some(10.0);
    game.available = Available::from_cards(vec![(king1, false), (king2, false)]);
    game.deck = Deck::new();
    game
}

#[test]
fn exact_last_hand_pays_its_cash_out() {
    let game = pair_game(1);
    let hand = game.available.cards();
    let generator = CandidateGenerator::new();
    let action = RootAction {
        play: Some(hand.clone()),
        discard: None,
        play_indices: Some((0..hand.len()).collect()),
        discard_indices: None,
        joker_order: None,
    };

    let trial = evaluate_root(
        &game,
        &action,
        &World {
            hand: None,
            jokers: None,
            deck: Vec::new(),
        },
        &generator,
        &Strategy::Rush,
        1,
        Some(Instant::now() + std::time::Duration::from_secs(1)),
        0,
    )
    .expect("simulation");

    assert!(trial.cleared);
    // $3 small-blind base, zero unused hands.
    assert_eq!(trial.cash, 3);
}

#[test]
fn one_unused_hand_adds_a_dollar() {
    let game = pair_game(2);
    let hand = game.available.cards();
    let generator = CandidateGenerator::new();
    let action = RootAction {
        play: Some(hand.clone()),
        discard: None,
        play_indices: Some((0..hand.len()).collect()),
        discard_indices: None,
        joker_order: None,
    };

    let trial = evaluate_root(
        &game,
        &action,
        &World {
            hand: None,
            jokers: None,
            deck: Vec::new(),
        },
        &generator,
        &Strategy::Rush,
        1,
        Some(Instant::now() + std::time::Duration::from_secs(1)),
        0,
    )
    .expect("simulation");

    assert!(trial.cleared);
    // $3 small-blind base + one unused hand.
    assert_eq!(trial.cash, 4);
}

#[test]
fn reordered_jokers_rebuild_cached_effects() {
    use balatro_rs::joker::{Blueprint, Jokers, Seltzer};

    let mut game = pair_game(4);
    let mut blueprint = Jokers::Blueprint(Blueprint::default());
    blueprint.set_instance_id(1);
    let mut seltzer = Jokers::Seltzer(Seltzer::default());
    seltzer.set_instance_id(2);
    let mut state = seltzer.state();
    state.counter = 1.0;
    seltzer.set_state(state);
    game.jokers = vec![blueprint, seltzer];
    game.register_jokers();

    let card = game.available.cards()[0];
    let action = RootAction {
        play: Some(vec![card]),
        discard: None,
        play_indices: Some(vec![0]),
        discard_indices: None,
        joker_order: Some(vec![1, 0]),
    };
    let trial = evaluate_root(
        &game,
        &action,
        &World {
            hand: None,
            jokers: None,
            deck: Vec::new(),
        },
        &CandidateGenerator::new(),
        &Strategy::Rush,
        0,
        Some(Instant::now() + std::time::Duration::from_secs(1)),
        0,
    )
    .expect("simulation");

    // Ground truth: the permuted lineup registered from scratch. With
    // Blueprint last it copies nothing, so only Seltzer retriggers.
    let mut permuted = game.clone();
    permuted.jokers = vec![game.jokers[1].clone(), game.jokers[0].clone()];
    permuted.register_jokers();
    let expected = permuted.calc_score_pure(&[card]).expect("score");

    assert_eq!(trial.progress, expected.score);
}

#[test]
fn recursive_actions_order_the_chosen_play() {
    let mut mult = Card::new(Value::King, Suit::Heart);
    mult.enhancement = Some(Enhancement::Mult);
    let mut glass = Card::new(Value::King, Suit::Diamond);
    glass.enhancement = Some(Enhancement::Glass);

    let mut game = pair_game(4);
    game.available = Available::from_cards(vec![(mult, false), (glass, false)]);

    let actions = next_actions(&game, &CandidateGenerator::new());
    let play = actions
        .first()
        .and_then(|action| action.play.as_ref())
        .expect("a play action");

    let chosen = game.calc_score_pure(play).expect("score").score;
    let best_possible = [mult, glass]
        .iter()
        .permutations(2)
        .filter_map(|order| {
            let cards: Vec<Card> = order.into_iter().copied().collect();
            game.calc_score_pure(&cards)
                .map(|evaluation| evaluation.score)
        })
        .fold(f64::MIN, f64::max);

    assert_eq!(chosen, best_possible);
}

#[test]
fn recursive_actions_include_the_last_hand_rank() {
    let king1 = Card::new(Value::King, Suit::Heart);
    let king2 = Card::new(Value::King, Suit::Diamond);
    let mut game = pair_game(4);
    game.available = Available::from_cards(vec![(king1, false), (king2, false)]);
    let pair = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
    game.calc_score(pair);
    assert_eq!(game.last_hand_rank(), Some(HandRank::OnePair));

    // A flush outscores the pair, but the pair is the repeat action.
    let cards = [
        Card::new(Value::King, Suit::Heart),
        Card::new(Value::King, Suit::Heart),
        Card::new(Value::Queen, Suit::Heart),
        Card::new(Value::Jack, Suit::Heart),
        Card::new(Value::Nine, Suit::Heart),
    ];
    game.available = Available::from_cards(cards.iter().map(|card| (*card, false)).collect());

    let actions = next_actions(&game, &CandidateGenerator::new());
    let hand = game.available.cards();
    let repeats_pair = actions
        .iter()
        .filter_map(|action| action.play.as_ref())
        .any(|played| {
            let indices: Vec<usize> = played
                .iter()
                .filter_map(|card| hand.iter().position(|candidate| candidate.id == card.id))
                .collect();
            super::super::play_rank(&game, &hand, &indices) == Some(HandRank::OnePair)
        });

    assert!(repeats_pair);
}
