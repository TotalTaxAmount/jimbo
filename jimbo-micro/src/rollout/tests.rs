use super::*;
use balatro_rs::{
    ante::Ante,
    card::{Suit, Value},
    config::Config,
    joker::{GoldenTicket, Jokers},
    stage::{Blind, Stage},
};

#[test]
fn simulate_clearing_play_pays_cash_out() {
    let card = Card::new(Value::Ace, Suit::Heart);
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.required_score_override = Some(10.0);
    game.available = Available::from_cards(vec![(card, false)]);
    game.deck = Deck::new();

    let action = RootAction {
        play: Some(vec![card]),
        discard: None,
        play_indices: Some(vec![0]),
        discard_indices: None,
        joker_order: None,
    };
    let trial = simulate(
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
        None,
    )
    .expect("simulation");

    assert!(trial.cleared());
    // $3 small-blind base + 3 unused hands * $1.
    assert_eq!(trial.cash, 6);
    assert_eq!(trial.progress, 16.0);
    assert_eq!(trial.margin, 6.0);
}

#[test]
fn final_boss_win_is_a_won_trial() {
    let card = Card::new(Value::Ace, Suit::Heart);
    let mut config = Config::new();
    config.seed = Some(0x5EED);
    let mut game = Game::new(config);
    game.ante_current = Ante::Eight;
    game.ante_end = Ante::Eight;
    game.blind = Some(Blind::Boss);
    game.stage = Stage::Blind(Blind::Boss);
    game.available = Available::from_cards(vec![(card, false)]);
    game.deck = Deck::new();
    game.plays = 1;
    let target = game.required_score();
    game.score = target - 1.0;

    let action = RootAction {
        play: Some(vec![card]),
        discard: None,
        play_indices: Some(vec![0]),
        discard_indices: None,
        joker_order: None,
    };
    let trial = simulate(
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
        None,
    )
    .expect("simulation");

    assert_eq!(trial.status, TrialStatus::Won);
    assert!(trial.cleared());
    assert_eq!(trial.margin, (trial.progress - target).max(0.0));
}

#[test]
fn ordinary_boss_margin_uses_the_cleared_blinds_target() {
    let card = Card::new(Value::Ace, Suit::Heart);
    let mut config = Config::new();
    config.seed = Some(0x5EED);
    let mut game = Game::new(config);
    game.ante_current = Ante::One;
    game.ante_end = Ante::Eight;
    game.blind = Some(Blind::Boss);
    game.stage = Stage::Blind(Blind::Boss);
    game.available = Available::from_cards(vec![(card, false)]);
    game.deck = Deck::new();
    game.plays = 1;
    let target = game.required_score();
    game.score = target - 1.0;

    let action = RootAction {
        play: Some(vec![card]),
        discard: None,
        play_indices: Some(vec![0]),
        discard_indices: None,
        joker_order: None,
    };
    let trial = simulate(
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
        None,
    )
    .expect("simulation");

    assert_eq!(trial.status, TrialStatus::Cleared);
    assert_eq!(trial.margin, (trial.progress - target).max(0.0));
}

#[test]
fn endless_rollout_progress_never_nans() {
    let card = Card::new(Value::Ace, Suit::Heart);
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.required_score_override = Some(1e40);
    game.plays = 1;
    game.discards_remaining = 0;
    game.available = Available::from_cards(vec![(card, false)]);
    game.deck = Deck::new();

    let trial = policy_value(&game, &CandidateGenerator::new(), &Strategy::Rush, 0, None)
        .expect("simulation");
    assert!(!trial.cleared());
    assert_eq!(trial.progress, 16.0);
    assert_eq!(trial.margin, 0.0);
}

/// The same root positions resolve to each world's own hidden identity,
/// and the rollout applies them by position rather than by the
/// representative card.
#[test]
fn root_indices_resolve_against_each_belief_hand() {
    let king = Card::new(Value::King, Suit::Heart);
    let three = Card::new(Value::Three, Suit::Club);
    let first = vec![king, three];
    let second = vec![three, king];

    let action = RootAction {
        play: Some(vec![first[1]]),
        discard: None,
        play_indices: Some(vec![1]),
        discard_indices: None,
        joker_order: None,
    };

    match action.resolve(Some(&first)) {
        Some(Resolved::Play(cards)) => assert_eq!(cards, vec![three]),
        _ => panic!("first world root did not resolve"),
    }
    match action.resolve(Some(&second)) {
        Some(Resolved::Play(cards)) => assert_eq!(cards, vec![king]),
        _ => panic!("second world root did not resolve"),
    }
    match action.resolve(None) {
        Some(Resolved::Play(cards)) => assert_eq!(cards, vec![three]),
        _ => panic!("visible root did not resolve its representative card"),
    }
}

/// A paired hidden hand changes what the root scores: the same position
/// clears in the King world and fails in the Three world.
#[test]
fn paired_world_hand_drives_the_root_outcome() {
    let hidden_id = 77;
    let mut placeholder = Card::new(Value::Two, Suit::Spade);
    placeholder.id = hidden_id;
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.plays = 1;
    game.required_score_override = Some(10.0);
    game.available = Available::from_cards(vec![(placeholder, false)]);
    game.deck = Deck::new();

    let action = RootAction {
        play: Some(vec![placeholder]),
        discard: None,
        play_indices: Some(vec![0]),
        discard_indices: None,
        joker_order: None,
    };
    let generator = CandidateGenerator::new();

    let mut king = Card::new(Value::King, Suit::Heart);
    king.id = hidden_id;
    let king_trial = simulate(
        &game,
        &action,
        &World {
            hand: Some(vec![king]),
            jokers: None,
            deck: Vec::new(),
        },
        &generator,
        &Strategy::Rush,
        0,
        None,
    )
    .expect("king world");
    assert!(king_trial.cleared());

    let mut three = Card::new(Value::Three, Suit::Club);
    three.id = hidden_id;
    let three_trial = simulate(
        &game,
        &action,
        &World {
            hand: Some(vec![three]),
            jokers: None,
            deck: Vec::new(),
        },
        &generator,
        &Strategy::Rush,
        0,
        None,
    )
    .expect("three world");
    assert!(!three_trial.cleared());
}

fn farm_game() -> Game {
    use balatro_rs::joker::Splash;

    let mut cards = vec![
        Card::new(Value::Ten, Suit::Spade),
        Card::new(Value::Jack, Suit::Spade),
        Card::new(Value::Queen, Suit::Spade),
        Card::new(Value::King, Suit::Spade),
        Card::new(Value::Ace, Suit::Spade),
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

    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.required_score_override = Some(100.0);
    game.plays = 5;
    game.available = Available::from_cards(cards.iter().map(|card| (*card, false)).collect());
    game.deck = Deck::new();
    game.jokers = vec![
        Jokers::GoldenTicket(GoldenTicket::default()),
        Jokers::Splash(Splash::default()),
    ];
    game.register_jokers();
    game
}

fn finisher(game: &Game) -> (Vec<usize>, Option<HandRank>) {
    let flush: Vec<usize> = (0..5).collect();
    let hand = game.available.cards();
    let rank = super::super::play_rank(game, &hand, &flush);
    (hand[..5].iter().map(|card| card.id).collect(), rank)
}

#[test]
fn rush_strategy_clears_immediately() {
    let game = farm_game();
    let trial = policy_value(&game, &CandidateGenerator::new(), &Strategy::Rush, 0, None)
        .expect("simulation");

    assert!(trial.cleared());
    // $3 small blind + four unused hands + three held Gold cards ($9).
    assert_eq!(trial.cash, 16);
}

#[test]
fn farm_strategy_plays_a_money_hand_then_clears() {
    let game = farm_game();
    let (reserve, finisher_rank) = finisher(&game);
    let strategy = Strategy::Farm {
        remaining: 1,
        reserve,
        finisher_rank,
    };

    let trial =
        policy_value(&game, &CandidateGenerator::new(), &strategy, 0, None).expect("simulation");

    assert!(trial.cleared());
    // $3 small blind + three unused hands + $12 from three Golden Ticket
    // procs + $2 interest on the $12. The Gold cards are played, so they
    // are not held at round end.
    assert_eq!(trial.cash, 20);
    assert!(trial.cash > 16);
}

#[test]
fn farm_strategy_never_spends_the_last_hand() {
    let mut game = farm_game();
    game.plays = 2;
    let (reserve, finisher_rank) = finisher(&game);
    // Ask for more farms than the round can afford.
    let strategy = Strategy::Farm {
        remaining: 5,
        reserve,
        finisher_rank,
    };

    let trial =
        policy_value(&game, &CandidateGenerator::new(), &strategy, 0, None).expect("simulation");

    assert!(trial.cleared());
    // $3 small blind + $12 from three Golden Ticket procs + $2 interest.
    // One farm hand, then the finisher: no unused-hand bonus.
    assert_eq!(trial.cash, 17);
}

fn exhaustive_best_play(game: &Game, hand: &[Card]) -> Option<(Vec<Card>, f64)> {
    use itertools::Itertools;
    let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
    let mut best: Option<(f64, Vec<Card>)> = None;
    for count in 1..=max_cards {
        for selection in (0..hand.len()).combinations(count) {
            let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
            if let Some(evaluation) = game.calc_score_pure_summary(&cards)
                && best
                    .as_ref()
                    .is_none_or(|(score, _)| evaluation.score > *score)
            {
                best = Some((evaluation.score, cards));
            }
        }
    }
    best.map(|(score, cards)| (cards, score))
}

#[test]
fn best_play_dedupes_score_equivalent_subsets_exactly() {
    use crate::test_support::game_with;

    let hand = vec![
        Card::new(Value::Two, Suit::Heart),
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Five, Suit::Heart),
        Card::new(Value::Five, Suit::Diamond),
        Card::new(Value::Nine, Suit::Club),
        Card::new(Value::Nine, Suit::Spade),
        Card::new(Value::King, Suit::Heart),
        Card::new(Value::Three, Suit::Club),
    ];
    let mut joker = Jokers::from_id("j_joker").unwrap();
    joker.set_instance_id(1);
    let mut scholar = Jokers::from_id("j_scholar").unwrap();
    scholar.set_instance_id(2);
    let game = game_with(hand.clone(), vec![joker, scholar]);
    assert!(subset_dedupe_allowed(&game));

    assert_eq!(best_play(&game, &hand), exhaustive_best_play(&game, &hand));
}

#[test]
fn best_play_dedupes_plain_hands_without_jokers_exactly() {
    use crate::test_support::game_with;

    let hand = vec![
        Card::new(Value::Two, Suit::Heart),
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Three, Suit::Heart),
        Card::new(Value::Three, Suit::Diamond),
        Card::new(Value::Four, Suit::Club),
        Card::new(Value::Four, Suit::Spade),
        Card::new(Value::Six, Suit::Heart),
        Card::new(Value::Seven, Suit::Club),
    ];
    let game = game_with(hand.clone(), Vec::new());
    assert!(subset_dedupe_allowed(&game));
    assert_eq!(best_play(&game, &hand), exhaustive_best_play(&game, &hand));
}

#[test]
fn subset_dedupe_gate_rejects_unscored_card_readers() {
    use crate::test_support::game_with;
    use balatro_types::BossBlind;

    let card = Card::new(Value::Two, Suit::Heart);
    let safe = game_with(vec![card], Vec::new());
    assert!(subset_dedupe_allowed(&safe));

    let mut baron = Jokers::from_id("j_baron").unwrap();
    baron.set_instance_id(1);
    assert!(!subset_dedupe_allowed(&game_with(vec![card], vec![baron])));

    let mut half = Jokers::from_id("j_half").unwrap();
    half.set_instance_id(2);
    assert!(!subset_dedupe_allowed(&game_with(vec![card], vec![half])));

    let mut steel = card;
    steel.enhancement = Some(Enhancement::Steel);
    assert!(!subset_dedupe_allowed(&game_with(vec![steel], Vec::new())));

    let mut stone = card;
    stone.enhancement = Some(Enhancement::Stone);
    assert!(!subset_dedupe_allowed(&game_with(vec![stone], Vec::new())));

    let mut hook = game_with(vec![card], Vec::new());
    hook.current_boss = Some(BossBlind::Hook);
    hook.blind = Some(Blind::Boss);
    hook.stage = Stage::Blind(Blind::Boss);
    assert!(!subset_dedupe_allowed(&hook));
}

#[test]
fn score_signature_tracks_rank_scored_cards_and_play_count() {
    let two_heart = Card::new(Value::Two, Suit::Heart);
    let two_spade = Card::new(Value::Two, Suit::Spade);
    let five_heart = Card::new(Value::Five, Suit::Heart);
    let nine_club = Card::new(Value::Nine, Suit::Club);
    let king_club = Card::new(Value::King, Suit::Club);

    let pair_a = SelectHand::new(vec![two_heart, two_spade, five_heart])
        .best_hand()
        .unwrap();
    let pair_b = SelectHand::new(vec![two_heart, two_spade, nine_club])
        .best_hand()
        .unwrap();
    let pair_4 = SelectHand::new(vec![two_heart, two_spade, nine_club, king_club])
        .best_hand()
        .unwrap();
    let high = SelectHand::new(vec![two_heart, nine_club, king_club])
        .best_hand()
        .unwrap();

    assert_eq!(
        ScoreSignature::new(&pair_a, 3),
        ScoreSignature::new(&pair_b, 3)
    );
    assert_ne!(
        ScoreSignature::new(&pair_a, 3),
        ScoreSignature::new(&pair_4, 4)
    );
    assert_ne!(
        ScoreSignature::new(&pair_a, 3),
        ScoreSignature::new(&high, 3)
    );
}

#[test]
fn subset_visitor_matches_itertools_order() {
    use itertools::Itertools;
    for hand_len in 0..=10 {
        for max_count in 1..=5 {
            let mut got: Vec<Vec<usize>> = Vec::new();
            for_each_subset(hand_len, max_count, |selection| {
                got.push(selection.to_vec())
            });
            let want: Vec<Vec<usize>> = (1..=max_count.min(hand_len))
                .flat_map(|count| (0..hand_len).combinations(count).collect::<Vec<_>>())
                .collect();
            assert_eq!(got, want, "hand_len={hand_len} max_count={max_count}");
            assert_eq!(
                got.len(),
                crate::candidates::subset_count(hand_len, max_count)
            );
        }
    }
}

#[test]
fn enumerate_set_dedupes_score_equivalent_subsets_exactly() {
    use crate::test_support::game_with;
    use itertools::Itertools;

    let hand = vec![
        Card::new(Value::Two, Suit::Heart),
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Three, Suit::Heart),
        Card::new(Value::Three, Suit::Diamond),
        Card::new(Value::Four, Suit::Club),
        Card::new(Value::Four, Suit::Spade),
        Card::new(Value::Six, Suit::Heart),
        Card::new(Value::Seven, Suit::Club),
    ];
    let game = game_with(hand.clone(), Vec::new());
    assert!(subset_dedupe_allowed(&game));

    let mut generator = CandidateGenerator::new();
    generator.parallel = false;
    let got = generator.enumerate(&game, &hand);

    let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
    let mut want: Vec<(Vec<usize>, f64)> = Vec::new();
    for count in 1..=max_cards {
        for selection in (0..hand.len()).combinations(count) {
            let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
            let evaluation = game.calc_score_pure_summary(&cards).unwrap();
            want.push((selection, evaluation.score));
        }
    }

    assert_eq!(got.len(), want.len());
    for (candidate, (indices, score)) in got.iter().zip(want) {
        assert_eq!(candidate.indices, indices);
        assert_eq!(candidate.evaluation.score, score);
    }
}
