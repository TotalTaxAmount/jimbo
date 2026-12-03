use std::collections::HashSet;

use balatro_rs::{
    card::{Card, Suit, Value},
    deck::Deck,
    stage::Blind,
};

use super::*;
use crate::rollout::{RootAction, Trial, TrialStatus};
use crate::test_support::*;
use crate::worlds::aggregate_evaluations;
use crate::*;

#[test]
fn endless_scores_aggregate_without_truncation_or_nan() {
    let evaluation = |score: f64| ScoreEvaluation {
        score,
        money_delta: 0.0,
        min_score: score,
        max_score: score,
        triggers: 0,
        exact: true,
        jokers_after: Vec::new(),
    };

    let aggregate =
        aggregate_evaluations(vec![evaluation(1e17), evaluation(1e40)]).expect("aggregate");
    assert!(aggregate.score.is_finite());
    assert!(aggregate.score > 1e39);
    assert_eq!(aggregate.min_score, 1e17);
    assert_eq!(aggregate.max_score, 1e40);
    assert!(!aggregate.exact);

    // Clamped differences never produce NaN, even for infinities.
    assert_eq!((1e17_f64 - 1e40_f64).max(0.0), 0.0);
    assert_eq!((f64::INFINITY - f64::INFINITY).max(0.0), 0.0);
}

#[test]
fn high_ante_targets_compare_in_endless_scale() {
    let mut game = game_with(vec![Card::new(Value::Ace, Suit::Heart)], Vec::new());
    let hand = game.available.cards();

    for target in [1e17, 1e40, f64::INFINITY] {
        game.required_score_override = Some(target);
        let farm = CandidateGenerator::new()
            .best_farm_play(&game, &hand, &HashSet::new(), None)
            .expect("a play below an endless target");
        assert!(game.score + farm.evaluation.max_score < game.required_score());
        assert!(!(game.required_score() - game.score).is_nan());
    }
}

#[test]
fn stats_accumulate_endless_scores_without_truncation() {
    let mut stats = Stats::default();
    stats.add(Trial::terminal(TrialStatus::Cleared, 5, 1e40 - 1e38, 1e40));
    stats.add(Trial::terminal(TrialStatus::Lost, 0, 0.0, 1e17));

    assert_eq!(stats.trials, 2);
    assert_eq!(stats.clears, 1);
    assert_eq!(stats.mean_progress(), (1e40 + 1e17) / 2.0);
    assert_eq!(stats.mean_margin(), 1e40 - 1e38);
}

#[test]
fn incomplete_world_is_excluded_from_every_root() {
    let complete = vec![
        Some(Trial::terminal(TrialStatus::Cleared, 5, 1.0, 10.0)),
        Some(Trial::terminal(TrialStatus::Lost, 0, 0.0, 3.0)),
    ];
    let incomplete = vec![
        Some(Trial::terminal(TrialStatus::Cleared, 5, 1.0, 10.0)),
        Some(Trial::terminal(TrialStatus::Horizon, 0, 0.0, 4.0)),
    ];
    let (stats, report) = aggregate_world_trials(&[complete, incomplete], &[true, true]);

    assert_eq!(stats[0].trials, 1);
    assert_eq!(stats[0].clears, 1);
    assert_eq!(stats[1].trials, 1);
    assert_eq!(stats[1].losses, 1);
    assert_eq!(report.complete, 1);
    assert_eq!(report.incomplete, 1);
    assert_eq!(report.horizon_trials, 1);
}

#[test]
fn rejected_world_is_not_counted_as_incomplete() {
    let empty = vec![None, None];
    let (stats, report) = aggregate_world_trials(&[empty], &[false]);

    assert!(stats.iter().all(|stats| stats.trials == 0));
    assert_eq!(report.rejected(), 1);
    assert_eq!(report.incomplete, 0);
}

fn evaluation(score: f64) -> ScoreEvaluation {
    ScoreEvaluation {
        score,
        money_delta: 0.0,
        min_score: score,
        max_score: score,
        triggers: 0,
        exact: true,
        jokers_after: Vec::new(),
    }
}

fn evaluation_fixture() -> (Game, Vec<RootCandidate>) {
    let cards = vec![
        Card::new(Value::King, Suit::Heart),
        Card::new(Value::Queen, Suit::Club),
        Card::new(Value::Nine, Suit::Diamond),
    ];
    let mut game = game_with(cards.clone(), Vec::new());
    game.deck = Deck::from_cards(vec![
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Three, Suit::Spade),
        Card::new(Value::Four, Suit::Spade),
        Card::new(Value::Five, Suit::Spade),
        Card::new(Value::Six, Suit::Spade),
        Card::new(Value::Seven, Suit::Spade),
    ]);
    game.blind = Some(Blind::Small);
    game.discards_remaining = 3;
    game.required_score_override = Some(60.0);

    let play_root = |index: usize, label: &str| RootCandidate {
        label: label.to_string(),
        kind: RootKind::Play {
            indices: vec![index],
            evaluation: evaluation(40.0),
        },
        action: RootAction {
            play: Some(vec![cards[index]]),
            discard: None,
            play_indices: Some(vec![index]),
            discard_indices: None,
            joker_order: None,
        },
        joint: None,
    };
    let roots = vec![
        play_root(0, "play:king"),
        play_root(1, "play:queen"),
        RootCandidate {
            label: "discard:nine".to_string(),
            kind: RootKind::Discard { indices: vec![2] },
            action: RootAction {
                play: None,
                discard: Some(vec![cards[2]]),
                play_indices: None,
                discard_indices: Some(vec![2]),
                joker_order: None,
            },
            joint: None,
        },
    ];
    (game, roots)
}

fn assert_same_stats(serial: &[Stats], parallel: &[Stats]) {
    assert_eq!(serial.len(), parallel.len());
    for (left, right) in serial.iter().zip(parallel) {
        assert_eq!(left.trials, right.trials);
        assert_eq!(left.clears, right.clears);
        assert_eq!(left.cash_sum.to_bits(), right.cash_sum.to_bits());
        assert_eq!(left.margin_sum.to_bits(), right.margin_sum.to_bits());
        assert_eq!(left.progress_sum.to_bits(), right.progress_sum.to_bits());
    }
}

#[test]
fn root_world_parallel_and_serial_evaluate_match() {
    let (game, roots) = evaluation_fixture();
    let config = |parallel: bool| jimbo_types::MicroConfig {
        worlds: 4,
        search_budget_ms: None,
        order_budget_ms: None,
        joint_budget_ms: None,
        parallel,
        ..jimbo_types::MicroConfig::default()
    };
    let serial_micro = Micro::with_config(config(false));
    let parallel_micro = Micro::with_config(config(true));
    let worlds = serial_micro.rollout_worlds(&game, None);
    assert!(worlds.len() > 1);

    let serial = serial_micro.evaluate(&game, &roots, &worlds);
    let parallel = parallel_micro.evaluate(&game, &roots, &worlds);

    assert_same_stats(&serial, &parallel);
    // Unlimited budgets admit every world, so every root keeps the same
    // paired sample count.
    assert!(serial.iter().all(|stats| stats.trials == worlds.len()));
    assert_eq!(
        choose(&serial, &roots, serial_micro.risk_epsilon),
        choose(&parallel, &roots, parallel_micro.risk_epsilon)
    );
}
