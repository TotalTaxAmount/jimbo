use std::collections::HashSet;

use balatro_rs::card::{Card, Suit, Value};

use super::*;
use crate::rollout::Trial;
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
    stats.add(Trial {
        cleared: true,
        cash: 5,
        margin: 1e40 - 1e38,
        progress: 1e40,
    });
    stats.add(Trial {
        cleared: false,
        cash: 0,
        margin: 0.0,
        progress: 1e17,
    });

    assert_eq!(stats.trials, 2);
    assert_eq!(stats.clears, 1);
    assert_eq!(stats.mean_progress(), (1e40 + 1e17) / 2.0);
    assert_eq!(stats.mean_margin(), 1e40 - 1e38);
}
