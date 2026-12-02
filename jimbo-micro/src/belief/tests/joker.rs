use balatro_rs::{
    card::{Card, Suit, Value},
    stage::Blind,
};

use crate::test_support::*;
use crate::*;

#[test]
fn joker_worlds_sample_distinct_permutations_of_the_known_set() {
    let (blueprint, the_joker) = position_jokers();
    let game = game_with(
        vec![Card::new(Value::King, Suit::Heart)],
        vec![blueprint, the_joker],
    );

    let worlds = ScoringWorlds::from_jokers(&game, 8, 424_242).expect("joker worlds");
    assert_eq!(worlds.games.len(), 8);
    assert!(worlds.joker_world);
    assert!(!worlds.hand_world);

    let mut permutations: Vec<Vec<usize>> = worlds
        .games
        .iter()
        .map(|world| {
            world
                .jokers
                .iter()
                .map(|joker| joker.instance_id())
                .collect()
        })
        .collect();
    for order in &permutations {
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![1, 2], "permutation must keep the Joker set");
    }
    permutations.sort();
    permutations.dedup();
    assert!(
        permutations.len() > 1,
        "sampling must vary the Joker order, not reuse one lineup"
    );
}

/// Candidate scoring must be the mean over the sampled permutations and
/// must not be reported as exact.
#[test]
fn joker_world_candidate_score_is_the_permutation_expectation() {
    let (blueprint, the_joker) = position_jokers();
    let game = game_with(
        vec![Card::new(Value::King, Suit::Heart)],
        vec![blueprint, the_joker],
    );
    let hand = game.available.cards();
    let generator = CandidateGenerator::new();
    let worlds = ScoringWorlds::from_joker_orders(&game, vec![vec![0, 1], vec![1, 0]]);

    let scored = generator
        .score_selection(&game, &hand, &[0], Some(&worlds))
        .expect("both permutations score a high card");
    // [Blueprint, TheJoker] = 15 * (1 + 4 + 4) = 135.
    // [TheJoker, Blueprint] = 15 * (1 + 4) = 75.
    assert!((scored.evaluation.score - 105.0).abs() < 1e-9);
    assert_eq!(scored.evaluation.min_score, 75.0);
    assert_eq!(scored.evaluation.max_score, 135.0);
    assert!(
        !scored.evaluation.exact,
        "a multi-permutation expectation must not be exact"
    );
}

/// Amber's rollout worlds pair the sampled Joker permutation with the deck
/// world and leave the visible hand untouched.
#[test]
fn amber_rollout_worlds_pair_jokers_without_sampling_the_hand() {
    let (blueprint, the_joker) = position_jokers();
    let game = amber_acorn_game(
        vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Diamond),
        ],
        vec![blueprint, the_joker],
    );
    let micro = joker_micro();
    let worlds = ScoringWorlds::from_jokers(&game, micro.worlds, micro.world_base_seed(&game))
        .expect("joker worlds");
    let rolled = micro.rollout_worlds(&game, Some(&worlds));

    assert_eq!(rolled.len(), micro.worlds);
    for (trial, world) in rolled.iter().enumerate() {
        assert!(world.hand.is_none(), "Amber hides Jokers, not cards");
        let jokers = world.jokers.as_ref().expect("a paired permutation");
        let mut ids: Vec<usize> = jokers.iter().map(|joker| joker.instance_id()).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2], "the known Joker set is preserved");
        // The same world index drives the Joker sample.
        assert_eq!(ids, {
            let mut expected: Vec<usize> = worlds.games[trial]
                .jokers
                .iter()
                .map(|joker| joker.instance_id())
                .collect();
            expected.sort_unstable();
            expected
        });
    }
}

/// When a hidden hand and a hidden Joker lineup coexist, one world index
/// drives both samples instead of squaring the world count.
#[test]
fn hidden_hand_and_joker_worlds_pair_by_world_index() {
    let (blueprint, the_joker) = position_jokers();
    let ace = Card::new(Value::Ace, Suit::Heart);
    let king = Card::new(Value::King, Suit::Club);
    let game = game_with(vec![ace], vec![blueprint, the_joker]);
    let worlds = ScoringWorlds::from_hands(&game, vec![vec![ace], vec![king]])
        .with_joker_permutations(&game, 2, 7);
    assert!(worlds.hand_world && worlds.joker_world);

    let micro = joker_micro();
    let rolled = micro.rollout_worlds(&game, Some(&worlds));
    assert_eq!(rolled.len(), micro.worlds);
    for (trial, world) in rolled.iter().enumerate() {
        let expected = &worlds.games[trial % worlds.games.len()];
        assert_eq!(
            world.hand.as_ref().expect("paired hand"),
            &expected.available.cards()
        );
        let actual: Vec<usize> = world
            .jokers
            .as_ref()
            .expect("paired jokers")
            .iter()
            .map(|joker| joker.instance_id())
            .collect();
        let expected_order: Vec<usize> = expected
            .jokers
            .iter()
            .map(|joker| joker.instance_id())
            .collect();
        assert_eq!(actual, expected_order);
    }
}

/// End-to-end: Amber Acorn's plan averages clearing probability over the
/// sampled Joker permutations and never chooses a Joker order.
#[test]
fn amber_acorn_plan_averages_permutations_and_chooses_no_order() {
    let (blueprint, the_joker) = position_jokers();
    let mut game = amber_acorn_game(
        vec![Card::new(Value::King, Suit::Heart)],
        vec![blueprint, the_joker],
    );
    game.plays = 1;
    game.discards_remaining = 0;
    game.required_score_override = Some(100.0);
    game.seed = 424_242;

    let micro = joker_micro();
    let worlds = ScoringWorlds::from_jokers(&game, micro.worlds, micro.world_base_seed(&game))
        .expect("joker worlds");
    let blueprint_first = worlds
        .games
        .iter()
        .filter(|world| world.jokers[0].id() == "j_blueprint")
        .count();
    assert!(
        blueprint_first > 0 && blueprint_first < worlds.games.len(),
        "the deterministic sample must contain both Joker orders"
    );

    let plan = micro.decide(&game);
    let with_belief = micro.decide_with_belief(&game, None);

    assert!(plan.joker_order.is_none());
    assert!(with_belief.joker_order.is_none());
    let predicted = plan.predicted.as_ref().expect("a play prediction");
    assert!(
        !predicted.exact,
        "the Joker-permutation aggregate must not be exact"
    );
    let p_clear = plan.p_clear.expect("a permutation p_clear");
    assert!(
        p_clear > 0.0 && p_clear < 1.0,
        "p_clear {p_clear} must average the Joker permutations"
    );
}

#[test]
fn amber_acorn_decisions_are_deterministic_for_a_fixed_seed() {
    let (blueprint, the_joker) = position_jokers();
    let mut game = amber_acorn_game(
        vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Diamond),
        ],
        vec![blueprint, the_joker],
    );
    game.required_score_override = Some(100.0);
    game.seed = 987_654;

    let micro = joker_micro();
    let first = micro.decide(&game);
    let second = micro.decide(&game);

    assert_eq!(plan_signature(&first), plan_signature(&second));
    assert_eq!(first.joker_order, second.joker_order);
    assert_eq!(
        first
            .predicted
            .as_ref()
            .map(|prediction| (prediction.score.to_bits(), prediction.exact)),
        second
            .predicted
            .as_ref()
            .map(|prediction| (prediction.score.to_bits(), prediction.exact))
    );
}

/// The visible path keeps Joker-order optimisation exactly as before.
#[test]
fn visible_joker_order_optimization_still_runs() {
    let (blueprint, the_joker) = position_jokers();
    let mut game = game_with(
        vec![Card::new(Value::King, Suit::Heart)],
        vec![blueprint, the_joker],
    );
    game.plays = 1;
    game.discards_remaining = 0;
    game.required_score_override = Some(100.0);
    game.blind = Some(Blind::Small);

    let plan = joker_micro().decide(&game);

    // The live order [Blueprint, TheJoker] already clears, so no reorder
    // is required; force the bad order and prove the optimizer fixes it.
    assert!(plan.p_clear == Some(1.0));

    let mut reversed = game.clone();
    reversed.jokers.reverse();
    reversed.register_jokers();
    let plan = joker_micro().decide(&reversed);
    assert_eq!(
        plan.joker_order,
        Some(vec![1, 0]),
        "visible Jokers must still be reordered for score"
    );
    assert_eq!(plan.p_clear, Some(1.0));
}
