use balatro_rs::{
    available::Available as EngineAvailable,
    card::{Card, Enhancement, Suit, Value},
    deck::Deck,
    joker::Jokers,
    stage::{Blind, Stage},
};

use super::*;
use crate::search::roots::cash_if_clears;
use crate::test_support::*;
use crate::worlds::{aggregate_evaluations, state_seed};
use crate::*;

fn empty_belief(game: &Game) -> BeliefHand {
    BeliefHand::from_observation(
        &game.available.cards(),
        game.hidden_card_ids(),
        Vec::new(),
        crate::belief::BossContext::None,
    )
}

/// A hidden single card can be one of two identities. Candidate scoring
/// must report the expectation and the min/max range, not the 2S
/// placeholder.
#[test]
fn belief_candidate_scoring_is_the_world_expectation() {
    let game = hidden_single_card(Value::Ace);
    let placeholder_hand = game.masked_for_planner().available.cards();
    let generator = CandidateGenerator::new();

    let world_card = |value: Value| {
        let mut card = Card::new(value, Suit::Heart);
        card.id = 9001;
        card
    };
    let worlds = ScoringWorlds::from_hands(
        &game,
        vec![
            vec![world_card(Value::King)],
            vec![world_card(Value::Three)],
        ],
    );
    let scored = generator
        .score_selection(&game, &placeholder_hand, &[0], Some(&worlds))
        .expect("both worlds score a high card");

    // High card: 5 base chips + the card's rank value.
    assert!((scored.evaluation.score - 11.5).abs() < 1e-9);
    assert_eq!(scored.evaluation.min_score, 8.0);
    assert_eq!(scored.evaluation.max_score, 15.0);
    assert!(
        !scored.evaluation.exact,
        "a multi-world expectation must not be reported as exact"
    );

    let placeholder = generator
        .score_selection(&game, &placeholder_hand, &[0], None)
        .expect("placeholder scores");
    assert_eq!(placeholder.evaluation.score, 7.0);
    assert_ne!(scored.evaluation.score, placeholder.evaluation.score);
}

/// The exactness flag must describe the value actually returned: only a
/// single exact world is exact, never a multi-world mean.
#[test]
fn aggregate_exactness_is_single_world_only() {
    let evaluation = |score: f64| ScoreEvaluation {
        score,
        money_delta: 0.0,
        min_score: score,
        max_score: score,
        triggers: 0,
        exact: true,
        jokers_after: Vec::new(),
    };

    assert!(aggregate_evaluations(vec![evaluation(10.0)]).unwrap().exact);
    assert!(
        !aggregate_evaluations(vec![evaluation(10.0), evaluation(20.0)])
            .unwrap()
            .exact
    );
}

/// The canonical 10D / hidden / 10H hand: the observed sort patterns pin
/// the hidden card to 10C, and `decide_with_belief` plans against those
/// worlds.
#[test]
fn decide_with_belief_uses_sort_constrained_worlds() {
    let hand = vec![
        Card::new(Value::Ten, Suit::Diamond),
        Card::new(Value::Ten, Suit::Club),
        Card::new(Value::Ten, Suit::Heart),
    ];
    let hidden_id = hand[1].id;
    let mut game = game_with(hand.clone(), Vec::new());
    game.hide_card(hidden_id);
    game.blind = Some(Blind::Small);

    let belief = BeliefHand::from_game(&game, None, None)
        .with_patterns_from_hand(&game.available.cards(), game.hidden_card_ids());
    let hidden_position = belief.hidden_positions()[0];

    let worlds = belief.sample_worlds_seeded(8, 5);
    assert!(!worlds.is_empty());
    for world in &worlds {
        assert!(belief.accepts(&world.hand));
        assert_eq!(world.hand[hidden_position].value, Value::Ten);
        assert_eq!(world.hand[hidden_position].suit, Suit::Club);
    }

    let plan = belief_micro().decide_with_belief(&game, Some(belief));
    assert!(matches!(plan.action, Action::Play));
    assert!(plan.play_count >= 2);
    assert!(plan.predicted.is_some());
}

/// Visible hands do not build a belief, so the new entry point must match
/// `decide` exactly.
#[test]
fn visible_hand_decision_is_unchanged_by_the_belief_api() {
    let micro = belief_micro();
    let game = deterministic_game();

    let base = micro.decide(&game);
    let with_api = micro.decide_with_belief(&game, None);

    assert_eq!(plan_signature(&base), plan_signature(&with_api));
    assert_eq!(base.joker_order, with_api.joker_order);
    assert!(
        base.predicted
            .as_ref()
            .is_some_and(|prediction| prediction.exact),
        "visible hands keep the exact full-evaluation path"
    );
    assert_eq!(
        base.predicted.as_ref().map(|prediction| prediction.score),
        with_api
            .predicted
            .as_ref()
            .map(|prediction| prediction.score)
    );
}

/// A belief with no admissible world falls back to the masked placeholder
/// path instead of panicking or returning no candidates.
#[test]
fn empty_belief_falls_back_to_the_masked_placeholder() {
    let micro = belief_micro();
    let game = hidden_single_card(Value::Ace);
    let plan = micro.decide_with_belief(&game, Some(empty_belief(&game)));

    assert!(matches!(plan.action, Action::Play));
    assert_eq!(
        plan.predicted.as_ref().map(|prediction| prediction.score),
        Some(7.0)
    );
}

/// Hidden-identity masking still applies when no worlds exist.
#[test]
fn masked_fallback_hides_hidden_identity() {
    let micro = belief_micro();
    let ace = hidden_single_card(Value::Ace);
    let king = hidden_single_card(Value::King);

    let ace_plan = micro.decide_with_belief(&ace, Some(empty_belief(&ace)));
    let king_plan = micro.decide_with_belief(&king, Some(empty_belief(&king)));

    assert_eq!(ace_plan.fallback_play, king_plan.fallback_play);
    assert_eq!(
        ace_plan
            .predicted
            .as_ref()
            .map(|prediction| prediction.score),
        king_plan
            .predicted
            .as_ref()
            .map(|prediction| prediction.score)
    );
}

/// `decide_with_belief(None)` on a hidden hand must take the masked
/// placeholder path; only the simulation `decide` entry point may look at
/// the true composition.
#[test]
fn decide_with_explicit_none_masks_hidden_identity() {
    let micro = belief_micro();
    let game = hidden_single_card(Value::Ace);

    let masked = micro.decide_with_belief(&game, None);
    assert_eq!(
        masked.predicted.as_ref().map(|prediction| prediction.score),
        Some(7.0)
    );

    let simulated = micro.decide(&game);
    assert_eq!(
        simulated
            .predicted
            .as_ref()
            .map(|prediction| prediction.score),
        Some(16.0)
    );
}

/// Live observation passes rank/suit patterns rather than true hidden
/// values; the resulting plan still uses the restored hand order.
#[test]
fn decision_from_observed_patterns_produces_a_plan() {
    use balatro_rs::action::SortBy;
    use std::collections::HashSet;

    let hand = vec![
        Card::new(Value::Ten, Suit::Diamond),
        Card::new(Value::Ten, Suit::Club),
        Card::new(Value::Ten, Suit::Heart),
    ];
    let hidden_id = hand[1].id;
    let hidden_ids: HashSet<usize> = HashSet::from([hidden_id]);
    let mut game = game_with(hand.clone(), Vec::new());
    game.hide_card(hidden_id);
    game.blind = Some(Blind::Small);

    let rank = crate::belief::sort_pattern(&game.available.cards(), &hidden_ids, SortBy::Rank);
    let suit = crate::belief::sort_pattern(&game.available.cards(), &hidden_ids, SortBy::Suit);
    let belief = BeliefHand::from_game(&game, Some(rank), Some(suit));

    let plan = belief_micro().decide_with_belief(&game, Some(belief));
    assert!(matches!(plan.action, Action::Play));
    assert!(plan.play_count >= 2);
    // Plan indices refer to the restored (pre-sort) hand order.
    assert!(plan.fallback_play.iter().all(|&index| index < hand.len()));
}

/// A hidden-hand plan reports the multi-world expectation: its prediction
/// is the mean over the sampled belief worlds and is not marked exact.
#[test]
fn hidden_plan_prediction_is_a_multi_world_expectation() {
    let micro = belief_micro();
    let mut game = hidden_single_card(Value::Ace);
    game.seed = 424_242;
    game.deck = Deck::from_cards(vec![
        Card::new(Value::King, Suit::Club),
        Card::new(Value::Three, Suit::Diamond),
        Card::new(Value::Five, Suit::Heart),
        Card::new(Value::Six, Suit::Spade),
        Card::new(Value::Seven, Suit::Club),
        Card::new(Value::Nine, Suit::Diamond),
    ]);

    let belief = BeliefHand::from_game(&game, None, None)
        .with_patterns_from_hand(&game.available.cards(), game.hidden_card_ids());
    let plan = micro.decide_with_belief(&game, Some(belief.clone()));

    let predicted = plan.predicted.as_ref().expect("a play prediction");
    assert!(
        !predicted.exact,
        "a multi-world expectation must not be marked exact"
    );

    // Reproduce the planner's sample and average the played cards.
    let worlds = belief.sample_worlds_seeded(micro.worlds, micro.world_base_seed(&game));
    assert!(worlds.len() > 1);
    let scores: Vec<f64> = worlds
        .iter()
        .map(|world| {
            let mut world_game = game.clone();
            world_game.available =
                EngineAvailable::from_cards(world.hand.iter().map(|card| (*card, false)).collect());
            let cards: Vec<Card> = plan
                .fallback_play
                .iter()
                .map(|index| world.hand[*index])
                .collect();
            world_game
                .calc_score_pure(&cards)
                .expect("legal play")
                .score
        })
        .collect();
    assert!(
        scores.iter().any(|score| *score != scores[0]),
        "the test world sample should contain more than one hidden identity"
    );
    let expected = scores.iter().sum::<f64>() / scores.len() as f64;
    assert!((predicted.score - expected).abs() < 1e-9);
}

#[test]
fn belief_decisions_are_deterministic_for_a_fixed_seed() {
    let micro = belief_micro();
    let mut game = hidden_single_card(Value::Queen);
    game.seed = 987_654;
    game.deck = Deck::from_cards(vec![
        Card::new(Value::Two, Suit::Club),
        Card::new(Value::Five, Suit::Heart),
        Card::new(Value::Nine, Suit::Diamond),
    ]);
    game.required_score_override = Some(20.0);
    game.discards_remaining = 1;
    game.blind = Some(Blind::Small);

    let belief = BeliefHand::from_game(&game, None, None)
        .with_patterns_from_hand(&game.available.cards(), game.hidden_card_ids());

    let first = micro.decide_with_belief(&game, Some(belief.clone()));
    let second = micro.decide_with_belief(&game, Some(belief));
    assert_eq!(plan_signature(&first), plan_signature(&second));

    let auto_first = micro.decide(&game);
    let auto_second = micro.decide(&game);
    assert_eq!(plan_signature(&auto_first), plan_signature(&auto_second));
}

/// A hidden single card can be a King (clears) or a Three (does not).
/// p_clear must be the belief over those identities, strictly between the
/// omniscient extremes.
fn ambiguous_hidden_game() -> (Game, BeliefHand) {
    let mut hidden = Card::new(Value::Queen, Suit::Heart);
    hidden.id = 9001;
    let mut game = game_with(vec![hidden], Vec::new());
    game.seed = 424_242;
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.plays = 1;
    game.discards_remaining = 0;
    game.required_score_override = Some(10.0);
    game.hide_card(9001);

    let mut king = Card::new(Value::King, Suit::Club);
    king.id = 9101;
    let mut three = Card::new(Value::Three, Suit::Spade);
    three.id = 9102;
    let belief = BeliefHand::from_observation(
        &game.available.cards(),
        game.hidden_card_ids(),
        vec![king, three],
        crate::belief::BossContext::None,
    );
    (game, belief)
}

#[test]
fn belief_p_clear_is_strictly_between_zero_and_one() {
    let (game, belief) = ambiguous_hidden_game();
    let micro = ambiguous_micro();

    // The deterministic sample must actually contain both identities.
    let seed = micro.world_base_seed(&game);
    let sampled = belief.sample_worlds_seeded(micro.worlds, seed);
    assert!(
        sampled
            .iter()
            .any(|world| world.hand[0].value == Value::King)
    );
    assert!(
        sampled
            .iter()
            .any(|world| world.hand[0].value == Value::Three)
    );

    let plan = micro.decide_with_belief(&game, Some(belief));
    assert!(matches!(plan.action, Action::Play));
    let p_clear = plan.p_clear.expect("a belief p_clear");
    assert!(
        p_clear > 0.0 && p_clear < 1.0,
        "p_clear {p_clear} must average the hidden identities"
    );
    // Only the King worlds clear, so the cash expectation is the small
    // blind base with no unused hands.
    assert_eq!(plan.expected_cash, Some(3.0));
}

/// Every sampled world clears, so the old min_score shortcut returned a
/// rush plan with `p_clear = 1` and representative cash. Belief-active
/// decisions must still go through the paired rollouts: expected cash is
/// the mean over the sampled worlds, not the representative's cash.
///
/// Rollouts share the scoring sample, so a finite sample that misses a
/// failing hidden identity still reports `p_clear = 1`. The mixed case is
/// covered by `belief_p_clear_is_strictly_between_zero_and_one`; this test
/// observes the bypass through the cash statistic instead.
#[test]
fn belief_plan_bypasses_the_sampled_min_score_shortcut() {
    use balatro_rs::joker::GoldenTicket;

    let mut hidden = Card::new(Value::Queen, Suit::Heart);
    hidden.id = 9001;
    let mut game = game_with(
        vec![hidden],
        vec![Jokers::GoldenTicket(GoldenTicket::default())],
    );
    game.seed = 313_131;
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.plays = 1;
    game.discards_remaining = 0;
    game.required_score_override = Some(10.0);
    game.hide_card(9001);

    // Both identities clear (King high card 15 >= 10); only the Gold copy
    // pays Golden Ticket money, so the representative cash is not the
    // belief cash.
    let plain = Card::new(Value::King, Suit::Heart);
    let mut gold = Card::new(Value::King, Suit::Spade);
    gold.enhancement = Some(Enhancement::Gold);
    let belief = BeliefHand::from_observation(
        &game.available.cards(),
        game.hidden_card_ids(),
        vec![plain, gold],
        crate::belief::BossContext::None,
    );

    let micro = ambiguous_micro();
    let seed = micro.world_base_seed(&game);
    let sampled = belief.sample_worlds_seeded(micro.worlds, seed);
    let gold_worlds = sampled
        .iter()
        .filter(|world| world.hand[0].enhancement == Some(Enhancement::Gold))
        .count();
    assert!(
        gold_worlds > 0 && gold_worlds < sampled.len(),
        "sample must mix plain and Gold identities"
    );

    let scoring =
        ScoringWorlds::from_belief(&game, &belief, micro.worlds, seed).expect("belief worlds");
    let representative_cash = {
        let representative = scoring.representative();
        let hand = representative.available.cards();
        cash_if_clears(representative, &hand, &[0]).expect("representative clears") as f64
    };
    let expected_cash = scoring
        .games
        .iter()
        .map(|world| {
            let hand = world.available.cards();
            cash_if_clears(world, &hand, &[0]).expect("world clears") as f64
        })
        .sum::<f64>()
        / scoring.games.len() as f64;

    let plan = micro.decide_with_belief(&game, Some(belief));
    assert!(matches!(plan.action, Action::Play));
    assert_eq!(plan.p_clear, Some(1.0));
    let cash = plan.expected_cash.expect("rollout cash");
    assert!(
        (cash - expected_cash).abs() < 1e-9,
        "expected cash {cash} is not the paired-world mean {expected_cash}"
    );
    assert!(
        (cash - representative_cash).abs() > 1e-9,
        "expected cash {cash} still looks like representative cash {representative_cash}"
    );
}

#[test]
fn belief_rollout_worlds_pair_hands_deterministically() {
    let (game, belief) = ambiguous_hidden_game();
    let micro = ambiguous_micro();
    let seed = micro.world_base_seed(&game);
    let scoring =
        ScoringWorlds::from_belief(&game, &belief, micro.worlds, seed).expect("belief worlds");

    let first = micro.rollout_worlds(&game, Some(&scoring));
    let second = micro.rollout_worlds(&game, Some(&scoring));
    assert_eq!(first.len(), micro.worlds);

    for (trial, (left, right)) in first.iter().zip(&second).enumerate() {
        assert!(left.hand.is_some(), "hidden rollouts must pair a hand");
        assert_eq!(left.hand, right.hand);
        assert_eq!(left.deck, right.deck);
        let expected = scoring.games[trial % scoring.games.len()].available.cards();
        assert_eq!(left.hand.as_ref().unwrap(), &expected);
    }
}

#[test]
fn state_seed_ignores_hidden_card_identity() {
    let ace = hidden_single_card(Value::Ace);
    let king = hidden_single_card(Value::King);
    assert_eq!(
        state_seed(&ace.masked_for_planner()),
        state_seed(&king.masked_for_planner())
    );
}
