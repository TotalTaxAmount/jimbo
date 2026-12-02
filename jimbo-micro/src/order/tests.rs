use balatro_rs::{
    card::{Card, Enhancement, Suit, Value},
    joker::Jokers,
    rank::HandRank,
    stage::Blind,
};
use itertools::Itertools;

use super::*;
use crate::candidates::{compare_money, compare_scores};
use crate::search::roots::cash_if_clears;
use crate::test_support::*;
use crate::*;

#[test]
fn picks_additive_before_multiplier() {
    let king1 = Card::new(Value::King, Suit::Heart);
    let king2 = Card::new(Value::King, Suit::Diamond);
    let jokers = vec![
        Jokers::TheDuo(balatro_rs::joker::TheDuo::default()),
        Jokers::TheJoker(balatro_rs::joker::TheJoker::default()),
    ];
    let game = game_with(vec![king1, king2], jokers);

    let plan = Micro::new().decide(&game);

    assert!(matches!(plan.action, Action::Play));
    assert_eq!(plan.joker_order, Some(vec![1, 0]));
    assert_eq!(plan.play_count, 2);
}

#[test]
fn orders_smiley_before_photograph() {
    let king = Card::new(Value::King, Suit::Heart);
    let jokers = vec![
        Jokers::Photograph(balatro_rs::joker::Photograph::default()),
        Jokers::SmileyFace(balatro_rs::joker::SmileyFace::default()),
    ];
    let game = game_with(vec![king], jokers);

    let plan = Micro::new().decide(&game);

    assert!(matches!(plan.action, Action::Play));
    // Smiley's +5 must be doubled by Photograph.
    assert_eq!(plan.joker_order, Some(vec![1, 0]));
}

#[test]
fn orders_mult_before_glass() {
    let mut mult = Card::new(Value::King, Suit::Heart);
    mult.enhancement = Some(Enhancement::Mult);
    let mut glass = Card::new(Value::King, Suit::Diamond);
    glass.enhancement = Some(Enhancement::Glass);
    let game = game_with(vec![glass, mult], Vec::new());

    let plan = Micro::new().decide(&game);

    assert!(matches!(plan.action, Action::Play));
    // MULT must score before Glass so the +4 is doubled.
    assert_eq!(plan.fallback_play, vec![1, 0]);
    assert!(plan.hand_order.is_some());
}

fn fingerprint(candidates: &[Candidate]) -> Vec<(Vec<usize>, u64, u64)> {
    candidates
        .iter()
        .map(|candidate| {
            (
                candidate.indices.clone(),
                candidate.evaluation.score.to_bits(),
                candidate.evaluation.money_delta.to_bits(),
            )
        })
        .collect()
}

/// The pre-dedupe implementation: one full enumeration per ranking.
fn legacy_ranked(
    generator: &CandidateGenerator,
    game: &Game,
    hand: &[Card],
    limit: usize,
    money: bool,
) -> Vec<Candidate> {
    let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
    let mut candidates = Vec::new();
    for count in 1..=max_cards {
        for selection in (0..hand.len()).combinations(count) {
            let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
            if let Some(evaluation) = game.calc_score_pure(&cards) {
                candidates.push(Candidate {
                    indices: selection,
                    evaluation,
                    joker_order: None,
                    rank: None,
                    joint: None,
                });
            }
        }
    }

    let compare = |left: &Candidate, right: &Candidate| {
        if money {
            compare_money(left, right)
        } else {
            compare_scores(&left.evaluation, &right.evaluation)
        }
    };
    candidates.sort_by(compare);
    candidates.truncate(limit);

    let mut ordered = Vec::new();
    for candidate in candidates {
        let (indices, evaluation) =
            generator.best_card_order(game, hand, &candidate.indices, candidate.evaluation, None);
        ordered.push(Candidate {
            indices,
            evaluation,
            joker_order: None,
            rank: None,
            joint: None,
        });
    }
    ordered.sort_by(compare);
    ordered
}

#[test]
fn deduped_enumeration_matches_legacy_ranking() {
    let hand = vec![
        Card::new(Value::King, Suit::Heart),
        Card::new(Value::King, Suit::Diamond),
        Card::new(Value::Queen, Suit::Club),
        Card::new(Value::Jack, Suit::Spade),
        Card::new(Value::Ten, Suit::Heart),
        Card::new(Value::Nine, Suit::Diamond),
        Card::new(Value::Three, Suit::Club),
        Card::new(Value::Two, Suit::Spade),
    ];
    let game = game_with(hand.clone(), Vec::new());
    let generator = CandidateGenerator::new();

    for limit in [1, 3, 8] {
        assert_eq!(
            fingerprint(&generator.top_plays(&game, &hand, limit)),
            fingerprint(&legacy_ranked(&generator, &game, &hand, limit, false)),
            "score ranking with limit {limit}"
        );
        assert_eq!(
            fingerprint(&generator.money_plays(&game, &hand, limit)),
            fingerprint(&legacy_ranked(&generator, &game, &hand, limit, true)),
            "money ranking with limit {limit}"
        );
    }
}

fn brute_force_order_score(game: &Game, hand: &[Card], indices: &[usize], count: usize) -> f64 {
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    (0..count)
        .permutations(count)
        .filter_map(|order| {
            let mut variant = game.clone();
            variant.jokers = order
                .iter()
                .map(|index| game.jokers[*index].clone())
                .collect();
            variant.register_jokers();
            variant
                .calc_score_pure(&cards)
                .map(|evaluation| evaluation.score)
        })
        .fold(f64::MIN, f64::max)
}

#[test]
fn card_sharp_order_depends_on_the_played_hand() {
    use balatro_rs::joker::{CardSharp, TheJoker};
    use balatro_rs::rank::HandRank;

    fn game_with_history(history: &[HandRank]) -> Game {
        let mut game = game_with(
            vec![
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::King, Suit::Diamond),
                Card::new(Value::Two, Suit::Club),
                Card::new(Value::Three, Suit::Spade),
                Card::new(Value::Four, Suit::Heart),
            ],
            vec![
                Jokers::CardSharp(CardSharp::default()),
                Jokers::TheJoker(TheJoker::default()),
            ],
        );
        game.blind = Some(Blind::Small);
        game.set_hand_ranks_played_this_round(history.iter().copied().collect());
        game
    }

    let generator = CandidateGenerator::new();
    let active = game_with_history(&[HandRank::OnePair]);
    let hand = active.available.cards();
    let pair = generator
        .best_play_order_from(&active, &hand, &[0, 1], OrderGoal::Score, None)
        .expect("pair order");
    // TheJoker +4 first, then Card Sharp x3: (10 + 20) * (2 + 4) * 3.
    assert_eq!(pair.order, Some(vec![1, 0]));
    assert_eq!(pair.evaluation.score, 540.0);

    let inactive = game_with_history(&[]);
    let flat = generator
        .best_play_order_from(&inactive, &hand, &[0, 1], OrderGoal::Score, None)
        .expect("flat order");
    // Card Sharp does not trigger on the first Pair; order is a tie.
    assert_eq!(flat.order, None);
    assert_eq!(flat.evaluation.score, 180.0);
}

fn copy_order_game(extra: Vec<Jokers>, steel_kings: usize) -> Game {
    use balatro_rs::card::Seal;
    use balatro_rs::joker::{Baron, Blueprint, Mime};

    let mut cards = Vec::new();
    for (index, suit) in [Suit::Spade, Suit::Heart, Suit::Diamond, Suit::Club]
        .into_iter()
        .enumerate()
    {
        let mut king = Card::new(Value::King, suit);
        if index < steel_kings {
            king.enhancement = Some(Enhancement::Steel);
            king.seal = Some(Seal::Red);
        }
        cards.push(king);
    }
    cards.push(Card::new(Value::Two, Suit::Club));

    let mut jokers = vec![
        Jokers::Blueprint(Blueprint::default()),
        Jokers::Blueprint(Blueprint::default()),
        Jokers::Blueprint(Blueprint::default()),
        Jokers::Mime(Mime::default()),
        Jokers::Baron(Baron::default()),
    ];
    jokers.extend(extra);
    for (index, joker) in jokers.iter_mut().enumerate() {
        joker.set_instance_id(index + 1);
    }

    let mut game = game_with(cards, jokers);
    game.blind = Some(Blind::Small);
    game
}

#[test]
fn exact_order_solves_blueprint_mime_baron_chain() {
    let game = copy_order_game(Vec::new(), 4);
    let hand = game.available.cards();
    let generator = CandidateGenerator::new();

    let choice = generator
        .best_play_order_from(&game, &hand, &[4], OrderGoal::Score, None)
        .expect("order");
    let best = brute_force_order_score(&game, &hand, &[4], game.jokers.len());
    assert_eq!(choice.evaluation.score, best);
}

#[test]
fn copy_order_prefers_baron_copies_for_plain_held_kings() {
    let game = copy_order_game(Vec::new(), 2);
    let hand = game.available.cards();
    let generator = CandidateGenerator::new();

    let choice = generator
        .best_play_order_from(&game, &hand, &[4], OrderGoal::Score, None)
        .expect("order");
    let best = brute_force_order_score(&game, &hand, &[4], game.jokers.len());
    assert_eq!(choice.evaluation.score, best);

    let baseline = game.calc_score_pure(&[hand[4]]).expect("baseline").score;
    assert!(choice.evaluation.score > baseline);
}

#[test]
fn local_order_search_matches_brute_force_with_seven_jokers() {
    use balatro_rs::joker::{Drunkard, Juggler};

    let game = copy_order_game(
        vec![
            Jokers::Juggler(Juggler::default()),
            Jokers::Drunkard(Drunkard::default()),
        ],
        2,
    );
    let hand = game.available.cards();
    let generator = CandidateGenerator::new();

    let choice = generator
        .best_play_order_from(&game, &hand, &[4], OrderGoal::Score, None)
        .expect("order");
    let best = brute_force_order_score(&game, &hand, &[4], game.jokers.len());
    assert_eq!(choice.evaluation.score, best);
}

#[test]
fn guaranteed_clear_orders_copy_jokers_for_cash() {
    use balatro_rs::joker::{Baron, Blueprint, Mime, TheJoker};

    let mut gold1 = Card::new(Value::King, Suit::Spade);
    gold1.enhancement = Some(Enhancement::Gold);
    let mut gold2 = Card::new(Value::King, Suit::Heart);
    gold2.enhancement = Some(Enhancement::Gold);
    let cards = vec![
        Card::new(Value::Ace, Suit::Club),
        Card::new(Value::Ace, Suit::Diamond),
        gold1,
        gold2,
        Card::new(Value::Two, Suit::Club),
    ];
    let mut jokers = vec![
        Jokers::Blueprint(Blueprint::default()),
        Jokers::Baron(Baron::default()),
        Jokers::Mime(Mime::default()),
        Jokers::TheJoker(TheJoker::default()),
    ];
    for (index, joker) in jokers.iter_mut().enumerate() {
        joker.set_instance_id(index + 1);
    }

    let mut game = game_with(cards, jokers);
    game.blind = Some(Blind::Small);
    game.required_score_override = Some(10.0);
    game.plays = 4;

    let hand = game.available.cards();
    let live_cash = cash_if_clears(&game, &hand, &[0, 1]).expect("live clear");
    let plan = deterministic_micro().decide(&game);

    assert_eq!(plan.p_clear, Some(1.0));
    assert_eq!(plan.play_count, 2);
    assert!(plan.expected_cash.unwrap_or(0.0) > live_cash as f64);

    let order = plan.joker_order.expect("cash order");
    let blueprint = order
        .iter()
        .position(|index| *index == 0)
        .expect("blueprint");
    let mime = order.iter().position(|index| *index == 2).expect("mime");
    assert_eq!(blueprint + 1, mime);
}

#[test]
fn rank_candidates_include_a_dominated_pair() {
    let game = game_with(
        vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Heart),
            Card::new(Value::Jack, Suit::Heart),
            Card::new(Value::Nine, Suit::Heart),
        ],
        Vec::new(),
    );
    let hand = game.available.cards();
    let generator = CandidateGenerator::new();

    let top = generator.top_plays(&game, &hand, 1);
    let ranks = generator.top_plays_by_rank(&game, &hand, 5);
    let pair = ranks
        .iter()
        .find(|candidate| candidate.rank == Some(HandRank::OnePair))
        .expect("rank candidates keep the pair");

    assert!(top[0].evaluation.score > pair.evaluation.score);
}

fn brute_force_joint_score(game: &Game, hand: &[Card], indices: &[usize]) -> f64 {
    let mut best = f64::MIN;
    for order in (0..game.jokers.len()).permutations(game.jokers.len()) {
        let variant = reordered_game(game, Some(&order));
        for cards in indices.iter().permutations(indices.len()) {
            let card_order: Vec<usize> = cards.into_iter().copied().collect();
            let cards: Vec<Card> = card_order.iter().map(|index| hand[*index]).collect();
            if let Some(evaluation) = variant.calc_score_pure(&cards) {
                best = best.max(evaluation.score);
            }
        }
    }
    best
}

#[test]
fn joint_search_matches_brute_force() {
    use balatro_rs::joker::{Blueprint, Photograph, SmileyFace, TheDuo, TheJoker};

    let mut glass = Card::new(Value::King, Suit::Heart);
    glass.enhancement = Some(Enhancement::Glass);
    let mut mult = Card::new(Value::King, Suit::Diamond);
    mult.enhancement = Some(Enhancement::Mult);
    let cards = vec![glass, mult, Card::new(Value::Two, Suit::Club)];

    let mut jokers = vec![
        Jokers::Photograph(Photograph::default()),
        Jokers::SmileyFace(SmileyFace::default()),
        Jokers::Blueprint(Blueprint::default()),
        Jokers::TheDuo(TheDuo::default()),
        Jokers::TheJoker(TheJoker::default()),
    ];
    for (index, joker) in jokers.iter_mut().enumerate() {
        joker.set_instance_id(index + 1);
    }

    let mut game = game_with(cards, jokers);
    game.blind = Some(Blind::Small);
    game.required_score_override = Some(99_999.0);
    let hand = game.available.cards();
    let generator = CandidateGenerator::new();

    let joint = generator
        .best_play_configuration(&game, &hand, &[0, 1, 2], OrderGoal::Score, None)
        .expect("joint configuration");
    let brute = brute_force_joint_score(&game, &hand, &[0, 1, 2]);
    assert_eq!(joint.evaluation.score, brute);
    assert!(!joint.stats.approximate);
}

#[test]
fn approximate_joint_search_matches_brute_force_with_six_jokers() {
    use balatro_rs::joker::Juggler;

    let game = copy_order_game(vec![Jokers::Juggler(Juggler::default())], 4);
    let hand = game.available.cards();
    // The default wall-clock joint budget can expire before the second
    // start when the full test suite runs in parallel, making the
    // `starts >= 2` assertion load-dependent. This test checks the search
    // shape, not its latency, so run it without a wall-clock cap.
    let generator = CandidateGenerator::from_config(&jimbo_types::MicroConfig {
        joint_budget_ms: None,
        ..jimbo_types::MicroConfig::default()
    });

    let joint = generator
        .best_play_configuration(&game, &hand, &[3, 4], OrderGoal::Score, None)
        .expect("approximate joint configuration");
    assert!(joint.stats.approximate);
    assert!(joint.stats.starts >= 2);
    assert!(joint.stats.evaluations > 0);

    let brute = brute_force_joint_score(&game, &hand, &[3, 4]);
    assert_eq!(joint.evaluation.score, brute);
}

#[test]
fn cash_order_accepts_stochastic_money() {
    let mut lucky = Card::new(Value::Ace, Suit::Heart);
    lucky.enhancement = Some(Enhancement::Lucky);
    let mut game = game_with(vec![lucky], Vec::new());
    game.blind = Some(Blind::Small);
    game.required_score_override = Some(1.0);

    let hand = game.available.cards();
    let choice = CandidateGenerator::new()
        .best_play_configuration(&game, &hand, &[0], OrderGoal::Cash, None)
        .expect("stochastic cash configuration");

    assert!(choice.evaluation.triggers > 0);
    assert!(choice.cash.is_some());
}

#[test]
fn local_order_search_matches_brute_force_with_eight_jokers() {
    use balatro_rs::joker::{Drunkard, Juggler, Troubadour};

    let game = copy_order_game(
        vec![
            Jokers::Juggler(Juggler::default()),
            Jokers::Drunkard(Drunkard::default()),
            Jokers::Troubadour(Troubadour::default()),
        ],
        2,
    );
    let hand = game.available.cards();
    let generator = CandidateGenerator::new();

    let choice = generator
        .best_play_order_from(&game, &hand, &[4], OrderGoal::Score, None)
        .expect("order");
    let best = brute_force_order_score(&game, &hand, &[4], game.jokers.len());
    assert_eq!(choice.evaluation.score, best);
}

// --- Hidden-boss reveal / re-sort lifecycle -------------------------
