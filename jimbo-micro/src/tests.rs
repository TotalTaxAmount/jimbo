use super::*;
use std::collections::HashSet;
use std::time::Instant;

use balatro_rs::{
    action::Action as EngineAction,
    available::{Available, Available as EngineAvailable},
    card::{Card, Enhancement, Suit, Value},
    config::Config,
    deck::Deck,
    hand::SelectHand,
    joker::Jokers,
    rank::HandRank,
    stage::{Blind, Stage},
};
use balatro_types::BossBlind;
use itertools::Itertools;
use rand::{SeedableRng, seq::SliceRandom};

use super::WORLD_DOMAIN;
use super::candidates::{compare_money, compare_scores};
use super::economy::farm_rank_allowed;
use super::rollout::{Trial, World};
use super::roots::cash_if_clears;
use super::worlds::{aggregate_evaluations, splitmix64, state_seed};

fn game_with(hand: Vec<Card>, jokers: Vec<Jokers>) -> Game {
    let mut config = Config::new();
    config.discards = 0;
    config.plays = 4;
    let mut game = Game::new(config);
    game.stage = Stage::Blind(Blind::Small);
    game.required_score_override = Some(99_999.0);
    game.available = Available::from_cards(hand.iter().map(|card| (*card, false)).collect());
    game.deck = Deck::new();
    game.jokers = jokers;
    game.effect_registry
        .register_jokers(game.jokers.clone(), &game.clone());
    game
}

/// Economy tests are wall-clock independent: unlimited budgets and a
/// small world count keep the full test suite fast under load.
fn economy_micro() -> Micro {
    use jimbo_types::MicroConfig;

    Micro::with_config(MicroConfig {
        worlds: 8,
        farm_worlds: 8,
        search_budget_ms: None,
        order_budget_ms: None,
        joint_budget_ms: None,
        ..MicroConfig::default()
    })
}

/// Deterministic planner for tests that assert exact search results: the
/// default wall-clock budgets can cut a search short when the full suite runs
/// in parallel.
fn deterministic_micro() -> Micro {
    use jimbo_types::MicroConfig;

    Micro::with_config(MicroConfig {
        search_budget_ms: None,
        order_budget_ms: None,
        joint_budget_ms: None,
        ..MicroConfig::default()
    })
}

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
    let candidates = generator.enumerate(&game, &hand);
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
    let candidates = generator.enumerate(&game, &hand);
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
    let candidates = generator.enumerate(&game, &hand);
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

fn deterministic_game() -> Game {
    let mut game = game_with(
        vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Diamond),
        ],
        Vec::new(),
    );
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
    game.seed = 12_345;
    game.blind = Some(Blind::Small);
    game
}

fn world_ids(worlds: &[World]) -> Vec<Vec<usize>> {
    worlds
        .iter()
        .map(|world| world.deck.iter().map(|card| card.id).collect())
        .collect()
}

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

fn belief_micro() -> Micro {
    use jimbo_types::MicroConfig;

    Micro::with_config(MicroConfig {
        worlds: 4,
        farm_worlds: 4,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        joint_max_evals: Some(200),
        ..MicroConfig::default()
    })
}

fn empty_belief(game: &Game) -> BeliefHand {
    BeliefHand::from_observation(
        &game.available.cards(),
        game.hidden_card_ids(),
        Vec::new(),
        super::belief::BossContext::None,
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

    let rank = super::belief::sort_pattern(&game.available.cards(), &hidden_ids, SortBy::Rank);
    let suit = super::belief::sort_pattern(&game.available.cards(), &hidden_ids, SortBy::Suit);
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

/// Two Jokers whose combined score depends on their order: Blueprint
/// copies the Joker to its right, so [Blueprint, TheJoker] is +8 Mult and
/// [TheJoker, Blueprint] is only +4 Mult.
fn position_jokers() -> (Jokers, Jokers) {
    let mut blueprint = Jokers::from_id("j_blueprint").expect("blueprint");
    blueprint.set_instance_id(1);
    let mut the_joker = Jokers::from_id("j_joker").expect("the joker");
    the_joker.set_instance_id(2);
    (blueprint, the_joker)
}

fn joker_micro() -> Micro {
    use jimbo_types::MicroConfig;

    Micro::with_config(MicroConfig {
        worlds: 8,
        farm_worlds: 8,
        search_budget_ms: None,
        order_budget_ms: None,
        joint_budget_ms: None,
        joint_max_evals: Some(200),
        allow_farming: false,
        econ_discards: false,
        ..MicroConfig::default()
    })
}

fn hide_all_jokers(game: &mut Game) {
    let ids: Vec<usize> = game
        .jokers
        .iter()
        .map(|joker| joker.instance_id())
        .collect();
    for id in ids {
        game.hide_joker(id);
    }
}

fn amber_acorn_game(hand: Vec<Card>, jokers: Vec<Jokers>) -> Game {
    let mut game = game_with(hand, jokers);
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(balatro_types::BossBlind::AmberAcorn);
    hide_all_jokers(&mut game);
    game
}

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
        super::belief::BossContext::None,
    );
    (game, belief)
}

fn ambiguous_micro() -> Micro {
    use jimbo_types::MicroConfig;

    Micro::with_config(MicroConfig {
        worlds: 8,
        farm_worlds: 8,
        search_budget_ms: None,
        order_budget_ms: None,
        joint_budget_ms: None,
        joint_max_evals: Some(200),
        allow_farming: false,
        econ_discards: false,
        ..MicroConfig::default()
    })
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
        super::belief::BossContext::None,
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

fn hidden_single_card(value: Value) -> Game {
    let mut card = Card::new(value, Suit::Heart);
    card.id = 9001;
    let mut game = game_with(vec![card], Vec::new());
    game.seed = 12_345;
    game.hide_card(9001);
    game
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
fn clear_and_farm_intents_return_valid_plans() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let mut game = deterministic_game();
    game.required_score_override = Some(40.0);
    game.discards_remaining = 2;

    for intent in [BlindIntent::Clear, BlindIntent::Farm { risk_floor: 0.5 }] {
        let plan = micro.decide_with_intent(&game, intent);
        apply_micro_plan(&game, &plan)
            .unwrap_or_else(|error| panic!("{intent:?} produced an invalid plan: {error}"));
    }
}

#[test]
fn setup_play_uses_exactly_one_card() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let mut game = deterministic_game();
    game.required_score_override = Some(99_999.0);
    game.discards_remaining = 2;
    let plays = game.plays;

    let plan = micro.decide_with_intent(
        &game,
        BlindIntent::Setup {
            play_count: 1,
            discard_count: 0,
        },
    );
    assert!(matches!(plan.action, Action::Play));
    assert_eq!(plan.play_count, 1);
    assert_eq!(plan.fallback_play.len(), 1);

    let applied = apply_micro_plan(&game, &plan).expect("valid one-card setup play");
    assert!(matches!(applied.game.stage, Stage::Blind(_)));
    assert_eq!(applied.game.plays, plays - 1);
}

#[test]
fn setup_discard_uses_exactly_one_lowest_value_card() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let hand = vec![
        Card::new(Value::Nine, Suit::Heart),
        Card::new(Value::Two, Suit::Club),
        Card::new(Value::King, Suit::Spade),
        Card::new(Value::Five, Suit::Diamond),
        Card::new(Value::Jack, Suit::Heart),
    ];
    let mut game = game_with(hand, Vec::new());
    game.deck = deterministic_game().deck;
    game.required_score_override = Some(99_999.0);
    game.discards_remaining = 2;
    let discards = game.discards_remaining;
    let two = game
        .available
        .cards()
        .iter()
        .position(|card| card.value == Value::Two)
        .expect("two of clubs in hand");

    let plan = micro.decide_with_intent(
        &game,
        BlindIntent::Setup {
            play_count: 0,
            discard_count: 1,
        },
    );
    match &plan.action {
        Action::Discard(indices) => assert_eq!(indices, &vec![two]),
        Action::Play => panic!("setup discard returned a play"),
    }

    let applied = apply_micro_plan(&game, &plan).expect("valid one-card setup discard");
    assert_eq!(applied.game.discards_remaining, discards - 1);
}

#[test]
fn setup_zero_counts_falls_back_to_clear() {
    let micro = economy_micro();
    let mut game = deterministic_game();
    game.required_score_override = Some(40.0);
    game.discards_remaining = 2;

    let setup = micro.decide_with_intent(
        &game,
        BlindIntent::Setup {
            play_count: 0,
            discard_count: 0,
        },
    );
    let clear = micro.decide_with_intent(&game, BlindIntent::Clear);
    assert_eq!(plan_signature(&setup), plan_signature(&clear));
}

fn dig_game() -> Game {
    let hand = vec![
        Card::new(Value::Two, Suit::Heart),
        Card::new(Value::Five, Suit::Club),
        Card::new(Value::Nine, Suit::Spade),
        Card::new(Value::Jack, Suit::Diamond),
        Card::new(Value::King, Suit::Heart),
    ];
    let mut game = game_with(hand, Vec::new());
    game.deck = deterministic_game().deck;
    game.required_score_override = Some(99_999.0);
    game.discards_remaining = 1;
    game
}

#[test]
fn dig_never_discards_when_none_remain() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let mut game = dig_game();
    game.discards_remaining = 0;

    let plan = micro.decide_with_intent(
        &game,
        BlindIntent::Dig {
            risk_floor: 0.0,
            max_discards: 3,
            max_hands: 2,
        },
    );
    assert!(
        matches!(plan.action, Action::Play),
        "dig must not emit an illegal discard with zero discards left"
    );
    apply_micro_plan(&game, &plan).expect("valid dig fallback play");
}

#[test]
fn dig_respects_the_risk_floor() {
    use crate::apply_micro_plan;

    let micro = economy_micro();
    let game = dig_game();

    // Neither play nor discard can reach 99,999 in this state, so the
    // rollout clear probability is 0.
    let reckless = micro.decide_with_intent(
        &game,
        BlindIntent::Dig {
            risk_floor: 0.0,
            max_discards: 1,
            max_hands: 3,
        },
    );
    assert!(
        matches!(&reckless.action, Action::Discard(indices) if indices.len() == 1),
        "a zero floor should allow a low-value discard"
    );
    apply_micro_plan(&game, &reckless).expect("valid dig discard plan");

    let cautious = micro.decide_with_intent(
        &game,
        BlindIntent::Dig {
            risk_floor: 1.0,
            max_discards: 1,
            max_hands: 3,
        },
    );
    assert!(
        matches!(cautious.action, Action::Play),
        "a p_clear of 0 cannot satisfy a 1.0 risk floor"
    );
    let p = cautious
        .p_clear
        .expect("dig play reports its rollout p_clear");
    assert!(p < 1.0);
    apply_micro_plan(&game, &cautious).expect("valid dig play plan");
}

#[test]
fn intent_decisions_are_deterministic() {
    let micro = economy_micro();
    let mut game = deterministic_game();
    game.required_score_override = Some(40.0);
    game.discards_remaining = 2;

    for intent in [
        BlindIntent::Clear,
        BlindIntent::Farm { risk_floor: 0.25 },
        BlindIntent::Setup {
            play_count: 1,
            discard_count: 0,
        },
    ] {
        let first = micro.decide_with_intent(&game, intent);
        let second = micro.decide_with_intent(&game, intent);
        assert_eq!(
            plan_signature(&first),
            plan_signature(&second),
            "intent {intent:?} was not deterministic"
        );
    }
}

#[test]
fn exhausted_discards_never_choose_a_discard() {
    let hand = vec![
        Card::new(Value::Two, Suit::Heart),
        Card::new(Value::Five, Suit::Club),
        Card::new(Value::Nine, Suit::Spade),
        Card::new(Value::Jack, Suit::Diamond),
        Card::new(Value::King, Suit::Heart),
    ];
    let mut game = game_with(hand, Vec::new());
    game.discards_remaining = 0;

    let plan = economy_micro().decide(&game);
    assert!(
        matches!(plan.action, Action::Play),
        "a zero-discard state must produce a play plan, never an illegal discard"
    );
}

fn plan_signature(plan: &Plan) -> (String, Vec<usize>, usize, Option<u64>, Option<u64>) {
    let action = match &plan.action {
        Action::Play => "play".to_string(),
        Action::Discard(indices) => format!("discard:{indices:?}"),
    };
    (
        action,
        plan.fallback_play.clone(),
        plan.play_count,
        plan.p_clear.map(f64::to_bits),
        plan.expected_cash.map(f64::to_bits),
    )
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

fn timing_game() -> Game {
    use balatro_rs::joker::{GreenJoker, Photograph, Runner, TheDuo, TheJoker};

    let suits = [Suit::Spade, Suit::Heart, Suit::Diamond, Suit::Club];
    let values = [
        Value::Two,
        Value::Three,
        Value::Four,
        Value::Five,
        Value::Six,
        Value::Seven,
        Value::Eight,
        Value::Nine,
        Value::Ten,
        Value::Jack,
        Value::Queen,
        Value::King,
        Value::Ace,
    ];
    let mut cards = Vec::new();
    'outer: for value in values {
        for suit in suits {
            cards.push(Card::new(value, suit));
            if cards.len() >= 38 {
                break 'outer;
            }
        }
    }
    let deck = cards.split_off(8);

    let jokers = vec![
        Jokers::TheJoker(TheJoker::default()),
        Jokers::TheDuo(TheDuo::default()),
        Jokers::Photograph(Photograph::default()),
        Jokers::GreenJoker(GreenJoker::default()),
        Jokers::Runner(Runner::default()),
    ];
    let mut game = game_with(cards, jokers);
    for (index, joker) in game.jokers.iter_mut().enumerate() {
        joker.set_instance_id(index + 1);
    }
    game.effect_registry
        .register_jokers(game.jokers.clone(), &game.clone());
    game.deck = Deck::from_cards(deck);
    game.blind = Some(Blind::Big);
    game.required_score_override = Some(50_000.0);
    game.plays = 4;
    game.discards_remaining = 3;
    game.seed = 0x5EED;
    game
}

#[test]
#[ignore = "timing fixture; run with --release --ignored --nocapture"]
fn timing_fixture() {
    let game = timing_game();
    for worlds in [8, 16, 32] {
        let config = MicroConfig {
            worlds,
            search_budget_ms: Some(0),
            ..MicroConfig::default()
        };
        let micro = Micro::with_config(config);
        let start = Instant::now();
        let plan = micro.decide(&game);
        println!(
            "worlds={worlds} took={:?} p_clear={:?} cash={:?} play_count={}",
            start.elapsed(),
            plan.p_clear,
            plan.expected_cash,
            plan.play_count
        );
    }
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

fn hidden_boss_game(boss: BossBlind, hand: Vec<Card>, deck: Vec<Card>) -> Game {
    let mut config = Config::new();
    config.discards = 4;
    let mut game = Game::new(config);
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(boss);
    game.required_score_override = Some(1_000_000.0);
    game.plays = 4;
    game.discards_remaining = game.discards_per_round();
    game.available = Available::from_cards(hand.into_iter().map(|card| (card, false)).collect());
    game.deck = Deck::from_cards(deck);
    game
}

fn flat_hand(values: &[(Value, Suit)]) -> Vec<Card> {
    values
        .iter()
        .map(|&(value, suit)| Card::new(value, suit))
        .collect()
}

fn play_card(game: &mut Game, card: Card) {
    game.handle_action(EngineAction::SelectCard(card))
        .expect("select play");
    game.handle_action(EngineAction::Play()).expect("play");
}

fn discard_card(game: &mut Game, card: Card) {
    game.handle_action(EngineAction::SelectCard(card))
        .expect("select discard");
    game.handle_action(EngineAction::Discard())
        .expect("discard");
}

/// A fresh belief from the post-action state must expose exactly the
/// currently hidden slots.
fn belief_tracks_hidden(game: &Game) -> BeliefHand {
    let belief = BeliefHand::from_game(game, None, None)
        .with_patterns_from_hand(&game.available.cards(), game.hidden_card_ids());
    assert_eq!(belief.hidden_ids(), *game.hidden_card_ids());
    let cards = game.available.cards();
    for position in belief.hidden_positions() {
        assert!(
            game.is_card_hidden(cards[position].id),
            "belief slot {position} does not match a hidden card"
        );
    }
    belief
}

fn low_hand() -> Vec<Card> {
    flat_hand(&[
        (Value::Two, Suit::Heart),
        (Value::Three, Suit::Club),
        (Value::Four, Suit::Diamond),
        (Value::Five, Suit::Spade),
        (Value::Six, Suit::Heart),
        (Value::Seven, Suit::Club),
        (Value::Eight, Suit::Diamond),
        (Value::Nine, Suit::Spade),
    ])
}

fn high_deck() -> Vec<Card> {
    flat_hand(&[
        (Value::Ten, Suit::Heart),
        (Value::Jack, Suit::Club),
        (Value::Queen, Suit::Diamond),
        (Value::King, Suit::Spade),
        (Value::Ace, Suit::Heart),
        (Value::Two, Suit::Club),
        (Value::Three, Suit::Diamond),
        (Value::Four, Suit::Spade),
        (Value::Five, Suit::Heart),
        (Value::Six, Suit::Club),
        (Value::Seven, Suit::Diamond),
        (Value::Eight, Suit::Spade),
    ])
}

#[test]
fn fish_reveals_played_cards_and_hides_replacement_draws() {
    let deck = high_deck();
    let mut game = hidden_boss_game(BossBlind::Fish, low_hand(), deck.clone());
    assert!(game.hidden_card_ids().is_empty(), "the deal is face-up");

    let played = game.available.cards()[0];
    play_card(&mut game, played);
    assert!(!game.is_card_hidden(played.id));
    assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[0].id]));
    let belief = belief_tracks_hidden(&game);
    assert_eq!(belief.hidden_positions().len(), 1);

    // Playing the hidden card reveals it and hides the next replacement.
    play_card(&mut game, deck[0]);
    assert!(!game.is_card_hidden(deck[0].id));
    assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[1].id]));
    belief_tracks_hidden(&game);
}

#[test]
fn house_hides_the_deal_through_sort_and_reveals_on_discard() {
    use balatro_rs::action::SortBy;

    let deck = high_deck();
    let mut game = hidden_boss_game(BossBlind::House, low_hand(), deck);
    for card in game.available.cards() {
        game.hide_card(card.id);
    }
    assert_eq!(game.hidden_card_ids().len(), 8);
    let hidden_before = game.hidden_card_ids().clone();

    // Sorting keeps hidden flags keyed by id.
    game.handle_action(EngineAction::SortHand(SortBy::Rank))
        .expect("sort in a blind");
    assert_eq!(game.hidden_card_ids(), &hidden_before);
    let belief = belief_tracks_hidden(&game);
    assert_eq!(belief.hidden_count(), 8);

    // The first discard ends the hidden opening; the replacement is
    // face-up and the belief now sees seven hidden slots.
    let discarded = game.available.cards()[0];
    discard_card(&mut game, discarded);
    assert!(!game.is_card_hidden(discarded.id));
    assert_eq!(game.hidden_card_ids().len(), 7);
    assert!(!game.hidden_card_ids().contains(&discarded.id));
    let belief = belief_tracks_hidden(&game);
    assert_eq!(belief.hidden_count(), 7);

    // Playing a still-hidden card reveals it; its replacement stays
    // face-up.
    let hidden_card = game
        .available
        .cards()
        .into_iter()
        .find(|card| game.is_card_hidden(card.id))
        .expect("a still-hidden card");
    play_card(&mut game, hidden_card);
    assert!(!game.is_card_hidden(hidden_card.id));
    assert_eq!(game.hidden_card_ids().len(), 6);
    belief_tracks_hidden(&game);
}

#[test]
fn mark_hides_replacement_face_cards_and_reveals_played_cards() {
    let hand = flat_hand(&[
        (Value::Jack, Suit::Heart),
        (Value::Queen, Suit::Diamond),
        (Value::King, Suit::Spade),
        (Value::Ace, Suit::Club),
        (Value::Two, Suit::Heart),
        (Value::Three, Suit::Club),
        (Value::Four, Suit::Spade),
        (Value::Five, Suit::Diamond),
    ]);
    let deck = flat_hand(&[
        (Value::Queen, Suit::Heart),
        (Value::Two, Suit::Club),
        (Value::King, Suit::Diamond),
        (Value::Six, Suit::Heart),
        (Value::Seven, Suit::Club),
        (Value::Eight, Suit::Spade),
    ]);
    let mut game = hidden_boss_game(BossBlind::Mark, hand, deck.clone());
    for card in game.available.cards() {
        if card.is_face_card() {
            game.hide_card(card.id);
        }
    }
    assert_eq!(game.hidden_card_ids().len(), 3);

    // A non-face play draws a face replacement, which hides.
    let played = game
        .available
        .cards()
        .into_iter()
        .find(|card| !card.is_face_card() && !game.is_card_hidden(card.id))
        .expect("a visible non-face card");
    play_card(&mut game, played);
    assert!(!game.is_card_hidden(played.id));
    assert!(game.is_card_hidden(deck[0].id));
    assert_eq!(game.hidden_card_ids().len(), 4);
    belief_tracks_hidden(&game);

    // A hidden face card is revealed by playing it; the next draw is a
    // non-face and stays visible.
    let hidden_face = game
        .available
        .cards()
        .into_iter()
        .find(|card| game.is_card_hidden(card.id))
        .expect("a hidden face card");
    play_card(&mut game, hidden_face);
    assert!(!game.is_card_hidden(hidden_face.id));
    assert!(!game.is_card_hidden(deck[1].id));
    assert_eq!(game.hidden_card_ids().len(), 3);
    belief_tracks_hidden(&game);
}

#[test]
fn wheel_hides_draws_by_probability_and_reveals_played_cards() {
    let deck = high_deck();
    let mut game = hidden_boss_game(BossBlind::Wheel, low_hand(), deck.clone());
    game.prob_mult = 7;

    let played = game.available.cards()[0];
    play_card(&mut game, played);
    assert!(!game.is_card_hidden(played.id));
    assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[0].id]));
    belief_tracks_hidden(&game);

    // Playing the hidden card reveals it; the next roll still hides.
    play_card(&mut game, deck[0]);
    assert!(!game.is_card_hidden(deck[0].id));
    assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[1].id]));
    belief_tracks_hidden(&game);

    // With the roll impossible, replacement draws stay face-up.
    game.prob_mult = 0;
    let visible = game
        .available
        .cards()
        .into_iter()
        .find(|card| !game.is_card_hidden(card.id))
        .expect("a visible card");
    let hidden_before = game.hidden_card_ids().clone();
    play_card(&mut game, visible);
    assert_eq!(game.hidden_card_ids(), &hidden_before);
    belief_tracks_hidden(&game);
}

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
