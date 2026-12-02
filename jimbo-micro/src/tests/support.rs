use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    deck::Deck,
    game::Game,
    joker::Jokers,
    stage::{Blind, Stage},
};

use crate::rollout::World;
use crate::{Action, Micro, Plan};

pub(crate) fn game_with(hand: Vec<Card>, jokers: Vec<Jokers>) -> Game {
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
pub(crate) fn economy_micro() -> Micro {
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
pub(crate) fn deterministic_micro() -> Micro {
    use jimbo_types::MicroConfig;

    Micro::with_config(MicroConfig {
        search_budget_ms: None,
        order_budget_ms: None,
        joint_budget_ms: None,
        ..MicroConfig::default()
    })
}

pub(crate) fn deterministic_game() -> Game {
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

pub(crate) fn world_ids(worlds: &[World]) -> Vec<Vec<usize>> {
    worlds
        .iter()
        .map(|world| world.deck.iter().map(|card| card.id).collect())
        .collect()
}

pub(crate) fn belief_micro() -> Micro {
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

/// Two Jokers whose combined score depends on their order: Blueprint
/// copies the Joker to its right, so [Blueprint, TheJoker] is +8 Mult and
/// [TheJoker, Blueprint] is only +4 Mult.
pub(crate) fn position_jokers() -> (Jokers, Jokers) {
    let mut blueprint = Jokers::from_id("j_blueprint").expect("blueprint");
    blueprint.set_instance_id(1);
    let mut the_joker = Jokers::from_id("j_joker").expect("the joker");
    the_joker.set_instance_id(2);
    (blueprint, the_joker)
}

pub(crate) fn joker_micro() -> Micro {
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

pub(crate) fn hide_all_jokers(game: &mut Game) {
    let ids: Vec<usize> = game
        .jokers
        .iter()
        .map(|joker| joker.instance_id())
        .collect();
    for id in ids {
        game.hide_joker(id);
    }
}

pub(crate) fn amber_acorn_game(hand: Vec<Card>, jokers: Vec<Jokers>) -> Game {
    let mut game = game_with(hand, jokers);
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(balatro_types::BossBlind::AmberAcorn);
    hide_all_jokers(&mut game);
    game
}

pub(crate) fn ambiguous_micro() -> Micro {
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

pub(crate) fn hidden_single_card(value: Value) -> Game {
    let mut card = Card::new(value, Suit::Heart);
    card.id = 9001;
    let mut game = game_with(vec![card], Vec::new());
    game.seed = 12_345;
    game.hide_card(9001);
    game
}

pub(crate) fn dig_game() -> Game {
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

pub(crate) fn plan_signature(plan: &Plan) -> (String, Vec<usize>, usize, Option<u64>, Option<u64>) {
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
