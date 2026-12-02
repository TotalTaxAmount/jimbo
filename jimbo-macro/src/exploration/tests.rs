use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    consumable::Consumable,
    deck::Deck,
    joker::{Jokers, TheJoker},
    pack::{OpenPackState, PackContent},
    planet::Planets,
    shop::ShopOffer,
    stage::{Blind, Stage},
    tarot::Tarot,
};

use super::*;

fn shop_game() -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Shop();
    game.money = 100;
    game.reroll_cost = 5;
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        4,
        false,
    ));
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Planet(Planets::Mercury),
        3,
        false,
    ));
    game.jokers.push(Jokers::TheJoker(TheJoker::default()));
    game.consumables.push(Consumable::Planet(Planets::Mars));
    game
}

fn open_pack_game() -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::PackOpen();
    game.deck = Deck::new();
    game.available = Available::from_cards(
        [
            Card::new(Value::Ace, Suit::Spade),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Club),
        ]
        .into_iter()
        .map(|card| (card, false))
        .collect(),
    );
    game.open_pack = Some(OpenPackState {
        contents: vec![
            PackContent::Tarot(Tarot::Star),
            PackContent::Joker(Jokers::TheJoker(TheJoker::default())),
        ],
        picks_remaining: 1,
        description: "test pack".to_string(),
    });
    game
}

fn blind_game() -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game
}

#[test]
fn epsilon_one_only_samples_legal_actions_and_covers_exploration_paths() {
    let game = shop_game();
    let legal = legal_macro_actions(&game);
    assert!(legal.len() > 4);
    let mut saw_sell_joker = false;
    let mut saw_sell_consumable = false;
    let mut saw_use_consumable = false;
    let mut saw_reroll = false;

    for step in 0..512 {
        let mut rng = exploration_rng(0xABBA, "shop-run", step);
        let action =
            choose_action(&game, Some(MacroAction::LeaveShop), 1.0, &mut rng).expect("legal");
        assert!(
            legal.contains(&action),
            "sampled an action outside the legal list: {action:?}"
        );
        match action {
            MacroAction::SellJoker(_) => saw_sell_joker = true,
            MacroAction::SellConsumable(_) => saw_sell_consumable = true,
            MacroAction::UseConsumable { .. } => saw_use_consumable = true,
            MacroAction::Reroll => saw_reroll = true,
            _ => {}
        }
    }

    assert!(saw_sell_joker, "exploration never sold a Joker");
    assert!(saw_sell_consumable, "exploration never sold a consumable");
    assert!(saw_use_consumable, "exploration never used a consumable");
    assert!(saw_reroll, "exploration never rerolled");

    let game = open_pack_game();
    let legal = legal_macro_actions(&game);
    let mut saw_target_pick = false;
    let mut saw_plain_pick = false;
    for step in 0..512 {
        let mut rng = exploration_rng(0xABBA, "pack-run", step);
        let action =
            choose_action(&game, Some(MacroAction::SkipPack), 1.0, &mut rng).expect("legal");
        assert!(
            legal.contains(&action),
            "sampled an action outside the legal list: {action:?}"
        );
        if let MacroAction::PickPackCard { targets, .. } = &action {
            if targets.is_empty() {
                saw_plain_pick = true;
            } else {
                saw_target_pick = true;
            }
        }
    }
    assert!(saw_target_pick, "exploration never picked a target card");
    assert!(saw_plain_pick, "exploration never picked a plain card");
}

#[test]
fn same_seed_and_run_id_reproduce_the_action_sequence() {
    let game = shop_game();
    let sequence = |run_id: &str| -> Vec<MacroAction> {
        (0..64)
            .map(|step| {
                let mut rng = exploration_rng(0x5EED, run_id, step);
                choose_action(&game, Some(MacroAction::LeaveShop), 0.7, &mut rng).expect("legal")
            })
            .collect()
    };

    assert_eq!(sequence("campaign-0"), sequence("campaign-0"));
    assert_ne!(sequence("campaign-0"), sequence("campaign-1"));
}

#[test]
fn labeled_choice_reports_sampler_provenance() {
    let game = shop_game();
    let policy = Some(MacroAction::LeaveShop);

    let mut rng = exploration_rng(0xABBA, "labeled-run", 0);
    let sampled = choose_action_labeled(&game, policy.clone(), 1.0, &mut rng);
    assert!(sampled.action.is_some());
    assert!(sampled.exploratory);

    let mut rng = exploration_rng(0xABBA, "labeled-run", 0);
    let policy_choice = choose_action_labeled(&game, policy.clone(), 0.0, &mut rng);
    assert_eq!(policy_choice.action, policy);
    assert!(!policy_choice.exploratory);

    let blind = blind_game();
    let choice = Exploration::new(1.0, 7, "blind-run").choose_labeled(
        &blind,
        Some(MacroAction::SelectBlind(Blind::Small)),
        0,
    );
    assert_eq!(choice.action, Some(MacroAction::SelectBlind(Blind::Small)));
    assert!(!choice.exploratory);
}

#[test]
fn disabled_exploration_returns_the_policy_action() {
    let game = shop_game();
    let exploration = Exploration::disabled();
    assert!(!exploration.is_active());
    assert_eq!(
        exploration.choose(&game, Some(MacroAction::BuyJoker(0)), 3),
        Some(MacroAction::BuyJoker(0))
    );

    let mut rng = exploration_rng(1, "run", 0);
    assert_eq!(
        choose_action(&game, Some(MacroAction::BuyJoker(0)), 0.0, &mut rng),
        Some(MacroAction::BuyJoker(0))
    );
}

#[test]
fn blind_stages_are_never_explored() {
    let game = blind_game();
    let exploration = Exploration::new(1.0, 7, "blind-run");
    assert_eq!(exploration.choose(&game, None, 0), None);
    assert_eq!(
        exploration.choose(&game, Some(MacroAction::SelectBlind(Blind::Small)), 0),
        Some(MacroAction::SelectBlind(Blind::Small))
    );
}
