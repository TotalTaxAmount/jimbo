use std::{fs, io::Cursor, path::PathBuf};

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    deck::Deck,
    joker::{Jokers, TheJoker},
    stage::{Blind, Stage},
};
use balatro_types::{BossBlind, DeckVariant, Stake};
use jimbo::engine::{MacroAction, micro::Micro};
use serde_json::{Value as JsonValue, json};

use super::*;
use crate::cli::{load_micro_config, parse_cli_from, parse_u64};
use jimbo::engine::macros::observation::blind_key;

#[test]
fn parses_hex_and_decimal_seeds() {
    assert_eq!(parse_u64("123").unwrap(), 123);
    assert_eq!(parse_u64("0x5EED").unwrap(), 0x5EED);
    assert!(parse_u64("nope").is_err());
}

#[test]
fn parses_the_documented_cli() {
    let cli = parse_cli_from(
        [
            "--seed",
            "1",
            "--ante-cap",
            "3",
            "--deck",
            "blue deck",
            "--stake",
            "RED",
            "--config",
            "custom.yaml",
            "--policy",
            "external",
            "--max-steps",
            "9",
            "--fixture",
            "fixture.json",
        ]
        .into_iter()
        .map(str::to_string),
    )
    .expect("cli");
    assert_eq!(cli.seed, Some(1));
    assert_eq!(cli.ante_cap, Some(3));
    assert_eq!(cli.deck, Some(DeckVariant::Blue));
    assert_eq!(cli.stake, Some(Stake::Red));
    assert_eq!(cli.config, Some(PathBuf::from("custom.yaml")));
    assert_eq!(cli.policy, Some(Policy::External));
    assert_eq!(cli.max_steps, Some(9));
    assert_eq!(cli.fixture, Some(PathBuf::from("fixture.json")));
}

#[test]
fn deck_and_stake_parsers_accept_cli_forms() {
    let cli = parse_cli_from(
        ["--seed", "1", "--deck", "b_red", "--stake", "White Stake"]
            .into_iter()
            .map(str::to_string),
    )
    .expect("cli");
    assert_eq!(cli.deck, Some(DeckVariant::Red));
    assert_eq!(cli.stake, Some(Stake::White));

    let error = parse_cli_from(["--deck", "Platinum"].into_iter().map(str::to_string))
        .expect_err("unknown deck");
    assert!(error.contains("--deck"), "{error}");
    assert!(error.contains("Platinum"), "{error}");

    let error = parse_cli_from(["--stake", "Diamond"].into_iter().map(str::to_string))
        .expect_err("unknown stake");
    assert!(error.contains("--stake"), "{error}");
    assert!(error.contains("Diamond"), "{error}");
}

#[test]
fn unknown_top_level_yaml_keys_are_ignored() {
    let path = std::env::temp_dir().join(format!(
        "jimbo-env-config-{}-{}.yaml",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    fs::write(
        &path,
        "cases: 10\nmode: run\nmicro:\n  worlds: 1\n  search_budget_ms: 0\n",
    )
    .expect("write config");
    let micro = load_micro_config(&path).expect("config");
    fs::remove_file(&path).ok();
    assert_eq!(micro.worlds, 1);
}

#[test]
fn end_reasons_are_stable() {
    assert_eq!(end_reason(RunEnd::Win), "win");
    assert_eq!(end_reason(RunEnd::Lose), "lose");
    assert_eq!(end_reason(RunEnd::StepCap), "step_cap");
}

#[test]
fn blind_names_match_the_observation_vocabulary() {
    assert_eq!(blind_key(Blind::Small), "small");
    assert_eq!(blind_key(Blind::Big), "big");
    assert_eq!(blind_key(Blind::Boss), "boss");
}

#[test]
fn serialized_action_records_use_the_macro_serde_shape() {
    let action = MacroAction::BuyJoker(2);
    let value = serde_json::to_value(&action).expect("serialize");
    assert_eq!(value, json!({"BuyJoker": 2}));
    assert_eq!(action.key(), "buy_joker:2");
}

fn blind_decision_game(boss: BossBlind) -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(boss);
    game.available = Available::from_cards(vec![(Card::new(Value::Ace, Suit::Heart), false)]);
    game.deck = Deck::new();
    game.jokers = vec![Jokers::TheJoker(TheJoker::default())];
    game.effect_registry
        .register_jokers(game.jokers.clone(), &game.clone());
    game.required_score_override = Some(1.0);
    game.plays = 4;
    game.discards_remaining = 0;
    game
}

fn run_env_once(
    mut game: Game,
    policy: Policy,
    max_steps: usize,
    input: &str,
) -> (Game, RunEnd, Vec<JsonValue>) {
    let micro = Micro::default();
    let macros = Macro::default();
    let run_config = RunConfig {
        max_steps,
        ..RunConfig::new(1)
    };
    let mut reader = Cursor::new(input.as_bytes());
    let mut output = Vec::new();
    let end = {
        let mut env = Env {
            game: &mut game,
            policy,
            run_config: &run_config,
            ante_cap: 8,
            micro: &micro,
            macros: &macros,
            reader: &mut reader,
            writer: &mut output,
            steps: 0,
            blind_steps: 0,
            blind_intent: None,
            micro_context: MicroContext::default(),
        };
        env.run().expect("env run")
    };
    let records = String::from_utf8(output)
        .expect("utf8 output")
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON line"))
        .collect();
    (game, end, records)
}

#[test]
fn external_blind_decision_sells_a_joker_then_reprompts_and_runs_micro() {
    let game = blind_decision_game(BossBlind::VerdantLeaf);
    let legal = jimbo::engine::macros::legal_macro_actions(&game);
    let sell_index = legal
        .iter()
        .position(|action| *action == MacroAction::SellJoker(0))
        .expect("blind decision exposes the Joker sale");
    // The sale leaves no real action, so the env synthesizes one ContinueBlind
    // decision before handing the blind to Micro.
    let input = format!("{{\"action_index\":{sell_index}}}\n{{\"action_index\":0}}\n");

    let (game, end, records) = run_env_once(game, Policy::External, 2, &input);

    let decision = &records[0];
    assert_eq!(decision["type"], "decision");
    assert_eq!(
        decision["stage"], "blind",
        "the decision is a blind macro step"
    );
    let actions = decision["legal_actions"].as_array().expect("legal actions");
    assert_eq!(actions.last().expect("last")["key"], "continue_blind");
    assert_eq!(
        records[1]["stage"], "blind",
        "a non-continue action is followed by another blind decision"
    );
    assert_eq!(
        records[1]["legal_actions"].as_array().expect("legal")[0]["key"],
        "continue_blind"
    );
    assert_eq!(
        game.active_boss(),
        None,
        "the sold Joker disabled Verdant Leaf"
    );
    assert_eq!(
        game.stage,
        Stage::PostBlind(),
        "Micro ran after ContinueBlind and cleared the blind"
    );
    assert_eq!(end, RunEnd::StepCap, "the harness cap bounds the test run");
}

#[test]
fn external_continue_blind_falls_through_to_micro() {
    let game = blind_decision_game(BossBlind::Club);
    let legal = jimbo::engine::macros::legal_macro_actions(&game);
    let continue_index = legal
        .iter()
        .position(|action| *action == MacroAction::ContinueBlind)
        .expect("blind decision exposes ContinueBlind");
    let input = format!("{{\"action_index\":{continue_index}}}\n");

    let (game, _end, records) = run_env_once(game, Policy::External, 1, &input);

    assert_eq!(records[0]["stage"], "blind");
    assert_eq!(
        records[0]["legal_actions"].as_array().expect("legal")[continue_index]["key"],
        "continue_blind"
    );
    assert_eq!(
        game.stage,
        Stage::PostBlind(),
        "ContinueBlind is a no-op and Micro advances the blind"
    );
}

#[test]
fn probing_continue_blind_runs_one_micro_step() {
    let game = blind_decision_game(BossBlind::Club);
    let legal = jimbo::engine::macros::legal_macro_actions(&game);
    let continue_index = legal
        .iter()
        .position(|action| *action == MacroAction::ContinueBlind)
        .expect("blind decision exposes ContinueBlind");
    let micro = Micro::default();
    let run_config = RunConfig {
        max_steps: 3,
        ..RunConfig::new(1)
    };

    let probe = probe_action(
        &game,
        &MicroContext::default(),
        continue_index,
        &legal[continue_index],
        &micro,
        None,
        &run_config,
        8,
        0,
    )
    .expect("probe ContinueBlind");

    assert_eq!(probe["action_index"], continue_index);
    assert_eq!(
        probe["stage"], "post_blind",
        "ContinueBlind runs exactly one Micro step"
    );
    assert_eq!(probe["done"], false);
}

#[test]
fn probing_a_blind_sale_reports_the_next_blind_decision() {
    let game = blind_decision_game(BossBlind::VerdantLeaf);
    let legal = jimbo::engine::macros::legal_macro_actions(&game);
    let sell_index = legal
        .iter()
        .position(|action| *action == MacroAction::SellJoker(0))
        .expect("blind decision exposes the Joker sale");
    let micro = Micro::default();
    let run_config = RunConfig {
        max_steps: 3,
        ..RunConfig::new(1)
    };

    let probe = probe_action(
        &game,
        &MicroContext::default(),
        sell_index,
        &legal[sell_index],
        &micro,
        None,
        &run_config,
        8,
        0,
    )
    .expect("probe the blind sale");

    assert_eq!(probe["action_index"], sell_index);
    assert_eq!(
        probe["stage"], "blind",
        "a non-continue blind action does not run Micro"
    );
    assert_eq!(probe["done"], false);
}
