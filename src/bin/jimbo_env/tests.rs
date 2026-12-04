use std::{fs, path::PathBuf};

use balatro_rs::stage::Blind;
use balatro_types::{DeckVariant, Stake};
use jimbo::engine::MacroAction;
use serde_json::json;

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
