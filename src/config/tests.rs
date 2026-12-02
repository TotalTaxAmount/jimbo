use std::time::Duration;

use super::*;

#[test]
fn shipped_config_parses() {
    let config = Config::from_yaml(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/jimbo.yaml"
    )))
    .expect("jimbo.yaml parses");
    // The shipped file may tune the code defaults, so only validate it.
    assert!(config.micro.worlds >= 1);
    assert!(config.micro.top_plays >= 1);
    assert!((0.0..=1.0).contains(&config.micro.risk_epsilon));
}

#[test]
fn partial_config_uses_defaults() {
    let config = Config::from_yaml("micro:\n  worlds: 16\n").expect("partial config");
    assert_eq!(config.micro.worlds, 16);
    assert_eq!(config.micro.top_plays, MicroConfig::default().top_plays);
}

#[test]
fn rejects_unknown_fields() {
    assert!(Config::from_yaml("micro:\n  worldz: 4\n").is_err());
    assert!(Config::from_yaml("macro:\n  buy: true\n").is_err());
}

#[test]
fn environment_overrides_values() {
    let mut config = Config::default();
    let warnings = config.micro.apply_env_pairs([
        ("JIMBO_WORLDS", "12"),
        ("JIMBO_EPSILON", "0.25"),
        ("JIMBO_DEPTH", "2"),
        ("JIMBO_BUDGET_MS", "0"),
        ("JIMBO_TOP_PLAYS", "6"),
        ("JIMBO_ORDER_EXACT_LIMIT", "7"),
        ("JIMBO_ORDER_BUDGET_MS", "0"),
        ("JIMBO_WORLD_SEED", "42"),
        ("JIMBO_PARALLEL", "off"),
        ("UNRELATED", "ignored"),
    ]);

    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(config.micro.worlds, 12);
    assert_eq!(config.micro.risk_epsilon, 0.25);
    assert_eq!(config.micro.recursive_depth, 2);
    assert_eq!(config.micro.search_budget(), None);
    assert_eq!(config.micro.top_plays, 6);
    assert_eq!(config.micro.order_exact_limit, 7);
    assert_eq!(config.micro.order_budget(), None);
    assert_eq!(config.micro.world_seed, Some(42));
    assert!(!config.micro.parallel);
}

#[test]
fn invalid_environment_value_warns_and_keeps_value() {
    let mut config = Config::default();
    let before = config.micro.worlds;
    let warnings = config.micro.apply_env_pairs([("JIMBO_WORLDS", "many")]);

    assert_eq!(config.micro.worlds, before);
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("JIMBO_WORLDS"));
}

#[test]
fn null_and_zero_budget_mean_unlimited() {
    let mut config = Config::default();
    config.micro.search_budget_ms = Some(0);
    assert_eq!(config.micro.search_budget(), None);

    config.micro.search_budget_ms = None;
    assert_eq!(config.micro.search_budget(), None);

    config.micro.search_budget_ms = Some(250);
    assert_eq!(
        config.micro.search_budget(),
        Some(Duration::from_millis(250))
    );
}

#[test]
fn joint_eval_cap_parses_and_zero_is_unlimited() {
    let config = Config::from_yaml("micro:\n  joint_max_evals: 2500\n").expect("joint cap config");
    assert_eq!(config.micro.joint_max_evals(), Some(2500));

    let mut config = MicroConfig::default();
    let warnings = config.apply_env_pairs([
        ("JIMBO_JOINT_MAX_EVALS", "1500"),
        ("JIMBO_JOINT_BUDGET_MS", "0"),
        ("JIMBO_FAST_SCORING", "false"),
    ]);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(config.joint_max_evals(), Some(1500));
    assert_eq!(config.joint_budget(), None);
    assert!(!config.fast_scoring);

    config.joint_max_evals = Some(0);
    assert_eq!(config.joint_max_evals(), None);
}

#[test]
fn economy_settings_parse_from_yaml() {
    let config = Config::from_yaml(
        "micro:\n  allow_farming: false\n  farm_risk: 0.01\n  farm_min_gain: 2.5\n  farm_max_k: 4\n  farm_worlds: 32\n  farm_finishers: 3\n  money_weight: 1.5\n  econ_discards: false\n  reserve_finisher: false\n",
    )
    .expect("economy config");
    assert!(!config.micro.allow_farming);
    assert!((config.micro.farm_risk - 0.01).abs() < 1e-9);
    assert!((config.micro.farm_min_gain - 2.5).abs() < 1e-9);
    assert_eq!(config.micro.farm_max_k, 4);
    assert_eq!(config.micro.farm_worlds, 32);
    assert_eq!(config.micro.farm_finishers, 3);
    assert!((config.micro.money_weight - 1.5).abs() < 1e-9);
    assert!(!config.micro.econ_discards);
    assert!(!config.micro.reserve_finisher);
}

#[test]
fn economy_environment_and_sanitize() {
    let mut config = MicroConfig::default();
    let warnings = config.apply_env_pairs([
        ("JIMBO_ALLOW_FARMING", "false"),
        ("JIMBO_FARM_RISK", "0.05"),
        ("JIMBO_FARM_MIN_GAIN", "2.5"),
        ("JIMBO_FARM_MAX_K", "5"),
        ("JIMBO_FARM_WORLDS", "24"),
        ("JIMBO_FARM_FINISHERS", "4"),
        ("JIMBO_MONEY_WEIGHT", "1.5"),
        ("JIMBO_ECON_DISCARDS", "false"),
        ("JIMBO_RESERVE_FINISHER", "false"),
    ]);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(!config.allow_farming);
    assert!((config.farm_risk - 0.05).abs() < 1e-9);
    assert!((config.farm_min_gain - 2.5).abs() < 1e-9);
    assert_eq!(config.farm_max_k, 5);
    assert_eq!(config.farm_worlds, 24);
    assert_eq!(config.farm_finishers, 4);
    assert!((config.money_weight - 1.5).abs() < 1e-9);
    assert!(!config.econ_discards);
    assert!(!config.reserve_finisher);

    let mut invalid = MicroConfig {
        farm_risk: 2.0,
        farm_min_gain: -1.0,
        farm_max_k: 0,
        farm_worlds: 0,
        farm_finishers: 0,
        money_weight: -2.0,
        ..MicroConfig::default()
    };
    let warnings = invalid.sanitize();
    assert_eq!(warnings.len(), 6);
    assert_eq!(invalid.farm_risk, 1.0);
    assert_eq!(invalid.farm_min_gain, 0.0);
    assert_eq!(invalid.farm_max_k, 1);
    assert_eq!(invalid.farm_worlds, 1);
    assert_eq!(invalid.farm_finishers, 1);
    assert_eq!(invalid.money_weight, 0.0);
}

#[test]
fn optional_seed_accepts_none() {
    let mut config = MicroConfig {
        world_seed: Some(7),
        ..MicroConfig::default()
    };
    let warnings = config.apply_env_pairs([("JIMBO_WORLD_SEED", "none")]);

    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(config.world_seed, None);
}
