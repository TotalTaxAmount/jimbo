use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

use balatro_rs::{
    card::{Card, Edition, Suit, Value, card_display},
    game::ScoreEvaluation,
    joker::Jokers,
    stage::{Blind, Stage},
};
use balatro_types::{BossBlind, DeckVariant, Stake};
use jimbo::{
    config::MicroConfig,
    engine::{
        Macro,
        fixture::RunFixture,
        macros::{
            SearchConfig, SuccessiveHalvingConfig, TransitionRecord, fast_micro_config,
            legal_macro_actions,
        },
        micro::{Action as MicroAction, Micro, Plan},
        run::{MacroCounts, RunConfig, RunEnd, new_run, play_run},
    },
};

use crate::{
    cases::{GeneratedCase, ante_base, boss_multiplier, case_seed, generate_case, target_for},
    cli::{Cli, apply_run_seed_options, parse_cli_from},
    config::{BenchConfig, BenchMode, apply_micro_flags, budgets_unlimited},
    fixtures::FixtureRun,
    modes::{
        SearchFixtureResult, build_search_config, halving_label, run_runs, run_search_fixture,
    },
    plan::{apply_and_validate, apply_plan_only, plan_from_json, plan_json, plan_signature},
    replay::replay_failure,
    report::{Summary, write_failure},
    restore::{
        build_restore_spec, diff_restore, edition_name, live_ante_scaling, map_hand_indices,
        restore_json,
    },
};

fn card_fingerprint(card: &Card) -> String {
    format!(
        "{}:{:?}:{:?}:{:?}:{}",
        card_display(card),
        card.enhancement,
        card.seal,
        card.edition,
        card.bonus_chips
    )
}

fn joker_fingerprint(joker: &Jokers) -> String {
    format!(
        "{}:{:?}:{:?}:{:?}",
        joker.id(),
        joker.edition(),
        joker.stickers(),
        joker.state()
    )
}

fn case_fingerprint(case: &GeneratedCase) -> String {
    let game = &case.game;
    let hand: Vec<String> = game
        .available
        .cards()
        .iter()
        .map(card_fingerprint)
        .collect();
    let deck: Vec<String> = game.deck.cards().iter().map(card_fingerprint).collect();
    let discarded: Vec<String> = game.discarded.iter().map(card_fingerprint).collect();
    let jokers: Vec<String> = game.jokers.iter().map(joker_fingerprint).collect();
    format!(
        "ante={:?} blind={:?} boss={:?} target={} score={} money={} plays={} discards={} round={} hand={hand:?} deck={deck:?} discarded={discarded:?} jokers={jokers:?}",
        game.ante_current,
        game.blind,
        game.current_boss,
        game.required_score(),
        game.score,
        game.money,
        game.plays,
        game.discards_remaining,
        game.round
    )
}

#[test]
fn generator_is_deterministic() {
    let config = BenchConfig::default();
    let first = generate_case(&config, 0xDEAD_BEEF, 7).expect("first case");
    let second = generate_case(&config, 0xDEAD_BEEF, 7).expect("second case");
    assert_eq!(case_fingerprint(&first), case_fingerprint(&second));
}

#[test]
fn generated_states_are_well_formed() {
    let config = BenchConfig::default();
    for index in 0..25 {
        let case = generate_case(&config, 1234, index).expect("case");
        assert!(!case.game.available.cards().is_empty());
        assert!(matches!(case.game.stage, Stage::Blind(_)));
        assert!(case.game.blind.is_some());
        assert!(case.game.required_score() > 0.0);
        assert!(case.game.available.cards().len() <= 12);
        let mut ids = HashSet::new();
        for joker in &case.game.jokers {
            assert!(joker.instance_id() > 0);
            assert!(ids.insert(joker.instance_id()));
        }
    }
}

#[test]
fn generated_cases_carry_the_selected_deck_and_stake() {
    let config = BenchConfig {
        jokers_min: 0,
        jokers_max: 0,
        deck: DeckVariant::Blue,
        stake: Stake::Red,
        ..BenchConfig::default()
    };
    let case = generate_case(&config, 7, 2).expect("case");

    assert_eq!(case.meta.deck, DeckVariant::Blue);
    assert_eq!(case.meta.stake, Stake::Red);
    assert_eq!(case.game.deck_variant, DeckVariant::Blue);
    assert_eq!(case.game.stake, Stake::Red);
    assert_eq!(case.game.config.deck, DeckVariant::Blue);
    assert_eq!(case.game.config.stake, Stake::Red);
    assert_eq!(case.game.plays_per_round(), 5, "Blue Deck's extra hand");
    assert_eq!(
        case.game.discards_per_round(),
        3,
        "non-Red decks start from the base three discards"
    );
    assert!((4..=6).contains(&case.game.plays), "{}", case.game.plays);
    assert!(
        (2..=4).contains(&case.game.discards_remaining),
        "{}",
        case.game.discards_remaining
    );
}

#[test]
fn generated_cases_reject_unsupported_setups() {
    let config = BenchConfig {
        deck: DeckVariant::Erratic,
        ..BenchConfig::default()
    };
    let error = generate_case(&config, 7, 0)
        .err()
        .expect("Erratic is unsupported");
    assert!(error.contains("unsupported deck/stake"), "{error}");
    assert!(error.contains("Erratic Deck"), "{error}");
}

#[test]
fn replay_round_trips_a_generated_case() {
    let config = BenchConfig::default();
    let case = generate_case(&config, 99, 3).expect("case");
    let micro = Micro::with_config(MicroConfig {
        worlds: 1,
        recursive_depth: 0,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        top_plays: 1,
        joint_candidates: 0,
        rank_candidates: 0,
        root_candidates: 1,
        next_rank_actions: 0,
        ..MicroConfig::default()
    });
    let plan = micro.decide(&case.game);
    apply_and_validate(&case.game, &plan).expect("generated plan applies");

    let directory = std::env::temp_dir().join(format!("jimbo-bench-replay-{}", std::process::id()));
    let failure_config = BenchConfig {
        failures: directory.clone(),
        ..BenchConfig::default()
    };
    let path = write_failure(
        &failure_config,
        case.meta,
        &case.game,
        Some(&plan),
        "test",
        "synthetic replay fixture",
    )
    .expect("write failure");
    assert!(replay_failure(&path, &micro).expect("replay"));
    let _ = fs::remove_dir_all(directory);
}

#[test]
fn restore_spec_covers_a_generated_case() {
    let config = BenchConfig::default();
    let case = generate_case(&config, 7, 1).expect("case");
    let spec = build_restore_spec(&case.game).expect("spec");

    assert_eq!(spec.ante, case.game.ante_current.as_usize());
    assert_eq!(spec.target, case.game.required_score());
    assert_eq!(spec.cards.len(), case.game.available.cards().len());
    assert_eq!(spec.deck.len(), case.game.deck.cards().len());
    assert_eq!(spec.discard.len(), case.game.discarded.len());
    assert_eq!(spec.jokers.len(), case.game.jokers.len());
    assert_eq!(spec.cards[0].id, case.game.available.cards()[0].id);
    assert_eq!(spec.hand_levels.as_object().expect("hand levels").len(), 12);

    let scaling = live_ante_scaling(&spec);
    let multiplier = match spec.blind {
        Blind::Small => 1.0,
        Blind::Big => 1.5,
        Blind::Boss => boss_multiplier(spec.boss),
    };
    let live_target = ante_base(spec.ante) * multiplier * scaling;
    assert!((live_target - spec.target).abs() <= 1.0);

    let json = restore_json(&spec);
    assert!(json.get("jokers").expect("jokers").is_array());
    assert!(json.get("cards").expect("cards").is_array());
    assert!(json.get("deck").expect("deck").is_array());
    assert!(json.get("discard").expect("discard").is_array());
    assert!(json.get("blind_hands").expect("blind hands").is_array());
    assert_eq!(
        json["cards"][0]["id"].as_u64(),
        Some(case.game.available.cards()[0].id as u64)
    );
    assert_eq!(edition_name(Edition::Polychrome), "POLYCHROME");
}

#[test]
fn ante_base_uses_the_endless_formula() {
    assert_eq!(ante_base(8), 50_000.0);
    assert_eq!(ante_base(9), 110_000.0);
    assert_eq!(ante_base(10), 560_000.0);
    assert_eq!(ante_base(11), 7_200_000.0);
    assert_eq!(ante_base(12), 300_000_000.0);
    assert_eq!(ante_base(13), 47_000_000_000.0);
}

#[test]
fn generated_targets_stay_finite_through_ante_38() {
    // Ante 15 is past u32 and ante 20 past u64; both must stay exact.
    assert!((ante_base(15) / 7.7e16 - 1.0).abs() < 1e-9);
    assert!(ante_base(20) > usize::MAX as f64);
    assert!((ante_base(20) / 4.3e43 - 1.0).abs() < 1e-6);

    // Boss multipliers stay finite through the last finite ante.
    for blind in [Blind::Small, Blind::Big, Blind::Boss] {
        let target = target_for(38, blind, BossBlind::VioletVessel);
        assert!(target.is_finite(), "ante 38 {blind:?} target: {target:e}");
        assert!(target > 0.0);
    }

    // Ante 39 overflows f64; infinity propagates rather than saturating.
    assert_eq!(ante_base(39), f64::INFINITY);
    assert!(target_for(39, Blind::Big, BossBlind::Wall).is_infinite());
}

#[test]
fn full_run_terminates_within_the_step_cap() {
    let micro = Micro::with_config(MicroConfig {
        worlds: 1,
        recursive_depth: 0,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        parallel: false,
        ..MicroConfig::default()
    });
    let run_config = RunConfig::new(1);

    let run = |seed: u64| {
        let mut game = new_run(seed, 1);
        play_run(
            &mut game,
            &run_config,
            &Macro::default(),
            |game, _intent| {
                let plan = micro.decide(game);
                let applied =
                    apply_plan_only(game, &plan).map_err(|error| error.message().to_string())?;
                *game = applied.after;
                Ok(())
            },
        )
        .expect("full run")
    };

    let first = run(0x5EED_1234);
    assert!(matches!(first.end, RunEnd::Win | RunEnd::Lose));
    assert!(first.steps <= run_config.max_steps);
    assert!(first.steps > 0);
    assert_eq!(first.final_ante, 1);
    assert!(first.macro_counts.select_blind >= 1);
}

#[test]
fn plan_indices_remap_by_card_id() {
    let ace = Card::new(Value::Ace, Suit::Heart);
    let king = Card::new(Value::King, Suit::Spade);
    let source = vec![ace, king];
    let live = vec![king, ace];
    assert_eq!(
        map_hand_indices(&source, &live, &[0, 1], "play").expect("map"),
        vec![1, 0]
    );
}

#[test]
fn restore_diff_is_empty_for_the_same_state() {
    let config = BenchConfig::default();
    let case = generate_case(&config, 11, 4).expect("case");
    assert!(diff_restore(&case.game, &case.game).is_empty());
}

#[test]
fn plan_json_round_trips() {
    let plan = Plan {
        joker_order: Some(vec![2, 0, 1]),
        hand_order: Some(vec![3, 1, 0, 2]),
        action: MicroAction::Play,
        play_count: 2,
        fallback_play: vec![3, 1],
        predicted: Some(ScoreEvaluation {
            score: 123.0,
            money_delta: 2.0,
            min_score: 100.0,
            max_score: 140.0,
            triggers: 2,
            exact: false,
            jokers_after: Vec::new(),
        }),
        p_clear: Some(0.5),
        expected_cash: Some(7.0),
    };
    let json = plan_json(&plan);
    let parsed = plan_from_json(&json).expect("parse");
    assert_eq!(plan_signature(&plan), plan_signature(&parsed));
}

#[test]
fn depth_metrics_respect_the_ante_cap() {
    let summary = Summary {
        ante_cap: 8,
        run_ends: vec![(8, RunEnd::Win), (8, RunEnd::Lose), (5, RunEnd::Lose)],
        ..Summary::default()
    };
    assert_eq!(summary.wins_at_ante(8), Some(1));
    assert_eq!(summary.reached_at_ante(8), Some(2));
    assert_eq!(summary.reached_at_ante(10), None);

    let above = Summary {
        ante_cap: 10,
        run_ends: vec![
            (10, RunEnd::Win),
            (9, RunEnd::Lose),
            (8, RunEnd::Lose),
            (7, RunEnd::Lose),
        ],
        ..Summary::default()
    };
    // Final ante above 8 means the ante-8 Boss was beaten.
    assert_eq!(above.wins_at_ante(8), Some(2));
    assert_eq!(above.reached_at_ante(10), Some(1));
    assert_eq!(above.reached_at_ante(15), None);

    let below = Summary {
        ante_cap: 5,
        ..Summary::default()
    };
    assert_eq!(below.wins_at_ante(8), None);
    assert_eq!(below.reached_at_ante(10), None);
}

#[test]
fn depth_metrics_are_real_above_ante_ten() {
    // A high-cap fixture that wins at the cap reports real depth
    // probabilities for every cap it reaches and N/A past it.
    let summary = Summary {
        ante_cap: 15,
        run_ends: vec![(15, RunEnd::Win), (12, RunEnd::Lose), (10, RunEnd::Lose)],
        ..Summary::default()
    };
    assert_eq!(summary.reached_at_ante(10), Some(3));
    assert_eq!(summary.reached_at_ante(15), Some(1));
    assert_eq!(summary.reached_at_ante(20), None);
    assert_eq!(summary.wins_at_ante(8), Some(3));
}

#[test]
fn summary_merge_accumulates_run_metrics() {
    let first = Summary {
        mode: "run",
        cases: 1,
        ok: 1,
        ante_cap: 8,
        wins: 1,
        run_antes: vec![8],
        run_ends: vec![(8, RunEnd::Win)],
        win_antes: vec![8],
        macro_counts: MacroCounts {
            select_blind: 2,
            ..MacroCounts::default()
        },
        ..Summary::default()
    };
    let second = Summary {
        mode: "run",
        cases: 1,
        ok: 1,
        ante_cap: 10,
        losses: 1,
        run_antes: vec![4],
        run_ends: vec![(4, RunEnd::Lose)],
        macro_counts: MacroCounts {
            select_blind: 3,
            ..MacroCounts::default()
        },
        ..Summary::default()
    };
    let mut merged = Summary::default();
    merged.merge(&first);
    merged.merge(&second);
    assert_eq!(merged.cases, 2);
    assert_eq!(merged.wins, 1);
    assert_eq!(merged.losses, 1);
    assert_eq!(merged.ante_cap, 10);
    assert_eq!(merged.run_ends, vec![(8, RunEnd::Win), (4, RunEnd::Lose)]);
    assert_eq!(merged.macro_counts.select_blind, 5);
    assert_eq!(merged.reached_at_ante(10), Some(0));
    assert_eq!(merged.reached_at_ante(15), None);
}

fn deterministic_run_config() -> BenchConfig {
    BenchConfig {
        mode: BenchMode::Run,
        cases: 1,
        ante_cap: 1,
        micro: MicroConfig {
            worlds: 1,
            recursive_depth: 0,
            search_budget_ms: None,
            joint_budget_ms: None,
            order_budget_ms: None,
            parallel: false,
            ..MicroConfig::default()
        },
        ..BenchConfig::default()
    }
}

fn transition_log_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("jimbo-bench-{label}-{}.jsonl", std::process::id()))
}

fn read_transitions(path: &Path) -> Vec<TransitionRecord> {
    fs::read_to_string(path)
        .expect("read transition log")
        .lines()
        .map(|line| serde_json::from_str(line).expect("parse transition record"))
        .collect()
}

#[test]
fn run_seed_plays_one_exact_logged_run() {
    let config = deterministic_run_config();
    let micro = Micro::with_config(config.micro.clone());
    let path = transition_log_path("exact-run-seed");
    let _ = fs::remove_file(&path);

    let summary = run_runs(
        &config,
        &micro,
        0xDEAD_BEEF,
        Some(3),
        0.0,
        None,
        Some(&path),
        None,
        FixtureRun::default(),
    )
    .expect("exact run");

    assert_eq!(summary.cases, 1);
    assert_eq!(summary.run_ends.len(), 1);
    let records = read_transitions(&path);
    assert!(!records.is_empty());
    assert!(
        records.iter().all(|record| record.run_id == "run-3"),
        "--run-seed logs a run-<seed> id"
    );
    assert!(
        records.iter().all(|record| record.seed == 3),
        "the campaign seed does not affect an exact run"
    );
    let terminal = records.last().expect("terminal record");
    assert!(terminal.done, "the last record is terminal");
    assert!(terminal.final_ante.is_some());
    assert!(terminal.end_reason.is_some());
    fs::remove_file(&path).expect("remove transition log");
}

#[test]
fn exact_run_seed_uses_the_selected_setup() {
    let config = BenchConfig {
        deck: DeckVariant::Blue,
        stake: Stake::Red,
        ..deterministic_run_config()
    };
    let micro = Micro::with_config(config.micro.clone());
    let path = transition_log_path("exact-run-setup");
    let _ = fs::remove_file(&path);

    let summary = run_runs(
        &config,
        &micro,
        0xDEAD_BEEF,
        Some(3),
        0.0,
        None,
        Some(&path),
        None,
        FixtureRun::default(),
    )
    .expect("exact run");

    assert_eq!(summary.cases, 1);
    let records = read_transitions(&path);
    assert!(!records.is_empty());
    assert!(
        records
            .iter()
            .all(|record| record.observation.deck == "Blue" && record.observation.stake == "Red"),
        "exact runs must expose the selected setup in every observation"
    );
    fs::remove_file(&path).expect("remove transition log");
}

#[test]
fn campaign_runs_keep_case_seed_ids() {
    let config = deterministic_run_config();
    let micro = Micro::with_config(config.micro.clone());
    let campaign_seed = 0x5EED;
    let path = transition_log_path("campaign-run");
    let _ = fs::remove_file(&path);

    let summary = run_runs(
        &config,
        &micro,
        campaign_seed,
        None,
        0.0,
        None,
        Some(&path),
        None,
        FixtureRun::default(),
    )
    .expect("campaign run");

    assert_eq!(summary.cases, 1);
    let records = read_transitions(&path);
    assert!(!records.is_empty());
    assert!(
        records
            .iter()
            .all(|record| record.run_id == format!("{campaign_seed}-0")),
        "default campaigns keep <seed>-<index> run ids"
    );
    assert!(
        records
            .iter()
            .all(|record| record.seed == case_seed(campaign_seed, 0)),
        "default campaigns keep case-seed derivation"
    );
    fs::remove_file(&path).expect("remove transition log");
}

#[test]
fn deck_and_stake_flags_parse_cli_names() {
    let cli = parse_cli_from(
        ["--deck", "blue deck", "--stake", "RED STAKE"]
            .into_iter()
            .map(str::to_string),
    )
    .expect("parse");
    assert_eq!(cli.deck, Some(DeckVariant::Blue));
    assert_eq!(cli.stake, Some(Stake::Red));

    let cli = parse_cli_from(
        ["--deck", "b_yellow", "--stake", "white"]
            .into_iter()
            .map(str::to_string),
    )
    .expect("parse");
    assert_eq!(cli.deck, Some(DeckVariant::Yellow));
    assert_eq!(cli.stake, Some(Stake::White));

    assert_eq!(BenchConfig::default().deck, DeckVariant::Red);
    assert_eq!(BenchConfig::default().stake, Stake::White);

    let error =
        parse_cli_from(["--deck".to_string(), "Platinum".to_string()]).expect_err("unknown deck");
    assert!(error.contains("--deck"), "{error}");
    assert!(error.contains("Platinum"), "{error}");

    let error =
        parse_cli_from(["--stake".to_string(), "Diamond".to_string()]).expect_err("unknown stake");
    assert!(error.contains("--stake"), "{error}");
    assert!(error.contains("Diamond"), "{error}");
}

#[test]
fn progress_every_flag_parses_and_rejects_zero() {
    let cli =
        parse_cli_from(["--progress-every", "25"].into_iter().map(str::to_string)).expect("parse");
    assert_eq!(cli.progress_every, Some(25));

    let error = parse_cli_from(["--progress-every", "0"].into_iter().map(str::to_string))
        .expect_err("zero interval");
    assert!(error.contains("at least 1"), "{error}");
}

#[test]
fn bench_config_validation_rejects_unsupported_setup() {
    let config = BenchConfig {
        deck: DeckVariant::Erratic,
        ..BenchConfig::default()
    };
    let error = config.validate().expect_err("Erratic is unsupported");
    assert!(error.contains("unsupported deck/stake"), "{error}");
    assert!(error.contains("Erratic Deck"), "{error}");

    let config = BenchConfig {
        stake: Stake::Gold,
        ..BenchConfig::default()
    };
    let error = config.validate().expect_err("Gold is unsupported");
    assert!(error.contains("Gold Stake"), "{error}");
}

#[test]
fn run_seed_requires_run_mode() {
    let cli = parse_cli_from(["--run-seed".to_string(), "3".to_string()]).expect("parse");
    let mut config = BenchConfig::default();
    let error = apply_run_seed_options(&cli, &mut config, false).expect_err("needs run mode");
    assert!(error.contains("--mode run"), "{error}");
}

#[test]
fn run_seed_rejects_a_fixture() {
    let cli = parse_cli_from([
        "--run-seed".to_string(),
        "3".to_string(),
        "--mode".to_string(),
        "run".to_string(),
    ])
    .expect("parse");
    let mut config = BenchConfig {
        mode: BenchMode::Run,
        ..BenchConfig::default()
    };
    let error = apply_run_seed_options(&cli, &mut config, true).expect_err("needs no fixture");
    assert!(error.contains("--fixture"), "{error}");
}

#[test]
fn run_seed_pins_one_case_and_rejects_an_explicit_size() {
    let explicit = parse_cli_from([
        "--run-seed".to_string(),
        "3".to_string(),
        "--mode".to_string(),
        "run".to_string(),
        "--cases".to_string(),
        "2".to_string(),
    ])
    .expect("parse");
    let mut config = BenchConfig {
        mode: BenchMode::Run,
        cases: 1000,
        ..BenchConfig::default()
    };
    let error = apply_run_seed_options(&explicit, &mut config, false).expect_err("rejects size");
    assert!(error.contains("--cases"), "{error}");

    let implicit = parse_cli_from([
        "--run-seed".to_string(),
        "3".to_string(),
        "--mode".to_string(),
        "run".to_string(),
    ])
    .expect("parse");
    apply_run_seed_options(&implicit, &mut config, false).expect("override config cases");
    assert_eq!(config.cases, 1);
}

#[test]
fn same_seed_replays_the_action_sequence() {
    let config = deterministic_run_config();
    // A fresh process starts the card-id allocator at zero, so two
    // invocations of the same seed build identical ids. Inside one test
    // process the allocator is monotonic, so clone the same starting
    // state instead of calling `new_run` twice.
    let template = new_run(0x5EED, 1);
    let run = || {
        let micro = Micro::with_config(config.micro.clone());
        let mut game = template.clone();
        let mut sequence = Vec::new();
        let outcome = play_run(
            &mut game,
            &RunConfig::new(1),
            &Macro::default(),
            |state, _intent| {
                let plan = micro.decide(state);
                sequence.push(format!(
                    "{}|{:?}|{}",
                    state.ante_current.as_usize(),
                    state.stage,
                    plan_signature(&plan)
                ));
                let applied =
                    apply_plan_only(state, &plan).map_err(|error| error.message().to_string())?;
                *state = applied.after;
                Ok(())
            },
        )
        .expect("run");
        (outcome, sequence)
    };

    let (first, first_sequence) = run();
    let (second, second_sequence) = run();
    assert_eq!(first.end, second.end);
    assert_eq!(first.final_ante, second.final_ante);
    assert_eq!(first.money, second.money);
    assert_eq!(first.steps, second.steps);
    assert_eq!(first.macro_counts, second.macro_counts);
    assert_eq!(first_sequence, second_sequence);
    assert!(!first_sequence.is_empty());
}

#[test]
fn committed_endless_fixture_loads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ante8_flush_five_endless10.json");
    let fixture = RunFixture::load(&path).expect("load endless fixture");
    assert_eq!(fixture.ante, 8);
    assert_eq!(fixture.cap, 10);
    assert!(matches!(fixture.game.stage, Stage::Blind(Blind::Boss)));
}

fn fixture_search_micro() -> Micro {
    Micro::with_config(MicroConfig {
        worlds: 1,
        recursive_depth: 0,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        top_plays: 1,
        joint_candidates: 0,
        rank_candidates: 0,
        root_candidates: 1,
        next_rank_actions: 0,
        parallel: false,
        ..MicroConfig::default()
    })
}

fn fixture_search_config(rollouts: usize) -> SearchConfig {
    SearchConfig {
        rollouts_per_action: rollouts,
        max_actions: 8,
        max_steps: 2,
        parallel: false,
        fast_micro: Some(fast_micro_config()),
        successive_halving: Some(SuccessiveHalvingConfig {
            keep_fraction: 0.5,
            extra_rollouts: 2,
        }),
        ..SearchConfig::default()
    }
}

#[test]
fn micro_fast_parses_and_applies_the_deterministic_profile() {
    let cli = parse_cli_from(["--micro-fast".to_string()]).expect("parse --micro-fast");
    assert!(cli.micro_fast);

    let mut config = BenchConfig::default();
    apply_micro_flags(&cli, &mut config).expect("apply flags");
    assert_eq!(config.micro, fast_micro_config());
    assert_eq!(config.micro.worlds, 2);
    assert_eq!(config.micro.recursive_depth, 0);
    assert_eq!(config.micro.search_budget_ms, None);
    assert_eq!(config.micro.joint_budget_ms, None);
    assert_eq!(config.micro.order_budget_ms, None);
    assert!(!config.micro.parallel);
    assert!(!config.quick, "--micro-fast clears quick");
    assert!(budgets_unlimited(&config.micro), "profile is deterministic");
}

#[test]
fn micro_fast_overrides_a_config_file_quick() {
    let cli = parse_cli_from(["--micro-fast".to_string()]).expect("parse --micro-fast");
    let mut config = BenchConfig {
        quick: true,
        ..BenchConfig::default()
    };
    apply_micro_flags(&cli, &mut config).expect("apply flags");
    assert!(!config.quick);
    assert_eq!(config.micro, fast_micro_config());
    assert!(budgets_unlimited(&config.micro));
}

#[test]
fn quick_and_micro_fast_are_mutually_exclusive() {
    let cli = parse_cli_from(["--quick".to_string(), "--micro-fast".to_string()])
        .expect("parse both flags");
    let mut config = BenchConfig::default();
    let error = apply_micro_flags(&cli, &mut config).expect_err("flags conflict");
    assert!(error.contains("--micro-fast"), "{error}");
    assert!(error.contains("--quick"), "{error}");
}

#[test]
fn quick_still_applies_wall_clock_budgets() {
    let cli = parse_cli_from(["--quick".to_string()]).expect("parse --quick");
    let mut config = BenchConfig::default();
    apply_micro_flags(&cli, &mut config).expect("apply flags");
    assert!(config.quick);
    assert_eq!(config.micro.search_budget_ms, Some(100));
    assert_eq!(config.micro.joint_budget_ms, Some(100));
    assert_eq!(config.micro.order_budget_ms, Some(50));
    assert!(!budgets_unlimited(&config.micro));
}

#[test]
fn search_cli_defaults_match_search_config_defaults() {
    let cli = Cli::default();
    let config = build_search_config(&cli, SearchConfig::default().rollouts_per_action);
    assert_eq!(config.rollouts_per_action, 2, "stage 1 is two rollouts");
    assert_eq!(
        config.successive_halving,
        Some(SuccessiveHalvingConfig {
            keep_fraction: 0.5,
            extra_rollouts: 2
        })
    );
    assert_eq!(halving_label(&config), "keep=0.50,extra=2");
}

#[test]
fn no_search_halving_gives_every_action_stage_one_only() {
    let cli = Cli {
        no_search_halving: true,
        ..Cli::default()
    };
    let config = build_search_config(&cli, 4);
    assert_eq!(config.rollouts_per_action, 4);
    assert!(config.successive_halving.is_none());
    assert_eq!(halving_label(&config), "off");
}

#[test]
fn search_halving_flags_override_defaults() {
    let cli = Cli {
        search_extra_rollouts: Some(3),
        search_keep_fraction: Some(0.25),
        ..Cli::default()
    };
    let config = build_search_config(&cli, 2);
    assert_eq!(
        config.successive_halving,
        Some(SuccessiveHalvingConfig {
            keep_fraction: 0.25,
            extra_rollouts: 3
        })
    );
}

#[test]
fn search_fixture_evaluates_a_shop_state() {
    let mut game = new_run(0x5EED, 1);
    game.stage = Stage::Shop();
    game.money = 20;
    game.reroll_cost = 3;
    let fixture = RunFixture::from_game("shop-eval", 0x5EED, 1, game, "unit test");
    let result = run_search_fixture(&fixture, &fixture_search_micro(), fixture_search_config(1))
        .expect("search fixture");
    match result {
        SearchFixtureResult::Searched(decision) => {
            let legal = legal_macro_actions(&fixture.game);
            assert!(legal.contains(&decision.chosen));
            assert!(!decision.stats.is_empty());
            assert_eq!(decision.legal_action_count, legal.len());
            assert_eq!(
                decision.ante_cap, 1,
                "the fixture starts and caps at ante 1"
            );
            for stats in &decision.stats {
                assert_eq!(stats.stage1_trials + stats.stage2_trials, stats.trials);
                assert_eq!(
                    stats.game_wins, 0,
                    "a cap below the real win ante cannot record a game win"
                );
                assert_eq!(stats.game_win_lower_bound, 0.0);
            }
        }
        SearchFixtureResult::NoMacroActions { blind } => {
            panic!("expected a search decision, got no actions (blind={blind})")
        }
    }
}

#[test]
fn search_fixture_reports_a_blind_start_without_searching() {
    let mut game = new_run(0xCAFE, 1);
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    let fixture = RunFixture::from_game("blind-eval", 0xCAFE, 1, game, "unit test");
    let result = run_search_fixture(&fixture, &fixture_search_micro(), fixture_search_config(1))
        .expect("blind fixture");
    assert!(matches!(
        result,
        SearchFixtureResult::NoMacroActions { blind: true }
    ));
}

#[test]
fn committed_winning_fixtures_win() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let micro = Micro::with_config(MicroConfig {
        worlds: 1,
        recursive_depth: 0,
        search_budget_ms: None,
        joint_budget_ms: None,
        order_budget_ms: None,
        parallel: false,
        ..MicroConfig::default()
    });
    for name in ["ante8_flush_five_win", "ante8_baron_held_kings_win"] {
        let path = root.join("tests/fixtures").join(format!("{name}.json"));
        let fixture = RunFixture::load(&path)
            .unwrap_or_else(|error| panic!("load {}: {error}", path.display()));
        assert_eq!(fixture.cap, 8, "{name}");
        let mut game = fixture.game;
        let outcome = play_run(
            &mut game,
            &RunConfig::new(fixture.cap),
            &Macro::default(),
            |state, _intent| {
                let plan = micro.decide(state);
                let applied =
                    apply_plan_only(state, &plan).map_err(|error| error.message().to_string())?;
                *state = applied.after;
                Ok(())
            },
        )
        .unwrap_or_else(|error| panic!("run {name}: {error}"));
        assert_eq!(outcome.end, RunEnd::Win, "{name}");
        assert_eq!(outcome.final_ante, 8, "{name}");
    }
}
