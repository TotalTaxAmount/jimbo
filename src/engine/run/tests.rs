use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    consumable::Consumable,
    deck::Deck,
    joker::{Dna, Jokers, TheJoker, TradingCard},
    shop::ShopOffer,
    tarot::Tarot,
};

use super::*;
use crate::{
    config::MicroConfig,
    engine::macros::{
        SearchConfig,
        data::{MicroConfigSummary, MicroOutcome, MicroSummary},
    },
    engine::micro::Action as MicroAction,
};

fn tiny_micro() -> Micro {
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

fn tiny_search(rollouts: usize) -> SearchConfig {
    SearchConfig {
        rollouts_per_action: rollouts,
        max_actions: 64,
        max_steps: 2,
        common_random_numbers: true,
        parallel: false,
        ..SearchConfig::default()
    }
}

static NEXT_LOG: AtomicUsize = AtomicUsize::new(0);

fn temp_log_path() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let unique = NEXT_LOG.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "jimbo-run-transition-{}-{nanos}-{unique}.jsonl",
        std::process::id()
    ))
}

fn shop_game(money: usize) -> Game {
    let mut game = Game::new(GameConfig::new());
    game.money = money;
    game.stage = Stage::Shop();
    game
}

fn joker_offer(cost: usize) -> ShopOffer<Jokers> {
    ShopOffer::with_cost(Jokers::TheJoker(TheJoker::default()), cost, false)
}

fn shop_action(game: &Game) -> Option<MacroAction> {
    Macro::default().shop_action(game)
}

fn exploration_shop_game(seed: u64) -> Game {
    let mut game = new_run(seed, 1);
    game.stage = Stage::Shop();
    game.money = 20;
    game.reroll_cost = 3;
    game.jokers.push(Jokers::TheJoker(TheJoker::default()));
    game.shop.jokers.push(joker_offer(4));
    game.shop.jokers.push(joker_offer(5));
    game
}

fn logged_records(path: &Path) -> Vec<serde_json::Value> {
    fs::read_to_string(path)
        .expect("read log")
        .lines()
        .map(|line| serde_json::from_str(line).expect("valid JSONL"))
        .collect()
}

#[test]
fn won_game_is_game_relative_not_cap_relative() {
    // A real ante-8 win or loss is decided by the terminal event.
    assert_eq!(won_game(8, 8, RunEnd::Win), Some(true));
    assert_eq!(won_game(8, 8, RunEnd::Lose), Some(false));
    // Reaching beyond ante 8 already implies the ante-8 win.
    assert_eq!(won_game(9, 10, RunEnd::Lose), Some(true));
    assert_eq!(won_game(10, 10, RunEnd::Win), Some(true));
    assert_eq!(won_game(8, 10, RunEnd::Lose), Some(false));
    // A cap below the real win ante cannot establish a game win.
    assert_eq!(won_game(1, 1, RunEnd::Win), None);
    assert_eq!(won_game(7, 7, RunEnd::Lose), None);
    // A harness step cap is not a game outcome.
    assert_eq!(won_game(9, 10, RunEnd::StepCap), None);
}

#[test]
fn macro_counts_cover_every_action_kind() {
    let actions = [
        MacroAction::SelectBlind(Blind::Small),
        MacroAction::SkipBlind(Blind::Small),
        MacroAction::BuyJoker(0),
        MacroAction::BuyConsumable(0),
        MacroAction::BuyVoucher(0),
        MacroAction::BuyPlayingCard(0),
        MacroAction::BuyPack(0),
        MacroAction::SellJoker(0),
        MacroAction::SellConsumable(0),
        MacroAction::UseConsumable {
            index: 0,
            targets: Vec::new(),
        },
        MacroAction::Reroll,
        MacroAction::LeaveShop,
        MacroAction::PickPackCard {
            index: 0,
            targets: Vec::new(),
        },
        MacroAction::SkipPack,
        MacroAction::CashOut,
    ];
    let mut counts = MacroCounts::default();
    for action in &actions {
        counts.record(action);
    }
    assert_eq!(counts.total(), actions.len());
    assert_eq!(counts.entries().len(), actions.len());
    assert!(counts.entries().iter().all(|(_, count)| *count == 1));

    let mut merged = MacroCounts::default();
    merged.merge(counts);
    assert_eq!(merged, counts);
}

#[test]
fn starts_a_run_at_ante_one_with_starting_money() {
    let game = new_run(0x1234, 8);
    assert_eq!(game.ante_current.as_usize(), 1);
    assert_eq!(game.ante_end.as_usize(), 8);
    assert_eq!(game.money, 4);
    assert!(matches!(game.stage, Stage::PreBlind()));
    assert!(game.current_boss.is_some());
}

#[test]
fn logged_run_writes_shop_blind_and_terminal_records() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = new_run(0x5EED, 1);
    // Start in the shop so the simple policy leaves it immediately.
    game.stage = Stage::Shop();

    let outcome = play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "test-run".to_string(),
            seed: 0x5EED,
        }),
        |game, _intent| {
            game.stage = Stage::End(End::Lose);
            Ok(Some(MicroSummary {
                action: "play".to_string(),
                intent: None,
                predicted: Some(120.0),
                p_clear: Some(0.5),
                expected_cash: Some(3.0),
                config: MicroConfigSummary {
                    worlds: 1,
                    risk_epsilon: 0.0,
                    recursive_depth: 0,
                    search_budget_ms: None,
                    fast_scoring: true,
                },
                outcome: MicroOutcome {
                    cleared_blind: false,
                    lost_run: true,
                    score_delta: None,
                    money_delta: 0,
                    margin: None,
                },
            }))
        },
    )
    .expect("logged run");
    assert_eq!(outcome.end, RunEnd::Lose);
    assert!(outcome.steps > 0);

    logger.flush().expect("flush");
    drop(logger);

    let lines: Vec<String> = fs::read_to_string(&path)
        .expect("read log")
        .lines()
        .map(str::to_string)
        .collect();
    assert!(!lines.is_empty());
    let records: Vec<serde_json::Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("valid JSONL"))
        .collect();
    assert!(
        records
            .iter()
            .all(|record| record["schema_version"] == crate::engine::macros::data::SCHEMA_VERSION)
    );
    assert!(
        records
            .iter()
            .all(|record| record["next_observation"].is_object()),
        "every executed step must carry a next observation"
    );

    assert!(
        records.iter().all(|record| record["exploratory"] == false),
        "policy and Micro records must not be labeled exploratory"
    );
    assert!(
        records.iter().all(|record| record.get("search").is_none()),
        "plain heuristic runs must not carry search targets"
    );

    let shop = records
        .iter()
        .find(|record| record["stage"] == "shop")
        .expect("shop record");
    assert_eq!(shop["chosen_action"], "LeaveShop");
    assert!(shop["chosen_action_index"].is_u64());
    assert_eq!(shop["next_observation"]["stage"], "pre_blind");

    let blind = records
        .iter()
        .find(|record| record["stage"] == "blind")
        .expect("blind record");
    assert_eq!(blind["micro"]["action"], "play");
    assert_eq!(blind["micro"]["p_clear"], 0.5);
    assert_eq!(blind["next_observation"]["stage"], "end");

    let terminal = records.last().expect("terminal record");
    assert_eq!(terminal["done"], true);
    assert_eq!(terminal["win"], false);
    assert_eq!(terminal["reward"], -1.0);
    assert_eq!(terminal["final_ante"], 1);
    assert_eq!(terminal["end_reason"], "lose");
    assert_eq!(terminal["ante_cap"], 1);
    assert!(
        terminal.get("won_game").is_none(),
        "a cap-1 run cannot establish the real game win"
    );

    fs::remove_file(path).ok();
}

#[test]
fn cleared_blind_feedback_reaches_the_next_shop_observation() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = new_run(0x5EED, 1);
    // Start in the shop so the simple policy leaves it immediately.
    game.stage = Stage::Shop();
    let mut blind_count = 0usize;

    play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "micro-context".to_string(),
            seed: 0x5EED,
        }),
        |game, _intent| {
            blind_count += 1;
            let config = MicroConfigSummary {
                worlds: 1,
                risk_epsilon: 0.0,
                recursive_depth: 0,
                search_budget_ms: None,
                fast_scoring: true,
            };
            if blind_count == 1 {
                game.stage = Stage::PostBlind();
                Ok(Some(MicroSummary {
                    action: "play".to_string(),
                    intent: None,
                    predicted: Some(50.0),
                    p_clear: Some(1.0),
                    expected_cash: Some(3.0),
                    config,
                    outcome: MicroOutcome {
                        cleared_blind: true,
                        lost_run: false,
                        score_delta: None,
                        money_delta: 0,
                        margin: Some(10.0),
                    },
                }))
            } else {
                game.stage = Stage::End(End::Lose);
                Ok(Some(MicroSummary {
                    action: "play".to_string(),
                    intent: None,
                    predicted: None,
                    p_clear: Some(0.0),
                    expected_cash: Some(0.0),
                    config,
                    outcome: MicroOutcome {
                        cleared_blind: false,
                        lost_run: true,
                        score_delta: None,
                        money_delta: 0,
                        margin: None,
                    },
                }))
            }
        },
    )
    .expect("logged run");

    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    let blind = records
        .iter()
        .find(|record| record["stage"] == "blind")
        .expect("first blind record");
    assert!(
        blind["observation"]["micro_context"]["current_blind"].is_null(),
        "the first blind has no prior estimate to show"
    );
    assert!(
        blind["observation"]["micro_context"]["last_blind"].is_null(),
        "blind stages never mix in the previous blind"
    );

    let next = &blind["next_observation"];
    assert_eq!(next["stage"], "post_blind");
    let last = &next["micro_context"]["last_blind"];
    assert_eq!(last["cleared"], true);
    assert_eq!(last["p_clear"], 1.0);
    assert_eq!(last["expected_cash"], 3.0);
    assert_eq!(last["margin"], 10.0);
    assert_eq!(last["ante"], 1);
    assert_eq!(last["blind"], "small");
    assert!(next["micro_context"]["current_blind"].is_null());

    let shop = records
        .iter()
        .find(|record| {
            record["stage"] == "shop"
                && record["observation"]["micro_context"]["last_blind"]["cleared"] == true
        })
        .expect("a shop after the clear sees the feedback");
    assert_eq!(
        shop["observation"]["micro_context"]["last_blind"]["margin"],
        10.0
    );
    assert!(shop["observation"]["micro_context"]["current_blind"].is_null());

    fs::remove_file(path).ok();
}

#[test]
fn searched_run_logs_search_targets_for_every_legal_action() {
    use std::collections::HashSet;

    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = exploration_shop_game(0x5EED);
    let micro = tiny_micro();
    let macros = Macro::default();
    let search = MacroSearch::new(&micro, &macros, tiny_search(1));

    let outcome = play_run_searched(
        &mut game,
        &RunConfig::new(1),
        &macros,
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "search-run".to_string(),
            seed: 0x5EED,
        }),
        &search,
        |game, _intent| {
            game.stage = Stage::End(End::Lose);
            Ok(None)
        },
    )
    .expect("searched run");
    assert_eq!(outcome.end, RunEnd::Lose);

    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    assert!(
        records.iter().all(|record| record["schema_version"] == 5),
        "searched records are v5"
    );
    let shop = records
        .iter()
        .find(|record| record["stage"] == "shop" && !record["chosen_action"].is_null())
        .expect("search-owned shop record");
    assert_eq!(shop["search"]["chosen_by_search"], true);
    assert_eq!(shop["exploratory"], false);
    assert_eq!(
        shop["search"]["chosen"], shop["chosen_action"],
        "search's recommendation is the executed policy action"
    );

    let legal = shop["legal_actions"]
        .as_array()
        .expect("legal actions")
        .iter()
        .map(|action| action["key"].as_str().expect("key").to_string())
        .collect::<HashSet<_>>();
    let stats = shop["search"]["stats"].as_array().expect("search stats");
    let stat_keys = stats
        .iter()
        .map(|stat| stat["key"].as_str().expect("stat key").to_string())
        .collect::<HashSet<_>>();
    assert_eq!(
        stat_keys, legal,
        "max_actions covers every legal shop action at this state"
    );
    assert_eq!(shop["search"]["legal_action_count"], legal.len());
    assert_eq!(shop["search"]["evaluated_action_count"], stats.len());
    for stat in stats {
        assert!(stat["trials"].as_u64().is_some());
        assert!(stat["wins"].as_u64().is_some());
        assert!(stat["win_rate"].as_f64().is_some());
        assert!(stat["win_lower_bound"].as_f64().is_some());
        assert!(stat["mean_final_ante"].as_f64().is_some());
        assert!(stat["mean_final_ante_on_win"].as_f64().is_some());
        assert!(stat["game_wins"].as_u64().is_some());
        assert!(stat["game_win_rate"].as_f64().is_some());
        assert!(stat["game_win_lower_bound"].as_f64().is_some());
        assert!(stat["mean_final_ante_on_game_win"].as_f64().is_some());
        assert!(stat["final_antes"].is_array());
        assert!(stat["legal_index"].as_u64().is_some());
    }
    assert_eq!(
        shop["search"]["ante_cap"], 1,
        "the searched run used a cap of 1"
    );
    assert_eq!(shop["search"]["config"]["game_win_ante"], 8);
    let blind = records
        .iter()
        .find(|record| record["stage"] == "blind")
        .expect("blind record");
    assert!(
        blind.get("search").is_none(),
        "Micro blind steps never carry a macro search target"
    );

    fs::remove_file(path).ok();
}

#[test]
fn exploration_override_keeps_search_stats_but_flags_them_as_not_chosen() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = exploration_shop_game(0x5EED);
    let micro = tiny_micro();
    let macros = Macro::default();
    let search = MacroSearch::new(&micro, &macros, tiny_search(1));

    play_run_searched(
        &mut game,
        &RunConfig::new(1),
        &macros,
        Exploration::new(1.0, 0x5EED, "override-run"),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "override-run".to_string(),
            seed: 0x5EED,
        }),
        &search,
        |game, _intent| {
            game.stage = Stage::End(End::Lose);
            Ok(None)
        },
    )
    .expect("exploratory searched run");

    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    let macro_record = records
        .iter()
        .find(|record| record["exploratory"] == true && !record["chosen_action"].is_null())
        .expect("exploratory macro record");
    let search = macro_record
        .get("search")
        .expect("exploration still logs a search target when logging");
    assert_eq!(search["chosen_by_search"], false);
    assert!(
        search["stats"]
            .as_array()
            .is_some_and(|stats| !stats.is_empty())
    );
    assert_eq!(search["config"]["rollouts_per_action"], 1);

    fs::remove_file(path).ok();
}

#[test]
fn exploration_is_reproducible_across_logged_runs() {
    let mut sequences: Vec<Vec<String>> = Vec::new();
    for _ in 0..2 {
        let path = temp_log_path();
        let mut logger = TransitionLogger::create(&path).expect("create log");
        let mut game = exploration_shop_game(0x5EED);
        let outcome = play_run_logged(
            &mut game,
            &RunConfig::new(1),
            &Macro::default(),
            Exploration::new(1.0, 0x5EED, "explore-run"),
            Some(RunLogging {
                logger: &mut logger,
                run_id: "explore-run".to_string(),
                seed: 0x5EED,
            }),
            |game, _intent| {
                game.stage = Stage::End(End::Lose);
                Ok(None)
            },
        )
        .expect("logged run");
        assert_eq!(outcome.end, RunEnd::Lose);

        logger.flush().expect("flush");
        drop(logger);

        let records = logged_records(&path);
        assert!(!records.is_empty());
        for record in &records {
            // Synthetic harness terminations execute no action; every
            // real transition must carry its post-action state.
            if !record["chosen_action"].is_null() {
                assert!(
                    record["next_observation"].is_object(),
                    "missing next observation: {record}"
                );
            }
        }
        sequences.push(
            records
                .iter()
                .map(|record| record["chosen_action"].to_string())
                .collect(),
        );
        fs::remove_file(path).ok();
    }

    assert_eq!(sequences[0], sequences[1]);
    assert!(
        sequences[0]
            .iter()
            .any(|action| action.contains("SellJoker")
                || action.contains("Reroll")
                || action.contains("BuyJoker")),
        "expected exploration to reach a shop action, got {:?}",
        sequences[0]
    );
}

#[test]
fn sampled_macro_actions_are_labeled_exploratory() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = exploration_shop_game(0x5EED);
    play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::new(1.0, 0x5EED, "explore-run"),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "explore-run".to_string(),
            seed: 0x5EED,
        }),
        |game, _intent| {
            game.stage = Stage::End(End::Lose);
            Ok(None)
        },
    )
    .expect("logged run");
    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    let blind = records
        .iter()
        .find(|record| record["stage"] == "blind")
        .expect("blind record");
    assert_eq!(blind["exploratory"], false);

    let macro_records: Vec<_> = records
        .iter()
        .filter(|record| record["stage"] != "blind" && !record["chosen_action"].is_null())
        .collect();
    assert!(!macro_records.is_empty(), "expected sampled macro steps");
    assert!(
        macro_records
            .iter()
            .all(|record| record["exploratory"] == true),
        "every epsilon=1.0 macro action came from the sampler"
    );

    fs::remove_file(path).ok();
}

#[test]
fn disabled_exploration_preserves_the_policy_run() {
    let mut plain_game = exploration_shop_game(0xCAFE);
    let mut logged_game = exploration_shop_game(0xCAFE);
    let plain = play_run(
        &mut plain_game,
        &RunConfig::new(1),
        &Macro::default(),
        |game, _intent| {
            game.stage = Stage::End(End::Lose);
            Ok(())
        },
    )
    .expect("plain run");
    let logged = play_run_logged(
        &mut logged_game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        None,
        |game, _intent| {
            game.stage = Stage::End(End::Lose);
            Ok(None)
        },
    )
    .expect("logged run");

    assert_eq!(plain.end, logged.end);
    assert_eq!(plain.final_ante, logged.final_ante);
    assert_eq!(plain.money, logged.money);
    assert_eq!(plain.shops, logged.shops);
    assert_eq!(plain.steps, logged.steps);
    assert_eq!(plain.macro_counts, logged.macro_counts);
    assert_eq!(plain_game.stage, logged_game.stage);
}

fn blind_setup_game(joker: Jokers) -> Game {
    let mut game = Game::new(GameConfig::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.available = Available::from_cards(vec![
        (Card::new(Value::Two, Suit::Club), false),
        (Card::new(Value::King, Suit::Heart), false),
    ]);
    game.deck = Deck::new();
    game.jokers = vec![joker];
    game.effect_registry
        .register_jokers(game.jokers.clone(), &game.clone());
    game.plays = 4;
    game.discards_remaining = game.discards_per_round();
    game
}

#[test]
fn macro_intent_reaches_the_run_loop_and_round_trips() {
    let micro = tiny_micro();
    for (joker, expected_intent, expected_action, expected_plan) in [
        (
            Jokers::Dna(Dna::default()),
            BlindIntent::Setup {
                play_count: 1,
                discard_count: 0,
            },
            "play",
            "play:1",
        ),
        (
            Jokers::TradingCard(TradingCard::default()),
            BlindIntent::Setup {
                play_count: 0,
                discard_count: 1,
            },
            "discard",
            "discard:1",
        ),
    ] {
        let path = temp_log_path();
        let mut logger = TransitionLogger::create(&path).expect("create log");
        let mut game = blind_setup_game(joker);
        let mut seen_intents = Vec::new();
        let mut seen_plans = Vec::new();

        play_run_logged(
            &mut game,
            &RunConfig::new(1),
            &Macro::default(),
            Exploration::disabled(),
            Some(RunLogging {
                logger: &mut logger,
                run_id: "intent-run".to_string(),
                seed: 1,
            }),
            |state, intent| {
                seen_intents.push(intent);
                let plan = match intent {
                    Some(intent) => micro.decide_with_intent(state, intent),
                    None => micro.decide(state),
                };
                seen_plans.push(match &plan.action {
                    MicroAction::Play => format!("play:{}", plan.play_count),
                    MicroAction::Discard(indices) => format!("discard:{}", indices.len()),
                });
                let action = match &plan.action {
                    MicroAction::Play => "play",
                    MicroAction::Discard(_) => "discard",
                }
                .to_string();

                let applied =
                    apply_micro_plan(state, &plan).map_err(|error| error.message().to_string())?;
                *state = applied.game;
                state.stage = Stage::End(End::Lose);
                Ok(Some(MicroSummary {
                    action,
                    intent,
                    predicted: None,
                    p_clear: Some(1.0),
                    expected_cash: Some(0.0),
                    config: MicroConfigSummary {
                        worlds: 1,
                        risk_epsilon: 0.0,
                        recursive_depth: 0,
                        search_budget_ms: None,
                        fast_scoring: true,
                    },
                    outcome: MicroOutcome {
                        cleared_blind: false,
                        lost_run: true,
                        score_delta: None,
                        money_delta: 0,
                        margin: None,
                    },
                }))
            },
        )
        .expect("logged run");

        logger.flush().expect("flush");
        drop(logger);

        assert_eq!(
            seen_intents[0],
            Some(expected_intent),
            "the run loop must pass Macro's intent before the blind step"
        );
        assert_eq!(
            seen_plans[0], expected_plan,
            "Micro must apply the Setup shape the intent requests"
        );

        let records = logged_records(&path);
        let blind = records
            .iter()
            .find(|record| record["stage"] == "blind")
            .expect("blind record");
        assert_eq!(blind["micro"]["action"], expected_action);
        assert_eq!(
            blind["micro"]["intent"],
            serde_json::to_value(expected_intent).expect("intent JSON"),
            "the optional intent must round-trip inside the micro mapping"
        );

        fs::remove_file(path).ok();
    }
}

#[test]
fn blind_consumable_runs_before_micro_and_keeps_the_next_step() {
    let path = temp_log_path();
    let mut logger = TransitionLogger::create(&path).expect("create log");
    let mut game = blind_setup_game(Jokers::TheJoker(TheJoker::default()));
    game.consumables = vec![Consumable::Tarot(Tarot::Star)];
    let mut micro_calls = 0usize;

    let outcome = play_run_logged(
        &mut game,
        &RunConfig::new(1),
        &Macro::default(),
        Exploration::disabled(),
        Some(RunLogging {
            logger: &mut logger,
            run_id: "blind-consumable-run".to_string(),
            seed: 1,
        }),
        |state, _intent| {
            micro_calls += 1;
            state.stage = Stage::End(End::Lose);
            Ok(None)
        },
    )
    .expect("logged run");

    assert_eq!(outcome.end, RunEnd::Lose);
    assert_eq!(
        micro_calls, 1,
        "the consumable step must not call the Micro callback"
    );
    assert_eq!(outcome.macro_counts.use_consumable, 1);
    assert_eq!(outcome.macro_counts.select_blind, 0);

    logger.flush().expect("flush");
    drop(logger);

    let records = logged_records(&path);
    let first = &records[0];
    assert_eq!(first["stage"], "blind");
    assert_eq!(first["chosen_action"]["UseConsumable"]["index"], 0);
    assert_eq!(first["exploratory"], false);
    assert!(
        first["micro"].is_null(),
        "a macro consumable step has no Micro summary"
    );
    assert!(
        first.get("search").is_none(),
        "a macro consumable step has no search target"
    );
    assert_eq!(first["next_observation"]["stage"], "blind");

    // The chosen index must address one of the logged blind consumables.
    let legal = first["legal_actions"].as_array().expect("legal actions");
    assert!(!legal.is_empty());
    assert!(legal.iter().all(|action| {
        action["action"]
            .get("UseConsumable")
            .is_some_and(|value| value.get("index").is_some())
    }));
    let chosen_index = first["chosen_action_index"].as_u64().expect("chosen index") as usize;
    assert_eq!(
        legal[chosen_index]["action"]["UseConsumable"]["index"], 0,
        "chosen_action_index resolves to the executed consumable"
    );

    // The next blind record is Micro's, and it still reaches a terminal.
    let second = &records[1];
    assert_eq!(second["stage"], "blind");
    assert!(second["chosen_action"].is_null());
    assert!(second["micro"].is_null());
    assert_eq!(second["next_observation"]["stage"], "end");

    fs::remove_file(path).ok();
}

#[test]
fn buys_a_joker_and_leaves_the_shop() {
    let mut game = shop_game(20);
    game.shop.jokers.push(joker_offer(4));

    let action = shop_action(&game).expect("affordable joker");
    assert_eq!(action, MacroAction::BuyJoker(0));
    action.execute_sim(&mut game).expect("buy joker");

    assert_eq!(game.money, 16);
    assert_eq!(game.jokers.len(), 1);
    // Nothing left worth buying: the policy leaves.
    assert_eq!(shop_action(&game), None);
    MacroAction::LeaveShop
        .execute_sim(&mut game)
        .expect("leave shop");
    assert!(matches!(game.stage, Stage::PreBlind()));
}

#[test]
fn respects_the_interest_floor_and_free_slots() {
    // $4 purchase from $7 would leave $3, below the $5 boundary.
    let mut game = shop_game(7);
    game.shop.jokers.push(joker_offer(4));
    assert_eq!(shop_action(&game), None);

    // A free joker is always acceptable.
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        0,
        true,
    ));
    assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(1)));

    // With no free slot, even a free joker is ignored.
    let mut full = shop_game(20);
    full.jokers = (0..full.joker_slots())
        .map(|_| Jokers::TheJoker(TheJoker::default()))
        .collect();
    full.shop.jokers.push(joker_offer(0));
    assert_eq!(shop_action(&full), None);
}

#[test]
fn picks_a_qualifying_joker() {
    let mut game = shop_game(20);
    game.shop.jokers.push(joker_offer(8));
    game.shop.jokers.push(joker_offer(3));
    game.shop.jokers.push(joker_offer(5));
    // The policy scores the Joker, not the listed price; equal Jokers tie
    // on the last shelf slot.
    assert_eq!(shop_action(&game), Some(MacroAction::BuyJoker(2)));
}
