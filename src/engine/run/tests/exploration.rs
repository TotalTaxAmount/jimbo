use std::fs;

use super::super::*;
use super::*;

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
