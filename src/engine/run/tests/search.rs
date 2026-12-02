use std::fs;

use super::super::*;
use super::*;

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
