use balatro_rs::{
    config::Config as GameConfig,
    game::Game,
    joker::{Jokers, TheJoker},
    shop::ShopOffer,
    stage::Stage,
};

use super::*;
use super::{
    engine::{can_execute, trial_seed},
    stats::{game_win, promotion_order, select_best_index, select_best_index_among},
};
use crate::{
    config::MicroConfig,
    engine::{
        Macro, MacroAction,
        macros::actions::legal_macro_actions,
        micro::Micro,
        run::{RunConfig, new_run, rollout},
    },
};

fn micro() -> Micro {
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

fn tiny_config(rollouts: usize) -> SearchConfig {
    SearchConfig {
        rollouts_per_action: rollouts,
        max_actions: 4,
        max_steps: 2,
        ..SearchConfig::default()
    }
}

fn shop_game(seed: u64) -> Game {
    let mut game = new_run(seed, 1);
    game.stage = Stage::Shop();
    game.money = 20;
    game.reroll_cost = 3;
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        4,
        false,
    ));
    game
}

fn stats(action: MacroAction, lower: f64, mean_win: f64, mean_all: f64) -> ActionSearchStats {
    stats_with_game(action, lower, mean_win, mean_all, lower, mean_win)
}

fn stats_with_game(
    action: MacroAction,
    lower: f64,
    mean_win: f64,
    mean_all: f64,
    game_lower: f64,
    game_mean_win: f64,
) -> ActionSearchStats {
    ActionSearchStats {
        key: action.key(),
        action,
        legal_index: 0,
        trials: 8,
        stage1_trials: 8,
        stage2_trials: 0,
        promoted: true,
        wins: (lower * 8.0).round() as usize,
        win_rate: lower,
        win_lower_bound: lower,
        mean_final_ante: mean_all,
        mean_final_ante_on_win: mean_win,
        game_wins: (game_lower * 8.0).round() as usize,
        game_win_rate: game_lower,
        game_win_lower_bound: game_lower,
        mean_final_ante_on_game_win: game_mean_win,
        final_antes: vec![mean_all as usize; 8],
    }
}

#[test]
fn wilson_lower_bound_is_zero_for_no_wins_and_below_rate_for_wins() {
    assert_eq!(wilson_lower_bound(0, 8), 0.0);
    let lower = wilson_lower_bound(8, 8);
    assert!(lower > 0.0 && lower <= 1.0);
    assert!(wilson_lower_bound(4, 8) < 0.5);
}

#[test]
fn game_win_is_relative_to_the_real_win_ante() {
    // Ante-8 Boss cleared at a cap of 8: a game win.
    assert!(game_win(8, 8, true));
    // Lost on the ante-8 Boss at a cap of 8: not a game win.
    assert!(!game_win(8, 8, false));
    // A cap above 8 that stops at 8 did not clear the real Boss.
    assert!(!game_win(8, 10, false));
    // Reaching ante 9 implies the ante-8 win even if the run later lost.
    assert!(game_win(9, 10, false));
    // Winning the cap-10 Boss also won the real game.
    assert!(game_win(10, 10, true));
    // A cap below 8 cannot establish a game win.
    assert!(!game_win(1, 1, true));
}

#[test]
fn failed_trials_are_skipped_and_do_not_emit_stats() {
    assert!(
        ActionSearchStats::from_rollouts(MacroAction::LeaveShop, 0, &[], 1).is_none(),
        "an action whose every trial failed must not produce a zero-trial stat"
    );
    let stats =
        ActionSearchStats::from_rollouts(MacroAction::LeaveShop, 0, &[(1, false), (1, true)], 1)
            .expect("one completed trial");
    assert_eq!(stats.trials, 2);
    assert_eq!(stats.wins, 1);
    assert_eq!(stats.final_antes, vec![1, 1]);
    assert_eq!(stats.mean_final_ante_on_win, 1.0);
}

#[test]
fn cap_ten_loss_at_ante_nine_counts_as_a_game_win() {
    let stats = ActionSearchStats::from_staged_rollouts(
        MacroAction::LeaveShop,
        0,
        &[(9, false), (9, false), (10, true)],
        3,
        true,
        10,
    )
    .expect("completed trials");
    assert_eq!(stats.wins, 1, "only the cap-10 Boss is a cap-relative win");
    assert_eq!(stats.game_wins, 3, "two ante-9 losses still won the game");
    assert!((stats.win_rate - 1.0 / 3.0).abs() < 1e-12);
    assert!((stats.game_win_rate - 1.0).abs() < 1e-12);
    assert!(stats.game_win_rate > stats.win_rate);
    assert!(
        stats.game_win_lower_bound > stats.win_lower_bound,
        "game-relative evidence must raise the lower bound"
    );
    assert!((stats.mean_final_ante_on_win - 10.0).abs() < 1e-12);
    assert!((stats.mean_final_ante_on_game_win - 28.0 / 3.0).abs() < 1e-12);
}

#[test]
fn cap_eight_game_relative_matches_cap_relative() {
    let stats = ActionSearchStats::from_staged_rollouts(
        MacroAction::LeaveShop,
        0,
        &[(8, true), (8, false), (7, false)],
        3,
        true,
        8,
    )
    .expect("completed trials");
    assert_eq!(stats.wins, stats.game_wins);
    assert_eq!(stats.win_rate, stats.game_win_rate);
    assert_eq!(stats.win_lower_bound, stats.game_win_lower_bound);
    assert_eq!(
        stats.mean_final_ante_on_win,
        stats.mean_final_ante_on_game_win
    );
}

#[test]
fn capped_actions_keeps_policy_first_and_truncates() {
    let legal = vec![
        MacroAction::BuyJoker(0),
        MacroAction::LeaveShop,
        MacroAction::Reroll,
    ];
    let capped = capped_actions(&legal, Some(&MacroAction::LeaveShop), 2);
    assert_eq!(
        capped,
        vec![MacroAction::LeaveShop, MacroAction::BuyJoker(0)]
    );
    assert_eq!(capped_actions(&legal, None, 10), legal);
    assert_eq!(
        capped_action_indices(&legal, Some(&MacroAction::LeaveShop), 2),
        vec![(1, MacroAction::LeaveShop), (0, MacroAction::BuyJoker(0))],
        "the policy action keeps its legal index when moved first"
    );
}

#[test]
fn selection_trades_a_little_win_bound_for_depth() {
    let config = SearchConfig {
        risk_epsilon: 0.05,
        depth_tie_epsilon: 0.5,
        ..SearchConfig::default()
    };
    let candidates = vec![
        stats(MacroAction::BuyJoker(0), 0.90, 2.0, 2.0),
        stats(MacroAction::LeaveShop, 0.86, 5.0, 5.0),
    ];
    assert_eq!(
        select_best_index(&candidates, &config, 1),
        Some(1),
        "depth inside the risk window should win"
    );

    let outside = vec![
        stats(MacroAction::BuyJoker(0), 0.90, 2.0, 2.0),
        stats(MacroAction::LeaveShop, 0.70, 9.0, 9.0),
    ];
    assert_eq!(select_best_index(&outside, &config, 1), Some(0));
}

#[test]
fn selection_prefers_higher_bound_when_depth_ties() {
    let config = SearchConfig::default();
    let candidates = vec![
        stats(MacroAction::BuyJoker(0), 0.60, 4.0, 4.0),
        stats(MacroAction::LeaveShop, 0.80, 4.1, 4.1),
    ];
    assert_eq!(select_best_index(&candidates, &config, 1), Some(1));
}

#[test]
fn cap_ten_selection_prefers_the_action_that_wins_the_game() {
    let config = SearchConfig::default();
    // Action 0 wins the capped Boss often but never reaches ante 8; action
    // 1 loses the cap-10 Boss but reaches ante 9, which won the real game.
    let candidates = vec![
        stats_with_game(MacroAction::BuyJoker(0), 0.90, 3.0, 3.0, 0.10, 0.0),
        stats_with_game(MacroAction::LeaveShop, 0.20, 0.0, 8.0, 0.80, 9.0),
    ];
    assert_eq!(
        select_best_index(&candidates, &config, 10),
        Some(1),
        "game-relative wins must outrank cap-relative wins at cap 10"
    );
    assert_eq!(
        select_best_index(&candidates, &config, 1),
        Some(0),
        "below the win ante selection falls back to cap-relative stats"
    );
}

#[test]
fn cap_ten_promotion_prefers_the_game_win() {
    let legal = vec![(0, MacroAction::BuyJoker(0)), (1, MacroAction::LeaveShop)];
    let per_action = vec![
        // Cap-relative wins at ante 7 never reached the real win ante.
        vec![(7, true), (7, true)],
        // A loss at ante 9 already won the game.
        vec![(9, false), (9, false)],
    ];
    assert_eq!(
        promotion_order(&legal, &per_action, 10),
        vec![1, 0],
        "promotion ranks game-relative wins first at cap 10"
    );
    assert_eq!(
        promotion_order(&legal, &per_action, 1),
        vec![0, 1],
        "below the win ante promotion keeps cap-relative ordering"
    );
}

#[test]
fn search_returns_a_legal_action_with_stats() {
    let game = shop_game(0x5EED);
    let micro = micro();
    let macros = Macro::default();
    let search = MacroSearch::new(&micro, &macros, tiny_config(1));
    let decision = search.choose(&game).expect("shop has legal actions");
    let legal = legal_macro_actions(&game);
    assert!(legal.contains(&decision.chosen));
    assert!(!decision.stats.is_empty());
    assert_eq!(decision.legal_action_count, legal.len());
    for stats in &decision.stats {
        assert!(legal.contains(&stats.action));
        assert_eq!(stats.key, stats.action.key());
        assert_eq!(legal[stats.legal_index], stats.action);
        assert!(stats.trials > 0);
        assert_eq!(stats.final_antes.len(), stats.trials);
        assert!(stats.win_lower_bound >= 0.0 && stats.win_lower_bound <= 1.0);
    }
    assert!(
        decision
            .stats
            .iter()
            .any(|stats| stats.action == decision.chosen)
    );
}

#[test]
fn common_random_numbers_pair_trials_across_actions() {
    let base = 0xC0FFEE;
    let buy = MacroAction::BuyJoker(0);
    let leave = MacroAction::LeaveShop;
    for trial in 0..8 {
        assert_eq!(
            trial_seed(base, &buy, 0, trial, true),
            trial_seed(base, &leave, 4, trial, true),
            "CRN must pair the same trial across actions"
        );
        assert_ne!(
            trial_seed(base, &buy, 0, trial, false),
            trial_seed(base, &leave, 4, trial, false),
            "without CRN each action gets its own stream"
        );
    }
    assert_ne!(
        trial_seed(base, &buy, 0, 0, true),
        trial_seed(base, &buy, 0, 1, true),
        "CRN trials must still differ from each other"
    );
}

#[test]
fn dead_actions_are_pruned_before_rollouts() {
    let game = shop_game(0x5EED);
    assert!(!can_execute(&game, &MacroAction::BuyJoker(9)));
    assert!(can_execute(&game, &MacroAction::LeaveShop));
}

#[test]
fn fast_micro_profile_is_cheaper_than_the_default() {
    let fast = fast_micro_config();
    let default = MicroConfig::default();
    assert_eq!(fast.worlds, FAST_MICRO_WORLDS);
    assert_eq!(
        fast.worlds, 2,
        "two belief worlds replace the one-draw peek"
    );
    assert_eq!(fast.recursive_depth, 0);
    assert_eq!(fast.search_budget_ms, None);
    assert!(fast.worlds < default.worlds);
    assert!(fast.worlds * 2 <= default.worlds);
    assert!(!fast.parallel);
}

#[test]
fn legacy_v4_search_config_summary_deserializes_without_halving_fields() {
    let legacy = serde_json::json!({
        "rollouts_per_action": 8,
        "max_actions": 8,
        "max_steps": 500,
        "risk_epsilon": 0.05,
        "depth_tie_epsilon": 0.5,
        "common_random_numbers": true,
        "parallel": true,
        "fast_micro": null
    });
    let summary: SearchConfigSummary = serde_json::from_value(legacy).expect("older v4 summary");
    assert_eq!(summary.rollouts_per_action, 8);
    assert_eq!(summary.successive_halving, None);
    assert_eq!(summary.fast_micro_profile, None);
    assert_eq!(summary.game_win_ante, GAME_WIN_ANTE);
}

#[test]
fn legacy_v4_search_summary_deserializes_with_default_game_fields() {
    let stats = ActionSearchStats::from_staged_rollouts(
        MacroAction::LeaveShop,
        0,
        &[(8, true)],
        1,
        true,
        8,
    )
    .expect("completed trial");
    let decision = SearchDecision {
        chosen: MacroAction::LeaveShop,
        stats: vec![stats],
        legal_action_count: 1,
        ante_cap: 8,
    };
    let modern = SearchSummary::from_decision(&decision, true, &SearchConfig::default());
    let mut legacy = serde_json::to_value(&modern).expect("summary json");
    let summary = legacy.as_object_mut().expect("summary object");
    summary.remove("ante_cap");
    summary["config"]
        .as_object_mut()
        .expect("config object")
        .remove("game_win_ante");
    for stat in summary["stats"].as_array_mut().expect("stats array") {
        let stat = stat.as_object_mut().expect("stat object");
        stat.remove("game_wins");
        stat.remove("game_win_rate");
        stat.remove("game_win_lower_bound");
        stat.remove("mean_final_ante_on_game_win");
    }

    let decoded: SearchSummary =
        serde_json::from_value(legacy).expect("v4 search summary without game fields");
    assert_eq!(decoded.ante_cap, 0, "an old summary has no known cap");
    assert_eq!(decoded.config.game_win_ante, GAME_WIN_ANTE);
    let stat = &decoded.stats[0];
    assert_eq!(stat.wins, 1, "cap-relative fields are preserved");
    assert_eq!(stat.game_wins, 0);
    assert_eq!(stat.game_win_rate, 0.0);
    assert_eq!(stat.game_win_lower_bound, 0.0);
    assert_eq!(stat.mean_final_ante_on_game_win, 0.0);
}

#[test]
fn halving_promoted_count_rounds_up_and_keeps_one() {
    let halving = SuccessiveHalvingConfig::default();
    assert_eq!(halving.promoted_count(0), 0);
    assert_eq!(halving.promoted_count(1), 1);
    assert_eq!(halving.promoted_count(2), 1);
    assert_eq!(halving.promoted_count(3), 2);
    assert_eq!(halving.promoted_count(4), 2);
    assert_eq!(halving.promoted_count(5), 3);
    assert_eq!(
        SuccessiveHalvingConfig {
            keep_fraction: 0.0,
            extra_rollouts: 2
        }
        .promoted_count(4),
        1,
        "at least one action is always promoted"
    );
    assert_eq!(
        SuccessiveHalvingConfig {
            keep_fraction: 2.0,
            extra_rollouts: 2
        }
        .promoted_count(4),
        4,
        "keep_fraction is clamped"
    );
    assert!(SuccessiveHalvingConfig::default().runs_stage_two(2));
    assert!(!SuccessiveHalvingConfig::default().runs_stage_two(1));
    assert!(
        !SuccessiveHalvingConfig {
            keep_fraction: 0.5,
            extra_rollouts: 0,
        }
        .runs_stage_two(8),
        "zero extra rollouts skip stage 2"
    );
}

#[test]
fn promotion_ranks_by_bound_then_depth_then_order() {
    let legal = vec![
        (0, MacroAction::BuyJoker(0)),
        (1, MacroAction::LeaveShop),
        (2, MacroAction::Reroll),
        (3, MacroAction::BuyJoker(1)),
    ];
    // BuyJoker(0): bound 0.5, ante 2. LeaveShop: bound 0.5, ante 5 -> first.
    // Reroll/BuyJoker(1): bound 0.2, tie -> enumeration order.
    let per_action: Vec<Vec<(usize, bool)>> = vec![
        vec![(2, true), (2, false)],
        vec![(5, true), (5, false)],
        vec![(1, true), (1, false)],
        vec![(1, true), (1, false)],
    ];
    assert_eq!(promotion_order(&legal, &per_action, 1), vec![1, 0, 2, 3]);
}

#[test]
fn halving_promotes_the_top_half_and_extends_only_them() {
    let game = shop_game(0x5EED);
    let micro = micro();
    let macros = Macro::default();
    let config = SearchConfig {
        rollouts_per_action: 2,
        max_actions: 4,
        max_steps: 2,
        parallel: false,
        successive_halving: Some(SuccessiveHalvingConfig {
            keep_fraction: 0.5,
            extra_rollouts: 2,
        }),
        ..SearchConfig::default()
    };
    let decision = MacroSearch::new(&micro, &macros, config)
        .choose(&game)
        .expect("shop has legal actions");

    let promoted: Vec<&ActionSearchStats> = decision
        .stats
        .iter()
        .filter(|stats| stats.promoted)
        .collect();
    assert_eq!(promoted.len(), promotion_count_for(&decision, 0.5));
    assert!(promoted.len() >= 1 && promoted.len() < decision.stats.len());
    for stats in &decision.stats {
        assert_eq!(stats.stage1_trials + stats.stage2_trials, stats.trials);
        assert_eq!(stats.final_antes.len(), stats.trials);
        if stats.promoted {
            assert_eq!(stats.stage1_trials, 2, "{}", stats.key);
            assert_eq!(stats.stage2_trials, 2, "{}", stats.key);
            assert_eq!(stats.trials, 4, "{}", stats.key);
        } else {
            assert_eq!(stats.stage1_trials, 2, "{}", stats.key);
            assert_eq!(stats.stage2_trials, 0, "{}", stats.key);
            assert_eq!(stats.trials, 2, "{}", stats.key);
        }
    }

    // The choice comes from the promoted set.
    let chosen = decision
        .stats
        .iter()
        .find(|stats| stats.action == decision.chosen)
        .expect("chosen action is logged");
    assert!(chosen.promoted);
}

fn promotion_count_for(decision: &SearchDecision, keep_fraction: f64) -> usize {
    SuccessiveHalvingConfig {
        keep_fraction,
        extra_rollouts: 2,
    }
    .promoted_count(decision.stats.len())
}

#[test]
fn halving_with_zero_extra_rollouts_keeps_stage_one_only() {
    let game = shop_game(0x5EED);
    let micro = micro();
    let macros = Macro::default();
    let config = SearchConfig {
        rollouts_per_action: 2,
        max_actions: 4,
        max_steps: 2,
        parallel: false,
        successive_halving: Some(SuccessiveHalvingConfig {
            keep_fraction: 0.5,
            extra_rollouts: 0,
        }),
        ..SearchConfig::default()
    };
    let decision = MacroSearch::new(&micro, &macros, config)
        .choose(&game)
        .expect("shop has legal actions");
    for stats in &decision.stats {
        assert_eq!(stats.stage2_trials, 0);
        assert_eq!(stats.stage1_trials, stats.trials);
        assert!(
            stats.promoted,
            "no stage 2 means every completed action stays eligible"
        );
    }
}

#[test]
fn halving_disabled_keeps_every_action_eligible() {
    let game = shop_game(0x5EED);
    let micro = micro();
    let macros = Macro::default();
    let config = SearchConfig {
        rollouts_per_action: 1,
        max_actions: 4,
        max_steps: 2,
        parallel: false,
        successive_halving: None,
        ..SearchConfig::default()
    };
    let decision = MacroSearch::new(&micro, &macros, config)
        .choose(&game)
        .expect("shop has legal actions");
    assert!(decision.stats.iter().all(|stats| stats.promoted));
    assert!(decision.stats.iter().all(|stats| stats.stage2_trials == 0));
}

#[test]
fn selection_is_restricted_to_promoted_actions() {
    let config = SearchConfig::default();
    let stats = vec![
        stats(MacroAction::BuyJoker(0), 0.95, 9.0, 9.0),
        stats(MacroAction::LeaveShop, 0.20, 1.0, 1.0),
    ];
    assert_eq!(select_best_index(&stats, &config, 1), Some(0));
    assert_eq!(
        select_best_index_among(&stats, &[1], &config, 1),
        Some(1),
        "a pruned action cannot win even with a much better small sample"
    );
    assert_eq!(select_best_index_among(&stats, &[], &config, 1), None);
}

#[test]
fn search_is_deterministic_with_unlimited_micro_budgets() {
    let game = shop_game(0xCAFE);
    let micro = micro();
    let macros = Macro::default();
    let search = MacroSearch::new(&micro, &macros, tiny_config(2));
    let first = search.choose(&game).expect("first decision");
    let second = search.choose(&game).expect("second decision");
    assert_eq!(first.chosen, second.chosen);
    assert_eq!(first.stats.len(), second.stats.len());
    for (left, right) in first.stats.iter().zip(&second.stats) {
        assert_eq!(left.action, right.action);
        assert_eq!(left.key, right.key);
        assert_eq!(left.legal_index, right.legal_index);
        assert_eq!(left.trials, right.trials);
        assert_eq!(left.wins, right.wins);
        assert_eq!(left.final_antes, right.final_antes);
        assert!((left.win_lower_bound - right.win_lower_bound).abs() < 1e-12);
    }
}

#[test]
fn parallel_and_serial_search_agree_on_deep_rollouts() {
    // Long enough to reach at least one later shop and exercise the
    // fork's global card/Joker id minting.
    let game = shop_game(0x5EED);
    let micro = micro();
    let macros = Macro::default();
    let base = SearchConfig {
        rollouts_per_action: 2,
        max_actions: 4,
        max_steps: 60,
        common_random_numbers: true,
        parallel: true,
        fast_micro: Some(fast_micro_config()),
        ..SearchConfig::default()
    };
    let parallel = MacroSearch::new(&micro, &macros, base.clone())
        .choose(&game)
        .expect("parallel decision");
    let serial = MacroSearch::new(
        &micro,
        &macros,
        SearchConfig {
            parallel: false,
            ..base
        },
    )
    .choose(&game)
    .expect("serial decision");

    assert_eq!(parallel.chosen, serial.chosen);
    assert_eq!(parallel.stats.len(), serial.stats.len());
    assert_eq!(parallel.legal_action_count, serial.legal_action_count);
    for (left, right) in parallel.stats.iter().zip(&serial.stats) {
        assert_eq!(left.action, right.action);
        assert_eq!(left.trials, right.trials);
        assert_eq!(left.stage1_trials, right.stage1_trials);
        assert_eq!(left.stage2_trials, right.stage2_trials);
        assert_eq!(left.promoted, right.promoted);
        assert_eq!(left.wins, right.wins);
        assert_eq!(left.final_antes, right.final_antes);
    }
    assert!(
        parallel.stats.iter().any(|stats| stats.stage2_trials > 0),
        "the default config exercises stage 2"
    );
    assert!(
        parallel.stats.iter().any(|stats| !stats.promoted),
        "the default config prunes at least one action"
    );
}

#[test]
fn common_random_numbers_pair_stage_two_trials_across_survivors() {
    let base = 0xC0FFEE;
    let buy = MacroAction::BuyJoker(0);
    let leave = MacroAction::LeaveShop;
    let stage1_rollouts = SearchConfig::default().rollouts_per_action;
    let extra = SuccessiveHalvingConfig::default().extra_rollouts;
    for offset in 0..extra {
        let trial = stage1_rollouts + offset;
        assert_eq!(
            trial_seed(base, &buy, 0, trial, true),
            trial_seed(base, &leave, 4, trial, true),
            "stage-2 trial {trial} must pair survivors"
        );
        assert_ne!(
            trial_seed(base, &buy, 0, trial, true),
            trial_seed(base, &buy, 0, trial - 1, true),
            "stage-2 trials continue rather than repeat stage 1"
        );
    }
}

#[test]
fn no_legal_actions_returns_none() {
    let mut game = Game::new(GameConfig::new());
    game.stage = Stage::End(balatro_rs::stage::End::Lose);
    let micro = micro();
    let macros = Macro::default();
    let search = MacroSearch::new(&micro, &macros, tiny_config(1));
    assert!(search.choose(&game).is_none());
}

#[test]
fn rollout_uses_micro_without_panicking() {
    let game = shop_game(0x1234);
    let micro = micro();
    let macros = Macro::default();
    let config = RunConfig {
        ante_cap: 1,
        max_steps: 4,
        max_blind_steps: 4,
        capture: None,
    };
    let outcome = rollout(&game, &config, &micro, &macros).expect("rollout");
    assert!(outcome.final_ante >= 1);
}
