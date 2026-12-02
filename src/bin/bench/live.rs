//! Opt-in live replay through the BalatroBot client.

use std::{
    error::Error,
    fs,
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    time::Duration,
};

use balatro_rs::{card::card_display, game::Game, stage::Stage};
use jimbo::{
    balatrobot::BalatroBot,
    engine::{
        micro::{Action as MicroAction, Micro, Plan},
        score_delta_in_range, score_delta_matches,
    },
};
use serde::Serialize;
use serde_json::{Value as JsonValue, json};

use crate::{
    config::{BenchConfig, boxed},
    plan::{apply_plan_only, evaluate_plan, plan_json, plan_signature},
    report::panic_message,
    restore::{
        build_restore_spec, diff_restore, live_ante_scaling, map_hand_indices, restore_json,
        same_card_identity,
    },
};

async fn live_call<P: Serialize>(
    bot: &BalatroBot,
    method: &str,
    params: P,
    timeout_secs: u64,
) -> Result<JsonValue, String> {
    match tokio::time::timeout(Duration::from_secs(timeout_secs), bot.call(method, params)).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(error.to_string()),
        Err(_) => Err(format!(
            "{method} timed out after {timeout_secs}s; the live client may be in a pack/tag state"
        )),
    }
}

pub(super) async fn live_replay(
    config: &BenchConfig,
    micro: &Micro,
    game: &Game,
    plan: Option<Plan>,
    source: &str,
) -> Result<bool, Box<dyn Error + Send + Sync>> {
    if game.score >= game.required_score() {
        return Err(boxed(format!(
            "state is already cleared (score {} >= target {}); restore would race round evaluation",
            game.score,
            game.required_score()
        )));
    }
    if game.plays == 0 {
        return Err(boxed(
            "state has no hands left; restore would race round evaluation".to_string(),
        ));
    }
    let spec = build_restore_spec(game).map_err(boxed)?;
    let plan = match plan {
        Some(plan) => plan,
        None => micro.decide(game),
    };

    println!("live replay: {source}");
    println!(
        "  restore: ante {} round {} blind {:?} boss {} target {} score {} money {} hands {} discards {}",
        spec.ante,
        spec.round,
        spec.blind,
        spec.boss.id(),
        spec.target,
        spec.score,
        spec.money,
        spec.plays,
        spec.discards
    );
    println!(
        "  hand: {}",
        game.available
            .cards()
            .iter()
            .map(card_display)
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "  jokers: {}",
        game.jokers
            .iter()
            .map(|joker| format!("{}#{}", joker.id(), joker.instance_id()))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  plan: {}", plan_signature(&plan));

    println!(
        "  run seed: {}",
        game.seed_str.as_deref().unwrap_or("<none; boss forced>")
    );

    let bot = BalatroBot::new(&config.live.host, config.live.port);
    bot.health().await.map_err(|error| {
        format!(
            "live client unavailable at {}:{}: {error}",
            config.live.host, config.live.port
        )
    })?;

    bot.start_run_seeded("WHITE", "RED", game.seed_str.as_deref())
        .await
        .map_err(|error| format!("start live run: {error}"))?;
    let scaling = live_ante_scaling(&spec);
    bot.set(json!({
        "ante": spec.ante,
        "round": spec.round,
        "ante_scaling": scaling,
        "boss": spec.boss.id(),
    }))
    .await
    .map_err(|error| format!("set live blind/target: {error}"))?;

    // A save/load rebuilds the blind-select panes from the saved ante/boss
    // choices. Without it force_blind can select the old random boss pane.
    let saved = live_call(&bot, "save", json!({ "path": config.live.temp_save }), 15).await;
    match saved {
        Ok(_) => {
            if let Err(error) =
                live_call(&bot, "load", json!({ "path": config.live.temp_save }), 30).await
            {
                eprintln!(
                    "live replay: save/load blind refresh failed: {error}; continuing with the seeded/forced choice"
                );
            }
        }
        Err(error) => eprintln!(
            "live replay: save/load blind refresh failed: {error}; continuing with the seeded/forced choice"
        ),
    }

    live_call(
        &bot,
        "force_blind",
        json!({
            "blind": format!("{:?}", spec.blind),
            "boss": spec.boss.id(),
        }),
        20,
    )
    .await
    .map_err(|error| format!("force_blind failed: {error}"))?;
    let selected = bot
        .get_gamestate()
        .await
        .map_err(|error| format!("parse forced live blind: {error}"))?;
    if !matches!(selected.stage, Stage::Blind(_)) {
        return Err(boxed(format!(
            "force_blind left stage {:?}, expected Blind",
            selected.stage
        )));
    }

    live_call(&bot, "restore", restore_json(&spec), 30)
        .await
        .map_err(|error| format!("restore endpoint failed: {error}"))?;
    let before = bot
        .get_gamestate()
        .await
        .map_err(|error| format!("parse restored live state: {error}"))?;

    let diffs = diff_restore(game, &before);
    if diffs.is_empty() {
        println!("  restore clean");
    } else {
        println!("  restore diff:");
        for diff in &diffs {
            println!("    {diff}");
        }
    }

    let raw_before = bot.get_raw_gamestate().await.unwrap_or(JsonValue::Null);
    if let Some(order) = &plan.joker_order {
        bot.rearrange_jokers(order)
            .await
            .map_err(|error| format!("rearrange live jokers {order:?}: {error}"))?;
    }

    // The plan's indices refer to the captured hand. Restore preserves that
    // order and the card ids, but map explicitly so a reordered restore can
    // never play different cards from the plan.
    let source_hand = game.available.cards();
    let live_hand = before.available.cards();
    let mapped_fallback = map_hand_indices(&source_hand, &live_hand, &plan.fallback_play, "play")?;
    let mapped_hand_order = match &plan.hand_order {
        Some(order) => Some(map_hand_indices(
            &source_hand,
            &live_hand,
            order,
            "hand order",
        )?),
        None => None,
    };

    let mut hand_rearranged = false;
    if let Some(order) = &mapped_hand_order {
        if order.len() != live_hand.len() {
            return Err(boxed(format!(
                "hand order has {} entries for a {}-card restored hand",
                order.len(),
                live_hand.len()
            )));
        }
        match bot.rearrange_hand(order).await {
            Ok(_) => {
                // Confirm the live hand now starts with the planned cards
                // before committing to the play.
                let checked = bot
                    .get_gamestate()
                    .await
                    .map_err(|error| format!("parse rearranged live hand: {error}"))?;
                let checked_hand = checked.available.cards();
                let expected: Vec<usize> = order.iter().take(plan.play_count).copied().collect();
                for (position, &source_index) in expected.iter().enumerate() {
                    if position >= checked_hand.len()
                        || !same_card_identity(&source_hand[source_index], &checked_hand[position])
                    {
                        return Err(boxed(format!(
                            "live hand rearrange did not put {} at position {position}",
                            card_display(&source_hand[source_index])
                        )));
                    }
                }
                hand_rearranged = true;
            }
            Err(error) => {
                eprintln!("live replay: hand rearrange failed: {error}; using mapped indices");
            }
        }
    }

    let before_score = before.score;
    let before_money = before.money as i64;
    let after = match &plan.action {
        MicroAction::Play => {
            let indices: Vec<usize> = if hand_rearranged {
                (0..plan.play_count).collect()
            } else {
                mapped_fallback.clone()
            };
            println!("  live action: play {indices:?}");
            bot.play_hand(&indices)
                .await
                .map_err(|error| format!("live play {indices:?}: {error}"))?
        }
        MicroAction::Discard(indices) => {
            let indices = map_hand_indices(&source_hand, &live_hand, indices, "discard")?;
            println!("  live action: discard {indices:?}");
            bot.discard_hand(&indices)
                .await
                .map_err(|error| format!("live discard {indices:?}: {error}"))?
        }
    };

    let live_cleared = matches!(after.stage, Stage::PostBlind());
    let live_lost = matches!(after.stage, Stage::End(_));
    let live_score = after.score - before_score;
    let live_money = after.money as i64 - before_money;

    let sim_outcome = match catch_unwind(AssertUnwindSafe(|| apply_plan_only(&before, &plan))) {
        Ok(Ok(outcome)) => Ok(outcome),
        Ok(Err(error)) => Err(error.to_string()),
        Err(payload) => Err(format!("sim panicked: {}", panic_message(payload))),
    };
    let evaluation = evaluate_plan(game, &plan);

    let mut comparison = None;
    match &plan.action {
        MicroAction::Play => match &sim_outcome {
            Err(error) => comparison = Some(format!("sim apply failed: {error}")),
            Ok(sim) => {
                if sim.cleared != live_cleared || sim.lost != live_lost {
                    comparison = Some(format!(
                        "sim cleared={} lost={}, live cleared={live_cleared} lost={live_lost}",
                        sim.cleared, sim.lost
                    ));
                } else if !live_cleared {
                    if let Some(eval) = &evaluation {
                        let score_ok = if eval.exact && eval.triggers == 0 {
                            score_delta_matches(before.score, eval.score, live_score)
                        } else {
                            score_delta_in_range(
                                before.score,
                                live_score,
                                eval.min_score,
                                eval.max_score,
                            )
                        };
                        let money_ok = (!eval.exact || eval.triggers > 0)
                            || (eval.money_delta - live_money as f64).abs() < 1e-6;
                        if !score_ok || !money_ok {
                            comparison = Some(format!(
                                "current eval {:.2} ({}..{}) / {:+.2}$, live {live_score} / {live_money:+}",
                                eval.score, eval.min_score, eval.max_score, eval.money_delta
                            ));
                        }
                    } else if sim.actual_score != live_score || sim.actual_money != live_money {
                        comparison = Some(format!(
                            "sim {} / {:+}, live {live_score} / {live_money:+}",
                            sim.actual_score, sim.actual_money
                        ));
                    }
                }
            }
        },
        MicroAction::Discard(_) => match &sim_outcome {
            Err(error) => comparison = Some(format!("sim discard failed: {error}")),
            Ok(sim) => {
                if sim.actual_score != live_score
                    || sim.actual_money != live_money
                    || sim.cleared != live_cleared
                    || sim.lost != live_lost
                {
                    comparison = Some(format!(
                        "sim discard {} / {:+}, live {live_score} / {live_money:+}",
                        sim.actual_score, sim.actual_money
                    ));
                }
            }
        },
    }

    if let Some(prediction) = &plan.predicted {
        println!("  stored plan prediction: {:.2}", prediction.score);
    }
    if let Some(eval) = &evaluation {
        println!(
            "  current eval: {:.2} ({}..{}, {:+.2}$)",
            eval.score, eval.min_score, eval.max_score, eval.money_delta
        );
        if let Some(prediction) = &plan.predicted
            && (prediction.score - eval.score).abs() > 1e-6
        {
            println!(
                "  note: stored plan prediction is historical; current evaluation is {:.2}",
                eval.score
            );
        }
    }
    if live_cleared {
        println!("  live: cleared the blind");
    } else if live_lost {
        println!("  live: lost the run");
    } else {
        println!("  live: score {live_score} / money {live_money:+}");
    }
    match &sim_outcome {
        Ok(outcome) => println!(
            "  sim (restored): score {} / money {:+} (cleared={}, lost={})",
            outcome.actual_score, outcome.actual_money, outcome.cleared, outcome.lost
        ),
        Err(error) => println!("  sim (restored) failed: {error}"),
    }

    let directory = PathBuf::from("target/bench_live_replays");
    let _ = fs::create_dir_all(&directory);
    let record = json!({
        "source": source,
        "restore_diff": diffs,
        "plan": plan_json(&plan),
        "stored_prediction": plan.predicted.as_ref().map(|prediction| json!({
            "score": prediction.score,
            "min_score": prediction.min_score,
            "max_score": prediction.max_score,
            "money": prediction.money_delta,
            "triggers": prediction.triggers,
        })),
        "current_evaluation": evaluation.as_ref().map(|evaluation| json!({
            "score": evaluation.score,
            "min_score": evaluation.min_score,
            "max_score": evaluation.max_score,
            "money": evaluation.money_delta,
            "triggers": evaluation.triggers,
        })),
        "live_actual": {
            "score": live_score,
            "money": live_money,
            "cleared": live_cleared,
            "lost": live_lost,
            "stage": format!("{:?}", after.stage),
        },
        "sim_actual": match &sim_outcome {
            Ok(outcome) => json!({
                "score": outcome.actual_score,
                "money": outcome.actual_money,
                "cleared": outcome.cleared,
                "lost": outcome.lost,
            }),
            Err(error) => json!({ "error": error }),
        },
        "comparison": comparison.clone(),
        "restore": restore_json(&spec),
        "before": serde_json::to_value(&before)
            .map_err(|error| format!("serialize restored live state: {error}"))?,
        "raw_before": raw_before,
    });
    let pretty = serde_json::to_string_pretty(&record)
        .map_err(|error| format!("serialize live replay: {error}"))?;
    let path = directory.join("latest.json");
    if let Err(error) = fs::write(&path, &pretty) {
        eprintln!("live replay: failed to write {}: {error}", path.display());
    } else {
        println!("  capture: {}", path.display());
    }

    let matched = comparison.is_none();
    if let Some(message) = comparison {
        println!("  live replay MISMATCH: {message}");
    } else {
        println!("  live replay matched");
    }
    Ok(matched)
}
