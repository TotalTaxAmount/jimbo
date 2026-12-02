//! Live/sim setup, scenario execution, and differential comparison helpers.

use std::time::Duration;

use balatro_rs::{
    available::Available,
    card::{Card, Enhancement, Suit, Value, card_display},
    consumable::Consumable,
    game::{Game, LiveAction, ScoreEvaluation},
    hand::SelectHand,
    joker::{JokerEffects, Jokers, SelectorValue},
    pack::PackContent,
    stage::{Blind, Stage},
};
use balatro_types::BossBlind;
use jimbo::{
    balatrobot::BalatroBot,
    config::Config,
    engine::{
        macros::{MacroAction, consumable_target_range, shop_action},
        micro::{Action as MicroAction, Micro},
        score_delta_in_range, score_delta_matches,
    },
};

use jimbo::engine::live::ExecuteLive;
use serde_json::{Value as JsonValue, json};
use tokio::time::sleep;

use super::diff::{MacroFlags, diff_state, macro_diff};
use super::report::{first_field, summarize_messages};
use super::spec::{CardSpec, DiffPolicy, JokerSpec, Row, Scenario, ScenarioRunner, Step, Suite};
use super::tag_shop::run_tag_shop;
use super::{BASE_SAVE, BASE_SELECT_SAVE, BOSS_SELECT_SAVE, MatrixResult};

fn card_json(spec: &CardSpec) -> JsonValue {
    let mut value = json!({ "key": spec.key });
    if !spec.enhancement.is_empty() {
        value["enhancement"] = json!(spec.enhancement);
    }
    if let Some(edition) = spec.edition {
        value["edition"] = json!(edition);
    }
    if let Some(seal) = spec.seal {
        value["seal"] = json!(seal);
    }
    value
}

fn joker_json(spec: &JokerSpec) -> JsonValue {
    let mut value = json!({ "key": spec.key });
    if let Some(edition) = spec.edition {
        value["edition"] = json!(edition);
    }
    value
}

fn card_from_key(key: &str) -> Option<Card> {
    let (raw_suit, raw_value) = key.split_once('_')?;
    let suit = match raw_suit {
        "S" => Suit::Spade,
        "C" => Suit::Club,
        "H" => Suit::Heart,
        "D" => Suit::Diamond,
        _ => return None,
    };
    let value = match raw_value {
        "2" => Value::Two,
        "3" => Value::Three,
        "4" => Value::Four,
        "5" => Value::Five,
        "6" => Value::Six,
        "7" => Value::Seven,
        "8" => Value::Eight,
        "9" => Value::Nine,
        "T" => Value::Ten,
        "J" => Value::Jack,
        "Q" => Value::Queen,
        "K" => Value::King,
        "A" => Value::Ace,
        _ => return None,
    };
    Some(Card::new(value, suit))
}

fn expected_card(spec: &CardSpec) -> Option<Card> {
    let mut card = card_from_key(spec.key)?;
    card.enhancement = match spec.enhancement {
        "BONUS" => Some(Enhancement::Bonus),
        "MULT" => Some(Enhancement::Mult),
        "WILD" => Some(Enhancement::Wild),
        "GLASS" => Some(Enhancement::Glass),
        "STEEL" => Some(Enhancement::Steel),
        "STONE" => Some(Enhancement::Stone),
        "GOLD" => Some(Enhancement::Gold),
        "LUCKY" => Some(Enhancement::Lucky),
        _ => None,
    };
    Some(card)
}

pub(crate) async fn ensure_base(bot: &BalatroBot) -> MatrixResult<Game> {
    bot.return_to_menu().await?;
    bot.start_run("WHITE", "RED").await?;
    bot.set(json!({ "ante": 8, "round": 8 })).await?;
    // `force_blind` requires BLIND_SELECT; keep a base at that stage too.
    bot.save(BASE_SELECT_SAVE).await?;
    let game = bot.select_blind().await?;
    if game.required_score() < 10_000.0 {
        return Err(format!(
            "base blind target is only {}; expected a high ante target",
            game.required_score()
        )
        .into());
    }
    bot.save(BASE_SAVE).await?;
    Ok(game)
}

async fn run_boss(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    let boss = scenario.boss.ok_or("boss scenario without a boss blind")?;
    // Finishers only exist at ante 8; other bosses use their minimum ante.
    let ante = if boss.is_finisher() {
        8
    } else {
        boss.min_ante().max(1) as usize
    };

    bot.load(BASE_SELECT_SAVE).await?;
    let select_state = bot
        .set(json!({
            "ante": ante,
            "round": 8,
            "ante_scaling": 1.0,
            "boss": boss.id(),
        }))
        .await?;
    // The panes are built from the saved ante/boss choices; rebuild them so
    // force_blind selects the requested boss instead of the base's old pick.
    bot.save(BOSS_SELECT_SAVE).await?;
    bot.load(BOSS_SELECT_SAVE).await?;

    // Amber Acorn hides and shuffles the Joker lineup at blind start, so its
    // scenario Jokers must exist before the blind is forced. The client uses
    // `G.jokers:shuffle('aajk')`, which the simulator cannot reproduce
    // seed-exactly; this row mirrors the observed live hidden set/order into
    // the sim for differential validation and compares score/money and the
    // hidden-id set, never the permutation.
    let jokers_before_blind = boss == BossBlind::AmberAcorn && !scenario.jokers.is_empty();
    if jokers_before_blind {
        for joker in &scenario.jokers {
            bot.add(joker_json(joker)).await?;
        }
    }

    let mut live = bot.force_blind("Boss", Some(boss.id())).await?;
    if jokers_before_blind {
        // Amber flips the Jokers immediately but shuffles them in delayed
        // E_MANAGER events (~1s total). Read the settled lineup so the score
        // comparison and the differential mirror use the final order.
        sleep(Duration::from_millis(1200)).await;
        live = bot.get_gamestate().await?;
    }
    if let Some(money) = scenario.initial_money {
        live = bot.set(json!({ "money": money })).await?;
    }
    let target = live.required_score();

    // Drive the simulator to the same boss from the same blind-select base.
    // `select_blind` is private to the engine and needs the Small/Big rounds
    // cleared first, so mirror the Boss-selection state it establishes.
    let mut sim = select_state;
    sim.required_score_override = None;
    sim.current_boss = Some(boss);
    sim.blind = Some(Blind::Boss);
    sim.stage = Stage::Blind(Blind::Boss);
    sim.plays = sim.plays_per_round();
    if sim.active_boss() == Some(BossBlind::Needle) {
        sim.plays = 1;
    }
    sim.discards_remaining = sim.discards_per_round();
    if sim.active_boss() == Some(BossBlind::Water) {
        sim.discards_remaining = 0;
    }
    // The client picks Cerulean Bell's forced card during the deal, which is
    // not replayed when the simulator is driven to the blind manually.
    sim.forced_card_id = live.forced_card_id;
    sim.boss_start_most_played_hand = Some(sim.most_played_hand_rank());
    if let Some(money) = scenario.initial_money {
        sim.money = money.max(0) as usize;
        sim.debt = (-money).max(0) as usize;
    }
    // Differential-only mirror: the client has already shuffled the hidden
    // lineup, and its `aajk` stream has no seed parity in the simulator.
    if jokers_before_blind {
        sim.jokers = live.jokers.clone();
        sim.set_hidden_jokers(live.hidden_joker_ids().clone());
        sim.register_jokers();
    }

    let mut start_failures = diff_state(&live, &sim, DiffPolicy::Boss);
    if jokers_before_blind && live.hidden_joker_ids().len() != live.jokers.len() {
        start_failures.push(format!(
            "amber_hidden_set: {} of {} Jokers hidden",
            live.hidden_joker_ids().len(),
            live.jokers.len()
        ));
    }

    if scenario.steps.is_empty() {
        let detail = if start_failures.is_empty() {
            format!("state matches ({:?})", scenario.diff)
        } else {
            let first = start_failures[0]
                .split(':')
                .next()
                .unwrap_or("unknown")
                .to_string();
            format!("first divergence: {first}; {}", start_failures.join("; "))
        };

        return Ok(Row {
            name: scenario.name.clone(),
            status: if start_failures.is_empty() {
                "OK".to_string()
            } else {
                "FAIL".to_string()
            },
            prediction: None,
            actual_score: 0.0,
            actual_money: 0,
            detail,
            boss: Some(format!("{} ({})", boss.name(), boss.id())),
            target: Some(target),
        });
    }

    // Action scenarios must agree on the forced state before playing.
    if !start_failures.is_empty() {
        return Ok(Row {
            name: scenario.name.clone(),
            status: "FAIL".to_string(),
            prediction: None,
            actual_score: 0.0,
            actual_money: 0,
            detail: format!("start state: {}", start_failures.join("; ")),
            boss: Some(format!("{} ({})", boss.name(), boss.id())),
            target: Some(target),
        });
    }

    // Clone the live forced state so card ids line up, then drive both sides
    // through the same steps.
    let mut live = live;
    // Scenario Jokers join the forced boss state before any action so their
    // live ids are mirrored by the simulator clone below. Amber Acorn's Jokers
    // were already added before `force_blind` so the client could hide them.
    if !jokers_before_blind {
        for joker in &scenario.jokers {
            live = bot.add(joker_json(joker)).await?;
        }
    }
    // Scenario cards are deterministic fixtures for rows that need a
    // particular card class (for example The Mark's face cards). They join
    // the post-deal hand before the simulator clone so both sides share ids.
    for card in &scenario.cards {
        live = bot.add(card_json(card)).await?;
    }
    let mut sim = live.clone();
    let before_score = live.score;
    let before_money = live.available_money();
    let mut prediction: Option<ScoreEvaluation> = None;
    // Score/money when the predicted play starts; earlier steps (a Joker
    // sale) are outside what the play prediction models.
    let mut play_before: Option<(f64, i64)> = None;

    for (index, step) in scenario.steps.iter().enumerate() {
        if let Some(played) = step_play_cards(step, &live) {
            play_before = Some((live.score, live.available_money()));
            prediction = live.calc_score_pure(&played);
        }
        if let Err(error) = execute_step(bot, step, &mut live, &mut sim, &[]).await {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!("ERROR: step {}: {error}", index + 1),
                prediction: None,
                actual_score: 0.0,
                actual_money: 0,
                detail: String::new(),
                boss: Some(format!("{} ({})", boss.name(), boss.id())),
                target: Some(target),
            });
        }
        // The client re-picks Cerulean Bell's forced card on every draw from
        // its own RNG stream. Mirror its observed choice; the simulator's own
        // re-pick is covered by unit tests.
        if live.active_boss() == Some(BossBlind::CeruleanBell) {
            match live.forced_card_id {
                Some(id) => sim.set_forced_card_id(id),
                None => sim.clear_forced_card_id(),
            }
        }
    }

    let actual_score = live.score - before_score;
    let actual_money = live.available_money() - before_money;
    let sim_score = sim.score - before_score;
    let sim_money = sim.available_money() - before_money;
    let mut failures = diff_state(&live, &sim, DiffPolicy::BossAction);
    if sim_score != actual_score {
        failures.push(format!("score_delta: live {actual_score}, sim {sim_score}"));
    }
    if sim_money != actual_money {
        failures.push(format!(
            "money_delta: live {actual_money:+}, sim {sim_money:+}"
        ));
    }
    // These hands are deterministic, so the stored prediction must equal the
    // played hand's delta exactly unless a probabilistic trigger was reported.
    if let Some(evaluation) = prediction.as_ref() {
        let score_before_play = play_before.map_or(before_score, |(score, _)| score);
        let played_score = play_before.map_or(actual_score, |(score, _)| live.score - score);
        let played_money =
            play_before.map_or(actual_money, |(_, money)| live.available_money() - money);
        let score_ok = if evaluation.exact && evaluation.triggers == 0 {
            score_delta_matches(score_before_play, evaluation.score, played_score)
        } else {
            score_delta_in_range(
                score_before_play,
                played_score,
                evaluation.min_score,
                evaluation.max_score,
            )
        };
        if !score_ok {
            failures.push(format!(
                "predicted_score: expected {} ({}..{}), live {played_score}",
                evaluation.score, evaluation.min_score, evaluation.max_score
            ));
        }
        let money_ok = if evaluation.exact && evaluation.triggers == 0 {
            evaluation.money_delta == played_money as f64
        } else {
            true
        };
        if !money_ok {
            failures.push(format!(
                "predicted_money: expected {:+.2}, live {:+.2}",
                evaluation.money_delta, played_money
            ));
        }
    }
    let detail = if failures.is_empty() {
        format!("state matches ({:?})", scenario.diff)
    } else {
        let first = failures[0]
            .split(':')
            .next()
            .unwrap_or("unknown")
            .to_string();
        format!("first divergence: {first}; {}", failures.join("; "))
    };

    Ok(Row {
        name: scenario.name.clone(),
        status: if failures.is_empty() {
            "OK".to_string()
        } else {
            "FAIL".to_string()
        },
        prediction: prediction.map(|evaluation| {
            (
                evaluation.score,
                evaluation.min_score,
                evaluation.max_score,
                evaluation.money_delta,
                evaluation.triggers,
            )
        }),
        actual_score,
        actual_money,
        detail,
        boss: Some(format!("{} ({})", boss.name(), boss.id())),
        target: Some(target),
    })
}

fn live_only_row(scenario: &Scenario, status: &str, detail: String, target: Option<f64>) -> Row {
    let boss = BossBlind::Pillar;
    Row {
        name: scenario.name.clone(),
        status: status.to_string(),
        prediction: None,
        actual_score: 0.0,
        actual_money: 0,
        detail,
        boss: Some(format!("{} ({})", boss.name(), boss.id())),
        target,
    }
}

/// Play a fresh ante through Small and Big, then force The Pillar and assert
/// that exactly the two cards played in those blinds are debuffed. The client
/// is the source of truth here: the differential simulator cannot cheaply
/// replay the cross-blind ante (RNG, deck order, and shop transitions), so this
/// row is a live-only assertion rather than a sim comparison.
async fn run_pillar(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    let boss = BossBlind::Pillar;
    bot.return_to_menu().await?;
    // The menu transition is asynchronous; starting immediately can race the
    // client's state and return INVALID_STATE. Let it settle, then retry once.
    sleep(Duration::from_millis(1000)).await;
    let mut live = match bot.start_run("WHITE", "RED").await {
        Ok(game) => game,
        Err(first) => {
            sleep(Duration::from_millis(1000)).await;
            match bot.start_run("WHITE", "RED").await {
                Ok(game) => game,
                Err(second) => {
                    return Err(format!("start failed after retry: {first}; {second}").into());
                }
            }
        }
    };
    if !matches!(live.stage, Stage::PreBlind()) {
        return Ok(live_only_row(
            scenario,
            "FAIL",
            format!(
                "fresh run did not start at BLIND_SELECT (got {:?})",
                live.stage
            ),
            None,
        ));
    }

    // Set the Boss choice before the first blind is forced. The current
    // blind-select panes were already built, but the panes for the following
    // blinds are rebuilt from `blind_choices`, so Small/Big still work and the
    // final Boss pane selects The Pillar.
    bot.set(json!({ "boss": boss.id() })).await?;

    let mut markers = Vec::with_capacity(2);
    let mut target = None;
    for (blind, label) in [("Small", "small"), ("Big", "big")] {
        live = bot.force_blind(blind, None).await?;
        let Some(card) = live.available.cards().first().copied() else {
            return Ok(live_only_row(
                scenario,
                "FAIL",
                format!("{label}: no cards dealt"),
                target,
            ));
        };
        let marker = card.id;
        markers.push(marker);

        let required = live.required_score();
        target = Some(required);
        live = bot
            .set(json!({ "chips": (required - 1.0).max(0.0) }))
            .await?;
        if live.available.cards().first().map(|card| card.id) != Some(marker) {
            return Ok(live_only_row(
                scenario,
                "FAIL",
                format!("{label}: hand changed after setting chips (marker {marker} moved)"),
                target,
            ));
        }
        live = bot.play_hand(&[0]).await?;
        if !matches!(live.stage, Stage::PostBlind()) {
            return Ok(live_only_row(
                scenario,
                "FAIL",
                format!(
                    "{label}: marker {marker} did not clear the blind (got {:?})",
                    live.stage
                ),
                target,
            ));
        }

        bot.cash_out().await?;
        live = bot.next_round().await?;
        if !matches!(live.stage, Stage::PreBlind()) {
            return Ok(live_only_row(
                scenario,
                "FAIL",
                format!(
                    "{label}: expected BLIND_SELECT after cash out (got {:?})",
                    live.stage
                ),
                target,
            ));
        }
    }

    live = bot.force_blind("Boss", Some(boss.id())).await?;
    if live.current_boss != Some(boss) {
        return Ok(live_only_row(
            scenario,
            "FAIL",
            format!("boss: expected {}, got {:?}", boss.id(), live.current_boss),
            target,
        ));
    }

    let boss_target = live.required_score();
    let mut debuffed: Vec<usize> = live.debuffed_card_ids().iter().copied().collect();
    debuffed.sort_unstable();

    let mut issues = Vec::new();
    for marker in &markers {
        if !live.debuffed_card_ids().contains(marker) {
            issues.push(format!("marker {marker} not debuffed"));
        }
    }
    for id in &debuffed {
        if !markers.contains(id) {
            issues.push(format!("unplayed card {id} debuffed"));
        }
    }

    // Any card not played in the ante is a control. With a fresh run only the
    // two markers were played, so a debuffed control would be a real failure.
    let control = live
        .available
        .cards()
        .into_iter()
        .chain(live.deck.cards())
        .chain(live.discarded.iter().copied())
        .map(|card| card.id)
        .find(|id| !markers.contains(id));
    if let Some(control) = control {
        if live.debuffed_card_ids().contains(&control) {
            issues.push(format!("control {control} debuffed"));
        }
    } else {
        issues.push("no control card available".to_string());
    }

    let markers_text = markers
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let debuffed_text = debuffed
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let control_text = control
        .map(|id| id.to_string())
        .unwrap_or_else(|| "-".to_string());
    let detail = if issues.is_empty() {
        format!(
            "live-only: markers [{markers_text}] debuffed [{debuffed_text}]; control {control_text} not debuffed"
        )
    } else {
        format!(
            "live-only: markers [{markers_text}] debuffed [{debuffed_text}]; control {control_text}; {}",
            issues.join("; ")
        )
    };

    Ok(live_only_row(
        scenario,
        if issues.is_empty() { "OK" } else { "FAIL" },
        detail,
        Some(boss_target),
    ))
}

pub(crate) async fn run_scenario(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    if scenario.suite == Suite::Boss {
        return match scenario.runner {
            ScenarioRunner::Boss => run_boss(bot, scenario).await,
            ScenarioRunner::PillarAnte => run_pillar(bot, scenario).await,
            ScenarioRunner::TagShop => unreachable!("tag-shop rows are macro scenarios"),
        };
    }
    if scenario.suite == Suite::Macro {
        return match scenario.runner {
            ScenarioRunner::TagShop => run_tag_shop(bot, scenario).await,
            ScenarioRunner::Boss | ScenarioRunner::PillarAnte => run_macro(bot, scenario).await,
        };
    }
    for joker in &scenario.jokers {
        match Jokers::from_id(joker.key) {
            Some(parsed) if parsed.is_implemented() => {}
            Some(_) => {
                return Ok(Row {
                    name: scenario.name.clone(),
                    status: "SKIP: unimplemented joker".to_string(),
                    prediction: None,
                    actual_score: 0.0,
                    actual_money: 0,
                    detail: String::new(),
                    ..Row::default()
                });
            }
            None => {
                return Ok(Row {
                    name: scenario.name.clone(),
                    status: format!("ERROR: unknown joker {}", joker.key),
                    prediction: None,
                    actual_score: 0.0,
                    actual_money: 0,
                    detail: String::new(),
                    ..Row::default()
                });
            }
        }
    }

    bot.load(BASE_SAVE).await?;
    let mut setup = json!({
        "chips": scenario.initial_chips.unwrap_or(0.0),
        "hands": scenario.hands,
        "discards": scenario.initial_discards.unwrap_or(4),
    });
    if let Some(money) = scenario.initial_money {
        setup["money"] = json!(money);
    }
    let mut game = bot.set(setup).await?;

    // Add cards before jokers: hand-size jokers (Turtle Bean) make the client
    // try to refill the hand to the new limit, which can stall the add call.
    for card in &scenario.cards {
        game = bot.add(card_json(card)).await?;
    }
    for joker in &scenario.jokers {
        game = bot.add(joker_json(joker)).await?;
    }

    let hand = game.available.cards();
    let start = hand
        .len()
        .checked_sub(scenario.cards.len())
        .ok_or("hand shorter than the added card block")?;

    for (index, spec) in scenario.cards.iter().enumerate() {
        let expected = expected_card(spec).ok_or("invalid card spec")?;
        let actual = hand[start + index];
        if actual.value != expected.value
            || actual.suit != expected.suit
            || actual.enhancement != expected.enhancement
        {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!(
                    "ERROR: added block mismatch at {} ({} vs {})",
                    index,
                    card_display(&actual),
                    card_display(&expected)
                ),
                prediction: None,
                actual_score: 0.0,
                actual_money: 0,
                detail: String::new(),
                ..Row::default()
            });
        }
    }

    let added_ids: Vec<usize> = hand[start..start + scenario.cards.len()]
        .iter()
        .map(|card| card.id)
        .collect();
    if !scenario.steps.is_empty() {
        return run_exotic(bot, scenario, game, added_ids).await;
    }

    let offsets: Vec<usize> = if scenario.play.is_empty() {
        (0..scenario.cards.len()).collect()
    } else {
        scenario.play.clone()
    };
    if let Some(bad) = offsets
        .iter()
        .find(|offset| **offset >= scenario.cards.len())
    {
        return Ok(Row {
            name: scenario.name.clone(),
            status: format!("ERROR: play offset {bad} out of range"),
            prediction: None,
            actual_score: 0.0,
            actual_money: 0,
            detail: String::new(),
            ..Row::default()
        });
    }
    let indices: Vec<usize> = offsets.iter().map(|offset| start + offset).collect();
    let played: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();

    let Some(prediction) = game.calc_score_pure(&played) else {
        return Ok(Row {
            name: scenario.name.clone(),
            status: "ERROR: illegal play".to_string(),
            prediction: None,
            actual_score: 0.0,
            actual_money: 0,
            detail: String::new(),
            ..Row::default()
        });
    };

    let before_score = game.score;
    let before_money = game.money;
    let after = bot.play_hand(&indices).await?;

    if matches!(after.stage, Stage::PostBlind()) {
        return Ok(Row {
            name: scenario.name.clone(),
            status: "CLEARED".to_string(),
            prediction: Some((
                prediction.score,
                prediction.min_score,
                prediction.max_score,
                prediction.money_delta,
                prediction.triggers,
            )),
            actual_score: 0.0,
            actual_money: 0,
            detail: String::new(),
            ..Row::default()
        });
    }

    let actual_score = after.score - before_score;
    let actual_money = after.money as i64 - before_money as i64;

    let score_ok = if prediction.exact && prediction.triggers == 0 {
        score_delta_matches(before_score, prediction.score, actual_score)
    } else {
        score_delta_in_range(
            before_score,
            actual_score,
            prediction.min_score,
            prediction.max_score,
        )
    };
    let money_ok = if prediction.exact && prediction.triggers == 0 {
        prediction.money_delta == actual_money as f64
    } else {
        true
    };

    if !score_ok || !money_ok {
        eprintln!(
            "TRACE mismatch {}: predicted {:.1} ({}..{}) actual {}",
            scenario.name,
            prediction.score,
            prediction.min_score,
            prediction.max_score,
            actual_score
        );
        eprintln!(
            "  played: {:?}",
            played.iter().map(card_display).collect::<Vec<_>>()
        );
        for joker in &game.jokers {
            eprintln!(
                "  joker {} edition={:?} state={:?}",
                joker.id(),
                joker.edition(),
                joker.state()
            );
        }
        if let Ok(made) = SelectHand::new(played.clone()).best_hand_with_rules(game.hand_rules()) {
            let mut trace_game = game.clone();
            let (trace_score, trace) = trace_game.calc_score_traced(made);
            eprintln!("  sim trace score={trace_score}");
            for step in &trace.0 {
                eprintln!(
                    "    {} (chips {} mult {})",
                    step.describe(),
                    step.chips_after,
                    step.mult_value_after()
                );
            }
        }
    }

    let status = if score_ok && money_ok {
        if prediction.exact && prediction.triggers == 0 {
            "OK".to_string()
        } else {
            "OK(range)".to_string()
        }
    } else if score_ok {
        "MONEY_DIFF".to_string()
    } else {
        "MISMATCH".to_string()
    };

    Ok(Row {
        name: scenario.name.clone(),
        status,
        prediction: Some((
            prediction.score,
            prediction.min_score,
            prediction.max_score,
            prediction.money_delta,
            prediction.triggers,
        )),
        actual_score,
        actual_money,
        detail: String::new(),
        ..Row::default()
    })
}

fn suit_key(suit: Suit) -> &'static str {
    match suit {
        Suit::Spade => "S",
        Suit::Club => "C",
        Suit::Heart => "H",
        Suit::Diamond => "D",
    }
}

fn value_key(value: Value) -> &'static str {
    match value {
        Value::Two => "2",
        Value::Three => "3",
        Value::Four => "4",
        Value::Five => "5",
        Value::Six => "6",
        Value::Seven => "7",
        Value::Eight => "8",
        Value::Nine => "9",
        Value::Ten => "T",
        Value::Jack => "J",
        Value::Queen => "Q",
        Value::King => "K",
        Value::Ace => "A",
    }
}

fn selector_matches(game: &Game, selector: &SelectorValue, card: &Card) -> bool {
    if card.enhancement == Some(Enhancement::Stone) {
        return false;
    }
    match selector {
        SelectorValue::Suit(suit) => game.matches_suit(card, *suit),
        SelectorValue::Value(value) => card.value == *value,
        SelectorValue::RankSuit(value, suit) => {
            card.value == *value && game.matches_suit(card, *suit)
        }
        SelectorValue::HandRank(_) => false,
    }
}

fn resolve_added_ids(added_ids: &[usize], offsets: &[usize]) -> MatrixResult<Vec<usize>> {
    offsets
        .iter()
        .map(|offset| {
            added_ids
                .get(*offset)
                .copied()
                .ok_or_else(|| format!("added card offset {offset} out of range").into())
        })
        .collect()
}

fn ids_to_indices(game: &Game, ids: &[usize]) -> MatrixResult<Vec<usize>> {
    let hand = game.available.cards();
    ids.iter()
        .map(|id| {
            hand.iter()
                .position(|card| card.id == *id)
                .ok_or_else(|| format!("card id {id} is not in hand").into())
        })
        .collect()
}

/// Index of the first card in the live hand matching `predicate`.
fn first_matching_index(game: &Game, predicate: impl Fn(&Card) -> bool) -> Option<usize> {
    game.available
        .cards()
        .iter()
        .position(|card| predicate(card))
}

fn first_face_index(game: &Game) -> Option<usize> {
    first_matching_index(game, Card::is_face_card)
}

fn first_hidden_index(game: &Game) -> Option<usize> {
    first_matching_index(game, |card| game.is_card_hidden(card.id))
}

/// First pack on a shop shelf that the current money can buy, using the same
/// discount the client applies. `None` outside a shop or when nothing is
/// affordable.
fn first_affordable_pack(game: &Game) -> Option<usize> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .packs
        .iter()
        .position(|offer| offer.effective_cost(discount) <= game.money)
}

/// First affordable, unowned voucher.
pub(crate) fn first_affordable_voucher(game: &Game) -> Option<usize> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    game.shop
        .vouchers
        .iter()
        .position(|offer| !offer.owned && offer.effective_cost(0) <= game.money)
}

/// First affordable consumable, when a consumable slot is free.
pub(crate) fn first_affordable_consumable(game: &Game) -> Option<usize> {
    if !matches!(game.stage, Stage::Shop()) || game.consumables.len() >= game.consumable_slots() {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .consumables
        .iter()
        .position(|offer| offer.effective_cost(discount) <= game.money)
}

/// First affordable playing card on the shop shelf.
pub(crate) fn first_affordable_playing_card(game: &Game) -> Option<usize> {
    if !matches!(game.stage, Stage::Shop()) {
        return None;
    }
    let discount = game.vouchers.discount_pct();
    game.shop
        .cards
        .iter()
        .position(|offer| offer.effective_cost(discount) <= game.money)
}

/// First owned joker that can be sold (eternal jokers cannot).
fn first_sellable_joker(game: &Game) -> Option<usize> {
    game.jokers
        .iter()
        .position(|joker| !joker.stickers().eternal)
}

/// First owned consumable, if any.
fn first_owned_consumable(game: &Game) -> Option<usize> {
    (!game.consumables.is_empty()).then_some(0)
}

/// Whether the shop can pay for another reroll. Free rerolls (Chaos tag,
/// Reroll Surplus) do not touch the price.
fn can_reroll(game: &Game) -> bool {
    matches!(game.stage, Stage::Shop())
        && (game.free_rerolls > 0 || game.available_money() >= game.reroll_cost as i64)
}

/// Whether a consumable purchase would have a slot to land in.
fn has_free_consumable_slot(game: &Game) -> bool {
    game.consumables.len() < game.consumable_slots()
}

/// First owned consumable whose target requirement fits the current hand.
/// Returns the consumable index and the hand indices to target.
pub(crate) fn first_usable_consumable(game: &Game) -> Option<(usize, Vec<usize>)> {
    let hand_len = game.available.cards().len();
    game.consumables
        .iter()
        .enumerate()
        .find_map(|(index, item)| {
            let (min, _) = consumable_target_range(item);
            if min > 0 && !matches!(game.stage, Stage::Blind(_)) {
                return None;
            }
            if min > hand_len {
                return None;
            }
            Some((index, (0..min).collect()))
        })
}

/// First open-pack card that needs targets, plus hand indices that satisfy
/// its minimum target count.
pub(crate) fn first_target_pack_pick(game: &Game) -> Option<(usize, Vec<usize>)> {
    let hand_len = game.available.cards().len();
    game.open_pack
        .as_ref()?
        .contents
        .iter()
        .enumerate()
        .find_map(|(index, content)| {
            let (min, _) = pack_content_targets(content);
            if min == 0 || min > hand_len {
                return None;
            }
            Some((index, (0..min).collect()))
        })
}

/// Target range of an open pack's content, mirroring `MacroAction`'s rules.
fn pack_content_targets(content: &PackContent) -> (usize, usize) {
    match content {
        PackContent::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets()),
        PackContent::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets()),
        _ => (0, 0),
    }
}

/// First open-pack card that needs no targets.
fn first_pickable_pack_content(game: &Game) -> Option<usize> {
    game.open_pack
        .as_ref()?
        .contents
        .iter()
        .position(|content| pack_content_targets(content) == (0, 0))
}

/// Cards a play-like step will play, for pre-step score prediction.
fn step_play_cards(step: &Step, live: &Game) -> Option<Vec<Card>> {
    let cards = live.available.cards();
    match step {
        Step::PlayIndices(indices) => Some(
            indices
                .iter()
                .filter_map(|index| cards.get(*index).copied())
                .collect(),
        ),
        Step::PlayFirstFace => first_face_index(live).map(|index| vec![cards[index]]),
        Step::PlayFirstHidden => first_hidden_index(live).map(|index| vec![cards[index]]),
        _ => None,
    }
}

/// A dynamic step's eligibility is checked before it runs. When either side
/// lacks the item the step needs, the row is an explicit SKIP rather than a
/// fake parity claim or an error.
fn step_skip_reason(step: &Step, live: &Game, sim: &Game) -> Option<String> {
    fn missing(live_ready: bool, sim_ready: bool, what: &str) -> Option<String> {
        match (live_ready, sim_ready) {
            (true, true) => None,
            (false, true) => Some(format!("no {what} on the live side")),
            (true, false) => Some(format!("no {what} on the sim side")),
            (false, false) => Some(format!("no {what} on either side")),
        }
    }

    match step {
        Step::BuyFirstAffordablePack => missing(
            first_affordable_pack(live).is_some(),
            first_affordable_pack(sim).is_some(),
            "affordable pack",
        ),
        Step::BuyFirstVoucher => missing(
            first_affordable_voucher(live).is_some(),
            first_affordable_voucher(sim).is_some(),
            "affordable voucher",
        ),
        Step::BuyFirstConsumable => missing(
            first_affordable_consumable(live).is_some(),
            first_affordable_consumable(sim).is_some(),
            "affordable consumable (or a free consumable slot)",
        ),
        Step::BuyFirstPlayingCard => {
            if live.shop.cards.is_empty() && sim.shop.cards.is_empty() {
                return Some(
                    "vanilla shops stock no playing cards without the Magic Trick voucher"
                        .to_string(),
                );
            }
            missing(
                first_affordable_playing_card(live).is_some(),
                first_affordable_playing_card(sim).is_some(),
                "affordable playing card",
            )
        }
        Step::SellFirstJoker => missing(
            first_sellable_joker(live).is_some(),
            first_sellable_joker(sim).is_some(),
            "sellable joker",
        ),
        Step::SellFirstConsumable => missing(
            first_owned_consumable(live).is_some(),
            first_owned_consumable(sim).is_some(),
            "consumable to sell",
        ),
        Step::UseFirstConsumable => missing(
            first_usable_consumable(live).is_some(),
            first_usable_consumable(sim).is_some(),
            "usable consumable with valid hand targets",
        ),
        Step::PickTargetPackCard => {
            if !matches!(live.stage, Stage::PackOpen()) || !matches!(sim.stage, Stage::PackOpen()) {
                return Some("no open pack on both sides".to_string());
            }
            if live.available.cards().is_empty() || sim.available.cards().is_empty() {
                return Some(
                    "open pack has no hand target (the client only exposes a hand in SELECTING_HAND)"
                        .to_string(),
                );
            }
            missing(
                first_target_pack_pick(live).is_some(),
                first_target_pack_pick(sim).is_some(),
                "target-bearing pack card with valid hand targets",
            )
        }
        _ => None,
    }
}

async fn play_and_check(bot: &BalatroBot, live: &mut Game, ids: &[usize]) -> MatrixResult<()> {
    let indices = ids_to_indices(live, ids)?;
    let hand = live.available.cards();
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    let prediction = live.calc_score_pure(&cards).ok_or("illegal exotic play")?;
    let before_score = live.score;
    let before_money = live.available_money();
    let after = bot.play_hand(&indices).await?;

    if !matches!(after.stage, Stage::PostBlind()) {
        let actual_score = after.score - before_score;
        let actual_money = after.available_money() - before_money;
        let score_ok = if prediction.exact && prediction.triggers == 0 {
            score_delta_matches(before_score, prediction.score, actual_score)
        } else {
            score_delta_in_range(
                before_score,
                actual_score,
                prediction.min_score,
                prediction.max_score,
            )
        };
        let money_ok = if prediction.exact && prediction.triggers == 0 {
            prediction.money_delta == actual_money as f64
        } else {
            true
        };
        if !score_ok || !money_ok {
            return Err(format!(
                "play mismatch: score {}..{} expected, got {}; money {:+} expected, got {:+}",
                prediction.min_score,
                prediction.max_score,
                actual_score,
                prediction.money_delta,
                actual_money
            )
            .into());
        }
    }

    *live = after;
    Ok(())
}

async fn execute_step(
    bot: &BalatroBot,
    step: &Step,
    live: &mut Game,
    sim: &mut Game,
    added_ids: &[usize],
) -> MatrixResult<()> {
    match step {
        Step::PlayAdded(offsets) => {
            let ids = resolve_added_ids(added_ids, offsets)?;
            play_and_check(bot, live, &ids).await?;
            sim.apply_live_action(LiveAction::Play(ids))?;
        }
        Step::PlayIndices(indices) => {
            let cards = live.available.cards();
            let ids: Vec<usize> = indices
                .iter()
                .map(|index| {
                    cards
                        .get(*index)
                        .map(|card| card.id)
                        .ok_or_else(|| format!("play index {index} out of range"))
                })
                .collect::<Result<_, _>>()?;
            play_and_check(bot, live, &ids).await?;
            sim.apply_live_action(LiveAction::Play(ids))?;
        }
        Step::PlayForcedPlus(indices) => {
            let cards = live.available.cards();
            let forced = live
                .forced_card_id
                .ok_or("Cerulean Bell has no live forced card")?;
            let forced_index = cards
                .iter()
                .position(|card| card.id == forced)
                .ok_or("forced card is not in the live hand")?;
            let mut indices = indices.clone();
            if !indices.contains(&forced_index) {
                indices.push(forced_index);
            }
            if indices.len() < 2 {
                if let Some(other) = (0..cards.len()).find(|index| !indices.contains(index)) {
                    indices.push(other);
                }
            }
            let ids: Vec<usize> = indices
                .iter()
                .map(|index| {
                    cards
                        .get(*index)
                        .map(|card| card.id)
                        .ok_or_else(|| format!("play index {index} out of range"))
                })
                .collect::<Result<_, _>>()?;
            play_and_check(bot, live, &ids).await?;
            sim.apply_live_action(LiveAction::Play(ids))?;
        }
        Step::PlayFirstFace => {
            let index = first_face_index(live).ok_or("no face card in the live hand")?;
            let card = live.available.cards()[index];
            play_and_check(bot, live, &[card.id]).await?;
            sim.apply_live_action(LiveAction::Play(vec![card.id]))?;
        }
        Step::PlayFirstHidden => {
            let index = first_hidden_index(live).ok_or("no hidden card in the live hand")?;
            let card = live.available.cards()[index];
            play_and_check(bot, live, &[card.id]).await?;
            sim.apply_live_action(LiveAction::Play(vec![card.id]))?;
        }
        Step::DiscardFirstFace => {
            let index = first_face_index(live).ok_or("no face card in the live hand")?;
            let card = live.available.cards()[index];
            *live = bot.discard_hand(&[index]).await?;
            sim.apply_live_action(LiveAction::Discard(vec![card.id]))?;
        }
        Step::SetMoney(money) => {
            *live = bot.set(json!({ "money": money })).await?;
            sim.money = (*money).max(0) as usize;
            sim.debt = (-*money).max(0) as usize;
        }
        Step::MirrorLiveCards => {
            // The client's hook-discard stream is not seed-reproducible, so
            // only the card zones are mirrored. Score, money, discard count,
            // and boss state stay the simulator's own.
            sim.available = live.available.clone();
            sim.deck = live.deck.clone();
            sim.discarded = live.discarded.clone();
        }
        Step::SellJoker(index) => {
            // The client's disable event lands a frame after the sale
            // response; re-read until the boss flag catches up.
            sim.apply_live_action(LiveAction::SellJoker(*index))?;
            bot.sell_joker(*index).await?;
            *live = bot.get_gamestate().await?;
            for _ in 0..5 {
                if live.boss_disabled_by_sale() == sim.boss_disabled_by_sale() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                *live = bot.get_gamestate().await?;
            }
        }
        Step::DiscardAdded(offsets) => {
            let ids = resolve_added_ids(added_ids, offsets)?;
            let indices = ids_to_indices(live, &ids)?;
            *live = bot.discard_hand(&indices).await?;
            sim.apply_live_action(LiveAction::Discard(ids))?;
        }
        Step::DiscardFirst => {
            let Some(live_card) = live.available.cards().first().copied() else {
                return Err("no cards to discard".into());
            };
            let Some(sim_card) = sim.available.cards().first().copied() else {
                return Err("sim has no cards to discard".into());
            };
            let indices = ids_to_indices(live, &[live_card.id])?;
            *live = bot.discard_hand(&indices).await?;
            sim.apply_live_action(LiveAction::Discard(vec![sim_card.id]))?;
        }
        Step::AddSelectorCards { key, count } => {
            let selector = live
                .jokers
                .iter()
                .find(|joker| joker.id() == *key)
                .and_then(|joker| joker.state().selector)
                .ok_or_else(|| format!("{key} has no live selector"))?;
            let keys: Vec<String> = match selector {
                SelectorValue::Suit(suit) => ["A", "K", "Q", "J", "9"]
                    .into_iter()
                    .take(*count)
                    .map(|rank| format!("{}_{rank}", suit_key(suit)))
                    .collect(),
                SelectorValue::Value(value) => ["H", "D", "C", "S"]
                    .into_iter()
                    .take(*count)
                    .map(|suit| format!("{suit}_{}", value_key(value)))
                    .collect(),
                SelectorValue::RankSuit(value, suit) => (0..*count)
                    .map(|_| format!("{}_{}", suit_key(suit), value_key(value)))
                    .collect(),
                SelectorValue::HandRank(_) => {
                    return Err(format!("{key} uses a hand-rank selector").into());
                }
            };
            for key in keys {
                *live = bot
                    .add(json!({ "key": key, "enhancement": "BONUS" }))
                    .await?;
                let mut added =
                    card_from_key(&key).ok_or_else(|| format!("invalid added card key {key}"))?;
                added.enhancement = Some(Enhancement::Bonus);
                let mut cards: Vec<(Card, bool)> = sim
                    .available
                    .cards()
                    .into_iter()
                    .map(|card| (card, false))
                    .collect();
                cards.push((added, false));
                sim.available = Available::from_cards(cards);
            }
        }
        Step::DiscardSelectorCards { key, count } => {
            let selector = live
                .jokers
                .iter()
                .find(|joker| joker.id() == *key)
                .and_then(|joker| joker.state().selector)
                .ok_or_else(|| format!("{key} has no live selector"))?;
            let hand = live.available.cards();
            let matching: Vec<(usize, usize)> = hand
                .iter()
                .enumerate()
                .filter(|(_, card)| selector_matches(live, &selector, card))
                .map(|(index, card)| (index, card.id))
                .take(*count)
                .collect();
            if matching.len() < *count {
                return Err(format!(
                    "{key} found {} matching cards, needed {count}",
                    matching.len()
                )
                .into());
            }
            let indices: Vec<usize> = matching.iter().map(|(index, _)| *index).collect();
            let sim_hand = sim.available.cards();
            let sim_matching: Vec<(usize, usize)> = sim_hand
                .iter()
                .enumerate()
                .filter(|(_, card)| selector_matches(sim, &selector, card))
                .map(|(index, card)| (index, card.id))
                .take(*count)
                .collect();
            if sim_matching.len() < *count {
                return Err(format!(
                    "{key} sim found {} matching cards, needed {count}",
                    sim_matching.len()
                )
                .into());
            }
            let sim_ids: Vec<usize> = sim_matching.iter().map(|(_, id)| *id).collect();
            *live = bot.discard_hand(&indices).await.map_err(|error| {
                format!(
                    "live discard failed: {error}; hand={:?}",
                    hand.iter().map(|card| card.id).collect::<Vec<_>>()
                )
            })?;
            sim.apply_live_action(LiveAction::Discard(sim_ids))
                .map_err(|error| format!("sim discard failed: {error}"))?;
        }
        Step::ClearBlind => {
            let target = live.required_score();
            let Some(first) = live.available.cards().first().copied() else {
                return Err("no cards to clear the blind".into());
            };
            // This is a synthetic fast-forward, not a draw-fidelity test. A
            // second clear in the same row can follow different shuffles, so
            // mirror the live pre-play card zones before replaying the play.
            let live_hand = live.available.clone();
            let live_deck = live.deck.clone();
            let live_discarded = live.discarded.clone();
            *live = bot
                .set(json!({
                    "money": 0,
                    "chips": (target - 1.0).max(0.0),
                    "hands": 4,
                    "discards": 4,
                }))
                .await?;
            *live = bot.play_hand(&[0]).await?;
            sim.available = live_hand;
            sim.deck = live_deck;
            sim.discarded = live_discarded;
            sim.money = 0;
            sim.debt = 0;
            sim.score = (target - 1.0).max(0.0);
            sim.plays = 4;
            sim.discards_remaining = 4;
            sim.apply_live_action(LiveAction::Play(vec![first.id]))?;
        }
        Step::CashOut => {
            *live = bot.cash_out().await?;
            sim.apply_live_action(LiveAction::CashOut)?;
        }
        Step::NextRound => {
            *live = bot.next_round().await?;
            sim.apply_live_action(LiveAction::NextRound)?;
        }
        Step::SelectBlind => {
            *live = bot.select_blind().await?;
            sim.apply_live_action(LiveAction::SelectNextBlind)?;
        }
        Step::Micro => {
            let config = Config::load()
                .map(|config| config.micro)
                .unwrap_or_default();
            let plan = Micro::with_config(config).decide(live);
            println!(
                "      plan: play={} fallback={:?} hand_order={:?} order={:?} p={:?} cash={:?}",
                plan.play_count,
                plan.fallback_play,
                plan.hand_order,
                plan.joker_order,
                plan.p_clear,
                plan.expected_cash
            );

            if let Some(order) = &plan.joker_order {
                *live = bot
                    .rearrange_jokers(order)
                    .await
                    .map_err(|error| format!("rearrange jokers {order:?}: {error}"))?;
                // The client may mint new ids on rearrange; mirror the result.
                sim.jokers = live.jokers.clone();
                sim.register_jokers();
            }

            let mut hand_order_applied = false;
            if let Some(order) = &plan.hand_order {
                *live = bot
                    .rearrange_hand(order)
                    .await
                    .map_err(|error| format!("rearrange hand {order:?}: {error}"))?;
                // Mirror the live hand; the client may mint new card ids.
                sim.available = Available::from_cards(
                    live.available
                        .cards()
                        .into_iter()
                        .map(|card| (card, false))
                        .collect(),
                );
                hand_order_applied = true;
            }

            match &plan.action {
                MicroAction::Play => {
                    let indices: Vec<usize> = if hand_order_applied {
                        (0..plan.play_count).collect()
                    } else {
                        plan.fallback_play.clone()
                    };
                    let cards = live.available.cards();
                    let ids: Vec<usize> = indices
                        .iter()
                        .map(|index| {
                            cards
                                .get(*index)
                                .map(|card| card.id)
                                .ok_or_else(|| format!("planner play index {index} out of range"))
                        })
                        .collect::<Result<_, _>>()?;

                    println!(
                        "      sim kings={} sim hand={:?} predicted={:?}",
                        sim.available
                            .cards()
                            .iter()
                            .filter(|card| card.value == Value::King)
                            .count(),
                        sim.available
                            .cards()
                            .iter()
                            .map(card_display)
                            .collect::<Vec<_>>(),
                        plan.predicted
                            .as_ref()
                            .map(|prediction| (prediction.score, prediction.min_score))
                    );
                    let before_score = live.score;
                    let before_money = live.money as i64;
                    *live = bot
                        .play_hand(&indices)
                        .await
                        .map_err(|error| format!("live play {indices:?}: {error}"))?;
                    sim.apply_live_action(LiveAction::Play(ids.clone()))
                        .map_err(|error| format!("sim play {ids:?}: {error}"))?;

                    if !matches!(live.stage, Stage::PostBlind())
                        && let Some(prediction) = &plan.predicted
                    {
                        let actual_score = live.score - before_score;
                        let actual_money = live.money as i64 - before_money;
                        let score_ok = if prediction.exact && prediction.triggers == 0 {
                            score_delta_matches(before_score, prediction.score, actual_score)
                        } else {
                            score_delta_in_range(
                                before_score,
                                actual_score,
                                prediction.min_score,
                                prediction.max_score,
                            )
                        };
                        let money_ok = (!prediction.exact || prediction.triggers != 0)
                            || (prediction.money_delta - actual_money as f64).abs() < 1e-6;
                        if !score_ok || !money_ok {
                            return Err(format!(
                                "planner mismatch: predicted {:.2} ({}..{}) / {:+.2}$, actual {actual_score} / {actual_money:+}$",
                                prediction.score,
                                prediction.min_score,
                                prediction.max_score,
                                prediction.money_delta
                            )
                            .into());
                        }
                    }
                }
                MicroAction::Discard(indices) => {
                    let cards = live.available.cards();
                    let ids: Vec<usize> = indices.iter().map(|index| cards[*index].id).collect();
                    *live = bot
                        .discard_hand(indices)
                        .await
                        .map_err(|error| format!("live discard {indices:?}: {error}"))?;
                    sim.apply_live_action(LiveAction::Discard(ids.clone()))
                        .map_err(|error| format!("sim discard {ids:?}: {error}"))?;
                }
            }
        }
        Step::Macro(action) => {
            // Validate against the simulator first so a bad plan cannot
            // partially mutate the live client.
            action.execute_sim(sim)?;
            let after = action.execute_live(bot, live).await?;
            *live = after;
        }
        Step::ShopPolicy => {
            // Each side shops its own shelf: the RNG is not seed-identical, so
            // matching indices would buy different items. The policy itself is
            // the same, and the post-shop economy is compared as a
            // distributional field by `run_macro`.
            for _ in 0..64 {
                let sim_next = shop_action(sim);
                let live_next = shop_action(live);
                if sim_next.is_none() && live_next.is_none() {
                    break;
                }
                if let Some(action) = sim_next {
                    action.execute_sim(sim)?;
                }
                if let Some(action) = live_next {
                    let after = action.execute_live(bot, live).await?;
                    *live = after;
                }
            }
            if matches!(sim.stage, Stage::Shop()) {
                MacroAction::LeaveShop.execute_sim(sim)?;
            }
            if matches!(live.stage, Stage::Shop()) {
                let after = MacroAction::LeaveShop.execute_live(bot, live).await?;
                *live = after;
            }
        }
        Step::BuyFirstAffordablePack => {
            let sim_index =
                first_affordable_pack(sim).ok_or("no affordable pack on the sim shelf")?;
            let live_index =
                first_affordable_pack(live).ok_or("no affordable pack on the live shelf")?;
            MacroAction::BuyPack(sim_index).execute_sim(sim)?;
            let after = MacroAction::BuyPack(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::BuyFirstVoucher => {
            let sim_index =
                first_affordable_voucher(sim).ok_or("no affordable voucher on the sim shelf")?;
            let live_index =
                first_affordable_voucher(live).ok_or("no affordable voucher on the live shelf")?;
            MacroAction::BuyVoucher(sim_index).execute_sim(sim)?;
            let after = MacroAction::BuyVoucher(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::BuyFirstConsumable => {
            let sim_index = first_affordable_consumable(sim)
                .ok_or("no affordable consumable on the sim shelf")?;
            let live_index = first_affordable_consumable(live)
                .ok_or("no affordable consumable on the live shelf")?;
            MacroAction::BuyConsumable(sim_index).execute_sim(sim)?;
            let after = MacroAction::BuyConsumable(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::BuyFirstPlayingCard => {
            let sim_index = first_affordable_playing_card(sim)
                .ok_or("no affordable playing card on the sim shelf")?;
            let live_index = first_affordable_playing_card(live)
                .ok_or("no affordable playing card on the live shelf")?;
            MacroAction::BuyPlayingCard(sim_index).execute_sim(sim)?;
            let after = MacroAction::BuyPlayingCard(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::SellFirstJoker => {
            let sim_index = first_sellable_joker(sim).ok_or("no sellable joker on the sim side")?;
            let live_index =
                first_sellable_joker(live).ok_or("no sellable joker on the live side")?;
            MacroAction::SellJoker(sim_index).execute_sim(sim)?;
            let after = MacroAction::SellJoker(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::SellFirstConsumable => {
            let sim_index =
                first_owned_consumable(sim).ok_or("no consumable to sell on the sim side")?;
            let live_index =
                first_owned_consumable(live).ok_or("no consumable to sell on the live side")?;
            MacroAction::SellConsumable(sim_index).execute_sim(sim)?;
            let after = MacroAction::SellConsumable(live_index)
                .execute_live(bot, live)
                .await?;
            *live = after;
        }
        Step::UseFirstConsumable => {
            let (sim_index, sim_targets) =
                first_usable_consumable(sim).ok_or("no usable consumable on the sim side")?;
            let (live_index, live_targets) =
                first_usable_consumable(live).ok_or("no usable consumable on the live side")?;
            MacroAction::UseConsumable {
                index: sim_index,
                targets: sim_targets,
            }
            .execute_sim(sim)?;
            let after = MacroAction::UseConsumable {
                index: live_index,
                targets: live_targets,
            }
            .execute_live(bot, live)
            .await?;
            *live = after;
        }
        Step::PickTargetPackCard => {
            let (sim_index, sim_targets) =
                first_target_pack_pick(sim).ok_or("no target-bearing pack card on the sim side")?;
            let (live_index, live_targets) = first_target_pack_pick(live)
                .ok_or("no target-bearing pack card on the live side")?;
            MacroAction::PickPackCard {
                index: sim_index,
                targets: sim_targets,
            }
            .execute_sim(sim)?;
            let after = MacroAction::PickPackCard {
                index: live_index,
                targets: live_targets,
            }
            .execute_live(bot, live)
            .await?;
            *live = after;
            if matches!(sim.stage, Stage::PackOpen()) {
                MacroAction::SkipPack.execute_sim(sim)?;
            }
            if matches!(live.stage, Stage::PackOpen()) {
                let after = MacroAction::SkipPack.execute_live(bot, live).await?;
                *live = after;
            }
        }
        Step::AddJoker(key) => {
            let joker = Jokers::from_id(key).ok_or_else(|| format!("unknown joker {key}"))?;
            *live = bot.add(json!({ "key": key })).await?;
            sim.jokers.push(joker);
            sim.register_jokers();
        }
        Step::AddConsumable(key) => {
            let consumable =
                Consumable::from_id(key).ok_or_else(|| format!("unknown consumable {key}"))?;
            *live = bot.add(json!({ "key": key })).await?;
            sim.consumables.push(consumable);
        }
        Step::PickFirstPack => {
            // Prefer a card that needs no targets so the pick has a
            // deterministic effect. Fall back to skipping the pack, and skip
            // any remaining pick on a Mega pack so both sides return to Shop.
            match first_pickable_pack_content(sim) {
                Some(index) => MacroAction::PickPackCard {
                    index,
                    targets: Vec::new(),
                }
                .execute_sim(sim)?,
                None => MacroAction::SkipPack.execute_sim(sim)?,
            }
            if matches!(sim.stage, Stage::PackOpen()) {
                MacroAction::SkipPack.execute_sim(sim)?;
            }

            match first_pickable_pack_content(live) {
                Some(index) => {
                    let after = MacroAction::PickPackCard {
                        index,
                        targets: Vec::new(),
                    }
                    .execute_live(bot, live)
                    .await?;
                    *live = after;
                }
                None => {
                    let after = MacroAction::SkipPack.execute_live(bot, live).await?;
                    *live = after;
                }
            }
            if matches!(live.stage, Stage::PackOpen()) {
                let after = MacroAction::SkipPack.execute_live(bot, live).await?;
                *live = after;
            }
        }
        Step::SkipPack => {
            MacroAction::SkipPack.execute_sim(sim)?;
            let after = MacroAction::SkipPack.execute_live(bot, live).await?;
            *live = after;
        }
        Step::Wait(ms) => {
            sleep(Duration::from_millis(*ms)).await;
        }
        Step::Refresh => {
            *live = bot.get_gamestate().await?;
        }
    }
    Ok(())
}

async fn run_exotic(
    bot: &BalatroBot,
    scenario: &Scenario,
    mut live: Game,
    added_ids: Vec<usize>,
) -> MatrixResult<Row> {
    let before_money = live.money as i64;
    let before_score = live.score;
    let mut sim = live.clone();

    for (index, step) in scenario.steps.iter().enumerate() {
        if let Err(error) = execute_step(bot, step, &mut live, &mut sim, &added_ids).await {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!("ERROR: step {}: {error}", index + 1),
                prediction: None,
                actual_score: 0.0,
                actual_money: 0,
                detail: String::new(),
                ..Row::default()
            });
        }
    }

    let failures = diff_state(&live, &sim, scenario.diff);

    let detail = if failures.is_empty() {
        format!("state matches ({:?})", scenario.diff)
    } else {
        failures.join("; ")
    };

    Ok(Row {
        name: scenario.name.clone(),
        status: if failures.is_empty() {
            "OK".to_string()
        } else {
            "FAIL".to_string()
        },
        prediction: None,
        actual_score: live.score - before_score,
        actual_money: live.money as i64 - before_money,
        detail,
        ..Row::default()
    })
}

/// Dynamic steps that need a shop roll may be prepared with rerolls. Both
/// sides reroll in lockstep, so the price, spend, and free-reroll counters
/// stay comparable; the caller's skip check then decides whether the step can
/// actually run. Only `BuyFirstConsumable` uses this: vanilla shops can sell
/// zero consumables on a given shelf, while the sim's roll is independent.
async fn prepare_step(
    bot: &BalatroBot,
    step: &Step,
    live: &mut Game,
    sim: &mut Game,
) -> MatrixResult<()> {
    const MAX_REROLLS: usize = 5;
    if !matches!(step, Step::BuyFirstConsumable) {
        return Ok(());
    }
    if !has_free_consumable_slot(live) || !has_free_consumable_slot(sim) {
        return Ok(());
    }
    for _ in 0..MAX_REROLLS {
        if first_affordable_consumable(live).is_some() && first_affordable_consumable(sim).is_some()
        {
            return Ok(());
        }
        if !can_reroll(live) || !can_reroll(sim) {
            return Ok(());
        }
        MacroAction::Reroll.execute_sim(sim)?;
        *live = MacroAction::Reroll.execute_live(bot, live).await?;
    }
    Ok(())
}

/// Differential run-level (macro) execution.
///
/// Both sides start from the same imported state, then every step is applied
/// through the same `MacroAction` (or the same minimal policy). Live and sim
/// shops are not seed-identical, so shelves are compared as distributional
/// data; blind progression, economy, and tag state must still match exactly
/// at each step boundary.
async fn run_macro(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    bot.load(scenario.base_save).await?;
    let mut live = bot.get_gamestate().await?;
    let mut sim = live.clone();
    let before_money = live.available_money();

    let mut first_det: Option<(usize, String, Vec<String>)> = None;
    let mut first_dist: Option<(usize, String, Vec<String>)> = None;
    // Fields stay deterministic until a step touches shop/pack RNG. Once a
    // field has diverged distributionally, later step deltas on that field are
    // no longer comparable, so the mask is cumulative.
    let mut checked = MacroFlags::ALL;

    for (index, step) in scenario.steps.iter().enumerate() {
        // A dynamic step may need a few shop rerolls before it can find an
        // eligible item. Both sides reroll the same number of times.
        prepare_step(bot, step, &mut live, &mut sim).await?;
        // A dynamic step that cannot find an eligible item on both sides is
        // an explicit SKIP, never a fake parity claim or an error.
        if let Some(reason) = step_skip_reason(step, &live, &sim) {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!("SKIP: {reason}"),
                prediction: None,
                actual_score: 0.0,
                actual_money: live.available_money() - before_money,
                detail: format!("step {}: {reason}", index + 1),
                ..Row::default()
            });
        }

        let flags = MacroFlags::for_step(step);
        checked.ante &= flags.ante;
        checked.money &= flags.money;
        checked.inventory &= flags.inventory;
        checked.shop &= flags.shop;
        checked.open_pack &= flags.open_pack;
        checked.reroll_cost &= flags.reroll_cost;
        if let Err(error) = execute_step(bot, step, &mut live, &mut sim, &[]).await {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!("ERROR: step {}: {error}", index + 1),
                prediction: None,
                actual_score: 0.0,
                actual_money: live.available_money() - before_money,
                detail: String::new(),
                ..Row::default()
            });
        }

        let (det, dist) = macro_diff(&live, &sim, checked);
        if first_det.is_none() && !det.is_empty() {
            first_det = Some((index + 1, first_field(&det[0]).to_string(), det.clone()));
        }
        if first_dist.is_none() && !dist.is_empty() {
            first_dist = Some((index + 1, first_field(&dist[0]).to_string(), dist.clone()));
        }
        if first_det.is_some() {
            // Later steps would address a state the two sides no longer share.
            break;
        }
    }

    let (status, detail) = if let Some((index, field, messages)) = &first_det {
        (
            "FAIL".to_string(),
            format!(
                "step {index}: first divergence: {field}; {}",
                summarize_messages(messages)
            ),
        )
    } else if let Some((index, field, messages)) = &first_dist {
        (
            "OK(range)".to_string(),
            format!(
                "deterministic fields match; step {index}: first divergence: {field} (distributional); {}",
                summarize_messages(messages)
            ),
        )
    } else {
        (
            "OK".to_string(),
            format!("state matches ({:?})", scenario.diff),
        )
    };

    Ok(Row {
        name: scenario.name.clone(),
        status,
        prediction: None,
        actual_score: 0.0,
        actual_money: live.available_money() - before_money,
        detail,
        ..Row::default()
    })
}
