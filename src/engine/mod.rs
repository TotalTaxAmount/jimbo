use std::fs::OpenOptions;
use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use balatro_rs::{
    card::{Card, card_display},
    game::Game,
    hand::SelectHand,
    stage::Stage,
};
use log::{debug, info, warn};
use tokio::time::sleep;

use crate::{
    balatrobot::BalatroBot,
    config::Config,
    engine::micro::{Action, BlindIntent, Micro, Plan, belief::BeliefHand},
};

use crate::engine::live::ExecuteLive;

pub mod fixture;
pub mod live;
pub mod macros;
pub mod micro;
pub mod run;

pub use macros::{Macro, MacroAction};

/// Compare a predicted hand score with the score delta the game reported.
///
/// Endless-mode totals outgrow the per-hand resolution of `f64`: adding 175
/// to 4e87 leaves the total unchanged, so the observed delta is 0 and a
/// plain delta comparison would call a correct prediction a mismatch. The
/// game itself only sees the resulting total, so compare that.
pub fn score_delta_matches(before: f64, predicted: f64, actual_delta: f64) -> bool {
    if (predicted - actual_delta).abs() < 1e-6 {
        return true;
    }
    before + predicted == before + actual_delta
}

/// Range form of [`score_delta_matches`] for probabilistic predictions.
pub fn score_delta_in_range(before: f64, actual_delta: f64, min: f64, max: f64) -> bool {
    let actual_after = before + actual_delta;
    actual_after >= before + min && actual_after <= before + max
}

/// Best-effort scoring trace for the play the macro plan intended. Only used
/// when a shadow mismatch is already being logged; it never affects the run.
fn predicted_trace(before: &Game, plan: &Plan) -> Vec<String> {
    if plan.play_count == 0 {
        return Vec::new();
    }
    let hand = before.available.cards();
    let positions = plan.hand_order.as_ref().unwrap_or(&plan.fallback_play);
    let cards: Vec<Card> = positions
        .iter()
        .take(plan.play_count)
        .filter_map(|&position| hand.get(position).copied())
        .collect();
    let Ok(made) = SelectHand::new(cards).best_hand_with_rules(before.hand_rules()) else {
        return Vec::new();
    };
    let mut game = before.clone();
    let (_, trace) = game.calc_score_traced(made);
    trace.0.into_iter().map(|step| step.describe()).collect()
}

pub struct Engine {
    micro: Micro,
    macros: Macro,
    bot: Arc<BalatroBot>,
}

type EngineResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

impl Engine {
    pub fn new(bot: Arc<BalatroBot>) -> Self {
        let config = Config::load().expect("load jimbo.yaml");
        info!("micro config: {:?}", config.micro);
        Self {
            micro: Micro::with_config(config.micro),
            macros: Macro::default(),
            bot,
        }
    }

    /// Advance the game by exactly one meaningful step.
    pub async fn step(&self) -> EngineResult {
        let game = self.bot.get_gamestate().await?;

        match game.stage {
            Stage::Blind(_) => {
                if let Some(action) = self.macros.blind_action(&game)
                    && !matches!(action, MacroAction::ContinueBlind)
                {
                    let after = action.execute_live(self.bot.as_ref(), &game).await?;
                    info!("macro blind action {action:?}: money {}", after.money);
                    return Ok(());
                }
                let intent = self.macros.blind_intent(&game);
                self.play_micro(&game, intent).await
            }
            Stage::End(end) => {
                info!("run over: {end:?}");
                Ok(())
            }
            _ => {
                let Some(action) = self.macros.run_action(&game) else {
                    warn!("no macro step for stage {:?}", game.stage);
                    return Ok(());
                };
                let after = action.execute_live(self.bot.as_ref(), &game).await?;
                match &action {
                    MacroAction::SelectBlind(blind) => info!(
                        "selected {:?}: target {} (ante {:?}, round {})",
                        blind,
                        after.required_score(),
                        after.ante_current,
                        after.round
                    ),
                    MacroAction::CashOut => info!("cashed out: money {}", after.money),
                    MacroAction::BuyJoker(index) => {
                        info!("bought joker offer {index}: money {}", after.money)
                    }
                    MacroAction::LeaveShop => info!("left shop: money {}", after.money),
                    MacroAction::SkipPack => info!("skipped pack: stage {:?}", after.stage),
                    other => info!("macro action {other:?}: money {}", after.money),
                }
                Ok(())
            }
        }
    }

    async fn play_micro(&self, game: &Game, intent: Option<BlindIntent>) -> EngineResult {
        if intent.is_some() {
            info!("macro blind intent: {intent:?}");
        }
        // Hidden-hand planning must not peek at the true hidden identities.
        // Observe the client's rank/suit sort patterns, restore the hand, and
        // plan over belief worlds. A failed observation falls back to the
        // masked placeholder path — never to `Micro::decide`, whose automatic
        // simulation belief reads the true hand and is bench/matrix-only.
        //
        // This runs once per decision from that decision's gamestate, so a
        // card played/discarded or revealed since the previous decision is
        // already part of the observation. There is deliberately no second
        // sort or reveal path in the engine.
        let hand_hidden = game
            .available
            .cards()
            .iter()
            .any(|card| game.is_card_hidden(card.id));
        let mut fallback_game: Option<Game> = None;
        let observation = if hand_hidden {
            match live::observe_sort_patterns_from(self.bot.as_ref(), game).await {
                Ok(observation) => Some(observation),
                Err(error) => {
                    warn!(
                        "hidden-hand sort observation failed: {error}; falling back to masked planning"
                    );
                    // The live hand may be left in the last sorted order after
                    // a failed observation. Re-read so plan indices still
                    // refer to the client's current order.
                    match self.bot.get_gamestate().await {
                        Ok(current) => fallback_game = Some(current),
                        Err(error) => {
                            warn!("could not re-read gamestate after sort failure: {error}")
                        }
                    }
                    None
                }
            }
        } else {
            None
        };

        let plan = match &observation {
            Some(observation) => {
                let belief = BeliefHand::from_game(
                    &observation.restored,
                    Some(observation.rank.clone()),
                    Some(observation.suit.clone()),
                );
                match intent {
                    Some(intent) => self.micro.decide_with_intent_and_belief(
                        &observation.restored,
                        Some(belief),
                        intent,
                    ),
                    None => self
                        .micro
                        .decide_with_belief(&observation.restored, Some(belief)),
                }
            }
            None if hand_hidden => {
                let current = fallback_game.as_ref().unwrap_or(game);
                match intent {
                    Some(intent) => self
                        .micro
                        .decide_with_intent_and_belief(current, None, intent),
                    None => self.micro.decide_with_belief(current, None),
                }
            }
            None => match intent {
                Some(intent) => self.micro.decide_with_intent_and_belief(game, None, intent),
                None => self.micro.decide(game),
            },
        };
        // Sort observation rearranges the hand and restores it. Use the
        // restored (or re-read) state for validation, raw capture, and the
        // action so plan indices refer to the order the client actually has.
        let game = observation
            .as_ref()
            .map(|observation| &observation.restored)
            .or(fallback_game.as_ref())
            .unwrap_or(game);
        debug!(
            "plan: joker_order={:?} hand_order={:?} fallback={:?} play_count={} p_clear={:?} predicted={:?}",
            plan.joker_order,
            plan.hand_order,
            plan.fallback_play,
            plan.play_count,
            plan.p_clear,
            plan.predicted.as_ref().map(|prediction| prediction.score)
        );

        let raw_before = if matches!(&plan.action, Action::Play) {
            self.bot.get_raw_gamestate().await.ok()
        } else {
            None
        };

        if let Some(order) = &plan.joker_order {
            match self.bot.rearrange_jokers(order).await {
                Ok(_) => info!("reordered jokers: {order:?}"),
                Err(error) => warn!("joker rearrange failed: {error}"),
            }
        }

        let result = match &plan.action {
            Action::Play => {
                let mut indices = plan.fallback_play.clone();
                if let Some(order) = &plan.hand_order {
                    match self.bot.rearrange_hand(order).await {
                        Ok(_) => indices = (0..plan.play_count).collect(),
                        Err(error) => {
                            warn!("hand rearrange failed: {error}; playing original order")
                        }
                    }
                }

                info!(
                    "playing {:?} (predicted {:.1} chips, {:+.2} money, p_clear {:.2}, cash {:.1})",
                    indices,
                    plan.predicted.as_ref().map(|p| p.score).unwrap_or(0.0),
                    plan.predicted
                        .as_ref()
                        .map(|p| p.money_delta)
                        .unwrap_or(0.0),
                    plan.p_clear.unwrap_or(0.0),
                    plan.expected_cash.unwrap_or(0.0)
                );
                let after = self.bot.play_hand(&indices).await;
                if let Ok(after) = &after {
                    self.validate_play(game, &plan, after, raw_before.as_ref());
                }
                after
            }
            Action::Discard(indices) => {
                info!(
                    "discarding {:?} (p_clear {:.2}, expected cash {:.1})",
                    indices,
                    plan.p_clear.unwrap_or(0.0),
                    plan.expected_cash.unwrap_or(0.0)
                );
                self.bot.discard_hand(indices).await
            }
        };

        match result {
            Ok(game) => {
                info!(
                    "action accepted: score {}/{} hands {} discards {} money {}",
                    game.score,
                    game.required_score(),
                    game.plays,
                    game.discards_remaining,
                    game.money
                );
                Ok(())
            }
            Err(error) => {
                warn!("action failed: {error}");
                Err(error)
            }
        }
    }

    /// Compare the predicted result with the live result and append any
    /// divergence to `target/fidelity_mismatches.jsonl`.
    fn validate_play(
        &self,
        before: &Game,
        plan: &Plan,
        after: &Game,
        raw_before: Option<&serde_json::Value>,
    ) {
        // Only validate a play that stayed in the same blind. A cleared
        // blind moves through ROUND_EVAL/SHOP (or straight to the next
        // blind if the user advanced manually), where the score is reset and
        // the state is not the play result.
        if !matches!(after.stage, Stage::Blind(_))
            || after.blind != before.blind
            || after.round != before.round
            || after.ante_current != before.ante_current
        {
            return;
        }
        let Some(prediction) = &plan.predicted else {
            return;
        };

        let actual_score = after.score - before.score;
        let actual_money = after.money as i64 - before.money as i64;

        let score_ok = if prediction.exact && prediction.triggers == 0 {
            score_delta_matches(before.score, prediction.score, actual_score)
        } else {
            score_delta_in_range(
                before.score,
                actual_score,
                prediction.min_score,
                prediction.max_score,
            )
        };
        let money_ok = if prediction.exact && prediction.triggers == 0 {
            (prediction.money_delta - actual_money as f64).abs() < 1e-6
        } else {
            true
        };

        if score_ok && money_ok {
            return;
        }

        let jokers: Vec<String> = before
            .jokers
            .iter()
            .map(|joker| {
                format!(
                    "{}#{} edition={:?} stickers={:?} {:?}",
                    joker.id(),
                    joker.instance_id(),
                    joker.edition(),
                    joker.stickers(),
                    joker.state()
                )
            })
            .collect();
        let predicted_trace = predicted_trace(before, plan);
        warn!(
            "shadow mismatch: predicted {:.2} ({}..{}) / {:+.2}$, actual {actual_score} / {actual_money:+}$; blind={:?}; boss={:?}; target={}; score={}; ante={:?}; round={}; jokers={jokers:?}; order={:?}; fallback={:?}; hand_order={:?}",
            prediction.score,
            prediction.min_score,
            prediction.max_score,
            prediction.money_delta,
            before.blind,
            before.current_boss,
            before.required_score(),
            before.score,
            before.ante_current,
            before.round,
            plan.joker_order,
            plan.fallback_play,
            plan.hand_order
        );

        let entry = serde_json::json!({
            "predicted_score": prediction.score,
            "predicted_min": prediction.min_score,
            "predicted_max": prediction.max_score,
            "predicted_money": prediction.money_delta,
            "predicted_trace": predicted_trace,
            "actual_score": actual_score,
            "actual_money": actual_money,
            "triggers": prediction.triggers,
            "stage": format!("{:?}", after.stage),
            "blind": format!("{:?}", before.blind),
            "boss": format!("{:?}", before.current_boss),
            "target": before.required_score(),
            "score_before": before.score,
            "ante": format!("{:?}", before.ante_current),
            "round": before.round,
            "jokers": before.jokers.iter().map(|joker| serde_json::json!({
                "key": joker.id(),
                "instance_id": joker.instance_id(),
                "edition": format!("{:?}", joker.edition()),
                "state": format!("{:?}", joker.state()),
            })).collect::<Vec<_>>(),
            // The exact state the plan indices refer to. `raw_before` is
            // fetched after planning and may not match it.
            "before": serde_json::to_value(before).ok(),
            "hand_before": before.available.cards().iter().map(|card| serde_json::json!({
                "id": card.id,
                "card": card_display(card),
                "enhancement": format!("{:?}", card.enhancement),
                "seal": format!("{:?}", card.seal),
                "edition": format!("{:?}", card.edition),
            })).collect::<Vec<_>>(),
            "plan": {
                "joker_order": plan.joker_order,
                "hand_order": plan.hand_order,
                "fallback": plan.fallback_play,
                "play_count": plan.play_count,
                "predicted": prediction.score,
                "predicted_min": prediction.min_score,
                "predicted_max": prediction.max_score,
                "predicted_money": prediction.money_delta,
                "triggers": prediction.triggers,
            },
            "raw_before": raw_before,
            "hole": format!("{:?}", after.available.cards().iter().map(Card::to_owned).collect::<Vec<_>>()),
        });
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open("target/fidelity_mismatches.jsonl")
        {
            let _ = writeln!(file, "{entry}");
        }
        if let Ok(mut latest) = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open("target/fidelity_mismatch_latest.json")
            && let Ok(pretty) = serde_json::to_string_pretty(&entry)
        {
            let _ = writeln!(latest, "{pretty}");
        }
    }

    /// Play the current blind through cash-out and stop when the shop is
    /// reached. If already in the shop, returns immediately.
    pub async fn run_blind(&self) -> EngineResult {
        self.run_until_shop(200, "auto blind").await
    }

    /// Drive the game for up to `max_steps` macro/micro steps. This walks
    /// through the shop and into following blinds; use `run_blind` to stop at
    /// the shop.
    pub async fn auto(&self, max_steps: usize) -> EngineResult {
        for step in 0..max_steps {
            let game = self.bot.get_gamestate().await?;
            if game.is_over() {
                info!("game over after {step} steps");
                break;
            }
            self.step().await?;
            sleep(Duration::from_millis(50)).await;
        }
        Ok(())
    }

    async fn run_until_shop(&self, max_steps: usize, label: &str) -> EngineResult {
        let mut state = self.bot.get_gamestate().await?;
        if matches!(state.stage, Stage::Shop()) {
            info!("{label}: already in shop; waiting");
            return Ok(());
        }
        if matches!(state.stage, Stage::End(_)) {
            info!("{label}: run over");
            return Ok(());
        }
        if matches!(state.stage, Stage::PreBlind()) {
            self.step().await?;
            state = self.bot.get_gamestate().await?;
        }
        let blind = state.blind;
        let round = state.round;
        let ante = state.ante_current;

        for step in 0..max_steps {
            let game = self.bot.get_gamestate().await?;
            match game.stage {
                Stage::Shop() => {
                    info!("{label}: reached shop after {step} steps; waiting");
                    return Ok(());
                }
                Stage::End(end) => {
                    info!("{label}: run over: {end:?}");
                    return Ok(());
                }
                Stage::PostBlind() => {
                    // Cash out, then return regardless of whether the client
                    // already advanced to the next blind or shop.
                    self.step().await?;
                    info!("{label}: cashed out; waiting");
                    return Ok(());
                }
                Stage::Blind(_) => {}
                Stage::PreBlind() => {
                    info!("{label}: blind selection changed; stopping");
                    return Ok(());
                }
                other => {
                    warn!("{label}: stopping at unsupported stage {other:?}");
                    return Ok(());
                }
            }
            if let Some(blind) = blind
                && (game.blind != Some(blind) || game.round != round || game.ante_current != ante)
            {
                info!("{label}: blind changed before cash-out; stopping");
                return Ok(());
            }
            self.step().await?;
            sleep(Duration::from_millis(50)).await;
        }
        warn!("{label}: step limit reached without reaching the shop");
        Ok(())
    }
}

#[cfg(test)]
mod tests;
