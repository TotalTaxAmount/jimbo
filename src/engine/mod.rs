use std::fs::OpenOptions;
use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use balatro_rs::{card::Card, game::Game, stage::Stage};
use log::{debug, info, warn};
use tokio::time::sleep;

use crate::{
    balatrobot::BalatroBot,
    config::Config,
    engine::micro::{Action, Micro, Plan},
};

pub mod micro;

pub struct Engine {
    micro: Micro, // Macro later
    bot: Arc<BalatroBot>,
}

type EngineResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

impl Engine {
    pub fn new(bot: Arc<BalatroBot>) -> Self {
        let config = Config::load().expect("load jimbo.yaml");
        info!("micro config: {:?}", config.micro);
        Self {
            micro: Micro::with_config(config.micro),
            bot,
        }
    }

    /// Advance the game by exactly one meaningful step.
    pub async fn step(&self) -> EngineResult {
        let game = self.bot.get_gamestate().await?;

        match game.stage {
            Stage::PreBlind() => {
                let game = self.bot.select_blind().await?;
                info!(
                    "selected blind: target {} (ante {:?}, round {})",
                    game.required_score(),
                    game.ante_current,
                    game.round
                );
                Ok(())
            }
            Stage::Blind(_) => self.play_micro(&game).await,
            Stage::PostBlind() => {
                let game = self.bot.cash_out().await?;
                info!("cashed out: money {}", game.money);
                Ok(())
            }
            Stage::Shop() => {
                self.bot.next_round().await?;
                info!("left shop");
                Ok(())
            }
            Stage::End(end) => {
                info!("run over: {end:?}");
                Ok(())
            }
            other => {
                warn!("no micro step for stage {other:?}");
                Ok(())
            }
        }
    }

    async fn play_micro(&self, game: &Game) -> EngineResult {
        let plan = self.micro.decide(game);
        debug!(
            "plan: joker_order={:?} hand_order={:?} fallback={:?} play_count={} p_clear={:?} predicted={:?}",
            plan.joker_order,
            plan.hand_order,
            plan.fallback_play,
            plan.play_count,
            plan.p_clear,
            plan.predicted.as_ref().map(|prediction| prediction.score)
        );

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
                    self.validate_play(game, &plan, after);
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
    fn validate_play(&self, before: &Game, plan: &Plan, after: &Game) {
        if matches!(after.stage, Stage::PostBlind()) {
            // The client resets the round score when the blind is cleared.
            return;
        }
        let Some(prediction) = &plan.predicted else {
            return;
        };

        let actual_score = after.score as i64 - before.score as i64;
        let actual_money = after.money as i64 - before.money as i64;

        let score_ok = if prediction.triggers == 0 {
            (prediction.score - actual_score as f64).abs() < 1e-6
        } else {
            actual_score as f64 >= prediction.min_score as f64
                && actual_score as f64 <= prediction.max_score as f64
        };
        let money_ok = if prediction.triggers == 0 {
            (prediction.money_delta - actual_money as f64).abs() < 1e-6
        } else {
            true
        };

        if score_ok && money_ok {
            return;
        }

        warn!(
            "shadow mismatch: predicted {:.2} ({}..{}) / {:+.2}$, actual {actual_score} / {actual_money:+}$",
            prediction.score, prediction.min_score, prediction.max_score, prediction.money_delta
        );

        let entry = serde_json::json!({
            "predicted_score": prediction.score,
            "predicted_min": prediction.min_score,
            "predicted_max": prediction.max_score,
            "predicted_money": prediction.money_delta,
            "actual_score": actual_score,
            "actual_money": actual_money,
            "triggers": prediction.triggers,
            "stage": format!("{:?}", after.stage),
            "hole": format!("{:?}", after.available.cards().iter().map(Card::to_owned).collect::<Vec<_>>()),
        });
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open("target/fidelity_mismatches.jsonl")
        {
            let _ = writeln!(file, "{entry}");
        }
    }

    /// Drive the game for up to `max_steps` macro/micro steps.
    pub async fn run(&self, max_steps: usize) -> EngineResult {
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
}
