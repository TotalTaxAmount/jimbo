use std::sync::Arc;
use std::time::Duration;

use balatro_rs::stage::Stage;
use log::{info, warn};
use tokio::time::sleep;

use crate::{
    balatrobot::BalatroBot,
    engine::micro::{Decision, Micro},
};

pub mod micro;

pub struct Engine {
    micro: Micro, // Macro later
    bot: Arc<BalatroBot>,
}

type EngineResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

impl Engine {
    pub fn new(bot: Arc<BalatroBot>) -> Self {
        Self {
            micro: Micro::new(),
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

    async fn play_micro(&self, game: &balatro_rs::game::Game) -> EngineResult {
        let decision = self.micro.decide(game);

        let result = match decision {
            Decision::Play(items) => self.bot.play_hand(&items).await,
            Decision::Discard(items) => self.bot.discard_hand(&items).await,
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
