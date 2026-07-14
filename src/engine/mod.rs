use std::{sync::Arc, time::Duration};

use log::info;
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

impl Engine {
    pub fn new(bot: Arc<BalatroBot>) -> Self {
        Self {
            micro: Micro::new(),
            bot,
        }
    }

    pub async fn slove_blind(&self) {
        let game = self.bot.get_gamestate().await.unwrap();
        let decision = self.micro.decide(&game);
        let res = match decision {
            Decision::Play(items) => self.bot.play_hand(&items).await,
            Decision::Discard(items) => self.bot.discard_hand(&items).await,
        };
        info!("{:?}", res);
    }

    pub async fn run() {}
}
