use std::sync::Arc;

use log::{debug, info};

use crate::{balatrobot::BalatroBot, engine::Engine, lib::get_input};

mod balatrobot;
mod engine;
mod lib;

const IP: &str = "127.0.0.1";
const PORT: u16 = 12346;

#[tokio::main]
async fn main() {
    pretty_env_logger::init();
    let bot = Arc::new(BalatroBot::new(IP, PORT));
    let engine = Engine::new(bot.clone());

    info!("Starting Jimbo engine");

    loop {
        let input = get_input();
        let args: Vec<&str> = input.split(" ").collect();
        let command: &str = args.first().unwrap_or(&"");

        match command {
            "state" => {
                let state = bot.get_gamestate().await;
                debug!("{:?}", state);
            }
            "play" => {
                engine.slove_blind().await;
            }
            _ => {}
        }
    }
}
