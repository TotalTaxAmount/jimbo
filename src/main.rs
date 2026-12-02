use std::sync::Arc;

use balatro_rs::card::card_display;
use balatro_rs::game::Game;
use balatro_rs::joker::JokerEffects;
use std::io::{self, Write};

use jimbo::{
    balatrobot::{BalatroBot, DEFAULT_HOST, DEFAULT_PORT},
    engine::Engine,
};
use log::{info, warn};

fn get_input() -> String {
    print!("> ");
    let _ = io::stdout().flush();
    let mut input = String::new();
    let _ = io::stdin().read_line(&mut input);
    input.trim().to_string()
}

#[tokio::main]
async fn main() {
    pretty_env_logger::formatted_builder()
        .filter_level(log::LevelFilter::Info)
        .parse_default_env()
        .init();
    let bot = Arc::new(BalatroBot::new(DEFAULT_HOST, DEFAULT_PORT));
    let engine = Engine::new(bot.clone());

    info!("Starting Jimbo engine");

    loop {
        let input = get_input();
        let args: Vec<&str> = input.split_whitespace().collect();
        let command: &str = args.first().copied().unwrap_or("");

        match command {
            "" => {}
            "state" => match bot.get_gamestate().await {
                Ok(game) => print_state(&game),
                Err(error) => warn!("failed to read state: {error}"),
            },
            "raw" => match bot.get_raw_gamestate().await {
                Ok(raw) => println!("{}", serde_json::to_string_pretty(&raw).unwrap_or_default()),
                Err(error) => warn!("failed to read raw state: {error}"),
            },
            "health" => match bot.health().await {
                Ok(response) => info!("health: {response}"),
                Err(error) => warn!("health check failed: {error}"),
            },
            "start" => {
                let stake = args.get(1).copied().unwrap_or("WHITE");
                let deck = args.get(2).copied().unwrap_or("RED");
                match bot.start_run(stake, deck).await {
                    Ok(game) => {
                        info!("started run on {deck} / {stake}");
                        print_state(&game);
                    }
                    Err(error) => warn!("failed to start run: {error}"),
                }
            }
            "play" => {
                if let Err(error) = engine.step().await {
                    warn!("play failed: {error}");
                }
            }
            "auto" => {
                if args.get(1).copied() == Some("blind") {
                    if let Err(error) = engine.run_blind().await {
                        warn!("auto blind failed: {error}");
                    }
                } else {
                    // No argument drives the full run; an explicit count caps
                    // the number of macro/micro steps.
                    let steps = args
                        .get(1)
                        .and_then(|value| value.parse::<usize>().ok())
                        .unwrap_or(1000);
                    if let Err(error) = engine.auto(steps).await {
                        warn!("auto run failed: {error}");
                    }
                }
            }
            "n" => {
                if let Err(error) = engine.run_blind().await {
                    warn!("auto blind failed: {error}");
                }
            }
            "help" | "?" => info!(
                "commands: state, raw, health, start [stake] [deck], play, auto [steps] (default 1000), auto blind (alias n), quit"
            ),
            "quit" | "exit" | "q" => break,
            other => warn!("unknown command: {other}"),
        }
    }
}

fn print_state(game: &Game) {
    info!(
        "stage={:?} blind={:?} score={} target={} hands={} discards={} money={}",
        game.stage,
        game.blind,
        game.score,
        game.required_score(),
        game.plays,
        game.discards_remaining,
        game.money
    );

    let hand = game.available.cards();
    info!("hand ({} cards):", hand.len());
    for (index, card) in hand.iter().enumerate() {
        info!("  [{index}] {}", card_display(card));
    }

    info!(
        "deck: {} cards remaining, discard: {} cards, jokers: {}",
        game.deck.cards().len(),
        game.discarded.len(),
        game.jokers.len()
    );

    for (index, joker) in game.jokers.iter().enumerate() {
        info!(
            "  joker[{index}] {} ({}) edition={:?} stickers={:?} state={:?}{}",
            joker.name(),
            joker.id(),
            joker.edition(),
            joker.stickers(),
            joker.state(),
            if joker.is_implemented() {
                ""
            } else {
                " [UNIMPLEMENTED]"
            }
        );
    }
}
