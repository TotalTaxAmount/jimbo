//! Live parity check for hand sorting.
//!
//! Compares the client's own `CardArea:sort` order against the simulator's
//! `Action::SortHand` order on a real SELECTING_HAND hand. Card identity uses
//! the client's stable `sort_id`, not display strings.
//!
//! Run:
//!   cargo run --bin sort_parity                 # both rank and suit
//!   cargo run --bin sort_parity -- --by rank
//!   cargo run --bin sort_parity -- --prepare    # add tie/Stone/Wild/edition cards first

use std::collections::HashMap;
use std::error::Error;

use balatro_rs::{
    action::{Action, SortBy},
    card::card_display,
    game::Game,
    stage::Stage,
};
use jimbo::balatrobot::{BalatroBot, DEFAULT_HOST, DEFAULT_PORT};
use serde_json::{Value, json};

type SortResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Default)]
struct Args {
    modes: Vec<SortBy>,
    prepare: bool,
}

impl Args {
    fn parse() -> SortResult<Self> {
        let mut args = Args::default();
        let mut raw = std::env::args().skip(1);

        while let Some(arg) = raw.next() {
            match arg.as_str() {
                "--by" => {
                    let value = raw.next().ok_or("--by needs a value")?;
                    args.modes.push(match value.as_str() {
                        "rank" => SortBy::Rank,
                        "suit" => SortBy::Suit,
                        other => {
                            return Err(format!("--by must be rank or suit, got {other}").into());
                        }
                    });
                }
                "--prepare" => args.prepare = true,
                "--help" | "-h" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument: {other}").into()),
            }
        }

        if args.modes.is_empty() {
            args.modes = vec![SortBy::Rank, SortBy::Suit];
        }
        Ok(args)
    }
}

fn print_usage() {
    println!("sort_parity [--by rank|suit]... [--prepare]");
}

/// (key, enhancement, edition, count) combinations added by `--prepare`.
///
/// Every entry sets an explicit enhancement because `SMODS.create_card`
/// randomly promotes unenhanced playing cards to a random enhancement, which
/// would make the prepared hand non-reproducible.
const TARGET_CARDS: &[(&str, Option<&str>, Option<&str>, usize)] = &[
    // Rank ties across every suit (enhancements other than Stone/Wild do not
    // affect the client comparator).
    ("S_K", Some("BONUS"), None, 1),
    ("H_K", Some("MULT"), None, 1),
    ("C_K", Some("GOLD"), None, 1),
    ("D_K", Some("LUCKY"), None, 1),
    ("S_Q", Some("BONUS"), None, 1),
    ("H_Q", Some("MULT"), None, 1),
    ("C_Q", Some("GOLD"), None, 1),
    ("D_Q", Some("LUCKY"), None, 1),
    // Exact duplicate (same rank, suit, enhancement) exercises the client's
    // creation-order tie-break.
    ("S_5", Some("STONE"), None, 2),
    // Stone: the client negates the suit term, so stone order is reversed.
    ("H_5", Some("STONE"), None, 1),
    ("C_5", Some("STONE"), None, 1),
    ("D_5", Some("STONE"), None, 1),
    // Wild: the reported suit still drives the comparator.
    ("S_7", Some("WILD"), None, 1),
    ("H_7", Some("WILD"), None, 1),
    ("C_7", Some("WILD"), None, 1),
    ("D_7", Some("WILD"), None, 1),
    // Editions do not affect the client sort; keep them in the mix.
    ("D_9", Some("BONUS"), Some("HOLO"), 1),
    ("C_9", Some("MULT"), Some("FOIL"), 1),
    ("H_9", Some("GLASS"), Some("POLYCHROME"), 1),
];

#[tokio::main]
async fn main() -> SortResult<()> {
    pretty_env_logger::formatted_builder()
        .filter_level(log::LevelFilter::Warn)
        .parse_default_env()
        .init();

    let args = Args::parse()?;
    let bot = BalatroBot::new(DEFAULT_HOST, DEFAULT_PORT);

    let mut game = bot.get_gamestate().await?;
    if !matches!(game.stage, Stage::Blind(_)) {
        return Err(format!(
            "expected SELECTING_HAND, got {:?}; select a blind first",
            game.stage
        )
        .into());
    }

    if args.prepare {
        prepare(&bot).await?;
        game = bot.get_gamestate().await?;
    }

    println!(
        "base hand ({}): {}",
        game.available.cards().len(),
        describe(&game)
    );

    let mut failures = Vec::new();
    for mode in &args.modes {
        let label = mode.to_string();
        let live = bot.sort_hand(*mode).await?;
        let live_ids = ids(&live);

        let mut clone = game.clone();
        clone.handle_action(Action::SortHand(*mode))?;
        let fork_ids = ids(&clone);

        println!("{label}: live {live_ids:?}");
        println!("{label}: fork {fork_ids:?}");

        if live_ids != fork_ids {
            let detail = first_mismatch(&live, &clone);
            println!("{label}: MISMATCH {detail}");
            failures.push(format!("{label}: {detail}"));
        } else {
            println!("{label}: OK");
        }

        // Each mode starts from the live post-sort state, so the second mode
        // is still compared against the exact same hand the client sees.
        game = bot.get_gamestate().await?;
    }

    if failures.is_empty() {
        println!("OK: live and fork sort orders match");
        Ok(())
    } else {
        Err(format!(
            "{} sort mismatch(es): {}",
            failures.len(),
            failures.join("; ")
        )
        .into())
    }
}

async fn prepare(bot: &BalatroBot) -> SortResult<()> {
    let raw = bot.get_raw_gamestate().await?;
    let mut present: HashMap<(String, Option<String>, Option<String>), usize> = HashMap::new();
    if let Some(cards) = raw
        .get("hand")
        .and_then(|hand| hand.get("cards"))
        .and_then(Value::as_array)
    {
        for card in cards {
            let key = card.get("key").and_then(Value::as_str).unwrap_or("");
            let enhancement = card
                .get("modifier")
                .and_then(|m| m.get("enhancement"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let edition = card
                .get("modifier")
                .and_then(|m| m.get("edition"))
                .and_then(Value::as_str)
                .map(str::to_string);
            *present
                .entry((key.to_string(), enhancement, edition))
                .or_default() += 1;
        }
    }

    for (key, enhancement, edition, count) in TARGET_CARDS {
        let id = (
            key.to_string(),
            enhancement.map(str::to_string),
            edition.map(str::to_string),
        );
        let missing = count.saturating_sub(present.get(&id).copied().unwrap_or(0));
        for _ in 0..missing {
            let mut params = json!({ "key": key });
            if let Some(enhancement) = enhancement {
                params["enhancement"] = json!(enhancement);
            }
            if let Some(edition) = edition {
                params["edition"] = json!(edition);
            }
            println!("prepare: add {key} enhancement={enhancement:?} edition={edition:?}");
            bot.add(params).await?;
        }
    }

    Ok(())
}

fn ids(game: &Game) -> Vec<usize> {
    game.available.cards().iter().map(|card| card.id).collect()
}

fn describe(game: &Game) -> String {
    game.available
        .cards()
        .iter()
        .map(|card| format!("{}:{}", card.id, card_display(card)))
        .collect::<Vec<_>>()
        .join(" ")
}

fn first_mismatch(live: &Game, fork: &Game) -> String {
    let live_cards = live.available.cards();
    let fork_cards = fork.available.cards();
    for (index, (live_card, fork_card)) in live_cards.iter().zip(fork_cards.iter()).enumerate() {
        if live_card.id != fork_card.id {
            return format!(
                "index {index}: live {} ({}) != fork {} ({})",
                live_card.id,
                card_display(live_card),
                fork_card.id,
                card_display(fork_card)
            );
        }
    }
    format!(
        "length differs: live {} cards, fork {} cards",
        live_cards.len(),
        fork_cards.len()
    )
}
