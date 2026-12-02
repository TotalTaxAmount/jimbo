//! Differential fidelity harness: predict a play with the pure scorer, then
//! optionally execute it in the live game and compare the actual score/money.
//!
//! Examples:
//!   cargo run --bin fidelity -- --indices 0,1,2,3,4 --trace
//!   cargo run --bin fidelity -- --indices 0,1 --play
//!   cargo run --bin fidelity -- --top 10
//!   cargo run --bin fidelity -- --add '{"key":"j_joker"}' --indices 0,1,2 --play
//!   cargo run --bin fidelity -- --set '{"chips":0}' --indices 0,1 --play

use std::collections::HashSet;
use std::error::Error;

use balatro_rs::{
    available::Available,
    card::{Card, card_display},
    game::Game,
    hand::SelectHand,
    stage::Stage,
};
use itertools::Itertools;
use jimbo::{
    balatrobot::{BalatroBot, DEFAULT_HOST, DEFAULT_PORT},
    engine::{score_delta_in_range, score_delta_matches},
};
use serde_json::Value;

type HarnessResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Default)]
struct Args {
    indices: Option<Vec<usize>>,
    play: bool,
    trace: bool,
    top: usize,
    adds: Vec<Value>,
    sets: Vec<Value>,
}

impl Args {
    fn parse() -> HarnessResult<Self> {
        let mut args = Args::default();
        let mut raw = std::env::args().skip(1);

        while let Some(arg) = raw.next() {
            match arg.as_str() {
                "--play" => args.play = true,
                "--trace" => args.trace = true,
                "--indices" => {
                    let value = raw.next().ok_or("--indices needs a value")?;
                    args.indices = Some(parse_indices(&value)?);
                }
                "--top" => {
                    let value = raw.next().ok_or("--top needs a value")?;
                    args.top = value.parse().map_err(|_| "--top must be a number")?;
                }
                "--add" => {
                    let value = raw.next().ok_or("--add needs JSON")?;
                    args.adds.push(
                        serde_json::from_str(&value)
                            .map_err(|error| format!("invalid --add JSON: {error}"))?,
                    );
                }
                "--set" => {
                    let value = raw.next().ok_or("--set needs JSON")?;
                    args.sets.push(
                        serde_json::from_str(&value)
                            .map_err(|error| format!("invalid --set JSON: {error}"))?,
                    );
                }
                "--help" | "-h" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument: {other}").into()),
            }
        }

        Ok(args)
    }
}

fn print_usage() {
    println!(
        "fidelity [--indices 0,1,2,3,4] [--play] [--trace] [--top N] \
         [--add JSON]... [--set JSON]..."
    );
}

#[tokio::main]
async fn main() -> HarnessResult<()> {
    pretty_env_logger::formatted_builder()
        .filter_level(log::LevelFilter::Warn)
        .parse_default_env()
        .init();

    let args = Args::parse()?;
    let bot = BalatroBot::new(DEFAULT_HOST, DEFAULT_PORT);

    let mut game = bot.get_gamestate().await?;
    if matches!(game.stage, Stage::PreBlind()) {
        game = bot.select_blind().await?;
    }
    for params in &args.adds {
        game = bot.add(params.clone()).await?;
    }
    for params in &args.sets {
        game = bot.set(params.clone()).await?;
    }

    if !matches!(game.stage, Stage::Blind(_)) {
        return Err(format!(
            "expected SELECTING_HAND, got {:?}; leave the shop/blind-select first",
            game.stage
        )
        .into());
    }

    let hand = game.available.cards();
    let indices = match &args.indices {
        Some(indices) => indices.clone(),
        None => best_candidate(&game)
            .map(|candidate| candidate.3)
            .ok_or("no legal play found")?,
    };
    validate_indices(&indices, hand.len())?;

    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    let prediction = game
        .calc_score_pure(&cards)
        .ok_or("the selected cards are not a legal play")?;

    println!(
        "hand:  {}",
        hand.iter()
            .enumerate()
            .map(|(index, card)| format!("{index}:{}", card_display(card)))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("play:  {:?} => {}", indices, describe_cards(&cards));
    println!(
        "pred:  score {:.3} (range {}..{}), money {:+.3}, triggers {}, exact {}",
        prediction.score,
        prediction.min_score,
        prediction.max_score,
        prediction.money_delta,
        prediction.triggers,
        prediction.exact
    );

    if args.trace {
        print_trace(&game, &cards);
    }

    if args.top > 0 {
        println!("\ntop {} candidates:", args.top);
        for candidate in candidates(&game, args.top) {
            let cards: Vec<Card> = candidate.3.iter().map(|index| hand[*index]).collect();
            println!(
                "  {:>10}  score {:>12.2}  money {:>7.2}  triggers {:>2}  {}",
                format_indices(&candidate.3),
                candidate.0,
                candidate.1,
                candidate.2,
                describe_cards(&cards)
            );
        }
    }

    if !args.play {
        return Ok(());
    }

    let after = bot.play_hand(&indices).await?;
    if matches!(after.stage, Stage::PostBlind()) {
        println!("actual: blind cleared; the client resets the round score, comparison skipped");
        return Ok(());
    }

    let actual_score = after.score - game.score;
    let actual_money = after.money as i64 - game.money as i64;
    println!("actual: score {actual_score}, money {actual_money:+}");
    println!(
        "state:  score {}/{}, hands {}, discards {}",
        after.score,
        after.required_score(),
        after.plays,
        after.discards_remaining
    );
    println!(
        "diff:   score {:+.3}, money {:+.3}",
        prediction.score - actual_score,
        prediction.money_delta - actual_money as f64
    );

    if prediction.exact && prediction.triggers == 0 {
        if !score_delta_matches(game.score, prediction.score, actual_score) {
            return Err(format!(
                "score mismatch: predicted {:.3}, actual {}",
                prediction.score, actual_score
            )
            .into());
        }
        if prediction.money_delta != actual_money as f64 {
            return Err(format!(
                "money mismatch: predicted {:.3}, actual {}",
                prediction.money_delta, actual_money
            )
            .into());
        }
    } else {
        let in_range = score_delta_in_range(
            game.score,
            actual_score,
            prediction.min_score,
            prediction.max_score,
        );
        if !in_range {
            return Err(format!(
                "actual score {actual_score} outside predicted range {}..{}",
                prediction.min_score, prediction.max_score
            )
            .into());
        }
    }

    println!("OK");
    Ok(())
}

fn best_candidate(game: &Game) -> Option<(f64, f64, usize, Vec<usize>)> {
    candidates(game, 1).into_iter().next()
}

fn candidates(game: &Game, top: usize) -> Vec<(f64, f64, usize, Vec<usize>)> {
    let hand = game.available.cards();
    let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
    let mut out = Vec::new();

    for count in 1..=max_cards {
        for selection in (0..hand.len()).combinations(count) {
            let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
            if let Some(evaluation) = game.calc_score_pure(&cards) {
                out.push((
                    evaluation.score,
                    evaluation.money_delta,
                    evaluation.triggers,
                    selection,
                ));
            }
        }
    }

    out.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });
    out.truncate(top);
    out
}

fn print_trace(game: &Game, cards: &[Card]) {
    let selected: HashSet<usize> = cards.iter().map(|card| card.id).collect();
    let mut scratch = game.clone();
    scratch.available = Available::from_cards(
        game.available
            .cards()
            .iter()
            .map(|card| (*card, selected.contains(&card.id)))
            .collect(),
    );

    let Ok(made) = SelectHand::new(cards.to_vec()).best_hand() else {
        return;
    };
    let (score, trace) = scratch.calc_score_traced(made);

    println!("\ntrace (sampled):");
    for step in &trace.0 {
        println!(
            "  {} (chips {} mult {})",
            step.describe(),
            step.chips_after,
            step.mult_value_after()
        );
    }
    println!("  => {score}");
}

fn parse_indices(raw: &str) -> HarnessResult<Vec<usize>> {
    let mut indices = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        indices.push(
            part.parse::<usize>()
                .map_err(|_| format!("invalid card index: {part}"))?,
        );
    }
    if indices.is_empty() {
        return Err("--indices must contain at least one index".into());
    }
    Ok(indices)
}

fn validate_indices(indices: &[usize], hand_len: usize) -> HarnessResult<()> {
    if indices.len() > 5 {
        return Err("can only play up to 5 cards".into());
    }
    let unique: HashSet<usize> = indices.iter().copied().collect();
    if unique.len() != indices.len() {
        return Err("duplicate card index".into());
    }
    if let Some(bad) = indices.iter().copied().find(|index| *index >= hand_len) {
        return Err(format!("card index {bad} is out of range (hand has {hand_len})").into());
    }
    Ok(())
}

fn describe_cards(cards: &[Card]) -> String {
    cards.iter().map(card_display).collect::<Vec<_>>().join(" ")
}

fn format_indices(indices: &[usize]) -> String {
    indices
        .iter()
        .map(|index| index.to_string())
        .collect::<Vec<_>>()
        .join(",")
}
