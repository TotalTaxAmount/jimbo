use std::time::Instant;

use balatro_rs::{
    card::{Card, Suit, Value},
    deck::Deck,
    joker::Jokers,
    stage::Blind,
};

use super::*;
use crate::test_support::*;
use crate::*;

fn timing_game() -> Game {
    use balatro_rs::joker::{GreenJoker, Photograph, Runner, TheDuo, TheJoker};

    let suits = [Suit::Spade, Suit::Heart, Suit::Diamond, Suit::Club];
    let values = [
        Value::Two,
        Value::Three,
        Value::Four,
        Value::Five,
        Value::Six,
        Value::Seven,
        Value::Eight,
        Value::Nine,
        Value::Ten,
        Value::Jack,
        Value::Queen,
        Value::King,
        Value::Ace,
    ];
    let mut cards = Vec::new();
    'outer: for value in values {
        for suit in suits {
            cards.push(Card::new(value, suit));
            if cards.len() >= 38 {
                break 'outer;
            }
        }
    }
    let deck = cards.split_off(8);

    let jokers = vec![
        Jokers::TheJoker(TheJoker::default()),
        Jokers::TheDuo(TheDuo::default()),
        Jokers::Photograph(Photograph::default()),
        Jokers::GreenJoker(GreenJoker::default()),
        Jokers::Runner(Runner::default()),
    ];
    let mut game = game_with(cards, jokers);
    for (index, joker) in game.jokers.iter_mut().enumerate() {
        joker.set_instance_id(index + 1);
    }
    game.effect_registry
        .register_jokers(game.jokers.clone(), &game.clone());
    game.deck = Deck::from_cards(deck);
    game.blind = Some(Blind::Big);
    game.required_score_override = Some(50_000.0);
    game.plays = 4;
    game.discards_remaining = 3;
    game.seed = 0x5EED;
    game
}

#[test]
#[ignore = "timing fixture; run with --release --ignored --nocapture"]
fn timing_fixture() {
    let game = timing_game();
    for worlds in [8, 16, 32] {
        let config = MicroConfig {
            worlds,
            search_budget_ms: Some(0),
            ..MicroConfig::default()
        };
        let micro = Micro::with_config(config);
        let start = Instant::now();
        let plan = micro.decide(&game);
        println!(
            "worlds={worlds} took={:?} p_clear={:?} cash={:?} play_count={}",
            start.elapsed(),
            plan.p_clear,
            plan.expected_cash,
            plan.play_count
        );
    }
}
