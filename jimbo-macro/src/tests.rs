use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config as GameConfig,
    consumable::Consumable,
    deck::Deck,
    joker::{Dna, Jokers, TradingCard},
    spectral::Spectral,
    stage::Blind,
    tarot::Tarot,
};

use super::*;

fn blind_game(jokers: Vec<Jokers>, stage: Stage) -> Game {
    let mut game = Game::new(GameConfig::new());
    game.stage = stage;
    game.blind = Some(Blind::Small);
    game.available = Available::from_cards(vec![
        (Card::new(Value::Ace, Suit::Heart), false),
        (Card::new(Value::King, Suit::Club), false),
    ]);
    game.deck = Deck::new();
    game.jokers = jokers;
    game
}

fn dna() -> Jokers {
    Jokers::Dna(Dna::default())
}

fn trading_card() -> Jokers {
    Jokers::TradingCard(TradingCard::default())
}

#[test]
fn dna_on_the_first_hand_requests_a_one_card_play() {
    let game = blind_game(vec![dna()], Stage::Blind(Blind::Small));
    assert_eq!(game.hands_played_this_round, 0);
    assert_eq!(
        Macro::default().blind_intent(&game),
        Some(BlindIntent::Setup {
            play_count: 1,
            discard_count: 0,
        })
    );
}

#[test]
fn dna_after_the_first_hand_requests_no_intent() {
    let mut game = blind_game(vec![dna()], Stage::Blind(Blind::Small));
    game.hands_played_this_round = 1;
    assert_eq!(Macro::default().blind_intent(&game), None);
}

#[test]
fn trading_card_on_the_first_discard_requests_a_one_card_discard() {
    let game = blind_game(vec![trading_card()], Stage::Blind(Blind::Small));
    assert_eq!(
        game.discards_remaining,
        game.discards_per_round(),
        "a fresh blind starts with its full discard allowance"
    );
    assert_eq!(
        Macro::default().blind_intent(&game),
        Some(BlindIntent::Setup {
            play_count: 0,
            discard_count: 1,
        })
    );
}

#[test]
fn trading_card_after_the_first_discard_requests_no_intent() {
    let mut game = blind_game(vec![trading_card()], Stage::Blind(Blind::Small));
    game.discards_remaining -= 1;
    assert_eq!(Macro::default().blind_intent(&game), None);
}

#[test]
fn dna_wins_over_trading_card_on_the_first_hand() {
    let game = blind_game(vec![dna(), trading_card()], Stage::Blind(Blind::Small));
    assert_eq!(
        Macro::default().blind_intent(&game),
        Some(BlindIntent::Setup {
            play_count: 1,
            discard_count: 0,
        }),
        "the first hand is DNA's window; Trading Card can act on the first discard after it"
    );
}

#[test]
fn non_blind_stages_and_unrelated_jokers_request_no_intent() {
    let shop = blind_game(vec![dna(), trading_card()], Stage::Shop());
    assert_eq!(Macro::default().blind_intent(&shop), None);

    let unrelated = blind_game(Vec::new(), Stage::Blind(Blind::Small));
    assert_eq!(Macro::default().blind_intent(&unrelated), None);
}

#[test]
fn blind_consumable_picks_a_target_tarot_with_legal_targets() {
    let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
    // Three Diamonds plus two off-suit cards: The Star completes the flush.
    game.available = Available::from_cards(
        [
            Card::new(Value::Two, Suit::Diamond),
            Card::new(Value::Three, Suit::Diamond),
            Card::new(Value::Four, Suit::Diamond),
            Card::new(Value::Five, Suit::Heart),
            Card::new(Value::Six, Suit::Club),
        ]
        .into_iter()
        .map(|card| (card, false))
        .collect(),
    );
    game.consumables = vec![Consumable::Tarot(Tarot::Star)];

    let action = Macro::default()
        .blind_consumable(&game)
        .expect("The Star completes a flush");
    let MacroAction::UseConsumable { index, targets } = action else {
        panic!("expected a consumable use");
    };
    assert_eq!(index, 0);
    assert!(!targets.is_empty() && targets.len() <= 3);
    assert!(
        targets
            .iter()
            .all(|target| *target < game.available.cards().len())
    );
}

#[test]
fn blind_consumable_skips_a_dead_fool() {
    let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
    game.consumables = vec![Consumable::Tarot(Tarot::Fool)];
    assert_eq!(Macro::default().blind_consumable(&game), None);

    // With a copy target the Fool is a real effect again.
    game.last_consumable_used = Some(Consumable::Tarot(Tarot::Hermit));
    assert_eq!(
        Macro::default().blind_consumable(&game),
        Some(MacroAction::UseConsumable {
            index: 0,
            targets: Vec::new(),
        })
    );
}

#[test]
fn blind_consumable_prefers_death_over_weaker_target_tarots() {
    let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
    game.consumables = vec![
        Consumable::Tarot(Tarot::Star),
        Consumable::Tarot(Tarot::Death),
        Consumable::Tarot(Tarot::HangedMan),
    ];

    let action = Macro::default()
        .blind_consumable(&game)
        .expect("Death is the strongest available effect");
    let MacroAction::UseConsumable { index, targets } = action else {
        panic!("expected a consumable use");
    };
    assert_eq!(index, 1, "Death outranks The Star and The Hanged Man");
    assert_eq!(targets.len(), 2);
    assert_ne!(targets[0], targets[1]);
}

#[test]
fn blind_consumable_picks_hanged_man_when_it_is_the_best() {
    let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
    // The Hanged Man only thins a deck with room to spare; a full deck makes
    // it a real effect again instead of a self-destructive one.
    game.deck = Deck::default();
    game.consumables = vec![Consumable::Tarot(Tarot::HangedMan)];

    let action = Macro::default()
        .blind_consumable(&game)
        .expect("The Hanged Man is useful");
    let MacroAction::UseConsumable { index, targets } = action else {
        panic!("expected a consumable use");
    };
    assert_eq!(index, 0);
    assert_eq!(targets.len(), 2, "both plain hand cards are safe to thin");
}

#[test]
fn blind_consumable_picks_a_target_spectral() {
    let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
    game.consumables = vec![Consumable::Spectral(Spectral::Talisman)];

    let action = Macro::default()
        .blind_consumable(&game)
        .expect("Talisman is useful");
    let MacroAction::UseConsumable { index, targets } = action else {
        panic!("expected a consumable use");
    };
    assert_eq!(index, 0);
    assert_eq!(targets.len(), 1);
}

#[test]
fn blind_consumable_is_none_outside_a_blind_or_with_no_consumables() {
    let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
    assert_eq!(Macro::default().blind_consumable(&game), None);

    game.consumables = vec![Consumable::Tarot(Tarot::Star)];
    game.stage = Stage::Shop();
    assert_eq!(Macro::default().blind_consumable(&game), None);
}
