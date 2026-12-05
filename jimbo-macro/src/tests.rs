use std::collections::HashSet;

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    consumable::Consumable,
    deck::Deck,
    hand::SelectHand,
    joker::{Dna, Jokers, TradingCard},
    spectral::Spectral,
    stage::Blind,
    tarot::Tarot,
};
use balatro_types::BossBlind;

use super::*;

use crate::test_support::blind_game_with;

fn dna() -> Jokers {
    Jokers::Dna(Dna::default())
}

fn trading_card() -> Jokers {
    Jokers::TradingCard(TradingCard::default())
}

#[test]
fn dna_on_the_first_hand_requests_a_one_card_play() {
    let game = blind_game_with(vec![dna()], Stage::Blind(Blind::Small));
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
    let mut game = blind_game_with(vec![dna()], Stage::Blind(Blind::Small));
    game.hands_played_this_round = 1;
    assert_eq!(Macro::default().blind_intent(&game), None);
}

#[test]
fn trading_card_on_the_first_discard_requests_a_one_card_discard() {
    let game = blind_game_with(vec![trading_card()], Stage::Blind(Blind::Small));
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
    let mut game = blind_game_with(vec![trading_card()], Stage::Blind(Blind::Small));
    game.discards_remaining -= 1;
    assert_eq!(Macro::default().blind_intent(&game), None);
}

#[test]
fn dna_wins_over_trading_card_on_the_first_hand() {
    let game = blind_game_with(vec![dna(), trading_card()], Stage::Blind(Blind::Small));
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
    let shop = blind_game_with(vec![dna(), trading_card()], Stage::Shop());
    assert_eq!(Macro::default().blind_intent(&shop), None);

    let unrelated = blind_game_with(Vec::new(), Stage::Blind(Blind::Small));
    assert_eq!(Macro::default().blind_intent(&unrelated), None);
}

fn boss_blind_game(jokers: Vec<Jokers>, boss: BossBlind) -> Game {
    let mut game = blind_game_with(jokers, Stage::Blind(Blind::Boss));
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(boss);
    game
}

#[test]
fn verdant_leaf_blind_action_sells_a_non_eternal_joker_and_clears_debuffs() {
    let mut game = boss_blind_game(
        vec![Jokers::TheJoker(balatro_rs::joker::TheJoker::default())],
        BossBlind::VerdantLeaf,
    );
    let ace = game.available.cards()[0];
    game.set_debuffed_cards(HashSet::from([ace.id]));
    assert!(game.is_card_debuffed(&ace));

    let action = Macro::default()
        .blind_action(&game)
        .expect("a blind decision");
    assert_eq!(action, MacroAction::SellJoker(0));
    action.execute_sim(&mut game).expect("sell the Joker");

    assert!(game.boss_disabled_by_sale());
    assert_eq!(game.active_boss(), None);
    assert!(!game.is_card_debuffed(&ace));
    let hand = SelectHand::new(vec![ace]).best_hand().expect("hand");
    assert_eq!(
        game.calc_score(hand),
        16.0,
        "the next play scores normally after Verdant Leaf is disabled"
    );
}

#[test]
fn eternal_jokers_cannot_be_sold_in_a_blind() {
    use balatro_types::joker::Stickers;

    let mut eternal = Jokers::TheJoker(balatro_rs::joker::TheJoker::default());
    eternal.set_stickers(Stickers {
        eternal: true,
        ..Stickers::default()
    });
    let mut game = boss_blind_game(vec![eternal], BossBlind::VerdantLeaf);

    assert!(
        legal_macro_actions(&game).is_empty(),
        "an eternal-only lineup exposes no sell and no consumable"
    );
    assert_eq!(
        Macro::default().blind_action(&game),
        Some(MacroAction::ContinueBlind)
    );
    assert!(matches!(
        MacroAction::SellJoker(0).execute_sim(&mut game),
        Err(balatro_rs::error::GameError::InvalidAction)
    ));
    assert_eq!(game.jokers.len(), 1);
}

#[test]
fn hidden_jokers_are_not_selected_for_blind_sales() {
    let mut game = boss_blind_game(
        vec![Jokers::TheJoker(balatro_rs::joker::TheJoker::default())],
        BossBlind::VerdantLeaf,
    );
    let id = game.jokers[0].instance_id();
    game.hide_joker(id);

    assert!(
        legal_macro_actions(&game).contains(&MacroAction::SellJoker(0)),
        "the sale is mechanically legal"
    );
    assert_eq!(
        Macro::default().blind_action(&game),
        Some(MacroAction::ContinueBlind),
        "Macro must not identify which face-down Joker it is selling"
    );
}

#[test]
fn luchador_sale_disables_the_active_boss() {
    let mut game = boss_blind_game(
        vec![
            Jokers::TheJoker(balatro_rs::joker::TheJoker::default()),
            Jokers::Luchador(balatro_types::joker::Luchador::default()),
        ],
        BossBlind::Club,
    );

    let action = Macro::default()
        .blind_action(&game)
        .expect("a blind decision");
    assert_eq!(action, MacroAction::SellJoker(1));
    action.execute_sim(&mut game).expect("sell Luchador");

    assert!(game.boss_disabled_by_luchador());
    assert_eq!(game.active_boss(), None);
}

#[test]
fn blind_action_uses_a_consumable_before_continuing() {
    let mut game = blind_game_with(
        vec![Jokers::TheJoker(balatro_rs::joker::TheJoker::default())],
        Stage::Blind(Blind::Small),
    );
    game.consumables = vec![Consumable::Tarot(Tarot::Temperance)];

    let action = Macro::default()
        .blind_action(&game)
        .expect("a blind decision");
    assert!(matches!(
        action,
        MacroAction::UseConsumable { index: 0, .. }
    ));
}

#[test]
fn blind_action_continues_when_there_is_nothing_to_do() {
    let game = blind_game_with(Vec::new(), Stage::Blind(Blind::Small));
    assert_eq!(
        Macro::default().blind_action(&game),
        Some(MacroAction::ContinueBlind)
    );

    let mut shop = blind_game_with(Vec::new(), Stage::Shop());
    shop.blind = Some(Blind::Small);
    assert_eq!(Macro::default().blind_action(&shop), None);
}

#[test]
fn blind_consumable_picks_a_target_tarot_with_legal_targets() {
    let mut game = blind_game_with(Vec::new(), Stage::Blind(Blind::Small));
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
    let mut game = blind_game_with(Vec::new(), Stage::Blind(Blind::Small));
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
    let mut game = blind_game_with(Vec::new(), Stage::Blind(Blind::Small));
    // Death only targets a destination left of its source; make the left card
    // the weak one so the effect is genuinely positive.
    game.available = Available::from_cards(vec![
        (Card::new(Value::Two, Suit::Club), false),
        (Card::new(Value::Ace, Suit::Heart), false),
    ]);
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
    let mut game = blind_game_with(Vec::new(), Stage::Blind(Blind::Small));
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
    let mut game = blind_game_with(Vec::new(), Stage::Blind(Blind::Small));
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
    let mut game = blind_game_with(Vec::new(), Stage::Blind(Blind::Small));
    assert_eq!(Macro::default().blind_consumable(&game), None);

    game.consumables = vec![Consumable::Tarot(Tarot::Star)];
    game.stage = Stage::Shop();
    assert_eq!(Macro::default().blind_consumable(&game), None);
}
