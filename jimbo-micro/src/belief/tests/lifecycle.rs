use std::collections::HashSet;

use balatro_rs::{
    action::Action as EngineAction,
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    deck::Deck,
    game::Game,
    stage::{Blind, Stage},
};
use balatro_types::BossBlind;

use crate::*;

fn hidden_boss_game(boss: BossBlind, hand: Vec<Card>, deck: Vec<Card>) -> Game {
    let mut config = Config::new();
    config.discards = 4;
    let mut game = Game::new(config);
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(boss);
    game.required_score_override = Some(1_000_000.0);
    game.plays = 4;
    game.discards_remaining = game.discards_per_round();
    game.available = Available::from_cards(hand.into_iter().map(|card| (card, false)).collect());
    game.deck = Deck::from_cards(deck);
    game
}

fn flat_hand(values: &[(Value, Suit)]) -> Vec<Card> {
    values
        .iter()
        .map(|&(value, suit)| Card::new(value, suit))
        .collect()
}

fn play_card(game: &mut Game, card: Card) {
    game.handle_action(EngineAction::SelectCard(card))
        .expect("select play");
    game.handle_action(EngineAction::Play()).expect("play");
}

fn discard_card(game: &mut Game, card: Card) {
    game.handle_action(EngineAction::SelectCard(card))
        .expect("select discard");
    game.handle_action(EngineAction::Discard())
        .expect("discard");
}

/// A fresh belief from the post-action state must expose exactly the
/// currently hidden slots.
fn belief_tracks_hidden(game: &Game) -> BeliefHand {
    let belief = BeliefHand::from_game(game, None, None)
        .with_patterns_from_hand(&game.available.cards(), game.hidden_card_ids());
    assert_eq!(belief.hidden_ids(), *game.hidden_card_ids());
    let cards = game.available.cards();
    for position in belief.hidden_positions() {
        assert!(
            game.is_card_hidden(cards[position].id),
            "belief slot {position} does not match a hidden card"
        );
    }
    belief
}

fn low_hand() -> Vec<Card> {
    flat_hand(&[
        (Value::Two, Suit::Heart),
        (Value::Three, Suit::Club),
        (Value::Four, Suit::Diamond),
        (Value::Five, Suit::Spade),
        (Value::Six, Suit::Heart),
        (Value::Seven, Suit::Club),
        (Value::Eight, Suit::Diamond),
        (Value::Nine, Suit::Spade),
    ])
}

fn high_deck() -> Vec<Card> {
    flat_hand(&[
        (Value::Ten, Suit::Heart),
        (Value::Jack, Suit::Club),
        (Value::Queen, Suit::Diamond),
        (Value::King, Suit::Spade),
        (Value::Ace, Suit::Heart),
        (Value::Two, Suit::Club),
        (Value::Three, Suit::Diamond),
        (Value::Four, Suit::Spade),
        (Value::Five, Suit::Heart),
        (Value::Six, Suit::Club),
        (Value::Seven, Suit::Diamond),
        (Value::Eight, Suit::Spade),
    ])
}

#[test]
fn fish_reveals_played_cards_and_hides_replacement_draws() {
    let deck = high_deck();
    let mut game = hidden_boss_game(BossBlind::Fish, low_hand(), deck.clone());
    assert!(game.hidden_card_ids().is_empty(), "the deal is face-up");

    let played = game.available.cards()[0];
    play_card(&mut game, played);
    assert!(!game.is_card_hidden(played.id));
    assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[0].id]));
    let belief = belief_tracks_hidden(&game);
    assert_eq!(belief.hidden_positions().len(), 1);

    // Playing the hidden card reveals it and hides the next replacement.
    play_card(&mut game, deck[0]);
    assert!(!game.is_card_hidden(deck[0].id));
    assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[1].id]));
    belief_tracks_hidden(&game);
}

#[test]
fn house_hides_the_deal_through_sort_and_reveals_on_discard() {
    use balatro_rs::action::SortBy;

    let deck = high_deck();
    let mut game = hidden_boss_game(BossBlind::House, low_hand(), deck);
    for card in game.available.cards() {
        game.hide_card(card.id);
    }
    assert_eq!(game.hidden_card_ids().len(), 8);
    let hidden_before = game.hidden_card_ids().clone();

    // Sorting keeps hidden flags keyed by id.
    game.handle_action(EngineAction::SortHand(SortBy::Rank))
        .expect("sort in a blind");
    assert_eq!(game.hidden_card_ids(), &hidden_before);
    let belief = belief_tracks_hidden(&game);
    assert_eq!(belief.hidden_count(), 8);

    // The first discard ends the hidden opening; the replacement is
    // face-up and the belief now sees seven hidden slots.
    let discarded = game.available.cards()[0];
    discard_card(&mut game, discarded);
    assert!(!game.is_card_hidden(discarded.id));
    assert_eq!(game.hidden_card_ids().len(), 7);
    assert!(!game.hidden_card_ids().contains(&discarded.id));
    let belief = belief_tracks_hidden(&game);
    assert_eq!(belief.hidden_count(), 7);

    // Playing a still-hidden card reveals it; its replacement stays
    // face-up.
    let hidden_card = game
        .available
        .cards()
        .into_iter()
        .find(|card| game.is_card_hidden(card.id))
        .expect("a still-hidden card");
    play_card(&mut game, hidden_card);
    assert!(!game.is_card_hidden(hidden_card.id));
    assert_eq!(game.hidden_card_ids().len(), 6);
    belief_tracks_hidden(&game);
}

#[test]
fn mark_hides_replacement_face_cards_and_reveals_played_cards() {
    let hand = flat_hand(&[
        (Value::Jack, Suit::Heart),
        (Value::Queen, Suit::Diamond),
        (Value::King, Suit::Spade),
        (Value::Ace, Suit::Club),
        (Value::Two, Suit::Heart),
        (Value::Three, Suit::Club),
        (Value::Four, Suit::Spade),
        (Value::Five, Suit::Diamond),
    ]);
    let deck = flat_hand(&[
        (Value::Queen, Suit::Heart),
        (Value::Two, Suit::Club),
        (Value::King, Suit::Diamond),
        (Value::Six, Suit::Heart),
        (Value::Seven, Suit::Club),
        (Value::Eight, Suit::Spade),
    ]);
    let mut game = hidden_boss_game(BossBlind::Mark, hand, deck.clone());
    for card in game.available.cards() {
        if card.is_face_card() {
            game.hide_card(card.id);
        }
    }
    assert_eq!(game.hidden_card_ids().len(), 3);

    // A non-face play draws a face replacement, which hides.
    let played = game
        .available
        .cards()
        .into_iter()
        .find(|card| !card.is_face_card() && !game.is_card_hidden(card.id))
        .expect("a visible non-face card");
    play_card(&mut game, played);
    assert!(!game.is_card_hidden(played.id));
    assert!(game.is_card_hidden(deck[0].id));
    assert_eq!(game.hidden_card_ids().len(), 4);
    belief_tracks_hidden(&game);

    // A hidden face card is revealed by playing it; the next draw is a
    // non-face and stays visible.
    let hidden_face = game
        .available
        .cards()
        .into_iter()
        .find(|card| game.is_card_hidden(card.id))
        .expect("a hidden face card");
    play_card(&mut game, hidden_face);
    assert!(!game.is_card_hidden(hidden_face.id));
    assert!(!game.is_card_hidden(deck[1].id));
    assert_eq!(game.hidden_card_ids().len(), 3);
    belief_tracks_hidden(&game);
}

#[test]
fn wheel_hides_draws_by_probability_and_reveals_played_cards() {
    let deck = high_deck();
    let mut game = hidden_boss_game(BossBlind::Wheel, low_hand(), deck.clone());
    game.prob_mult = 7;

    let played = game.available.cards()[0];
    play_card(&mut game, played);
    assert!(!game.is_card_hidden(played.id));
    assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[0].id]));
    belief_tracks_hidden(&game);

    // Playing the hidden card reveals it; the next roll still hides.
    play_card(&mut game, deck[0]);
    assert!(!game.is_card_hidden(deck[0].id));
    assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[1].id]));
    belief_tracks_hidden(&game);

    // With the roll impossible, replacement draws stay face-up.
    game.prob_mult = 0;
    let visible = game
        .available
        .cards()
        .into_iter()
        .find(|card| !game.is_card_hidden(card.id))
        .expect("a visible card");
    let hidden_before = game.hidden_card_ids().clone();
    play_card(&mut game, visible);
    assert_eq!(game.hidden_card_ids(), &hidden_before);
    belief_tracks_hidden(&game);
}
