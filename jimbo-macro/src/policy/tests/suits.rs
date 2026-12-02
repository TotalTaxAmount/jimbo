//! Primary suit detection and suit Tarot decisions.

use super::*;

use balatro_rs::rank::HandRank as H;

#[test]
fn primary_suit_counts_deck_and_joker_synergy() {
    let mut game = test_game();
    game.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Heart, 4),
        (Suit::Club, 4),
        (Suit::Diamond, 4),
    ]);
    assert_eq!(primary_suit(&game), Suit::Spade);

    game.jokers
        .push(Jokers::Bloodstone(balatro_rs::joker::Bloodstone::default()));
    assert_eq!(primary_suit(&game), Suit::Heart);

    let mut blackboard = test_game();
    blackboard.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Club, 7),
        (Suit::Heart, 4),
        (Suit::Diamond, 4),
    ]);
    blackboard
        .jokers
        .push(Jokers::Blackboard(balatro_rs::joker::Blackboard::default()));
    assert_eq!(primary_suit(&blackboard), Suit::Spade);
}

#[test]
fn suit_tarots_commit_to_primary_suit_when_building_flush() {
    let mut game = test_game();
    game.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Heart, 4),
        (Suit::Club, 4),
        (Suit::Diamond, 4),
    ]);
    for _ in 0..4 {
        game.planetarium.play(HandRank::Flush);
    }

    assert_eq!(tarot_score(&game, Tarot::World), 520);
    assert_eq!(tarot_score(&game, Tarot::Star), 0);

    game.jokers
        .push(Jokers::FortuneTeller(FortuneTeller::default()));
    assert_eq!(tarot_score(&game, Tarot::Star), 80);
}

#[test]
fn suit_tarot_emergency_flush_in_blind() {
    let mut game = test_game();
    game.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Heart, 4),
        (Suit::Club, 4),
        (Suit::Diamond, 4),
    ]);
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.available = Available::from_cards(
        [
            Card::new(Value::Two, Suit::Heart),
            Card::new(Value::Three, Suit::Heart),
            Card::new(Value::Four, Suit::Heart),
            Card::new(Value::Five, Suit::Diamond),
            Card::new(Value::Six, Suit::Diamond),
        ]
        .into_iter()
        .map(|card| (card, false))
        .collect(),
    );

    // Three Hearts plus two converted off-suit cards complete a Flush.
    assert_eq!(tarot_score(&game, Tarot::Sun), 320);
    // Only three Clubs are reachable, so The Moon is still a dead off-suit.
    assert_eq!(tarot_score(&game, Tarot::Moon), 0);
}

#[test]
fn pack_action_skips_off_suit_tarots() {
    let mut game = test_game();
    game.deck = deck_with_counts(&[
        (Suit::Spade, 8),
        (Suit::Heart, 4),
        (Suit::Club, 4),
        (Suit::Diamond, 4),
    ]);
    for _ in 0..4 {
        game.planetarium.play(HandRank::Flush);
    }
    game.stage = Stage::PackOpen();
    game.available = Available::from_cards(
        [
            Card::new(Value::Two, Suit::Diamond),
            Card::new(Value::Three, Suit::Diamond),
            Card::new(Value::Four, Suit::Heart),
        ]
        .into_iter()
        .map(|card| (card, false))
        .collect(),
    );
    open_pack(
        &mut game,
        vec![
            PackContent::Tarot(Tarot::Star),
            PackContent::Tarot(Tarot::World),
        ],
        1,
    );

    // Star is off-suit, World is the primary suit of the Flush build: pick
    // World.
    let action = pack_action(&game).expect("primary suit tarot is useful");
    let MacroAction::PickPackCard { index, .. } = action else {
        panic!("expected a pack pick, got {action:?}");
    };
    assert_eq!(index, 1);

    // With only the off-suit Star the pack is skipped instead of undoing
    // the deck's suit.
    let mut off_suit = test_game();
    off_suit.deck = game.deck.clone();
    off_suit.planetarium = game.planetarium.clone();
    off_suit.stage = Stage::PackOpen();
    off_suit.available = game.available.clone();
    open_pack(&mut off_suit, vec![PackContent::Tarot(Tarot::Star)], 1);
    assert_eq!(pack_action(&off_suit), Some(MacroAction::SkipPack));

    // Fortune Teller makes the same card a cheap Mult feed.
    off_suit
        .jokers
        .push(Jokers::FortuneTeller(FortuneTeller::default()));
    assert!(matches!(
        pack_action(&off_suit),
        Some(MacroAction::PickPackCard { index: 0, .. })
    ));
}

#[test]
fn hand_requirements_include_stronger_compatible_hands() {
    assert!(hand_contains(H::FullHouse, H::OnePair));
    assert!(hand_contains(H::FlushHouse, H::TwoPair));
    assert!(hand_contains(H::StraightFlush, H::Straight));
    assert!(!hand_contains(H::HighCard, H::OnePair));
}
