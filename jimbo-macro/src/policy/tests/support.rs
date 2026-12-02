//! Shared builders and assertions for the policy tests.

use super::*;

pub(super) fn test_game() -> Game {
    Game::new(Config::new())
}

pub(super) fn joker_with_state(joker: Jokers, counter: f32, aux: f32) -> Jokers {
    let mut joker = joker;
    let mut state = joker.state();
    state.counter = counter;
    state.aux = aux;
    joker.set_state(state);
    joker
}

pub(super) fn ice_cream(chips: f32) -> Jokers {
    joker_with_state(Jokers::IceCream(IceCream::default()), chips, 5.0)
}

pub(super) fn deck_with_counts(counts: &[(Suit, usize)]) -> Deck {
    let mut cards = Vec::new();
    for &(suit, count) in counts {
        for _ in 0..count {
            cards.push(Card::new(Value::Two, suit));
        }
    }
    Deck::from_cards(cards)
}

pub(super) fn game_with_hand(cards: Vec<(Value, Suit)>) -> Game {
    let mut game = test_game();
    game.stage = Stage::PackOpen();
    game.available = Available::from_cards(
        cards
            .into_iter()
            .map(|(value, suit)| (Card::new(value, suit), false))
            .collect(),
    );
    game
}

pub(super) fn open_pack(game: &mut Game, contents: Vec<PackContent>, picks_remaining: usize) {
    game.open_pack = Some(OpenPackState {
        contents,
        picks_remaining,
        description: "test pack".to_string(),
    });
}

pub(super) fn shop_game(money: usize) -> Game {
    let mut game = test_game();
    game.money = money;
    game.stage = Stage::Shop();
    game
}

pub(super) fn pack(category: PackCategory, contents: Vec<PackContent>) -> Pack {
    Pack {
        category,
        size: PackSize::Normal,
        contents,
    }
}

pub(super) fn assert_legal_targets(game: &Game, min: usize, max: usize, targets: &[usize]) {
    assert!(targets.len() >= min && targets.len() <= max);
    let hand_len = game.available.cards().len();
    let unique: std::collections::HashSet<_> = targets.iter().copied().collect();
    assert_eq!(unique.len(), targets.len());
    assert!(targets.iter().all(|target| *target < hand_len));
}

pub(super) fn full_jokers(game: &mut Game, joker: Jokers) {
    game.jokers = (0..game.joker_slots()).map(|_| joker.clone()).collect();
}
