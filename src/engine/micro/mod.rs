use std::sync::Arc;

use balatro_rs::{
    card::Card,
    game::Game,
    hand::{MadeHand, SelectHand},
};

pub struct Micro {}

pub enum Decision {
    Play(Vec<usize>),
    Discard(Vec<usize>),
}

impl Micro {
    pub fn new() -> Self {
        Self {}
    }

    pub fn decide(&self, game: &Game) -> Decision {
        todo!()
    }

    fn score_play(&self, game: &Game, cards: &[Card]) -> usize {
        let select = SelectHand::new(cards.to_vec());

        game.clone().calc_score(select.best_hand().unwrap())
    }
}
