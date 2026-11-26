use balatro_rs::{card::Card, game::Game};
use itertools::Itertools;
use log::debug;

pub struct Micro {}

pub enum Decision {
    Play(Vec<usize>),
    Discard(Vec<usize>),
}

impl Default for Micro {
    fn default() -> Self {
        Self::new()
    }
}

impl Micro {
    pub fn new() -> Self {
        Self {}
    }

    /// Naive level-0 policy: enumerate every legal 1..=5 card play, score it
    /// with the pure expected-value evaluator, and return the highest-scoring
    /// selection.
    ///
    /// This is deliberately simple scaffolding; it is replaced by the
    /// money-aware search once the money model and rollouts exist.
    pub fn decide(&self, game: &Game) -> Decision {
        let hand = game.available.cards();
        if hand.is_empty() {
            return Decision::Play(Vec::new());
        }

        let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
        let mut best: Option<(f64, Vec<usize>)> = None;

        for count in 1..=max_cards {
            for selection in (0..hand.len()).combinations(count) {
                let Some(score) = score_play(game, &hand, &selection) else {
                    continue;
                };
                if best
                    .as_ref()
                    .is_none_or(|(best_score, _)| score > *best_score)
                {
                    best = Some((score, selection));
                }
            }
        }

        match best {
            Some((score, selection)) => {
                debug!(
                    "micro chose {:?} for {:.1} expected chips (hand size {})",
                    selection,
                    score,
                    hand.len()
                );
                Decision::Play(selection)
            }
            None => Decision::Play(Vec::new()),
        }
    }
}

fn score_play(game: &Game, hand: &[Card], selection: &[usize]) -> Option<f64> {
    let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
    game.calc_score_pure(&cards)
        .map(|evaluation| evaluation.score)
}
