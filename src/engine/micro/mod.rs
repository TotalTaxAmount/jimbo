use std::collections::HashSet;
use std::time::{Duration, Instant};

use balatro_rs::{
    available::Available,
    card::Card,
    deck::Deck,
    game::{Game, ScoreEvaluation},
};
use itertools::Itertools;
use log::{debug, warn};
use rand::seq::SliceRandom;

/// Level-0/1 micro planner: expected-value play selection, card ordering,
/// joker ordering, and a bounded Monte Carlo discard search.
pub struct Micro {
    /// Keep this many top plays before optimizing card order.
    top_plays: usize,
    /// Draws sampled per discard candidate.
    discard_samples: usize,
    /// Stop the discard search after this long.
    discard_budget: Duration,
}

impl Default for Micro {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Plan {
    /// New joker order as old indices, when reordering helps.
    pub joker_order: Option<Vec<usize>>,
    /// Full hand permutation that puts the selected cards first in scoring order.
    pub hand_order: Option<Vec<usize>>,
    pub action: Action,
    /// Number of cards to play after a successful `hand_order` rearrange.
    pub play_count: usize,
    /// Original hand indices to play if the hand rearrange is skipped/fails.
    pub fallback_play: Vec<usize>,
    pub predicted: Option<ScoreEvaluation>,
}

pub enum Action {
    Play,
    Discard(Vec<usize>),
}

struct Candidate {
    indices: Vec<usize>,
    evaluation: ScoreEvaluation,
}

impl Micro {
    pub fn new() -> Self {
        Self {
            top_plays: 8,
            discard_samples: 3,
            discard_budget: Duration::from_secs(4),
        }
    }

    pub fn decide(&self, game: &Game) -> Plan {
        let hand = game.available.cards();
        if hand.is_empty() {
            return Plan {
                joker_order: None,
                hand_order: None,
                action: Action::Play,
                play_count: 0,
                fallback_play: Vec::new(),
                predicted: None,
            };
        }

        let Some(best) = self.best_play(game, &hand) else {
            return Plan {
                joker_order: None,
                hand_order: None,
                action: Action::Play,
                play_count: 0,
                fallback_play: Vec::new(),
                predicted: None,
            };
        };

        let (joker_order, best_evaluation) = self.optimize_joker_order(game, &best, &hand);

        // If we can clear the blind now, do it rather than fishing for a
        // marginally better hand.
        let remaining = game.required_score().saturating_sub(game.score);
        let can_clear = best_evaluation.score >= remaining as f64;

        if !can_clear && game.discards_remaining > 0 && !game.deck.cards().is_empty() {
            if let Some((discard, expected)) = self.best_discard(game, &hand, &best.indices) {
                // Require a meaningful improvement so the bot does not burn
                // discards for noise.
                if expected > best_evaluation.score * 1.10 + 20.0 {
                    debug!(
                        "micro discards {:?}: expected next play {:.1} vs current {:.1}",
                        discard, expected, best_evaluation.score
                    );
                    return Plan {
                        joker_order: None,
                        hand_order: None,
                        action: Action::Discard(discard),
                        play_count: 0,
                        fallback_play: Vec::new(),
                        predicted: None,
                    };
                }
            }
        }

        let order = hand_permutation(hand.len(), &best.indices);
        let identity = order
            .iter()
            .enumerate()
            .all(|(index, value)| index == *value);
        debug!(
            "micro plays {:?} expected {:.1} chips (jokers {:?})",
            best.indices, best_evaluation.score, joker_order
        );

        Plan {
            joker_order,
            hand_order: if identity { None } else { Some(order) },
            action: Action::Play,
            play_count: best.indices.len(),
            fallback_play: best.indices,
            predicted: Some(best_evaluation),
        }
    }

    fn best_play(&self, game: &Game, hand: &[Card]) -> Option<Candidate> {
        let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
        let mut candidates = Vec::new();

        for count in 1..=max_cards {
            for selection in (0..hand.len()).combinations(count) {
                let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
                if let Some(evaluation) = game.calc_score_pure(&cards) {
                    candidates.push(Candidate {
                        indices: selection,
                        evaluation,
                    });
                }
            }
        }

        candidates.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));
        candidates.truncate(self.top_plays);

        let mut best: Option<Candidate> = None;
        for candidate in candidates {
            let (indices, evaluation) =
                self.best_card_order(game, hand, &candidate.indices, candidate.evaluation);
            let candidate = Candidate {
                indices,
                evaluation,
            };
            if best.as_ref().is_none_or(|current| {
                compare_scores(&candidate.evaluation, &current.evaluation).is_lt()
            }) {
                best = Some(candidate);
            }
        }
        best
    }

    fn best_card_order(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        current: ScoreEvaluation,
    ) -> (Vec<usize>, ScoreEvaluation) {
        if indices.len() <= 1 {
            return (indices.to_vec(), current);
        }

        let mut best_indices = indices.to_vec();
        let mut best = current;
        for permutation in indices.iter().permutations(indices.len()) {
            let ordered: Vec<usize> = permutation.iter().map(|index| **index).collect();
            if ordered == indices {
                continue;
            }
            let cards: Vec<Card> = ordered.iter().map(|index| hand[*index]).collect();
            if let Some(evaluation) = game.calc_score_pure(&cards) {
                if compare_scores(&evaluation, &best).is_lt() {
                    best = evaluation;
                    best_indices = ordered;
                }
            }
        }
        (best_indices, best)
    }

    fn optimize_joker_order(
        &self,
        game: &Game,
        best: &Candidate,
        hand: &[Card],
    ) -> (Option<Vec<usize>>, ScoreEvaluation) {
        let count = game.jokers.len();
        // Joker permutations explode quickly. Below seven jokers is exact and
        // cheap enough for a live decision; above that keep the current order.
        if count <= 1 || count > 6 {
            return (None, best.evaluation.clone());
        }

        let cards: Vec<Card> = best.indices.iter().map(|index| hand[*index]).collect();
        let mut best_order: Option<Vec<usize>> = None;
        let mut best_evaluation = best.evaluation.clone();

        for permutation in (0..count).permutations(count) {
            if permutation
                .iter()
                .enumerate()
                .all(|(index, value)| index == *value)
            {
                continue;
            }
            let mut variant = game.clone();
            variant.jokers = permutation
                .iter()
                .map(|index| game.jokers[*index].clone())
                .collect();
            if let Some(evaluation) = variant.calc_score_pure(&cards) {
                if compare_scores(&evaluation, &best_evaluation).is_lt() {
                    best_evaluation = evaluation;
                    best_order = Some(permutation);
                }
            }
        }

        (best_order, best_evaluation)
    }

    fn best_discard(
        &self,
        game: &Game,
        hand: &[Card],
        best_indices: &[usize],
    ) -> Option<(Vec<usize>, f64)> {
        let deck = game.deck.cards();
        if deck.is_empty() || game.discards_remaining == 0 {
            return None;
        }

        let candidates = discard_candidates(hand, best_indices);
        let deadline = Instant::now() + self.discard_budget;
        let mut best: Option<(Vec<usize>, f64)> = None;

        for discard in candidates {
            if Instant::now() >= deadline {
                warn!("discard search hit its time budget");
                break;
            }
            if let Some(expected) = self.expected_after_discard(game, hand, &discard) {
                if best.as_ref().is_none_or(|(_, current)| expected > *current) {
                    best = Some((discard, expected));
                }
            }
        }

        best
    }

    fn expected_after_discard(&self, game: &Game, hand: &[Card], discard: &[usize]) -> Option<f64> {
        let count = discard.len();
        let discarded: HashSet<usize> = discard.iter().copied().collect();
        let kept: Vec<Card> = hand
            .iter()
            .enumerate()
            .filter(|(index, _)| !discarded.contains(index))
            .map(|(_, card)| *card)
            .collect();

        let deck = game.deck.cards();
        if kept.is_empty() && deck.len() < count {
            // This discard would leave no cards to play.
            return None;
        }
        if deck.is_empty() {
            return None;
        }

        let mut rng = rand::rng();
        let mut total = 0.0;
        let mut used = 0;

        for _ in 0..self.discard_samples {
            let mut pool = deck.clone();
            pool.shuffle(&mut rng);

            let drawn: Vec<Card> = pool.iter().take(count).copied().collect();
            let remaining: Vec<Card> = pool.iter().skip(drawn.len()).copied().collect();

            let mut new_hand = kept.clone();
            new_hand.extend(drawn);
            if new_hand.is_empty() {
                continue;
            }

            let mut scratch = game.clone();
            scratch.available =
                Available::from_cards(new_hand.iter().map(|card| (*card, false)).collect());
            scratch.deck = Deck::from_cards(remaining);
            scratch.discarded = discard.iter().map(|index| hand[*index]).collect();

            if let Some(score) = best_play_score(&scratch, &new_hand) {
                total += score;
                used += 1;
            }
        }

        if used == 0 {
            None
        } else {
            Some(total / used as f64)
        }
    }
}

/// Higher score is better; break exact ties on money.
fn compare_scores(left: &ScoreEvaluation, right: &ScoreEvaluation) -> std::cmp::Ordering {
    right
        .score
        .partial_cmp(&left.score)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| {
            right
                .money_delta
                .partial_cmp(&left.money_delta)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
}

fn hand_permutation(hand_len: usize, selected: &[usize]) -> Vec<usize> {
    let selected_set: HashSet<usize> = selected.iter().copied().collect();
    let mut order = selected.to_vec();
    for index in 0..hand_len {
        if !selected_set.contains(&index) {
            order.push(index);
        }
    }
    order
}

/// Discard candidates are the cards not used in the current best play. If the
/// best play uses the whole hand, try discarding the two lowest cards instead.
fn discard_candidates(hand: &[Card], best_indices: &[usize]) -> Vec<Vec<usize>> {
    let used: HashSet<usize> = best_indices.iter().copied().collect();
    let mut pool: Vec<usize> = (0..hand.len())
        .filter(|index| !used.contains(index))
        .collect();

    if pool.is_empty() {
        let mut by_rank: Vec<usize> = (0..hand.len()).collect();
        by_rank.sort_by_key(|index| hand[*index].value);
        pool = by_rank.into_iter().take(2).collect();
    }

    pool.sort_by_key(|index| hand[*index].value);
    pool.truncate(6);

    let mut candidates = Vec::new();
    for count in 1..=pool.len().min(5) {
        for selection in pool.iter().copied().combinations(count) {
            candidates.push(selection);
            if candidates.len() >= 12 {
                return candidates;
            }
        }
    }
    candidates
}

fn best_play_score(game: &Game, hand: &[Card]) -> Option<f64> {
    let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
    let mut best: Option<f64> = None;

    for count in 1..=max_cards {
        for selection in (0..hand.len()).combinations(count) {
            let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
            if let Some(evaluation) = game.calc_score_pure(&cards) {
                if best.is_none_or(|current| evaluation.score > current) {
                    best = Some(evaluation.score);
                }
            }
        }
    }
    best
}

/// Kept for small helper use in tests.
#[allow(dead_code)]
fn score_selection(game: &Game, hand: &[Card], selection: &[usize]) -> Option<f64> {
    let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
    game.calc_score_pure(&cards)
        .map(|evaluation| evaluation.score)
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::{
        card::{Enhancement, Suit, Value},
        config::Config,
        joker::Jokers,
        stage::{Blind, Stage},
    };

    fn game_with(hand: Vec<Card>, jokers: Vec<Jokers>) -> Game {
        let mut config = Config::new();
        config.discards = 0;
        config.plays = 4;
        let mut game = Game::new(config);
        game.stage = Stage::Blind(Blind::Small);
        game.required_score_override = Some(99_999);
        game.available = Available::from_cards(hand.iter().map(|card| (*card, false)).collect());
        game.deck = Deck::new();
        game.jokers = jokers;
        game.effect_registry
            .register_jokers(game.jokers.clone(), &game.clone());
        game
    }

    #[test]
    fn picks_additive_before_multiplier() {
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let jokers = vec![
            Jokers::TheDuo(balatro_rs::joker::TheDuo::default()),
            Jokers::TheJoker(balatro_rs::joker::TheJoker::default()),
        ];
        let game = game_with(vec![king1, king2], jokers);

        let plan = Micro::new().decide(&game);

        assert!(matches!(plan.action, Action::Play));
        assert_eq!(plan.joker_order, Some(vec![1, 0]));
        assert_eq!(plan.play_count, 2);
    }

    #[test]
    fn orders_mult_before_glass() {
        let mut mult = Card::new(Value::King, Suit::Heart);
        mult.enhancement = Some(Enhancement::Mult);
        let mut glass = Card::new(Value::King, Suit::Diamond);
        glass.enhancement = Some(Enhancement::Glass);
        let game = game_with(vec![glass, mult], Vec::new());

        let plan = Micro::new().decide(&game);

        assert!(matches!(plan.action, Action::Play));
        // MULT must score before Glass so the +4 is doubled.
        assert_eq!(plan.fallback_play, vec![1, 0]);
        assert!(plan.hand_order.is_some());
    }
}
