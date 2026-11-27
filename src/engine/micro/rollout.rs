use std::collections::HashSet;
use std::time::Instant;

use balatro_rs::{
    action::Action,
    available::Available,
    card::{Card, Enhancement},
    deck::Deck,
    game::Game,
    stage::Stage,
};
use itertools::Itertools;

/// A root action to evaluate across sampled worlds.
pub struct RootAction {
    pub play: Option<Vec<Card>>,
    pub discard: Option<Vec<Card>>,
    pub joker_order: Option<Vec<usize>>,
}

pub struct Trial {
    pub cleared: bool,
    pub cash: usize,
    pub margin: usize,
    pub progress: usize,
}

/// Simulate one root action in one sampled draw-pile order, then continue
/// with a greedy "play the best expected hand" policy until the blind ends.
pub fn simulate(
    game: &Game,
    action: &RootAction,
    world: &[Card],
    seed: u64,
    deadline: Option<Instant>,
) -> Option<Trial> {
    let mut sim = game.clone();
    sim.deck = Deck::from_cards(world.to_vec());
    sim.reseed(seed);

    if let Some(order) = &action.joker_order {
        sim.jokers = order
            .iter()
            .map(|index| game.jokers[*index].clone())
            .collect();
    }
    sim.register_jokers();

    if let Some(cards) = &action.play {
        select_cards(&mut sim, cards);
        sim.handle_action(Action::Play()).ok()?;
    } else if let Some(cards) = &action.discard {
        select_cards(&mut sim, cards);
        sim.handle_action(Action::Discard()).ok()?;
    } else {
        return None;
    }

    policy_loop(&mut sim, deadline)
}

/// Evaluate the greedy policy from the current state.
pub(crate) fn policy_value(game: &Game, seed: u64, deadline: Option<Instant>) -> Option<Trial> {
    let mut sim = game.clone();
    sim.reseed(seed);
    policy_loop(&mut sim, deadline)
}

fn policy_loop(sim: &mut Game, deadline: Option<Instant>) -> Option<Trial> {
    for _ in 0..12 {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return None;
        }
        match sim.stage {
            Stage::PostBlind() => {
                let cash = sim.money + sim.reward;
                let margin = sim.last_score.saturating_sub(sim.required_score());
                return Some(Trial {
                    cleared: true,
                    cash,
                    margin,
                    progress: sim.last_score,
                });
            }
            Stage::End(_) => {
                return Some(Trial {
                    cleared: false,
                    cash: 0,
                    margin: 0,
                    progress: sim.last_score.max(sim.score),
                });
            }
            Stage::Blind(_) => {
                if sim.plays == 0 {
                    return Some(Trial {
                        cleared: false,
                        cash: 0,
                        margin: 0,
                        progress: sim.last_score.max(sim.score),
                    });
                }

                let hand = sim.available.cards();
                if hand.is_empty() {
                    return Some(Trial {
                        cleared: false,
                        cash: 0,
                        margin: 0,
                        progress: sim.last_score.max(sim.score),
                    });
                }

                if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                    return None;
                }
                let Some((best, best_score)) = best_play(sim, &hand) else {
                    return Some(Trial {
                        cleared: false,
                        cash: 0,
                        margin: 0,
                        progress: sim.last_score.max(sim.score),
                    });
                };

                // If the current hand cannot clear, preserve the made-hand
                // cards and discard the kickers. This models the real value of
                // using discards to save a hand (and the unused-hand bonus).
                let remaining = sim.required_score().saturating_sub(sim.score);
                if best_score < remaining as f64 && sim.discards_remaining > 0 {
                    let played_ids: HashSet<usize> = best.iter().map(|card| card.id).collect();
                    let mut kickers: Vec<usize> = (0..hand.len())
                        .filter(|index| {
                            !played_ids.contains(&hand[*index].id)
                                && hand[*index].enhancement != Some(Enhancement::Gold)
                        })
                        .collect();
                    kickers.truncate(5);

                    if !kickers.is_empty() {
                        let cards: Vec<Card> = kickers.iter().map(|index| hand[*index]).collect();
                        select_cards(sim, &cards);
                        if sim.handle_action(Action::Discard()).is_err() {
                            return None;
                        }
                        continue;
                    }
                }

                select_cards(sim, &best);
                sim.handle_action(Action::Play()).ok()?;
            }
            _ => {
                return Some(Trial {
                    cleared: false,
                    cash: 0,
                    margin: 0,
                    progress: sim.last_score.max(sim.score),
                });
            }
        }
    }

    Some(Trial {
        cleared: false,
        cash: 0,
        margin: 0,
        progress: sim.last_score.max(sim.score),
    })
}

pub(crate) fn select_cards(game: &mut Game, selected: &[Card]) {
    let selected_ids: HashSet<usize> = selected.iter().map(|card| card.id).collect();
    let mut cards: Vec<(Card, bool)> = selected.iter().map(|card| (*card, true)).collect();
    for card in game.available.cards() {
        if !selected_ids.contains(&card.id) {
            cards.push((card, false));
        }
    }
    game.available = Available::from_cards(cards);
}

/// Greedy rollout policy: play the subset with the highest expected score.
fn best_play(game: &Game, hand: &[Card]) -> Option<(Vec<Card>, f64)> {
    let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
    let mut best: Option<(f64, Vec<Card>)> = None;

    for count in 1..=max_cards {
        for selection in (0..hand.len()).combinations(count) {
            let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
            if let Some(evaluation) = game.calc_score_pure_summary(&cards)
                && best
                    .as_ref()
                    .is_none_or(|(score, _)| evaluation.score > *score)
            {
                best = Some((evaluation.score, cards));
            }
        }
    }

    best.map(|(score, cards)| (cards, score))
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::{
        card::{Suit, Value},
        config::Config,
        stage::{Blind, Stage},
    };

    #[test]
    fn simulate_clearing_play_pays_cash_out() {
        let card = Card::new(Value::Ace, Suit::Heart);
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.required_score_override = Some(10);
        game.available = Available::from_cards(vec![(card, false)]);
        game.deck = Deck::new();

        let action = RootAction {
            play: Some(vec![card]),
            discard: None,
            joker_order: None,
        };
        let trial = simulate(&game, &action, &[], 0, None).expect("simulation");

        assert!(trial.cleared);
        // $3 small-blind base + 3 unused hands * $1.
        assert_eq!(trial.cash, 6);
    }
}
