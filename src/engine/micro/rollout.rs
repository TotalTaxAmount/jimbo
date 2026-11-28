use std::collections::HashSet;
use std::time::Instant;

use balatro_rs::{
    action::Action,
    available::Available,
    card::{Card, Enhancement},
    deck::Deck,
    game::Game,
    rank::HandRank,
    stage::Stage,
};
use itertools::Itertools;

use super::CandidateGenerator;

/// How many policy steps (plays/discards) one rollout may take. Farming adds
/// a few plays before the finisher, so leave headroom over the old limit.
const MAX_POLICY_STEPS: usize = 24;

/// A root action to evaluate across sampled worlds.
pub struct RootAction {
    pub play: Option<Vec<Card>>,
    pub discard: Option<Vec<Card>>,
    pub joker_order: Option<Vec<usize>>,
}

/// What the rollout policy should do after the root action.
#[derive(Clone)]
pub(crate) enum Strategy {
    /// Clear the blind as soon as possible.
    Rush,
    /// Play `remaining` deliberately below-target money hands, then clear.
    Farm {
        remaining: usize,
        /// Card ids held for the finisher. Farm hands and kicker discards must
        /// not use them.
        reserve: Vec<usize>,
        /// The finisher's made-hand rank, used to keep the finisher legal
        /// under The Eye and The Mouth.
        finisher_rank: Option<HandRank>,
    },
}

pub struct Trial {
    pub cleared: bool,
    pub cash: usize,
    pub margin: usize,
    pub progress: usize,
}

/// Simulate one root action in one sampled draw-pile order, then continue
/// with the configured strategy until the blind ends.
pub(crate) fn simulate(
    game: &Game,
    action: &RootAction,
    world: &[Card],
    generator: &CandidateGenerator,
    strategy: &Strategy,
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

    policy_loop(&mut sim, generator, strategy, deadline)
}

/// Evaluate a strategy from the current state.
pub(crate) fn policy_value(
    game: &Game,
    generator: &CandidateGenerator,
    strategy: &Strategy,
    seed: u64,
    deadline: Option<Instant>,
) -> Option<Trial> {
    let mut sim = game.clone();
    sim.reseed(seed);
    policy_loop(&mut sim, generator, strategy, deadline)
}

fn policy_loop(
    sim: &mut Game,
    generator: &CandidateGenerator,
    strategy: &Strategy,
    deadline: Option<Instant>,
) -> Option<Trial> {
    let empty: &[usize] = &[];
    let (mut remaining, reserve, finisher_rank) = match strategy {
        Strategy::Rush => (0, empty, None),
        Strategy::Farm {
            remaining,
            reserve,
            finisher_rank,
        } => (*remaining, reserve.as_slice(), *finisher_rank),
    };
    let reserve_ids: HashSet<usize> = reserve.iter().copied().collect();

    for _ in 0..MAX_POLICY_STEPS {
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

                // Farm only while a later hand is available to clear with.
                if remaining > 0
                    && sim.plays > 1
                    && let Some(cards) =
                        best_farm_cards(sim, generator, &hand, &reserve_ids, finisher_rank)
                {
                    select_cards(sim, &cards);
                    if sim.handle_action(Action::Play()).is_err() {
                        return None;
                    }
                    remaining -= 1;
                    continue;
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
                let remaining_score = sim.required_score().saturating_sub(sim.score);
                if best_score < remaining_score as f64 && sim.discards_remaining > 0 {
                    let played_ids: HashSet<usize> = best.iter().map(|card| card.id).collect();
                    let mut kickers: Vec<usize> = (0..hand.len())
                        .filter(|index| {
                            !played_ids.contains(&hand[*index].id)
                                && hand[*index].enhancement != Some(Enhancement::Gold)
                                && !reserve_ids.contains(&hand[*index].id)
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

/// Money-first farm hand that is guaranteed to stay below the target.
fn best_farm_cards(
    game: &Game,
    generator: &CandidateGenerator,
    hand: &[Card],
    reserve: &HashSet<usize>,
    finisher_rank: Option<HandRank>,
) -> Option<Vec<Card>> {
    let candidate = generator.best_farm_play(game, hand, reserve, finisher_rank)?;
    Some(candidate.indices.iter().map(|index| hand[*index]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::{
        card::{Suit, Value},
        config::Config,
        joker::{GoldenTicket, Jokers},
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
        let trial = simulate(
            &game,
            &action,
            &[],
            &CandidateGenerator::new(),
            &Strategy::Rush,
            0,
            None,
        )
        .expect("simulation");

        assert!(trial.cleared);
        // $3 small-blind base + 3 unused hands * $1.
        assert_eq!(trial.cash, 6);
    }

    fn farm_game() -> Game {
        use balatro_rs::joker::Splash;

        let mut cards = vec![
            Card::new(Value::Ten, Suit::Spade),
            Card::new(Value::Jack, Suit::Spade),
            Card::new(Value::Queen, Suit::Spade),
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::Ace, Suit::Spade),
        ];
        for (value, suit) in [
            (Value::Two, Suit::Heart),
            (Value::Three, Suit::Club),
            (Value::Four, Suit::Diamond),
        ] {
            let mut card = Card::new(value, suit);
            card.enhancement = Some(Enhancement::Gold);
            cards.push(card);
        }

        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.required_score_override = Some(100);
        game.plays = 5;
        game.available = Available::from_cards(cards.iter().map(|card| (*card, false)).collect());
        game.deck = Deck::new();
        game.jokers = vec![
            Jokers::GoldenTicket(GoldenTicket::default()),
            Jokers::Splash(Splash::default()),
        ];
        game.register_jokers();
        game
    }

    fn finisher(game: &Game) -> (Vec<usize>, Option<HandRank>) {
        let flush: Vec<usize> = (0..5).collect();
        let hand = game.available.cards();
        let rank = super::super::play_rank(game, &hand, &flush);
        (hand[..5].iter().map(|card| card.id).collect(), rank)
    }

    #[test]
    fn rush_strategy_clears_immediately() {
        let game = farm_game();
        let trial = policy_value(&game, &CandidateGenerator::new(), &Strategy::Rush, 0, None)
            .expect("simulation");

        assert!(trial.cleared);
        // $3 small blind + four unused hands + three held Gold cards ($9).
        assert_eq!(trial.cash, 16);
    }

    #[test]
    fn farm_strategy_plays_a_money_hand_then_clears() {
        let game = farm_game();
        let (reserve, finisher_rank) = finisher(&game);
        let strategy = Strategy::Farm {
            remaining: 1,
            reserve,
            finisher_rank,
        };

        let trial = policy_value(&game, &CandidateGenerator::new(), &strategy, 0, None)
            .expect("simulation");

        assert!(trial.cleared);
        // $3 small blind + three unused hands + $12 from three Golden Ticket
        // procs + $2 interest on the $12. The Gold cards are played, so they
        // are not held at round end.
        assert_eq!(trial.cash, 20);
        assert!(trial.cash > 16);
    }

    #[test]
    fn farm_strategy_never_spends_the_last_hand() {
        let mut game = farm_game();
        game.plays = 2;
        let (reserve, finisher_rank) = finisher(&game);
        // Ask for more farms than the round can afford.
        let strategy = Strategy::Farm {
            remaining: 5,
            reserve,
            finisher_rank,
        };

        let trial = policy_value(&game, &CandidateGenerator::new(), &strategy, 0, None)
            .expect("simulation");

        assert!(trial.cleared);
        // $3 small blind + $12 from three Golden Ticket procs + $2 interest.
        // One farm hand, then the finisher: no unused-hand bonus.
        assert_eq!(trial.cash, 17);
    }
}
