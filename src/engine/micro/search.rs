use std::collections::HashSet;
use std::time::Instant;

use balatro_rs::{action::Action, card::Card, deck::Deck, game::Game, stage::Stage};

use super::rollout::{self, RootAction, Strategy, Trial, World};
use super::{Candidate, CandidateGenerator, discard_candidates};

/// Evaluate a root action with a one-ply recursive expectimax: after the
/// root's draw, the next decision is chosen by lookahead rather than a fixed
/// greedy policy. Depth 0 falls back to the greedy rollout policy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_root(
    game: &Game,
    action: &RootAction,
    world: &World,
    generator: &CandidateGenerator,
    strategy: &Strategy,
    depth: usize,
    deadline: Option<Instant>,
    seed: u64,
) -> Option<Trial> {
    let mut sim = game.clone();
    sim.deck = Deck::from_cards(world.deck.clone());
    if let Some(hand) = &world.hand {
        sim.available = balatro_rs::available::Available::from_cards(
            hand.iter().map(|card| (*card, false)).collect(),
        );
    }
    sim.reseed(seed);

    if let Some(order) = &action.joker_order {
        sim.jokers = order
            .iter()
            .map(|index| game.jokers[*index].clone())
            .collect();
    }
    // A sampled Joker permutation (Amber Acorn) supersedes any order: the true
    // lineup order is hidden and must not leak into the rollout.
    if let Some(jokers) = &world.jokers {
        sim.jokers = jokers.clone();
    }
    // Blueprint/Brainstorm resolve their copied effects by joker position at
    // registration time, so a permuted lineup needs a fresh registry. This
    // also gives each rollout its own effect instances.
    sim.register_jokers();

    if !apply_action(&mut sim, action, world.hand.as_deref()) {
        return None;
    }

    // A farm plan is a fixed sequence, so evaluate it with the strategy
    // rollout instead of letting recursive lookahead clear early.
    if matches!(strategy, Strategy::Farm { .. }) {
        return rollout::policy_value(&sim, generator, strategy, seed, deadline);
    }

    search(&mut sim, depth, generator, strategy, deadline, seed)
}

fn search(
    game: &mut Game,
    depth: usize,
    generator: &CandidateGenerator,
    strategy: &Strategy,
    deadline: Option<Instant>,
    seed: u64,
) -> Option<Trial> {
    if let Some(trial) = terminal(game) {
        return Some(trial);
    }
    if depth == 0 || deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return rollout::policy_value(game, generator, strategy, seed, deadline);
    }

    // Exact endgame: the last hand, with no discard left to improve it.
    if game.plays == 1 && game.discards_remaining == 0 {
        let hand = game.available.cards();
        if hand.is_empty() {
            return rollout::policy_value(game, generator, strategy, seed, deadline);
        }
        let best = generator.top_play_unordered(game, &hand)?;
        let best = generator.order_candidate(game, &hand, &best);
        let mut chosen = best.clone();

        // Once a clear is reachable, prefer the play that pays the most cash.
        if game.score as f64 + best.evaluation.score >= game.required_score() as f64 {
            let mut cash_best: Option<(usize, Candidate)> = None;
            for candidate in generator.top_plays(game, &hand, 2) {
                if let Some(cash) = super::cash_if_clears(game, &hand, &candidate.indices)
                    && cash_best
                        .as_ref()
                        .is_none_or(|(best_cash, _)| cash > *best_cash)
                {
                    cash_best = Some((cash, candidate));
                }
            }
            if let Some((_, candidate)) = cash_best {
                chosen = candidate;
            }
        }

        let cards: Vec<Card> = chosen.indices.iter().map(|index| hand[*index]).collect();
        rollout::select_cards(game, &cards);
        game.handle_action(Action::Play()).ok()?;
        return search(game, 0, generator, strategy, deadline, seed);
    }

    let actions = next_actions(game, generator);
    if actions.is_empty() {
        return rollout::policy_value(game, generator, strategy, seed, deadline);
    }

    let mut best: Option<Trial> = None;
    for action in actions {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            break;
        }
        let mut sim = game.clone();
        if !apply_action(&mut sim, &action, None) {
            continue;
        }
        let Some(trial) = search(&mut sim, depth - 1, generator, strategy, deadline, seed) else {
            continue;
        };
        if better(&trial, best.as_ref()) {
            best = Some(trial);
        }
    }

    best.or_else(|| {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            None
        } else {
            rollout::policy_value(game, generator, strategy, seed, deadline)
        }
    })
}

/// Small decision set at a recursive node: best-score play, best-money play,
/// and the largest kicker discard.
fn next_actions(game: &Game, generator: &CandidateGenerator) -> Vec<RootAction> {
    let hand = game.available.cards();
    if hand.is_empty() {
        return Vec::new();
    }

    let analysis = generator.analyze_plays(game, &hand);
    let mut actions = Vec::new();
    let mut seen: HashSet<(u8, Vec<usize>)> = HashSet::new();
    let mut base: Option<Vec<usize>> = None;

    if let Some(stat) = &analysis.best_score {
        // Recursive nodes use hand order. Exact card ordering belongs to the
        // final decision; doing a full permutation search at every rollout
        // node dominated depth-2 cost.
        base = Some(stat.indices.clone());
        push_play(&mut actions, &mut seen, &stat.indices, &hand);
    }
    if let Some(stat) = &analysis.best_money {
        // The score action above gets an exact card order. The money action
        // is a recursive rollout candidate, so hand order is enough; ordering
        // it here cost another full permutation search at every node.
        push_play(&mut actions, &mut seen, &stat.indices, &hand);
    }

    // Repeat the previous hand rank, then the best other ranks. These are
    // deliberate setup actions for history-dependent effects.
    if let Some(last) = game.last_hand_rank()
        && let Some((_, stat)) = analysis.by_rank.iter().find(|(rank, _)| *rank == last)
    {
        push_play(&mut actions, &mut seen, &stat.indices, &hand);
    }
    for (_, stat) in analysis
        .by_rank
        .iter()
        .take(generator.next_rank_actions() + 1)
    {
        push_play(&mut actions, &mut seen, &stat.indices, &hand);
    }

    if let Some(base) = base
        && game.discards_remaining > 0
        && !game.deck.cards().is_empty()
        && let Some(discard) = discard_candidates(&hand, &base).into_iter().next()
    {
        let mut key = discard.clone();
        key.sort_unstable();
        if seen.insert((1, key)) {
            let cards: Vec<Card> = discard.iter().map(|index| hand[*index]).collect();
            actions.push(RootAction {
                play: None,
                discard: Some(cards),
                play_indices: None,
                discard_indices: Some(discard.clone()),
                joker_order: None,
            });
        }
    }

    actions.truncate(6);
    actions
}

fn push_play(
    actions: &mut Vec<RootAction>,
    seen: &mut HashSet<(u8, Vec<usize>)>,
    indices: &[usize],
    hand: &[Card],
) {
    let mut key = indices.to_vec();
    key.sort_unstable();
    if !seen.insert((0, key)) {
        return;
    }
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    actions.push(RootAction {
        play: Some(cards),
        discard: None,
        play_indices: Some(indices.to_vec()),
        discard_indices: None,
        joker_order: None,
    });
}

fn apply_action(game: &mut Game, action: &RootAction, hand: Option<&[Card]>) -> bool {
    match action.resolve(hand) {
        Some(rollout::Resolved::Play(cards)) => {
            rollout::select_cards(game, &cards);
            game.handle_action(Action::Play()).is_ok()
        }
        Some(rollout::Resolved::Discard(cards)) => {
            rollout::select_cards(game, &cards);
            game.handle_action(Action::Discard()).is_ok()
        }
        None => false,
    }
}

fn terminal(game: &Game) -> Option<Trial> {
    match game.stage {
        Stage::PostBlind() => Some(Trial {
            cleared: true,
            cash: game.money + game.reward,
            margin: game.last_score.saturating_sub(game.required_score()),
            progress: game.last_score,
        }),
        Stage::End(_) => Some(Trial {
            cleared: false,
            cash: 0,
            margin: 0,
            progress: game.last_score.max(game.score),
        }),
        _ => None,
    }
}

fn better(trial: &Trial, best: Option<&Trial>) -> bool {
    let Some(best) = best else {
        return true;
    };
    if trial.cleared != best.cleared {
        return trial.cleared;
    }
    if trial.cleared {
        trial.cash > best.cash || (trial.cash == best.cash && trial.margin > best.margin)
    } else {
        trial.progress > best.progress
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::{
        available::Available,
        card::{Enhancement, Suit, Value},
        config::Config,
        hand::SelectHand,
        rank::HandRank,
        stage::{Blind, Stage},
    };
    use itertools::Itertools;

    fn pair_game(plays: usize) -> Game {
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.plays = plays;
        game.required_score_override = Some(10);
        game.available = Available::from_cards(vec![(king1, false), (king2, false)]);
        game.deck = Deck::new();
        game
    }

    #[test]
    fn exact_last_hand_pays_its_cash_out() {
        let game = pair_game(1);
        let hand = game.available.cards();
        let generator = CandidateGenerator::new();
        let action = RootAction {
            play: Some(hand.clone()),
            discard: None,
            play_indices: Some((0..hand.len()).collect()),
            discard_indices: None,
            joker_order: None,
        };

        let trial = evaluate_root(
            &game,
            &action,
            &World {
                hand: None,
                jokers: None,
                deck: Vec::new(),
            },
            &generator,
            &Strategy::Rush,
            1,
            Some(Instant::now() + std::time::Duration::from_secs(1)),
            0,
        )
        .expect("simulation");

        assert!(trial.cleared);
        // $3 small-blind base, zero unused hands.
        assert_eq!(trial.cash, 3);
    }

    #[test]
    fn one_unused_hand_adds_a_dollar() {
        let game = pair_game(2);
        let hand = game.available.cards();
        let generator = CandidateGenerator::new();
        let action = RootAction {
            play: Some(hand.clone()),
            discard: None,
            play_indices: Some((0..hand.len()).collect()),
            discard_indices: None,
            joker_order: None,
        };

        let trial = evaluate_root(
            &game,
            &action,
            &World {
                hand: None,
                jokers: None,
                deck: Vec::new(),
            },
            &generator,
            &Strategy::Rush,
            1,
            Some(Instant::now() + std::time::Duration::from_secs(1)),
            0,
        )
        .expect("simulation");

        assert!(trial.cleared);
        // $3 small-blind base + one unused hand.
        assert_eq!(trial.cash, 4);
    }

    #[test]
    fn reordered_jokers_rebuild_cached_effects() {
        use balatro_rs::joker::{Blueprint, Jokers, Seltzer};

        let mut game = pair_game(4);
        let mut blueprint = Jokers::Blueprint(Blueprint::default());
        blueprint.set_instance_id(1);
        let mut seltzer = Jokers::Seltzer(Seltzer::default());
        seltzer.set_instance_id(2);
        let mut state = seltzer.state();
        state.counter = 1.0;
        seltzer.set_state(state);
        game.jokers = vec![blueprint, seltzer];
        game.register_jokers();

        let card = game.available.cards()[0];
        let action = RootAction {
            play: Some(vec![card]),
            discard: None,
            play_indices: Some(vec![0]),
            discard_indices: None,
            joker_order: Some(vec![1, 0]),
        };
        let trial = evaluate_root(
            &game,
            &action,
            &World {
                hand: None,
                jokers: None,
                deck: Vec::new(),
            },
            &CandidateGenerator::new(),
            &Strategy::Rush,
            0,
            Some(Instant::now() + std::time::Duration::from_secs(1)),
            0,
        )
        .expect("simulation");

        // Ground truth: the permuted lineup registered from scratch. With
        // Blueprint last it copies nothing, so only Seltzer retriggers.
        let mut permuted = game.clone();
        permuted.jokers = vec![game.jokers[1].clone(), game.jokers[0].clone()];
        permuted.register_jokers();
        let expected = permuted.calc_score_pure(&[card]).expect("score");

        assert_eq!(trial.progress, expected.score as usize);
    }

    #[test]
    fn recursive_actions_order_the_chosen_play() {
        let mut mult = Card::new(Value::King, Suit::Heart);
        mult.enhancement = Some(Enhancement::Mult);
        let mut glass = Card::new(Value::King, Suit::Diamond);
        glass.enhancement = Some(Enhancement::Glass);

        let mut game = pair_game(4);
        game.available = Available::from_cards(vec![(mult, false), (glass, false)]);

        let actions = next_actions(&game, &CandidateGenerator::new());
        let play = actions
            .first()
            .and_then(|action| action.play.as_ref())
            .expect("a play action");

        let chosen = game.calc_score_pure(play).expect("score").score;
        let best_possible = [mult, glass]
            .iter()
            .permutations(2)
            .filter_map(|order| {
                let cards: Vec<Card> = order.into_iter().copied().collect();
                game.calc_score_pure(&cards)
                    .map(|evaluation| evaluation.score)
            })
            .fold(f64::MIN, f64::max);

        assert_eq!(chosen, best_possible);
    }

    #[test]
    fn recursive_actions_include_the_last_hand_rank() {
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let mut game = pair_game(4);
        game.available = Available::from_cards(vec![(king1, false), (king2, false)]);
        let pair = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        game.calc_score(pair);
        assert_eq!(game.last_hand_rank(), Some(HandRank::OnePair));

        // A flush outscores the pair, but the pair is the repeat action.
        let cards = [
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Heart),
            Card::new(Value::Jack, Suit::Heart),
            Card::new(Value::Nine, Suit::Heart),
        ];
        game.available = Available::from_cards(cards.iter().map(|card| (*card, false)).collect());

        let actions = next_actions(&game, &CandidateGenerator::new());
        let hand = game.available.cards();
        let repeats_pair = actions
            .iter()
            .filter_map(|action| action.play.as_ref())
            .any(|played| {
                let indices: Vec<usize> = played
                    .iter()
                    .filter_map(|card| hand.iter().position(|candidate| candidate.id == card.id))
                    .collect();
                super::super::play_rank(&game, &hand, &indices) == Some(HandRank::OnePair)
            });

        assert!(repeats_pair);
    }
}
