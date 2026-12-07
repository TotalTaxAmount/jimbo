use std::collections::HashSet;
use std::time::Instant;

use balatro_rs::{
    action::Action,
    card::Card,
    deck::Deck,
    game::Game,
    stage::{End, Stage},
};

use super::candidates::{Candidate, CandidateGenerator};
use super::rollout::{self, RootAction, Strategy, Trial, TrialStatus, World};

pub(crate) mod evaluate;
pub(crate) mod roots;

use self::roots::{cash_if_clears, discard_candidates};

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
    let _timer = crate::profile::Timer::new(crate::profile::Metric::EvaluateRoot);
    let mut sim = game.clone();
    crate::profile::clone_root_setup();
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
    crate::profile::clone_registration();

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
    let _timer = crate::profile::Timer::new(crate::profile::Metric::Search);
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
        if game.score + best.evaluation.score >= game.required_score() {
            let mut cash_best: Option<(usize, Candidate)> = None;
            for candidate in generator.top_plays(game, &hand, 2) {
                if let Some(cash) = cash_if_clears(game, &hand, &candidate.indices)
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
        crate::profile::clone_recursive_child();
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
        && let Some(discard) = discard_candidates(&hand, &base, None).into_iter().next()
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
        Stage::PostBlind() => Some(Trial::terminal(
            TrialStatus::Cleared,
            game.money + game.reward,
            rollout::clear_margin(game),
            game.last_score,
        )),
        Stage::End(End::Win) => Some(Trial::terminal(
            TrialStatus::Won,
            game.money + game.reward,
            rollout::clear_margin(game),
            game.last_score,
        )),
        Stage::End(End::Lose) => Some(Trial::terminal(
            TrialStatus::Lost,
            0,
            0.0,
            rollout::progress(game),
        )),
        _ => None,
    }
}

fn better(trial: &Trial, best: Option<&Trial>) -> bool {
    let Some(best) = best else {
        return true;
    };
    if !trial.status.is_complete() {
        return false;
    }
    if !best.status.is_complete() {
        return true;
    }
    if trial.status.is_success() != best.status.is_success() {
        return trial.status.is_success();
    }
    if trial.status.is_success() {
        trial.cash > best.cash || (trial.cash == best.cash && trial.margin > best.margin)
    } else {
        trial.progress > best.progress
    }
}

#[cfg(test)]
mod tests;
