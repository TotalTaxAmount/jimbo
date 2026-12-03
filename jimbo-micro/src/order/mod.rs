//! Card and Joker ordering plus the joint card/Joker configuration search.

use std::collections::HashSet;
use std::time::Instant;

use balatro_rs::{
    card::Card,
    game::{Game, ScoreEvaluation},
    hand::{MadeHand, SelectHand},
    rank::HandRank,
};
use itertools::Itertools;
use log::{debug, info};
use rayon::prelude::*;

use super::candidates::{CandidateGenerator, compare_scores};
use super::worlds::{ScoringWorlds, joker_order_is_hidden};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrderGoal {
    /// Maximise the immediate score.
    Score,
    /// Maximise immediate money, then score.
    Money,
    /// Maximise cash at the end of the blind, then score.
    Cash,
}

#[derive(Clone)]
pub(crate) struct OrderSample {
    score: f64,
    money: f64,
    cash: Option<usize>,
    evaluation: ScoreEvaluation,
}

#[derive(Clone)]
pub(crate) struct OrderChoice {
    pub(crate) order: Option<Vec<usize>>,
    pub(crate) evaluation: ScoreEvaluation,
    pub(crate) cash: Option<usize>,
}

/// Hand classification for one unordered play set, reused across the card
/// permutations of that set and across Joker orders.
///
/// Classification (`best_hand_with_rules`) depends on the selected card set,
/// not its order, with two Four Fingers exceptions: a 4-card straight with a
/// duplicated rank and a flush group tie can both pick a different card
/// instance depending on input order. Those hands fall back to classifying
/// each permutation.
///
/// Scoring itself walks `MadeHand` in play order, so [`Self::reordered`]
/// rebuilds the made/scored card vectors in the permutation's order while
/// keeping the cached rank and scoring-card ids. The result is identical to
/// classifying the permuted cards directly.
struct MadeHandTemplate {
    rank: HandRank,
    scored_ids: Vec<usize>,
}

impl MadeHandTemplate {
    fn new(game: &Game, cards: &[Card]) -> Option<Self> {
        let rules = game.hand_rules();
        // Four Fingers' 4-card straight/flush paths can select a duplicate-rank
        // card instance by scan order. Keep the original per-permutation
        // classification for those lineups.
        if rules.four_fingers {
            return None;
        }
        let made = SelectHand::new(cards.to_vec())
            .best_hand_with_rules(rules)
            .ok()?;
        Some(Self {
            rank: made.rank,
            scored_ids: made
                .scored_cards(false)
                .iter()
                .map(|card| card.id)
                .collect(),
        })
    }

    fn reordered(&self, played: &[Card]) -> MadeHand {
        let hand = played
            .iter()
            .filter(|card| self.scored_ids.contains(&card.id))
            .cloned()
            .collect();
        MadeHand {
            hand: SelectHand::new(hand),
            rank: self.rank,
            all: played.to_vec(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct JointStats {
    pub(crate) jokers: usize,
    pub(crate) cards: usize,
    pub(crate) approximate: bool,
    pub(crate) starts: usize,
    pub(crate) polish_passes: usize,
    pub(crate) evaluations: usize,
    pub(crate) budget_hit: bool,
}

struct JointContext<'a> {
    game: &'a Game,
    hand: &'a [Card],
    indices: &'a [usize],
    goal: OrderGoal,
    deadline: Option<Instant>,
}

#[derive(Clone)]
pub(crate) struct JointChoice {
    pub(crate) indices: Vec<usize>,
    pub(crate) order: Option<Vec<usize>>,
    pub(crate) evaluation: ScoreEvaluation,
    pub(crate) cash: Option<usize>,
    pub(crate) stats: JointStats,
}

struct OrderSearch<'a> {
    game: &'a Game,
    hand: &'a [Card],
    indices: &'a [usize],
    goal: OrderGoal,
    deadline: Option<Instant>,
}

impl CandidateGenerator {
    pub(crate) fn best_card_order(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        current: ScoreEvaluation,
        worlds: Option<&ScoringWorlds>,
    ) -> (Vec<usize>, ScoreEvaluation) {
        let _timer = crate::profile::Timer::new(crate::profile::Metric::Order);
        if indices.len() <= 1 {
            return (indices.to_vec(), current);
        }

        let mut best_indices = indices.to_vec();
        let mut best = current;
        let mut cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
        let made = MadeHandTemplate::new(game, &cards);
        // With belief worlds, `current` is already the aggregate, so compare
        // permutations against the representative world's own baseline and
        // aggregate the winning order afterwards.
        if worlds.is_some()
            && let Some(evaluation) = self.score_played_cards(game, &cards, made.as_ref())
        {
            best = evaluation;
        }
        for permutation in indices.iter().permutations(indices.len()) {
            if permutation
                .iter()
                .map(|index| **index)
                .eq(indices.iter().copied())
            {
                continue;
            }
            cards.clear();
            cards.extend(permutation.iter().map(|index| hand[**index]));
            if let Some(evaluation) = self.score_played_cards(game, &cards, made.as_ref())
                && compare_scores(&evaluation, &best).is_lt()
            {
                best = evaluation;
                best_indices = permutation.iter().map(|index| **index).collect();
            }
        }
        if let Some(worlds) = worlds
            && let Some((evaluation, _)) = worlds.aggregate_play(&best_indices, None, true)
        {
            best = evaluation;
        }
        (best_indices, best)
    }
    #[cfg(test)]
    pub(crate) fn best_play_order_from(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        goal: OrderGoal,
        seed: Option<&[usize]>,
    ) -> Option<OrderChoice> {
        self.best_play_order_until(game, hand, indices, goal, seed, None)
    }

    fn best_play_order_until(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        goal: OrderGoal,
        seed: Option<&[usize]>,
        deadline: Option<Instant>,
    ) -> Option<OrderChoice> {
        let budget_deadline = self.order_budget.map(|budget| Instant::now() + budget);
        let deadline = match (budget_deadline, deadline) {
            (Some(budget), Some(joint)) => Some(budget.min(joint)),
            (Some(budget), None) => Some(budget),
            (None, Some(joint)) => Some(joint),
            (None, None) => None,
        };
        let search = OrderSearch {
            game,
            hand,
            indices,
            goal,
            deadline,
        };
        let count = search.game.jokers.len();
        let baseline =
            self.sample_order(search.game, search.hand, search.indices, None, search.goal);
        let mut best: Option<(Option<Vec<usize>>, OrderSample)> =
            baseline.map(|sample| (None, sample));
        let expired = || {
            search
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
        };

        if count > 1 {
            if count <= self.order_exact_limit {
                let permutations: Vec<Vec<usize>> = (0..count)
                    .permutations(count)
                    .filter(|permutation| {
                        !permutation
                            .iter()
                            .enumerate()
                            .all(|(index, value)| index == *value)
                    })
                    .collect();
                let evaluate = |permutation: &Vec<usize>| {
                    if expired() {
                        return None;
                    }
                    self.sample_order(
                        search.game,
                        search.hand,
                        search.indices,
                        Some(permutation),
                        search.goal,
                    )
                };
                let samples: Vec<Option<OrderSample>> = if self.can_parallelize(permutations.len())
                {
                    permutations.par_iter().map(evaluate).collect()
                } else {
                    permutations.iter().map(evaluate).collect()
                };
                for (permutation, sample) in permutations.into_iter().zip(samples) {
                    let Some(sample) = sample else {
                        continue;
                    };
                    if best
                        .as_ref()
                        .is_none_or(|(_, current)| sample_better(search.goal, &sample, current))
                    {
                        best = Some((Some(permutation), sample));
                    }
                }
            } else {
                best = self.local_order_search(&search, seed, best);
            }
        }

        best.map(|(order, sample)| OrderChoice {
            order,
            evaluation: sample.evaluation,
            cash: sample.cash,
        })
    }
    /// Beam search over single-joker moves for lineups too large to permute.
    /// Seeds from the live order, its reverse, and the caller's order.
    fn local_order_search(
        &self,
        search: &OrderSearch<'_>,
        seed: Option<&[usize]>,
        mut best: Option<(Option<Vec<usize>>, OrderSample)>,
    ) -> Option<(Option<Vec<usize>>, OrderSample)> {
        const BEAM_WIDTH: usize = 8;
        const MAX_PASSES: usize = 4;

        let count = search.game.jokers.len();
        let expired = || {
            search
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
        };

        let live: Vec<usize> = (0..count).collect();
        let mut reversed = live.clone();
        reversed.reverse();
        let mut seeds = vec![live, reversed];
        if let Some(seed) = seed
            && seed.len() == count
        {
            seeds.push(seed.to_vec());
        }

        let mut seen: HashSet<Vec<usize>> = HashSet::new();
        let mut beam: Vec<(Vec<usize>, OrderSample)> = Vec::new();
        for order in seeds {
            if !seen.insert(order.clone()) {
                continue;
            }
            if let Some(sample) = self.sample_order(
                search.game,
                search.hand,
                search.indices,
                Some(&order),
                search.goal,
            ) {
                beam.push((order, sample));
            }
        }
        sort_beam(search.goal, &mut beam);
        beam.truncate(BEAM_WIDTH);

        for (order, sample) in &beam {
            if best
                .as_ref()
                .is_none_or(|(_, current)| sample_better(search.goal, sample, current))
            {
                best = Some((Some(order.clone()), sample.clone()));
            }
        }

        for _ in 0..MAX_PASSES {
            if expired() {
                break;
            }
            let mut neighbors: Vec<Vec<usize>> = Vec::new();
            let mut next_seen: HashSet<Vec<usize>> = HashSet::new();
            for (order, _) in &beam {
                for from in 0..count {
                    for to in 0..count {
                        if from == to {
                            continue;
                        }
                        let mut neighbor = order.clone();
                        let joker = neighbor.remove(from);
                        neighbor.insert(to, joker);
                        if next_seen.insert(neighbor.clone()) {
                            neighbors.push(neighbor);
                        }
                    }
                }
            }
            if neighbors.is_empty() {
                break;
            }

            let evaluate = |order: &Vec<usize>| {
                if expired() {
                    return None;
                }
                self.sample_order(
                    search.game,
                    search.hand,
                    search.indices,
                    Some(order),
                    search.goal,
                )
            };
            let samples: Vec<Option<OrderSample>> = if self.can_parallelize(neighbors.len()) {
                neighbors.par_iter().map(evaluate).collect()
            } else {
                neighbors.iter().map(evaluate).collect()
            };

            let mut next: Vec<(Vec<usize>, OrderSample)> = Vec::new();
            for (neighbor, sample) in neighbors.into_iter().zip(samples) {
                let Some(sample) = sample else {
                    continue;
                };
                if best
                    .as_ref()
                    .is_none_or(|(_, current)| sample_better(search.goal, &sample, current))
                {
                    best = Some((Some(neighbor.clone()), sample.clone()));
                }
                next.push((neighbor, sample));
            }

            if next.is_empty() {
                break;
            }
            sort_beam(search.goal, &mut next);
            next.truncate(BEAM_WIDTH);
            beam = next;
        }

        best
    }
    /// Jointly choose the card order and joker order for one play subset.
    /// Exact up to `joint_exact_jokers`; multi-start coordinate ascent plus a
    /// joint neighbourhood polish above that.
    #[cfg(test)]
    pub(crate) fn best_play_configuration(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        goal: OrderGoal,
        seed: Option<&[usize]>,
    ) -> Option<JointChoice> {
        self.best_play_configuration_until(
            game,
            hand,
            indices,
            goal,
            seed,
            None,
            self.joint_max_evals,
        )
    }

    /// [`best_play_configuration`] with a decision-level deadline. Live play
    /// passes one shared deadline so joint searches across the decision cannot
    /// each spend a full `joint_budget`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn best_play_configuration_until(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        goal: OrderGoal,
        seed: Option<&[usize]>,
        outer_deadline: Option<Instant>,
        max_evals: Option<usize>,
    ) -> Option<JointChoice> {
        let _timer = crate::profile::Timer::new(crate::profile::Metric::Joint);
        if joker_order_is_hidden(game) {
            // Amber Acorn: every Joker position is equally likely, so there is
            // no order to maximise. Keep the card order optimisation (cards
            // are visible) and never return a Joker order.
            let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
            crate::profile::score_calls();
            let current = game.calc_score_pure_summary(&cards)?;
            let (indices, _) = self.best_card_order(game, hand, indices, current, None);
            let cards_len = indices.len();
            let sample = self.sample_order(game, hand, &indices, None, goal)?;
            return Some(JointChoice {
                indices,
                order: None,
                evaluation: sample.evaluation,
                cash: sample.cash,
                stats: JointStats {
                    jokers: game.jokers.len(),
                    cards: cards_len,
                    approximate: false,
                    starts: 0,
                    polish_passes: 0,
                    evaluations: 0,
                    budget_hit: false,
                },
            });
        }
        let jokers = game.jokers.len();
        let deadline = match (
            self.joint_budget.map(|budget| Instant::now() + budget),
            outer_deadline,
        ) {
            (Some(inner), Some(outer)) => Some(inner.min(outer)),
            (Some(inner), None) => Some(inner),
            (None, Some(outer)) => Some(outer),
            (None, None) => None,
        };
        if indices.len() <= 1 {
            let choice = self.best_play_order_until(game, hand, indices, goal, seed, deadline)?;
            let stats = JointStats {
                jokers,
                cards: 1,
                approximate: jokers > self.order_exact_limit,
                starts: 1,
                polish_passes: 0,
                evaluations: 0,
                budget_hit: false,
            };
            return Some(JointChoice {
                indices: indices.to_vec(),
                order: choice.order,
                evaluation: choice.evaluation,
                cash: choice.cash,
                stats,
            });
        }

        let exact = jokers <= self.joint_exact_jokers;
        let result = if exact {
            self.exact_joint_search(game, hand, indices, goal, deadline, max_evals)
        } else {
            self.alternating_joint_search(game, hand, indices, goal, deadline, seed)
        };
        if let Some(choice) = &result {
            debug!(
                "joint: cards={} jokers={} exact={} starts={} polish={} evals={} budget_hit={}",
                choice.stats.cards,
                choice.stats.jokers,
                !choice.stats.approximate,
                choice.stats.starts,
                choice.stats.polish_passes,
                choice.stats.evaluations,
                choice.stats.budget_hit
            );
        }
        result
    }
    fn exact_joint_search(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        goal: OrderGoal,
        deadline: Option<Instant>,
        max_evals: Option<usize>,
    ) -> Option<JointChoice> {
        let expired = || deadline.is_some_and(|deadline| Instant::now() >= deadline);
        let count = game.jokers.len();
        let cards_len = indices.len();

        // Classify the selected set once. Scoring still rebuilds the made
        // hand's card order per permutation, but never reclassifies.
        let baseline_cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
        let made = MadeHandTemplate::new(game, &baseline_cards);

        // The live joker order is the baseline. Each other joker order is an
        // independent task; per-order bests are reduced in permutation order
        // so parallel and serial runs pick the same winner.
        let baseline = {
            let mut variant = game.clone();
            self.sample_played_cards(&mut variant, &baseline_cards, made.as_ref(), goal)
        };
        let mut best: Option<(Vec<usize>, Option<Vec<usize>>, OrderSample)> =
            baseline.map(|sample| (indices.to_vec(), None, sample));
        let mut evals = usize::from(best.is_some());
        let mut budget_hit = false;

        let mut orders: Vec<Vec<usize>> = (0..count)
            .permutations(count)
            .filter(|order| {
                !order
                    .iter()
                    .enumerate()
                    .all(|(index, value)| index == *value)
            })
            .collect();

        // Deterministic work cap for bench/replay. Truncating joker orders
        // keeps the prefix stable across runs and thread counts.
        let mut capped = false;
        if let Some(max_evals) = max_evals {
            let per_order: usize = (1..=cards_len).product();
            let baseline_evals = usize::from(best.is_some());
            let remaining = max_evals.saturating_sub(baseline_evals);
            let max_orders = (remaining / per_order.max(1)).max(usize::from(remaining > 0));
            if orders.len() > max_orders {
                orders.truncate(max_orders);
                capped = true;
            }
        }
        budget_hit |= capped;

        // One scratch Game per Rayon worker instead of one clone per order.
        // Scoring only reads the game and `register_jokers` rebuilds all
        // cached effects. We mutate the joker vector and reset it per order;
        // `held_gold_money` takes `&mut self` but its trigger callbacks are
        // read-only (Mime), so no other state carries between orders.
        let evaluate_order = |scratch: &mut Game, order: &Vec<usize>| {
            if expired() {
                return (None, 0usize, true);
            }
            for (slot, index) in order.iter().enumerate() {
                scratch.jokers[slot] = game.jokers[*index].clone();
            }
            scratch.register_jokers();
            let mut local_best: Option<(Vec<usize>, OrderSample)> = None;
            let mut local_evals = 0usize;
            let mut local_budget_hit = false;
            let mut cards: Vec<Card> = Vec::with_capacity(cards_len);
            for permutation in indices.iter().permutations(cards_len) {
                if expired() {
                    local_budget_hit = true;
                    break;
                }
                cards.clear();
                cards.extend(permutation.iter().map(|index| hand[**index]));
                let Some(sample) = self.sample_played_cards(scratch, &cards, made.as_ref(), goal)
                else {
                    continue;
                };
                local_evals += 1;
                if local_best
                    .as_ref()
                    .is_none_or(|(_, current)| sample_better(goal, &sample, current))
                {
                    local_best = Some((permutation.iter().map(|index| **index).collect(), sample));
                }
            }
            (local_best, local_evals, local_budget_hit)
        };

        let results: Vec<_> = if self.can_parallelize(orders.len()) {
            orders
                .par_iter()
                .map_init(
                    || game.clone(),
                    |scratch, order| evaluate_order(scratch, order),
                )
                .collect()
        } else {
            let mut scratch = game.clone();
            orders
                .iter()
                .map(|order| evaluate_order(&mut scratch, order))
                .collect()
        };

        for (order, (local_best, local_evals, local_budget_hit)) in orders.iter().zip(results) {
            evals += local_evals;
            budget_hit |= local_budget_hit;
            let Some((card_order, sample)) = local_best else {
                continue;
            };
            if best
                .as_ref()
                .is_none_or(|(_, _, current)| sample_better(goal, &sample, current))
            {
                best = Some((card_order, Some(order.clone()), sample));
            }
        }

        best.map(|(indices, order, sample)| JointChoice {
            indices,
            order,
            evaluation: sample.evaluation,
            cash: sample.cash,
            stats: JointStats {
                jokers: count,
                cards: cards_len,
                approximate: false,
                starts: 1,
                polish_passes: 0,
                evaluations: evals,
                budget_hit,
            },
        })
    }
    fn alternating_joint_search(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        goal: OrderGoal,
        deadline: Option<Instant>,
        seed: Option<&[usize]>,
    ) -> Option<JointChoice> {
        let expired = || deadline.is_some_and(|deadline| Instant::now() >= deadline);
        let count = game.jokers.len();
        let cards_len = indices.len();
        let mut evals = 0usize;
        let mut budget_hit = false;
        let ctx = JointContext {
            game,
            hand,
            indices,
            goal,
            deadline,
        };

        // Starting orders: the best order for this card order, the caller's
        // order, the live order, and the reverse.
        let mut seeds: Vec<Option<Vec<usize>>> = Vec::new();
        if let Some(choice) = self.best_play_order_until(game, hand, indices, goal, seed, deadline)
        {
            seeds.push(choice.order);
        }
        if let Some(seed) = seed {
            seeds.push(Some(seed.to_vec()));
        }
        seeds.push(None);
        let mut reverse: Vec<usize> = (0..count).collect();
        reverse.reverse();
        seeds.push(Some(reverse));

        let mut starts: Vec<Option<Vec<usize>>> = Vec::new();
        let mut seen: HashSet<Option<Vec<usize>>> = HashSet::new();
        for order in seeds {
            if starts.len() >= self.joint_starts {
                break;
            }
            if let Some(order) = &order
                && order.len() != count
            {
                continue;
            }
            if seen.insert(order.clone()) {
                starts.push(order);
            }
        }
        if starts.is_empty() {
            starts.push(None);
        }

        let mut best: Option<(Vec<usize>, Option<Vec<usize>>, OrderSample)> = None;
        let mut starts_used = 0;
        for start in starts {
            if expired() {
                budget_hit = true;
                break;
            }
            starts_used += 1;
            if let Some(result) =
                self.coordinate_trajectory(&ctx, start, &mut evals, &mut budget_hit)
                && best
                    .as_ref()
                    .is_none_or(|(_, _, current)| sample_better(goal, &result.2, current))
            {
                best = Some(result);
            }
            if budget_hit {
                break;
            }
        }

        let mut polish_passes = 0;
        if let Some((mut cards, mut order, mut sample)) = best.take() {
            for _ in 0..self.joint_polish_passes {
                if expired() {
                    budget_hit = true;
                    break;
                }
                let Some((new_cards, new_order, new_sample)) =
                    self.polish_joint(&ctx, &cards, &order, &sample, &mut evals, &mut budget_hit)
                else {
                    break;
                };
                cards = new_cards;
                order = new_order;
                sample = new_sample;
                polish_passes += 1;
            }
            best = Some((cards, order, sample));
        }

        best.map(|(indices, order, sample)| JointChoice {
            indices,
            order,
            evaluation: sample.evaluation,
            cash: sample.cash,
            stats: JointStats {
                jokers: count,
                cards: cards_len,
                approximate: true,
                starts: starts_used,
                polish_passes,
                evaluations: evals,
                budget_hit,
            },
        })
    }
    fn coordinate_trajectory(
        &self,
        ctx: &JointContext<'_>,
        start: Option<Vec<usize>>,
        evals: &mut usize,
        budget_hit: &mut bool,
    ) -> Option<(Vec<usize>, Option<Vec<usize>>, OrderSample)> {
        let expired = || {
            ctx.deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
        };
        let mut cards = ctx.indices.to_vec();
        let mut order = start;
        let mut sample =
            self.sample_order(ctx.game, ctx.hand, &cards, order.as_deref(), ctx.goal)?;
        *evals += 1;
        let mut best = (cards.clone(), order.clone(), sample.clone());

        for _ in 0..self.joint_iterations {
            if expired() {
                *budget_hit = true;
                break;
            }
            let mut improved = false;

            let mut variant = reordered_game(ctx.game, order.as_deref());
            let selected: Vec<Card> = cards.iter().map(|index| ctx.hand[*index]).collect();
            let made = MadeHandTemplate::new(ctx.game, &selected);
            let mut played: Vec<Card> = Vec::with_capacity(cards.len());
            let mut card_best: Option<(Vec<usize>, OrderSample)> = None;
            for cards_perm in cards.iter().permutations(cards.len()) {
                if expired() {
                    *budget_hit = true;
                    break;
                }
                played.clear();
                played.extend(cards_perm.iter().map(|index| ctx.hand[**index]));
                let Some(candidate) =
                    self.sample_played_cards(&mut variant, &played, made.as_ref(), ctx.goal)
                else {
                    continue;
                };
                *evals += 1;
                if card_best
                    .as_ref()
                    .is_none_or(|(_, current)| sample_better(ctx.goal, &candidate, current))
                {
                    card_best = Some((cards_perm.iter().map(|index| **index).collect(), candidate));
                }
            }
            if let Some((new_cards, new_sample)) = card_best
                && sample_better(ctx.goal, &new_sample, &sample)
            {
                cards = new_cards;
                sample = new_sample;
                improved = true;
                best = (cards.clone(), order.clone(), sample.clone());
            }

            if let Some(choice) = self.best_play_order_until(
                ctx.game,
                ctx.hand,
                &cards,
                ctx.goal,
                order.as_deref(),
                ctx.deadline,
            ) {
                let new_sample = OrderSample {
                    score: choice.evaluation.score,
                    money: choice.evaluation.money_delta,
                    cash: choice.cash,
                    evaluation: choice.evaluation,
                };
                if sample_better(ctx.goal, &new_sample, &sample) {
                    order = choice.order;
                    sample = new_sample;
                    improved = true;
                    best = (cards.clone(), order.clone(), sample.clone());
                }
            }

            if !improved || expired() {
                *budget_hit = *budget_hit || expired();
                break;
            }
        }

        Some(best)
    }
    fn polish_joint(
        &self,
        ctx: &JointContext<'_>,
        cards: &[usize],
        order: &Option<Vec<usize>>,
        current: &OrderSample,
        evals: &mut usize,
        budget_hit: &mut bool,
    ) -> Option<(Vec<usize>, Option<Vec<usize>>, OrderSample)> {
        let expired = || {
            ctx.deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
        };
        let count = ctx.game.jokers.len();
        let base_order = order.clone().unwrap_or_else(|| (0..count).collect());
        let selected: Vec<Card> = cards.iter().map(|index| ctx.hand[*index]).collect();
        let made = MadeHandTemplate::new(ctx.game, &selected);
        let mut played: Vec<Card> = Vec::with_capacity(cards.len());
        let mut best: Option<(Vec<usize>, Option<Vec<usize>>, OrderSample)> = None;

        'moves: for from in 0..count {
            for to in 0..count {
                if from == to {
                    continue;
                }
                if expired() {
                    *budget_hit = true;
                    break 'moves;
                }
                let mut neighbor = base_order.clone();
                let joker = neighbor.remove(from);
                neighbor.insert(to, joker);
                if order.as_ref().is_some_and(|current| current == &neighbor) {
                    continue;
                }
                let mut variant = reordered_game(ctx.game, Some(&neighbor));
                for cards_perm in cards.iter().permutations(cards.len()) {
                    if expired() {
                        *budget_hit = true;
                        break 'moves;
                    }
                    played.clear();
                    played.extend(cards_perm.iter().map(|index| ctx.hand[**index]));
                    let Some(sample) =
                        self.sample_played_cards(&mut variant, &played, made.as_ref(), ctx.goal)
                    else {
                        continue;
                    };
                    *evals += 1;
                    if sample_better(ctx.goal, &sample, current)
                        && best.as_ref().is_none_or(|(_, _, best_sample)| {
                            sample_better(ctx.goal, &sample, best_sample)
                        })
                    {
                        best = Some((
                            cards_perm.iter().map(|index| **index).collect(),
                            Some(neighbor.clone()),
                            sample,
                        ));
                    }
                }
            }
        }

        best
    }
    fn sample_order(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        order: Option<&[usize]>,
        goal: OrderGoal,
    ) -> Option<OrderSample> {
        let identity = order.is_some_and(|order| {
            order
                .iter()
                .enumerate()
                .all(|(index, value)| index == *value)
        });
        let order = order.filter(|_| !identity);
        let mut variant = reordered_game(game, order);
        self.sample_cards(&mut variant, hand, indices, goal)
    }

    fn score_played_cards(
        &self,
        game: &Game,
        cards: &[Card],
        made: Option<&MadeHandTemplate>,
    ) -> Option<ScoreEvaluation> {
        crate::profile::score_calls();
        match made {
            Some(made) => game.calc_score_pure_made_summary(cards, made.reordered(cards)),
            None => game.calc_score_pure_summary(cards),
        }
    }

    fn sample_played_cards(
        &self,
        game: &mut Game,
        cards: &[Card],
        made: Option<&MadeHandTemplate>,
        goal: OrderGoal,
    ) -> Option<OrderSample> {
        let evaluation = self.score_played_cards(game, cards, made)?;

        let cash = if goal == OrderGoal::Cash {
            let guaranteed = game.score + evaluation.min_score >= game.required_score();
            if guaranteed {
                // Expected scoring money plus deterministic held Gold. The
                // blind reward is constant across orders for the same play.
                let played_ids: Vec<usize> = cards.iter().map(|card| card.id).collect();
                let gold = game.held_gold_money(&played_ids);
                Some(evaluation.money_delta.max(0.0) as usize + gold)
            } else {
                None
            }
        } else {
            None
        };

        Some(OrderSample {
            score: evaluation.score,
            money: evaluation.money_delta,
            cash,
            evaluation,
        })
    }

    fn sample_cards(
        &self,
        game: &mut Game,
        hand: &[Card],
        indices: &[usize],
        goal: OrderGoal,
    ) -> Option<OrderSample> {
        let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
        self.sample_played_cards(game, &cards, None, goal)
    }
}

pub(crate) fn log_joint(prefix: &str, stats: &JointStats) {
    info!(
        "{prefix}: jokers={} cards={} approx={} starts={} polish={} evals={} budget_hit={}",
        stats.jokers,
        stats.cards,
        stats.approximate,
        stats.starts,
        stats.polish_passes,
        stats.evaluations,
        stats.budget_hit
    );
}

fn sort_beam(goal: OrderGoal, beam: &mut [(Vec<usize>, OrderSample)]) {
    beam.sort_by(|left, right| {
        if sample_better(goal, &left.1, &right.1) {
            std::cmp::Ordering::Less
        } else if sample_better(goal, &right.1, &left.1) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
}

fn sample_better(goal: OrderGoal, candidate: &OrderSample, best: &OrderSample) -> bool {
    const EPS: f64 = 1e-9;
    match goal {
        OrderGoal::Score => {
            candidate.score > best.score + EPS
                || ((candidate.score - best.score).abs() <= EPS
                    && candidate.money > best.money + EPS)
        }
        OrderGoal::Money => {
            candidate.money > best.money + EPS
                || ((candidate.money - best.money).abs() <= EPS
                    && candidate.score > best.score + EPS)
        }
        OrderGoal::Cash => {
            let candidate_cash = candidate.cash.unwrap_or(0);
            let best_cash = best.cash.unwrap_or(0);
            candidate_cash > best_cash
                || (candidate_cash == best_cash
                    && (candidate.score > best.score + EPS
                        || ((candidate.score - best.score).abs() <= EPS
                            && candidate.money > best.money + EPS)))
        }
    }
}

pub(crate) fn reordered_game(game: &Game, order: Option<&[usize]>) -> Game {
    let Some(order) = order else {
        return game.clone();
    };
    let mut variant = game.clone();
    variant.jokers = order
        .iter()
        .map(|index| game.jokers[*index].clone())
        .collect();
    // Blueprint/Brainstorm/Mime resolve by position.
    variant.register_jokers();
    variant
}

#[cfg(test)]
mod tests;
