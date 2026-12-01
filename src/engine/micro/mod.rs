use std::collections::{BTreeMap, HashSet};
use std::time::{Duration, Instant};

use balatro_rs::{
    action::Action as EngineAction,
    available::Available as EngineAvailable,
    card::{Card, Edition, Enhancement, card_display},
    game::{Game, ScoreEvaluation},
    hand::SelectHand,
    joker::{Jokers, SelectorValue},
    rank::HandRank,
    stage::Stage as EngineStage,
};
use balatro_types::BossBlind;
use itertools::Itertools;
use log::{debug, info};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;

use crate::config::MicroConfig;

mod intent;
mod rollout;
mod search;

pub mod belief;

pub use intent::BlindIntent;

use belief::BeliefHand;
use rollout::{RootAction, Strategy, Trial, World};

/// Candidate generation helpers: score/money play enumeration, card ordering,
/// and joker ordering.
struct CandidateGenerator {
    /// Keep this many top plays before optimizing card order.
    top_plays: usize,
    /// Lineups up to this size use exact permutation search.
    order_exact_limit: usize,
    /// Optional wall-clock cap per order search.
    order_budget: Option<Duration>,
    /// Exact joint card+joker search up to this many jokers.
    joint_exact_jokers: usize,
    /// How many top plays get a joint configuration search.
    joint_candidates: usize,
    /// Coordinate-ascent iterations for larger joint searches.
    joint_iterations: usize,
    /// Maximum starting orders for the approximate joint search.
    joint_starts: usize,
    /// Joint neighbourhood polish passes after coordinate ascent.
    joint_polish_passes: usize,
    /// Optional wall-clock cap per joint search.
    joint_budget: Option<Duration>,
    /// Deterministic cap on exact joint configurations when time is off.
    joint_max_evals: Option<usize>,
    /// How many made-hand ranks are added as setup candidates.
    rank_candidates: usize,
    /// How many extra hand ranks the recursive search considers.
    next_rank_actions: usize,
    /// Parallelise independent top-level scoring work.
    parallel: bool,
}

impl Default for CandidateGenerator {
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
    /// Monte Carlo estimate of clearing the blind.
    pub p_clear: Option<f64>,
    /// Mean cash-out money among clearing rollouts.
    pub expected_cash: Option<f64>,
}

pub enum Action {
    Play,
    Discard(Vec<usize>),
}

#[derive(Clone)]
pub(crate) struct Candidate {
    pub(crate) indices: Vec<usize>,
    pub(crate) evaluation: ScoreEvaluation,
    /// Joker order this candidate was scored under, when one was chosen.
    pub(crate) joker_order: Option<Vec<usize>>,
    /// Made-hand rank when this candidate is a deliberate rank setup play.
    pub(crate) rank: Option<HandRank>,
    /// Joint-search metadata for the final play configuration.
    pub(crate) joint: Option<JointStats>,
}

/// One scored enumeration of every legal play subset for a fixed game state.
/// Rankings share this instead of re-scoring the same subsets.
struct CandidateSet {
    candidates: Vec<Candidate>,
}

/// Complete belief hands used to score candidates as expectations over the
/// hidden identities.
///
/// Each game is a clone of the decision state with `available` replaced by one
/// sampled complete hand and/or `jokers` replaced by one sampled permutation
/// of the known Joker set. Positions and ids are preserved, so candidate
/// indices and forced-card checks still apply. World 0 is the representative
/// game for the rest of the search: card/joker ordering, roots, and rollouts
/// all work on one concrete hand. Those paths are the documented Goal 13
/// refinement target; candidate *ranking* already uses the aggregate below.
struct ScoringWorlds {
    games: Vec<Game>,
    /// Whether the worlds vary the hidden hand.
    hand_world: bool,
    /// Whether the worlds vary the Joker permutation (Amber Acorn).
    joker_world: bool,
}

impl ScoringWorlds {
    /// Sample up to `k` worlds from a belief and turn each into a game clone.
    ///
    /// Returns `None` when the belief does not describe this hand (ids or
    /// positions differ) or when sampling yields no world. Callers must fall
    /// back to the masked placeholder path in that case.
    fn from_belief(game: &Game, belief: &BeliefHand, k: usize, seed: u64) -> Option<Self> {
        let cards = game.available.cards();
        let matches = belief.hand_len() == cards.len()
            && belief
                .slots
                .iter()
                .zip(&cards)
                .enumerate()
                .all(|(position, (slot, card))| {
                    slot.position == position
                        && slot.id == card.id
                        && (slot.is_hidden() || slot.visible == Some(*card))
                });
        if !matches {
            return None;
        }

        let worlds = belief.sample_worlds_seeded(k.max(1), seed);
        if worlds.is_empty() {
            return None;
        }

        let games = worlds
            .into_iter()
            .map(|world| {
                let mut world_game = game.clone();
                world_game.available = EngineAvailable::from_cards(
                    world.hand.iter().map(|card| (*card, false)).collect(),
                );
                world_game
            })
            .collect();
        Some(Self {
            games,
            hand_world: true,
            joker_world: false,
        })
    }

    /// Sample `k` Joker permutations of the known lineup. Used by Amber Acorn
    /// when the hand itself is visible: the player knows the Joker set but not
    /// the shuffled positions.
    ///
    /// A single-Joker lineup has no position uncertainty, so it returns
    /// `None` and the normal exact path remains in use.
    fn from_jokers(game: &Game, k: usize, seed: u64) -> Option<Self> {
        if game.jokers.len() < 2 {
            return None;
        }
        let orders = sample_joker_orders(game.jokers.len(), k, seed);
        let games = orders
            .into_iter()
            .map(|order| joker_world_game(game, &order))
            .collect();
        Some(Self {
            games,
            hand_world: false,
            joker_world: true,
        })
    }

    /// Pair sampled Joker permutations with existing hand belief worlds.
    ///
    /// The same world index drives both samples, so a hidden hand and a hidden
    /// Joker lineup stay deterministically paired and the world count does not
    /// square.
    fn with_joker_permutations(mut self, game: &Game, k: usize, seed: u64) -> Self {
        if game.jokers.len() < 2 || self.games.is_empty() {
            return self;
        }
        let orders = sample_joker_orders(game.jokers.len(), k, seed);
        if orders.is_empty() {
            return self;
        }
        for (trial, world) in self.games.iter_mut().enumerate() {
            *world = joker_world_game(world, &orders[trial % orders.len()]);
        }
        self.joker_world = true;
        self
    }

    /// Explicit worlds for deterministic scoring tests.
    #[cfg(test)]
    fn from_hands(game: &Game, hands: Vec<Vec<Card>>) -> Self {
        let games = hands
            .into_iter()
            .map(|hand| {
                let mut world_game = game.clone();
                world_game.available =
                    EngineAvailable::from_cards(hand.iter().map(|card| (*card, false)).collect());
                world_game
            })
            .collect();
        Self {
            games,
            hand_world: true,
            joker_world: false,
        }
    }

    /// Explicit Joker permutations for deterministic scoring tests.
    #[cfg(test)]
    fn from_joker_orders(game: &Game, orders: Vec<Vec<usize>>) -> Self {
        let games = orders
            .into_iter()
            .map(|order| joker_world_game(game, &order))
            .collect();
        Self {
            games,
            hand_world: false,
            joker_world: true,
        }
    }

    fn representative(&self) -> &Game {
        &self.games[0]
    }

    /// Score one play subset in every world and aggregate the result.
    ///
    /// Worlds where the selection cannot make a hand, or where the active boss
    /// debuffs the made rank, are skipped. An empty set of scored worlds means
    /// the play is not scorable under this belief. `rank` is taken from the
    /// first world that scored, so setup-rank candidates remain stable.
    fn aggregate_play(
        &self,
        indices: &[usize],
        order: Option<&[usize]>,
        filter_illegal: bool,
    ) -> Option<(ScoreEvaluation, Option<HandRank>)> {
        let mut evaluations = Vec::with_capacity(self.games.len());
        let mut rank = None;
        for world in &self.games {
            let evaluation = match order {
                Some(order) => {
                    let variant = reordered_game(world, Some(order));
                    score_world_play(&variant, indices, filter_illegal, &mut rank)
                }
                None => score_world_play(world, indices, filter_illegal, &mut rank),
            };
            if let Some(evaluation) = evaluation {
                evaluations.push(evaluation);
            }
        }
        let mut evaluation = aggregate_evaluations(evaluations)?;
        // A sampled Joker permutation is never an exact evaluation, even when
        // the configured world count is one.
        if self.joker_world {
            evaluation.exact = false;
        }
        Some((evaluation, rank))
    }
}

/// Score one selection against one complete hand.
fn score_world_play(
    world: &Game,
    indices: &[usize],
    filter_illegal: bool,
    rank: &mut Option<HandRank>,
) -> Option<ScoreEvaluation> {
    let hand = world.available.cards();
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    if filter_illegal {
        let made = SelectHand::new(cards.clone())
            .best_hand_with_rules(world.hand_rules())
            .ok()?;
        if world.hand_debuffs(made.rank) {
            return None;
        }
        rank.get_or_insert(made.rank);
        world.calc_score_pure_made_summary(&cards, made)
    } else {
        world.calc_score_pure_summary(&cards)
    }
}

/// Combine per-world scoring into a marginal expectation.
///
/// - `score` and `money_delta` are arithmetic means over the worlds that
///   scored, so ranking optimises expected value.
/// - `min_score` / `max_score` are the worst / best values over those worlds,
///   so a guaranteed clear still requires every world to clear.
/// - `triggers` is the sum of probabilistic triggers across worlds.
/// - `exact` is true only for a single exact world. A multi-world aggregate is
///   an expectation and must never be reported as exact.
/// - `jokers_after` comes from the first scored world. Candidate scoring uses
///   summary evaluations, which leave it empty anyway.
fn aggregate_evaluations(evaluations: Vec<ScoreEvaluation>) -> Option<ScoreEvaluation> {
    let count = evaluations.len();
    if count == 0 {
        return None;
    }
    let worlds = count as f64;
    let score = evaluations.iter().map(|e| e.score).sum::<f64>() / worlds;
    let money_delta = evaluations.iter().map(|e| e.money_delta).sum::<f64>() / worlds;
    let min_score = evaluations.iter().map(|e| e.min_score).reduce(f64::min)?;
    let max_score = evaluations.iter().map(|e| e.max_score).reduce(f64::max)?;
    let triggers = evaluations.iter().map(|e| e.triggers).sum();
    let exact = count == 1 && evaluations[0].exact;
    let jokers_after = evaluations[0].jokers_after.clone();
    Some(ScoreEvaluation {
        score,
        money_delta,
        min_score,
        max_score,
        triggers,
        exact,
        jokers_after,
    })
}

/// Aggregate a play under a specific joker/card order. Returns `None` when
/// there is no belief (the representative evaluation already applies) or when
/// no world can score the play.
fn aggregate_order_evaluation(
    worlds: Option<&ScoringWorlds>,
    indices: &[usize],
    order: Option<&[usize]>,
) -> Option<ScoreEvaluation> {
    worlds
        .and_then(|worlds| worlds.aggregate_play(indices, order, true))
        .map(|(evaluation, _)| evaluation)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OrderGoal {
    /// Maximise the immediate score.
    Score,
    /// Maximise immediate money, then score.
    Money,
    /// Maximise cash at the end of the blind, then score.
    Cash,
}

#[derive(Clone)]
struct OrderSample {
    score: f64,
    money: f64,
    cash: Option<usize>,
    evaluation: ScoreEvaluation,
}

#[derive(Clone)]
struct OrderChoice {
    order: Option<Vec<usize>>,
    evaluation: ScoreEvaluation,
    cash: Option<usize>,
}

#[derive(Clone)]
struct PlayStat {
    indices: Vec<usize>,
    score: f64,
    money: f64,
}

struct PlayAnalysis {
    best_score: Option<PlayStat>,
    best_money: Option<PlayStat>,
    by_rank: Vec<(HandRank, PlayStat)>,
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
struct JointChoice {
    indices: Vec<usize>,
    order: Option<Vec<usize>>,
    evaluation: ScoreEvaluation,
    cash: Option<usize>,
    stats: JointStats,
}

struct OrderSearch<'a> {
    game: &'a Game,
    hand: &'a [Card],
    indices: &'a [usize],
    goal: OrderGoal,
    deadline: Option<Instant>,
}

impl CandidateGenerator {
    pub fn new() -> Self {
        Self::from_config(&MicroConfig::default())
    }

    fn from_config(config: &MicroConfig) -> Self {
        Self {
            top_plays: config.top_plays.max(1),
            order_exact_limit: config.order_exact_limit,
            order_budget: config.order_budget(),
            joint_exact_jokers: config.joint_exact_jokers,
            joint_candidates: config.joint_candidates.max(1),
            joint_iterations: config.joint_iterations.max(1),
            joint_starts: config.joint_starts.max(1),
            joint_polish_passes: config.joint_polish_passes,
            joint_budget: config.joint_budget(),
            joint_max_evals: config.joint_max_evals(),
            rank_candidates: config.rank_candidates,
            next_rank_actions: config.next_rank_actions,
            parallel: config.parallel,
        }
    }

    /// Run independent scoring work in parallel only when this is top-level
    /// work. Inside a Rayon rollout the world/root scheduler already fills the
    /// pool, so nested parallelism only adds overhead.
    fn can_parallelize(&self, work: usize) -> bool {
        self.parallel && work >= 8 && rayon::current_thread_index().is_none()
    }

    pub(crate) fn next_rank_actions(&self) -> usize {
        self.next_rank_actions
    }

    pub(crate) fn top_plays(&self, game: &Game, hand: &[Card], limit: usize) -> Vec<Candidate> {
        let set = self.enumerate_set(game, hand, None);
        self.top_plays_from(game, hand, &set, limit, None)
    }

    fn top_plays_from(
        &self,
        game: &Game,
        hand: &[Card],
        set: &CandidateSet,
        limit: usize,
        worlds: Option<&ScoringWorlds>,
    ) -> Vec<Candidate> {
        let mut ranked: Vec<&Candidate> = set.candidates.iter().collect();
        ranked.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));
        ranked.truncate(limit);

        let candidates: Vec<Candidate> = ranked.into_iter().cloned().collect();
        let mut ordered = self.order_all(game, hand, candidates, worlds);
        ordered.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));
        ordered
    }

    /// Score every legal play subset once. Rankings and the recursive search
    /// share this result instead of re-enumerating the same hand.
    ///
    /// With belief worlds, each subset is scored in every world and ranked by
    /// the aggregated expectation; without them, scoring stays exactly as
    /// before (one representative hand).
    fn enumerate_set(
        &self,
        game: &Game,
        hand: &[Card],
        worlds: Option<&ScoringWorlds>,
    ) -> CandidateSet {
        let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
        let mut selections: Vec<Vec<usize>> = Vec::new();
        for count in 1..=max_cards {
            selections.extend((0..hand.len()).combinations(count));
        }

        let candidates: Vec<Candidate> = if self.can_parallelize(selections.len()) {
            selections
                .par_iter()
                .map(|selection| self.score_selection(game, hand, selection, worlds))
                .collect::<Vec<_>>()
                .into_iter()
                .flatten()
                .collect()
        } else {
            selections
                .iter()
                .filter_map(|selection| self.score_selection(game, hand, selection, worlds))
                .collect()
        };

        CandidateSet { candidates }
    }

    fn score_selection(
        &self,
        game: &Game,
        hand: &[Card],
        selection: &[usize],
        worlds: Option<&ScoringWorlds>,
    ) -> Option<Candidate> {
        // Cerulean Bell's forced card cannot be left out of a played hand.
        if let Some(forced) = game.forced_card_id
            && let Some(position) = hand.iter().position(|card| card.id == forced)
            && !selection.contains(&position)
        {
            return None;
        }
        let (evaluation, rank) = match worlds {
            Some(worlds) => worlds.aggregate_play(selection, None, true)?,
            None => {
                let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
                // The Mouth zeroes any hand type other than the one locked in
                // for the round. Do not spend search budget on them.
                let made = SelectHand::new(cards.clone())
                    .best_hand_with_rules(game.hand_rules())
                    .ok()?;
                if game.hand_debuffs(made.rank) {
                    return None;
                }
                let rank = made.rank;
                let evaluation = game.calc_score_pure_made_summary(&cards, made)?;
                (evaluation, Some(rank))
            }
        };
        Some(Candidate {
            indices: selection.to_vec(),
            evaluation,
            joker_order: None,
            rank,
            joint: None,
        })
    }

    /// Compatibility helper for callers that only need the scored subsets.
    fn enumerate(&self, game: &Game, hand: &[Card]) -> Vec<Candidate> {
        self.enumerate_set(game, hand, None).candidates
    }

    /// Enumerate every legal subset, including hands The Mouth would debuff.
    /// Only used to recover when no allowed hand type exists in the current
    /// hand (the planner still prefers discards when it can draw one).
    fn enumerate_any(
        &self,
        game: &Game,
        hand: &[Card],
        worlds: Option<&ScoringWorlds>,
    ) -> Vec<Candidate> {
        let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
        let forced_position = game
            .forced_card_id
            .and_then(|forced| hand.iter().position(|card| card.id == forced));
        let mut candidates = Vec::new();
        for count in 1..=max_cards {
            for selection in (0..hand.len()).combinations(count) {
                if let Some(position) = forced_position
                    && !selection.contains(&position)
                {
                    continue;
                }
                let evaluation = match worlds {
                    Some(worlds) => worlds
                        .aggregate_play(&selection, None, false)
                        .map(|(evaluation, _)| evaluation),
                    None => {
                        let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
                        game.calc_score_pure_summary(&cards)
                    }
                };
                if let Some(evaluation) = evaluation {
                    candidates.push(Candidate {
                        indices: selection,
                        evaluation,
                        joker_order: None,
                        rank: None,
                        joint: None,
                    });
                }
            }
        }
        candidates
    }

    fn order_all(
        &self,
        game: &Game,
        hand: &[Card],
        candidates: Vec<Candidate>,
        worlds: Option<&ScoringWorlds>,
    ) -> Vec<Candidate> {
        let order_one = |candidate: Candidate| {
            let (indices, evaluation) =
                self.best_card_order(game, hand, &candidate.indices, candidate.evaluation, worlds);
            Candidate {
                indices,
                evaluation,
                joker_order: None,
                rank: None,
                joint: None,
            }
        };

        if self.can_parallelize(candidates.len()) {
            candidates.into_par_iter().map(order_one).collect()
        } else {
            candidates.into_iter().map(order_one).collect()
        }
    }

    /// Best play by unordered score. Callers that execute the play should
    /// order it with [`Self::order_candidate`] afterwards; ordering every
    /// candidate is only worthwhile for the final decision.
    pub(crate) fn top_play_unordered(&self, game: &Game, hand: &[Card]) -> Option<Candidate> {
        let mut candidates = self.enumerate(game, hand);
        candidates.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));
        candidates.into_iter().next()
    }

    /// Best play ignoring The Mouth's restriction. Used only when the hand
    /// cannot make the locked-in type at all.
    pub(crate) fn best_play_any(
        &self,
        game: &Game,
        hand: &[Card],
        worlds: Option<&ScoringWorlds>,
    ) -> Option<Candidate> {
        let mut candidates = self.enumerate_any(game, hand, worlds);
        candidates.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));
        candidates.into_iter().next()
    }

    pub(crate) fn order_candidate(
        &self,
        game: &Game,
        hand: &[Card],
        candidate: &Candidate,
    ) -> Candidate {
        let (indices, evaluation) = self.best_card_order(
            game,
            hand,
            &candidate.indices,
            candidate.evaluation.clone(),
            None,
        );
        Candidate {
            indices,
            evaluation,
            joker_order: None,
            rank: candidate.rank,
            joint: candidate.joint.clone(),
        }
    }

    #[cfg(test)]
    pub(crate) fn money_plays(&self, game: &Game, hand: &[Card], limit: usize) -> Vec<Candidate> {
        let set = self.enumerate_set(game, hand, None);
        self.money_plays_from(game, hand, &set, limit, None)
    }

    fn money_plays_from(
        &self,
        game: &Game,
        hand: &[Card],
        set: &CandidateSet,
        limit: usize,
        worlds: Option<&ScoringWorlds>,
    ) -> Vec<Candidate> {
        let mut ranked: Vec<&Candidate> = set.candidates.iter().collect();
        ranked.sort_by(|a, b| compare_money(a, b));
        ranked.truncate(limit);

        let candidates: Vec<Candidate> = ranked.into_iter().cloned().collect();
        let mut ordered = self.order_all(game, hand, candidates, worlds);
        ordered.sort_by(compare_money);
        ordered
    }

    #[allow(clippy::too_many_arguments)]
    fn money_plays_below_from(
        &self,
        game: &Game,
        hand: &[Card],
        set: &CandidateSet,
        required: f64,
        reserve: &HashSet<usize>,
        limit: usize,
        worlds: Option<&ScoringWorlds>,
    ) -> Vec<Candidate> {
        let mut ranked: Vec<&Candidate> = set
            .candidates
            .iter()
            .filter(|candidate| {
                game.score + candidate.evaluation.max_score < required
                    && !candidate
                        .indices
                        .iter()
                        .any(|index| reserve.contains(&hand[*index].id))
            })
            .collect();
        ranked.sort_by(|a, b| compare_money(a, b));
        ranked.truncate(limit);

        let candidates: Vec<Candidate> = ranked.into_iter().cloned().collect();
        let mut ordered = self.order_all(game, hand, candidates, worlds);
        ordered.sort_by(compare_money);
        ordered
    }

    /// Best money play that is guaranteed to stay below the blind target,
    /// avoids the reserved finisher cards, and keeps the finisher legal under
    /// The Eye/Mouth. Used by the `Farm(k)` rollout policy.
    pub(crate) fn best_farm_play(
        &self,
        game: &Game,
        hand: &[Card],
        reserve: &HashSet<usize>,
        finisher_rank: Option<HandRank>,
    ) -> Option<Candidate> {
        let required = game.required_score();
        let mut best: Option<Candidate> = None;
        for candidate in self.enumerate_set(game, hand, None).candidates {
            if game.score + candidate.evaluation.max_score >= required {
                continue;
            }
            if candidate
                .indices
                .iter()
                .any(|index| reserve.contains(&hand[*index].id))
            {
                continue;
            }
            if let Some(rank) = candidate.rank
                && !farm_rank_allowed(game, rank, finisher_rank)
            {
                continue;
            }
            if best
                .as_ref()
                .is_none_or(|current| compare_money(&candidate, current).is_lt())
            {
                best = Some(candidate);
            }
        }
        best
    }

    /// One enumeration shared by the recursive action set: best score, best
    /// money, and the best play for every made-hand rank present.
    fn analyze_plays(&self, game: &Game, hand: &[Card]) -> PlayAnalysis {
        let set = self.enumerate_set(game, hand, None);
        self.analyze_plays_from(&set)
    }

    fn analyze_plays_from(&self, set: &CandidateSet) -> PlayAnalysis {
        let mut best_score: Option<PlayStat> = None;
        let mut best_money: Option<PlayStat> = None;
        let mut by_rank: Vec<(HandRank, PlayStat)> = Vec::new();

        for candidate in &set.candidates {
            let stat = PlayStat {
                indices: candidate.indices.clone(),
                score: candidate.evaluation.score,
                money: candidate.evaluation.money_delta,
            };

            if best_score
                .as_ref()
                .is_none_or(|best| stat_better(&stat, best))
            {
                best_score = Some(stat.clone());
            }
            if best_money.as_ref().is_none_or(|best| {
                stat.money > best.money + 1e-9
                    || ((stat.money - best.money).abs() <= 1e-9 && stat.score > best.score + 1e-9)
            }) {
                best_money = Some(stat.clone());
            }

            if let Some(rank) = candidate.rank {
                if let Some(entry) = by_rank.iter_mut().find(|(value, _)| *value == rank) {
                    if stat_better(&stat, &entry.1) {
                        entry.1 = stat;
                    }
                } else {
                    by_rank.push((rank, stat));
                }
            }
        }

        by_rank.sort_by(|left, right| {
            if stat_better(&left.1, &right.1) {
                std::cmp::Ordering::Less
            } else if stat_better(&right.1, &left.1) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });

        PlayAnalysis {
            best_score,
            best_money,
            by_rank,
        }
    }

    /// Best play of every made-hand rank, ordered for the current lineup.
    #[cfg(test)]
    fn top_plays_by_rank(&self, game: &Game, hand: &[Card], limit: usize) -> Vec<Candidate> {
        let set = self.enumerate_set(game, hand, None);
        self.top_plays_by_rank_from(game, hand, &set, limit, None)
    }

    fn top_plays_by_rank_from(
        &self,
        game: &Game,
        hand: &[Card],
        set: &CandidateSet,
        limit: usize,
        worlds: Option<&ScoringWorlds>,
    ) -> Vec<Candidate> {
        let analysis = self.analyze_plays_from(set);
        let stats: Vec<(HandRank, PlayStat)> = analysis.by_rank.into_iter().take(limit).collect();

        let order_one = |(rank, stat): (HandRank, PlayStat)| {
            self.order_indices(game, hand, &stat.indices, worlds)
                .map(|mut candidate| {
                    candidate.rank = Some(rank);
                    candidate
                })
        };

        let ordered: Vec<Option<Candidate>> = if self.can_parallelize(stats.len()) {
            stats.into_par_iter().map(order_one).collect::<Vec<_>>()
        } else {
            stats.into_iter().map(order_one).collect()
        };
        ordered.into_iter().flatten().collect()
    }

    fn order_indices(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        worlds: Option<&ScoringWorlds>,
    ) -> Option<Candidate> {
        let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
        let current = game.calc_score_pure_summary(&cards)?;
        let (indices, evaluation) = self.best_card_order(game, hand, indices, current, worlds);
        Some(Candidate {
            indices,
            evaluation,
            joker_order: None,
            rank: None,
            joint: None,
        })
    }

    fn best_card_order(
        &self,
        game: &Game,
        hand: &[Card],
        indices: &[usize],
        current: ScoreEvaluation,
        worlds: Option<&ScoringWorlds>,
    ) -> (Vec<usize>, ScoreEvaluation) {
        if indices.len() <= 1 {
            return (indices.to_vec(), current);
        }

        let mut best_indices = indices.to_vec();
        let mut best = current;
        // With belief worlds, `current` is already the aggregate, so compare
        // permutations against the representative world's own baseline and
        // aggregate the winning order afterwards.
        if worlds.is_some() {
            let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
            if let Some(evaluation) = game.calc_score_pure_summary(&cards) {
                best = evaluation;
            }
        }
        for permutation in indices.iter().permutations(indices.len()) {
            let ordered: Vec<usize> = permutation.iter().map(|index| **index).collect();
            if ordered == indices {
                continue;
            }
            let cards: Vec<Card> = ordered.iter().map(|index| hand[*index]).collect();
            if let Some(evaluation) = game.calc_score_pure_summary(&cards)
                && compare_scores(&evaluation, &best).is_lt()
            {
                best = evaluation;
                best_indices = ordered;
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
    fn best_play_order_from(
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
        if joker_order_is_hidden(game) {
            // Amber Acorn: every Joker position is equally likely, so there is
            // no order to maximise. Keep the card order optimisation (cards
            // are visible) and never return a Joker order.
            let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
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

        // The live joker order is the baseline. Each other joker order is an
        // independent task; per-order bests are reduced in permutation order
        // so parallel and serial runs pick the same winner.
        let baseline = self.sample_order(game, hand, indices, None, goal);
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

        let evaluate_order = |order: &Vec<usize>| {
            if expired() {
                return (None, 0usize, true);
            }
            let mut variant = reordered_game(game, Some(order));
            let mut local_best: Option<(Vec<usize>, OrderSample)> = None;
            let mut local_evals = 0usize;
            let mut local_budget_hit = false;
            for cards in indices.iter().permutations(cards_len) {
                if expired() {
                    local_budget_hit = true;
                    break;
                }
                let card_order: Vec<usize> = cards.into_iter().copied().collect();
                let Some(sample) = self.sample_cards(&mut variant, hand, &card_order, goal) else {
                    continue;
                };
                local_evals += 1;
                if local_best
                    .as_ref()
                    .is_none_or(|(_, current)| sample_better(goal, &sample, current))
                {
                    local_best = Some((card_order, sample));
                }
            }
            (local_best, local_evals, local_budget_hit)
        };

        let results: Vec<_> = if self.can_parallelize(orders.len()) {
            orders.par_iter().map(evaluate_order).collect()
        } else {
            orders.iter().map(evaluate_order).collect()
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
            let mut card_best: Option<(Vec<usize>, OrderSample)> = None;
            for cards_perm in cards.iter().permutations(cards.len()) {
                if expired() {
                    *budget_hit = true;
                    break;
                }
                let card_order: Vec<usize> = cards_perm.into_iter().copied().collect();
                let Some(candidate) =
                    self.sample_cards(&mut variant, ctx.hand, &card_order, ctx.goal)
                else {
                    continue;
                };
                *evals += 1;
                if card_best
                    .as_ref()
                    .is_none_or(|(_, current)| sample_better(ctx.goal, &candidate, current))
                {
                    card_best = Some((card_order, candidate));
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
                    let card_order: Vec<usize> = cards_perm.into_iter().copied().collect();
                    let Some(sample) =
                        self.sample_cards(&mut variant, ctx.hand, &card_order, ctx.goal)
                    else {
                        continue;
                    };
                    *evals += 1;
                    if sample_better(ctx.goal, &sample, current)
                        && best.as_ref().is_none_or(|(_, _, best_sample)| {
                            sample_better(ctx.goal, &sample, best_sample)
                        })
                    {
                        best = Some((card_order, Some(neighbor.clone()), sample));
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

    fn sample_cards(
        &self,
        game: &mut Game,
        hand: &[Card],
        indices: &[usize],
        goal: OrderGoal,
    ) -> Option<OrderSample> {
        let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
        let evaluation = game.calc_score_pure_summary(&cards)?;

        let cash = if goal == OrderGoal::Cash {
            let guaranteed = game.score + evaluation.min_score >= game.required_score();
            if guaranteed {
                // Expected scoring money plus deterministic held Gold. The
                // blind reward is constant across orders for the same play.
                let played_ids: Vec<usize> = indices.iter().map(|index| hand[*index].id).collect();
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
}

/// Higher money first, then score.
fn compare_money(left: &Candidate, right: &Candidate) -> std::cmp::Ordering {
    right
        .evaluation
        .money_delta
        .partial_cmp(&left.evaluation.money_delta)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| {
            right
                .evaluation
                .score
                .partial_cmp(&left.evaluation.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
}

#[derive(Default, Clone)]
struct Stats {
    trials: usize,
    clears: usize,
    cash_sum: f64,
    margin_sum: f64,
    progress_sum: f64,
}

impl Stats {
    fn add(&mut self, trial: Trial) {
        self.trials += 1;
        self.progress_sum += trial.progress;
        if trial.cleared {
            self.clears += 1;
            self.cash_sum += trial.cash as f64;
            self.margin_sum += trial.margin;
        }
    }

    fn p(&self) -> f64 {
        if self.trials == 0 {
            0.0
        } else {
            self.clears as f64 / self.trials as f64
        }
    }

    fn mean_cash(&self) -> f64 {
        if self.clears == 0 {
            0.0
        } else {
            self.cash_sum / self.clears as f64
        }
    }

    fn mean_margin(&self) -> f64 {
        if self.clears == 0 {
            0.0
        } else {
            self.margin_sum / self.clears as f64
        }
    }

    fn mean_progress(&self) -> f64 {
        if self.trials == 0 {
            0.0
        } else {
            self.progress_sum / self.trials as f64
        }
    }
}

struct RootCandidate {
    label: String,
    kind: RootKind,
    action: RootAction,
    joint: Option<JointStats>,
}

enum RootKind {
    Play {
        indices: Vec<usize>,
        evaluation: ScoreEvaluation,
    },
    Discard {
        indices: Vec<usize>,
    },
}

/// One guaranteed clearing play, used as both the rush baseline and a
/// potential reserve set for `Farm(k)`.
#[derive(Clone)]
struct ClearLine {
    cash: usize,
    candidate: Candidate,
}

/// A finisher prepared for `Farm(k)`: its reserve set, boss rank, and expected
/// rush cash.
struct Finisher {
    candidate: Candidate,
    reserve: HashSet<usize>,
    finisher_rank: Option<HandRank>,
    rush_cash: f64,
}

/// Discards that could plausibly improve economy while the finisher is safe:
/// non-reserved, non-Gold cards, plus face/rank/single-card variants for the
/// relevant discard jokers. The Monte Carlo comparison rejects ones that do
/// not actually pay.
fn econ_discard_candidates(
    game: &Game,
    hand: &[Card],
    reserve: &HashSet<usize>,
) -> Vec<Vec<usize>> {
    let gold_in_deck = game
        .deck
        .cards()
        .iter()
        .any(|card| card.enhancement == Some(Enhancement::Gold));
    let faceless = game
        .jokers
        .iter()
        .any(|joker| matches!(joker, Jokers::FacelessJoker(_)));
    let trading = game
        .jokers
        .iter()
        .any(|joker| matches!(joker, Jokers::TradingCard(_)));
    let mail_value = game.jokers.iter().find_map(|joker| match joker {
        Jokers::MailInRebate(mail) => match mail.state.selector {
            Some(SelectorValue::Value(value)) => Some(value),
            _ => None,
        },
        _ => None,
    });
    if !gold_in_deck && !faceless && !trading && mail_value.is_none() {
        return Vec::new();
    }

    let mut pool: Vec<usize> = (0..hand.len())
        .filter(|index| {
            !reserve.contains(&hand[*index].id)
                && hand[*index].enhancement != Some(Enhancement::Gold)
        })
        .collect();
    if pool.is_empty() {
        return Vec::new();
    }
    pool.sort_by_key(|index| hand[*index].value);

    let max_discard = game.discards().min(5).min(pool.len());
    let mut candidates: Vec<Vec<usize>> = Vec::new();
    if max_discard > 0 {
        for count in (1..=max_discard).rev() {
            candidates.push(pool.iter().copied().take(count).collect());
        }
    }

    if faceless {
        let faces: Vec<usize> = pool
            .iter()
            .copied()
            .filter(|index| hand[*index].is_face_card())
            .take(5)
            .collect();
        if faces.len() >= 3 {
            candidates.push(faces);
        }
    }
    if let Some(value) = mail_value {
        let matching: Vec<usize> = pool
            .iter()
            .copied()
            .filter(|index| hand[*index].value == value)
            .take(5)
            .collect();
        if !matching.is_empty() {
            candidates.push(matching);
        }
    }
    if trading && game.discards_remaining == game.config.discards {
        candidates.push(vec![pool[0]]);
    }

    let mut seen = HashSet::new();
    candidates.retain(|candidate| {
        let mut key = candidate.clone();
        key.sort_unstable();
        seen.insert(key)
    });
    candidates
}

/// Level-1 planner: roll the remaining blind out under sampled draw-pile
/// orders, then prefer survival with a small risk tolerance and cash-out money
/// as the tie-breaker.
pub struct Micro {
    config: MicroConfig,
    inner: CandidateGenerator,
    worlds: usize,
    risk_epsilon: f64,
    recursive_depth: usize,
    search_budget: Option<Duration>,
    root_candidates: usize,
    world_seed: Option<u64>,
    parallel: bool,
    fast_scoring: bool,
    allow_farming: bool,
    farm_risk: f64,
    farm_min_gain: f64,
    farm_max_k: usize,
    farm_worlds: usize,
    farm_finishers: usize,
    money_weight: f64,
    econ_discards: bool,
    reserve_finisher: bool,
}

impl Default for Micro {
    fn default() -> Self {
        Self::new()
    }
}

impl Micro {
    pub fn new() -> Self {
        Self::with_config(MicroConfig::default())
    }

    /// Sampled draw-pile worlds per decision (for transition logging).
    pub fn log_worlds(&self) -> usize {
        self.worlds
    }

    /// The configuration this planner was built from.
    ///
    /// Callers use this to derive a roll-specific profile without re-parsing
    /// `jimbo.yaml` (for example, macro search rollouts with a pinned world
    /// seed).
    pub fn config(&self) -> &MicroConfig {
        &self.config
    }

    /// Risk tolerance used to break score ties (for transition logging).
    pub fn log_risk_epsilon(&self) -> f64 {
        self.risk_epsilon
    }

    /// Recursive lookahead depth (for transition logging).
    pub fn log_recursive_depth(&self) -> usize {
        self.recursive_depth
    }

    /// Rollout wall-clock budget in milliseconds (for transition logging).
    pub fn log_search_budget_ms(&self) -> Option<u64> {
        self.search_budget
            .map(|budget| budget.as_millis().min(u64::MAX as u128) as u64)
    }

    /// Whether the fast probabilistic scorer is in use (for transition
    /// logging).
    pub fn log_fast_scoring(&self) -> bool {
        self.fast_scoring
    }

    pub fn with_config(config: MicroConfig) -> Self {
        Self {
            config: config.clone(),
            inner: CandidateGenerator::from_config(&config),
            worlds: config.worlds,
            risk_epsilon: config.risk_epsilon,
            recursive_depth: config.recursive_depth,
            search_budget: config.search_budget(),
            root_candidates: config.root_candidates.max(1),
            world_seed: config.world_seed,
            parallel: config.parallel,
            fast_scoring: config.fast_scoring,
            allow_farming: config.allow_farming,
            farm_risk: config.farm_risk,
            farm_min_gain: config.farm_min_gain,
            farm_max_k: config.farm_max_k.max(1),
            farm_worlds: config.farm_worlds.max(1),
            farm_finishers: config.farm_finishers.max(1),
            money_weight: config.money_weight,
            econ_discards: config.econ_discards,
            reserve_finisher: config.reserve_finisher,
        }
    }

    /// Plan for the current game.
    ///
    /// When the hand contains hidden cards this builds a simulation belief from
    /// the true hand (player-known composition plus sort patterns) so
    /// bench/matrix runs exercise belief-aware scoring. **This is the only
    /// entry point that derives patterns from hidden identities, so the live
    /// engine must never call it on a hidden hand** — it uses
    /// [`Self::decide_with_belief`] with patterns observed from the client.
    pub fn decide(&self, game: &Game) -> Plan {
        let belief = hand_has_hidden(game).then(|| self.simulation_belief(game));
        self.decide_inner(game, belief, None)
    }

    /// Plan using a caller-supplied belief over hidden hand slots.
    ///
    /// `None` never auto-builds a simulation belief: for a hidden hand it
    /// falls back to the masked 2S placeholder path, which is what the live
    /// engine uses when sort-pattern observation fails. A belief for a hand
    /// without hidden cards is ignored. A belief that does not match the
    /// current hand's ids/positions, or that samples no world, also falls back
    /// to the masked placeholder path.
    pub fn decide_with_belief(&self, game: &Game, belief: Option<BeliefHand>) -> Plan {
        self.decide_inner(game, belief, None)
    }

    /// Plan for the current game under a macro-selected [`BlindIntent`].
    ///
    /// `Clear` and `Farm` use the same candidate enumeration, ordering, and
    /// rollout planner as [`Self::decide`], with farming forced off or on.
    /// `Setup` and `Dig` reuse the same candidate scoring but return a
    /// shape-constrained plan directly instead of rolling out the blind.
    ///
    /// Like [`Self::decide`], this auto-builds a simulation belief for hidden
    /// hands, so live callers must use
    /// [`Self::decide_with_intent_and_belief`] instead.
    pub fn decide_with_intent(&self, game: &Game, intent: BlindIntent) -> Plan {
        let belief = hand_has_hidden(game).then(|| self.simulation_belief(game));
        self.decide_inner(game, belief, Some(intent))
    }

    /// [`Self::decide_with_intent`] with a caller-supplied hand belief.
    ///
    /// This is the live-safe intent entry point: unlike
    /// [`Self::decide_with_intent`] it never derives hidden sort patterns from
    /// the true hand.
    pub fn decide_with_intent_and_belief(
        &self,
        game: &Game,
        belief: Option<BeliefHand>,
        intent: BlindIntent,
    ) -> Plan {
        self.decide_inner(game, belief, Some(intent))
    }

    fn decide_inner(
        &self,
        game: &Game,
        belief: Option<BeliefHand>,
        intent: Option<BlindIntent>,
    ) -> Plan {
        let start = Instant::now();
        // A/B switch: force the exact branch enumeration for internal
        // ranking. Full predictions are exact either way.
        let base = if self.fast_scoring {
            game.clone()
        } else {
            let mut exact = game.clone();
            exact.fast_prob_scoring = false;
            exact
        };
        let hand_hidden = hand_has_hidden(&base);
        // Goal 12: hidden hand candidates are ranked as expectations over
        // complete belief hands. Ids and positions are preserved, so plans
        // still apply to the true game. No belief (or a failed sample) keeps
        // the masked 2S placeholder path below.
        //
        // Goal 14: Amber Acorn hides the Joker order, not the Joker set. When
        // the order is unknown, sample K Joker permutations and average
        // candidate scores over them. Hand and Joker worlds share one world
        // index, so they pair deterministically without squaring the count.
        let world_seed = self.world_base_seed(game);
        let joker_worlds_enabled = joker_order_is_hidden(&base) && base.jokers.len() > 1;
        let hand_worlds = if hand_hidden {
            belief.and_then(|belief| {
                ScoringWorlds::from_belief(&base, &belief, self.worlds.max(1), world_seed)
            })
        } else {
            None
        };
        let masked = (hand_hidden && hand_worlds.is_none()).then(|| base.masked_for_planner());
        let fallback_game = masked.as_ref().unwrap_or(&base);
        let scoring_worlds_owned = match hand_worlds {
            Some(worlds) if joker_worlds_enabled => {
                Some(worlds.with_joker_permutations(&base, self.worlds.max(1), world_seed))
            }
            Some(worlds) => Some(worlds),
            None if joker_worlds_enabled => {
                ScoringWorlds::from_jokers(fallback_game, self.worlds.max(1), world_seed)
            }
            None => None,
        };
        let game = scoring_worlds_owned
            .as_ref()
            .map(ScoringWorlds::representative)
            .or(masked.as_ref())
            .unwrap_or(&base);
        let scoring_worlds = scoring_worlds_owned.as_ref();
        let belief_active = scoring_worlds.is_some();
        // One joint-search budget for the whole decision. Per-call budgets
        // used to stack (3 calls could spend 3x the configured budget).
        let joint_deadline = self.inner.joint_budget.map(|budget| start + budget);
        let joint_evals = self.inner.joint_max_evals;
        let hand = game.available.cards();
        if hand.is_empty() {
            return Plan {
                joker_order: None,
                hand_order: None,
                action: Action::Play,
                play_count: 0,
                fallback_play: Vec::new(),
                predicted: None,
                p_clear: Some(0.0),
                expected_cash: Some(0.0),
            };
        }

        // All rankings below share one scored enumeration of this hand.
        let base_set = self.inner.enumerate_set(game, &hand, scoring_worlds);
        let best = match self
            .inner
            .top_plays_from(game, &hand, &base_set, self.inner.top_plays, scoring_worlds)
            .into_iter()
            .next()
        {
            Some(best) => best,
            // No allowed hand type under The Mouth. Prefer a discard while
            // one remains; only take the zero-score raw hand when the round
            // has no discards left.
            None => match self.inner.best_play_any(game, &hand, scoring_worlds) {
                Some(raw) => {
                    if game.discards() > 0
                        && let Some(indices) = mouth_fallback_discard(&hand)
                    {
                        return Plan {
                            joker_order: None,
                            hand_order: None,
                            action: Action::Discard(indices),
                            play_count: 0,
                            fallback_play: Vec::new(),
                            predicted: None,
                            p_clear: None,
                            expected_cash: None,
                        };
                    }
                    raw
                }
                None => {
                    return Plan {
                        joker_order: None,
                        hand_order: None,
                        action: Action::Play,
                        play_count: 0,
                        fallback_play: Vec::new(),
                        predicted: None,
                        p_clear: Some(0.0),
                        expected_cash: Some(0.0),
                    };
                }
            },
        };

        // `Setup` and `Dig` answer directly from the shared candidate
        // enumeration and do not roll the blind out. A satisfiable shape
        // returns its plan here; an unsatisfiable one returns `None` and the
        // normal Clear path below produces a valid fallback.
        if let Some(intent) = intent
            && let Some(plan) = self.intent_plan(
                game,
                &hand,
                &base_set,
                &best,
                intent,
                scoring_worlds,
                belief_active,
                joint_deadline,
                joint_evals,
                start,
            )
        {
            return plan;
        }

        // Per-play joker ordering. The first order seeds a second round of
        // candidate generation, so plays that only rank highly under a
        // different joker order are not missed.
        let mut configs: BTreeMap<Vec<usize>, JointChoice> = BTreeMap::new();
        let Some(seed_choice) = self.inner.best_play_configuration_until(
            game,
            &hand,
            &best.indices,
            OrderGoal::Score,
            None,
            joint_deadline,
            joint_evals,
        ) else {
            return self.fallback_plan(game, &hand, &best, None, belief_active);
        };
        let seed_order = seed_choice.order.clone();
        configs.insert(sorted_key(&seed_choice.indices), seed_choice);

        let mut seeds: Vec<(Option<Vec<usize>>, Game)> = vec![(None, game.clone())];
        if let Some(order) = &seed_order {
            seeds.push((
                Some(order.clone()),
                reordered_game(game, Some(order.as_slice())),
            ));
        }

        let mut by_key: BTreeMap<Vec<usize>, Candidate> = BTreeMap::new();
        for (order, seed_game) in &seeds {
            // The first seed is the live lineup: reuse its scored enumeration.
            // A reordered-joker seed is a representative-world search (Goal 13
            // will extend the belief to joker orderings), so it does not
            // re-aggregate over belief worlds.
            let seed_set = if order.is_none() {
                None
            } else {
                Some(self.inner.enumerate_set(seed_game, &hand, None))
            };
            let set = seed_set.as_ref().unwrap_or(&base_set);
            let seed_worlds = if order.is_none() {
                scoring_worlds
            } else {
                None
            };
            for mut candidate in self
                .inner
                .top_plays_from(seed_game, &hand, set, 4, seed_worlds)
            {
                let mut key = candidate.indices.clone();
                key.sort_unstable();
                candidate.joker_order = order.clone();
                match by_key.entry(key) {
                    std::collections::btree_map::Entry::Occupied(mut entry) => {
                        if compare_scores(&candidate.evaluation, &entry.get().evaluation).is_lt() {
                            entry.insert(candidate);
                        }
                    }
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(candidate);
                    }
                }
            }
        }
        for mut candidate in self.inner.top_plays_by_rank_from(
            game,
            &hand,
            &base_set,
            self.inner.rank_candidates,
            scoring_worlds,
        ) {
            let mut key = candidate.indices.clone();
            key.sort_unstable();
            candidate.joker_order = None;
            match by_key.entry(key) {
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    if compare_scores(&candidate.evaluation, &entry.get().evaluation).is_lt() {
                        entry.insert(candidate);
                    }
                }
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(candidate);
                }
            }
        }
        let mut candidates: Vec<Candidate> = by_key.into_values().collect();
        candidates.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));
        if candidates.is_empty() {
            // Only reachable when the current hand cannot make the hand type
            // The Mouth locked in. Keep the raw play as a last-resort root so
            // discard roots still get evaluated.
            candidates.push(best.clone());
        }

        // Give the strongest plays a joint card+joker configuration.
        for candidate in candidates.iter_mut().take(self.inner.joint_candidates) {
            let key = sorted_key(&candidate.indices);
            let choice = if let Some(choice) = configs.get(&key) {
                Some(choice.clone())
            } else {
                let choice = self.inner.best_play_configuration_until(
                    game,
                    &hand,
                    &candidate.indices,
                    OrderGoal::Score,
                    candidate.joker_order.as_deref(),
                    joint_deadline,
                    joint_evals,
                );
                if let Some(choice) = &choice {
                    configs.insert(key, choice.clone());
                }
                choice
            };
            if let Some(choice) = choice {
                candidate.indices = choice.indices;
                candidate.joker_order = choice.order;
                candidate.evaluation = aggregate_order_evaluation(
                    scoring_worlds,
                    &candidate.indices,
                    candidate.joker_order.as_deref(),
                )
                .unwrap_or(choice.evaluation);
                candidate.joint = Some(choice.stats);
            }
        }
        candidates.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));

        let Some(base) = candidates.first() else {
            return self.fallback_plan(
                game,
                &hand,
                &best,
                configs
                    .get(&sorted_key(&best.indices))
                    .and_then(|choice| choice.order.clone()),
                belief_active,
            );
        };

        // The money play gets a joint configuration for money, not score.
        let mut money = self
            .inner
            .money_plays_from(game, &hand, &base_set, 1, scoring_worlds)
            .into_iter()
            .next();
        if let Some(candidate) = money.as_mut()
            && let Some(choice) = self.inner.best_play_configuration_until(
                game,
                &hand,
                &candidate.indices,
                OrderGoal::Money,
                candidate.joker_order.as_deref(),
                joint_deadline,
                joint_evals,
            )
        {
            candidate.indices = choice.indices;
            candidate.joker_order = choice.order;
            candidate.evaluation = aggregate_order_evaluation(
                scoring_worlds,
                &candidate.indices,
                candidate.joker_order.as_deref(),
            )
            .unwrap_or(choice.evaluation);
            candidate.joint = Some(choice.stats);
        }

        // If a play is guaranteed to clear, compare it with `Farm(k)` money
        // hands and economical discards before taking it. The decision is
        // re-evaluated after every action.
        //
        // The shortcut is only valid for a visible hand: its min_score is over
        // the single known hand. For belief worlds, min_score is over a finite
        // sample, not the hidden universe, so a rush/farm plan must be chosen
        // by the paired rollouts below instead.
        if !belief_active
            && let Some((rush, clear_lines)) = self.immediate_clear(
                game,
                &hand,
                &candidates,
                money.as_ref(),
                scoring_worlds,
                joint_deadline,
                joint_evals,
            )
        {
            // Intent gate: `Clear` never farms, `Farm` always tries the
            // economy path and uses the requested floor. `None` keeps the
            // legacy automatic policy. Setup/Dig that reach here could not be
            // satisfied and fall back to Clear.
            let (allow_economy, farm_floor) = match intent {
                None => (self.allow_farming || self.econ_discards, None),
                Some(BlindIntent::Farm { risk_floor }) => {
                    (true, Some(BlindIntent::clamp_probability(risk_floor)))
                }
                Some(BlindIntent::Clear | BlindIntent::Setup { .. } | BlindIntent::Dig { .. }) => {
                    (false, None)
                }
            };
            if allow_economy
                && let Some(economy) = self.blind_economy(
                    game,
                    &hand,
                    &base_set,
                    &clear_lines,
                    money.as_ref(),
                    start,
                    joint_deadline,
                    joint_evals,
                    scoring_worlds,
                    farm_floor,
                )
            {
                return economy;
            }
            return rush;
        }

        let roots = self.build_roots(
            game,
            &hand,
            &candidates,
            money.as_ref(),
            joint_deadline,
            joint_evals,
            scoring_worlds,
        );
        if roots.is_empty() {
            let mut plan = self.plan_from_root(
                game,
                &hand,
                &roots_placeholder(base),
                &Stats::default(),
                belief_active,
            );
            plan.p_clear = None;
            plan.expected_cash = None;
            return plan;
        }

        let worlds = self.rollout_worlds(game, scoring_worlds);
        if worlds.is_empty() {
            let mut plan =
                self.plan_from_root(game, &hand, &roots[0], &Stats::default(), belief_active);
            plan.p_clear = None;
            plan.expected_cash = None;
            return plan;
        }

        debug!(
            "pre-rollout: {:.2}s candidates={} roots={} worlds={}",
            start.elapsed().as_secs_f64(),
            candidates.len(),
            roots.len(),
            worlds.len()
        );
        let stats = self.evaluate(game, &roots, &worlds);
        let chosen = choose(&stats, &roots, self.risk_epsilon);
        log_top_lines(&roots, &stats, chosen);
        let Some(chosen) = chosen else {
            return self.fallback_plan(
                game,
                &hand,
                &best,
                configs
                    .get(&sorted_key(&best.indices))
                    .and_then(|choice| choice.order.clone()),
                belief_active,
            );
        };

        let root = &roots[chosen];
        let stat = &stats[chosen];
        if let Some(joint) = &root.joint {
            log_joint("micro joint (chosen)", joint);
        }

        let immediate = match &root.kind {
            RootKind::Play { evaluation, .. } => {
                game.score + evaluation.score >= game.required_score()
            }
            RootKind::Discard { .. } => false,
        };
        let seed = self.world_base_seed(game);
        info!(
            "micro chose {}: p_clear {:.2}, expected cash {:.1}, trials {}, took {:.2}s, seed {seed:#x}{}",
            root.label,
            stat.p(),
            stat.mean_cash(),
            stat.trials,
            start.elapsed().as_secs_f64(),
            if immediate { "" } else { " (non-clearing)" }
        );

        self.plan_from_root(game, &hand, root, stat, belief_active)
    }

    /// Dispatch a macro-selected intent onto the existing candidate data.
    ///
    /// `Clear` and `Farm` return `None`: they continue through the normal
    /// planner, which forces economy off/on at the `immediate_clear` gate.
    /// `Setup`/`Dig` either return a direct plan or `None` when the request
    /// cannot be satisfied, in which case the Clear path below is the valid
    /// fallback.
    #[allow(clippy::too_many_arguments)]
    fn intent_plan(
        &self,
        game: &Game,
        hand: &[Card],
        set: &CandidateSet,
        best: &Candidate,
        intent: BlindIntent,
        scoring_worlds: Option<&ScoringWorlds>,
        belief_active: bool,
        joint_deadline: Option<Instant>,
        joint_evals: Option<usize>,
        start: Instant,
    ) -> Option<Plan> {
        match intent {
            BlindIntent::Clear | BlindIntent::Farm { .. } => None,
            BlindIntent::Setup {
                play_count,
                discard_count,
            } => match (play_count, discard_count) {
                (play_count, 0) => self.setup_play_plan(
                    game,
                    hand,
                    set,
                    play_count,
                    scoring_worlds,
                    belief_active,
                    joint_deadline,
                    joint_evals,
                ),
                (0, discard_count) => self.setup_discard_plan(game, hand, best, discard_count),
                // Both zero or both positive: the intent is ambiguous. Fall
                // back to Clear instead of emitting an arbitrary shape.
                _ => None,
            },
            BlindIntent::Dig {
                risk_floor,
                max_discards,
                max_hands,
            } => self.dig_plan(
                game,
                hand,
                best,
                risk_floor,
                max_discards,
                max_hands,
                scoring_worlds,
                belief_active,
                start,
            ),
        }
    }

    /// Best legal play of exactly `play_count` cards, ordered and configured
    /// like a normal play. Returns `None` when the hand cannot produce a legal
    /// play of that size, so the caller falls back to Clear.
    #[allow(clippy::too_many_arguments)]
    fn setup_play_plan(
        &self,
        game: &Game,
        hand: &[Card],
        set: &CandidateSet,
        play_count: usize,
        scoring_worlds: Option<&ScoringWorlds>,
        belief_active: bool,
        joint_deadline: Option<Instant>,
        joint_evals: Option<usize>,
    ) -> Option<Plan> {
        if play_count == 0 || play_count > 5 || play_count > hand.len() {
            return None;
        }
        let mut chosen = set
            .candidates
            .iter()
            .filter(|candidate| candidate.indices.len() == play_count)
            .min_by(|left, right| compare_scores(&left.evaluation, &right.evaluation))?
            .clone();

        if let Some(choice) = self.inner.best_play_configuration_until(
            game,
            hand,
            &chosen.indices,
            OrderGoal::Score,
            chosen.joker_order.as_deref(),
            joint_deadline,
            joint_evals,
        ) {
            chosen.indices = choice.indices;
            chosen.joker_order = choice.order;
            chosen.evaluation = aggregate_order_evaluation(
                scoring_worlds,
                &chosen.indices,
                chosen.joker_order.as_deref(),
            )
            .unwrap_or(choice.evaluation);
            chosen.joint = Some(choice.stats);
        } else {
            chosen = self.inner.order_candidate(game, hand, &chosen);
        }
        // Ordering must preserve the requested card count.
        if chosen.indices.len() != play_count {
            return None;
        }

        // The setup play's own clear probability is only known when the play
        // wins immediately. Macro re-plans after the setup action anyway, so
        // no blind rollout is spent here; unavailable estimates stay `None`.
        let remaining = (game.required_score() - game.score).max(0.0);
        let (p_clear, expected_cash) = if chosen.evaluation.min_score + 1e-9 >= remaining {
            let cash = cash_if_clears_with_order(
                game,
                hand,
                &chosen.indices,
                chosen.joker_order.as_deref(),
            );
            (Some(1.0), cash.map(|cash| cash as f64))
        } else {
            (None, None)
        };

        Some(self.plan_for_candidate(game, hand, &chosen, belief_active, p_clear, expected_cash))
    }

    /// Discard exactly `discard_count` cards, preferring the lowest keep-value
    /// cards that are not part of the current best play. Used for setup
    /// effects that pay per discarded card.
    fn setup_discard_plan(
        &self,
        game: &Game,
        hand: &[Card],
        best: &Candidate,
        discard_count: usize,
    ) -> Option<Plan> {
        if discard_count == 0
            || discard_count > 5
            || discard_count >= hand.len()
            || game.discards_remaining == 0
        {
            return None;
        }
        let indices = lowest_keep_indices(hand, discard_count, &best.indices);
        if indices.len() != discard_count {
            return None;
        }
        Some(self.discard_plan(indices, None, None))
    }

    /// First-approximation dig: discard low-value cards while the rollout
    /// estimate of still clearing stays at/above `risk_floor`.
    ///
    /// TODO: replace the generic keep-value discard with a target-aware card
    /// search (face cards for Faceless, particular ranks for Mail-In Rebate,
    /// and similar) once the macro supplies a target. Micro must stay general.
    #[allow(clippy::too_many_arguments)]
    fn dig_plan(
        &self,
        game: &Game,
        hand: &[Card],
        best: &Candidate,
        risk_floor: f64,
        max_discards: usize,
        max_hands: usize,
        scoring_worlds: Option<&ScoringWorlds>,
        belief_active: bool,
        start: Instant,
    ) -> Option<Plan> {
        let floor = BlindIntent::clamp_probability(risk_floor);
        // Leave at least one card in hand and one hand to clear with. Micro
        // makes one decision at a time, so `max_hands` bounds this decision's
        // dig and the remaining hands; it is not a cumulative dig counter.
        let count = max_discards
            .min(5)
            .min(game.discards_remaining)
            .min(hand.len().saturating_sub(1));
        let hands_for_dig = game.plays.saturating_sub(1).min(max_hands);
        if count == 0 || hands_for_dig == 0 {
            return None;
        }

        let indices = lowest_keep_indices(hand, count, &best.indices);
        if indices.is_empty() {
            return None;
        }

        let worlds = self.rollout_worlds(game, scoring_worlds);
        if worlds.is_empty() {
            return None;
        }
        let deadline = self.search_budget.map(|budget| start + budget);

        let play_action = RootAction {
            play: Some(best.indices.iter().map(|index| hand[*index]).collect()),
            discard: None,
            play_indices: Some(best.indices.clone()),
            discard_indices: None,
            joker_order: best.joker_order.clone(),
        };
        let discard_action = RootAction {
            play: None,
            discard: Some(indices.iter().map(|index| hand[*index]).collect()),
            play_indices: None,
            discard_indices: Some(indices.clone()),
            joker_order: None,
        };

        let play_stats = self.action_stats(game, &play_action, &worlds, deadline);
        let discard_stats = self.action_stats(game, &discard_action, &worlds, deadline);

        if let Some(stats) = discard_stats
            && stats.trials > 0
            && stats.p() + 1e-9 >= floor
        {
            return Some(self.discard_plan(indices, Some(stats.p()), Some(stats.mean_cash())));
        }

        let (p_clear, expected_cash) = match play_stats {
            Some(stats) if stats.trials > 0 => (Some(stats.p()), Some(stats.mean_cash())),
            _ => (None, None),
        };
        Some(self.plan_for_candidate(game, hand, best, belief_active, p_clear, expected_cash))
    }

    /// Plan for a concrete play candidate, using the same prediction path as a
    /// planner root and then overriding the optional rollout estimates.
    fn plan_for_candidate(
        &self,
        game: &Game,
        hand: &[Card],
        candidate: &Candidate,
        belief_active: bool,
        p_clear: Option<f64>,
        expected_cash: Option<f64>,
    ) -> Plan {
        let root = play_root("intent", hand, candidate);
        let mut plan = self.plan_from_root(game, hand, &root, &Stats::default(), belief_active);
        plan.p_clear = p_clear;
        plan.expected_cash = expected_cash;
        plan
    }

    fn discard_plan(
        &self,
        indices: Vec<usize>,
        p_clear: Option<f64>,
        expected_cash: Option<f64>,
    ) -> Plan {
        Plan {
            joker_order: None,
            hand_order: None,
            action: Action::Discard(indices),
            play_count: 0,
            fallback_play: Vec::new(),
            predicted: None,
            p_clear,
            expected_cash,
        }
    }

    /// If any play is guaranteed to clear the blind, take the best one by
    /// cash-out money. Discarding when a winning hand exists is never useful.
    /// Returns the rush plan plus every viable clearing line so the economy
    /// planner can try their reserve sets.
    #[allow(clippy::too_many_arguments)]
    fn immediate_clear(
        &self,
        game: &Game,
        hand: &[Card],
        top: &[Candidate],
        money: Option<&Candidate>,
        worlds: Option<&ScoringWorlds>,
        joint_deadline: Option<Instant>,
        joint_evals: Option<usize>,
    ) -> Option<(Plan, Vec<ClearLine>)> {
        let remaining = (game.required_score() - game.score).max(0.0);
        let mut candidates = Vec::new();
        let mut seen: HashSet<Vec<usize>> = HashSet::new();

        for candidate in top.iter().take(4).chain(money) {
            let mut key = candidate.indices.clone();
            key.sort_unstable();
            if seen.insert(key) {
                candidates.push(candidate.clone());
            }
        }

        let mut viable: Vec<ClearLine> = Vec::new();
        for candidate in candidates {
            if candidate.evaluation.min_score < remaining {
                continue;
            }
            if let Some(cash) = cash_if_clears_with_order(
                game,
                hand,
                &candidate.indices,
                candidate.joker_order.as_deref(),
            ) {
                viable.push(ClearLine { cash, candidate });
            }
        }

        viable.sort_by(|left, right| {
            right.cash.cmp(&left.cash).then_with(|| {
                compare_scores(&left.candidate.evaluation, &right.candidate.evaluation)
            })
        });
        if !viable.is_empty() {
            debug!("top clear lines ({} viable):", viable.len());
        }
        for (rank, line) in viable.iter().take(TOP_LINE_LOG_LIMIT).enumerate() {
            let cards = line
                .candidate
                .indices
                .iter()
                .map(|index| card_display(&hand[*index]))
                .collect::<Vec<_>>()
                .join(" ");
            debug!(
                "  #{} play cards={} score~{:.0} ({}..{}) cash=${}",
                rank + 1,
                cards,
                line.candidate.evaluation.score,
                line.candidate.evaluation.min_score,
                line.candidate.evaluation.max_score,
                line.cash
            );
        }

        // Re-order the two best clearing plays for cash. This is the last-hand
        // case: score is already sufficient, so money wins.
        for line in viable.iter_mut().take(2) {
            let Some(choice) = self.inner.best_play_configuration_until(
                game,
                hand,
                &line.candidate.indices,
                OrderGoal::Cash,
                line.candidate.joker_order.as_deref(),
                joint_deadline,
                joint_evals,
            ) else {
                continue;
            };
            let evaluation = match aggregate_order_evaluation(
                worlds,
                &choice.indices,
                choice.order.as_deref(),
            ) {
                Some(evaluation) => evaluation,
                None => choice.evaluation.clone(),
            };
            if evaluation.min_score < remaining {
                continue;
            }
            let Some(expected_cash) = choice.cash else {
                continue;
            };
            // The order proxy omits the blind reward, so confirm the chosen
            // order with a real play before comparing it to other candidates.
            let Some(cash) =
                cash_if_clears_with_order(game, hand, &choice.indices, choice.order.as_deref())
            else {
                continue;
            };
            debug!(
                "cash order for {:?}: expected ${} scoring money, actual ${}",
                line.candidate.indices, expected_cash, cash
            );
            if cash > line.cash {
                line.cash = cash;
                line.candidate.indices = choice.indices;
                line.candidate.joker_order = choice.order;
                line.candidate.evaluation = evaluation;
                line.candidate.joint = Some(choice.stats);
            }
        }
        viable.sort_by(|left, right| {
            right.cash.cmp(&left.cash).then_with(|| {
                compare_scores(&left.candidate.evaluation, &right.candidate.evaluation)
            })
        });

        let best = viable.first()?.clone();
        if let Some(joint) = &best.candidate.joint {
            log_joint("micro joint (cash)", joint);
        }
        info!(
            "immediate clear: {:?} for ${} (min score {} vs remaining {})",
            best.candidate.indices, best.cash, best.candidate.evaluation.min_score, remaining
        );

        let plan = self.clear_plan(game, hand, best.cash, &best.candidate, worlds.is_some());
        Some((plan, viable))
    }

    fn clear_plan(
        &self,
        game: &Game,
        hand: &[Card],
        cash: usize,
        candidate: &Candidate,
        belief_active: bool,
    ) -> Plan {
        let order = hand_permutation(hand.len(), &candidate.indices);
        let identity = order
            .iter()
            .enumerate()
            .all(|(index, value)| index == *value);
        let played_cards: Vec<Card> = candidate.indices.iter().map(|index| hand[*index]).collect();
        // With belief worlds the candidate evaluation is the aggregate
        // expectation; do not report one representative world as the result.
        let predicted = if belief_active {
            Some(candidate.evaluation.clone())
        } else {
            reordered_game(game, candidate.joker_order.as_deref()).calc_score_pure(&played_cards)
        };
        Plan {
            joker_order: candidate.joker_order.clone(),
            hand_order: if identity { None } else { Some(order) },
            action: Action::Play,
            play_count: candidate.indices.len(),
            fallback_play: candidate.indices.clone(),
            predicted,
            p_clear: Some(1.0),
            expected_cash: Some(cash as f64),
        }
    }

    fn action_stats(
        &self,
        game: &Game,
        action: &RootAction,
        worlds: &[World],
        deadline: Option<Instant>,
    ) -> Option<Stats> {
        let evaluate = |(trial, world): (usize, &World)| {
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return None;
            }
            let seed = game
                .seed
                .wrapping_add((trial as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            search::evaluate_root(
                game,
                action,
                world,
                &self.inner,
                &Strategy::Rush,
                self.recursive_depth,
                deadline,
                seed,
            )
        };

        let outcomes: Vec<Option<Trial>> = if self.inner.can_parallelize(worlds.len()) {
            worlds.par_iter().enumerate().map(evaluate).collect()
        } else {
            worlds.iter().enumerate().map(evaluate).collect()
        };

        let mut stats = Stats::default();
        for trial in outcomes.into_iter().flatten() {
            stats.add(trial);
        }
        if stats.trials == 0 { None } else { Some(stats) }
    }

    /// Evaluate an economy action and then restore the finisher's joker order
    /// before rolling the rest of the blind. A money joker order is only for
    /// the farm/discard hand; the finisher is ordered for score again.
    fn economy_action_stats(
        &self,
        game: &Game,
        action: &RootAction,
        finisher_order: Option<&Vec<usize>>,
        strategy: &Strategy,
        worlds: &[World],
        deadline: Option<Instant>,
    ) -> Option<Stats> {
        let evaluate = |(trial, world): (usize, &World)| {
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return None;
            }
            let seed = game
                .seed
                .wrapping_add((trial as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut sim = game.clone();
            sim.deck = balatro_rs::deck::Deck::from_cards(world.deck.clone());
            if let Some(hand) = &world.hand {
                sim.available =
                    EngineAvailable::from_cards(hand.iter().map(|card| (*card, false)).collect());
            }
            sim.reseed(seed);
            if let Some(order) = &action.joker_order {
                sim.jokers = order
                    .iter()
                    .map(|index| game.jokers[*index].clone())
                    .collect();
            }
            // With Amber Acorn the true lineup order is hidden. Each rolled
            // world carries its own sampled permutation instead.
            if let Some(jokers) = &world.jokers {
                sim.jokers = jokers.clone();
            }
            sim.register_jokers();
            match action.resolve(world.hand.as_deref()) {
                Some(rollout::Resolved::Play(cards)) => {
                    rollout::select_cards(&mut sim, &cards);
                    if sim.handle_action(EngineAction::Play()).is_err() {
                        return None;
                    }
                }
                Some(rollout::Resolved::Discard(cards)) => {
                    rollout::select_cards(&mut sim, &cards);
                    if sim.handle_action(EngineAction::Discard()).is_err() {
                        return None;
                    }
                }
                None => return None,
            }
            match finisher_order {
                Some(order) => {
                    sim.jokers = order
                        .iter()
                        .map(|index| game.jokers[*index].clone())
                        .collect();
                }
                None => {
                    // Keep the sampled permutation when Jokers are hidden.
                    if world.jokers.is_none() {
                        sim.jokers = game.jokers.clone();
                    }
                }
            }
            sim.register_jokers();
            rollout::policy_value(&sim, &self.inner, strategy, seed, deadline)
        };

        let outcomes: Vec<Option<Trial>> = if self.inner.can_parallelize(worlds.len()) {
            worlds.par_iter().enumerate().map(evaluate).collect()
        } else {
            worlds.iter().enumerate().map(evaluate).collect()
        };

        let mut stats = Stats::default();
        for trial in outcomes.into_iter().flatten() {
            stats.add(trial);
        }
        if stats.trials == 0 { None } else { Some(stats) }
    }

    /// `Farm(k)` blind economy: when clearing is already guaranteed, compare
    /// the best rush plan against up to `farm_finishers` finishers with `k`
    /// farm hands before the finisher. One rollout follows the whole sequence
    /// through `Strategy::Farm`. Re-evaluated after every action by `decide`.
    #[allow(clippy::too_many_arguments)]
    fn blind_economy(
        &self,
        game: &Game,
        hand: &[Card],
        base_set: &CandidateSet,
        clear: &[ClearLine],
        money: Option<&Candidate>,
        start: Instant,
        joint_deadline: Option<Instant>,
        joint_evals: Option<usize>,
        belief_worlds: Option<&ScoringWorlds>,
        farm_floor: Option<f64>,
    ) -> Option<Plan> {
        // `Farm` intent forces the economy path even when the config leaves
        // farming and economic discards off.
        let force = farm_floor.is_some();
        let floor = farm_floor.unwrap_or(1.0 - self.farm_risk);
        if !self.allow_farming && !self.econ_discards && !force {
            return None;
        }

        let mut worlds = self.rollout_worlds(game, belief_worlds);
        worlds.truncate(self.farm_worlds);
        if worlds.is_empty() {
            return None;
        }
        let deadline = self.search_budget.map(|budget| start + budget);
        let required = game.required_score();

        // Baseline every candidate finisher first so farm lines compete with
        // the best rush plan instead of each finisher's own cash.
        let mut finishers: Vec<Finisher> = Vec::new();
        for line in clear.iter().take(self.farm_finishers) {
            let rush_cards: Vec<Card> = line
                .candidate
                .indices
                .iter()
                .map(|index| hand[*index])
                .collect();
            if rush_cards.is_empty() {
                continue;
            }
            let rush_action = RootAction {
                play: Some(rush_cards.clone()),
                discard: None,
                play_indices: Some(line.candidate.indices.clone()),
                discard_indices: None,
                joker_order: line.candidate.joker_order.clone(),
            };
            let Some(rush_stats) = self.action_stats(game, &rush_action, &worlds, deadline) else {
                continue;
            };
            if rush_stats.trials != worlds.len() || rush_stats.p() + 1e-9 < floor {
                continue;
            }
            let reserve: HashSet<usize> = if self.reserve_finisher {
                rush_cards.iter().map(|card| card.id).collect()
            } else {
                HashSet::new()
            };
            let finisher_rank = if self.reserve_finisher {
                play_rank(game, hand, &line.candidate.indices)
            } else {
                None
            };
            finishers.push(Finisher {
                candidate: line.candidate.clone(),
                reserve,
                finisher_rank,
                rush_cash: rush_stats.mean_cash() * self.money_weight,
            });
        }
        if finishers.is_empty() {
            return None;
        }
        let rush_baseline = finishers
            .iter()
            .map(|finisher| finisher.rush_cash)
            .fold(f64::MIN, f64::max);

        let mut best: Option<(f64, Plan, String)> = None;

        for finisher in &finishers {
            let mut finisher_best: Option<(f64, usize)> = None;

            let max_k = game.plays.saturating_sub(1).min(self.farm_max_k);
            if (self.allow_farming || force) && max_k > 0 {
                let roots = self.farm_roots(
                    game,
                    hand,
                    base_set,
                    required,
                    &finisher.reserve,
                    finisher.finisher_rank,
                    money,
                    joint_deadline,
                    joint_evals,
                    belief_worlds,
                );
                for k in 1..=max_k {
                    for root in &roots {
                        let cards: Vec<Card> =
                            root.indices.iter().map(|index| hand[*index]).collect();
                        let action = RootAction {
                            play: Some(cards),
                            discard: None,
                            play_indices: Some(root.indices.clone()),
                            discard_indices: None,
                            joker_order: root.order.clone(),
                        };
                        let strategy = Strategy::Farm {
                            remaining: k - 1,
                            reserve: finisher.reserve.iter().copied().collect(),
                            finisher_rank: finisher.finisher_rank,
                        };
                        let Some(stats) = self.economy_action_stats(
                            game,
                            &action,
                            finisher.candidate.joker_order.as_ref(),
                            &strategy,
                            &worlds,
                            deadline,
                        ) else {
                            continue;
                        };
                        if stats.trials != worlds.len() || stats.p() + 1e-9 < floor {
                            continue;
                        }
                        let cash = stats.mean_cash() * self.money_weight;
                        if finisher_best.is_none_or(|(best_cash, _)| cash > best_cash) {
                            finisher_best = Some((cash, k));
                        }
                        if cash <= rush_baseline + self.farm_min_gain {
                            continue;
                        }
                        let plan = self.farm_plan(
                            game,
                            hand,
                            root,
                            stats.p(),
                            stats.mean_cash(),
                            belief_worlds.is_some(),
                        );
                        let label = format!(
                            "farm k={k} {:?} score {}",
                            plan.fallback_play,
                            plan.predicted.as_ref().map(|p| p.score).unwrap_or(0.0)
                        );
                        if best
                            .as_ref()
                            .is_none_or(|(best_cash, _, _)| cash > *best_cash)
                        {
                            best = Some((cash, plan, label));
                        }
                    }
                }
            }

            if (self.econ_discards || force) && game.discards() > 0 {
                for indices in econ_discard_candidates(game, hand, &finisher.reserve) {
                    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
                    let action = RootAction {
                        play: None,
                        discard: Some(cards),
                        play_indices: None,
                        discard_indices: Some(indices.clone()),
                        joker_order: None,
                    };
                    let mut strategies = vec![Strategy::Rush];
                    if let Some((_, k)) = finisher_best {
                        strategies.push(Strategy::Farm {
                            remaining: k,
                            reserve: finisher.reserve.iter().copied().collect(),
                            finisher_rank: finisher.finisher_rank,
                        });
                    }
                    for strategy in strategies {
                        let label = match &strategy {
                            Strategy::Rush => format!("econ discard {indices:?}"),
                            Strategy::Farm { remaining, .. } => {
                                format!("econ discard {indices:?} then farm k={remaining}")
                            }
                        };
                        let Some(stats) = self.economy_action_stats(
                            game,
                            &action,
                            finisher.candidate.joker_order.as_ref(),
                            &strategy,
                            &worlds,
                            deadline,
                        ) else {
                            continue;
                        };
                        if stats.trials != worlds.len() || stats.p() + 1e-9 < floor {
                            continue;
                        }
                        let cash = stats.mean_cash() * self.money_weight;
                        if cash <= rush_baseline + self.farm_min_gain {
                            continue;
                        }
                        let plan = Plan {
                            joker_order: None,
                            hand_order: None,
                            action: Action::Discard(indices.clone()),
                            play_count: 0,
                            fallback_play: Vec::new(),
                            predicted: None,
                            p_clear: Some(stats.p()),
                            expected_cash: Some(stats.mean_cash()),
                        };
                        if best
                            .as_ref()
                            .is_none_or(|(best_cash, _, _)| cash > *best_cash)
                        {
                            best = Some((cash, plan, label));
                        }
                    }
                }
            }
        }

        if let Some((cash, plan, label)) = &best {
            info!(
                "micro economy: {label} cash {:.1} vs rush {:.1} (p {:.2})",
                cash,
                rush_baseline,
                plan.p_clear.unwrap_or(0.0)
            );
        }
        best.map(|(_, plan, _)| plan)
    }

    /// Build money-optimised below-target farm roots, one joint Money
    /// configuration per root. The root is the first farm hand; the strategy
    /// rollout farms the rest.
    #[allow(clippy::too_many_arguments)]
    fn farm_roots(
        &self,
        game: &Game,
        hand: &[Card],
        base_set: &CandidateSet,
        required: f64,
        reserve: &HashSet<usize>,
        finisher_rank: Option<HandRank>,
        money: Option<&Candidate>,
        joint_deadline: Option<Instant>,
        joint_evals: Option<usize>,
        worlds: Option<&ScoringWorlds>,
    ) -> Vec<JointChoice> {
        let mut candidates: Vec<Candidate> = Vec::new();
        if let Some(money) = money {
            candidates.push(money.clone());
        }
        candidates.extend(
            self.inner
                .money_plays_below_from(game, hand, base_set, required, reserve, 8, worlds),
        );

        let mut seen = HashSet::new();
        candidates.retain(|candidate| {
            let mut key = candidate.indices.clone();
            key.sort_unstable();
            seen.insert(key)
        });
        candidates.truncate(4);

        let mut roots = Vec::new();
        for candidate in candidates {
            if candidate.evaluation.max_score + game.score >= required {
                continue;
            }
            if candidate
                .indices
                .iter()
                .any(|index| reserve.contains(&hand[*index].id))
            {
                continue;
            }
            let rank = play_rank(game, hand, &candidate.indices);
            if let Some(rank) = rank
                && !farm_rank_allowed(game, rank, finisher_rank)
            {
                continue;
            }

            let Some(mut choice) = self.inner.best_play_configuration_until(
                game,
                hand,
                &candidate.indices,
                OrderGoal::Money,
                candidate.joker_order.as_deref(),
                joint_deadline,
                joint_evals,
            ) else {
                continue;
            };
            if let Some(worlds) = worlds
                && let Some((evaluation, _)) =
                    worlds.aggregate_play(&choice.indices, choice.order.as_deref(), true)
            {
                choice.evaluation = evaluation;
            }
            if choice.evaluation.max_score + game.score >= required {
                continue;
            }
            if choice
                .indices
                .iter()
                .any(|index| reserve.contains(&hand[*index].id))
            {
                continue;
            }
            let choice_rank = play_rank(game, hand, &choice.indices);
            if let Some(rank) = choice_rank
                && !farm_rank_allowed(game, rank, finisher_rank)
            {
                continue;
            }
            roots.push(choice);
        }
        roots
    }

    fn farm_plan(
        &self,
        game: &Game,
        hand: &[Card],
        root: &JointChoice,
        p_clear: f64,
        expected_cash: f64,
        belief_active: bool,
    ) -> Plan {
        let order = hand_permutation(hand.len(), &root.indices);
        let identity = order
            .iter()
            .enumerate()
            .all(|(index, value)| index == *value);
        let cards: Vec<Card> = root.indices.iter().map(|index| hand[*index]).collect();
        // `root.evaluation` is already aggregated over belief worlds when one
        // is active; the representative-world full evaluation is for the
        // visible path only.
        let predicted = if belief_active {
            Some(root.evaluation.clone())
        } else {
            reordered_game(game, root.order.as_deref()).calc_score_pure(&cards)
        };
        Plan {
            joker_order: root.order.clone(),
            hand_order: if identity { None } else { Some(order) },
            action: Action::Play,
            play_count: root.indices.len(),
            fallback_play: root.indices.clone(),
            predicted,
            p_clear: Some(p_clear),
            expected_cash: Some(expected_cash),
        }
    }

    fn fallback_plan(
        &self,
        game: &Game,
        hand: &[Card],
        best: &Candidate,
        joker_order: Option<Vec<usize>>,
        belief_active: bool,
    ) -> Plan {
        let evaluation = if belief_active {
            // `best.evaluation` is the aggregate over belief worlds.
            best.evaluation.clone()
        } else {
            match &joker_order {
                Some(order) => {
                    let mut variant = game.clone();
                    variant.jokers = order
                        .iter()
                        .map(|index| game.jokers[*index].clone())
                        .collect();
                    let cards: Vec<Card> = best.indices.iter().map(|index| hand[*index]).collect();
                    variant
                        .calc_score_pure_summary(&cards)
                        .unwrap_or_else(|| best.evaluation.clone())
                }
                None => best.evaluation.clone(),
            }
        };
        let root = RootCandidate {
            label: "fallback".to_string(),
            kind: RootKind::Play {
                indices: best.indices.clone(),
                evaluation,
            },
            action: RootAction {
                play: Some(best.indices.iter().map(|index| hand[*index]).collect()),
                discard: None,
                play_indices: Some(best.indices.clone()),
                discard_indices: None,
                joker_order,
            },
            joint: best.joint.clone(),
        };
        let mut plan = self.plan_from_root(game, hand, &root, &Stats::default(), belief_active);
        plan.p_clear = None;
        plan.expected_cash = None;
        plan
    }

    #[allow(clippy::too_many_arguments)]
    fn build_roots(
        &self,
        game: &Game,
        hand: &[Card],
        top: &[Candidate],
        money: Option<&Candidate>,
        joint_deadline: Option<Instant>,
        joint_evals: Option<usize>,
        worlds: Option<&ScoringWorlds>,
    ) -> Vec<RootCandidate> {
        let mut roots = Vec::new();
        let mut seen: HashSet<(u8, Vec<usize>)> = HashSet::new();

        let base = &top[0];
        let to_clear = game.score + base.evaluation.score >= game.required_score();
        let discard_slots = if to_clear { 1 } else { 3 };

        // Discards preserve the hand (and therefore the unused-hand bonus), so
        // give the larger kicker discards real root slots when the current
        // hand cannot clear. Never offer a discard root with no discards left:
        // the simulator rejects the action, which would otherwise turn a
        // rollout into a blind-step failure.
        if game.discards_remaining > 0 {
            for (index, indices) in discard_candidates(hand, &base.indices)
                .into_iter()
                .take(discard_slots)
                .enumerate()
            {
                let mut key: Vec<usize> = indices.clone();
                key.sort_unstable();
                if !seen.insert((1, key)) {
                    continue;
                }
                let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
                roots.push(RootCandidate {
                    label: format!("discard:{}", index + 1),
                    kind: RootKind::Discard {
                        indices: indices.clone(),
                    },
                    action: RootAction {
                        play: None,
                        discard: Some(cards),
                        play_indices: None,
                        discard_indices: Some(indices.clone()),
                        joker_order: None,
                    },
                    joint: None,
                });
            }
        }

        let score_slots = if to_clear { 4 } else { 3 };
        for (index, candidate) in top.iter().take(score_slots).enumerate() {
            add_play_root(
                &mut roots,
                &mut seen,
                format!("play:score:{}", index + 1),
                hand,
                candidate,
            );
        }

        // Deliberate setup plays: one best play per made-hand rank.
        for (index, candidate) in top
            .iter()
            .filter(|candidate| candidate.rank.is_some())
            .take(self.inner.rank_candidates)
            .enumerate()
        {
            add_play_root(
                &mut roots,
                &mut seen,
                format!("play:rank:{}", index + 1),
                hand,
                candidate,
            );
        }

        if let Some(candidate) = money {
            add_play_root(
                &mut roots,
                &mut seen,
                "play:money:1".to_string(),
                hand,
                candidate,
            );
        }

        let used: HashSet<usize> = base.indices.iter().copied().collect();
        let mut kickers: Vec<usize> = (0..hand.len())
            .filter(|index| {
                !used.contains(index) && hand[*index].enhancement != Some(Enhancement::Gold)
            })
            .collect();
        kickers.sort_by_key(|index| hand[*index].value);
        kickers.truncate(5usize.saturating_sub(base.indices.len()));

        if !kickers.is_empty() {
            let mut indices = base.indices.clone();
            indices.extend(kickers);
            let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
            let base_game = reordered_game(game, base.joker_order.as_deref());
            // With belief/Joker worlds the candidate must be judged by the
            // permutation aggregate, not one representative lineup.
            let evaluation = worlds
                .and_then(|worlds| worlds.aggregate_play(&indices, None, true))
                .map(|(evaluation, _)| evaluation)
                .or_else(|| base_game.calc_score_pure_summary(&cards));
            if let Some(evaluation) = evaluation
                && evaluation.score + 1e-6 >= base.evaluation.score
                && evaluation.money_delta + 1e-6 >= base.evaluation.money_delta
            {
                // Kickers can change the made hand, so re-optimise for the
                // actual cycle play rather than reusing the base order.
                let (indices, order, mut evaluation, joint) = self
                    .inner
                    .best_play_configuration_until(
                        game,
                        hand,
                        &indices,
                        OrderGoal::Score,
                        base.joker_order.as_deref(),
                        joint_deadline,
                        joint_evals,
                    )
                    .map(|choice| {
                        (
                            choice.indices,
                            choice.order,
                            choice.evaluation,
                            Some(choice.stats),
                        )
                    })
                    .unwrap_or((
                        indices,
                        base.joker_order.clone(),
                        evaluation,
                        base.joint.clone(),
                    ));
                if let Some(worlds) = worlds
                    && let Some((aggregate, _)) = worlds.aggregate_play(&indices, None, true)
                {
                    evaluation = aggregate;
                }
                let candidate = Candidate {
                    indices,
                    evaluation,
                    joker_order: order,
                    rank: None,
                    joint,
                };
                add_play_root(
                    &mut roots,
                    &mut seen,
                    "play:cycle".to_string(),
                    hand,
                    &candidate,
                );
            }
        }

        roots.truncate(self.root_candidates);
        roots
    }

    fn plan_from_root(
        &self,
        game: &Game,
        hand: &[Card],
        root: &RootCandidate,
        stats: &Stats,
        belief_active: bool,
    ) -> Plan {
        let p_clear = Some(stats.p());
        let expected_cash = Some(stats.mean_cash());
        let joker_order = root.action.joker_order.clone();

        match &root.kind {
            RootKind::Play {
                indices,
                evaluation,
            } => {
                let order = hand_permutation(hand.len(), indices);
                let identity = order
                    .iter()
                    .enumerate()
                    .all(|(index, value)| index == *value);
                // Rankings use the cheap summary score. Visible hands report
                // the bit-exact full evaluation of the played cards; with
                // belief worlds the candidate evaluation is already the
                // aggregate expectation, so it is the prediction.
                let predicted = if belief_active {
                    Some(evaluation.clone())
                } else {
                    root.action.play.as_ref().and_then(|cards| {
                        let variant = reordered_game(game, root.action.joker_order.as_deref());
                        variant.calc_score_pure(cards)
                    })
                };
                Plan {
                    joker_order,
                    hand_order: if identity { None } else { Some(order) },
                    action: Action::Play,
                    play_count: indices.len(),
                    fallback_play: indices.clone(),
                    predicted,
                    p_clear,
                    expected_cash,
                }
            }
            RootKind::Discard { indices } => Plan {
                joker_order,
                hand_order: None,
                action: Action::Discard(indices.clone()),
                play_count: 0,
                fallback_play: Vec::new(),
                predicted: None,
                p_clear,
                expected_cash,
            },
        }
    }

    fn world_base_seed(&self, game: &Game) -> u64 {
        self.world_seed.unwrap_or_else(|| state_seed(game))
    }

    /// Build the bench/matrix belief from the true hand.
    ///
    /// The live engine passes observed sort patterns through
    /// [`Self::decide_with_belief`] instead; this helper is the only place the
    /// planner derives hidden sort patterns from the true hidden identities.
    /// It is therefore simulation-only, never a live no-peek path.
    fn simulation_belief(&self, game: &Game) -> BeliefHand {
        let cards = game.available.cards();
        let hidden_ids = game.hidden_card_ids();
        BeliefHand::from_game(game, None, None).with_patterns_from_hand(&cards, hidden_ids)
    }

    /// Build the paired rollout samples for this decision.
    ///
    /// Each trial gets its draw-pile shuffle from the same deterministic seed
    /// sequence as before. When belief worlds are active, the trial is also
    /// paired with one sampled complete hand so p_clear and expected cash are
    /// beliefs over hidden identities, not properties of world 0. When Joker
    /// worlds are active, the trial is paired with one sampled Joker
    /// permutation. Hand, Joker, and deck samples share the world index, so the
    /// world count stays `self.worlds`; they are paired, not crossed.
    fn rollout_worlds(&self, game: &Game, scoring: Option<&ScoringWorlds>) -> Vec<World> {
        let deck = game.deck.cards();
        let base = self.world_base_seed(game);
        let count = self.worlds;
        let hands: Option<Vec<Vec<Card>>> =
            scoring.filter(|worlds| worlds.hand_world).map(|scoring| {
                scoring
                    .games
                    .iter()
                    .map(|world| world.available.cards())
                    .collect()
            });
        let jokers: Option<Vec<Vec<Jokers>>> =
            scoring.filter(|worlds| worlds.joker_world).map(|scoring| {
                scoring
                    .games
                    .iter()
                    .map(|world| world.jokers.clone())
                    .collect()
            });
        (0..count)
            .map(|trial| {
                let mut rng = StdRng::seed_from_u64(splitmix64(base ^ WORLD_DOMAIN ^ trial as u64));
                let mut world = deck.clone();
                world.shuffle(&mut rng);
                World {
                    hand: hands
                        .as_ref()
                        .map(|sampled| sampled[trial % sampled.len()].clone()),
                    jokers: jokers
                        .as_ref()
                        .map(|sampled| sampled[trial % sampled.len()].clone()),
                    deck: world,
                }
            })
            .collect()
    }

    fn evaluate_root_task(
        &self,
        game: &Game,
        root: &RootCandidate,
        world: &World,
        trial: usize,
        deadline: Option<Instant>,
    ) -> Option<Trial> {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return None;
        }
        let seed = game
            .seed
            .wrapping_add((trial as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        let result = search::evaluate_root(
            game,
            &root.action,
            world,
            &self.inner,
            &Strategy::Rush,
            self.recursive_depth,
            deadline,
            seed,
        );
        // If the budget expired inside the recursive search, skip this task
        // instead of scoring a default failure.
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return None;
        }
        Some(
            result
                .or_else(|| {
                    rollout::simulate(
                        game,
                        &root.action,
                        world,
                        &self.inner,
                        &Strategy::Rush,
                        seed,
                        deadline,
                    )
                })
                .unwrap_or(Trial {
                    cleared: false,
                    cash: 0,
                    margin: 0.0,
                    progress: game.score,
                }),
        )
    }

    /// Evaluate one complete world. Once a world starts it runs to the end,
    /// so every root keeps the same paired sample count; the budget only
    /// decides whether another world starts.
    fn evaluate_world(
        &self,
        game: &Game,
        roots: &[RootCandidate],
        world: &World,
        trial: usize,
        deadline: Option<Instant>,
    ) -> Option<Vec<Trial>> {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return None;
        }
        // Once a world starts, finish it. The deadline only gates new worlds;
        // cutting inside a world loses paired samples and wastes the work
        // already done for the other roots.
        roots
            .iter()
            .map(|root| self.evaluate_root_task(game, root, world, trial, None))
            .collect()
    }

    fn evaluate(&self, game: &Game, roots: &[RootCandidate], worlds: &[World]) -> Vec<Stats> {
        let start = Instant::now();
        let deadline = self.search_budget.map(|budget| start + budget);

        let outcomes: Vec<Option<Vec<Trial>>> = if self.parallel {
            worlds
                .par_iter()
                .enumerate()
                .map(|(trial, world)| self.evaluate_world(game, roots, world, trial, deadline))
                .collect()
        } else {
            worlds
                .iter()
                .enumerate()
                .map(|(trial, world)| self.evaluate_world(game, roots, world, trial, deadline))
                .collect()
        };

        let mut stats = vec![Stats::default(); roots.len()];
        for trials in outcomes.into_iter().flatten() {
            for (index, trial) in trials.into_iter().enumerate() {
                stats[index].add(trial);
            }
        }
        debug!(
            "evaluate: worlds={} roots={} trials={} took {:.2}s",
            worlds.len(),
            roots.len(),
            stats.first().map_or(0, |stats| stats.trials),
            start.elapsed().as_secs_f64()
        );
        stats
    }
}

/// Distinguishes world shuffles from scoring RNG derived from the same seed.
const WORLD_DOMAIN: u64 = 0x5DEE_CE66_D1CE_4E5B;

/// Distinguishes sampled Joker permutations from deck/hand world shuffles.
const JOKER_WORLD_DOMAIN: u64 = 0xA3B1_95F0_2C7E_11D9;

/// How many candidate roots the debug breakdown prints per decision.
const TOP_LINE_LOG_LIMIT: usize = 8;

/// Whether any card in the current hand is hidden from the player.
///
/// Hidden draw/discard cards do not affect planning; only hand slots do.
fn hand_has_hidden(game: &Game) -> bool {
    game.available
        .cards()
        .iter()
        .any(|card| game.is_card_hidden(card.id))
}

/// Whether the Joker positions are unknown to the player (Amber Acorn).
///
/// The set of Jokers is still known; only the shuffled order is hidden. Every
/// chosen order has the same expected value, so Joker-order optimisation is
/// disabled and permutations are sampled for scoring and rollouts instead.
fn joker_order_is_hidden(game: &Game) -> bool {
    game.has_hidden_jokers() || game.active_boss() == Some(BossBlind::AmberAcorn)
}

/// Stable per-state seed, so a decision is reproducible and different states
/// do not reuse the same shuffle pattern.
fn state_seed(game: &Game) -> u64 {
    let mix = |hash: u64, value: u64| (hash ^ value).wrapping_mul(0x0000_0100_0000_01b3);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    hash = mix(hash, game.seed);
    hash = mix(hash, game.ante_current.value() as u64);
    hash = mix(hash, game.round as u64);
    hash = mix(hash, game.score.to_bits());
    hash = mix(hash, game.required_score().to_bits());
    hash = mix(hash, game.plays as u64);
    hash = mix(hash, game.discards_remaining as u64);
    // Hidden hand slots contribute only a count: neither their ids nor their
    // true values may influence the world shuffle.
    let mut visible: Vec<usize> = Vec::new();
    let mut hidden = 0u64;
    for card in game.available.cards() {
        if game.is_card_hidden(card.id) {
            hidden += 1;
        } else {
            visible.push(card.id);
        }
    }
    visible.sort_unstable();
    for id in visible {
        hash = mix(hash, id as u64);
    }
    hash = mix(hash, hidden);
    hash
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut mixed = value;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

/// Sample `k` deterministic permutations of `0..count`.
///
/// Amber Acorn's client shuffle is uniform but not seed-reproducible here, so
/// sampling with replacement from the same uniform distribution is the
/// expected-value-equivalent choice.
fn sample_joker_orders(count: usize, k: usize, seed: u64) -> Vec<Vec<usize>> {
    (0..k.max(1))
        .map(|trial| {
            let mut rng =
                StdRng::seed_from_u64(splitmix64(seed ^ JOKER_WORLD_DOMAIN ^ trial as u64));
            let mut order: Vec<usize> = (0..count).collect();
            order.shuffle(&mut rng);
            order
        })
        .collect()
}

/// Clone a game and install one Joker permutation, rebuilding the effect
/// registry because Blueprint/Brainstorm resolve by position.
fn joker_world_game(game: &Game, order: &[usize]) -> Game {
    let mut world = game.clone();
    world.jokers = order
        .iter()
        .map(|index| game.jokers[*index].clone())
        .collect();
    world.register_jokers();
    world
}

fn log_joint(prefix: &str, stats: &JointStats) {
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

fn sorted_key(indices: &[usize]) -> Vec<usize> {
    let mut key = indices.to_vec();
    key.sort_unstable();
    key
}

/// A rough "how much would I lose if this card disappeared" value used by
/// intent-driven discards. This is a generic card heuristic (rank chips plus
/// enhancement/seal/edition), deliberately not a Joker-specific target search.
fn card_keep_value(card: &Card) -> i32 {
    let mut value = card.chips() as i32;
    if card.enhancement.is_some() {
        value += 4;
    }
    if card.seal.is_some() {
        value += 3;
    }
    value
        + match card.edition {
            Edition::Base => 0,
            Edition::Foil => 6,
            Edition::Holographic => 8,
            Edition::Polychrome | Edition::Negative => 10,
        }
}

/// Lowest keep-value indices, preferring cards that are not part of
/// `essential` (the current best play). Ties break on card id, then position,
/// so the selection is deterministic.
fn lowest_keep_indices(hand: &[Card], count: usize, essential: &[usize]) -> Vec<usize> {
    let essential: HashSet<usize> = essential.iter().copied().collect();
    let mut indices: Vec<usize> = (0..hand.len()).collect();
    indices.sort_by_key(|&index| {
        (
            essential.contains(&index),
            card_keep_value(&hand[index]),
            hand[index].id,
            index,
        )
    });
    indices.truncate(count.min(hand.len()));
    indices.sort_unstable();
    indices
}

fn play_root(label: impl Into<String>, hand: &[Card], candidate: &Candidate) -> RootCandidate {
    RootCandidate {
        label: label.into(),
        kind: RootKind::Play {
            indices: candidate.indices.clone(),
            evaluation: candidate.evaluation.clone(),
        },
        action: RootAction {
            play: Some(candidate.indices.iter().map(|index| hand[*index]).collect()),
            discard: None,
            play_indices: Some(candidate.indices.clone()),
            discard_indices: None,
            joker_order: candidate.joker_order.clone(),
        },
        joint: candidate.joint.clone(),
    }
}

fn add_play_root(
    roots: &mut Vec<RootCandidate>,
    seen: &mut HashSet<(u8, Vec<usize>)>,
    label: String,
    hand: &[Card],
    candidate: &Candidate,
) {
    let mut key = candidate.indices.clone();
    key.sort_unstable();
    if !seen.insert((0, key)) {
        return;
    }
    roots.push(play_root(label, hand, candidate));
}

fn roots_placeholder(candidate: &Candidate) -> RootCandidate {
    RootCandidate {
        label: "fallback".to_string(),
        kind: RootKind::Play {
            indices: candidate.indices.clone(),
            evaluation: candidate.evaluation.clone(),
        },
        action: RootAction {
            play: Some(Vec::new()),
            discard: None,
            play_indices: Some(candidate.indices.clone()),
            discard_indices: None,
            joker_order: candidate.joker_order.clone(),
        },
        joint: candidate.joint.clone(),
    }
}

fn choose(stats: &[Stats], roots: &[RootCandidate], epsilon: f64) -> Option<usize> {
    let valid: Vec<usize> = (0..stats.len())
        .filter(|index| stats[*index].trials > 0)
        .collect();
    if valid.is_empty() {
        return None;
    }

    let best_p = valid
        .iter()
        .map(|index| stats[*index].p())
        .fold(0.0, f64::max);

    if best_p <= 0.0 {
        return valid.into_iter().max_by(|left, right| {
            stats[*left]
                .mean_progress()
                .partial_cmp(&stats[*right].mean_progress())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let threshold = if best_p >= 1.0 - 1e-9 {
        1.0 - epsilon
    } else {
        best_p - epsilon
    };

    let mut best: Option<(usize, f64, f64, f64, bool)> = None;
    for index in &valid {
        let p = stats[*index].p();
        if p + 1e-9 < threshold {
            continue;
        }
        let cash = stats[*index].mean_cash();
        let margin = stats[*index].mean_margin();
        let is_play = matches!(roots[*index].kind, RootKind::Play { .. });
        let better = best.is_none_or(|(_, best_cash, best_p, best_margin, best_is_play)| {
            cash > best_cash + 1e-9
                || ((cash - best_cash).abs() <= 1e-9
                    && (p > best_p + 1e-9
                        || ((p - best_p).abs() <= 1e-9
                            && (margin > best_margin + 1e-9
                                || ((margin - best_margin).abs() <= 1e-9
                                    && is_play
                                    && !best_is_play)))))
        });
        if better {
            best = Some((*index, cash, p, margin, is_play));
        }
    }

    best.map(|(index, _, _, _, _)| index).or_else(|| {
        valid.into_iter().max_by(|left, right| {
            stats[*left]
                .p()
                .partial_cmp(&stats[*right].p())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    })
}

/// Print the candidate lines the planner found this decision, ranked by the
/// same survival-first objective the chooser uses. Each line shows the action,
/// the actual cards, the score estimate, and the rollout stats.
fn log_top_lines(roots: &[RootCandidate], stats: &[Stats], chosen: Option<usize>) {
    let mut ranked: Vec<usize> = (0..roots.len())
        .filter(|index| stats[*index].trials > 0)
        .collect();
    ranked.sort_by(|left, right| {
        stats[*right]
            .p()
            .total_cmp(&stats[*left].p())
            .then_with(|| {
                stats[*right]
                    .mean_progress()
                    .total_cmp(&stats[*left].mean_progress())
            })
            .then_with(|| {
                stats[*right]
                    .mean_cash()
                    .total_cmp(&stats[*left].mean_cash())
            })
    });

    let chosen_label = chosen
        .and_then(|index| roots.get(index))
        .map(|root| root.label.as_str())
        .unwrap_or("none");
    if ranked.is_empty() {
        debug!(
            "top lines: no completed trials ({} roots, chosen {chosen_label})",
            roots.len()
        );
        return;
    }

    debug!(
        "top lines ({} of {} roots, chosen {chosen_label}):",
        ranked.len().min(TOP_LINE_LOG_LIMIT),
        roots.len()
    );
    for (rank, index) in ranked.into_iter().take(TOP_LINE_LOG_LIMIT).enumerate() {
        let root = &roots[index];
        let stat = &stats[index];
        let cards = match (&root.action.play, &root.action.discard) {
            (Some(cards), _) | (_, Some(cards)) => {
                cards.iter().map(card_display).collect::<Vec<_>>().join(" ")
            }
            _ => String::new(),
        };
        let score = match &root.kind {
            RootKind::Play { evaluation, .. } => format!(
                " score~{:.0} ({}..{})",
                evaluation.score, evaluation.min_score, evaluation.max_score
            ),
            RootKind::Discard { .. } => String::new(),
        };
        let marker = if Some(index) == chosen {
            " <- chosen"
        } else {
            ""
        };
        debug!(
            "  #{} {} cards={}{} p={:.2} cash={:.1} progress={:.0} margin={:.0} trials={}{}",
            rank + 1,
            root.label,
            cards,
            score,
            stat.p(),
            stat.mean_cash(),
            stat.mean_progress(),
            stat.mean_margin(),
            stat.trials,
            marker
        );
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

fn stat_better(candidate: &PlayStat, best: &PlayStat) -> bool {
    candidate.score > best.score + 1e-9
        || ((candidate.score - best.score).abs() <= 1e-9 && candidate.money > best.money + 1e-9)
}

fn play_rank(game: &Game, hand: &[Card], indices: &[usize]) -> Option<HandRank> {
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    SelectHand::new(cards)
        .best_hand_with_rules(game.hand_rules())
        .ok()
        .map(|hand| hand.rank)
}

/// Whether a farm hand of `rank` keeps the reserved finisher legal. The
/// enumeration already filters the current boss state; this adds the finisher
/// itself: The Eye forbids repeating its type, and The Mouth locks the first
/// played type, so an unlocked Mouth farm must use the finisher's type.
fn farm_rank_allowed(game: &Game, rank: HandRank, finisher_rank: Option<HandRank>) -> bool {
    let rank = rank.scoring_rank();
    match game.active_boss() {
        Some(BossBlind::Eye) => {
            finisher_rank.is_none_or(|finisher| finisher.scoring_rank() != rank)
        }
        Some(BossBlind::Mouth) if game.mouth_only_hand.is_none() => {
            finisher_rank.is_none_or(|finisher| finisher.scoring_rank() == rank)
        }
        _ => true,
    }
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

fn reordered_game(game: &Game, order: Option<&[usize]>) -> Game {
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

fn cash_if_clears_with_order(
    game: &Game,
    hand: &[Card],
    indices: &[usize],
    order: Option<&[usize]>,
) -> Option<usize> {
    cash_if_clears(&reordered_game(game, order), hand, indices)
}

fn cash_if_clears(game: &Game, hand: &[Card], indices: &[usize]) -> Option<usize> {
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    let selected: HashSet<usize> = cards.iter().map(|card| card.id).collect();
    let mut available: Vec<(Card, bool)> = cards.iter().map(|card| (*card, true)).collect();
    for card in game.available.cards() {
        if !selected.contains(&card.id) {
            available.push((card, false));
        }
    }

    let mut sim = game.clone();
    sim.available = EngineAvailable::from_cards(available);
    sim.handle_action(EngineAction::Play()).ok()?;
    if matches!(sim.stage, EngineStage::PostBlind()) {
        Some(sim.money + sim.reward)
    } else {
        None
    }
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
/// Fallback discard when The Mouth makes every hand in the current hand
/// illegal: keep duplicate ranks (they can become the locked pair/trips) and
/// throw away the lowest singletons.
fn mouth_fallback_discard(hand: &[Card]) -> Option<Vec<usize>> {
    if hand.is_empty() {
        return None;
    }
    let mut counts = std::collections::HashMap::new();
    for card in hand {
        *counts.entry(card.value).or_insert(0) += 1;
    }
    let mut singles: Vec<usize> = (0..hand.len())
        .filter(|index| counts.get(&hand[*index].value).copied().unwrap_or(0) == 1)
        .collect();
    if singles.is_empty() {
        let mut all: Vec<usize> = (0..hand.len()).collect();
        all.sort_by_key(|index| hand[*index].value);
        return Some(all.into_iter().take(5).collect());
    }
    singles.sort_by_key(|index| hand[*index].value);
    singles.truncate(5);
    Some(singles)
}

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
    for count in (1..=pool.len().min(5)).rev() {
        for selection in pool.iter().copied().combinations(count) {
            candidates.push(selection);
            if candidates.len() >= 12 {
                return candidates;
            }
        }
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::{
        available::Available,
        card::{Enhancement, Suit, Value},
        config::Config,
        deck::Deck,
        joker::Jokers,
        stage::{Blind, Stage},
    };

    fn game_with(hand: Vec<Card>, jokers: Vec<Jokers>) -> Game {
        let mut config = Config::new();
        config.discards = 0;
        config.plays = 4;
        let mut game = Game::new(config);
        game.stage = Stage::Blind(Blind::Small);
        game.required_score_override = Some(99_999.0);
        game.available = Available::from_cards(hand.iter().map(|card| (*card, false)).collect());
        game.deck = Deck::new();
        game.jokers = jokers;
        game.effect_registry
            .register_jokers(game.jokers.clone(), &game.clone());
        game
    }

    /// Economy tests are wall-clock independent: unlimited budgets and a
    /// small world count keep the full test suite fast under load.
    fn economy_micro() -> Micro {
        use crate::config::MicroConfig;

        Micro::with_config(MicroConfig {
            worlds: 8,
            farm_worlds: 8,
            search_budget_ms: None,
            order_budget_ms: None,
            joint_budget_ms: None,
            ..MicroConfig::default()
        })
    }

    #[test]
    fn mouth_excludes_disallowed_hand_types_from_search() {
        use balatro_types::BossBlind;

        let hand = vec![
            Card::new(Value::Ace, Suit::Heart),
            Card::new(Value::Ace, Suit::Diamond),
            Card::new(Value::Ace, Suit::Club),
            Card::new(Value::Two, Suit::Spade),
            Card::new(Value::Two, Suit::Heart),
        ];
        let mut game = game_with(hand.clone(), Vec::new());
        game.blind = Some(Blind::Boss);
        game.current_boss = Some(BossBlind::Mouth);
        game.mouth_only_hand = Some(HandRank::OnePair);

        let generator = CandidateGenerator::new();
        let candidates = generator.enumerate(&game, &hand);
        assert!(!candidates.is_empty());
        for candidate in &candidates {
            let cards: Vec<Card> = candidate.indices.iter().map(|index| hand[*index]).collect();
            let made = SelectHand::new(cards)
                .best_hand_with_rules(game.hand_rules())
                .expect("legal selection");
            assert!(!game.hand_debuffs(made.rank));
        }
    }

    #[test]
    fn cerulean_bell_play_candidates_always_include_the_forced_card() {
        use balatro_types::BossBlind;

        let hand = vec![
            Card::new(Value::Ace, Suit::Heart),
            Card::new(Value::King, Suit::Diamond),
            Card::new(Value::Queen, Suit::Club),
            Card::new(Value::Jack, Suit::Spade),
            Card::new(Value::Ten, Suit::Heart),
        ];
        let mut game = game_with(hand.clone(), Vec::new());
        game.blind = Some(Blind::Boss);
        game.current_boss = Some(BossBlind::CeruleanBell);
        let forced = hand[2].id;
        game.set_forced_card_id(forced);

        let generator = CandidateGenerator::new();
        let candidates = generator.enumerate(&game, &hand);
        assert!(!candidates.is_empty());
        for candidate in &candidates {
            assert!(
                candidate.indices.contains(&2),
                "play candidate {:?} omits the forced card",
                candidate.indices
            );
        }
    }

    #[test]
    fn eye_excludes_repeated_hand_types_from_search() {
        use balatro_types::BossBlind;

        let hand = vec![
            Card::new(Value::Ace, Suit::Heart),
            Card::new(Value::Ace, Suit::Diamond),
            Card::new(Value::Eight, Suit::Club),
            Card::new(Value::Eight, Suit::Spade),
            Card::new(Value::Three, Suit::Heart),
        ];
        let mut game = game_with(hand.clone(), Vec::new());
        game.blind = Some(Blind::Boss);
        game.current_boss = Some(BossBlind::Eye);
        game.set_hand_ranks_played_this_round([HandRank::TwoPair].into_iter().collect());

        let generator = CandidateGenerator::new();
        let candidates = generator.enumerate(&game, &hand);
        assert!(!candidates.is_empty());
        for candidate in &candidates {
            let cards: Vec<Card> = candidate.indices.iter().map(|index| hand[*index]).collect();
            let made = SelectHand::new(cards)
                .best_hand_with_rules(game.hand_rules())
                .expect("legal selection");
            assert!(!game.hand_debuffs(made.rank));
            assert_ne!(made.rank.scoring_rank(), HandRank::TwoPair);
        }
    }

    #[test]
    fn farms_money_hands_before_clearing() {
        use balatro_rs::joker::GoldenTicket;

        let mut cards = vec![
            Card::new(Value::Ace, Suit::Spade),
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::Queen, Suit::Spade),
            Card::new(Value::Jack, Suit::Spade),
            Card::new(Value::Ten, Suit::Spade),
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
        let mut game = game_with(
            cards,
            vec![
                Jokers::GoldenTicket(GoldenTicket::default()),
                Jokers::Splash(balatro_rs::joker::Splash::default()),
            ],
        );
        game.required_score_override = Some(100.0);
        game.plays = 5;
        game.blind = Some(Blind::Small);

        let plan = economy_micro().decide(&game);
        assert!(matches!(plan.action, Action::Play));
        assert_eq!(plan.play_count, 3, "play the three Gold cards");
        assert!(
            plan.predicted.as_ref().unwrap().score < 100.0,
            "farm hand must stay below the blind target"
        );
        assert_eq!(plan.p_clear, Some(1.0));
    }

    #[test]
    fn farms_two_hands_when_the_deck_provides_more_gold() {
        use balatro_rs::joker::GoldenTicket;

        let mut cards = vec![
            Card::new(Value::Ace, Suit::Spade),
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::Queen, Suit::Spade),
            Card::new(Value::Jack, Suit::Spade),
            Card::new(Value::Ten, Suit::Spade),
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
        let mut game = game_with(
            cards,
            vec![
                Jokers::GoldenTicket(GoldenTicket::default()),
                Jokers::Splash(balatro_rs::joker::Splash::default()),
            ],
        );
        game.required_score_override = Some(100.0);
        game.plays = 5;
        game.blind = Some(Blind::Small);

        let mut draws = Vec::new();
        for (value, suit) in [
            (Value::Five, Suit::Heart),
            (Value::Six, Suit::Club),
            (Value::Seven, Suit::Diamond),
        ] {
            let mut card = Card::new(value, suit);
            card.enhancement = Some(Enhancement::Gold);
            draws.push(card);
        }
        game.deck = Deck::from_cards(draws);

        let plan = economy_micro().decide(&game);
        assert!(matches!(plan.action, Action::Play));
        assert_eq!(plan.play_count, 3, "play the three Gold cards");
        assert!(
            plan.predicted.as_ref().unwrap().score < 100.0,
            "farm hand must stay below the blind target"
        );
        assert_eq!(plan.p_clear, Some(1.0));
        // One farm is worth about $20; two farms are worth about $33.
        assert!(
            plan.expected_cash.unwrap_or(0.0) >= 30.0,
            "expected cash {:?} should reflect a two-hand farm",
            plan.expected_cash
        );
    }

    #[test]
    fn farm_rank_rules_keep_the_finisher_legal() {
        use balatro_types::BossBlind;

        let mut game = game_with(Vec::new(), Vec::new());
        game.blind = Some(Blind::Boss);

        game.current_boss = Some(BossBlind::Eye);
        assert!(!farm_rank_allowed(
            &game,
            HandRank::TwoPair,
            Some(HandRank::TwoPair)
        ));
        assert!(farm_rank_allowed(
            &game,
            HandRank::Flush,
            Some(HandRank::TwoPair)
        ));

        // An unlocked Mouth locks the first played type, so the farm must use
        // the finisher's type.
        game.current_boss = Some(BossBlind::Mouth);
        game.mouth_only_hand = None;
        assert!(farm_rank_allowed(
            &game,
            HandRank::TwoPair,
            Some(HandRank::TwoPair)
        ));
        assert!(!farm_rank_allowed(
            &game,
            HandRank::Flush,
            Some(HandRank::TwoPair)
        ));
    }

    #[test]
    fn best_farm_play_stays_below_target_and_avoids_reserve() {
        use balatro_rs::joker::GoldenTicket;

        let mut cards = vec![
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::King, Suit::Heart),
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
        let mut game = game_with(
            cards.clone(),
            vec![
                Jokers::GoldenTicket(GoldenTicket::default()),
                Jokers::Splash(balatro_rs::joker::Splash::default()),
            ],
        );
        game.required_score_override = Some(100.0);

        let reserve: HashSet<usize> = cards[..2].iter().map(|card| card.id).collect();
        let farm = CandidateGenerator::new()
            .best_farm_play(&game, &cards, &reserve, Some(HandRank::OnePair))
            .expect("a farm hand");

        assert!(game.score + farm.evaluation.max_score < 100.0);
        assert!(
            !farm
                .indices
                .iter()
                .any(|index| reserve.contains(&cards[*index].id))
        );
        assert_eq!(farm.indices.len(), 3, "play the three Gold cards");
    }

    #[test]
    fn discards_for_gold_only_when_it_pays() {
        let mut cards = vec![
            Card::new(Value::Ace, Suit::Spade),
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::Queen, Suit::Spade),
            Card::new(Value::Jack, Suit::Spade),
            Card::new(Value::Ten, Suit::Spade),
        ];
        let mut held_gold = Card::new(Value::Two, Suit::Heart);
        held_gold.enhancement = Some(Enhancement::Gold);
        cards.push(held_gold);
        cards.push(Card::new(Value::Five, Suit::Club));
        cards.push(Card::new(Value::Six, Suit::Diamond));
        let mut game = game_with(cards, Vec::new());
        game.required_score_override = Some(100.0);
        game.plays = 5;
        game.blind = Some(Blind::Small);
        game.config.discards = 4;
        game.discards_remaining = 4;
        let mut drawn_gold = Card::new(Value::Nine, Suit::Spade);
        drawn_gold.enhancement = Some(Enhancement::Gold);
        game.deck = Deck::from_cards(vec![drawn_gold, Card::new(Value::Seven, Suit::Club)]);

        let plan = economy_micro().decide(&game);
        assert!(
            matches!(plan.action, Action::Discard(_)),
            "dig for the Gold card when the finisher is safe"
        );
        assert_eq!(plan.p_clear, Some(1.0));
    }

    #[test]
    fn does_not_discard_without_an_economy_source() {
        let cards = vec![
            Card::new(Value::Ace, Suit::Spade),
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::Queen, Suit::Spade),
            Card::new(Value::Jack, Suit::Spade),
            Card::new(Value::Ten, Suit::Spade),
            Card::new(Value::Two, Suit::Heart),
            Card::new(Value::Five, Suit::Club),
            Card::new(Value::Six, Suit::Diamond),
        ];
        let mut game = game_with(cards, Vec::new());
        game.required_score_override = Some(100.0);
        game.plays = 5;
        game.blind = Some(Blind::Small);
        game.config.discards = 4;
        game.discards_remaining = 4;
        game.deck = Deck::from_cards(vec![
            Card::new(Value::Nine, Suit::Spade),
            Card::new(Value::Seven, Suit::Club),
        ]);

        let plan = economy_micro().decide(&game);
        assert!(
            matches!(plan.action, Action::Play) && plan.play_count == 5,
            "no random discard without a Gold/discard-economy source"
        );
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
    fn orders_smiley_before_photograph() {
        let king = Card::new(Value::King, Suit::Heart);
        let jokers = vec![
            Jokers::Photograph(balatro_rs::joker::Photograph::default()),
            Jokers::SmileyFace(balatro_rs::joker::SmileyFace::default()),
        ];
        let game = game_with(vec![king], jokers);

        let plan = Micro::new().decide(&game);

        assert!(matches!(plan.action, Action::Play));
        // Smiley's +5 must be doubled by Photograph.
        assert_eq!(plan.joker_order, Some(vec![1, 0]));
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

    #[test]
    fn clears_when_pair_can_clear() {
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let mut game = game_with(vec![king1, king2], Vec::new());
        game.required_score_override = Some(10.0);
        game.blind = Some(Blind::Small);

        let plan = Micro::new().decide(&game);

        assert!(plan.p_clear.unwrap_or(0.0) > 0.9);
        assert!(matches!(plan.action, Action::Play));
        assert!(plan.predicted.is_some());
    }

    #[test]
    fn immediate_clear_never_discards_a_winning_hand() {
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let mut game = game_with(vec![king1, king2], Vec::new());
        game.required_score_override = Some(10.0);
        game.blind = Some(Blind::Small);
        game.discards_remaining = 4;

        let plan = Micro::new().decide(&game);

        assert!(matches!(plan.action, Action::Play));
        assert_eq!(plan.p_clear, Some(1.0));
        // $3 base + 3 unused hands (the pair clears on this play).
        assert_eq!(plan.expected_cash, Some(6.0));
    }

    #[test]
    fn psychic_boss_prefers_a_five_card_play() {
        use balatro_types::BossBlind;

        let mut game = game_with(
            vec![
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::King, Suit::Diamond),
                Card::new(Value::King, Suit::Club),
                Card::new(Value::Two, Suit::Spade),
                Card::new(Value::Three, Suit::Heart),
            ],
            Vec::new(),
        );
        game.stage = Stage::Blind(Blind::Boss);
        game.blind = Some(Blind::Boss);
        game.current_boss = Some(BossBlind::Psychic);
        game.required_score_override = Some(10.0);

        let plan = Micro::new().decide(&game);

        // A four-card three-of-a-kind would clear under the old model; The
        // Psychic zeroes it, so the planner must play all five cards.
        assert_eq!(plan.play_count, 5);
        assert_eq!(plan.p_clear, Some(1.0));
    }

    fn deterministic_game() -> Game {
        let mut game = game_with(
            vec![
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::Queen, Suit::Diamond),
            ],
            Vec::new(),
        );
        game.deck = Deck::from_cards(vec![
            Card::new(Value::Two, Suit::Spade),
            Card::new(Value::Three, Suit::Spade),
            Card::new(Value::Four, Suit::Spade),
            Card::new(Value::Five, Suit::Spade),
            Card::new(Value::Six, Suit::Spade),
            Card::new(Value::Seven, Suit::Spade),
            Card::new(Value::Eight, Suit::Spade),
            Card::new(Value::Nine, Suit::Spade),
        ]);
        game.seed = 12_345;
        game.blind = Some(Blind::Small);
        game
    }

    fn world_ids(worlds: &[World]) -> Vec<Vec<usize>> {
        worlds
            .iter()
            .map(|world| world.deck.iter().map(|card| card.id).collect())
            .collect()
    }

    #[test]
    fn world_shuffles_are_deterministic_per_state() {
        let micro = Micro::new();
        let game = deterministic_game();

        let first = world_ids(&micro.rollout_worlds(&game, None));
        let second = world_ids(&micro.rollout_worlds(&game, None));
        assert_eq!(first, second);
        assert_eq!(first.len(), micro.worlds);

        let mut other = game.clone();
        other.score += 1.0;
        assert_ne!(first, world_ids(&micro.rollout_worlds(&other, None)));

        let mut shuffled = first[0].clone();
        shuffled.sort_unstable();
        let mut deck: Vec<usize> = game.deck.cards().iter().map(|card| card.id).collect();
        deck.sort_unstable();
        assert_eq!(shuffled, deck);
    }

    /// Visible hands keep the draw-pile-only worlds: no belief hand is paired
    /// and every deck is the exact seeded shuffle the old path produced.
    #[test]
    fn visible_rollout_worlds_leave_the_hand_visible() {
        let micro = Micro::new();
        let game = deterministic_game();

        let base = micro.world_base_seed(&game);
        let worlds = micro.rollout_worlds(&game, None);
        assert_eq!(worlds.len(), micro.worlds);
        for (trial, world) in worlds.iter().enumerate() {
            assert!(world.hand.is_none(), "visible hands must not sample a hand");
            let mut rng =
                rand::rngs::StdRng::seed_from_u64(splitmix64(base ^ WORLD_DOMAIN ^ trial as u64));
            let mut deck = game.deck.cards();
            deck.shuffle(&mut rng);
            assert_eq!(world.deck, deck);
        }
    }

    fn belief_micro() -> Micro {
        use crate::config::MicroConfig;

        Micro::with_config(MicroConfig {
            worlds: 4,
            farm_worlds: 4,
            search_budget_ms: None,
            joint_budget_ms: None,
            order_budget_ms: None,
            joint_max_evals: Some(200),
            ..MicroConfig::default()
        })
    }

    fn empty_belief(game: &Game) -> BeliefHand {
        BeliefHand::from_observation(
            &game.available.cards(),
            game.hidden_card_ids(),
            Vec::new(),
            super::belief::BossContext::None,
        )
    }

    /// A hidden single card can be one of two identities. Candidate scoring
    /// must report the expectation and the min/max range, not the 2S
    /// placeholder.
    #[test]
    fn belief_candidate_scoring_is_the_world_expectation() {
        let game = hidden_single_card(Value::Ace);
        let placeholder_hand = game.masked_for_planner().available.cards();
        let generator = CandidateGenerator::new();

        let world_card = |value: Value| {
            let mut card = Card::new(value, Suit::Heart);
            card.id = 9001;
            card
        };
        let worlds = ScoringWorlds::from_hands(
            &game,
            vec![
                vec![world_card(Value::King)],
                vec![world_card(Value::Three)],
            ],
        );
        let scored = generator
            .score_selection(&game, &placeholder_hand, &[0], Some(&worlds))
            .expect("both worlds score a high card");

        // High card: 5 base chips + the card's rank value.
        assert!((scored.evaluation.score - 11.5).abs() < 1e-9);
        assert_eq!(scored.evaluation.min_score, 8.0);
        assert_eq!(scored.evaluation.max_score, 15.0);
        assert!(
            !scored.evaluation.exact,
            "a multi-world expectation must not be reported as exact"
        );

        let placeholder = generator
            .score_selection(&game, &placeholder_hand, &[0], None)
            .expect("placeholder scores");
        assert_eq!(placeholder.evaluation.score, 7.0);
        assert_ne!(scored.evaluation.score, placeholder.evaluation.score);
    }

    /// The exactness flag must describe the value actually returned: only a
    /// single exact world is exact, never a multi-world mean.
    #[test]
    fn aggregate_exactness_is_single_world_only() {
        let evaluation = |score: f64| ScoreEvaluation {
            score,
            money_delta: 0.0,
            min_score: score,
            max_score: score,
            triggers: 0,
            exact: true,
            jokers_after: Vec::new(),
        };

        assert!(aggregate_evaluations(vec![evaluation(10.0)]).unwrap().exact);
        assert!(
            !aggregate_evaluations(vec![evaluation(10.0), evaluation(20.0)])
                .unwrap()
                .exact
        );
    }

    /// The canonical 10D / hidden / 10H hand: the observed sort patterns pin
    /// the hidden card to 10C, and `decide_with_belief` plans against those
    /// worlds.
    #[test]
    fn decide_with_belief_uses_sort_constrained_worlds() {
        let hand = vec![
            Card::new(Value::Ten, Suit::Diamond),
            Card::new(Value::Ten, Suit::Club),
            Card::new(Value::Ten, Suit::Heart),
        ];
        let hidden_id = hand[1].id;
        let mut game = game_with(hand.clone(), Vec::new());
        game.hide_card(hidden_id);
        game.blind = Some(Blind::Small);

        let belief = BeliefHand::from_game(&game, None, None)
            .with_patterns_from_hand(&game.available.cards(), game.hidden_card_ids());
        let hidden_position = belief.hidden_positions()[0];

        let worlds = belief.sample_worlds_seeded(8, 5);
        assert!(!worlds.is_empty());
        for world in &worlds {
            assert!(belief.accepts(&world.hand));
            assert_eq!(world.hand[hidden_position].value, Value::Ten);
            assert_eq!(world.hand[hidden_position].suit, Suit::Club);
        }

        let plan = belief_micro().decide_with_belief(&game, Some(belief));
        assert!(matches!(plan.action, Action::Play));
        assert!(plan.play_count >= 2);
        assert!(plan.predicted.is_some());
    }

    /// Visible hands do not build a belief, so the new entry point must match
    /// `decide` exactly.
    #[test]
    fn visible_hand_decision_is_unchanged_by_the_belief_api() {
        let micro = belief_micro();
        let game = deterministic_game();

        let base = micro.decide(&game);
        let with_api = micro.decide_with_belief(&game, None);

        assert_eq!(plan_signature(&base), plan_signature(&with_api));
        assert_eq!(base.joker_order, with_api.joker_order);
        assert!(
            base.predicted
                .as_ref()
                .is_some_and(|prediction| prediction.exact),
            "visible hands keep the exact full-evaluation path"
        );
        assert_eq!(
            base.predicted.as_ref().map(|prediction| prediction.score),
            with_api
                .predicted
                .as_ref()
                .map(|prediction| prediction.score)
        );
    }

    /// A belief with no admissible world falls back to the masked placeholder
    /// path instead of panicking or returning no candidates.
    #[test]
    fn empty_belief_falls_back_to_the_masked_placeholder() {
        let micro = belief_micro();
        let game = hidden_single_card(Value::Ace);
        let plan = micro.decide_with_belief(&game, Some(empty_belief(&game)));

        assert!(matches!(plan.action, Action::Play));
        assert_eq!(
            plan.predicted.as_ref().map(|prediction| prediction.score),
            Some(7.0)
        );
    }

    /// Hidden-identity masking still applies when no worlds exist.
    #[test]
    fn masked_fallback_hides_hidden_identity() {
        let micro = belief_micro();
        let ace = hidden_single_card(Value::Ace);
        let king = hidden_single_card(Value::King);

        let ace_plan = micro.decide_with_belief(&ace, Some(empty_belief(&ace)));
        let king_plan = micro.decide_with_belief(&king, Some(empty_belief(&king)));

        assert_eq!(ace_plan.fallback_play, king_plan.fallback_play);
        assert_eq!(
            ace_plan
                .predicted
                .as_ref()
                .map(|prediction| prediction.score),
            king_plan
                .predicted
                .as_ref()
                .map(|prediction| prediction.score)
        );
    }

    /// `decide_with_belief(None)` on a hidden hand must take the masked
    /// placeholder path; only the simulation `decide` entry point may look at
    /// the true composition.
    #[test]
    fn decide_with_explicit_none_masks_hidden_identity() {
        let micro = belief_micro();
        let game = hidden_single_card(Value::Ace);

        let masked = micro.decide_with_belief(&game, None);
        assert_eq!(
            masked.predicted.as_ref().map(|prediction| prediction.score),
            Some(7.0)
        );

        let simulated = micro.decide(&game);
        assert_eq!(
            simulated
                .predicted
                .as_ref()
                .map(|prediction| prediction.score),
            Some(16.0)
        );
    }

    /// Live observation passes rank/suit patterns rather than true hidden
    /// values; the resulting plan still uses the restored hand order.
    #[test]
    fn decision_from_observed_patterns_produces_a_plan() {
        use balatro_rs::action::SortBy;
        use std::collections::HashSet;

        let hand = vec![
            Card::new(Value::Ten, Suit::Diamond),
            Card::new(Value::Ten, Suit::Club),
            Card::new(Value::Ten, Suit::Heart),
        ];
        let hidden_id = hand[1].id;
        let hidden_ids: HashSet<usize> = HashSet::from([hidden_id]);
        let mut game = game_with(hand.clone(), Vec::new());
        game.hide_card(hidden_id);
        game.blind = Some(Blind::Small);

        let rank = super::belief::sort_pattern(&game.available.cards(), &hidden_ids, SortBy::Rank);
        let suit = super::belief::sort_pattern(&game.available.cards(), &hidden_ids, SortBy::Suit);
        let belief = BeliefHand::from_game(&game, Some(rank), Some(suit));

        let plan = belief_micro().decide_with_belief(&game, Some(belief));
        assert!(matches!(plan.action, Action::Play));
        assert!(plan.play_count >= 2);
        // Plan indices refer to the restored (pre-sort) hand order.
        assert!(plan.fallback_play.iter().all(|&index| index < hand.len()));
    }

    /// A hidden-hand plan reports the multi-world expectation: its prediction
    /// is the mean over the sampled belief worlds and is not marked exact.
    #[test]
    fn hidden_plan_prediction_is_a_multi_world_expectation() {
        let micro = belief_micro();
        let mut game = hidden_single_card(Value::Ace);
        game.seed = 424_242;
        game.deck = Deck::from_cards(vec![
            Card::new(Value::King, Suit::Club),
            Card::new(Value::Three, Suit::Diamond),
            Card::new(Value::Five, Suit::Heart),
            Card::new(Value::Six, Suit::Spade),
            Card::new(Value::Seven, Suit::Club),
            Card::new(Value::Nine, Suit::Diamond),
        ]);

        let belief = BeliefHand::from_game(&game, None, None)
            .with_patterns_from_hand(&game.available.cards(), game.hidden_card_ids());
        let plan = micro.decide_with_belief(&game, Some(belief.clone()));

        let predicted = plan.predicted.as_ref().expect("a play prediction");
        assert!(
            !predicted.exact,
            "a multi-world expectation must not be marked exact"
        );

        // Reproduce the planner's sample and average the played cards.
        let worlds = belief.sample_worlds_seeded(micro.worlds, micro.world_base_seed(&game));
        assert!(worlds.len() > 1);
        let scores: Vec<f64> = worlds
            .iter()
            .map(|world| {
                let mut world_game = game.clone();
                world_game.available = EngineAvailable::from_cards(
                    world.hand.iter().map(|card| (*card, false)).collect(),
                );
                let cards: Vec<Card> = plan
                    .fallback_play
                    .iter()
                    .map(|index| world.hand[*index])
                    .collect();
                world_game
                    .calc_score_pure(&cards)
                    .expect("legal play")
                    .score
            })
            .collect();
        assert!(
            scores.iter().any(|score| *score != scores[0]),
            "the test world sample should contain more than one hidden identity"
        );
        let expected = scores.iter().sum::<f64>() / scores.len() as f64;
        assert!((predicted.score - expected).abs() < 1e-9);
    }

    /// Two Jokers whose combined score depends on their order: Blueprint
    /// copies the Joker to its right, so [Blueprint, TheJoker] is +8 Mult and
    /// [TheJoker, Blueprint] is only +4 Mult.
    fn position_jokers() -> (Jokers, Jokers) {
        let mut blueprint = Jokers::from_id("j_blueprint").expect("blueprint");
        blueprint.set_instance_id(1);
        let mut the_joker = Jokers::from_id("j_joker").expect("the joker");
        the_joker.set_instance_id(2);
        (blueprint, the_joker)
    }

    fn joker_micro() -> Micro {
        use crate::config::MicroConfig;

        Micro::with_config(MicroConfig {
            worlds: 8,
            farm_worlds: 8,
            search_budget_ms: None,
            order_budget_ms: None,
            joint_budget_ms: None,
            joint_max_evals: Some(200),
            allow_farming: false,
            econ_discards: false,
            ..MicroConfig::default()
        })
    }

    fn hide_all_jokers(game: &mut Game) {
        let ids: Vec<usize> = game
            .jokers
            .iter()
            .map(|joker| joker.instance_id())
            .collect();
        for id in ids {
            game.hide_joker(id);
        }
    }

    fn amber_acorn_game(hand: Vec<Card>, jokers: Vec<Jokers>) -> Game {
        let mut game = game_with(hand, jokers);
        game.stage = Stage::Blind(Blind::Boss);
        game.blind = Some(Blind::Boss);
        game.current_boss = Some(balatro_types::BossBlind::AmberAcorn);
        hide_all_jokers(&mut game);
        game
    }

    #[test]
    fn joker_worlds_sample_distinct_permutations_of_the_known_set() {
        let (blueprint, the_joker) = position_jokers();
        let game = game_with(
            vec![Card::new(Value::King, Suit::Heart)],
            vec![blueprint, the_joker],
        );

        let worlds = ScoringWorlds::from_jokers(&game, 8, 424_242).expect("joker worlds");
        assert_eq!(worlds.games.len(), 8);
        assert!(worlds.joker_world);
        assert!(!worlds.hand_world);

        let mut permutations: Vec<Vec<usize>> = worlds
            .games
            .iter()
            .map(|world| {
                world
                    .jokers
                    .iter()
                    .map(|joker| joker.instance_id())
                    .collect()
            })
            .collect();
        for order in &permutations {
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, vec![1, 2], "permutation must keep the Joker set");
        }
        permutations.sort();
        permutations.dedup();
        assert!(
            permutations.len() > 1,
            "sampling must vary the Joker order, not reuse one lineup"
        );
    }

    /// Candidate scoring must be the mean over the sampled permutations and
    /// must not be reported as exact.
    #[test]
    fn joker_world_candidate_score_is_the_permutation_expectation() {
        let (blueprint, the_joker) = position_jokers();
        let game = game_with(
            vec![Card::new(Value::King, Suit::Heart)],
            vec![blueprint, the_joker],
        );
        let hand = game.available.cards();
        let generator = CandidateGenerator::new();
        let worlds = ScoringWorlds::from_joker_orders(&game, vec![vec![0, 1], vec![1, 0]]);

        let scored = generator
            .score_selection(&game, &hand, &[0], Some(&worlds))
            .expect("both permutations score a high card");
        // [Blueprint, TheJoker] = 15 * (1 + 4 + 4) = 135.
        // [TheJoker, Blueprint] = 15 * (1 + 4) = 75.
        assert!((scored.evaluation.score - 105.0).abs() < 1e-9);
        assert_eq!(scored.evaluation.min_score, 75.0);
        assert_eq!(scored.evaluation.max_score, 135.0);
        assert!(
            !scored.evaluation.exact,
            "a multi-permutation expectation must not be exact"
        );
    }

    /// Amber's rollout worlds pair the sampled Joker permutation with the deck
    /// world and leave the visible hand untouched.
    #[test]
    fn amber_rollout_worlds_pair_jokers_without_sampling_the_hand() {
        let (blueprint, the_joker) = position_jokers();
        let game = amber_acorn_game(
            vec![
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::Queen, Suit::Diamond),
            ],
            vec![blueprint, the_joker],
        );
        let micro = joker_micro();
        let worlds = ScoringWorlds::from_jokers(&game, micro.worlds, micro.world_base_seed(&game))
            .expect("joker worlds");
        let rolled = micro.rollout_worlds(&game, Some(&worlds));

        assert_eq!(rolled.len(), micro.worlds);
        for (trial, world) in rolled.iter().enumerate() {
            assert!(world.hand.is_none(), "Amber hides Jokers, not cards");
            let jokers = world.jokers.as_ref().expect("a paired permutation");
            let mut ids: Vec<usize> = jokers.iter().map(|joker| joker.instance_id()).collect();
            ids.sort_unstable();
            assert_eq!(ids, vec![1, 2], "the known Joker set is preserved");
            // The same world index drives the Joker sample.
            assert_eq!(ids, {
                let mut expected: Vec<usize> = worlds.games[trial]
                    .jokers
                    .iter()
                    .map(|joker| joker.instance_id())
                    .collect();
                expected.sort_unstable();
                expected
            });
        }
    }

    /// When a hidden hand and a hidden Joker lineup coexist, one world index
    /// drives both samples instead of squaring the world count.
    #[test]
    fn hidden_hand_and_joker_worlds_pair_by_world_index() {
        let (blueprint, the_joker) = position_jokers();
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Club);
        let game = game_with(vec![ace], vec![blueprint, the_joker]);
        let worlds = ScoringWorlds::from_hands(&game, vec![vec![ace], vec![king]])
            .with_joker_permutations(&game, 2, 7);
        assert!(worlds.hand_world && worlds.joker_world);

        let micro = joker_micro();
        let rolled = micro.rollout_worlds(&game, Some(&worlds));
        assert_eq!(rolled.len(), micro.worlds);
        for (trial, world) in rolled.iter().enumerate() {
            let expected = &worlds.games[trial % worlds.games.len()];
            assert_eq!(
                world.hand.as_ref().expect("paired hand"),
                &expected.available.cards()
            );
            let actual: Vec<usize> = world
                .jokers
                .as_ref()
                .expect("paired jokers")
                .iter()
                .map(|joker| joker.instance_id())
                .collect();
            let expected_order: Vec<usize> = expected
                .jokers
                .iter()
                .map(|joker| joker.instance_id())
                .collect();
            assert_eq!(actual, expected_order);
        }
    }

    /// End-to-end: Amber Acorn's plan averages clearing probability over the
    /// sampled Joker permutations and never chooses a Joker order.
    #[test]
    fn amber_acorn_plan_averages_permutations_and_chooses_no_order() {
        let (blueprint, the_joker) = position_jokers();
        let mut game = amber_acorn_game(
            vec![Card::new(Value::King, Suit::Heart)],
            vec![blueprint, the_joker],
        );
        game.plays = 1;
        game.discards_remaining = 0;
        game.required_score_override = Some(100.0);
        game.seed = 424_242;

        let micro = joker_micro();
        let worlds = ScoringWorlds::from_jokers(&game, micro.worlds, micro.world_base_seed(&game))
            .expect("joker worlds");
        let blueprint_first = worlds
            .games
            .iter()
            .filter(|world| world.jokers[0].id() == "j_blueprint")
            .count();
        assert!(
            blueprint_first > 0 && blueprint_first < worlds.games.len(),
            "the deterministic sample must contain both Joker orders"
        );

        let plan = micro.decide(&game);
        let with_belief = micro.decide_with_belief(&game, None);

        assert!(plan.joker_order.is_none());
        assert!(with_belief.joker_order.is_none());
        let predicted = plan.predicted.as_ref().expect("a play prediction");
        assert!(
            !predicted.exact,
            "the Joker-permutation aggregate must not be exact"
        );
        let p_clear = plan.p_clear.expect("a permutation p_clear");
        assert!(
            p_clear > 0.0 && p_clear < 1.0,
            "p_clear {p_clear} must average the Joker permutations"
        );
    }

    #[test]
    fn amber_acorn_decisions_are_deterministic_for_a_fixed_seed() {
        let (blueprint, the_joker) = position_jokers();
        let mut game = amber_acorn_game(
            vec![
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::Queen, Suit::Diamond),
            ],
            vec![blueprint, the_joker],
        );
        game.required_score_override = Some(100.0);
        game.seed = 987_654;

        let micro = joker_micro();
        let first = micro.decide(&game);
        let second = micro.decide(&game);

        assert_eq!(plan_signature(&first), plan_signature(&second));
        assert_eq!(first.joker_order, second.joker_order);
        assert_eq!(
            first
                .predicted
                .as_ref()
                .map(|prediction| (prediction.score.to_bits(), prediction.exact)),
            second
                .predicted
                .as_ref()
                .map(|prediction| (prediction.score.to_bits(), prediction.exact))
        );
    }

    /// The visible path keeps Joker-order optimisation exactly as before.
    #[test]
    fn visible_joker_order_optimization_still_runs() {
        let (blueprint, the_joker) = position_jokers();
        let mut game = game_with(
            vec![Card::new(Value::King, Suit::Heart)],
            vec![blueprint, the_joker],
        );
        game.plays = 1;
        game.discards_remaining = 0;
        game.required_score_override = Some(100.0);
        game.blind = Some(Blind::Small);

        let plan = joker_micro().decide(&game);

        // The live order [Blueprint, TheJoker] already clears, so no reorder
        // is required; force the bad order and prove the optimizer fixes it.
        assert!(plan.p_clear == Some(1.0));

        let mut reversed = game.clone();
        reversed.jokers.reverse();
        reversed.register_jokers();
        let plan = joker_micro().decide(&reversed);
        assert_eq!(
            plan.joker_order,
            Some(vec![1, 0]),
            "visible Jokers must still be reordered for score"
        );
        assert_eq!(plan.p_clear, Some(1.0));
    }

    #[test]
    fn belief_decisions_are_deterministic_for_a_fixed_seed() {
        let micro = belief_micro();
        let mut game = hidden_single_card(Value::Queen);
        game.seed = 987_654;
        game.deck = Deck::from_cards(vec![
            Card::new(Value::Two, Suit::Club),
            Card::new(Value::Five, Suit::Heart),
            Card::new(Value::Nine, Suit::Diamond),
        ]);
        game.required_score_override = Some(20.0);
        game.discards_remaining = 1;
        game.blind = Some(Blind::Small);

        let belief = BeliefHand::from_game(&game, None, None)
            .with_patterns_from_hand(&game.available.cards(), game.hidden_card_ids());

        let first = micro.decide_with_belief(&game, Some(belief.clone()));
        let second = micro.decide_with_belief(&game, Some(belief));
        assert_eq!(plan_signature(&first), plan_signature(&second));

        let auto_first = micro.decide(&game);
        let auto_second = micro.decide(&game);
        assert_eq!(plan_signature(&auto_first), plan_signature(&auto_second));
    }

    /// A hidden single card can be a King (clears) or a Three (does not).
    /// p_clear must be the belief over those identities, strictly between the
    /// omniscient extremes.
    fn ambiguous_hidden_game() -> (Game, BeliefHand) {
        let mut hidden = Card::new(Value::Queen, Suit::Heart);
        hidden.id = 9001;
        let mut game = game_with(vec![hidden], Vec::new());
        game.seed = 424_242;
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.plays = 1;
        game.discards_remaining = 0;
        game.required_score_override = Some(10.0);
        game.hide_card(9001);

        let mut king = Card::new(Value::King, Suit::Club);
        king.id = 9101;
        let mut three = Card::new(Value::Three, Suit::Spade);
        three.id = 9102;
        let belief = BeliefHand::from_observation(
            &game.available.cards(),
            game.hidden_card_ids(),
            vec![king, three],
            super::belief::BossContext::None,
        );
        (game, belief)
    }

    fn ambiguous_micro() -> Micro {
        use crate::config::MicroConfig;

        Micro::with_config(MicroConfig {
            worlds: 8,
            farm_worlds: 8,
            search_budget_ms: None,
            order_budget_ms: None,
            joint_budget_ms: None,
            joint_max_evals: Some(200),
            allow_farming: false,
            econ_discards: false,
            ..MicroConfig::default()
        })
    }

    #[test]
    fn belief_p_clear_is_strictly_between_zero_and_one() {
        let (game, belief) = ambiguous_hidden_game();
        let micro = ambiguous_micro();

        // The deterministic sample must actually contain both identities.
        let seed = micro.world_base_seed(&game);
        let sampled = belief.sample_worlds_seeded(micro.worlds, seed);
        assert!(
            sampled
                .iter()
                .any(|world| world.hand[0].value == Value::King)
        );
        assert!(
            sampled
                .iter()
                .any(|world| world.hand[0].value == Value::Three)
        );

        let plan = micro.decide_with_belief(&game, Some(belief));
        assert!(matches!(plan.action, Action::Play));
        let p_clear = plan.p_clear.expect("a belief p_clear");
        assert!(
            p_clear > 0.0 && p_clear < 1.0,
            "p_clear {p_clear} must average the hidden identities"
        );
        // Only the King worlds clear, so the cash expectation is the small
        // blind base with no unused hands.
        assert_eq!(plan.expected_cash, Some(3.0));
    }

    /// Every sampled world clears, so the old min_score shortcut returned a
    /// rush plan with `p_clear = 1` and representative cash. Belief-active
    /// decisions must still go through the paired rollouts: expected cash is
    /// the mean over the sampled worlds, not the representative's cash.
    ///
    /// Rollouts share the scoring sample, so a finite sample that misses a
    /// failing hidden identity still reports `p_clear = 1`. The mixed case is
    /// covered by `belief_p_clear_is_strictly_between_zero_and_one`; this test
    /// observes the bypass through the cash statistic instead.
    #[test]
    fn belief_plan_bypasses_the_sampled_min_score_shortcut() {
        use balatro_rs::joker::GoldenTicket;

        let mut hidden = Card::new(Value::Queen, Suit::Heart);
        hidden.id = 9001;
        let mut game = game_with(
            vec![hidden],
            vec![Jokers::GoldenTicket(GoldenTicket::default())],
        );
        game.seed = 313_131;
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.plays = 1;
        game.discards_remaining = 0;
        game.required_score_override = Some(10.0);
        game.hide_card(9001);

        // Both identities clear (King high card 15 >= 10); only the Gold copy
        // pays Golden Ticket money, so the representative cash is not the
        // belief cash.
        let plain = Card::new(Value::King, Suit::Heart);
        let mut gold = Card::new(Value::King, Suit::Spade);
        gold.enhancement = Some(Enhancement::Gold);
        let belief = BeliefHand::from_observation(
            &game.available.cards(),
            game.hidden_card_ids(),
            vec![plain, gold],
            super::belief::BossContext::None,
        );

        let micro = ambiguous_micro();
        let seed = micro.world_base_seed(&game);
        let sampled = belief.sample_worlds_seeded(micro.worlds, seed);
        let gold_worlds = sampled
            .iter()
            .filter(|world| world.hand[0].enhancement == Some(Enhancement::Gold))
            .count();
        assert!(
            gold_worlds > 0 && gold_worlds < sampled.len(),
            "sample must mix plain and Gold identities"
        );

        let scoring =
            ScoringWorlds::from_belief(&game, &belief, micro.worlds, seed).expect("belief worlds");
        let representative_cash = {
            let representative = scoring.representative();
            let hand = representative.available.cards();
            cash_if_clears(representative, &hand, &[0]).expect("representative clears") as f64
        };
        let expected_cash = scoring
            .games
            .iter()
            .map(|world| {
                let hand = world.available.cards();
                cash_if_clears(world, &hand, &[0]).expect("world clears") as f64
            })
            .sum::<f64>()
            / scoring.games.len() as f64;

        let plan = micro.decide_with_belief(&game, Some(belief));
        assert!(matches!(plan.action, Action::Play));
        assert_eq!(plan.p_clear, Some(1.0));
        let cash = plan.expected_cash.expect("rollout cash");
        assert!(
            (cash - expected_cash).abs() < 1e-9,
            "expected cash {cash} is not the paired-world mean {expected_cash}"
        );
        assert!(
            (cash - representative_cash).abs() > 1e-9,
            "expected cash {cash} still looks like representative cash {representative_cash}"
        );
    }

    #[test]
    fn belief_rollout_worlds_pair_hands_deterministically() {
        let (game, belief) = ambiguous_hidden_game();
        let micro = ambiguous_micro();
        let seed = micro.world_base_seed(&game);
        let scoring =
            ScoringWorlds::from_belief(&game, &belief, micro.worlds, seed).expect("belief worlds");

        let first = micro.rollout_worlds(&game, Some(&scoring));
        let second = micro.rollout_worlds(&game, Some(&scoring));
        assert_eq!(first.len(), micro.worlds);

        for (trial, (left, right)) in first.iter().zip(&second).enumerate() {
            assert!(left.hand.is_some(), "hidden rollouts must pair a hand");
            assert_eq!(left.hand, right.hand);
            assert_eq!(left.deck, right.deck);
            let expected = scoring.games[trial % scoring.games.len()].available.cards();
            assert_eq!(left.hand.as_ref().unwrap(), &expected);
        }
    }

    #[test]
    fn state_seed_ignores_hidden_card_identity() {
        let ace = hidden_single_card(Value::Ace);
        let king = hidden_single_card(Value::King);
        assert_eq!(
            state_seed(&ace.masked_for_planner()),
            state_seed(&king.masked_for_planner())
        );
    }

    fn hidden_single_card(value: Value) -> Game {
        let mut card = Card::new(value, Suit::Heart);
        card.id = 9001;
        let mut game = game_with(vec![card], Vec::new());
        game.seed = 12_345;
        game.hide_card(9001);
        game
    }

    #[test]
    fn decide_is_reproducible_for_a_fixed_seed() {
        let micro = Micro::new();
        let mut game = deterministic_game();
        game.required_score_override = Some(40.0);
        game.discards_remaining = 2;

        let first = micro.decide(&game);
        let second = micro.decide(&game);

        assert_eq!(first.play_count, second.play_count);
        assert_eq!(first.fallback_play, second.fallback_play);
        assert_eq!(first.p_clear, second.p_clear);
        assert_eq!(first.expected_cash, second.expected_cash);
        match (&first.action, &second.action) {
            (Action::Play, Action::Play) => {}
            (Action::Discard(left), Action::Discard(right)) => assert_eq!(left, right),
            _ => panic!("action kind changed between runs"),
        }
    }

    #[test]
    fn clear_and_farm_intents_return_valid_plans() {
        use crate::engine::run::apply_micro_plan;

        let micro = economy_micro();
        let mut game = deterministic_game();
        game.required_score_override = Some(40.0);
        game.discards_remaining = 2;

        for intent in [BlindIntent::Clear, BlindIntent::Farm { risk_floor: 0.5 }] {
            let plan = micro.decide_with_intent(&game, intent);
            apply_micro_plan(&game, &plan)
                .unwrap_or_else(|error| panic!("{intent:?} produced an invalid plan: {error}"));
        }
    }

    #[test]
    fn setup_play_uses_exactly_one_card() {
        use crate::engine::run::apply_micro_plan;

        let micro = economy_micro();
        let mut game = deterministic_game();
        game.required_score_override = Some(99_999.0);
        game.discards_remaining = 2;
        let plays = game.plays;

        let plan = micro.decide_with_intent(
            &game,
            BlindIntent::Setup {
                play_count: 1,
                discard_count: 0,
            },
        );
        assert!(matches!(plan.action, Action::Play));
        assert_eq!(plan.play_count, 1);
        assert_eq!(plan.fallback_play.len(), 1);

        let applied = apply_micro_plan(&game, &plan).expect("valid one-card setup play");
        assert!(matches!(applied.game.stage, Stage::Blind(_)));
        assert_eq!(applied.game.plays, plays - 1);
    }

    #[test]
    fn setup_discard_uses_exactly_one_lowest_value_card() {
        use crate::engine::run::apply_micro_plan;

        let micro = economy_micro();
        let hand = vec![
            Card::new(Value::Nine, Suit::Heart),
            Card::new(Value::Two, Suit::Club),
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::Five, Suit::Diamond),
            Card::new(Value::Jack, Suit::Heart),
        ];
        let mut game = game_with(hand, Vec::new());
        game.deck = deterministic_game().deck;
        game.required_score_override = Some(99_999.0);
        game.discards_remaining = 2;
        let discards = game.discards_remaining;
        let two = game
            .available
            .cards()
            .iter()
            .position(|card| card.value == Value::Two)
            .expect("two of clubs in hand");

        let plan = micro.decide_with_intent(
            &game,
            BlindIntent::Setup {
                play_count: 0,
                discard_count: 1,
            },
        );
        match &plan.action {
            Action::Discard(indices) => assert_eq!(indices, &vec![two]),
            Action::Play => panic!("setup discard returned a play"),
        }

        let applied = apply_micro_plan(&game, &plan).expect("valid one-card setup discard");
        assert_eq!(applied.game.discards_remaining, discards - 1);
    }

    #[test]
    fn setup_zero_counts_falls_back_to_clear() {
        let micro = economy_micro();
        let mut game = deterministic_game();
        game.required_score_override = Some(40.0);
        game.discards_remaining = 2;

        let setup = micro.decide_with_intent(
            &game,
            BlindIntent::Setup {
                play_count: 0,
                discard_count: 0,
            },
        );
        let clear = micro.decide_with_intent(&game, BlindIntent::Clear);
        assert_eq!(plan_signature(&setup), plan_signature(&clear));
    }

    fn dig_game() -> Game {
        let hand = vec![
            Card::new(Value::Two, Suit::Heart),
            Card::new(Value::Five, Suit::Club),
            Card::new(Value::Nine, Suit::Spade),
            Card::new(Value::Jack, Suit::Diamond),
            Card::new(Value::King, Suit::Heart),
        ];
        let mut game = game_with(hand, Vec::new());
        game.deck = deterministic_game().deck;
        game.required_score_override = Some(99_999.0);
        game.discards_remaining = 1;
        game
    }

    #[test]
    fn dig_never_discards_when_none_remain() {
        use crate::engine::run::apply_micro_plan;

        let micro = economy_micro();
        let mut game = dig_game();
        game.discards_remaining = 0;

        let plan = micro.decide_with_intent(
            &game,
            BlindIntent::Dig {
                risk_floor: 0.0,
                max_discards: 3,
                max_hands: 2,
            },
        );
        assert!(
            matches!(plan.action, Action::Play),
            "dig must not emit an illegal discard with zero discards left"
        );
        apply_micro_plan(&game, &plan).expect("valid dig fallback play");
    }

    #[test]
    fn dig_respects_the_risk_floor() {
        use crate::engine::run::apply_micro_plan;

        let micro = economy_micro();
        let game = dig_game();

        // Neither play nor discard can reach 99,999 in this state, so the
        // rollout clear probability is 0.
        let reckless = micro.decide_with_intent(
            &game,
            BlindIntent::Dig {
                risk_floor: 0.0,
                max_discards: 1,
                max_hands: 3,
            },
        );
        assert!(
            matches!(&reckless.action, Action::Discard(indices) if indices.len() == 1),
            "a zero floor should allow a low-value discard"
        );
        apply_micro_plan(&game, &reckless).expect("valid dig discard plan");

        let cautious = micro.decide_with_intent(
            &game,
            BlindIntent::Dig {
                risk_floor: 1.0,
                max_discards: 1,
                max_hands: 3,
            },
        );
        assert!(
            matches!(cautious.action, Action::Play),
            "a p_clear of 0 cannot satisfy a 1.0 risk floor"
        );
        let p = cautious
            .p_clear
            .expect("dig play reports its rollout p_clear");
        assert!(p < 1.0);
        apply_micro_plan(&game, &cautious).expect("valid dig play plan");
    }

    #[test]
    fn intent_decisions_are_deterministic() {
        let micro = economy_micro();
        let mut game = deterministic_game();
        game.required_score_override = Some(40.0);
        game.discards_remaining = 2;

        for intent in [
            BlindIntent::Clear,
            BlindIntent::Farm { risk_floor: 0.25 },
            BlindIntent::Setup {
                play_count: 1,
                discard_count: 0,
            },
        ] {
            let first = micro.decide_with_intent(&game, intent);
            let second = micro.decide_with_intent(&game, intent);
            assert_eq!(
                plan_signature(&first),
                plan_signature(&second),
                "intent {intent:?} was not deterministic"
            );
        }
    }

    #[test]
    fn exhausted_discards_never_choose_a_discard() {
        let hand = vec![
            Card::new(Value::Two, Suit::Heart),
            Card::new(Value::Five, Suit::Club),
            Card::new(Value::Nine, Suit::Spade),
            Card::new(Value::Jack, Suit::Diamond),
            Card::new(Value::King, Suit::Heart),
        ];
        let mut game = game_with(hand, Vec::new());
        game.discards_remaining = 0;

        let plan = economy_micro().decide(&game);
        assert!(
            matches!(plan.action, Action::Play),
            "a zero-discard state must produce a play plan, never an illegal discard"
        );
    }

    fn plan_signature(plan: &Plan) -> (String, Vec<usize>, usize, Option<u64>, Option<u64>) {
        let action = match &plan.action {
            Action::Play => "play".to_string(),
            Action::Discard(indices) => format!("discard:{indices:?}"),
        };
        (
            action,
            plan.fallback_play.clone(),
            plan.play_count,
            plan.p_clear.map(f64::to_bits),
            plan.expected_cash.map(f64::to_bits),
        )
    }

    #[test]
    fn parallel_worlds_match_serial_results() {
        let serial = MicroConfig {
            parallel: false,
            search_budget_ms: None,
            joint_budget_ms: None,
            order_budget_ms: None,
            joint_max_evals: Some(200),
            worlds: 4,
            ..MicroConfig::default()
        };
        let parallel = MicroConfig {
            parallel: true,
            ..serial.clone()
        };

        let mut game = deterministic_game();
        game.required_score_override = Some(40.0);
        game.discards_remaining = 2;

        let serial_plan = Micro::with_config(serial).decide(&game);
        let parallel_plan = Micro::with_config(parallel.clone()).decide(&game);
        let repeated = Micro::with_config(parallel).decide(&game);

        assert_eq!(plan_signature(&serial_plan), plan_signature(&parallel_plan));
        assert_eq!(plan_signature(&parallel_plan), plan_signature(&repeated));
    }

    #[test]
    fn fast_scoring_preserves_the_plan_on_independent_probabilities() {
        use balatro_rs::joker::{Bloodstone, Misprint};

        let mut first = Card::new(Value::King, Suit::Heart);
        first.enhancement = Some(Enhancement::Lucky);
        let mut second = Card::new(Value::King, Suit::Diamond);
        second.enhancement = Some(Enhancement::Lucky);
        let hand = vec![
            first,
            second,
            Card::new(Value::Queen, Suit::Club),
            Card::new(Value::Jack, Suit::Diamond),
            Card::new(Value::Nine, Suit::Spade),
        ];
        let mut game = game_with(
            hand,
            vec![
                Jokers::Bloodstone(Bloodstone::default()),
                Jokers::Misprint(Misprint::default()),
            ],
        );
        game.blind = Some(Blind::Small);
        game.required_score_override = Some(50_000.0);
        game.discards_remaining = 1;
        game.deck = Deck::from_cards(vec![
            Card::new(Value::Two, Suit::Spade),
            Card::new(Value::Three, Suit::Spade),
            Card::new(Value::Four, Suit::Spade),
            Card::new(Value::Five, Suit::Spade),
            Card::new(Value::Six, Suit::Spade),
            Card::new(Value::Seven, Suit::Spade),
        ]);

        let base = MicroConfig {
            parallel: false,
            worlds: 2,
            recursive_depth: 0,
            search_budget_ms: None,
            joint_budget_ms: None,
            order_budget_ms: None,
            joint_max_evals: Some(200),
            top_plays: 4,
            joint_candidates: 2,
            rank_candidates: 1,
            root_candidates: 3,
            next_rank_actions: 0,
            fast_scoring: true,
            ..MicroConfig::default()
        };
        let fast = Micro::with_config(base.clone()).decide(&game);
        let exact = Micro::with_config(MicroConfig {
            fast_scoring: false,
            ..base
        })
        .decide(&game);

        assert_eq!(plan_signature(&fast), plan_signature(&exact));
    }

    #[test]
    fn parallel_candidate_and_joint_search_match_serial() {
        use balatro_rs::joker::{JollyJoker, Photograph, SmileyFace, TheDuo, TheJoker};

        let cards = vec![
            Card::new(Value::Ace, Suit::Heart),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Heart),
            Card::new(Value::Jack, Suit::Heart),
            Card::new(Value::Ten, Suit::Heart),
            Card::new(Value::Nine, Suit::Diamond),
            Card::new(Value::Eight, Suit::Club),
        ];
        let jokers = vec![
            Jokers::TheJoker(TheJoker::default()),
            Jokers::TheDuo(TheDuo::default()),
            Jokers::SmileyFace(SmileyFace::default()),
            Jokers::Photograph(Photograph::default()),
            Jokers::JollyJoker(JollyJoker::default()),
        ];
        let mut game = game_with(cards, jokers);
        game.deck = Deck::from_cards(vec![
            Card::new(Value::Two, Suit::Spade),
            Card::new(Value::Three, Suit::Spade),
            Card::new(Value::Four, Suit::Spade),
            Card::new(Value::Five, Suit::Spade),
            Card::new(Value::Six, Suit::Spade),
            Card::new(Value::Seven, Suit::Spade),
            Card::new(Value::Eight, Suit::Spade),
            Card::new(Value::Nine, Suit::Spade),
        ]);
        game.blind = Some(Blind::Small);
        game.required_score_override = Some(50_000.0);
        game.discards_remaining = 1;

        let serial = MicroConfig {
            parallel: false,
            worlds: 2,
            recursive_depth: 0,
            search_budget_ms: None,
            joint_budget_ms: None,
            order_budget_ms: None,
            joint_max_evals: Some(200),
            top_plays: 4,
            joint_candidates: 2,
            rank_candidates: 2,
            root_candidates: 4,
            next_rank_actions: 1,
            ..MicroConfig::default()
        };
        let parallel = MicroConfig {
            parallel: true,
            ..serial.clone()
        };

        let serial_plan = Micro::with_config(serial).decide(&game);
        let parallel_plan = Micro::with_config(parallel.clone()).decide(&game);
        let repeated = Micro::with_config(parallel).decide(&game);

        assert_eq!(plan_signature(&serial_plan), plan_signature(&parallel_plan));
        assert_eq!(plan_signature(&parallel_plan), plan_signature(&repeated));
    }

    fn fingerprint(candidates: &[Candidate]) -> Vec<(Vec<usize>, u64, u64)> {
        candidates
            .iter()
            .map(|candidate| {
                (
                    candidate.indices.clone(),
                    candidate.evaluation.score.to_bits(),
                    candidate.evaluation.money_delta.to_bits(),
                )
            })
            .collect()
    }

    /// The pre-dedupe implementation: one full enumeration per ranking.
    fn legacy_ranked(
        generator: &CandidateGenerator,
        game: &Game,
        hand: &[Card],
        limit: usize,
        money: bool,
    ) -> Vec<Candidate> {
        let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
        let mut candidates = Vec::new();
        for count in 1..=max_cards {
            for selection in (0..hand.len()).combinations(count) {
                let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
                if let Some(evaluation) = game.calc_score_pure(&cards) {
                    candidates.push(Candidate {
                        indices: selection,
                        evaluation,
                        joker_order: None,
                        rank: None,
                        joint: None,
                    });
                }
            }
        }

        let compare = |left: &Candidate, right: &Candidate| {
            if money {
                compare_money(left, right)
            } else {
                compare_scores(&left.evaluation, &right.evaluation)
            }
        };
        candidates.sort_by(compare);
        candidates.truncate(limit);

        let mut ordered = Vec::new();
        for candidate in candidates {
            let (indices, evaluation) = generator.best_card_order(
                game,
                hand,
                &candidate.indices,
                candidate.evaluation,
                None,
            );
            ordered.push(Candidate {
                indices,
                evaluation,
                joker_order: None,
                rank: None,
                joint: None,
            });
        }
        ordered.sort_by(compare);
        ordered
    }

    fn timing_game() -> Game {
        use balatro_rs::joker::{GreenJoker, Photograph, Runner, TheDuo, TheJoker};

        let suits = [Suit::Spade, Suit::Heart, Suit::Diamond, Suit::Club];
        let values = [
            Value::Two,
            Value::Three,
            Value::Four,
            Value::Five,
            Value::Six,
            Value::Seven,
            Value::Eight,
            Value::Nine,
            Value::Ten,
            Value::Jack,
            Value::Queen,
            Value::King,
            Value::Ace,
        ];
        let mut cards = Vec::new();
        'outer: for value in values {
            for suit in suits {
                cards.push(Card::new(value, suit));
                if cards.len() >= 38 {
                    break 'outer;
                }
            }
        }
        let deck = cards.split_off(8);

        let jokers = vec![
            Jokers::TheJoker(TheJoker::default()),
            Jokers::TheDuo(TheDuo::default()),
            Jokers::Photograph(Photograph::default()),
            Jokers::GreenJoker(GreenJoker::default()),
            Jokers::Runner(Runner::default()),
        ];
        let mut game = game_with(cards, jokers);
        for (index, joker) in game.jokers.iter_mut().enumerate() {
            joker.set_instance_id(index + 1);
        }
        game.effect_registry
            .register_jokers(game.jokers.clone(), &game.clone());
        game.deck = Deck::from_cards(deck);
        game.blind = Some(Blind::Big);
        game.required_score_override = Some(50_000.0);
        game.plays = 4;
        game.discards_remaining = 3;
        game.seed = 0x5EED;
        game
    }

    #[test]
    #[ignore = "timing fixture; run with --release --ignored --nocapture"]
    fn timing_fixture() {
        let game = timing_game();
        for worlds in [8, 16, 32] {
            let config = MicroConfig {
                worlds,
                search_budget_ms: Some(0),
                ..MicroConfig::default()
            };
            let micro = Micro::with_config(config);
            let start = Instant::now();
            let plan = micro.decide(&game);
            println!(
                "worlds={worlds} took={:?} p_clear={:?} cash={:?} play_count={}",
                start.elapsed(),
                plan.p_clear,
                plan.expected_cash,
                plan.play_count
            );
        }
    }

    #[test]
    fn deduped_enumeration_matches_legacy_ranking() {
        let hand = vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Diamond),
            Card::new(Value::Queen, Suit::Club),
            Card::new(Value::Jack, Suit::Spade),
            Card::new(Value::Ten, Suit::Heart),
            Card::new(Value::Nine, Suit::Diamond),
            Card::new(Value::Three, Suit::Club),
            Card::new(Value::Two, Suit::Spade),
        ];
        let game = game_with(hand.clone(), Vec::new());
        let generator = CandidateGenerator::new();

        for limit in [1, 3, 8] {
            assert_eq!(
                fingerprint(&generator.top_plays(&game, &hand, limit)),
                fingerprint(&legacy_ranked(&generator, &game, &hand, limit, false)),
                "score ranking with limit {limit}"
            );
            assert_eq!(
                fingerprint(&generator.money_plays(&game, &hand, limit)),
                fingerprint(&legacy_ranked(&generator, &game, &hand, limit, true)),
                "money ranking with limit {limit}"
            );
        }
    }
    fn brute_force_order_score(game: &Game, hand: &[Card], indices: &[usize], count: usize) -> f64 {
        let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
        (0..count)
            .permutations(count)
            .filter_map(|order| {
                let mut variant = game.clone();
                variant.jokers = order
                    .iter()
                    .map(|index| game.jokers[*index].clone())
                    .collect();
                variant.register_jokers();
                variant
                    .calc_score_pure(&cards)
                    .map(|evaluation| evaluation.score)
            })
            .fold(f64::MIN, f64::max)
    }

    #[test]
    fn card_sharp_order_depends_on_the_played_hand() {
        use balatro_rs::joker::{CardSharp, TheJoker};
        use balatro_rs::rank::HandRank;

        fn game_with_history(history: &[HandRank]) -> Game {
            let mut game = game_with(
                vec![
                    Card::new(Value::King, Suit::Heart),
                    Card::new(Value::King, Suit::Diamond),
                    Card::new(Value::Two, Suit::Club),
                    Card::new(Value::Three, Suit::Spade),
                    Card::new(Value::Four, Suit::Heart),
                ],
                vec![
                    Jokers::CardSharp(CardSharp::default()),
                    Jokers::TheJoker(TheJoker::default()),
                ],
            );
            game.blind = Some(Blind::Small);
            game.set_hand_ranks_played_this_round(history.iter().copied().collect());
            game
        }

        let generator = CandidateGenerator::new();
        let active = game_with_history(&[HandRank::OnePair]);
        let hand = active.available.cards();
        let pair = generator
            .best_play_order_from(&active, &hand, &[0, 1], OrderGoal::Score, None)
            .expect("pair order");
        // TheJoker +4 first, then Card Sharp x3: (10 + 20) * (2 + 4) * 3.
        assert_eq!(pair.order, Some(vec![1, 0]));
        assert_eq!(pair.evaluation.score, 540.0);

        let inactive = game_with_history(&[]);
        let flat = generator
            .best_play_order_from(&inactive, &hand, &[0, 1], OrderGoal::Score, None)
            .expect("flat order");
        // Card Sharp does not trigger on the first Pair; order is a tie.
        assert_eq!(flat.order, None);
        assert_eq!(flat.evaluation.score, 180.0);
    }

    fn copy_order_game(extra: Vec<Jokers>, steel_kings: usize) -> Game {
        use balatro_rs::card::Seal;
        use balatro_rs::joker::{Baron, Blueprint, Mime};

        let mut cards = Vec::new();
        for (index, suit) in [Suit::Spade, Suit::Heart, Suit::Diamond, Suit::Club]
            .into_iter()
            .enumerate()
        {
            let mut king = Card::new(Value::King, suit);
            if index < steel_kings {
                king.enhancement = Some(Enhancement::Steel);
                king.seal = Some(Seal::Red);
            }
            cards.push(king);
        }
        cards.push(Card::new(Value::Two, Suit::Club));

        let mut jokers = vec![
            Jokers::Blueprint(Blueprint::default()),
            Jokers::Blueprint(Blueprint::default()),
            Jokers::Blueprint(Blueprint::default()),
            Jokers::Mime(Mime::default()),
            Jokers::Baron(Baron::default()),
        ];
        jokers.extend(extra);
        for (index, joker) in jokers.iter_mut().enumerate() {
            joker.set_instance_id(index + 1);
        }

        let mut game = game_with(cards, jokers);
        game.blind = Some(Blind::Small);
        game
    }

    #[test]
    fn exact_order_solves_blueprint_mime_baron_chain() {
        let game = copy_order_game(Vec::new(), 4);
        let hand = game.available.cards();
        let generator = CandidateGenerator::new();

        let choice = generator
            .best_play_order_from(&game, &hand, &[4], OrderGoal::Score, None)
            .expect("order");
        let best = brute_force_order_score(&game, &hand, &[4], game.jokers.len());
        assert_eq!(choice.evaluation.score, best);
    }

    #[test]
    fn copy_order_prefers_baron_copies_for_plain_held_kings() {
        let game = copy_order_game(Vec::new(), 2);
        let hand = game.available.cards();
        let generator = CandidateGenerator::new();

        let choice = generator
            .best_play_order_from(&game, &hand, &[4], OrderGoal::Score, None)
            .expect("order");
        let best = brute_force_order_score(&game, &hand, &[4], game.jokers.len());
        assert_eq!(choice.evaluation.score, best);

        let baseline = game.calc_score_pure(&[hand[4]]).expect("baseline").score;
        assert!(choice.evaluation.score > baseline);
    }

    #[test]
    fn local_order_search_matches_brute_force_with_seven_jokers() {
        use balatro_rs::joker::{Drunkard, Juggler};

        let game = copy_order_game(
            vec![
                Jokers::Juggler(Juggler::default()),
                Jokers::Drunkard(Drunkard::default()),
            ],
            2,
        );
        let hand = game.available.cards();
        let generator = CandidateGenerator::new();

        let choice = generator
            .best_play_order_from(&game, &hand, &[4], OrderGoal::Score, None)
            .expect("order");
        let best = brute_force_order_score(&game, &hand, &[4], game.jokers.len());
        assert_eq!(choice.evaluation.score, best);
    }

    #[test]
    fn guaranteed_clear_orders_copy_jokers_for_cash() {
        use balatro_rs::joker::{Baron, Blueprint, Mime, TheJoker};

        let mut gold1 = Card::new(Value::King, Suit::Spade);
        gold1.enhancement = Some(Enhancement::Gold);
        let mut gold2 = Card::new(Value::King, Suit::Heart);
        gold2.enhancement = Some(Enhancement::Gold);
        let cards = vec![
            Card::new(Value::Ace, Suit::Club),
            Card::new(Value::Ace, Suit::Diamond),
            gold1,
            gold2,
            Card::new(Value::Two, Suit::Club),
        ];
        let mut jokers = vec![
            Jokers::Blueprint(Blueprint::default()),
            Jokers::Baron(Baron::default()),
            Jokers::Mime(Mime::default()),
            Jokers::TheJoker(TheJoker::default()),
        ];
        for (index, joker) in jokers.iter_mut().enumerate() {
            joker.set_instance_id(index + 1);
        }

        let mut game = game_with(cards, jokers);
        game.blind = Some(Blind::Small);
        game.required_score_override = Some(10.0);
        game.plays = 4;

        let hand = game.available.cards();
        let live_cash = cash_if_clears(&game, &hand, &[0, 1]).expect("live clear");
        let plan = Micro::new().decide(&game);

        assert_eq!(plan.p_clear, Some(1.0));
        assert_eq!(plan.play_count, 2);
        assert!(plan.expected_cash.unwrap_or(0.0) > live_cash as f64);

        let order = plan.joker_order.expect("cash order");
        let blueprint = order
            .iter()
            .position(|index| *index == 0)
            .expect("blueprint");
        let mime = order.iter().position(|index| *index == 2).expect("mime");
        assert_eq!(blueprint + 1, mime);
    }
    #[test]
    fn rank_candidates_include_a_dominated_pair() {
        let game = game_with(
            vec![
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::Queen, Suit::Heart),
                Card::new(Value::Jack, Suit::Heart),
                Card::new(Value::Nine, Suit::Heart),
            ],
            Vec::new(),
        );
        let hand = game.available.cards();
        let generator = CandidateGenerator::new();

        let top = generator.top_plays(&game, &hand, 1);
        let ranks = generator.top_plays_by_rank(&game, &hand, 5);
        let pair = ranks
            .iter()
            .find(|candidate| candidate.rank == Some(HandRank::OnePair))
            .expect("rank candidates keep the pair");

        assert!(top[0].evaluation.score > pair.evaluation.score);
    }

    fn brute_force_joint_score(game: &Game, hand: &[Card], indices: &[usize]) -> f64 {
        let mut best = f64::MIN;
        for order in (0..game.jokers.len()).permutations(game.jokers.len()) {
            let variant = reordered_game(game, Some(&order));
            for cards in indices.iter().permutations(indices.len()) {
                let card_order: Vec<usize> = cards.into_iter().copied().collect();
                let cards: Vec<Card> = card_order.iter().map(|index| hand[*index]).collect();
                if let Some(evaluation) = variant.calc_score_pure(&cards) {
                    best = best.max(evaluation.score);
                }
            }
        }
        best
    }

    #[test]
    fn joint_search_matches_brute_force() {
        use balatro_rs::joker::{Blueprint, Photograph, SmileyFace, TheDuo, TheJoker};

        let mut glass = Card::new(Value::King, Suit::Heart);
        glass.enhancement = Some(Enhancement::Glass);
        let mut mult = Card::new(Value::King, Suit::Diamond);
        mult.enhancement = Some(Enhancement::Mult);
        let cards = vec![glass, mult, Card::new(Value::Two, Suit::Club)];

        let mut jokers = vec![
            Jokers::Photograph(Photograph::default()),
            Jokers::SmileyFace(SmileyFace::default()),
            Jokers::Blueprint(Blueprint::default()),
            Jokers::TheDuo(TheDuo::default()),
            Jokers::TheJoker(TheJoker::default()),
        ];
        for (index, joker) in jokers.iter_mut().enumerate() {
            joker.set_instance_id(index + 1);
        }

        let mut game = game_with(cards, jokers);
        game.blind = Some(Blind::Small);
        game.required_score_override = Some(99_999.0);
        let hand = game.available.cards();
        let generator = CandidateGenerator::new();

        let joint = generator
            .best_play_configuration(&game, &hand, &[0, 1, 2], OrderGoal::Score, None)
            .expect("joint configuration");
        let brute = brute_force_joint_score(&game, &hand, &[0, 1, 2]);
        assert_eq!(joint.evaluation.score, brute);
        assert!(!joint.stats.approximate);
    }

    #[test]
    fn approximate_joint_search_matches_brute_force_with_six_jokers() {
        use balatro_rs::joker::Juggler;

        let game = copy_order_game(vec![Jokers::Juggler(Juggler::default())], 4);
        let hand = game.available.cards();
        // The default wall-clock joint budget can expire before the second
        // start when the full test suite runs in parallel, making the
        // `starts >= 2` assertion load-dependent. This test checks the search
        // shape, not its latency, so run it without a wall-clock cap.
        let generator = CandidateGenerator::from_config(&crate::config::MicroConfig {
            joint_budget_ms: None,
            ..crate::config::MicroConfig::default()
        });

        let joint = generator
            .best_play_configuration(&game, &hand, &[3, 4], OrderGoal::Score, None)
            .expect("approximate joint configuration");
        assert!(joint.stats.approximate);
        assert!(joint.stats.starts >= 2);
        assert!(joint.stats.evaluations > 0);

        let brute = brute_force_joint_score(&game, &hand, &[3, 4]);
        assert_eq!(joint.evaluation.score, brute);
    }

    #[test]
    fn cash_order_accepts_stochastic_money() {
        let mut lucky = Card::new(Value::Ace, Suit::Heart);
        lucky.enhancement = Some(Enhancement::Lucky);
        let mut game = game_with(vec![lucky], Vec::new());
        game.blind = Some(Blind::Small);
        game.required_score_override = Some(1.0);

        let hand = game.available.cards();
        let choice = CandidateGenerator::new()
            .best_play_configuration(&game, &hand, &[0], OrderGoal::Cash, None)
            .expect("stochastic cash configuration");

        assert!(choice.evaluation.triggers > 0);
        assert!(choice.cash.is_some());
    }

    #[test]
    fn local_order_search_matches_brute_force_with_eight_jokers() {
        use balatro_rs::joker::{Drunkard, Juggler, Troubadour};

        let game = copy_order_game(
            vec![
                Jokers::Juggler(Juggler::default()),
                Jokers::Drunkard(Drunkard::default()),
                Jokers::Troubadour(Troubadour::default()),
            ],
            2,
        );
        let hand = game.available.cards();
        let generator = CandidateGenerator::new();

        let choice = generator
            .best_play_order_from(&game, &hand, &[4], OrderGoal::Score, None)
            .expect("order");
        let best = brute_force_order_score(&game, &hand, &[4], game.jokers.len());
        assert_eq!(choice.evaluation.score, best);
    }

    // --- Hidden-boss reveal / re-sort lifecycle -------------------------

    fn hidden_boss_game(boss: BossBlind, hand: Vec<Card>, deck: Vec<Card>) -> Game {
        let mut config = Config::new();
        config.discards = 4;
        let mut game = Game::new(config);
        game.stage = Stage::Blind(Blind::Boss);
        game.blind = Some(Blind::Boss);
        game.current_boss = Some(boss);
        game.required_score_override = Some(1_000_000.0);
        game.plays = 4;
        game.discards_remaining = game.discards_per_round();
        game.available =
            Available::from_cards(hand.into_iter().map(|card| (card, false)).collect());
        game.deck = Deck::from_cards(deck);
        game
    }

    fn flat_hand(values: &[(Value, Suit)]) -> Vec<Card> {
        values
            .iter()
            .map(|&(value, suit)| Card::new(value, suit))
            .collect()
    }

    fn play_card(game: &mut Game, card: Card) {
        game.handle_action(EngineAction::SelectCard(card))
            .expect("select play");
        game.handle_action(EngineAction::Play()).expect("play");
    }

    fn discard_card(game: &mut Game, card: Card) {
        game.handle_action(EngineAction::SelectCard(card))
            .expect("select discard");
        game.handle_action(EngineAction::Discard())
            .expect("discard");
    }

    /// A fresh belief from the post-action state must expose exactly the
    /// currently hidden slots.
    fn belief_tracks_hidden(game: &Game) -> BeliefHand {
        let belief = BeliefHand::from_game(game, None, None)
            .with_patterns_from_hand(&game.available.cards(), game.hidden_card_ids());
        assert_eq!(belief.hidden_ids(), *game.hidden_card_ids());
        let cards = game.available.cards();
        for position in belief.hidden_positions() {
            assert!(
                game.is_card_hidden(cards[position].id),
                "belief slot {position} does not match a hidden card"
            );
        }
        belief
    }

    fn low_hand() -> Vec<Card> {
        flat_hand(&[
            (Value::Two, Suit::Heart),
            (Value::Three, Suit::Club),
            (Value::Four, Suit::Diamond),
            (Value::Five, Suit::Spade),
            (Value::Six, Suit::Heart),
            (Value::Seven, Suit::Club),
            (Value::Eight, Suit::Diamond),
            (Value::Nine, Suit::Spade),
        ])
    }

    fn high_deck() -> Vec<Card> {
        flat_hand(&[
            (Value::Ten, Suit::Heart),
            (Value::Jack, Suit::Club),
            (Value::Queen, Suit::Diamond),
            (Value::King, Suit::Spade),
            (Value::Ace, Suit::Heart),
            (Value::Two, Suit::Club),
            (Value::Three, Suit::Diamond),
            (Value::Four, Suit::Spade),
            (Value::Five, Suit::Heart),
            (Value::Six, Suit::Club),
            (Value::Seven, Suit::Diamond),
            (Value::Eight, Suit::Spade),
        ])
    }

    #[test]
    fn fish_reveals_played_cards_and_hides_replacement_draws() {
        let deck = high_deck();
        let mut game = hidden_boss_game(BossBlind::Fish, low_hand(), deck.clone());
        assert!(game.hidden_card_ids().is_empty(), "the deal is face-up");

        let played = game.available.cards()[0];
        play_card(&mut game, played);
        assert!(!game.is_card_hidden(played.id));
        assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[0].id]));
        let belief = belief_tracks_hidden(&game);
        assert_eq!(belief.hidden_positions().len(), 1);

        // Playing the hidden card reveals it and hides the next replacement.
        play_card(&mut game, deck[0]);
        assert!(!game.is_card_hidden(deck[0].id));
        assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[1].id]));
        belief_tracks_hidden(&game);
    }

    #[test]
    fn house_hides_the_deal_through_sort_and_reveals_on_discard() {
        use balatro_rs::action::SortBy;

        let deck = high_deck();
        let mut game = hidden_boss_game(BossBlind::House, low_hand(), deck);
        for card in game.available.cards() {
            game.hide_card(card.id);
        }
        assert_eq!(game.hidden_card_ids().len(), 8);
        let hidden_before = game.hidden_card_ids().clone();

        // Sorting keeps hidden flags keyed by id.
        game.handle_action(EngineAction::SortHand(SortBy::Rank))
            .expect("sort in a blind");
        assert_eq!(game.hidden_card_ids(), &hidden_before);
        let belief = belief_tracks_hidden(&game);
        assert_eq!(belief.hidden_count(), 8);

        // The first discard ends the hidden opening; the replacement is
        // face-up and the belief now sees seven hidden slots.
        let discarded = game.available.cards()[0];
        discard_card(&mut game, discarded);
        assert!(!game.is_card_hidden(discarded.id));
        assert_eq!(game.hidden_card_ids().len(), 7);
        assert!(!game.hidden_card_ids().contains(&discarded.id));
        let belief = belief_tracks_hidden(&game);
        assert_eq!(belief.hidden_count(), 7);

        // Playing a still-hidden card reveals it; its replacement stays
        // face-up.
        let hidden_card = game
            .available
            .cards()
            .into_iter()
            .find(|card| game.is_card_hidden(card.id))
            .expect("a still-hidden card");
        play_card(&mut game, hidden_card);
        assert!(!game.is_card_hidden(hidden_card.id));
        assert_eq!(game.hidden_card_ids().len(), 6);
        belief_tracks_hidden(&game);
    }

    #[test]
    fn mark_hides_replacement_face_cards_and_reveals_played_cards() {
        let hand = flat_hand(&[
            (Value::Jack, Suit::Heart),
            (Value::Queen, Suit::Diamond),
            (Value::King, Suit::Spade),
            (Value::Ace, Suit::Club),
            (Value::Two, Suit::Heart),
            (Value::Three, Suit::Club),
            (Value::Four, Suit::Spade),
            (Value::Five, Suit::Diamond),
        ]);
        let deck = flat_hand(&[
            (Value::Queen, Suit::Heart),
            (Value::Two, Suit::Club),
            (Value::King, Suit::Diamond),
            (Value::Six, Suit::Heart),
            (Value::Seven, Suit::Club),
            (Value::Eight, Suit::Spade),
        ]);
        let mut game = hidden_boss_game(BossBlind::Mark, hand, deck.clone());
        for card in game.available.cards() {
            if card.is_face_card() {
                game.hide_card(card.id);
            }
        }
        assert_eq!(game.hidden_card_ids().len(), 3);

        // A non-face play draws a face replacement, which hides.
        let played = game
            .available
            .cards()
            .into_iter()
            .find(|card| !card.is_face_card() && !game.is_card_hidden(card.id))
            .expect("a visible non-face card");
        play_card(&mut game, played);
        assert!(!game.is_card_hidden(played.id));
        assert!(game.is_card_hidden(deck[0].id));
        assert_eq!(game.hidden_card_ids().len(), 4);
        belief_tracks_hidden(&game);

        // A hidden face card is revealed by playing it; the next draw is a
        // non-face and stays visible.
        let hidden_face = game
            .available
            .cards()
            .into_iter()
            .find(|card| game.is_card_hidden(card.id))
            .expect("a hidden face card");
        play_card(&mut game, hidden_face);
        assert!(!game.is_card_hidden(hidden_face.id));
        assert!(!game.is_card_hidden(deck[1].id));
        assert_eq!(game.hidden_card_ids().len(), 3);
        belief_tracks_hidden(&game);
    }

    #[test]
    fn wheel_hides_draws_by_probability_and_reveals_played_cards() {
        let deck = high_deck();
        let mut game = hidden_boss_game(BossBlind::Wheel, low_hand(), deck.clone());
        game.prob_mult = 7;

        let played = game.available.cards()[0];
        play_card(&mut game, played);
        assert!(!game.is_card_hidden(played.id));
        assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[0].id]));
        belief_tracks_hidden(&game);

        // Playing the hidden card reveals it; the next roll still hides.
        play_card(&mut game, deck[0]);
        assert!(!game.is_card_hidden(deck[0].id));
        assert_eq!(game.hidden_card_ids(), &HashSet::from([deck[1].id]));
        belief_tracks_hidden(&game);

        // With the roll impossible, replacement draws stay face-up.
        game.prob_mult = 0;
        let visible = game
            .available
            .cards()
            .into_iter()
            .find(|card| !game.is_card_hidden(card.id))
            .expect("a visible card");
        let hidden_before = game.hidden_card_ids().clone();
        play_card(&mut game, visible);
        assert_eq!(game.hidden_card_ids(), &hidden_before);
        belief_tracks_hidden(&game);
    }

    #[test]
    fn endless_scores_aggregate_without_truncation_or_nan() {
        let evaluation = |score: f64| ScoreEvaluation {
            score,
            money_delta: 0.0,
            min_score: score,
            max_score: score,
            triggers: 0,
            exact: true,
            jokers_after: Vec::new(),
        };

        let aggregate =
            aggregate_evaluations(vec![evaluation(1e17), evaluation(1e40)]).expect("aggregate");
        assert!(aggregate.score.is_finite());
        assert!(aggregate.score > 1e39);
        assert_eq!(aggregate.min_score, 1e17);
        assert_eq!(aggregate.max_score, 1e40);
        assert!(!aggregate.exact);

        // Clamped differences never produce NaN, even for infinities.
        assert_eq!((1e17_f64 - 1e40_f64).max(0.0), 0.0);
        assert_eq!((f64::INFINITY - f64::INFINITY).max(0.0), 0.0);
    }

    #[test]
    fn high_ante_targets_compare_in_endless_scale() {
        let mut game = game_with(vec![Card::new(Value::Ace, Suit::Heart)], Vec::new());
        let hand = game.available.cards();

        for target in [1e17, 1e40, f64::INFINITY] {
            game.required_score_override = Some(target);
            let farm = CandidateGenerator::new()
                .best_farm_play(&game, &hand, &HashSet::new(), None)
                .expect("a play below an endless target");
            assert!(game.score + farm.evaluation.max_score < game.required_score());
            assert!(!(game.required_score() - game.score).is_nan());
        }
    }

    #[test]
    fn stats_accumulate_endless_scores_without_truncation() {
        let mut stats = Stats::default();
        stats.add(Trial {
            cleared: true,
            cash: 5,
            margin: 1e40 - 1e38,
            progress: 1e40,
        });
        stats.add(Trial {
            cleared: false,
            cash: 0,
            margin: 0.0,
            progress: 1e17,
        });

        assert_eq!(stats.trials, 2);
        assert_eq!(stats.clears, 1);
        assert_eq!(stats.mean_progress(), (1e40 + 1e17) / 2.0);
        assert_eq!(stats.mean_margin(), 1e40 - 1e38);
    }
}
