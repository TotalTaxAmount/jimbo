use std::collections::HashSet;
use std::time::{Duration, Instant};

use balatro_rs::{
    action::Action as EngineAction,
    available::Available as EngineAvailable,
    card::{Card, Enhancement},
    game::{Game, ScoreEvaluation},
    stage::Stage as EngineStage,
};
use itertools::Itertools;
use log::{debug, info};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use rayon::prelude::*;

use crate::config::MicroConfig;

mod m4;
mod rollout;

use rollout::{RootAction, Trial};

/// Candidate generation helpers: score/money play enumeration, card ordering,
/// and joker ordering.
struct CandidateGenerator {
    /// Keep this many top plays before optimizing card order.
    top_plays: usize,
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
}

impl CandidateGenerator {
    pub fn new() -> Self {
        Self { top_plays: 8 }
    }

    fn with_top_plays(top_plays: usize) -> Self {
        Self {
            top_plays: top_plays.max(1),
        }
    }

    pub(crate) fn top_plays(&self, game: &Game, hand: &[Card], limit: usize) -> Vec<Candidate> {
        let mut candidates = self.enumerate(game, hand);
        candidates.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));
        candidates.truncate(limit);

        let mut ordered = self.order_all(game, hand, candidates);
        ordered.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));
        ordered
    }

    /// Score every legal play subset once. `top_plays` and `money_plays` rank
    /// this same result by different keys.
    fn enumerate(&self, game: &Game, hand: &[Card]) -> Vec<Candidate> {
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
        candidates
    }

    fn order_all(&self, game: &Game, hand: &[Card], candidates: Vec<Candidate>) -> Vec<Candidate> {
        candidates
            .into_iter()
            .map(|candidate| {
                let (indices, evaluation) =
                    self.best_card_order(game, hand, &candidate.indices, candidate.evaluation);
                Candidate {
                    indices,
                    evaluation,
                }
            })
            .collect()
    }

    pub(crate) fn best_play(&self, game: &Game, hand: &[Card]) -> Option<Candidate> {
        self.top_plays(game, hand, self.top_plays)
            .into_iter()
            .next()
    }

    /// Best play by unordered score. Callers that execute the play should
    /// order it with [`Self::order_candidate`] afterwards; ordering every
    /// candidate is only worthwhile for the final decision.
    pub(crate) fn top_play_unordered(&self, game: &Game, hand: &[Card]) -> Option<Candidate> {
        let mut candidates = self.enumerate(game, hand);
        candidates.sort_by(|a, b| compare_scores(&a.evaluation, &b.evaluation));
        candidates.into_iter().next()
    }

    pub(crate) fn order_candidate(
        &self,
        game: &Game,
        hand: &[Card],
        candidate: &Candidate,
    ) -> Candidate {
        let (indices, evaluation) =
            self.best_card_order(game, hand, &candidate.indices, candidate.evaluation.clone());
        Candidate {
            indices,
            evaluation,
        }
    }

    pub(crate) fn money_plays(&self, game: &Game, hand: &[Card], limit: usize) -> Vec<Candidate> {
        let mut candidates = self.enumerate(game, hand);
        candidates.sort_by(compare_money);
        candidates.truncate(limit);

        let mut ordered = self.order_all(game, hand, candidates);
        ordered.sort_by(compare_money);
        ordered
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
            // Blueprint/Brainstorm/Seltzer effects depend on joker order, so
            // rebuild the cached effect registry for the permuted layout.
            let jokers = variant.jokers.clone();
            variant
                .effect_registry
                .register_jokers(jokers, &variant.clone());
            if let Some(evaluation) = variant.calc_score_pure(&cards) {
                if compare_scores(&evaluation, &best_evaluation).is_lt() {
                    best_evaluation = evaluation;
                    best_order = Some(permutation);
                }
            }
        }

        (best_order, best_evaluation)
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
        self.progress_sum += trial.progress as f64;
        if trial.cleared {
            self.clears += 1;
            self.cash_sum += trial.cash as f64;
            self.margin_sum += trial.margin as f64;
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

/// Level-1 planner: roll the remaining blind out under sampled draw-pile
/// orders, then prefer survival with a small risk tolerance and cash-out money
/// as the tie-breaker.
pub struct Micro {
    inner: CandidateGenerator,
    worlds: usize,
    risk_epsilon: f64,
    recursive_depth: usize,
    search_budget: Option<Duration>,
    world_seed: Option<u64>,
    parallel: bool,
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

    pub fn with_config(config: MicroConfig) -> Self {
        Self {
            inner: CandidateGenerator::with_top_plays(config.top_plays),
            worlds: config.worlds,
            risk_epsilon: config.risk_epsilon,
            recursive_depth: config.recursive_depth,
            search_budget: config.search_budget(),
            world_seed: config.world_seed,
            parallel: config.parallel,
        }
    }

    pub fn decide(&self, game: &Game) -> Plan {
        let start = Instant::now();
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

        let Some(best) = self.inner.best_play(game, &hand) else {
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
        };

        let (joker_order, _) = self.inner.optimize_joker_order(game, &best, &hand);
        let mut eval_game = game.clone();
        if let Some(order) = &joker_order {
            eval_game.jokers = order
                .iter()
                .map(|index| game.jokers[*index].clone())
                .collect();
        }

        let top = self.inner.top_plays(&eval_game, &hand, 4);
        let Some(base) = top.first() else {
            return self.fallback_plan(&eval_game, &hand, &best, joker_order);
        };

        // If a play is guaranteed to clear, take it. Never spend a discard
        // (or risk a weaker line) when the blind is already won.
        if let Some(plan) = self.immediate_clear(&eval_game, &hand, &top, &joker_order) {
            return plan;
        }

        let roots = self.build_roots(&eval_game, &hand, &top, &joker_order);
        if roots.is_empty() {
            let mut plan = self.plan_from_root(
                &hand,
                &roots_placeholder(base, &joker_order),
                &Stats::default(),
            );
            plan.p_clear = None;
            plan.expected_cash = None;
            return plan;
        }

        let worlds = self.worlds(game);
        if worlds.is_empty() {
            let mut plan = self.plan_from_root(&hand, &roots[0], &Stats::default());
            plan.p_clear = None;
            plan.expected_cash = None;
            return plan;
        }

        let stats = self.evaluate(game, &roots, &worlds);
        let Some(chosen) = choose(&stats, &roots, self.risk_epsilon) else {
            return self.fallback_plan(&eval_game, &hand, &best, joker_order);
        };

        let root = &roots[chosen];
        let stat = &stats[chosen];

        for (candidate, candidate_stats) in roots.iter().zip(stats.iter()) {
            debug!(
                "{}: p={:.2} cash={:.1} trials={} progress={:.1}",
                candidate.label,
                candidate_stats.p(),
                candidate_stats.mean_cash(),
                candidate_stats.trials,
                candidate_stats.mean_progress()
            );
        }

        let immediate = match &root.kind {
            RootKind::Play { evaluation, .. } => {
                game.score as f64 + evaluation.score >= game.required_score() as f64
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

        self.plan_from_root(&hand, root, stat)
    }

    /// If any play is guaranteed to clear the blind, take the best one by
    /// cash-out money. Discarding when a winning hand exists is never useful.
    fn immediate_clear(
        &self,
        game: &Game,
        hand: &[Card],
        top: &[Candidate],
        joker_order: &Option<Vec<usize>>,
    ) -> Option<Plan> {
        let remaining = game.required_score().saturating_sub(game.score);
        let mut candidates = Vec::new();
        let mut seen: HashSet<Vec<usize>> = HashSet::new();

        for candidate in top.iter().take(4) {
            let mut key = candidate.indices.clone();
            key.sort_unstable();
            if seen.insert(key) {
                candidates.push(candidate.clone());
            }
        }
        for candidate in self.inner.money_plays(game, hand, 1) {
            let mut key = candidate.indices.clone();
            key.sort_unstable();
            if seen.insert(key) {
                candidates.push(candidate);
            }
        }

        let mut best: Option<(usize, Candidate)> = None;
        for candidate in candidates {
            if !candidate.evaluation.exact || candidate.evaluation.min_score < remaining {
                continue;
            }
            if let Some(cash) = cash_if_clears(game, hand, &candidate.indices) {
                if best.as_ref().is_none_or(|(best_cash, _)| cash > *best_cash) {
                    best = Some((cash, candidate));
                }
            }
        }

        let (cash, candidate) = best?;
        let order = hand_permutation(hand.len(), &candidate.indices);
        let identity = order
            .iter()
            .enumerate()
            .all(|(index, value)| index == *value);
        info!(
            "immediate clear: {:?} for ${} (min score {} vs remaining {})",
            candidate.indices, cash, candidate.evaluation.min_score, remaining
        );

        Some(Plan {
            joker_order: joker_order.clone(),
            hand_order: if identity { None } else { Some(order) },
            action: Action::Play,
            play_count: candidate.indices.len(),
            fallback_play: candidate.indices,
            predicted: Some(candidate.evaluation),
            p_clear: Some(1.0),
            expected_cash: Some(cash as f64),
        })
    }

    fn fallback_plan(
        &self,
        game: &Game,
        hand: &[Card],
        best: &Candidate,
        joker_order: Option<Vec<usize>>,
    ) -> Plan {
        let evaluation = match &joker_order {
            Some(order) => {
                let mut variant = game.clone();
                variant.jokers = order
                    .iter()
                    .map(|index| game.jokers[*index].clone())
                    .collect();
                let cards: Vec<Card> = best.indices.iter().map(|index| hand[*index]).collect();
                variant
                    .calc_score_pure(&cards)
                    .unwrap_or_else(|| best.evaluation.clone())
            }
            None => best.evaluation.clone(),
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
                joker_order,
            },
        };
        let mut plan = self.plan_from_root(hand, &root, &Stats::default());
        plan.p_clear = None;
        plan.expected_cash = None;
        plan
    }

    fn build_roots(
        &self,
        eval_game: &Game,
        hand: &[Card],
        top: &[Candidate],
        joker_order: &Option<Vec<usize>>,
    ) -> Vec<RootCandidate> {
        let mut roots = Vec::new();
        let mut seen: HashSet<(u8, Vec<usize>)> = HashSet::new();

        let base = &top[0];
        let to_clear =
            eval_game.score as f64 + base.evaluation.score >= eval_game.required_score() as f64;
        let discard_slots = if to_clear { 1 } else { 3 };

        // Discards preserve the hand (and therefore the unused-hand bonus), so
        // give the larger kicker discards real root slots when the current
        // hand cannot clear.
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
                    joker_order: joker_order.clone(),
                },
            });
        }

        let score_slots = if to_clear { 4 } else { 3 };
        for (index, candidate) in top.iter().take(score_slots).enumerate() {
            add_play_root(
                &mut roots,
                &mut seen,
                format!("play:score:{}", index + 1),
                candidate.indices.clone(),
                candidate.evaluation.clone(),
                hand,
                joker_order,
            );
        }

        for (index, candidate) in self
            .inner
            .money_plays(eval_game, hand, 1)
            .iter()
            .enumerate()
        {
            add_play_root(
                &mut roots,
                &mut seen,
                format!("play:money:{}", index + 1),
                candidate.indices.clone(),
                candidate.evaluation.clone(),
                hand,
                joker_order,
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
            if let Some(evaluation) = eval_game.calc_score_pure(&cards) {
                if evaluation.score + 1e-6 >= base.evaluation.score
                    && evaluation.money_delta + 1e-6 >= base.evaluation.money_delta
                {
                    add_play_root(
                        &mut roots,
                        &mut seen,
                        "play:cycle".to_string(),
                        indices,
                        evaluation,
                        hand,
                        joker_order,
                    );
                }
            }
        }

        roots.truncate(8);
        roots
    }

    fn plan_from_root(&self, hand: &[Card], root: &RootCandidate, stats: &Stats) -> Plan {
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
                Plan {
                    joker_order,
                    hand_order: if identity { None } else { Some(order) },
                    action: Action::Play,
                    play_count: indices.len(),
                    fallback_play: indices.clone(),
                    predicted: Some(evaluation.clone()),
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

    fn worlds(&self, game: &Game) -> Vec<Vec<Card>> {
        let deck = game.deck.cards();
        let base = self.world_base_seed(game);
        (0..self.worlds)
            .map(|trial| {
                let mut rng = StdRng::seed_from_u64(splitmix64(base ^ WORLD_DOMAIN ^ trial as u64));
                let mut world = deck.clone();
                world.shuffle(&mut rng);
                world
            })
            .collect()
    }

    fn evaluate_world(
        &self,
        game: &Game,
        roots: &[RootCandidate],
        world: &[Card],
        trial: usize,
        deadline: Option<Instant>,
    ) -> Option<Vec<Trial>> {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return None;
        }
        let seed = game
            .seed
            .wrapping_add((trial as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        Some(
            roots
                .iter()
                .map(|root| {
                    m4::evaluate_root(
                        game,
                        &root.action,
                        world,
                        &self.inner,
                        self.recursive_depth,
                        deadline,
                        seed,
                    )
                    .or_else(|| rollout::simulate(game, &root.action, world, seed))
                    .unwrap_or(Trial {
                        cleared: false,
                        cash: 0,
                        margin: 0,
                        progress: game.score,
                    })
                })
                .collect(),
        )
    }

    fn evaluate(&self, game: &Game, roots: &[RootCandidate], worlds: &[Vec<Card>]) -> Vec<Stats> {
        let start = Instant::now();
        let deadline = self.search_budget.map(|budget| start + budget);

        // A world is evaluated completely or skipped, never partially; the
        // ordered collection keeps aggregation deterministic.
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
        stats
    }
}

/// Distinguishes world shuffles from scoring RNG derived from the same seed.
const WORLD_DOMAIN: u64 = 0x5DEE_CE66_D1CE_4E5B;

/// Stable per-state seed, so a decision is reproducible and different states
/// do not reuse the same shuffle pattern.
fn state_seed(game: &Game) -> u64 {
    let mix = |hash: u64, value: u64| (hash ^ value).wrapping_mul(0x0000_0100_0000_01b3);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    hash = mix(hash, game.seed);
    hash = mix(hash, game.ante_current as u64);
    hash = mix(hash, game.round as u64);
    hash = mix(hash, game.score as u64);
    hash = mix(hash, game.required_score() as u64);
    hash = mix(hash, game.plays as u64);
    hash = mix(hash, game.discards_remaining as u64);
    let mut hand: Vec<usize> = game.available.cards().iter().map(|card| card.id).collect();
    hand.sort_unstable();
    for id in hand {
        hash = mix(hash, id as u64);
    }
    hash
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut mixed = value;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

fn add_play_root(
    roots: &mut Vec<RootCandidate>,
    seen: &mut HashSet<(u8, Vec<usize>)>,
    label: String,
    indices: Vec<usize>,
    evaluation: ScoreEvaluation,
    hand: &[Card],
    joker_order: &Option<Vec<usize>>,
) {
    let mut key = indices.clone();
    key.sort_unstable();
    if !seen.insert((0, key)) {
        return;
    }
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    roots.push(RootCandidate {
        label,
        kind: RootKind::Play {
            indices,
            evaluation,
        },
        action: RootAction {
            play: Some(cards),
            discard: None,
            joker_order: joker_order.clone(),
        },
    });
}

fn roots_placeholder(candidate: &Candidate, joker_order: &Option<Vec<usize>>) -> RootCandidate {
    RootCandidate {
        label: "fallback".to_string(),
        kind: RootKind::Play {
            indices: candidate.indices.clone(),
            evaluation: candidate.evaluation.clone(),
        },
        action: RootAction {
            play: Some(Vec::new()),
            discard: None,
            joker_order: joker_order.clone(),
        },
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
        game.required_score_override = Some(10);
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
        game.required_score_override = Some(10);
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
        game.required_score_override = Some(10);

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

    fn world_ids(worlds: &[Vec<Card>]) -> Vec<Vec<usize>> {
        worlds
            .iter()
            .map(|world| world.iter().map(|card| card.id).collect())
            .collect()
    }

    #[test]
    fn world_shuffles_are_deterministic_per_state() {
        let micro = Micro::new();
        let game = deterministic_game();

        let first = world_ids(&micro.worlds(&game));
        let second = world_ids(&micro.worlds(&game));
        assert_eq!(first, second);
        assert_eq!(first.len(), micro.worlds);

        let mut other = game.clone();
        other.score += 1;
        assert_ne!(first, world_ids(&micro.worlds(&other)));

        let mut shuffled = first[0].clone();
        shuffled.sort_unstable();
        let mut deck: Vec<usize> = game.deck.cards().iter().map(|card| card.id).collect();
        deck.sort_unstable();
        assert_eq!(shuffled, deck);
    }

    #[test]
    fn decide_is_reproducible_for_a_fixed_seed() {
        let micro = Micro::new();
        let mut game = deterministic_game();
        game.required_score_override = Some(40);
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
        let mut serial = MicroConfig::default();
        serial.parallel = false;
        serial.search_budget_ms = Some(0);
        serial.worlds = 4;
        let mut parallel = serial.clone();
        parallel.parallel = true;

        let mut game = deterministic_game();
        game.required_score_override = Some(40);
        game.discards_remaining = 2;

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
            let (indices, evaluation) =
                generator.best_card_order(game, hand, &candidate.indices, candidate.evaluation);
            ordered.push(Candidate {
                indices,
                evaluation,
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
        game.required_score_override = Some(50_000);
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
}
