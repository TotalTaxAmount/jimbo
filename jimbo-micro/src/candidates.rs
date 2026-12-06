//! Candidate generation: score/money play enumeration, rank analysis, and
//! the candidate ranking helpers.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use balatro_rs::{
    card::{Card, Enhancement},
    game::{Game, ScoreEvaluation},
    hand::{MadeHand, SelectHand},
    joker::JokerEffects,
    rank::HandRank,
};
use balatro_types::BossBlind;
use itertools::Itertools;
use rayon::prelude::*;

use jimbo_types::MicroConfig;

use super::economy::farm_rank_allowed;
use super::order::JointStats;
use super::worlds::ScoringWorlds;

/// Candidate generation helpers: score/money play enumeration and rank
/// analysis.
pub(crate) struct CandidateGenerator {
    /// Keep this many top plays before optimizing card order.
    pub(crate) top_plays: usize,
    /// Lineups up to this size use exact permutation search.
    pub(crate) order_exact_limit: usize,
    /// Optional wall-clock cap per order search.
    pub(crate) order_budget: Option<Duration>,
    /// Exact joint card+joker search up to this many jokers.
    pub(crate) joint_exact_jokers: usize,
    /// How many top plays get a joint configuration search.
    pub(crate) joint_candidates: usize,
    /// Coordinate-ascent iterations for larger joint searches.
    pub(crate) joint_iterations: usize,
    /// Maximum starting orders for the approximate joint search.
    pub(crate) joint_starts: usize,
    /// Joint neighbourhood polish passes after coordinate ascent.
    pub(crate) joint_polish_passes: usize,
    /// Optional wall-clock cap per joint search.
    pub(crate) joint_budget: Option<Duration>,
    /// Deterministic cap on exact joint configurations when time is off.
    pub(crate) joint_max_evals: Option<usize>,
    /// How many made-hand ranks are added as setup candidates.
    pub(crate) rank_candidates: usize,
    /// How many extra hand ranks the recursive search considers.
    pub(crate) next_rank_actions: usize,
    /// Parallelise independent top-level scoring work.
    pub(crate) parallel: bool,
}

impl Default for CandidateGenerator {
    fn default() -> Self {
        Self::new()
    }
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
pub(crate) struct CandidateSet {
    pub(crate) candidates: Vec<Candidate>,
}

#[derive(Clone)]
pub(crate) struct PlayStat {
    pub(crate) indices: Vec<usize>,
    pub(crate) score: f64,
    pub(crate) money: f64,
}

pub(crate) struct PlayAnalysis {
    pub(crate) best_score: Option<PlayStat>,
    pub(crate) best_money: Option<PlayStat>,
    pub(crate) by_rank: Vec<(HandRank, PlayStat)>,
}

/// Stable identity of the scoring computation for one played subset.
///
/// When [`subset_dedupe_allowed`] holds, two subsets with the same signature
/// produce the same score: the made-hand rank, the scoring cards in hand
/// order, and the number of played cards capture every input the scorer can
/// read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ScoreSignature {
    rank: HandRank,
    played: u8,
    scored: u8,
    ids: [usize; 5],
}

impl ScoreSignature {
    pub(crate) fn new(made: &MadeHand, played: usize) -> Self {
        let cards = made.hand.cards_slice();
        let scored = cards.len().min(5) as u8;
        let mut ids = [0usize; 5];
        for (slot, card) in cards.iter().take(5).enumerate() {
            ids[slot] = card.id;
        }
        ids[..scored as usize].sort_unstable();
        Self {
            rank: made.rank,
            played: played as u8,
            scored,
            ids,
        }
    }
}

/// Whether score-equivalent subsets may share one scoring pass.
///
/// The scorer reads cards outside the scoring subset only through held-card
/// effects, Stone kickers, and the handful of Jokers that explicitly inspect
/// every played card or the played count. The
/// [`JokerEffects::score_depends_on_unscored_cards`] method is the exhaustive
/// classification of that last group.
pub(crate) fn subset_dedupe_allowed(game: &Game) -> bool {
    if game.has_splash() || game.active_boss() == Some(BossBlind::Hook) {
        return false;
    }
    if game.available.iter().any(|card| {
        matches!(
            card.enhancement,
            Some(Enhancement::Stone) | Some(Enhancement::Steel)
        )
    }) {
        return false;
    }
    !game
        .jokers
        .iter()
        .any(|joker| joker.score_depends_on_unscored_cards())
}

/// Visit every subset of `1..=max_count` indices in count-major lexicographic
/// order, reusing one stack buffer. This matches `itertools::combinations`
/// order without allocating a vector per subset.
pub(crate) fn for_each_subset(hand_len: usize, max_count: usize, mut visit: impl FnMut(&[usize])) {
    let max_count = max_count.min(5).min(hand_len);
    let mut indices = [0usize; 5];
    for count in 1..=max_count {
        for (slot, index) in indices[..count].iter_mut().enumerate() {
            *index = slot;
        }
        'subsets: loop {
            visit(&indices[..count]);
            let mut slot = count;
            loop {
                if slot == 0 {
                    break 'subsets;
                }
                slot -= 1;
                if indices[slot] < hand_len - count + slot {
                    indices[slot] += 1;
                    for next in (slot + 1)..count {
                        indices[next] = indices[next - 1] + 1;
                    }
                    break;
                }
            }
        }
    }
}

/// Number of subsets visited by [`for_each_subset`].
pub(crate) fn subset_count(hand_len: usize, max_count: usize) -> usize {
    let max_count = max_count.min(5).min(hand_len);
    (1..=max_count)
        .map(|count| {
            (0..count).fold(1usize, |acc, index| {
                acc * (hand_len - count + index + 1) / (index + 1)
            })
        })
        .sum()
}

impl CandidateGenerator {
    pub fn new() -> Self {
        Self::from_config(&MicroConfig::default())
    }

    pub(crate) fn from_config(config: &MicroConfig) -> Self {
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
    pub(crate) fn can_parallelize(&self, work: usize) -> bool {
        self.parallel && work >= 8 && rayon::current_thread_index().is_none()
    }

    pub(crate) fn next_rank_actions(&self) -> usize {
        self.next_rank_actions
    }

    pub(crate) fn top_plays(&self, game: &Game, hand: &[Card], limit: usize) -> Vec<Candidate> {
        let set = self.enumerate_set(game, hand, None);
        self.top_plays_from(game, hand, &set, limit, None)
    }
    pub(crate) fn top_plays_from(
        &self,
        game: &Game,
        hand: &[Card],
        set: &CandidateSet,
        limit: usize,
        worlds: Option<&ScoringWorlds>,
    ) -> Vec<Candidate> {
        crate::profile::best_play_calls();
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
    pub(crate) fn enumerate_set(
        &self,
        game: &Game,
        hand: &[Card],
        worlds: Option<&ScoringWorlds>,
    ) -> CandidateSet {
        let _timer = crate::profile::Timer::new(crate::profile::Metric::Enumerate);
        let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
        let count = subset_count(hand.len(), max_cards);
        crate::profile::subsets_enumerated(count as u64);

        let candidates: Vec<Candidate> = if self.can_parallelize(count) {
            // Top-level work: let Rayon spread the prefix. The parallel path
            // keeps the materialized selection list; it is once per decision,
            // and independent tasks cannot share a signature cache.
            let mut selections: Vec<Vec<usize>> = Vec::with_capacity(count);
            for_each_subset(hand.len(), max_cards, |selection| {
                selections.push(selection.to_vec());
            });
            selections
                .par_iter()
                .map(|selection| self.score_selection(game, hand, selection, worlds))
                .collect::<Vec<_>>()
                .into_iter()
                .flatten()
                .collect()
        } else if worlds.is_none() && subset_dedupe_allowed(game) {
            let mut cache = HashMap::new();
            let mut candidates = Vec::with_capacity(count);
            for_each_subset(hand.len(), max_cards, |selection| {
                if let Some(candidate) =
                    self.score_selection_deduped(game, hand, selection, &mut cache)
                {
                    candidates.push(candidate);
                }
            });
            candidates
        } else {
            let mut candidates = Vec::with_capacity(count);
            for_each_subset(hand.len(), max_cards, |selection| {
                if let Some(candidate) = self.score_selection(game, hand, selection, worlds) {
                    candidates.push(candidate);
                }
            });
            candidates
        };

        CandidateSet { candidates }
    }

    /// Score one selection, reusing the score of an earlier selection with the
    /// same [`ScoreSignature`]. Used only when [`subset_dedupe_allowed`] holds.
    fn score_selection_deduped(
        &self,
        game: &Game,
        hand: &[Card],
        selection: &[usize],
        cache: &mut HashMap<ScoreSignature, ScoreEvaluation>,
    ) -> Option<Candidate> {
        // Cerulean Bell's forced card cannot be left out of a played hand.
        if let Some(forced) = game.forced_card_id
            && let Some(position) = hand.iter().position(|card| card.id == forced)
            && !selection.contains(&position)
        {
            return None;
        }
        let cards: Vec<Card> = selection.iter().map(|index| hand[*index]).collect();
        let made = SelectHand::new(cards)
            .best_hand_with_rules(game.hand_rules())
            .ok()?;
        if game.hand_debuffs(made.rank) {
            return None;
        }
        let rank = made.rank;
        let signature = ScoreSignature::new(&made, selection.len());
        let evaluation = if let Some(evaluation) = cache.get(&signature) {
            evaluation.clone()
        } else {
            crate::profile::score_calls();
            let evaluation = game.calc_score_pure_made_only(made)?;
            // A >12-trigger fallback samples with thread RNG; never reuse a
            // sampled score for a different subset.
            if evaluation.triggers <= 12 || evaluation.exact {
                cache.insert(signature, evaluation.clone());
            }
            evaluation
        };
        Some(Candidate {
            indices: selection.to_vec(),
            evaluation,
            joker_order: None,
            rank: Some(rank),
            joint: None,
        })
    }

    pub(crate) fn score_selection(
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
                let made = SelectHand::new(cards)
                    .best_hand_with_rules(game.hand_rules())
                    .ok()?;
                if game.hand_debuffs(made.rank) {
                    return None;
                }
                let rank = made.rank;
                crate::profile::score_calls();
                let evaluation = game.calc_score_pure_made_only(made)?;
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
    /// Scored subsets for one hand, without card/joker ordering.
    pub(crate) fn enumerate(&self, game: &Game, hand: &[Card]) -> Vec<Candidate> {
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
                        crate::profile::score_calls();
                        game.calc_score_pure_summary(&cards)
                    }
                };
                crate::profile::subsets_enumerated(1);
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
        crate::profile::best_play_calls();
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
        crate::profile::best_play_calls();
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

    pub(crate) fn money_plays_from(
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
    pub(crate) fn money_plays_below_from(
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
    pub(crate) fn analyze_plays(&self, game: &Game, hand: &[Card]) -> PlayAnalysis {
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
    pub(crate) fn top_plays_by_rank(
        &self,
        game: &Game,
        hand: &[Card],
        limit: usize,
    ) -> Vec<Candidate> {
        let set = self.enumerate_set(game, hand, None);
        self.top_plays_by_rank_from(game, hand, &set, limit, None)
    }

    pub(crate) fn top_plays_by_rank_from(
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
        crate::profile::score_calls();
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
}

/// Higher money first, then score.
pub(crate) fn compare_money(left: &Candidate, right: &Candidate) -> std::cmp::Ordering {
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

pub(crate) fn sorted_key(indices: &[usize]) -> Vec<usize> {
    let mut key = indices.to_vec();
    key.sort_unstable();
    key
}

/// Higher score is better; break exact ties on money.
pub(crate) fn compare_scores(
    left: &ScoreEvaluation,
    right: &ScoreEvaluation,
) -> std::cmp::Ordering {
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

fn stat_better(candidate: &PlayStat, best: &PlayStat) -> bool {
    candidate.score > best.score + 1e-9
        || ((candidate.score - best.score).abs() <= 1e-9 && candidate.money > best.money + 1e-9)
}
