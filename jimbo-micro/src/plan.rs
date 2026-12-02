//! Plan builders for intents, clears, setups, digs, discards, and fallbacks.

use std::collections::HashSet;
use std::time::Instant;

use balatro_rs::{
    card::{Card, Edition, card_display},
    game::Game,
};
use log::{debug, info};
use rayon::prelude::*;

use super::candidates::{Candidate, CandidateSet, compare_scores};
use super::economy::ClearLine;
use super::evaluate::Stats;
use super::order::{OrderGoal, log_joint, reordered_game};
use super::rollout::{RootAction, Strategy, Trial, World};
use super::roots::{
    RootCandidate, RootKind, cash_if_clears_with_order, hand_permutation, play_root,
};
use super::worlds::aggregate_order_evaluation;
use super::{Action, BlindIntent, Micro, Plan, ScoringWorlds, TOP_LINE_LOG_LIMIT, search};

impl Micro {
    /// Dispatch a macro-selected intent onto the existing candidate data.
    ///
    /// `Clear` and `Farm` return `None`: they continue through the normal
    /// planner, which forces economy off/on at the `immediate_clear` gate.
    /// `Setup`/`Dig` either return a direct plan or `None` when the request
    /// cannot be satisfied, in which case the Clear path below is the valid
    /// fallback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn intent_plan(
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
    pub(crate) fn immediate_clear(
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
    pub(crate) fn action_stats(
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
    pub(crate) fn fallback_plan(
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
