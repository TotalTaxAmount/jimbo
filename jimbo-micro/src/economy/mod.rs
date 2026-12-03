//! Economy and farm planning: clear lines, finishers, farm roots, and the
//! `Farm(k)` blind economy.

use std::collections::HashSet;
use std::time::Instant;

use balatro_rs::{
    action::Action as EngineAction,
    available::Available as EngineAvailable,
    card::{Card, Enhancement},
    game::Game,
    hand::SelectHand,
    joker::{Jokers, SelectorValue},
    rank::HandRank,
};
use balatro_types::BossBlind;
use log::info;
use rayon::prelude::*;

use super::candidates::{Candidate, CandidateSet};
use super::order::{JointChoice, OrderGoal, reordered_game};
use super::rollout::{self, RootAction, Strategy, Trial, World};
use super::search::evaluate::Stats;
use super::search::roots::hand_permutation;
use super::{Action, Micro, Plan, ScoringWorlds};

/// One guaranteed clearing play, used as both the rush baseline and a
/// potential reserve set for `Farm(k)`.
#[derive(Clone)]
pub(crate) struct ClearLine {
    pub(crate) cash: usize,
    pub(crate) candidate: Candidate,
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

impl Micro {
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
            crate::profile::clone_root_setup();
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
            crate::profile::clone_registration();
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
            crate::profile::clone_registration();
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
    pub(crate) fn blind_economy(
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
            crate::profile::score_calls();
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
}

pub(crate) fn play_rank(game: &Game, hand: &[Card], indices: &[usize]) -> Option<HandRank> {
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
pub(crate) fn farm_rank_allowed(
    game: &Game,
    rank: HandRank,
    finisher_rank: Option<HandRank>,
) -> bool {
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

#[cfg(test)]
mod tests;
