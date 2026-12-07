//! Root actions: play/discard roots, clear/cash helpers, and the
//! root-to-plan conversion.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use balatro_rs::{
    action::Action as EngineAction,
    available::Available as EngineAvailable,
    card::{Card, Edition, Enhancement},
    game::{Game, ScoreEvaluation},
    stage::Stage as EngineStage,
};
use itertools::Itertools;

use crate::order::{JointStats, OrderGoal, reordered_game};
use crate::rollout::RootAction;
use crate::search::evaluate::Stats;
use crate::{Action, Candidate, Micro, Plan, ScoringWorlds};
use jimbo_types::{BlindIntent, CardBias};

pub(crate) struct RootCandidate {
    pub(crate) label: String,
    pub(crate) kind: RootKind,
    pub(crate) action: RootAction,
    pub(crate) joint: Option<JointStats>,
}

pub(crate) enum RootKind {
    Play {
        indices: Vec<usize>,
        evaluation: ScoreEvaluation,
    },
    Discard {
        indices: Vec<usize>,
    },
}

impl Micro {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_roots(
        &self,
        game: &Game,
        hand: &[Card],
        top: &[Candidate],
        money: Option<&Candidate>,
        joint_deadline: Option<Instant>,
        joint_evals: Option<usize>,
        worlds: Option<&ScoringWorlds>,
        intent: Option<BlindIntent>,
    ) -> Vec<RootCandidate> {
        let mut roots = Vec::new();
        let mut seen: HashSet<(u8, Vec<usize>)> = HashSet::new();

        let (conserve, bias) = match intent {
            Some(BlindIntent::Conserve { .. }) => (true, None),
            Some(BlindIntent::Bias { bias, .. }) => (false, Some(bias)),
            _ => (false, None),
        };
        let base = &top[0];
        let to_clear = game.score + base.evaluation.score >= game.required_score();
        let discard_slots = if conserve { 1 } else if to_clear { 1 } else { 3 };

        // Discards preserve the hand (and therefore the unused-hand bonus), so
        // give the larger kicker discards real root slots when the current
        // hand cannot clear. Never offer a discard root with no discards left:
        // the simulator rejects the action, which would otherwise turn a
        // rollout into a blind-step failure.
        if game.discards_remaining > 0 {
            for (index, indices) in discard_candidates(hand, &base.indices, bias)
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
                .or_else(|| {
                    crate::profile::score_calls();
                    base_game.calc_score_pure_summary(&cards)
                });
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
    pub(crate) fn plan_from_root(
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
                        crate::profile::score_calls();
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
}

pub(crate) fn play_root(
    label: impl Into<String>,
    hand: &[Card],
    candidate: &Candidate,
) -> RootCandidate {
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

pub(crate) fn roots_placeholder(candidate: &Candidate) -> RootCandidate {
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

pub(crate) fn cash_if_clears_with_order(
    game: &Game,
    hand: &[Card],
    indices: &[usize],
    order: Option<&[usize]>,
) -> Option<usize> {
    cash_if_clears(&reordered_game(game, order), hand, indices)
}

pub(crate) fn cash_if_clears(game: &Game, hand: &[Card], indices: &[usize]) -> Option<usize> {
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    let selected: HashSet<usize> = cards.iter().map(|card| card.id).collect();
    let mut available: Vec<(Card, bool)> = cards.iter().map(|card| (*card, true)).collect();
    for card in game.available.cards() {
        if !selected.contains(&card.id) {
            available.push((card, false));
        }
    }

    let mut sim = game.clone();
    crate::profile::clone_root_setup();
    sim.available = EngineAvailable::from_cards(available);
    sim.handle_action(EngineAction::Play()).ok()?;
    if matches!(sim.stage, EngineStage::PostBlind()) {
        Some(sim.money + sim.reward)
    } else {
        None
    }
}

pub(crate) fn hand_permutation(hand_len: usize, selected: &[usize]) -> Vec<usize> {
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
pub(crate) fn mouth_fallback_discard(hand: &[Card]) -> Option<Vec<usize>> {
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

pub(crate) fn discard_candidates(
    hand: &[Card],
    best_indices: &[usize],
    bias: Option<CardBias>,
) -> Vec<Vec<usize>> {
    let used: HashSet<usize> = best_indices.iter().copied().collect();
    let mut pool: Vec<usize> = (0..hand.len())
        .filter(|index| !used.contains(index))
        .collect();

    if pool.is_empty() {
        let mut by_rank: Vec<usize> = (0..hand.len()).collect();
        by_rank.sort_by_key(|index| hand[*index].value);
        pool = by_rank.into_iter().take(2).collect();
    }

    let majority_suit = if matches!(bias, Some(CardBias::MajoritySuit)) {
        let mut counts: HashMap<_, usize> = HashMap::new();
        for card in hand {
            *counts.entry(card.suit).or_default() += 1;
        }
        counts
            .into_iter()
            .max_by_key(|(suit, count)| (*count, std::cmp::Reverse(*suit)))
            .map(|(suit, _)| suit)
    } else {
        None
    };
    pool.sort_by_key(|index| {
        (
            bias_keep_score(hand, *index, bias, majority_suit),
            hand[*index].value,
            *index,
        )
    });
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

fn bias_keep_score(
    hand: &[Card],
    index: usize,
    bias: Option<CardBias>,
    majority_suit: Option<balatro_rs::card::Suit>,
) -> i32 {
    let card = &hand[index];
    match bias {
        None => 0,
        Some(CardBias::Face) => {
            if card.is_face_card() {
                100
            } else {
                0
            }
        }
        Some(CardBias::MajoritySuit) => {
            if majority_suit == Some(card.suit) {
                100
            } else {
                0
            }
        }
        Some(CardBias::ConnectedRanks) => {
            let value = card.value as i32;
            hand.iter()
                .filter(|other| {
                    other.id != card.id && ((other.value as i32) - value).abs() <= 2
                })
                .count() as i32
                * 20
        }
        Some(CardBias::Pairs) => {
            hand.iter()
                .filter(|other| other.id != card.id && other.value == card.value)
                .count() as i32
                * 30
        }
        Some(CardBias::Enhanced) => {
            if card.enhancement.is_some()
                || card.seal.is_some()
                || card.edition != Edition::Base
            {
                100
            } else {
                0
            }
        }
        Some(CardBias::HighRank) => card.chips() as i32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_rs::card::{Card, Suit, Value};

    #[test]
    fn face_bias_keeps_face_cards_over_low_cards() {
        let hand = [
            Card::new(Value::Jack, Suit::Heart),
            Card::new(Value::Two, Suit::Club),
        ];
        assert!(
            bias_keep_score(&hand, 0, Some(CardBias::Face), None)
                > bias_keep_score(&hand, 1, Some(CardBias::Face), None)
        );
    }

    #[test]
    fn pair_bias_keeps_duplicate_ranks() {
        let hand = [
            Card::new(Value::Nine, Suit::Heart),
            Card::new(Value::Nine, Suit::Club),
            Card::new(Value::Two, Suit::Spade),
        ];
        assert!(
            bias_keep_score(&hand, 0, Some(CardBias::Pairs), None)
                > bias_keep_score(&hand, 2, Some(CardBias::Pairs), None)
        );
    }
}
