use std::collections::{HashMap, HashSet};
use std::time::Instant;

use balatro_rs::{
    action::Action,
    available::Available,
    card::{Card, Enhancement},
    deck::Deck,
    game::Game,
    hand::SelectHand,
    joker::Jokers,
    rank::HandRank,
    stage::{End, Stage},
};

use super::candidates::{
    CandidateGenerator, ScoreSignature, for_each_subset, subset_dedupe_allowed,
};

/// How many policy steps (plays/discards) one rollout may take. Farming adds
/// a few plays before the finisher, so leave headroom over the old limit.
const MAX_POLICY_STEPS: usize = 24;

/// One paired rollout sample: a complete hand from the belief, when the
/// decision hand has hidden slots, and a shuffled draw pile.
///
/// Visible hands keep `hand == None`, so their rollouts are byte-identical to
/// the draw-pile-only worlds used before belief rollouts.
pub struct World {
    /// Sampled complete hand in slot order. `None` leaves the game's hand.
    pub hand: Option<Vec<Card>>,
    /// Sampled Joker permutation in position order. `None` leaves the game's
    /// lineup (the visible path).
    pub jokers: Option<Vec<Jokers>>,
    /// Shuffled draw pile for this trial.
    pub deck: Vec<Card>,
}

/// A root action to evaluate across sampled worlds.
pub struct RootAction {
    /// Representative-hand cards. Used when the rollout has no belief hand.
    pub play: Option<Vec<Card>>,
    pub discard: Option<Vec<Card>>,
    /// Positions in the decision hand, so the same root can be resolved
    /// against a different belief hand (same ids and positions).
    pub play_indices: Option<Vec<usize>>,
    pub discard_indices: Option<Vec<usize>>,
    pub joker_order: Option<Vec<usize>>,
}

/// A root action resolved against one rollout hand.
pub(crate) enum Resolved {
    Play(Vec<Card>),
    Discard(Vec<Card>),
}

impl RootAction {
    /// Resolve the root cards for a rollout.
    ///
    /// With a belief hand, root positions are re-read from that hand; ids are
    /// preserved across worlds, so `select_cards` still matches. Without one,
    /// the representative cards are used unchanged.
    pub(crate) fn resolve(&self, hand: Option<&[Card]>) -> Option<Resolved> {
        match (&self.play, &self.discard) {
            (Some(cards), None) => {
                let cards = match hand {
                    Some(hand) => resolve_indices(hand, self.play_indices.as_deref()?)?,
                    None => cards.clone(),
                };
                Some(Resolved::Play(cards))
            }
            (None, Some(cards)) => {
                let cards = match hand {
                    Some(hand) => resolve_indices(hand, self.discard_indices.as_deref()?)?,
                    None => cards.clone(),
                };
                Some(Resolved::Discard(cards))
            }
            _ => None,
        }
    }
}

fn resolve_indices(hand: &[Card], indices: &[usize]) -> Option<Vec<Card>> {
    indices
        .iter()
        .map(|&index| hand.get(index).copied())
        .collect()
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrialStatus {
    /// Ordinary blind clear, stage moved to `PostBlind`.
    Cleared,
    /// Final-Boss win, stage moved to `End(Win)`.
    Won,
    /// Genuine loss, no legal continuation.
    Lost,
    /// The policy-step cap was reached without a terminal state.
    Horizon,
    /// The wall-clock deadline expired before a terminal state.
    Deadline,
    /// The simulator rejected a policy action or could not resolve it.
    Invalid,
}

impl TrialStatus {
    pub fn is_success(self) -> bool {
        matches!(self, Self::Cleared | Self::Won)
    }

    pub fn is_complete(self) -> bool {
        !matches!(self, Self::Horizon | Self::Deadline | Self::Invalid)
    }
}

#[derive(Clone, Debug)]
pub struct Trial {
    pub status: TrialStatus,
    pub cash: usize,
    /// Score above the blind target on a clear (0 otherwise).
    pub margin: f64,
    /// Score reached by the rollout.
    pub progress: f64,
}

impl Trial {
    pub fn terminal(status: TrialStatus, cash: usize, margin: f64, progress: f64) -> Self {
        Self {
            status,
            cash,
            margin,
            progress,
        }
    }

    #[cfg(test)]
    pub fn cleared(&self) -> bool {
        self.status.is_success()
    }
}

/// Simulate one root action in one sampled belief hand / draw-pile order, then
/// continue with the configured strategy until the blind ends.
pub(crate) fn simulate(
    game: &Game,
    action: &RootAction,
    world: &World,
    generator: &CandidateGenerator,
    strategy: &Strategy,
    seed: u64,
    deadline: Option<Instant>,
) -> Option<Trial> {
    let mut sim = game.clone();
    crate::profile::clone_root_setup();
    sim.deck = Deck::from_cards(world.deck.clone());
    if let Some(hand) = &world.hand {
        sim.available = Available::from_cards(hand.iter().map(|card| (*card, false)).collect());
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
    sim.register_jokers();
    crate::profile::clone_registration();

    match action.resolve(world.hand.as_deref())? {
        Resolved::Play(cards) => {
            select_cards(&mut sim, &cards);
            sim.handle_action(Action::Play()).ok()?;
        }
        Resolved::Discard(cards) => {
            select_cards(&mut sim, &cards);
            sim.handle_action(Action::Discard()).ok()?;
        }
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
    crate::profile::clone_continuation_entry();
    sim.reseed(seed);
    policy_loop(&mut sim, generator, strategy, deadline)
}

fn policy_loop(
    sim: &mut Game,
    generator: &CandidateGenerator,
    strategy: &Strategy,
    deadline: Option<Instant>,
) -> Option<Trial> {
    let _timer = crate::profile::Timer::new(crate::profile::Metric::PolicyLoop);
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
        crate::profile::policy_steps();
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Some(Trial::terminal(
                TrialStatus::Deadline,
                0,
                0.0,
                progress(sim),
            ));
        }
        match sim.stage {
            Stage::PostBlind() => {
                return Some(Trial::terminal(
                    TrialStatus::Cleared,
                    sim.money + sim.reward,
                    clear_margin(sim),
                    sim.last_score,
                ));
            }
            Stage::End(End::Win) => {
                return Some(Trial::terminal(
                    TrialStatus::Won,
                    sim.money + sim.reward,
                    clear_margin(sim),
                    sim.last_score,
                ));
            }
            Stage::End(End::Lose) => {
                return Some(Trial::terminal(TrialStatus::Lost, 0, 0.0, progress(sim)));
            }
            Stage::Blind(_) => {
                if sim.plays == 0 {
                    return Some(Trial::terminal(TrialStatus::Lost, 0, 0.0, progress(sim)));
                }

                let hand = sim.available.cards();
                if hand.is_empty() {
                    return Some(Trial::terminal(TrialStatus::Lost, 0, 0.0, progress(sim)));
                }

                if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                    return Some(Trial::terminal(
                        TrialStatus::Deadline,
                        0,
                        0.0,
                        progress(sim),
                    ));
                }

                // Farm only while a later hand is available to clear with.
                if remaining > 0
                    && sim.plays > 1
                    && let Some(cards) =
                        best_farm_cards(sim, generator, &hand, &reserve_ids, finisher_rank)
                {
                    select_cards(sim, &cards);
                    if sim.handle_action(Action::Play()).is_err() {
                        return Some(Trial::terminal(TrialStatus::Invalid, 0, 0.0, progress(sim)));
                    }
                    remaining -= 1;
                    continue;
                }

                let Some((best, best_score)) = best_play(sim, &hand) else {
                    return Some(Trial::terminal(TrialStatus::Lost, 0, 0.0, progress(sim)));
                };

                // If the current hand cannot clear, preserve the made-hand
                // cards and discard the kickers. This models the real value of
                // using discards to save a hand (and the unused-hand bonus).
                let remaining_score = (sim.required_score() - sim.score).max(0.0);
                if best_score < remaining_score && sim.discards_remaining > 0 {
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
                            return Some(Trial::terminal(
                                TrialStatus::Invalid,
                                0,
                                0.0,
                                progress(sim),
                            ));
                        }
                        continue;
                    }
                }

                select_cards(sim, &best);
                if sim.handle_action(Action::Play()).is_err() {
                    return Some(Trial::terminal(TrialStatus::Invalid, 0, 0.0, progress(sim)));
                }
            }
            _ => {
                return Some(Trial::terminal(TrialStatus::Invalid, 0, 0.0, progress(sim)));
            }
        }
    }

    Some(Trial::terminal(TrialStatus::Horizon, 0, 0.0, progress(sim)))
}

pub(crate) fn progress(game: &Game) -> f64 {
    game.last_score.max(game.score)
}

pub(crate) fn clear_margin(game: &Game) -> f64 {
    let target = game
        .last_clear_target
        .unwrap_or_else(|| game.required_score());
    (game.last_score - target).max(0.0)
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
///
/// Subsets that produce the same made hand and scoring cards are scored once
/// when [`subset_dedupe_allowed`] holds; the first subset with the best score
/// still wins, preserving the original strict-`>` tie break.
fn best_play(game: &Game, hand: &[Card]) -> Option<(Vec<Card>, f64)> {
    let _timer = crate::profile::Timer::new(crate::profile::Metric::BestPlay);
    crate::profile::best_play_calls();
    if hand.is_empty() {
        return None;
    }
    let max_cards = hand.len().min(5).min(game.config.selected_max.max(1));
    let mut best: Option<(f64, Vec<Card>)> = None;
    let mut dedupe = subset_dedupe_allowed(game);
    let mut cache: HashMap<ScoreSignature, f64> = HashMap::new();
    let mut cards = [hand[0]; 5];

    for_each_subset(hand.len(), max_cards, |selection| {
        for (slot, &index) in selection.iter().enumerate() {
            cards[slot] = hand[index];
        }
        let played = &cards[..selection.len()];
        crate::profile::score_calls();
        let score = if dedupe {
            let Ok(made) = SelectHand::new(played.to_vec()).best_hand_with_rules(game.hand_rules())
            else {
                return;
            };
            let signature = ScoreSignature::new(&made, played.len());
            if let Some(score) = cache.get(&signature) {
                *score
            } else {
                let Some(evaluation) = game.calc_score_pure_made_only(made) else {
                    return;
                };
                // The >12-trigger exact fallback samples with thread RNG.
                // Drop the cache and score every later subset separately.
                if evaluation.triggers > 12 && !evaluation.exact {
                    dedupe = false;
                    cache.clear();
                } else {
                    cache.insert(signature, evaluation.score);
                }
                evaluation.score
            }
        } else {
            let Some(evaluation) = game.calc_score_pure_summary(played) else {
                return;
            };
            evaluation.score
        };
        if best
            .as_ref()
            .is_none_or(|(best_score, _)| score > *best_score)
        {
            best = Some((score, played.to_vec()));
        }
    });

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
mod tests;
