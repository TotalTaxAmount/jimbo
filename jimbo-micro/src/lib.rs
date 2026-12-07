//! Micro blind planner.
//!
//! [`Micro`] is the public decision entry point. The implementation is split
//! into private modules: candidate enumeration (`candidates`), card and Joker
//! ordering (`order`), belief-scoring worlds (`worlds`), simulation and trial
//! rollouts (`rollout`), the decision search (`search`, which contains trial
//! statistics in `evaluate` and root actions in `roots`), economy planning
//! (`economy`), plan construction (`plan`), and plan application (`apply`).
//! The hidden-hand belief model is the public `belief` module.

mod apply;
mod candidates;
mod economy;
mod order;
mod plan;
pub mod profile;
mod rollout;
mod search;
mod worlds;

pub use apply::{AppliedMicroPlan, MicroPlanError, apply_micro_plan};

pub mod belief;

pub use jimbo_types::{BlindIntent, CardBias};

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use balatro_rs::game::{Game, ScoreEvaluation};
use log::{debug, info};

use jimbo_types::MicroConfig;

use belief::BeliefHand;
use candidates::{Candidate, CandidateGenerator, compare_scores, sorted_key};
#[cfg(test)]
use economy::play_rank;
use order::{JointChoice, OrderGoal, log_joint, reordered_game};
use search::evaluate::{Stats, choose, log_top_lines};
use search::roots::{RootKind, mouth_fallback_discard, roots_placeholder};
use worlds::{ScoringWorlds, aggregate_order_evaluation, hand_has_hidden, joker_order_is_hidden};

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
        #[cfg(feature = "profile")]
        let _profile_decision = profile::DecisionTimer::start();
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
                Some(
                    BlindIntent::Clear
                    | BlindIntent::Setup { .. }
                    | BlindIntent::Dig { .. }
                    | BlindIntent::Conserve { .. }
                    | BlindIntent::Bias { .. },
                ) => (false, None),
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
            intent,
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
}

/// Distinguishes world shuffles from scoring RNG derived from the same seed.
const WORLD_DOMAIN: u64 = 0x5DEE_CE66_D1CE_4E5B;

/// Distinguishes sampled Joker permutations from deck/hand world shuffles.
const JOKER_WORLD_DOMAIN: u64 = 0xA3B1_95F0_2C7E_11D9;

/// How many candidate roots the debug breakdown prints per decision.
const TOP_LINE_LOG_LIMIT: usize = 8;

#[cfg(test)]
mod test_support;
