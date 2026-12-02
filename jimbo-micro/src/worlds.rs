//! Belief-scoring worlds and the deterministic sampling helpers shared by
//! scoring and rollout pairing.

use balatro_rs::{
    available::Available as EngineAvailable,
    card::Card,
    game::{Game, ScoreEvaluation},
    hand::SelectHand,
    joker::Jokers,
    rank::HandRank,
};
use balatro_types::BossBlind;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use super::belief::BeliefHand;
use super::order::reordered_game;
use super::rollout::World;
use super::{JOKER_WORLD_DOMAIN, Micro, WORLD_DOMAIN};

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
pub(crate) struct ScoringWorlds {
    pub(crate) games: Vec<Game>,
    /// Whether the worlds vary the hidden hand.
    pub(crate) hand_world: bool,
    /// Whether the worlds vary the Joker permutation (Amber Acorn).
    pub(crate) joker_world: bool,
}

impl ScoringWorlds {
    /// Sample up to `k` worlds from a belief and turn each into a game clone.
    ///
    /// Returns `None` when the belief does not describe this hand (ids or
    /// positions differ) or when sampling yields no world. Callers must fall
    /// back to the masked placeholder path in that case.
    pub(crate) fn from_belief(
        game: &Game,
        belief: &BeliefHand,
        k: usize,
        seed: u64,
    ) -> Option<Self> {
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
    pub(crate) fn from_jokers(game: &Game, k: usize, seed: u64) -> Option<Self> {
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
    pub(crate) fn with_joker_permutations(mut self, game: &Game, k: usize, seed: u64) -> Self {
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
    pub(crate) fn from_hands(game: &Game, hands: Vec<Vec<Card>>) -> Self {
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
    pub(crate) fn from_joker_orders(game: &Game, orders: Vec<Vec<usize>>) -> Self {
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

    pub(crate) fn representative(&self) -> &Game {
        &self.games[0]
    }

    /// Score one play subset in every world and aggregate the result.
    ///
    /// Worlds where the selection cannot make a hand, or where the active boss
    /// debuffs the made rank, are skipped. An empty set of scored worlds means
    /// the play is not scorable under this belief. `rank` is taken from the
    /// first world that scored, so setup-rank candidates remain stable.
    pub(crate) fn aggregate_play(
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
pub(crate) fn aggregate_evaluations(evaluations: Vec<ScoreEvaluation>) -> Option<ScoreEvaluation> {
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
pub(crate) fn aggregate_order_evaluation(
    worlds: Option<&ScoringWorlds>,
    indices: &[usize],
    order: Option<&[usize]>,
) -> Option<ScoreEvaluation> {
    worlds
        .and_then(|worlds| worlds.aggregate_play(indices, order, true))
        .map(|(evaluation, _)| evaluation)
}

/// Whether any card in the current hand is hidden from the player.
///
/// Hidden draw/discard cards do not affect planning; only hand slots do.
pub(crate) fn hand_has_hidden(game: &Game) -> bool {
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
pub(crate) fn joker_order_is_hidden(game: &Game) -> bool {
    game.has_hidden_jokers() || game.active_boss() == Some(BossBlind::AmberAcorn)
}

/// Stable per-state seed, so a decision is reproducible and different states
/// do not reuse the same shuffle pattern.
pub(crate) fn state_seed(game: &Game) -> u64 {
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

pub(crate) fn splitmix64(mut value: u64) -> u64 {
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
pub(crate) fn sample_joker_orders(count: usize, k: usize, seed: u64) -> Vec<Vec<usize>> {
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
pub(crate) fn joker_world_game(game: &Game, order: &[usize]) -> Game {
    let mut world = game.clone();
    world.jokers = order
        .iter()
        .map(|index| game.jokers[*index].clone())
        .collect();
    world.register_jokers();
    world
}

impl Micro {
    pub(crate) fn world_base_seed(&self, game: &Game) -> u64 {
        self.world_seed.unwrap_or_else(|| state_seed(game))
    }

    /// Build the bench/matrix belief from the true hand.
    ///
    /// The live engine passes observed sort patterns through
    /// [`Self::decide_with_belief`] instead; this helper is the only place the
    /// planner derives hidden sort patterns from the true hidden identities.
    /// It is therefore simulation-only, never a live no-peek path.
    pub(crate) fn simulation_belief(&self, game: &Game) -> BeliefHand {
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
    pub(crate) fn rollout_worlds(
        &self,
        game: &Game,
        scoring: Option<&ScoringWorlds>,
    ) -> Vec<World> {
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
}
