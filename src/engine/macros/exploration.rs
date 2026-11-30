//! Epsilon-greedy exploration for simulated data collection.
//!
//! The hand-coded [`Macro`](super::Macro) policy only buys Jokers, packs, and
//! planets. It never sells, rerolls, uses non-planet consumables, or picks most
//! pack contents (including target-bearing pack cards), so a pure-policy
//! campaign leaves those transitions unrepresented in the RL data. With
//! probability `epsilon` the run loop instead samples uniformly from
//! [`legal_macro_actions`], which is exactly the set of transitions the
//! simulator accepts.
//!
//! Exploration is deterministic. The RNG is re-derived from the run seed, the
//! run id, and the decision step, so the same campaign seed reproduces the same
//! action sequence regardless of how the process is scheduled.
//!
//! Blind stages are never explored: Micro owns those decisions, and
//! `legal_macro_actions` is empty there anyway.

use balatro_rs::{game::Game, stage::Stage};
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::IndexedRandom};

use super::{MacroAction, actions::legal_macro_actions};

/// Exploration settings for one simulated run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Exploration {
    /// Probability of sampling a uniformly random legal macro action.
    pub epsilon: f64,
    /// Run seed, combined with `run_id` and the step for the per-step RNG.
    pub seed: u64,
    /// Stable run id within a campaign (for example `"{campaign}-{index}"`).
    pub run_id: String,
}

/// One exploration decision: the selected action and whether the sampler
/// produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub action: Option<MacroAction>,
    /// True only when the action came from the uniform sampler. A sampled
    /// action that happens to equal the policy's action is still exploratory.
    pub exploratory: bool,
}

impl Choice {
    fn policy(action: Option<MacroAction>) -> Self {
        Self {
            action,
            exploratory: false,
        }
    }
}

impl Exploration {
    /// Build exploration settings. `epsilon` is clamped to `[0, 1]` when used.
    pub fn new(epsilon: f64, seed: u64, run_id: impl Into<String>) -> Self {
        Self {
            epsilon,
            seed,
            run_id: run_id.into(),
        }
    }

    /// No exploration; the policy's action is always used.
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Whether this run may sample random actions.
    pub fn is_active(&self) -> bool {
        self.epsilon > 0.0
    }

    /// RNG for the decision at `step`.
    pub fn rng_for_step(&self, step: usize) -> StdRng {
        exploration_rng(self.seed, &self.run_id, step)
    }

    /// Pick the action for one non-blind decision at `step`.
    ///
    /// When exploration is disabled, on a blind stage, or when the current
    /// stage has no legal macro actions, this returns `policy_action`
    /// unchanged. Otherwise it samples a legal action with probability
    /// `epsilon` and falls back to the policy.
    pub fn choose(
        &self,
        game: &Game,
        policy_action: Option<MacroAction>,
        step: usize,
    ) -> Option<MacroAction> {
        self.choose_labeled(game, policy_action, step).action
    }

    /// [`Self::choose`] plus the provenance of the returned action.
    pub fn choose_labeled(
        &self,
        game: &Game,
        policy_action: Option<MacroAction>,
        step: usize,
    ) -> Choice {
        if !self.is_active() || matches!(game.stage, Stage::Blind(_)) {
            return Choice::policy(policy_action);
        }
        let mut rng = self.rng_for_step(step);
        choose_action_labeled(game, policy_action, self.epsilon, &mut rng)
    }
}

/// Choose a uniformly random legal action with probability `epsilon`.
///
/// `rng` is consumed even when the policy wins the coin flip, so a caller that
/// derives the RNG per step stays reproducible. Samples never come from outside
/// [`legal_macro_actions`]; if that list is empty the policy action wins.
pub fn choose_action(
    game: &Game,
    policy_action: Option<MacroAction>,
    epsilon: f64,
    rng: &mut StdRng,
) -> Option<MacroAction> {
    choose_action_labeled(game, policy_action, epsilon, rng).action
}

/// [`choose_action`] plus whether the action came from the sampler.
pub fn choose_action_labeled(
    game: &Game,
    policy_action: Option<MacroAction>,
    epsilon: f64,
    rng: &mut StdRng,
) -> Choice {
    let epsilon = epsilon.clamp(0.0, 1.0);
    if epsilon <= 0.0 {
        return Choice::policy(policy_action);
    }
    let legal = legal_macro_actions(game);
    if legal.is_empty() || !rng.random_bool(epsilon) {
        return Choice::policy(policy_action);
    }
    match legal.choose(rng).cloned() {
        Some(action) => Choice {
            action: Some(action),
            exploratory: true,
        },
        None => Choice::policy(policy_action),
    }
}

/// Seed for one decision, derived from the run seed, run id, and step.
pub fn exploration_seed(seed: u64, run_id: &str, step: usize) -> u64 {
    let run = fnv1a(run_id.as_bytes());
    splitmix64(seed ^ run.rotate_left(17) ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Deterministic RNG for one decision.
pub fn exploration_rng(seed: u64, run_id: &str, step: usize) -> StdRng {
    StdRng::seed_from_u64(exploration_seed(seed, run_id, step))
}

/// FNV-1a over the run id. Stable across Rust versions and platforms.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// SplitMix64 finalizer.
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use balatro_rs::{
        available::Available,
        card::{Card, Suit, Value},
        config::Config,
        consumable::Consumable,
        deck::Deck,
        joker::{Jokers, TheJoker},
        pack::{OpenPackState, PackContent},
        planet::Planets,
        shop::ShopOffer,
        stage::{Blind, Stage},
        tarot::Tarot,
    };

    use super::*;

    fn shop_game() -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Shop();
        game.money = 100;
        game.reroll_cost = 5;
        game.shop.jokers.push(ShopOffer::with_cost(
            Jokers::TheJoker(TheJoker::default()),
            4,
            false,
        ));
        game.shop.consumables.push(ShopOffer::with_cost(
            Consumable::Planet(Planets::Mercury),
            3,
            false,
        ));
        game.jokers.push(Jokers::TheJoker(TheJoker::default()));
        game.consumables.push(Consumable::Planet(Planets::Mars));
        game
    }

    fn open_pack_game() -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::PackOpen();
        game.deck = Deck::new();
        game.available = Available::from_cards(
            [
                Card::new(Value::Ace, Suit::Spade),
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::Queen, Suit::Club),
            ]
            .into_iter()
            .map(|card| (card, false))
            .collect(),
        );
        game.open_pack = Some(OpenPackState {
            contents: vec![
                PackContent::Tarot(Tarot::Star),
                PackContent::Joker(Jokers::TheJoker(TheJoker::default())),
            ],
            picks_remaining: 1,
            description: "test pack".to_string(),
        });
        game
    }

    fn blind_game() -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game
    }

    #[test]
    fn epsilon_one_only_samples_legal_actions_and_covers_exploration_paths() {
        let game = shop_game();
        let legal = legal_macro_actions(&game);
        assert!(legal.len() > 4);
        let mut saw_sell_joker = false;
        let mut saw_sell_consumable = false;
        let mut saw_use_consumable = false;
        let mut saw_reroll = false;

        for step in 0..512 {
            let mut rng = exploration_rng(0xABBA, "shop-run", step);
            let action =
                choose_action(&game, Some(MacroAction::LeaveShop), 1.0, &mut rng).expect("legal");
            assert!(
                legal.contains(&action),
                "sampled an action outside the legal list: {action:?}"
            );
            match action {
                MacroAction::SellJoker(_) => saw_sell_joker = true,
                MacroAction::SellConsumable(_) => saw_sell_consumable = true,
                MacroAction::UseConsumable { .. } => saw_use_consumable = true,
                MacroAction::Reroll => saw_reroll = true,
                _ => {}
            }
        }

        assert!(saw_sell_joker, "exploration never sold a Joker");
        assert!(saw_sell_consumable, "exploration never sold a consumable");
        assert!(saw_use_consumable, "exploration never used a consumable");
        assert!(saw_reroll, "exploration never rerolled");

        let game = open_pack_game();
        let legal = legal_macro_actions(&game);
        let mut saw_target_pick = false;
        let mut saw_plain_pick = false;
        for step in 0..512 {
            let mut rng = exploration_rng(0xABBA, "pack-run", step);
            let action =
                choose_action(&game, Some(MacroAction::SkipPack), 1.0, &mut rng).expect("legal");
            assert!(
                legal.contains(&action),
                "sampled an action outside the legal list: {action:?}"
            );
            if let MacroAction::PickPackCard { targets, .. } = &action {
                if targets.is_empty() {
                    saw_plain_pick = true;
                } else {
                    saw_target_pick = true;
                }
            }
        }
        assert!(saw_target_pick, "exploration never picked a target card");
        assert!(saw_plain_pick, "exploration never picked a plain card");
    }

    #[test]
    fn same_seed_and_run_id_reproduce_the_action_sequence() {
        let game = shop_game();
        let sequence = |run_id: &str| -> Vec<MacroAction> {
            (0..64)
                .map(|step| {
                    let mut rng = exploration_rng(0x5EED, run_id, step);
                    choose_action(&game, Some(MacroAction::LeaveShop), 0.7, &mut rng)
                        .expect("legal")
                })
                .collect()
        };

        assert_eq!(sequence("campaign-0"), sequence("campaign-0"));
        assert_ne!(sequence("campaign-0"), sequence("campaign-1"));
    }

    #[test]
    fn labeled_choice_reports_sampler_provenance() {
        let game = shop_game();
        let policy = Some(MacroAction::LeaveShop);

        let mut rng = exploration_rng(0xABBA, "labeled-run", 0);
        let sampled = choose_action_labeled(&game, policy.clone(), 1.0, &mut rng);
        assert!(sampled.action.is_some());
        assert!(sampled.exploratory);

        let mut rng = exploration_rng(0xABBA, "labeled-run", 0);
        let policy_choice = choose_action_labeled(&game, policy.clone(), 0.0, &mut rng);
        assert_eq!(policy_choice.action, policy);
        assert!(!policy_choice.exploratory);

        let blind = blind_game();
        let choice = Exploration::new(1.0, 7, "blind-run").choose_labeled(
            &blind,
            Some(MacroAction::SelectBlind(Blind::Small)),
            0,
        );
        assert_eq!(choice.action, Some(MacroAction::SelectBlind(Blind::Small)));
        assert!(!choice.exploratory);
    }

    #[test]
    fn disabled_exploration_returns_the_policy_action() {
        let game = shop_game();
        let exploration = Exploration::disabled();
        assert!(!exploration.is_active());
        assert_eq!(
            exploration.choose(&game, Some(MacroAction::BuyJoker(0)), 3),
            Some(MacroAction::BuyJoker(0))
        );

        let mut rng = exploration_rng(1, "run", 0);
        assert_eq!(
            choose_action(&game, Some(MacroAction::BuyJoker(0)), 0.0, &mut rng),
            Some(MacroAction::BuyJoker(0))
        );
    }

    #[test]
    fn blind_stages_are_never_explored() {
        let game = blind_game();
        let exploration = Exploration::new(1.0, 7, "blind-run");
        assert_eq!(exploration.choose(&game, None, 0), None);
        assert_eq!(
            exploration.choose(&game, Some(MacroAction::SelectBlind(Blind::Small)), 0),
            Some(MacroAction::SelectBlind(Blind::Small))
        );
    }
}
