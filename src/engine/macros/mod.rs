//! Run-level (macro) policy and actions.
//!
//! `Macro` chooses run and blind decisions; `action` maps those decisions to
//! the simulator and the live client. It does not execute Micro itself — the
//! engine and the simulation run loop orchestrate the two layers.
//!
//! Around the policy:
//!
//! - `observation` encodes a versioned, hidden-safe macro observation,
//! - `actions` enumerates legal macro actions with stable indices,
//! - `exploration` adds deterministic epsilon-greedy sampling for RL data,
//! - `search` estimates each legal action with Monte Carlo rollouts,
//! - `data` defines the versioned JSONL transition record and logger.

mod action;
pub mod actions;
pub mod data;
pub mod exploration;
pub mod observation;
pub mod policy;
pub mod search;

pub use action::{MacroAction, consumable_target_range};
pub use actions::{
    LegalActionRecord, legal_action_index, legal_action_records, legal_macro_actions, legal_mask,
};
pub use data::{
    MicroConfigSummary, MicroOutcome, MicroSummary, SCHEMA_NAME, SCHEMA_VERSION, TransitionLogger,
    TransitionRecord,
};
pub use exploration::{Choice, Exploration};
pub use observation::{
    CurrentBlindObs, LastBlindFeedback, LastBlindObs, MacroObservation, MicroContext,
    MicroContextObs, MicroEstimate, observation_schema_name, observation_schema_version,
};
pub use policy::shop_action;
pub use search::{
    ActionSearchStats, FAST_MICRO_PROFILE, FAST_MICRO_WORLDS, GAME_WIN_ANTE, MacroSearch,
    SearchConfig, SearchConfigSummary, SearchDecision, SearchMicroSummary, SearchSummary,
    SuccessiveHalvingConfig, capped_action_indices, capped_actions, fast_micro_config,
    wilson_lower_bound,
};

use balatro_rs::{game::Game, stage::Stage};

use crate::engine::micro::BlindIntent;

/// Tunables for the run-level policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MacroConfig {
    /// Keep at least this much money before buying a Joker, unless it is free.
    pub interest_floor: usize,
}

impl Default for MacroConfig {
    fn default() -> Self {
        Self {
            interest_floor: policy::INTEREST_FLOOR,
        }
    }
}

/// Run-level controller. The blind controller will live here as it grows.
#[derive(Debug, Clone, Default)]
pub struct Macro {
    config: MacroConfig,
}

impl Macro {
    pub fn new(config: MacroConfig) -> Self {
        Self { config }
    }

    /// The next non-blind action, if the run policy owns this stage.
    ///
    /// `Blind` and `End` intentionally return `None`: the engine and the
    /// simulation loop hand blind decisions to Micro (and, later, the blind
    /// controller) and stop at End.
    pub fn run_action(&self, game: &Game) -> Option<MacroAction> {
        match game.stage {
            Stage::PreBlind() => Some(MacroAction::SelectBlind(game.next_blind())),
            Stage::PostBlind() => Some(MacroAction::CashOut),
            Stage::Shop() => Some(self.shop_action(game).unwrap_or(MacroAction::LeaveShop)),
            Stage::PackOpen() => Some(policy::pack_action(game).unwrap_or(MacroAction::SkipPack)),
            Stage::Blind(_) | Stage::TarotHand(_) | Stage::SpectralHand(_) | Stage::End(_) => None,
        }
    }

    /// One shop purchase decision, or `None` to leave the shop.
    pub fn shop_action(&self, game: &Game) -> Option<MacroAction> {
        policy::shop_action_with_floor(game, self.config.interest_floor)
    }

    /// An in-hand Tarot/Spectral Macro wants to use before Micro takes a blind
    /// step.
    ///
    /// `None` keeps the existing Micro intent/decide path. The returned action
    /// uses neither a hand nor a discard, so the blind still needs a later
    /// Micro decision unless the effect ends it.
    pub fn blind_consumable(&self, game: &Game) -> Option<MacroAction> {
        if !matches!(game.stage, Stage::Blind(_)) {
            return None;
        }
        policy::blind_consumable_action(game)
    }

    /// The blind intent Macro wants Micro to plan for, if any.
    ///
    /// `None` means "use the existing Micro planner unchanged". Only the
    /// first-hand DNA and first-discard Trading Card setup rules are wired so
    /// far; clear/farm/dig selection is deliberately left to future work.
    pub fn blind_intent(&self, game: &Game) -> Option<BlindIntent> {
        if !matches!(game.stage, Stage::Blind(_)) {
            return None;
        }
        let has_joker = |id: &str| game.jokers.iter().any(|joker| joker.id() == id);
        let hand_non_empty = !game.available.cards().is_empty();

        // DNA only pays on the first hand, and it must be a play.
        if has_joker("j_dna")
            && game.hands_played_this_round == 0
            && game.plays > 0
            && hand_non_empty
        {
            return Some(BlindIntent::Setup {
                play_count: 1,
                discard_count: 0,
            });
        }

        // Trading Card only pays on the first discard. After the first hand
        // has been consumed the DNA branch no longer applies, so the opening
        // discard can still use this setup.
        if has_joker("j_trading")
            && game.discards_remaining == game.discards_per_round()
            && game.discards_remaining > 0
            && hand_non_empty
        {
            return Some(BlindIntent::Setup {
                play_count: 0,
                discard_count: 1,
            });
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use balatro_rs::{
        available::Available,
        card::{Card, Suit, Value},
        config::Config as GameConfig,
        consumable::Consumable,
        deck::Deck,
        joker::{Dna, Jokers, TradingCard},
        spectral::Spectral,
        stage::Blind,
        tarot::Tarot,
    };

    use super::*;

    fn blind_game(jokers: Vec<Jokers>, stage: Stage) -> Game {
        let mut game = Game::new(GameConfig::new());
        game.stage = stage;
        game.blind = Some(Blind::Small);
        game.available = Available::from_cards(vec![
            (Card::new(Value::Ace, Suit::Heart), false),
            (Card::new(Value::King, Suit::Club), false),
        ]);
        game.deck = Deck::new();
        game.jokers = jokers;
        game
    }

    fn dna() -> Jokers {
        Jokers::Dna(Dna::default())
    }

    fn trading_card() -> Jokers {
        Jokers::TradingCard(TradingCard::default())
    }

    #[test]
    fn dna_on_the_first_hand_requests_a_one_card_play() {
        let game = blind_game(vec![dna()], Stage::Blind(Blind::Small));
        assert_eq!(game.hands_played_this_round, 0);
        assert_eq!(
            Macro::default().blind_intent(&game),
            Some(BlindIntent::Setup {
                play_count: 1,
                discard_count: 0,
            })
        );
    }

    #[test]
    fn dna_after_the_first_hand_requests_no_intent() {
        let mut game = blind_game(vec![dna()], Stage::Blind(Blind::Small));
        game.hands_played_this_round = 1;
        assert_eq!(Macro::default().blind_intent(&game), None);
    }

    #[test]
    fn trading_card_on_the_first_discard_requests_a_one_card_discard() {
        let game = blind_game(vec![trading_card()], Stage::Blind(Blind::Small));
        assert_eq!(
            game.discards_remaining,
            game.discards_per_round(),
            "a fresh blind starts with its full discard allowance"
        );
        assert_eq!(
            Macro::default().blind_intent(&game),
            Some(BlindIntent::Setup {
                play_count: 0,
                discard_count: 1,
            })
        );
    }

    #[test]
    fn trading_card_after_the_first_discard_requests_no_intent() {
        let mut game = blind_game(vec![trading_card()], Stage::Blind(Blind::Small));
        game.discards_remaining -= 1;
        assert_eq!(Macro::default().blind_intent(&game), None);
    }

    #[test]
    fn dna_wins_over_trading_card_on_the_first_hand() {
        let game = blind_game(vec![dna(), trading_card()], Stage::Blind(Blind::Small));
        assert_eq!(
            Macro::default().blind_intent(&game),
            Some(BlindIntent::Setup {
                play_count: 1,
                discard_count: 0,
            }),
            "the first hand is DNA's window; Trading Card can act on the first discard after it"
        );
    }

    #[test]
    fn non_blind_stages_and_unrelated_jokers_request_no_intent() {
        let shop = blind_game(vec![dna(), trading_card()], Stage::Shop());
        assert_eq!(Macro::default().blind_intent(&shop), None);

        let unrelated = blind_game(Vec::new(), Stage::Blind(Blind::Small));
        assert_eq!(Macro::default().blind_intent(&unrelated), None);
    }

    #[test]
    fn blind_consumable_picks_a_target_tarot_with_legal_targets() {
        let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
        game.consumables = vec![Consumable::Tarot(Tarot::Star)];

        let action = Macro::default()
            .blind_consumable(&game)
            .expect("The Star is useful");
        let MacroAction::UseConsumable { index, targets } = action else {
            panic!("expected a consumable use");
        };
        assert_eq!(index, 0);
        assert!(!targets.is_empty() && targets.len() <= 3);
        assert!(
            targets
                .iter()
                .all(|target| *target < game.available.cards().len())
        );
    }

    #[test]
    fn blind_consumable_skips_a_dead_fool() {
        let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
        game.consumables = vec![Consumable::Tarot(Tarot::Fool)];
        assert_eq!(Macro::default().blind_consumable(&game), None);

        // With a copy target the Fool is a real effect again.
        game.last_consumable_used = Some(Consumable::Tarot(Tarot::Hermit));
        assert_eq!(
            Macro::default().blind_consumable(&game),
            Some(MacroAction::UseConsumable {
                index: 0,
                targets: Vec::new(),
            })
        );
    }

    #[test]
    fn blind_consumable_prefers_death_over_weaker_target_tarots() {
        let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
        game.consumables = vec![
            Consumable::Tarot(Tarot::Star),
            Consumable::Tarot(Tarot::Death),
            Consumable::Tarot(Tarot::HangedMan),
        ];

        let action = Macro::default()
            .blind_consumable(&game)
            .expect("Death is the strongest available effect");
        let MacroAction::UseConsumable { index, targets } = action else {
            panic!("expected a consumable use");
        };
        assert_eq!(index, 1, "Death outranks The Star and The Hanged Man");
        assert_eq!(targets.len(), 2);
        assert_ne!(targets[0], targets[1]);
    }

    #[test]
    fn blind_consumable_picks_hanged_man_when_it_is_the_best() {
        let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
        game.consumables = vec![Consumable::Tarot(Tarot::HangedMan)];

        let action = Macro::default()
            .blind_consumable(&game)
            .expect("The Hanged Man is useful");
        let MacroAction::UseConsumable { index, targets } = action else {
            panic!("expected a consumable use");
        };
        assert_eq!(index, 0);
        assert_eq!(targets.len(), 1);
    }

    #[test]
    fn blind_consumable_picks_a_target_spectral() {
        let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
        game.consumables = vec![Consumable::Spectral(Spectral::Talisman)];

        let action = Macro::default()
            .blind_consumable(&game)
            .expect("Talisman is useful");
        let MacroAction::UseConsumable { index, targets } = action else {
            panic!("expected a consumable use");
        };
        assert_eq!(index, 0);
        assert_eq!(targets.len(), 1);
    }

    #[test]
    fn blind_consumable_is_none_outside_a_blind_or_with_no_consumables() {
        let mut game = blind_game(Vec::new(), Stage::Blind(Blind::Small));
        assert_eq!(Macro::default().blind_consumable(&game), None);

        game.consumables = vec![Consumable::Tarot(Tarot::Star)];
        game.stage = Stage::Shop();
        assert_eq!(Macro::default().blind_consumable(&game), None);
    }
}
