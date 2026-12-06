//! Public threat constraints of the active or next blind.
//!
//! Teacher 5's analytical layer needs the public limits a blind will impose:
//! how many hands and discards are actually available, the effective hand
//! size, and whether a boss effect makes the lineup or its order unreliable.
//! This module reports those facts only. It does not rank actions, skip
//! blinds, sample the simulator, or read hidden information.
//!
//! Inside `Stage::Blind`, the snapshot describes the active blind and uses its
//! remaining counters, because those are the resources a blind-time decision
//! can still spend. Everywhere else it describes the next blind, including the
//! pending boss already known from `current_boss`.
//!
//! Pending-boss limits mirror the engine's round-start handling for The Needle
//! (one hand), The Water (no discards) and The Manacle (-1 hand size). The
//! pending boss is reported as absent when a non-debuffed Chicot is held.
//! Luchador, a sale-based disable, and other in-blind ways of turning a boss
//! off are deliberately not modeled while the boss is only pending: they are
//! not observable before the round begins.
//!
//! Caveats:
//!
//! - `Stage::TarotHand`/`SpectralHand` are treated like every other non-blind
//!   stage and report the next blind. They can occur either inside a blind or
//!   in the shop, so this module cannot tell which round they belong to.
//! - The pending hand size uses `Game::hand_size()`, which omits the one-round
//!   Juggle bonus (`next_round_hand_size_bonus`) while no blind is active.
//! - A pending Crimson Heart has not chosen its debuffed Joker yet, so
//!   `debuffed_jokers` stays zero until the round starts; `crimson_heart`
//!   still flags the risk.
//! - Verdant Leaf's required Joker sale is reported. The run loop handles it
//!   through `Macro::blind_action`, but the threat snapshot remains a fact
//!   about the boss rather than a claim that the sale already happened.
#![allow(dead_code)]

use balatro_rs::{
    game::Game,
    joker::Jokers,
    stage::{Blind, Stage},
};
use balatro_types::BossBlind;

/// Public constraints of the active blind, or of the next blind when no blind
/// is being played.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ThreatState {
    /// The active blind when in a blind, otherwise the next blind.
    pub(crate) blind: Blind,
    /// The Boss Blind whose effect applies to `blind`, if any. Must be None
    /// when the effect is disabled (e.g. Chicot held) or not a Boss blind.
    pub(crate) boss: Option<BossBlind>,
    /// Effective hands available for capacity planning.
    pub(crate) hands: f64,
    /// Effective discards available.
    pub(crate) discards: f64,
    /// Effective hand size.
    pub(crate) hand_size: usize,
    /// True for active or pending Crimson Heart.
    pub(crate) crimson_heart: bool,
    /// Number of currently debuffed Jokers (active Crimson Heart).
    pub(crate) debuffed_jokers: usize,
    /// True for active or pending Amber Acorn.
    pub(crate) order_unreliable: bool,
    /// True for active or pending Verdant Leaf. Macro's blind action sells a
    /// non-eternal Joker to disable the boss when this is active.
    pub(crate) requires_blind_sale: bool,
}

/// Snapshot the public threat constraints of the current decision point.
pub(crate) fn threat_state(game: &Game) -> ThreatState {
    if let Stage::Blind(active) = game.stage {
        let boss = game.active_boss();
        return ThreatState {
            blind: active,
            boss,
            hands: resource(game.plays as f64),
            discards: resource(game.discards() as f64),
            hand_size: game.hand_size(),
            crimson_heart: boss == Some(BossBlind::CrimsonHeart),
            debuffed_jokers: game
                .jokers
                .iter()
                .filter(|joker| game.is_joker_debuffed(joker.instance_id()))
                .count(),
            order_unreliable: boss == Some(BossBlind::AmberAcorn),
            requires_blind_sale: boss == Some(BossBlind::VerdantLeaf),
        };
    }

    let blind = game.next_blind();
    let boss = pending_boss(game, blind);
    ThreatState {
        blind,
        boss,
        hands: resource(pending_hands(game, boss)),
        discards: resource(pending_discards(game, boss)),
        hand_size: pending_hand_size(game, boss),
        crimson_heart: boss == Some(BossBlind::CrimsonHeart),
        // Crimson Heart has not picked a Joker before the round starts.
        debuffed_jokers: 0,
        order_unreliable: boss == Some(BossBlind::AmberAcorn),
        requires_blind_sale: boss == Some(BossBlind::VerdantLeaf),
    }
}

/// Known boss following the next Big Blind. Used only for shop reserves;
/// earlier shops and active blinds keep the original immediate-threat path.
pub(crate) fn upcoming_boss_threat(game: &Game) -> Option<ThreatState> {
    if !matches!(game.stage, Stage::Shop()) || game.next_blind() != Blind::Big {
        return None;
    }
    let boss = pending_boss(game, Blind::Boss);
    Some(ThreatState {
        blind: Blind::Boss,
        boss,
        hands: resource(pending_hands(game, boss)),
        discards: resource(pending_discards(game, boss)),
        hand_size: pending_hand_size(game, boss),
        crimson_heart: boss == Some(BossBlind::CrimsonHeart),
        debuffed_jokers: 0,
        order_unreliable: boss == Some(BossBlind::AmberAcorn),
        requires_blind_sale: boss == Some(BossBlind::VerdantLeaf),
    })
}

/// The pending boss that will apply to `blind`, if it is a Boss blind and its
/// effect is not disabled before the round starts.
fn pending_boss(game: &Game, blind: Blind) -> Option<BossBlind> {
    if blind != Blind::Boss || chicot_disables(game) {
        return None;
    }
    game.current_boss
}

/// A held Chicot disables every Boss Blind. The pending boss is outside the
/// active round, so no Joker is debuffed and any Chicot in the lineup counts;
/// the `is_joker_debuffed` check keeps this identical to the engine's
/// "non-debuffed Chicot" rule.
fn chicot_disables(game: &Game) -> bool {
    game.jokers.iter().any(|joker| {
        matches!(joker, Jokers::Chicot(_)) && !game.is_joker_debuffed(joker.instance_id())
    })
}

fn pending_hands(game: &Game, boss: Option<BossBlind>) -> f64 {
    match boss {
        Some(BossBlind::Needle) => 1.0,
        _ => game.plays_per_round() as f64,
    }
}

fn pending_discards(game: &Game, boss: Option<BossBlind>) -> f64 {
    match boss {
        Some(BossBlind::Water) => 0.0,
        _ => game.discards_per_round() as f64,
    }
}

fn pending_hand_size(game: &Game, boss: Option<BossBlind>) -> usize {
    let hand_size = game.hand_size();
    match boss {
        Some(BossBlind::Manacle) => hand_size.saturating_sub(1),
        _ => hand_size,
    }
}

/// Keep reported resources finite and non-negative even if a caller supplies
/// a degenerate projection.
fn resource(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}
