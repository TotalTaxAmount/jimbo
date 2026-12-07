//! Macro-selected blind intent for the Micro planner.
//!
//! A [`BlindIntent`] tells Micro *what kind of blind plan* the macro policy
//! wants. It deliberately names no Jokers or Tarots: Micro stays a general
//! optimiser and the macro maps game-specific setup effects (DNA, Trading
//! Card, and later target-specific card search) onto these shapes.
//!
//! Intent is advisory. Micro must always return a plan that
//! `apply_micro_plan` accepts; when an intent cannot be satisfied (for
//! example `Setup` asks for a card count the hand cannot produce, or `Dig`
//! has no discards left) the planner falls back to [`BlindIntent::Clear`]
//! rather than emitting an invalid plan.

use serde::{Deserialize, Serialize};

/// Generic card-property bias a macro hint can ask Micro to prefer.
///
/// The bias is advisory: Micro uses it to order discard candidates and never
/// hardcodes a Joker name. Macro chooses a generic bias from the current build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CardBias {
    /// Keep face cards (Jack/Queen/King).
    Face,
    /// Keep the suit most represented in the current hand.
    MajoritySuit,
    /// Keep ranks with neighbours within two steps, for straight builds.
    ConnectedRanks,
    /// Keep ranks that already have duplicates, for pair/trips/full-house builds.
    Pairs,
    /// Keep enhanced, sealed, or editioned cards.
    Enhanced,
    /// Keep high-chip cards.
    HighRank,
}

/// What the current blind decision should optimise for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum BlindIntent {
    /// Clear the blind as safely as possible: maximise `p_clear`, then cash.
    /// Never farm.
    #[default]
    Clear,
    /// Delay clearing to farm economy while keeping at least `risk_floor`
    /// probability of still clearing. The floor is clamped to `[0, 1]`.
    Farm {
        /// Minimum acceptable probability of clearing the blind.
        risk_floor: f64,
    },
    /// Produce a legal plan with exactly this play or discard shape. Macro
    /// uses this for Jokers/Tarots that only pay for a specific action (for
    /// example one played card or one discarded card).
    ///
    /// Exactly one of `play_count` / `discard_count` may be positive. When
    /// both are zero or both are positive the intent is ambiguous and Micro
    /// falls back to [`BlindIntent::Clear`].
    Setup {
        /// Number of cards the setup play must contain. `0` means unused.
        play_count: usize,
        /// Number of cards the setup discard must contain. `0` means unused.
        discard_count: usize,
    },
    /// Thin low-value cards while keeping the clear probability at or above
    /// `risk_floor`.
    ///
    /// This is a first approximation: it uses a generic keep-value heuristic
    /// (rank chips plus enhancement/seal/edition) and does not yet search for
    /// specific target cards (face cards for Faceless, exact ranks for Mail-In
    /// Rebate, and so on). The interface is expected to grow that search
    /// later; Micro must not hardcode Joker-specific targets.
    Dig {
        /// Minimum acceptable probability of clearing the blind.
        risk_floor: f64,
        /// Maximum cards to discard per discard action.
        max_discards: usize,
        /// Maximum number of remaining hands that may be spent digging. Micro
        /// keeps at least one hand to clear with.
        max_hands: usize,
    },
    /// Prefer playing over discarding unless a discard is clearly necessary.
    Conserve {
        /// Minimum acceptable probability of clearing the blind.
        risk_floor: f64,
    },
    /// Bias discard/keep ordering toward a generic card property.
    Bias {
        /// Card property to keep.
        bias: CardBias,
        /// Minimum acceptable probability of clearing the blind.
        risk_floor: f64,
    },
}

impl BlindIntent {
    /// Clamp a probability from an intent into `[0, 1]`. `NaN` maps to `0.0`
    /// so a malformed intent cannot make every rollout comparison false.
    pub fn clamp_probability(value: f64) -> f64 {
        if value.is_nan() {
            0.0
        } else {
            value.clamp(0.0, 1.0)
        }
    }
}
