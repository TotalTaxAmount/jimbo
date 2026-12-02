//! Shared card-value heuristics.

use balatro_rs::card::{Card, Edition};

/// A rough "how much would I lose if this card disappeared" value.
///
/// Rank chips plus enhancement, seal, and edition value. Deliberately generic:
/// callers layer their own target-specific preferences on top.
pub fn card_keep_value(card: &Card) -> i32 {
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
