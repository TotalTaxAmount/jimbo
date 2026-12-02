//! Small helpers shared by the macro policy and legal-action enumeration.

use balatro_rs::game::Game;

/// Whether `Game::buy_playing_card` can add another card without rejecting the
/// purchase for `NoAvailableSlot`.
pub(crate) fn deck_has_room(game: &Game) -> bool {
    game.deck.cards().len() + game.available.cards().len() + game.discarded.len()
        < game.config.deck_max
}
