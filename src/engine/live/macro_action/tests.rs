use balatro_rs::{
    config::Config,
    consumable::Consumable,
    game::Game,
    joker::{Jokers, TheJoker},
    shop::ShopOffer,
    stage::{Blind, Stage},
    tarot::Tarot,
};

use super::*;

#[test]
fn live_shop_indices_require_an_imported_offer() {
    let simulated = vec![ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Hermit),
        3,
        false,
    )];
    let error = live_shop_index(&simulated, 0, "consumable")
        .expect_err("simulated offer has no client index");
    assert!(error.to_string().contains("no client index"));

    let imported =
        vec![ShopOffer::with_cost(Consumable::Tarot(Tarot::Hermit), 3, false).at_client_index(4)];
    assert_eq!(live_shop_index(&imported, 0, "consumable").unwrap(), 4);

    let error = live_shop_index(&imported, 1, "consumable").expect_err("no second offer");
    assert!(error.to_string().contains("does not exist"));
}

#[test]
fn live_sells_reject_out_of_range_and_eternal_jokers() {
    use balatro_types::joker::Stickers;

    let mut eternal = Jokers::TheJoker(TheJoker::default());
    eternal.set_stickers(Stickers {
        eternal: true,
        ..Stickers::default()
    });
    let jokers = vec![Jokers::TheJoker(TheJoker::default()), eternal];

    assert!(require_sellable_joker(&jokers, 0).is_ok());
    assert!(require_sellable_joker(&jokers, 1).is_err());
    assert!(require_sellable_joker(&jokers, 2).is_err());
}

#[test]
fn live_blind_actions_name_the_next_blind() {
    let mut game = Game::new(Config::new());
    assert!(require_next_blind(&game, Blind::Small).is_ok());
    assert!(require_next_blind(&game, Blind::Big).is_err());

    game.blind = Some(Blind::Small);
    assert!(require_next_blind(&game, Blind::Big).is_ok());
    assert!(require_next_blind(&game, Blind::Small).is_err());

    // At BLIND_SELECT the client can clear the current blind while the
    // on-deck value remains authoritative.
    game.blind = None;
    game.stage = Stage::PreBlind();
    game.blind_on_deck = Some(Blind::Boss);
    assert!(require_next_blind(&game, Blind::Boss).is_ok());
    assert!(require_next_blind(&game, Blind::Small).is_err());
}
