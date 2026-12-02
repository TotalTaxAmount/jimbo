//! Build evaluation estimates.

use super::*;

use balatro_rs::joker::HalfJoker;

fn game() -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Shop();
    game
}

#[test]
fn full_house_is_a_real_target() {
    let mut game = game();
    game.available = balatro_rs::available::Available::from_cards(vec![
        (Card::new(Value::King, Suit::Heart), false),
        (Card::new(Value::King, Suit::Club), false),
        (Card::new(Value::King, Suit::Spade), false),
        (Card::new(Value::Two, Suit::Heart), false),
        (Card::new(Value::Two, Suit::Club), false),
    ]);
    let estimate = evaluate_build(&game, 4);
    assert!(estimate.finite());
    assert!(
        estimate
            .hands_detail
            .iter()
            .any(|hand| hand.rank == HandRank::FullHouse && hand.score > 0.0)
    );
}

#[test]
fn useful_flat_mult_increases_the_build_score() {
    let game = game();
    let before = evaluate_lineup(&game, &[], 4);
    let after = evaluate_lineup(&game, &[Jokers::GrosMichel(GrosMichel::default())], 4);
    assert!(after.best_score > before.best_score);
}

#[test]
fn fresh_scaling_engine_is_not_a_large_xmult() {
    let game = game();
    let fresh = evaluate_lineup(&game, &[Jokers::Hologram(Hologram::default())], 4);
    let plain = evaluate_lineup(&game, &[], 4);
    assert!(fresh.best_score < plain.best_score * 1.5);
}

#[test]
fn cash_dependent_jokers_see_projected_cash() {
    let game = game();
    let bull = Jokers::Bull(balatro_rs::joker::Bull::default());
    let poor = evaluate_lineup(&game, &[bull.clone()], 0);
    let rich = evaluate_lineup(&game, &[bull], 40);
    assert!(rich.best_score > poor.best_score);
}

#[test]
fn unsupported_jokers_are_finite_and_neutral() {
    let game = game();
    let unsupported = evaluate_lineup(&game, &[Jokers::TheJoker(TheJoker::default())], 4);
    assert!(unsupported.finite());
}

#[test]
fn negative_edition_does_not_reduce_score() {
    let mut game = game();
    let mut joker = Jokers::GrosMichel(GrosMichel::default());
    joker.set_edition(Edition::Negative);
    game.jokers = vec![joker.clone()];
    let negative = evaluate_build(&game, 4);
    let plain = evaluate_lineup(&game, &[Jokers::GrosMichel(GrosMichel::default())], 4);
    assert_eq!(negative.best_score, plain.best_score);
}

#[test]
fn rare_hands_need_deck_support() {
    let game = game();
    let estimate = evaluate_build(&game, 4);
    let flush = estimate
        .hands_detail
        .iter()
        .find(|hand| hand.rank == HandRank::Flush)
        .expect("flush estimate");
    let full_house = estimate
        .hands_detail
        .iter()
        .find(|hand| hand.rank == HandRank::FullHouse)
        .expect("full house estimate");
    assert!(flush.availability < 0.5);
    assert!(full_house.availability < 0.3);
}

#[test]
fn hidden_contents_do_not_change_the_build_estimate() {
    let mut visible = game();
    let mut hidden = game();
    hidden.open_pack = Some(balatro_rs::pack::OpenPackState {
        contents: vec![balatro_rs::pack::PackContent::Joker(Jokers::TheJoker(
            TheJoker::default(),
        ))],
        picks_remaining: 1,
        description: "hidden".to_string(),
    });
    hidden
        .shop
        .jokers
        .push(balatro_rs::shop::ShopOffer::with_cost(
            Jokers::GrosMichel(GrosMichel::default()),
            5,
            false,
        ));
    assert_eq!(
        evaluate_build(&visible, 4).capacity,
        evaluate_build(&hidden, 4).capacity
    );
    visible.stage = Stage::Shop();
    hidden.stage = Stage::Shop();
    assert_eq!(
        evaluate_build(&visible, 4).capacity,
        evaluate_build(&hidden, 4).capacity
    );
}

#[test]
fn half_joker_only_scores_with_a_small_hand() {
    let mut game = game();
    game.config.available = 3;
    let small = evaluate_lineup(&game, &[Jokers::HalfJoker(HalfJoker::default())], 4);
    game.config.available = 8;
    let large = evaluate_lineup(&game, &[Jokers::HalfJoker(HalfJoker::default())], 4);
    assert!(small.best_score > large.best_score);
}
