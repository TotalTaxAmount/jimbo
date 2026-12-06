//! Build evaluation estimates.

use super::*;

use balatro_rs::{
    card::{Card, Suit, Value},
    game::Game,
    joker::Jokers,
    stage::{Blind, Stage},
};
use balatro_types::{Ante, BossBlind};

use balatro_rs::joker::{BaseballCard, CardSharp, HalfJoker, TheDuo};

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
fn next_target_uses_the_next_blind_not_the_last() {
    let mut game = game();
    game.ante_current = Ante::Two;
    game.blind = Some(Blind::Small);
    let small_done = game.required_score();
    let next = next_target(&game);
    assert!(next > small_done);
    assert!((next - game.ante_current.base() * 1.5).abs() < 1e-9);

    game.blind = Some(Blind::Big);
    game.current_boss = Some(BossBlind::Wall);
    let boss = next_target(&game);
    assert!(boss > game.ante_current.base() * 1.5);
}

#[test]
fn hidden_hand_identities_do_not_change_capacity() {
    let mut first = game();
    first.available = balatro_rs::available::Available::from_cards(vec![
        (Card::new(Value::Ace, Suit::Spade), false),
        (Card::new(Value::King, Suit::Heart), false),
    ]);
    let first_hidden = first.available.cards()[0].id;
    first.set_hidden_cards(std::collections::HashSet::from([first_hidden]));

    let mut second = game();
    second.available = balatro_rs::available::Available::from_cards(vec![
        (Card::new(Value::Queen, Suit::Club), false),
        (Card::new(Value::King, Suit::Heart), false),
    ]);
    let second_hidden = second.available.cards()[0].id;
    second.set_hidden_cards(std::collections::HashSet::from([second_hidden]));

    assert_eq!(
        evaluate_build(&first, 4).capacity,
        evaluate_build(&second, 4).capacity
    );
}

#[test]
fn fresh_shop_offer_is_not_an_owned_zero_counter() {
    let game = game();
    let zero = ice_cream(0.0);
    let owned = evaluate_lineup(&game, std::slice::from_ref(&zero), 4);
    let fresh = evaluate_lineup_with_fresh(&game, std::slice::from_ref(&zero), 4, &[true]);
    assert!(fresh.best_score > owned.best_score);
}

#[test]
fn discards_do_not_multiply_effective_hands() {
    let mut none = game();
    none.config.discards = 0;
    let mut many = game();
    many.config.discards = 10;
    let none_estimate = evaluate_build(&none, 4);
    let many_estimate = evaluate_build(&many, 4);
    assert_eq!(none_estimate.hands, many_estimate.hands);
    assert!(many_estimate.coverage > none_estimate.coverage);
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
    let poor = evaluate_lineup(&game, std::slice::from_ref(&bull), 0);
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
fn half_joker_scores_small_made_hands_only() {
    let game = game();
    let without = evaluate_lineup(&game, &[], 4);
    let with = evaluate_lineup(&game, &[Jokers::HalfJoker(HalfJoker::default())], 4);
    let score = |estimate: &crate::policy::evaluation::BuildEstimate, rank: HandRank| {
        estimate
            .hands_detail
            .iter()
            .find(|hand| hand.rank == rank)
            .unwrap_or_else(|| panic!("missing detail for {rank:?}"))
            .score
    };

    // T6.x models HalfJoker by the made-hand card count: OnePair uses two
    // cards, so it gets +20 Mult; Flush uses five and does not.
    assert!(score(&with, HandRank::OnePair) > score(&without, HandRank::OnePair));
    assert_eq!(
        score(&with, HandRank::Flush),
        score(&without, HandRank::Flush)
    );
}

#[test]
fn baseball_multiplies_uncommon_joker_at_its_position() {
    let mut game = game();
    game.total_hands_played = 2;
    let sharp = Jokers::CardSharp(CardSharp::default());
    let baseball = Jokers::BaseballCard(BaseballCard::default());

    let without = evaluate_lineup(&game, std::slice::from_ref(&sharp), 4);
    let with = evaluate_lineup(&game, &[sharp, baseball], 4);
    assert!(with.best_score > without.best_score);
    assert!((with.best_score / without.best_score - 1.5).abs() < 1e-9);
}

#[test]
fn baseball_stacks_per_owned_card() {
    let mut game = game();
    game.total_hands_played = 2;
    let sharp = Jokers::CardSharp(CardSharp::default());
    let baseball = Jokers::BaseballCard(BaseballCard::default());

    let without = evaluate_lineup(&game, std::slice::from_ref(&sharp), 4);
    let with_two = evaluate_lineup(&game, &[sharp, baseball.clone(), baseball], 4);
    assert!((with_two.best_score / without.best_score - 2.25).abs() < 1e-9);
}

#[test]
fn baseball_does_not_multiply_common_jokers() {
    let game = game();
    let common = Jokers::TheJoker(TheJoker::default());
    let baseball = Jokers::BaseballCard(BaseballCard::default());

    let without = evaluate_lineup(&game, std::slice::from_ref(&common), 4);
    let with = evaluate_lineup(&game, &[common, baseball], 4);
    assert_eq!(with.best_score, without.best_score);
}

#[test]
fn baseball_is_neutral_on_its_own() {
    let game = game();
    let plain = evaluate_lineup(&game, &[], 4);
    let only = evaluate_lineup(&game, &[Jokers::BaseballCard(BaseballCard::default())], 4);
    assert_eq!(only.best_score, plain.best_score);
}

#[test]
fn coverage_blend_rewards_a_baseball_boosted_uncommon() {
    let mut game = game();
    game.total_hands_played = 2;
    let sharp = Jokers::CardSharp(CardSharp::default());
    let baseball = Jokers::BaseballCard(BaseballCard::default());

    let without = evaluate_lineup(&game, std::slice::from_ref(&sharp), 4);
    let with = evaluate_lineup(&game, &[sharp.clone(), baseball], 4);
    assert!(with.coverage > without.coverage);

    let lineup = [&sharp];
    let adj = coverage_adj(&game, &lineup, 4, &[false]);
    assert!(adj > 0.0, "a real coverage improvement must be positive");
}

#[test]
fn pending_needle_reduces_capacity_to_one_hand() {
    let mut needle = game();
    needle.blind = Some(Blind::Big);
    needle.current_boss = Some(BossBlind::Needle);

    let mut normal = needle.clone();
    normal.current_boss = Some(BossBlind::Ox);

    let needle_estimate = evaluate_build(&needle, 4);
    let normal_estimate = evaluate_build(&normal, 4);
    assert_eq!(needle_estimate.hands, 1.0);
    assert_eq!(normal_estimate.hands, 4.0);
    assert!(needle_estimate.capacity < normal_estimate.capacity);
}

#[test]
fn pending_water_removes_the_discard_availability_bonus() {
    let mut water = game();
    water.blind = Some(Blind::Big);
    water.current_boss = Some(BossBlind::Water);
    water.config.discards = 10;

    let mut dry = water.clone();
    dry.current_boss = Some(BossBlind::Ox);
    dry.config.discards = 0;

    // Both bosses use the same 2x target, so only the discard channel differs.
    assert!((evaluate_build(&water, 4).coverage - evaluate_build(&dry, 4).coverage).abs() < 1e-9);
}

#[test]
fn active_crimson_heart_excludes_the_debuffed_joker() {
    let mut game = game();
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(BossBlind::CrimsonHeart);
    game.plays = 4;
    game.discards_remaining = 3;
    let mut duo = Jokers::TheDuo(TheDuo::default());
    duo.set_instance_id(42);
    game.jokers = vec![Jokers::TheJoker(TheJoker::default()), duo];

    let with_duo = evaluate_build(&game, 4);
    game.set_debuffed_jokers([42].into_iter().collect());
    let debuffed = evaluate_build(&game, 4);

    let mut expected_game = game.clone();
    expected_game
        .jokers
        .retain(|joker| joker.instance_id() != 42);
    expected_game.set_debuffed_jokers(std::collections::HashSet::new());
    let expected = evaluate_build(&expected_game, 4);

    assert_eq!(debuffed.capacity, expected.capacity);
    assert!(debuffed.best_score < with_duo.best_score);
}

#[test]
fn pending_crimson_heart_values_the_worst_disabled_joker() {
    let mut normal = game();
    normal.blind = Some(Blind::Big);
    normal.current_boss = Some(BossBlind::Ox);
    normal.jokers = vec![
        Jokers::TheJoker(TheJoker::default()),
        Jokers::TheDuo(TheDuo::default()),
    ];

    let mut pending = normal.clone();
    pending.current_boss = Some(BossBlind::CrimsonHeart);

    assert!(evaluate_build(&pending, 4).coverage < evaluate_build(&normal, 4).coverage);
}

#[test]
fn amber_acorn_does_not_assume_the_best_copy_target() {
    let mut reliable = game();
    reliable.blind = Some(Blind::Big);
    reliable.current_boss = Some(BossBlind::Ox);
    // Blueprint copies the Trio (x3 on Three of a Kind), which is the best
    // copy target for this hand. Amber's mean target is (3 + 2) / 2 = 2.5.
    reliable.jokers = vec![
        Jokers::Blueprint(Blueprint::default()),
        Jokers::from_id("j_trio").expect("trio"),
        Jokers::from_id("j_duo").expect("duo"),
    ];

    let mut shuffled = reliable.clone();
    shuffled.current_boss = Some(BossBlind::AmberAcorn);

    let score = |game: &Game| {
        evaluate_build(game, 4)
            .hands_detail
            .iter()
            .find(|hand| hand.rank == HandRank::ThreeOfAKind)
            .expect("three-of-a-kind detail")
            .score
    };
    assert!(score(&shuffled) < score(&reliable));
}
