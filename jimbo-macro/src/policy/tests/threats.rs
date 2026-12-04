//! Public blind threat snapshots.

use std::collections::HashSet;

use balatro_rs::joker::Chicot;
use balatro_types::BossBlind;

use crate::test_support::{blind_game, shop_game};

use super::*;

/// A shop after the Big Blind, with `boss` pending for the next blind.
fn pending_boss_game(boss: BossBlind) -> Game {
    let mut game = shop_game(0);
    game.blind = Some(Blind::Big);
    game.current_boss = Some(boss);
    game
}

/// A game inside the Boss Blind with an explicit Joker lineup.
fn boss_blind_game(boss: BossBlind, jokers: Vec<Jokers>) -> Game {
    let mut game = blind_game();
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(boss);
    game.jokers = jokers;
    game
}

fn joker_with_id(id: usize) -> Jokers {
    let mut joker = Jokers::TheJoker(TheJoker::default());
    joker.set_instance_id(id);
    joker
}

fn chicot() -> Jokers {
    Jokers::Chicot(Chicot::default())
}

#[test]
fn pending_needle_limits_the_next_round_to_one_hand() {
    let game = pending_boss_game(BossBlind::Needle);
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, Some(BossBlind::Needle));
    assert_eq!(threat.hands, 1.0);
    assert_eq!(threat.discards, game.discards_per_round() as f64);
    assert_eq!(threat.hand_size, game.hand_size());
}

#[test]
fn pending_water_removes_the_next_round_discards() {
    let game = pending_boss_game(BossBlind::Water);
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, Some(BossBlind::Water));
    assert_eq!(threat.discards, 0.0);
    assert_eq!(threat.hands, game.plays_per_round() as f64);
}

#[test]
fn pending_manacle_subtracts_one_from_hand_size() {
    let game = pending_boss_game(BossBlind::Manacle);
    let threat = threat_state(&game);
    let expected = game.hand_size().saturating_sub(1);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, Some(BossBlind::Manacle));
    assert_eq!(threat.hand_size, expected);
    assert!(expected < game.hand_size());
}

#[test]
fn active_needle_uses_the_remaining_hands() {
    let mut game = boss_blind_game(BossBlind::Needle, Vec::new());
    game.plays = 1;
    game.discards_remaining = 2;
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, Some(BossBlind::Needle));
    assert_eq!(threat.hands, 1.0);
    assert_eq!(threat.discards, 2.0);
}

#[test]
fn active_water_uses_the_engine_discard_view() {
    let mut game = boss_blind_game(BossBlind::Water, Vec::new());
    game.plays = 3;
    game.discards_remaining = 4;
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, Some(BossBlind::Water));
    assert_eq!(threat.hands, 3.0);
    assert_eq!(threat.discards, game.discards() as f64);
    assert_eq!(threat.discards, 0.0);
}

#[test]
fn active_crimson_heart_counts_debuffed_jokers() {
    let mut game = boss_blind_game(
        BossBlind::CrimsonHeart,
        vec![joker_with_id(1), joker_with_id(2), joker_with_id(3)],
    );
    game.set_debuffed_jokers(HashSet::from([1, 3]));
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, Some(BossBlind::CrimsonHeart));
    assert!(threat.crimson_heart);
    assert_eq!(threat.debuffed_jokers, 2);
}

#[test]
fn pending_crimson_heart_flags_the_risk_with_no_chosen_debuff() {
    let mut game = pending_boss_game(BossBlind::CrimsonHeart);
    game.jokers = vec![joker_with_id(1), joker_with_id(2)];
    // No Joker has been chosen while the boss is only pending, so even an id
    // left in the debuff set must not be reported as active.
    game.set_debuffed_jokers(HashSet::from([1]));
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, Some(BossBlind::CrimsonHeart));
    assert!(threat.crimson_heart);
    assert_eq!(threat.debuffed_jokers, 0);
}

#[test]
fn pending_amber_acorn_marks_order_unreliable() {
    let game = pending_boss_game(BossBlind::AmberAcorn);
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, Some(BossBlind::AmberAcorn));
    assert!(threat.order_unreliable);
    assert_eq!(threat.hands, game.plays_per_round() as f64);
    assert_eq!(threat.discards, game.discards_per_round() as f64);
}

#[test]
fn pending_verdant_leaf_requires_a_blind_sale() {
    let game = pending_boss_game(BossBlind::VerdantLeaf);
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, Some(BossBlind::VerdantLeaf));
    assert!(threat.requires_blind_sale);
}

#[test]
fn held_chicot_disables_the_pending_boss_constraints() {
    let mut game = pending_boss_game(BossBlind::Needle);
    game.jokers = vec![chicot()];
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Boss);
    assert_eq!(threat.boss, None);
    assert_eq!(threat.hands, game.plays_per_round() as f64);
    assert_eq!(threat.discards, game.discards_per_round() as f64);
    assert_eq!(threat.hand_size, game.hand_size());
}

#[test]
fn held_chicot_clears_pending_finisher_flags() {
    for boss in [
        BossBlind::CrimsonHeart,
        BossBlind::AmberAcorn,
        BossBlind::VerdantLeaf,
    ] {
        let mut game = pending_boss_game(boss);
        game.jokers = vec![chicot()];
        let threat = threat_state(&game);

        assert_eq!(threat.boss, None, "{boss:?} must be disabled");
        assert!(!threat.crimson_heart, "{boss:?}");
        assert!(!threat.order_unreliable, "{boss:?}");
        assert!(!threat.requires_blind_sale, "{boss:?}");
    }
}

#[test]
fn a_non_boss_next_blind_ignores_current_boss() {
    let mut game = shop_game(0);
    game.blind = Some(Blind::Small);
    game.current_boss = Some(BossBlind::Needle);
    let threat = threat_state(&game);

    assert_eq!(threat.blind, Blind::Big);
    assert_eq!(threat.boss, None);
    assert_eq!(threat.hands, game.plays_per_round() as f64);
    assert_eq!(threat.discards, game.discards_per_round() as f64);
    assert_eq!(threat.hand_size, game.hand_size());
}

#[test]
fn empty_lineup_under_crimson_heart_does_not_panic() {
    let game = boss_blind_game(BossBlind::CrimsonHeart, Vec::new());
    let threat = threat_state(&game);

    assert_eq!(threat.boss, Some(BossBlind::CrimsonHeart));
    assert!(threat.crimson_heart);
    assert_eq!(threat.debuffed_jokers, 0);
}
