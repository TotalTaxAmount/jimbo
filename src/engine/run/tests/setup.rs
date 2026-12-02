use balatro_types::{DeckVariant, Stake};

use super::super::*;

#[test]
fn new_run_is_the_red_white_baseline() {
    let game = new_run(0x5EED, 8);

    assert_eq!(game.deck_variant, DeckVariant::Red);
    assert_eq!(game.stake, Stake::White);
    assert_eq!(game.config.deck, DeckVariant::Red);
    assert_eq!(game.config.stake, Stake::White);
    assert_eq!(game.ante_current.as_usize(), 1);
    assert_eq!(game.round, 1);
    assert_eq!(game.money, 4);
    assert_eq!(game.plays_per_round(), 4);
    assert_eq!(game.discards_per_round(), 4);
    assert!(game.unsupported_modifier_reason().is_none());
}

#[test]
fn blue_deck_red_stake_starts_with_out_of_band_resources() {
    let game = new_run_with_setup(0x5EED, 1, DeckVariant::Blue, Stake::Red)
        .expect("Blue/Red is supported");

    assert_eq!(game.deck_variant, DeckVariant::Blue);
    assert_eq!(game.stake, Stake::Red);
    assert_eq!(game.plays, 5);
    assert_eq!(game.discards_remaining, 3);
    assert_eq!(game.plays_per_round(), 5);
    assert_eq!(game.discards_per_round(), 3);
    assert_eq!(game.money, 4);
}

#[test]
fn yellow_deck_adds_ten_starting_dollars() {
    let game = new_run_with_setup(0x5EED, 1, DeckVariant::Yellow, Stake::White)
        .expect("Yellow/White is supported");

    assert_eq!(game.money, 14, "baseline money_start=4 plus Yellow's +$10");
    assert_eq!(game.plays_per_round(), 4);
    assert_eq!(game.discards_per_round(), 3);
}

#[test]
fn unsupported_setups_are_rejected_before_construction() {
    let error = new_run_with_setup(1, 1, DeckVariant::Erratic, Stake::White)
        .expect_err("Erratic is not modeled");
    assert!(error.contains("unsupported deck/stake"), "{error}");
    assert!(error.contains("Erratic Deck"), "{error}");

    let error =
        new_run_with_setup(1, 1, DeckVariant::Red, Stake::Gold).expect_err("Gold is not modeled");
    assert!(error.contains("unsupported deck/stake"), "{error}");
    assert!(error.contains("Gold Stake"), "{error}");

    let error = new_run_with_setup(1, 1, DeckVariant::Red, Stake::Blue)
        .expect_err("Blue inherits unmodeled modifiers");
    assert!(error.contains("Blue Stake"), "{error}");
    assert!(error.contains("-1 discard is applied"), "{error}");

    validate_run_setup(DeckVariant::Plasma, Stake::White).expect_err("Plasma is not modeled");
    validate_run_setup(DeckVariant::Blue, Stake::Red).expect("Blue/Red is supported");
}

#[test]
fn setup_name_parsers_accept_cli_and_save_id_forms() {
    for value in ["Red", "red", "Red Deck", "RED_DECK", "red-deck", "b_red"] {
        assert_eq!(
            parse_deck_variant(value).expect(value),
            DeckVariant::Red,
            "{value}"
        );
    }
    for value in ["Blue", "blue deck", "B_BLUE"] {
        assert_eq!(
            parse_deck_variant(value).expect(value),
            DeckVariant::Blue,
            "{value}"
        );
    }

    for value in ["White", "white", "White Stake", "WHITE_STAKE"] {
        assert_eq!(parse_stake(value).expect(value), Stake::White, "{value}");
    }
    assert_eq!(parse_stake("Red Stake").expect("Red Stake"), Stake::Red);

    let error = parse_deck_variant("Platinum").expect_err("unknown deck");
    assert!(error.contains("\"Platinum\""), "{error}");
    assert!(error.contains("Red"), "{error}");
    let error = parse_stake("Diamond").expect_err("unknown stake");
    assert!(error.contains("\"Diamond\""), "{error}");
    assert!(error.contains("White"), "{error}");
}
