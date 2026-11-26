//! Differential fidelity matrix against a live (vanilla) Balatro client.
//!
//! It creates a high-ante base save so no test hand can accidentally clear the
//! blind, then for each scenario reloads the base, adds controlled cards and
//! jokers, predicts the play with `calc_score_pure`, executes it, and compares.
//!
//! Run: `cargo run --bin matrix` (the game must be running with balatrobot).
//! Optional: `--filter substring` and `--limit N`.

use std::error::Error;
use std::fs;

use balatro_rs::{
    card::{card_display, Card, Enhancement, Suit, Value},
    game::Game,
    joker::{JokerEffects, Jokers},
    stage::Stage,
};
use jimbo::balatrobot::BalatroBot;
use serde_json::{json, Value as JsonValue};
use strum::IntoEnumIterator;

const BASE_SAVE: &str = "C:/users/steamuser/AppData/Roaming/Balatro/jimbo_matrix_base.save";
const REPORT_PATH: &str = "docs/fidelity-matrix.md";

type MatrixResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Clone, Copy)]
struct CardSpec {
    key: &'static str,
    enhancement: &'static str,
    edition: Option<&'static str>,
    seal: Option<&'static str>,
}

const fn c(key: &'static str, enhancement: &'static str) -> CardSpec {
    CardSpec {
        key,
        enhancement,
        edition: None,
        seal: None,
    }
}

const fn ce(key: &'static str, enhancement: &'static str, edition: &'static str) -> CardSpec {
    CardSpec {
        key,
        enhancement,
        edition: Some(edition),
        seal: None,
    }
}

const fn cs(key: &'static str, enhancement: &'static str, seal: &'static str) -> CardSpec {
    CardSpec {
        key,
        enhancement,
        edition: None,
        seal: Some(seal),
    }
}

#[derive(Clone, Copy)]
struct JokerSpec {
    key: &'static str,
    edition: Option<&'static str>,
}

const fn j(key: &'static str) -> JokerSpec {
    JokerSpec { key, edition: None }
}

const fn je(key: &'static str, edition: &'static str) -> JokerSpec {
    JokerSpec {
        key,
        edition: Some(edition),
    }
}

struct Scenario {
    name: String,
    jokers: Vec<JokerSpec>,
    cards: Vec<CardSpec>,
    play: Vec<usize>,
    hands: usize,
}

impl Scenario {
    fn new(
        name: impl Into<String>,
        jokers: &[JokerSpec],
        cards: &[CardSpec],
        play: &[usize],
        hands: usize,
    ) -> Self {
        Self {
            name: name.into(),
            jokers: jokers.to_vec(),
            cards: cards.to_vec(),
            play: play.to_vec(),
            hands,
        }
    }
}

struct Row {
    name: String,
    status: String,
    prediction: Option<(f64, usize, usize, f64, usize)>,
    actual_score: i64,
    actual_money: i64,
}

// --- card sets ---------------------------------------------------------

const TOOLBOX: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_J", "BONUS"),
    c("H_T", "BONUS"),
];
const PAIR: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_9", "BONUS"),
    c("S_7", "BONUS"),
    c("H_4", "BONUS"),
];
const TWO_PAIR: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_Q", "BONUS"),
    c("H_9", "BONUS"),
];
const TRIPS: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_9", "BONUS"),
    c("H_7", "BONUS"),
];
const TRIPS_FACE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_Q", "BONUS"),
    c("H_J", "BONUS"),
];
const STRAIGHT: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_J", "BONUS"),
    c("H_T", "BONUS"),
];
const FLUSH: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("H_9", "BONUS"),
];
const FULL_HOUSE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_Q", "BONUS"),
    c("H_Q", "BONUS"),
];
const QUADS: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_K", "BONUS"),
];
const STRAIGHT_FLUSH: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("H_T", "BONUS"),
];
const FLUSH_FIVE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
];
const FLUSH_HOUSE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_Q", "BONUS"),
];
const LOW: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_3", "BONUS"),
    c("C_5", "BONUS"),
    c("S_8", "BONUS"),
    c("H_A", "BONUS"),
];
const HEARTS: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("H_9", "BONUS"),
];
const DIAMONDS: [CardSpec; 5] = [
    c("D_A", "BONUS"),
    c("D_K", "BONUS"),
    c("D_Q", "BONUS"),
    c("D_J", "BONUS"),
    c("D_9", "BONUS"),
];
const FIB_HEARTS: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_2", "BONUS"),
    c("H_3", "BONUS"),
    c("H_5", "BONUS"),
    c("H_8", "BONUS"),
];
const TWOS: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_2", "BONUS"),
    c("C_2", "BONUS"),
    c("S_2", "BONUS"),
    c("H_3", "BONUS"),
];
const STRAIGHT_LOW: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_3", "BONUS"),
    c("C_4", "BONUS"),
    c("S_5", "BONUS"),
    c("H_6", "BONUS"),
];
const WILD_FLUSH: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("S_9", "WILD"),
];
const STEEL_HELD: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_K", "BONUS"), c("H_K", "STEEL")];
const STEEL_TWO_HELD: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("H_K", "STEEL"),
    c("D_K", "STEEL"),
];
const STONE_TWO_HELD: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("H_K", "STONE"),
    c("D_K", "STONE"),
];
const RAISED_FIST: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_K", "BONUS"), c("H_2", "BONUS")];
const SHOOT_MOON: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_Q", "BONUS"),
];
const GOLD_HELD: [CardSpec; 2] = [c("H_K", "GOLD"), c("H_2", "BONUS")];
const GOLD_TRIPS: [CardSpec; 3] = [c("H_K", "GOLD"), c("D_K", "GOLD"), c("C_K", "GOLD")];
const FACE_HELD: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_Q", "BONUS"), c("C_9", "BONUS")];

fn scenarios() -> (Vec<Scenario>, Vec<String>) {
    let mut out = Vec::new();
    let mut skipped = Vec::new();

    // --- hand types ---------------------------------------------------
    out.push(Scenario::new(
        "hand:high_card",
        &[],
        &[c("H_A", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new("hand:pair", &[], &PAIR, &[], 4));
    out.push(Scenario::new("hand:two_pair", &[], &TWO_PAIR, &[], 4));
    out.push(Scenario::new("hand:trips", &[], &TRIPS, &[], 4));
    out.push(Scenario::new("hand:straight", &[], &STRAIGHT, &[], 4));
    out.push(Scenario::new("hand:flush", &[], &FLUSH, &[], 4));
    out.push(Scenario::new("hand:full_house", &[], &FULL_HOUSE, &[], 4));
    out.push(Scenario::new("hand:quads", &[], &QUADS, &[], 4));
    out.push(Scenario::new(
        "hand:straight_flush",
        &[],
        &STRAIGHT_FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new("hand:flush_five", &[], &FLUSH_FIVE, &[], 4));
    out.push(Scenario::new("hand:flush_house", &[], &FLUSH_HOUSE, &[], 4));

    // --- card modifiers ----------------------------------------------
    out.push(Scenario::new(
        "card:glass_x2",
        &[],
        &[c("H_K", "GLASS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:glass_poly",
        &[],
        &[ce("H_K", "GLASS", "POLYCHROME")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:bonus",
        &[],
        &[c("H_K", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new("card:mult", &[], &[c("H_K", "MULT")], &[], 4));
    out.push(Scenario::new(
        "card:foil",
        &[],
        &[ce("H_K", "BONUS", "FOIL")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:holo",
        &[],
        &[ce("H_K", "BONUS", "HOLO")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:poly",
        &[],
        &[ce("H_K", "BONUS", "POLYCHROME")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:stone",
        &[],
        &[c("H_K", "STONE")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:stone_poly",
        &[],
        &[ce("H_K", "STONE", "POLYCHROME")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:gold_seal",
        &[],
        &[cs("H_K", "BONUS", "GOLD")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:red_seal_glass",
        &[],
        &[cs("H_K", "GLASS", "RED")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:lucky",
        &[],
        &[c("H_2", "LUCKY")],
        &[],
        4,
    ));
    out.push(Scenario::new("card:wild_flush", &[], &WILD_FLUSH, &[], 4));
    out.push(Scenario::new(
        "card:steel_held",
        &[],
        &STEEL_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new("card:gold_held", &[], &GOLD_HELD, &[1], 4));

    // --- every implemented joker with a toolbox hand -----------------
    for joker in Jokers::iter() {
        if !joker.is_implemented() {
            skipped.push(joker.id().to_string());
            continue;
        }
        let key = joker.id();
        out.push(Scenario::new(
            format!("joker:{key}"),
            &[j(key)],
            &TOOLBOX,
            &[],
            4,
        ));
    }

    // --- jokers with conditions the toolbox does not satisfy ---------
    out.push(Scenario::new(
        "joker:j_jolly@pair",
        &[j("j_jolly")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_sly@pair",
        &[j("j_sly")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_duo@pair",
        &[j("j_duo")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_zany@trips",
        &[j("j_zany")],
        &TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_wily@trips",
        &[j("j_wily")],
        &TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_trio@trips",
        &[j("j_trio")],
        &TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mad@two_pair",
        &[j("j_mad")],
        &TWO_PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_clever@two_pair",
        &[j("j_clever")],
        &TWO_PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_crazy@straight",
        &[j("j_crazy")],
        &STRAIGHT,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_devious@straight",
        &[j("j_devious")],
        &STRAIGHT,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_order@straight",
        &[j("j_order")],
        &STRAIGHT,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_droll@flush",
        &[j("j_droll")],
        &FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_crafty@flush",
        &[j("j_crafty")],
        &FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_tribe@flush",
        &[j("j_tribe")],
        &FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_family@quads",
        &[j("j_family")],
        &QUADS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_half@three_cards",
        &[j("j_half")],
        &[c("H_A", "BONUS"), c("D_K", "BONUS"), c("C_Q", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_fibonacci@flush",
        &[j("j_fibonacci")],
        &FIB_HEARTS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_scary_face@trips",
        &[j("j_scary_face")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_smiley@trips",
        &[j("j_smiley")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@trips",
        &[j("j_photograph")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_sock_and_buskin@trips",
        &[j("j_sock_and_buskin")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_raised_fist@held_low",
        &[j("j_raised_fist")],
        &RAISED_FIST,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_shoot_the_moon@held_queens",
        &[j("j_shoot_the_moon")],
        &SHOOT_MOON,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_baron@held_kings",
        &[j("j_baron")],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mime@held_steel",
        &[j("j_mime")],
        &STEEL_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_steel_joker@held_steel",
        &[j("j_steel_joker")],
        &STEEL_TWO_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_stone@held_stone",
        &[j("j_stone")],
        &STONE_TWO_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blue_joker@deck",
        &[j("j_blue_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_banner@discards",
        &[j("j_banner")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_bull@money",
        &[j("j_bull")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_stencil@slots",
        &[j("j_stencil")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_baseball@two_uncommon",
        &[j("j_baseball"), j("j_mime"), j("j_steel_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_bloodstone@hearts",
        &[j("j_bloodstone")],
        &HEARTS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_business@trips",
        &[j("j_business")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_ticket@gold",
        &[j("j_ticket")],
        &GOLD_TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_rough_gem@diamonds",
        &[j("j_rough_gem")],
        &DIAMONDS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_reserved_parking@held_faces",
        &[j("j_reserved_parking")],
        &FACE_HELD,
        &[2],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_hack@low_straight",
        &[j("j_hack")],
        &STRAIGHT_LOW,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_hanging_chad@toolbox",
        &[j("j_hanging_chad")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_ride_the_bus@no_face",
        &[j("j_ride_the_bus")],
        &LOW,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_green_joker@toolbox",
        &[j("j_green_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_trousers@two_pair",
        &[j("j_trousers")],
        &TWO_PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_obelisk@toolbox",
        &[j("j_obelisk")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_wee@twos",
        &[j("j_wee")],
        &TWOS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_acrobat@final_hand",
        &[j("j_acrobat")],
        &TOOLBOX,
        &[],
        1,
    ));
    out.push(Scenario::new(
        "joker:j_dusk@final_hand",
        &[j("j_dusk")],
        &TOOLBOX,
        &[],
        1,
    ));
    out.push(Scenario::new(
        "joker:j_midas_mask@trips",
        &[j("j_midas_mask")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_pareidolia@toolbox",
        &[j("j_pareidolia")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_baseball@with_edition",
        &[je("j_baseball", "POLYCHROME")],
        &TOOLBOX,
        &[],
        4,
    ));

    // --- Wave 1 structural jokers / hand rules ----------------------
    out.push(Scenario::new(
        "rule:four_fingers_flush4",
        &[j("j_four_fingers")],
        &[
            c("H_A", "BONUS"),
            c("H_K", "BONUS"),
            c("H_Q", "BONUS"),
            c("H_9", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:four_fingers_straight4",
        &[j("j_four_fingers")],
        &[
            c("H_2", "BONUS"),
            c("D_3", "BONUS"),
            c("C_4", "BONUS"),
            c("S_5", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:shortcut_gapped_straight",
        &[j("j_shortcut")],
        &[
            c("H_2", "BONUS"),
            c("D_3", "BONUS"),
            c("C_5", "BONUS"),
            c("S_6", "BONUS"),
            c("H_7", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:smeared_red_flush",
        &[j("j_smeared")],
        &[
            c("H_A", "BONUS"),
            c("D_K", "BONUS"),
            c("H_Q", "BONUS"),
            c("D_J", "BONUS"),
            c("H_9", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:smeared_lusty",
        &[j("j_smeared"), j("j_lusty_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:splash_pair_kickers",
        &[j("j_splash")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:blueprint_copies_right",
        &[j("j_blueprint"), j("j_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:brainstorm_copies_left",
        &[j("j_joker"), j("j_brainstorm")],
        &TOOLBOX,
        &[],
        4,
    ));

    (out, skipped)
}

fn card_json(spec: &CardSpec) -> JsonValue {
    let mut value = json!({ "key": spec.key, "enhancement": spec.enhancement });
    if let Some(edition) = spec.edition {
        value["edition"] = json!(edition);
    }
    if let Some(seal) = spec.seal {
        value["seal"] = json!(seal);
    }
    value
}

fn joker_json(spec: &JokerSpec) -> JsonValue {
    let mut value = json!({ "key": spec.key });
    if let Some(edition) = spec.edition {
        value["edition"] = json!(edition);
    }
    value
}

fn expected_card(spec: &CardSpec) -> Option<Card> {
    let (raw_suit, raw_value) = spec.key.split_once('_')?;
    let suit = match raw_suit {
        "S" => Suit::Spade,
        "C" => Suit::Club,
        "H" => Suit::Heart,
        "D" => Suit::Diamond,
        _ => return None,
    };
    let value = match raw_value {
        "2" => Value::Two,
        "3" => Value::Three,
        "4" => Value::Four,
        "5" => Value::Five,
        "6" => Value::Six,
        "7" => Value::Seven,
        "8" => Value::Eight,
        "9" => Value::Nine,
        "T" => Value::Ten,
        "J" => Value::Jack,
        "Q" => Value::Queen,
        "K" => Value::King,
        "A" => Value::Ace,
        _ => return None,
    };
    let enhancement = match spec.enhancement {
        "BONUS" => Some(Enhancement::Bonus),
        "MULT" => Some(Enhancement::Mult),
        "WILD" => Some(Enhancement::Wild),
        "GLASS" => Some(Enhancement::Glass),
        "STEEL" => Some(Enhancement::Steel),
        "STONE" => Some(Enhancement::Stone),
        "GOLD" => Some(Enhancement::Gold),
        "LUCKY" => Some(Enhancement::Lucky),
        _ => None,
    };
    let mut card = Card::new(value, suit);
    card.enhancement = enhancement;
    Some(card)
}

async fn ensure_base(bot: &BalatroBot) -> MatrixResult<Game> {
    bot.return_to_menu().await?;
    bot.start_run("WHITE", "RED").await?;
    bot.set(json!({ "ante": 8, "round": 8 })).await?;
    let game = bot.select_blind().await?;
    if game.required_score() < 10_000 {
        return Err(format!(
            "base blind target is only {}; expected a high ante target",
            game.required_score()
        )
        .into());
    }
    bot.save(BASE_SAVE).await?;
    Ok(game)
}

async fn run_scenario(bot: &BalatroBot, scenario: &Scenario) -> MatrixResult<Row> {
    for joker in &scenario.jokers {
        match Jokers::from_id(joker.key) {
            Some(parsed) if parsed.is_implemented() => {}
            Some(_) => {
                return Ok(Row {
                    name: scenario.name.clone(),
                    status: "SKIP: unimplemented joker".to_string(),
                    prediction: None,
                    actual_score: 0,
                    actual_money: 0,
                });
            }
            None => {
                return Ok(Row {
                    name: scenario.name.clone(),
                    status: format!("ERROR: unknown joker {}", joker.key),
                    prediction: None,
                    actual_score: 0,
                    actual_money: 0,
                });
            }
        }
    }

    bot.load(BASE_SAVE).await?;
    let mut game = bot
        .set(json!({ "chips": 0, "hands": scenario.hands, "discards": 4 }))
        .await?;

    // Add cards before jokers: hand-size jokers (Turtle Bean) make the client
    // try to refill the hand to the new limit, which can stall the add call.
    for card in &scenario.cards {
        game = bot.add(card_json(card)).await?;
    }
    for joker in &scenario.jokers {
        game = bot.add(joker_json(joker)).await?;
    }

    let hand = game.available.cards();
    let start = hand
        .len()
        .checked_sub(scenario.cards.len())
        .ok_or("hand shorter than the added card block")?;

    for (index, spec) in scenario.cards.iter().enumerate() {
        let expected = expected_card(spec).ok_or("invalid card spec")?;
        let actual = hand[start + index];
        if actual.value != expected.value
            || actual.suit != expected.suit
            || actual.enhancement != expected.enhancement
        {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!(
                    "ERROR: added block mismatch at {} ({} vs {})",
                    index,
                    card_display(&actual),
                    card_display(&expected)
                ),
                prediction: None,
                actual_score: 0,
                actual_money: 0,
            });
        }
    }

    let offsets: Vec<usize> = if scenario.play.is_empty() {
        (0..scenario.cards.len()).collect()
    } else {
        scenario.play.clone()
    };
    if let Some(bad) = offsets
        .iter()
        .find(|offset| **offset >= scenario.cards.len())
    {
        return Ok(Row {
            name: scenario.name.clone(),
            status: format!("ERROR: play offset {bad} out of range"),
            prediction: None,
            actual_score: 0,
            actual_money: 0,
        });
    }
    let indices: Vec<usize> = offsets.iter().map(|offset| start + offset).collect();
    let played: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();

    let Some(prediction) = game.calc_score_pure(&played) else {
        return Ok(Row {
            name: scenario.name.clone(),
            status: "ERROR: illegal play".to_string(),
            prediction: None,
            actual_score: 0,
            actual_money: 0,
        });
    };

    let before_score = game.score;
    let before_money = game.money;
    let after = bot.play_hand(&indices).await?;

    if matches!(after.stage, Stage::PostBlind()) {
        return Ok(Row {
            name: scenario.name.clone(),
            status: "CLEARED".to_string(),
            prediction: Some((
                prediction.score,
                prediction.min_score,
                prediction.max_score,
                prediction.money_delta,
                prediction.triggers,
            )),
            actual_score: 0,
            actual_money: 0,
        });
    }

    let actual_score = after.score as i64 - before_score as i64;
    let actual_money = after.money as i64 - before_money as i64;

    let score_ok = if prediction.triggers == 0 {
        prediction.score == actual_score as f64
    } else {
        actual_score as f64 >= prediction.min_score as f64
            && actual_score as f64 <= prediction.max_score as f64
    };
    let money_ok = if prediction.triggers == 0 {
        prediction.money_delta == actual_money as f64
    } else {
        true
    };

    let status = if score_ok && money_ok {
        if prediction.triggers == 0 {
            "OK".to_string()
        } else {
            "OK(range)".to_string()
        }
    } else if score_ok {
        "MONEY_DIFF".to_string()
    } else {
        "MISMATCH".to_string()
    };

    Ok(Row {
        name: scenario.name.clone(),
        status,
        prediction: Some((
            prediction.score,
            prediction.min_score,
            prediction.max_score,
            prediction.money_delta,
            prediction.triggers,
        )),
        actual_score,
        actual_money,
    })
}

fn format_score(row: &Row) -> String {
    match &row.prediction {
        Some((score, min, max, _, _)) if min == max => format!("{score:.0}"),
        Some((_, min, max, _, _)) => format!("{min}..{max}"),
        None => "-".to_string(),
    }
}

fn format_money(row: &Row) -> String {
    match &row.prediction {
        Some((_, _, _, money, _)) => format!("{money:+.2}"),
        None => "-".to_string(),
    }
}

fn format_triggers(row: &Row) -> String {
    match &row.prediction {
        Some((_, _, _, _, triggers)) => triggers.to_string(),
        None => "-".to_string(),
    }
}

fn format_report(rows: &[Row], skipped: &[String], base_hand: &str) -> String {
    let mut report = String::new();
    report.push_str("# Jimbo differential matrix\n\n");
    report.push_str(
        "Client: vanilla Balatro (Multiplayer mod disabled), Red deck / White stake, \
         ante-8 small blind base save so test hands cannot clear.\n\n",
    );
    report.push_str(&format!("Base hand: {base_hand}\n\n"));

    let count = |prefix: &str| {
        rows.iter()
            .filter(|row| row.status.starts_with(prefix))
            .count()
    };
    let ok = count("OK");
    let mismatches = count("MISMATCH") + count("MONEY_DIFF");
    let errors = count("ERROR");
    let cleared = count("CLEARED");
    let skips = count("SKIP");

    report.push_str("## Summary\n\n");
    report.push_str(&format!(
        "- scenarios: {}\n- OK: {}\n- mismatches: {}\n- errors: {}\n- cleared: {}\n- skipped: {}\n",
        rows.len(),
        ok,
        mismatches,
        errors,
        cleared,
        skips
    ));
    report.push_str(&format!(
        "- unimplemented jokers skipped: {}\n\n",
        skipped.len()
    ));

    let interesting: Vec<&Row> = rows
        .iter()
        .filter(|row| !row.status.starts_with("OK"))
        .collect();
    if !interesting.is_empty() {
        report.push_str("## Mismatches / errors / skips\n\n");
        report.push_str("| scenario | status | predicted score | actual | predicted $ | actual $ | triggers |\n");
        report.push_str("| --- | --- | --- | --- | --- | --- | --- |\n");
        for row in interesting {
            report.push_str(&format!(
                "| {} | {} | {} | {} | {} | {:+} | {} |\n",
                row.name,
                row.status,
                format_score(row),
                row.actual_score,
                format_money(row),
                row.actual_money,
                format_triggers(row)
            ));
        }
        report.push('\n');
    }

    report.push_str("## All scenarios\n\n");
    report.push_str(
        "| scenario | status | predicted score | actual | predicted $ | actual $ | triggers |\n",
    );
    report.push_str("| --- | --- | --- | --- | --- | --- | --- |\n");
    for row in rows {
        report.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:+} | {} |\n",
            row.name,
            row.status,
            format_score(row),
            row.actual_score,
            format_money(row),
            row.actual_money,
            format_triggers(row)
        ));
    }

    if !skipped.is_empty() {
        report.push_str("\n## Unimplemented jokers (skipped)\n\n");
        report.push_str(&skipped.join(", "));
        report.push('\n');
    }

    report
}

#[tokio::main]
async fn main() -> MatrixResult<()> {
    pretty_env_logger::formatted_builder()
        .filter_level(log::LevelFilter::Warn)
        .parse_default_env()
        .init();

    let mut filter: Option<String> = None;
    let mut limit = usize::MAX;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--filter" => filter = Some(args.next().ok_or("--filter needs a value")?),
            "--limit" => {
                limit = args
                    .next()
                    .ok_or("--limit needs a value")?
                    .parse()
                    .map_err(|_| "--limit must be a number")?;
            }
            "--help" | "-h" => {
                println!("matrix [--filter substring] [--limit N]");
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let bot = BalatroBot::new("127.0.0.1", 12346);
    let base_game = ensure_base(&bot).await?;
    let base_hand = base_game
        .available
        .cards()
        .iter()
        .map(card_display)
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "base: target {} | hand: {}",
        base_game.required_score(),
        base_hand
    );

    let (all_scenarios, skipped) = scenarios();
    let selected: Vec<&Scenario> = all_scenarios
        .iter()
        .filter(|scenario| {
            filter
                .as_ref()
                .is_none_or(|needle| scenario.name.contains(needle.as_str()))
        })
        .take(limit)
        .collect();

    let mut rows = Vec::new();
    for (index, scenario) in selected.iter().enumerate() {
        println!("[{}/{}] {:<42}", index + 1, selected.len(), scenario.name);

        match run_scenario(&bot, scenario).await {
            Ok(row) => {
                println!(
                    "    {:<12} pred {:<12} actual {:<8} money pred {:<8} actual {:+}",
                    row.status,
                    format_score(&row),
                    row.actual_score,
                    format_money(&row),
                    row.actual_money
                );
                rows.push(row);
            }
            Err(error) => {
                println!("    ERROR: {error}");
                rows.push(Row {
                    name: scenario.name.clone(),
                    status: format!("ERROR: {error}"),
                    prediction: None,
                    actual_score: 0,
                    actual_money: 0,
                });
            }
        }
    }

    let report = format_report(&rows, &skipped, &base_hand);
    if let Some(parent) = std::path::Path::new(REPORT_PATH).parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(REPORT_PATH, &report)?;
    println!("\nreport written to {REPORT_PATH}\n");
    println!("{report}");

    Ok(())
}
