//! Differential fidelity matrix against a live (vanilla) Balatro client.
//!
//! It creates a high-ante base save so no test hand can accidentally clear the
//! blind, then for each scenario reloads the base, adds controlled cards and
//! jokers, predicts the play with `calc_score_pure`, executes it, and compares.
//!
//! Run: `cargo run --bin matrix` (the game must be running with balatrobot).
//! Optional: `--filter substring` and `--limit N`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::time::Duration;

use balatro_rs::{
    available::Available,
    card::{card_display, Card, Enhancement, Suit, Value},
    game::{Game, LiveAction},
    hand::SelectHand,
    joker::{JokerEffects, Jokers, SelectorValue},
    rank::HandRank,
    stage::Stage,
};
use jimbo::balatrobot::BalatroBot;
use serde_json::{json, Value as JsonValue};
use strum::IntoEnumIterator;
use tokio::time::sleep;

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Suite {
    Score,
    Exotic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffPolicy {
    /// Compare every deterministic field, including joker/card identities.
    Exact,
    /// Compare counts/types and stable fields; ignore random generated card
    /// and joker identities.
    Invariants,
    /// Compare economy/joker/card state, but ignore the client's PostBlind
    /// display of score/plays/discards/blind (the simulator resets the round
    /// immediately on clear).
    Economy,
}

/// A live action in a multi-step scenario.
#[allow(dead_code)]
enum Step {
    PlayAdded(Vec<usize>),
    PlayFirst,
    DiscardAdded(Vec<usize>),
    /// Add cards matching the joker's live selector.
    AddSelectorCards {
        key: &'static str,
        count: usize,
    },
    /// Discard up to `count` cards matching the joker's live selector.
    DiscardSelectorCards {
        key: &'static str,
        count: usize,
    },
    Set {
        money: Option<i64>,
        chips: Option<usize>,
        hands: Option<usize>,
        discards: Option<usize>,
    },
    /// Set chips to target-1, reset money/hands/discards, and play the first
    /// card to clear the current blind.
    ClearBlind,
    CashOut,
    NextRound,
    SelectBlind,
    SellJoker(usize),
    UseConsumable(usize),
    Reroll,
    SkipPack,
    Wait(u64),
    Refresh,
}

/// A state assertion evaluated after the scenario's steps.
#[allow(dead_code)]
enum Check {
    Money(i64),
    MoneyDelta(i64),
    JokerCount(usize),
    ConsumableCount(usize),
    HandCount(usize),
    DeckCount(usize),
    Plays(usize),
    Discards(usize),
    HandLevel {
        rank: HandRank,
        level: usize,
    },
    JokerCounter {
        key: &'static str,
        value: f32,
    },
    JokerAux {
        key: &'static str,
        value: f32,
    },
    JokerSelector {
        key: &'static str,
        selector: SelectorValue,
    },
    JokerSellValue {
        key: &'static str,
        value: usize,
    },
    HasJoker(&'static str),
    NoJoker(&'static str),
    HasConsumable(&'static str),
    AddedCardBonus {
        offset: usize,
        value: i32,
    },
    AnyDiscardedBonus(i32),
    DeckStoneCount(usize),
    HandSealCount(usize),
}

impl Check {
    fn label(&self) -> String {
        match self {
            Check::Money(value) => format!("money == {value}"),
            Check::MoneyDelta(value) => format!("money delta == {value:+}"),
            Check::JokerCount(value) => format!("jokers == {value}"),
            Check::ConsumableCount(value) => format!("consumables == {value}"),
            Check::HandCount(value) => format!("hand == {value}"),
            Check::DeckCount(value) => format!("deck == {value}"),
            Check::Plays(value) => format!("plays == {value}"),
            Check::Discards(value) => format!("discards == {value}"),
            Check::HandLevel { rank, level } => format!("{rank:?} level == {level}"),
            Check::JokerCounter { key, value } => format!("{key} counter == {value}"),
            Check::JokerAux { key, value } => format!("{key} aux == {value}"),
            Check::JokerSelector { key, selector } => format!("{key} selector == {selector:?}"),
            Check::JokerSellValue { key, value } => format!("{key} sell == {value}"),
            Check::HasJoker(key) => format!("has {key}"),
            Check::NoJoker(key) => format!("no {key}"),
            Check::HasConsumable(key) => format!("has consumable {key}"),
            Check::AddedCardBonus { offset, value } => {
                format!("added card {offset} bonus == {value}")
            }
            Check::AnyDiscardedBonus(value) => format!("discarded card bonus == {value}"),
            Check::DeckStoneCount(value) => format!("deck stones == {value}"),
            Check::HandSealCount(value) => format!("hand seals == {value}"),
        }
    }

    fn evaluate(&self, game: &Game, before: &Snapshot) -> Result<(), String> {
        let fail = |detail: String| Err(format!("{} ({detail})", self.label()));
        match self {
            Check::Money(value) => {
                if game.money as i64 == *value {
                    Ok(())
                } else {
                    fail(format!("got {}", game.money))
                }
            }
            Check::MoneyDelta(value) => {
                let delta = game.money as i64 - before.money;
                if delta == *value {
                    Ok(())
                } else {
                    fail(format!("got {delta:+}"))
                }
            }
            Check::JokerCount(value) => {
                if game.jokers.len() == *value {
                    Ok(())
                } else {
                    fail(format!("got {}", game.jokers.len()))
                }
            }
            Check::ConsumableCount(value) => {
                let count = game.consumables.len() + game.negative_consumables.len();
                if count == *value {
                    Ok(())
                } else {
                    fail(format!("got {count}"))
                }
            }
            Check::HandCount(value) => {
                if game.available.cards().len() == *value {
                    Ok(())
                } else {
                    fail(format!("got {}", game.available.cards().len()))
                }
            }
            Check::DeckCount(value) => {
                if game.deck.cards().len() == *value {
                    Ok(())
                } else {
                    fail(format!("got {}", game.deck.cards().len()))
                }
            }
            Check::Plays(value) => {
                if game.plays == *value {
                    Ok(())
                } else {
                    fail(format!("got {}", game.plays))
                }
            }
            Check::Discards(value) => {
                if game.discards_remaining == *value {
                    Ok(())
                } else {
                    fail(format!("got {}", game.discards_remaining))
                }
            }
            Check::HandLevel { rank, level } => {
                let got = game.planetarium.level(*rank).level;
                if got == *level {
                    Ok(())
                } else {
                    fail(format!("got {got}"))
                }
            }
            Check::JokerCounter { key, value } => {
                let Some(joker) = game.jokers.iter().find(|j| j.id() == *key) else {
                    return fail("joker missing".to_string());
                };
                let got = joker.state().counter;
                if (got - *value).abs() <= 1e-4 {
                    Ok(())
                } else {
                    fail(format!("got {got}"))
                }
            }
            Check::JokerAux { key, value } => {
                let Some(joker) = game.jokers.iter().find(|j| j.id() == *key) else {
                    return fail("joker missing".to_string());
                };
                let got = joker.state().aux;
                if (got - *value).abs() <= 1e-4 {
                    Ok(())
                } else {
                    fail(format!("got {got}"))
                }
            }
            Check::JokerSelector { key, selector } => {
                let Some(joker) = game.jokers.iter().find(|j| j.id() == *key) else {
                    return fail("joker missing".to_string());
                };
                let got = joker.state().selector;
                if got == Some(*selector) {
                    Ok(())
                } else {
                    fail(format!("got {got:?}"))
                }
            }
            Check::JokerSellValue { key, value } => {
                let Some(joker) = game.jokers.iter().find(|j| j.id() == *key) else {
                    return fail("joker missing".to_string());
                };
                let got = joker.sell_value();
                if got == *value {
                    Ok(())
                } else {
                    fail(format!("got {got}"))
                }
            }
            Check::HasJoker(key) => {
                if game.jokers.iter().any(|j| j.id() == *key) {
                    Ok(())
                } else {
                    fail("missing".to_string())
                }
            }
            Check::NoJoker(key) => {
                if game.jokers.iter().all(|j| j.id() != *key) {
                    Ok(())
                } else {
                    fail("still present".to_string())
                }
            }
            Check::HasConsumable(key) => {
                let found = game
                    .consumables
                    .iter()
                    .chain(game.negative_consumables.iter())
                    .any(|c| c.id() == *key);
                if found {
                    Ok(())
                } else {
                    fail("missing".to_string())
                }
            }
            Check::AnyDiscardedBonus(value) => {
                if game.discarded.iter().any(|card| card.bonus_chips == *value) {
                    Ok(())
                } else {
                    fail("no discarded card has the bonus".to_string())
                }
            }
            Check::AddedCardBonus { offset, value } => {
                let Some(id) = before.added_ids.get(*offset).copied() else {
                    return fail(format!("added card {offset} missing"));
                };
                let card = game
                    .available
                    .cards()
                    .into_iter()
                    .chain(game.discarded.iter().copied())
                    .find(|card| card.id == id);
                match card {
                    Some(card) if card.bonus_chips == *value => Ok(()),
                    Some(card) => fail(format!("got {}", card.bonus_chips)),
                    None => fail("card missing".to_string()),
                }
            }
            Check::DeckStoneCount(value) => {
                let count = game
                    .deck
                    .cards()
                    .iter()
                    .filter(|card| card.enhancement == Some(Enhancement::Stone))
                    .count();
                if count == *value {
                    Ok(())
                } else {
                    fail(format!("got {count}"))
                }
            }
            Check::HandSealCount(value) => {
                let count = game
                    .available
                    .cards()
                    .iter()
                    .filter(|card| card.seal.is_some())
                    .count();
                if count == *value {
                    Ok(())
                } else {
                    fail(format!("got {count}"))
                }
            }
        }
    }
}

struct Snapshot {
    money: i64,
    score: usize,
    added_ids: Vec<usize>,
}

struct Scenario {
    name: String,
    jokers: Vec<JokerSpec>,
    cards: Vec<CardSpec>,
    play: Vec<usize>,
    hands: usize,
    suite: Suite,
    steps: Vec<Step>,
    checks: Vec<Check>,
    initial_money: Option<i64>,
    initial_discards: Option<usize>,
    diff: DiffPolicy,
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
            suite: Suite::Score,
            steps: Vec::new(),
            checks: Vec::new(),
            initial_money: None,
            initial_discards: None,
            diff: DiffPolicy::Exact,
        }
    }

    fn exotic(
        name: impl Into<String>,
        jokers: &[JokerSpec],
        cards: &[CardSpec],
        steps: Vec<Step>,
        checks: Vec<Check>,
    ) -> Self {
        Self {
            name: name.into(),
            jokers: jokers.to_vec(),
            cards: cards.to_vec(),
            play: Vec::new(),
            hands: 4,
            suite: Suite::Exotic,
            steps,
            checks,
            initial_money: None,
            initial_discards: None,
            diff: DiffPolicy::Exact,
        }
    }

    fn with_initial(mut self, money: Option<i64>, discards: Option<usize>) -> Self {
        self.initial_money = money;
        self.initial_discards = discards;
        self
    }

    fn with_diff(mut self, diff: DiffPolicy) -> Self {
        self.diff = diff;
        self
    }
}

struct Row {
    name: String,
    status: String,
    prediction: Option<(f64, usize, usize, f64, usize)>,
    actual_score: i64,
    actual_money: i64,
    detail: String,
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
const SINGLE_ACE: [CardSpec; 1] = [c("H_A", "BONUS")];
const SINGLE_SIX: [CardSpec; 1] = [c("H_6", "BONUS")];
const FOUR_CARDS: [CardSpec; 4] = [
    c("H_A", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_J", "BONUS"),
];
const FACELESS_CARDS: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_Q", "BONUS"), c("C_J", "BONUS")];
const RAMEN_CARDS: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_3", "BONUS"),
    c("C_4", "BONUS"),
    c("S_5", "BONUS"),
    c("H_6", "BONUS"),
];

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
    out.push(Scenario::new(
        "joker:j_hanging_chad@glass_first",
        &[
            je("j_photograph", "FOIL"),
            je("j_abstract", "HOLO"),
            je("j_hanging_chad", "FOIL"),
            j("j_scary_face"),
            j("j_half"),
        ],
        &[
            c("H_K", "GLASS"),
            c("D_K", "BONUS"),
            c("C_9", "BONUS"),
            c("S_7", "BONUS"),
            c("H_4", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_smiley@full_order",
        &[
            j("j_smiley"),
            je("j_photograph", "FOIL"),
            j("j_gros_michel"),
            j("j_flash"),
            j("j_constellation"),
        ],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_smiley@photo_order",
        &[j("j_smiley"), je("j_photograph", "FOIL")],
        &[c("H_K", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@smiley_order",
        &[je("j_photograph", "FOIL"), j("j_smiley")],
        &[c("H_K", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@additive_order",
        &[
            j("j_popcorn"),
            j("j_abstract"),
            j("j_photograph"),
            j("j_mime"),
            j("j_steel_joker"),
        ],
        &[c("H_J", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@holo_foil",
        &[
            j("j_popcorn"),
            je("j_abstract", "HOLO"),
            je("j_photograph", "FOIL"),
        ],
        &[c("H_J", "BONUS")],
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

    out.extend(exotic_scenarios());

    (out, skipped)
}

fn advance_to_select() -> Vec<Step> {
    vec![
        Step::ClearBlind,
        Step::CashOut,
        Step::NextRound,
        Step::SelectBlind,
        Step::Wait(500),
        Step::Refresh,
    ]
}

fn exotic_scenarios() -> Vec<Scenario> {
    let mut out = Vec::new();

    // --- blind selection / round start --------------------------------
    out.push(
        Scenario::exotic(
            "exotic:blind:marble",
            &[j("j_marble")],
            &[],
            advance_to_select(),
            vec![],
        )
        .with_diff(DiffPolicy::Invariants),
    );
    out.push(Scenario::exotic(
        "exotic:blind:burglar",
        &[j("j_burglar")],
        &[],
        advance_to_select(),
        vec![],
    ));
    out.push(
        Scenario::exotic(
            "exotic:blind:cartomancer",
            &[j("j_cartomancer")],
            &[],
            advance_to_select(),
            vec![],
        )
        .with_diff(DiffPolicy::Invariants),
    );
    out.push(
        Scenario::exotic(
            "exotic:blind:riff_raff",
            &[j("j_riff_raff")],
            &[],
            advance_to_select(),
            vec![],
        )
        .with_diff(DiffPolicy::Invariants),
    );
    out.push(Scenario::exotic(
        "exotic:blind:ceremonial",
        &[j("j_ceremonial"), j("j_joker")],
        &[],
        advance_to_select(),
        vec![],
    ));
    out.push(Scenario::exotic(
        "exotic:blind:madness",
        &[j("j_madness"), j("j_joker")],
        &[],
        advance_to_select(),
        vec![],
    ));
    out.push(
        Scenario::exotic(
            "exotic:blind:certificate",
            &[j("j_certificate")],
            &[],
            vec![
                Step::ClearBlind,
                Step::CashOut,
                Step::NextRound,
                Step::SelectBlind,
                Step::Wait(2000),
                Step::Refresh,
            ],
            vec![],
        )
        .with_diff(DiffPolicy::Invariants),
    );

    // --- first hand / first discard -----------------------------------
    out.push(Scenario::exotic(
        "exotic:first:dna",
        &[j("j_dna")],
        &SINGLE_ACE,
        vec![Step::PlayAdded(vec![0])],
        vec![],
    ));
    out.push(
        Scenario::exotic(
            "exotic:first:sixth_sense",
            &[j("j_sixth_sense")],
            &SINGLE_SIX,
            vec![Step::PlayAdded(vec![0])],
            vec![],
        )
        .with_diff(DiffPolicy::Invariants),
    );
    out.push(Scenario::exotic(
        "exotic:first:burnt",
        &[j("j_burnt")],
        &STRAIGHT,
        vec![Step::DiscardAdded(vec![0, 1, 2, 3, 4])],
        vec![],
    ));
    out.push(
        Scenario::exotic(
            "exotic:first:trading",
            &[j("j_trading")],
            &SINGLE_ACE,
            vec![Step::DiscardAdded(vec![0])],
            vec![],
        )
        .with_initial(Some(0), None),
    );
    out.push(
        Scenario::exotic(
            "exotic:discard:faceless",
            &[j("j_faceless")],
            &FACELESS_CARDS,
            vec![Step::DiscardAdded(vec![0, 1, 2])],
            vec![],
        )
        .with_initial(Some(0), None),
    );

    // --- discard-specific / selectors ---------------------------------
    out.push(Scenario::exotic(
        "exotic:discard:ramen",
        &[j("j_ramen")],
        &RAMEN_CARDS,
        vec![Step::DiscardAdded(vec![0, 1, 2, 3, 4])],
        vec![],
    ));
    out.push(Scenario::exotic(
        "exotic:discard:castle",
        &[j("j_castle")],
        &[],
        vec![
            Step::AddSelectorCards {
                key: "j_castle",
                count: 5,
            },
            Step::DiscardSelectorCards {
                key: "j_castle",
                count: 5,
            },
        ],
        vec![],
    ));
    out.push(
        Scenario::exotic(
            "exotic:discard:mail",
            &[j("j_mail")],
            &[],
            vec![
                Step::AddSelectorCards {
                    key: "j_mail",
                    count: 3,
                },
                Step::DiscardSelectorCards {
                    key: "j_mail",
                    count: 3,
                },
            ],
            vec![],
        )
        .with_initial(Some(0), None),
    );

    // --- end of blind / round end -------------------------------------
    out.push(
        Scenario::exotic(
            "exotic:end:golden",
            &[j("j_golden")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
            vec![],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:cloud9",
            &[j("j_cloud_9")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
            vec![],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:rocket",
            &[j("j_rocket")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
            vec![],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:delayed",
            &[j("j_delayed_grat")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
            vec![],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:egg",
            &[j("j_egg")],
            &[],
            vec![Step::ClearBlind],
            vec![],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:turtle",
            &[j("j_turtle_bean")],
            &[],
            vec![Step::ClearBlind],
            vec![],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:popcorn",
            &[j("j_popcorn")],
            &[],
            vec![Step::ClearBlind],
            vec![],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:invisible",
            &[j("j_invisible")],
            &[],
            vec![Step::ClearBlind],
            vec![],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:gift",
            &[j("j_gift"), j("j_joker")],
            &[],
            vec![Step::ClearBlind],
            vec![],
        )
        .with_diff(DiffPolicy::Economy),
    );

    // --- base-scoring condition gaps ----------------------------------
    out.push(
        Scenario::exotic(
            "exotic:condition:mystic_summit",
            &[j("j_mystic_summit")],
            &SINGLE_ACE,
            vec![Step::PlayAdded(vec![0])],
            vec![],
        )
        .with_initial(None, Some(0)),
    );
    out.push(Scenario::exotic(
        "exotic:condition:square",
        &[j("j_square")],
        &FOUR_CARDS,
        vec![Step::PlayAdded(vec![0, 1, 2, 3])],
        vec![],
    ));
    out.push(
        Scenario::exotic(
            "exotic:condition:bootstraps",
            &[j("j_bootstraps")],
            &SINGLE_ACE,
            vec![Step::PlayAdded(vec![0])],
            vec![],
        )
        .with_initial(Some(23), None),
    );
    out.push(Scenario::exotic(
        "exotic:condition:swashbuckler",
        &[j("j_swashbuckler"), j("j_joker")],
        &SINGLE_ACE,
        vec![Step::PlayAdded(vec![0])],
        vec![],
    ));
    out.push(Scenario::exotic(
        "exotic:condition:hiker",
        &[j("j_hiker")],
        &SINGLE_ACE,
        vec![Step::PlayAdded(vec![0])],
        vec![],
    ));

    out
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

fn card_from_key(key: &str) -> Option<Card> {
    let (raw_suit, raw_value) = key.split_once('_')?;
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
    Some(Card::new(value, suit))
}

fn expected_card(spec: &CardSpec) -> Option<Card> {
    let mut card = card_from_key(spec.key)?;
    card.enhancement = match spec.enhancement {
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
                    detail: String::new(),
                });
            }
            None => {
                return Ok(Row {
                    name: scenario.name.clone(),
                    status: format!("ERROR: unknown joker {}", joker.key),
                    prediction: None,
                    actual_score: 0,
                    actual_money: 0,
                    detail: String::new(),
                });
            }
        }
    }

    bot.load(BASE_SAVE).await?;
    let mut setup = json!({
        "chips": 0,
        "hands": scenario.hands,
        "discards": scenario.initial_discards.unwrap_or(4),
    });
    if let Some(money) = scenario.initial_money {
        setup["money"] = json!(money);
    }
    let mut game = bot.set(setup).await?;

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
                detail: String::new(),
            });
        }
    }

    let added_ids: Vec<usize> = hand[start..start + scenario.cards.len()]
        .iter()
        .map(|card| card.id)
        .collect();
    if !scenario.steps.is_empty() {
        return run_exotic(bot, scenario, game, added_ids).await;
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
            detail: String::new(),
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
            detail: String::new(),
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
            detail: String::new(),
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

    if !score_ok || !money_ok {
        eprintln!(
            "TRACE mismatch {}: predicted {:.1} ({}..{}) actual {}",
            scenario.name,
            prediction.score,
            prediction.min_score,
            prediction.max_score,
            actual_score
        );
        eprintln!(
            "  played: {:?}",
            played.iter().map(card_display).collect::<Vec<_>>()
        );
        for joker in &game.jokers {
            eprintln!(
                "  joker {} edition={:?} state={:?}",
                joker.id(),
                joker.edition(),
                joker.state()
            );
        }
        if let Ok(made) = SelectHand::new(played.clone()).best_hand_with_rules(game.hand_rules()) {
            let mut trace_game = game.clone();
            let (trace_score, trace) = trace_game.calc_score_traced(made);
            eprintln!("  sim trace score={trace_score}");
            for step in &trace.0 {
                eprintln!(
                    "    {} (chips {} mult {})",
                    step.describe(),
                    step.chips_after,
                    step.mult_value_after()
                );
            }
        }
    }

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
        detail: String::new(),
    })
}

fn suit_key(suit: Suit) -> &'static str {
    match suit {
        Suit::Spade => "S",
        Suit::Club => "C",
        Suit::Heart => "H",
        Suit::Diamond => "D",
    }
}

fn value_key(value: Value) -> &'static str {
    match value {
        Value::Two => "2",
        Value::Three => "3",
        Value::Four => "4",
        Value::Five => "5",
        Value::Six => "6",
        Value::Seven => "7",
        Value::Eight => "8",
        Value::Nine => "9",
        Value::Ten => "T",
        Value::Jack => "J",
        Value::Queen => "Q",
        Value::King => "K",
        Value::Ace => "A",
    }
}

fn selector_matches(game: &Game, selector: &SelectorValue, card: &Card) -> bool {
    if card.enhancement == Some(Enhancement::Stone) {
        return false;
    }
    match selector {
        SelectorValue::Suit(suit) => game.matches_suit(card, *suit),
        SelectorValue::Value(value) => card.value == *value,
        SelectorValue::RankSuit(value, suit) => {
            card.value == *value && game.matches_suit(card, *suit)
        }
        SelectorValue::HandRank(_) => false,
    }
}

fn resolve_added_ids(added_ids: &[usize], offsets: &[usize]) -> MatrixResult<Vec<usize>> {
    offsets
        .iter()
        .map(|offset| {
            added_ids
                .get(*offset)
                .copied()
                .ok_or_else(|| format!("added card offset {offset} out of range").into())
        })
        .collect()
}

fn ids_to_indices(game: &Game, ids: &[usize]) -> MatrixResult<Vec<usize>> {
    let hand = game.available.cards();
    ids.iter()
        .map(|id| {
            hand.iter()
                .position(|card| card.id == *id)
                .ok_or_else(|| format!("card id {id} is not in hand").into())
        })
        .collect()
}

async fn play_and_check(bot: &BalatroBot, live: &mut Game, ids: &[usize]) -> MatrixResult<()> {
    let indices = ids_to_indices(live, ids)?;
    let hand = live.available.cards();
    let cards: Vec<Card> = indices.iter().map(|index| hand[*index]).collect();
    let prediction = live.calc_score_pure(&cards).ok_or("illegal exotic play")?;
    let before_score = live.score;
    let before_money = live.money;
    let after = bot.play_hand(&indices).await?;

    if !matches!(after.stage, Stage::PostBlind()) {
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
        if !score_ok || !money_ok {
            return Err(format!(
                "play mismatch: score {}..{} expected, got {}; money {:+} expected, got {:+}",
                prediction.min_score,
                prediction.max_score,
                actual_score,
                prediction.money_delta,
                actual_money
            )
            .into());
        }
    }

    *live = after;
    Ok(())
}

async fn execute_step(
    bot: &BalatroBot,
    step: &Step,
    live: &mut Game,
    sim: &mut Game,
    added_ids: &mut Vec<usize>,
) -> MatrixResult<()> {
    match step {
        Step::PlayAdded(offsets) => {
            let ids = resolve_added_ids(added_ids, offsets)?;
            play_and_check(bot, live, &ids).await?;
            sim.apply_live_action(LiveAction::Play(ids))?;
        }
        Step::PlayFirst => {
            let Some(card) = live.available.cards().first().copied() else {
                return Err("no cards in hand".into());
            };
            play_and_check(bot, live, &[card.id]).await?;
            sim.apply_live_action(LiveAction::Play(vec![card.id]))?;
        }
        Step::DiscardAdded(offsets) => {
            let ids = resolve_added_ids(added_ids, offsets)?;
            let indices = ids_to_indices(live, &ids)?;
            *live = bot.discard_hand(&indices).await?;
            sim.apply_live_action(LiveAction::Discard(ids))?;
        }
        Step::AddSelectorCards { key, count } => {
            let selector = live
                .jokers
                .iter()
                .find(|joker| joker.id() == *key)
                .and_then(|joker| joker.state().selector)
                .ok_or_else(|| format!("{key} has no live selector"))?;
            let keys: Vec<String> = match selector {
                SelectorValue::Suit(suit) => ["A", "K", "Q", "J", "9"]
                    .into_iter()
                    .take(*count)
                    .map(|rank| format!("{}_{rank}", suit_key(suit)))
                    .collect(),
                SelectorValue::Value(value) => ["H", "D", "C", "S"]
                    .into_iter()
                    .take(*count)
                    .map(|suit| format!("{suit}_{}", value_key(value)))
                    .collect(),
                SelectorValue::RankSuit(value, suit) => (0..*count)
                    .map(|_| format!("{}_{}", suit_key(suit), value_key(value)))
                    .collect(),
                SelectorValue::HandRank(_) => {
                    return Err(format!("{key} uses a hand-rank selector").into());
                }
            };
            for key in keys {
                *live = bot
                    .add(json!({ "key": key, "enhancement": "BONUS" }))
                    .await?;
                let mut added =
                    card_from_key(&key).ok_or_else(|| format!("invalid added card key {key}"))?;
                added.enhancement = Some(Enhancement::Bonus);
                let mut cards: Vec<(Card, bool)> = sim
                    .available
                    .cards()
                    .into_iter()
                    .map(|card| (card, false))
                    .collect();
                cards.push((added, false));
                sim.available = Available::from_cards(cards);
            }
        }
        Step::DiscardSelectorCards { key, count } => {
            let selector = live
                .jokers
                .iter()
                .find(|joker| joker.id() == *key)
                .and_then(|joker| joker.state().selector)
                .ok_or_else(|| format!("{key} has no live selector"))?;
            let hand = live.available.cards();
            let matching: Vec<(usize, usize)> = hand
                .iter()
                .enumerate()
                .filter(|(_, card)| selector_matches(live, &selector, card))
                .map(|(index, card)| (index, card.id))
                .take(*count)
                .collect();
            if matching.len() < *count {
                return Err(format!(
                    "{key} found {} matching cards, needed {count}",
                    matching.len()
                )
                .into());
            }
            let indices: Vec<usize> = matching.iter().map(|(index, _)| *index).collect();
            let sim_hand = sim.available.cards();
            let sim_matching: Vec<(usize, usize)> = sim_hand
                .iter()
                .enumerate()
                .filter(|(_, card)| selector_matches(sim, &selector, card))
                .map(|(index, card)| (index, card.id))
                .take(*count)
                .collect();
            if sim_matching.len() < *count {
                return Err(format!(
                    "{key} sim found {} matching cards, needed {count}",
                    sim_matching.len()
                )
                .into());
            }
            let sim_ids: Vec<usize> = sim_matching.iter().map(|(_, id)| *id).collect();
            *live = bot.discard_hand(&indices).await.map_err(|error| {
                format!(
                    "live discard failed: {error}; hand={:?}",
                    hand.iter().map(|card| card.id).collect::<Vec<_>>()
                )
            })?;
            sim.apply_live_action(LiveAction::Discard(sim_ids))
                .map_err(|error| format!("sim discard failed: {error}"))?;
        }
        Step::Set {
            money,
            chips,
            hands,
            discards,
        } => {
            let mut params = json!({});
            if let Some(value) = money {
                params["money"] = json!(value);
                sim.money = (*value).max(0) as usize;
                sim.debt = (-*value).max(0) as usize;
            }
            if let Some(value) = chips {
                params["chips"] = json!(value);
                sim.score = *value;
            }
            if let Some(value) = hands {
                params["hands"] = json!(value);
                sim.plays = *value;
            }
            if let Some(value) = discards {
                params["discards"] = json!(value);
                sim.discards_remaining = *value;
            }
            *live = bot.set(params).await?;
        }
        Step::ClearBlind => {
            let target = live.required_score();
            let Some(first) = live.available.cards().first().copied() else {
                return Err("no cards to clear the blind".into());
            };
            *live = bot
                .set(json!({
                    "money": 0,
                    "chips": target.saturating_sub(1),
                    "hands": 4,
                    "discards": 4,
                }))
                .await?;
            *live = bot.play_hand(&[0]).await?;
            sim.money = 0;
            sim.debt = 0;
            sim.score = target.saturating_sub(1);
            sim.plays = 4;
            sim.discards_remaining = 4;
            sim.apply_live_action(LiveAction::Play(vec![first.id]))?;
        }
        Step::CashOut => {
            *live = bot.cash_out().await?;
            sim.apply_live_action(LiveAction::CashOut)?;
        }
        Step::NextRound => {
            *live = bot.next_round().await?;
            sim.apply_live_action(LiveAction::NextRound)?;
        }
        Step::SelectBlind => {
            *live = bot.select_blind().await?;
            sim.apply_live_action(LiveAction::SelectNextBlind)?;
        }
        Step::SellJoker(index) => {
            *live = bot.sell_joker(*index).await?;
            sim.apply_live_action(LiveAction::SellJoker(*index))?;
        }
        Step::UseConsumable(index) => {
            *live = bot.use_consumable(*index, None).await?;
            sim.apply_live_action(LiveAction::UseConsumable(*index))?;
        }
        Step::Reroll => {
            *live = bot.reroll().await?;
            sim.apply_live_action(LiveAction::Reroll)?;
        }
        Step::SkipPack => {
            *live = bot.pack_skip().await?;
            sim.apply_live_action(LiveAction::SkipPack)?;
        }
        Step::Wait(ms) => {
            sleep(Duration::from_millis(*ms)).await;
        }
        Step::Refresh => {
            *live = bot.get_gamestate().await?;
        }
    }
    Ok(())
}

fn card_signature(card: &Card) -> String {
    format!(
        "{:?}|{:?}|{:?}|{:?}|{:?}|{}",
        card.value, card.suit, card.enhancement, card.edition, card.seal, card.bonus_chips
    )
}

fn card_multiset(game: &Game) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for card in game
        .available
        .cards()
        .into_iter()
        .chain(game.deck.cards())
        .chain(game.discarded.iter().copied())
    {
        *map.entry(card_signature(&card)).or_insert(0) += 1;
    }
    map
}

fn joker_rarity_counts(game: &Game) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for joker in &game.jokers {
        *map.entry(format!("{:?}", joker.rarity())).or_insert(0) += 1;
    }
    map
}

fn consumable_type_counts(game: &Game) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for consumable in game
        .consumables
        .iter()
        .chain(game.negative_consumables.iter())
    {
        *map.entry(consumable.type_label().to_string()).or_insert(0) += 1;
    }
    map
}

fn stone_count(game: &Game) -> usize {
    game.available
        .cards()
        .into_iter()
        .chain(game.deck.cards())
        .chain(game.discarded.iter().copied())
        .filter(|card| card.enhancement == Some(Enhancement::Stone))
        .count()
}

fn seal_count(game: &Game) -> usize {
    game.available
        .cards()
        .into_iter()
        .chain(game.deck.cards())
        .chain(game.discarded.iter().copied())
        .filter(|card| card.seal.is_some())
        .count()
}

fn diff_state(live: &Game, sim: &Game, policy: DiffPolicy) -> Vec<String> {
    let mut out = Vec::new();
    macro_rules! cmp {
        ($label:expr, $live:expr, $sim:expr) => {
            if $live != $sim {
                out.push(format!("{}: live {:?}, sim {:?}", $label, $live, $sim));
            }
        };
    }

    cmp!("money", live.money, sim.money);
    cmp!("debt", live.debt, sim.debt);
    if policy != DiffPolicy::Economy {
        cmp!("score", live.score, sim.score);
        cmp!("plays", live.plays, sim.plays);
        cmp!("discards", live.discards_remaining, sim.discards_remaining);
        cmp!(
            "blind",
            format!("{:?}", live.blind),
            format!("{:?}", sim.blind)
        );
    }
    cmp!(
        "stage",
        format!("{:?}", live.stage),
        format!("{:?}", sim.stage)
    );
    cmp!("round", live.round, sim.round);
    cmp!(
        "ante",
        format!("{:?}", live.ante_current),
        format!("{:?}", sim.ante_current)
    );
    cmp!(
        "boss",
        format!("{:?}", live.current_boss),
        format!("{:?}", sim.current_boss)
    );
    cmp!("joker_count", live.jokers.len(), sim.jokers.len());
    cmp!(
        "consumable_count",
        live.consumables.len() + live.negative_consumables.len(),
        sim.consumables.len() + sim.negative_consumables.len()
    );
    cmp!(
        "hand_count",
        live.available.cards().len(),
        sim.available.cards().len()
    );
    cmp!(
        "deck_count",
        live.deck.cards().len(),
        sim.deck.cards().len()
    );
    cmp!("discard_count", live.discarded.len(), sim.discarded.len());

    for rank in HandRank::iter() {
        cmp!(
            format!("hand_level[{rank:?}]"),
            live.planetarium.level(rank).level,
            sim.planetarium.level(rank).level
        );
    }

    if policy == DiffPolicy::Exact {
        cmp!("cards", card_multiset(live), card_multiset(sim));
        for (index, (live_joker, sim_joker)) in
            live.jokers.iter().zip(sim.jokers.iter()).enumerate()
        {
            cmp!(
                format!("joker[{index}].id"),
                live_joker.id(),
                sim_joker.id()
            );
            cmp!(
                format!("joker[{index}].edition"),
                format!("{:?}", live_joker.edition()),
                format!("{:?}", sim_joker.edition())
            );
            cmp!(
                format!("joker[{index}].stickers"),
                format!("{:?}", live_joker.stickers()),
                format!("{:?}", sim_joker.stickers())
            );
            cmp!(
                format!("joker[{index}].state"),
                format!("{:?}", live_joker.state()),
                format!("{:?}", sim_joker.state())
            );
            cmp!(
                format!("joker[{index}].sell"),
                live_joker.sell_value(),
                sim_joker.sell_value()
            );
        }
        let live_consumables: Vec<&str> = live
            .consumables
            .iter()
            .chain(live.negative_consumables.iter())
            .map(|consumable| consumable.id())
            .collect();
        let sim_consumables: Vec<&str> = sim
            .consumables
            .iter()
            .chain(sim.negative_consumables.iter())
            .map(|consumable| consumable.id())
            .collect();
        cmp!("consumables", live_consumables, sim_consumables);
    } else {
        cmp!(
            "joker_rarities",
            joker_rarity_counts(live),
            joker_rarity_counts(sim)
        );
        cmp!(
            "consumable_types",
            consumable_type_counts(live),
            consumable_type_counts(sim)
        );
        cmp!("stone_count", stone_count(live), stone_count(sim));
        cmp!("seal_count", seal_count(live), seal_count(sim));
    }

    out
}

async fn run_exotic(
    bot: &BalatroBot,
    scenario: &Scenario,
    mut live: Game,
    mut added_ids: Vec<usize>,
) -> MatrixResult<Row> {
    let before = Snapshot {
        money: live.money as i64,
        score: live.score,
        added_ids: added_ids.clone(),
    };
    let mut sim = live.clone();

    for (index, step) in scenario.steps.iter().enumerate() {
        if let Err(error) = execute_step(bot, step, &mut live, &mut sim, &mut added_ids).await {
            return Ok(Row {
                name: scenario.name.clone(),
                status: format!("ERROR: step {}: {error}", index + 1),
                prediction: None,
                actual_score: 0,
                actual_money: 0,
                detail: String::new(),
            });
        }
    }

    let mut failures = diff_state(&live, &sim, scenario.diff);
    for check in &scenario.checks {
        if let Err(error) = check.evaluate(&live, &before) {
            failures.push(format!("check: {error}"));
        }
    }

    let detail = if failures.is_empty() {
        format!("state matches ({:?})", scenario.diff)
    } else {
        failures.join("; ")
    };

    Ok(Row {
        name: scenario.name.clone(),
        status: if failures.is_empty() {
            "OK".to_string()
        } else {
            "FAIL".to_string()
        },
        prediction: None,
        actual_score: live.score as i64 - before.score as i64,
        actual_money: live.money as i64 - before.money,
        detail,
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
        "Client: vanilla Balatro, Red deck / White stake, \
         ante-8 small blind base save so test hands cannot clear.\n\n",
    );
    report.push_str(&format!("Base hand: {base_hand}\n\n"));

    let count = |prefix: &str| {
        rows.iter()
            .filter(|row| row.status.starts_with(prefix))
            .count()
    };
    let ok = count("OK");
    let fails = count("FAIL");
    let mismatches = count("MISMATCH") + count("MONEY_DIFF");
    let errors = count("ERROR");
    let cleared = count("CLEARED");
    let skips = count("SKIP");

    report.push_str("## Summary\n\n");
    report.push_str(&format!(
        "- scenarios: {}\n- OK: {}\n- FAIL: {}\n- mismatches: {}\n- errors: {}\n- cleared: {}\n- skipped: {}\n",
        rows.len(),
        ok,
        fails,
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
        report.push_str("| scenario | status | predicted score | actual | predicted $ | actual $ | triggers | detail |\n");
        report.push_str("| --- | --- | --- | --- | --- | --- | --- | --- |\n");
        for row in interesting {
            report.push_str(&format!(
                "| {} | {} | {} | {} | {} | {:+} | {} | {} |\n",
                row.name,
                row.status,
                format_score(row),
                row.actual_score,
                format_money(row),
                row.actual_money,
                format_triggers(row),
                if row.detail.is_empty() {
                    "-"
                } else {
                    &row.detail
                }
            ));
        }
        report.push('\n');
    }

    report.push_str("## All scenarios\n\n");
    report.push_str(
        "| scenario | status | predicted score | actual | predicted $ | actual $ | triggers | detail |\n",
    );
    report.push_str("| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for row in rows {
        report.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:+} | {} | {} |\n",
            row.name,
            row.status,
            format_score(row),
            row.actual_score,
            format_money(row),
            row.actual_money,
            format_triggers(row),
            if row.detail.is_empty() {
                "-"
            } else {
                &row.detail
            }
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
    let mut suite = Some(Suite::Score);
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
            "--suite" => {
                suite = match args.next().ok_or("--suite needs a value")?.as_str() {
                    "score" => Some(Suite::Score),
                    "exotic" => Some(Suite::Exotic),
                    "all" => None,
                    other => {
                        return Err(format!(
                            "unknown suite {other}; expected score, exotic, or all"
                        )
                        .into());
                    }
                };
            }
            "--help" | "-h" => {
                println!("matrix [--suite score|exotic|all] [--filter substring] [--limit N]");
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
            suite.is_none_or(|suite| scenario.suite == suite)
                && filter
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
                if !row.detail.is_empty() {
                    println!("      {}", row.detail);
                }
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
                    detail: String::new(),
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
