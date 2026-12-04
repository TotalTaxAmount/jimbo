//! Policy decision tests, grouped by concern.

use balatro_rs::{
    available::Available,
    card::{Card, Edition, Seal, Suit, Value},
    config::Config,
    consumable::Consumable,
    deck::Deck,
    game::Game,
    joker::{
        AbstractJoker, Baron, Blueprint, Constellation, Dna, FortuneTeller, GreenJoker, GrosMichel,
        Hologram, IceCream, Jokers, Popcorn, RiffRaff, SpareTrousers, TheJoker, Throwback,
        TradingCard,
    },
    pack::{OpenPackState, Pack, PackCategory, PackContent, PackSize},
    planet::Planets,
    rank::HandRank,
    shop::ShopOffer,
    spectral::Spectral,
    stage::{Blind, Stage},
    tarot::Tarot,
    voucher::{Voucher, Vouchers},
};

use crate::MacroAction;
use crate::test_support::shop_game;

use super::*;

mod consumables;
mod evaluation;
mod jokers;
mod packs;
mod shop;
mod suits;
mod support;
mod threats;

/// Re-exported so the feature modules can pull the helpers in with `use super::*`.
use self::support::*;
