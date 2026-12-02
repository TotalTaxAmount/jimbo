//! Stable string keys for stages, cards, and packs.

use balatro_rs::{
    card::{Edition, Enhancement, Seal, Suit, Value},
    pack::PackSize,
    stage::{Blind, Stage},
};

pub(super) fn stage_key(stage: &Stage) -> &'static str {
    match stage {
        Stage::PreBlind() => "pre_blind",
        Stage::Blind(_) => "blind",
        Stage::PostBlind() => "post_blind",
        Stage::Shop() => "shop",
        Stage::PackOpen() => "pack_open",
        Stage::TarotHand(_) => "tarot_hand",
        Stage::SpectralHand(_) => "spectral_hand",
        Stage::End(_) => "end",
    }
}

pub fn blind_key(blind: Blind) -> &'static str {
    match blind {
        Blind::Small => "small",
        Blind::Big => "big",
        Blind::Boss => "boss",
    }
}

pub(super) fn value_key(value: Value) -> &'static str {
    match value {
        Value::Two => "two",
        Value::Three => "three",
        Value::Four => "four",
        Value::Five => "five",
        Value::Six => "six",
        Value::Seven => "seven",
        Value::Eight => "eight",
        Value::Nine => "nine",
        Value::Ten => "ten",
        Value::Jack => "jack",
        Value::Queen => "queen",
        Value::King => "king",
        Value::Ace => "ace",
    }
}

pub(super) fn suit_key(suit: Suit) -> &'static str {
    match suit {
        Suit::Spade => "spade",
        Suit::Club => "club",
        Suit::Heart => "heart",
        Suit::Diamond => "diamond",
    }
}

pub(super) fn enhancement_key(enhancement: Option<Enhancement>) -> &'static str {
    match enhancement {
        None => "none",
        Some(Enhancement::Bonus) => "bonus",
        Some(Enhancement::Mult) => "mult",
        Some(Enhancement::Wild) => "wild",
        Some(Enhancement::Glass) => "glass",
        Some(Enhancement::Steel) => "steel",
        Some(Enhancement::Stone) => "stone",
        Some(Enhancement::Gold) => "gold",
        Some(Enhancement::Lucky) => "lucky",
    }
}

pub(super) fn edition_key(edition: Edition) -> &'static str {
    match edition {
        Edition::Base => "base",
        Edition::Foil => "foil",
        Edition::Holographic => "holographic",
        Edition::Polychrome => "polychrome",
        Edition::Negative => "negative",
    }
}

pub(super) fn seal_key(seal: Option<Seal>) -> &'static str {
    match seal {
        None => "none",
        Some(Seal::Gold) => "gold",
        Some(Seal::Red) => "red",
        Some(Seal::Blue) => "blue",
        Some(Seal::Purple) => "purple",
    }
}

pub(super) fn pack_category_key(category: balatro_rs::pack::PackCategory) -> &'static str {
    category.id()
}

pub(super) fn pack_size_key(size: PackSize) -> &'static str {
    size.id()
}

pub(super) fn pack_key(pack: &balatro_rs::pack::Pack) -> String {
    format!(
        "p_{}_{}",
        pack_category_key(pack.category),
        pack_size_key(pack.size)
    )
}
