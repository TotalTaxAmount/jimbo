//! Shop and open-pack observation records and their constructors.

use balatro_rs::{
    card::Card, consumable::Consumable, game::Game, joker::Jokers, pack::PackContent,
    shop::ShopOffer,
};
use serde::{Deserialize, Serialize};

use super::cards::{
    CardObs, JokerStateObs, StickersObs, card_display_key, card_obs, joker_state_obs,
};
use super::convert::{edition_key, pack_category_key, pack_key, pack_size_key};

/// Current shop shelf.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShopObs {
    pub jokers: Vec<ShopOfferObs>,
    pub consumables: Vec<ShopOfferObs>,
    pub vouchers: Vec<ShopOfferObs>,
    pub playing_cards: Vec<ShopOfferObs>,
    pub packs: Vec<ShopOfferObs>,
}

/// One shelf offer, with the fields a purchase decision needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShopOfferObs {
    pub index: usize,
    pub key: String,
    pub name: String,
    pub listed_cost: usize,
    pub effective_cost: usize,
    pub free: bool,
    pub affordable: bool,
    pub details: ShopOfferDetails,
}

/// Type-specific shop offer details.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShopOfferDetails {
    Joker {
        rarity: String,
        edition: String,
        stickers: StickersObs,
        state: JokerStateObs,
        cost: usize,
    },
    Consumable {
        consumable_kind: String,
        min_targets: usize,
        max_targets: usize,
    },
    Voucher {
        owned: bool,
    },
    PlayingCard {
        card: CardObs,
    },
    Pack {
        category: String,
        size: String,
        picks_allowed: usize,
    },
}

impl ShopObs {
    pub(super) fn from_game(game: &Game) -> Self {
        let discount = game.vouchers.discount_pct();
        Self {
            jokers: game
                .shop
                .jokers
                .iter()
                .enumerate()
                .map(|(index, offer)| joker_offer_obs(game, index, offer, discount))
                .collect(),
            consumables: game
                .shop
                .consumables
                .iter()
                .enumerate()
                .map(|(index, offer)| consumable_offer_obs(game, index, offer, discount))
                .collect(),
            vouchers: game
                .shop
                .vouchers
                .iter()
                .enumerate()
                .map(|(index, offer)| voucher_offer_obs(game, index, offer))
                .collect(),
            playing_cards: game
                .shop
                .cards
                .iter()
                .enumerate()
                .map(|(index, offer)| card_offer_obs(game, index, offer, discount))
                .collect(),
            packs: game
                .shop
                .packs
                .iter()
                .enumerate()
                .map(|(index, offer)| pack_offer_obs(game, index, offer, discount))
                .collect(),
        }
    }
}

/// The currently open pack. Contents are visible only here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenPackObs {
    pub description: String,
    pub picks_remaining: usize,
    pub contents: Vec<PackContentObs>,
}

/// One visible pack content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackContentObs {
    pub index: usize,
    pub key: String,
    pub name: String,
    pub kind: String,
    pub min_targets: usize,
    pub max_targets: usize,
    pub card: Option<CardObs>,
}

fn joker_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<Jokers>,
    discount: usize,
) -> ShopOfferObs {
    let cost = offer.effective_cost(discount);
    let stickers = offer.item.stickers();
    ShopOfferObs {
        index,
        key: offer.item.id().to_string(),
        name: offer.item.name().to_string(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: affordable(game, cost),
        details: ShopOfferDetails::Joker {
            rarity: format!("{:?}", offer.item.rarity()).to_lowercase(),
            edition: edition_key(offer.item.edition()).to_string(),
            stickers: StickersObs {
                eternal: stickers.eternal,
                perishable: stickers.perishable,
                rental: stickers.rental,
            },
            state: joker_state_obs(offer.item.state()),
            cost: offer.item.cost(),
        },
    }
}

fn consumable_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<Consumable>,
    discount: usize,
) -> ShopOfferObs {
    let cost = offer.effective_cost(discount);
    let (min_targets, max_targets) = match &offer.item {
        Consumable::Planet(_) => (0, 0),
        Consumable::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets()),
        Consumable::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets()),
    };
    ShopOfferObs {
        index,
        key: offer.item.id().to_string(),
        name: offer.item.name().to_string(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: affordable(game, cost),
        details: ShopOfferDetails::Consumable {
            consumable_kind: offer.item.type_label().to_string(),
            min_targets,
            max_targets,
        },
    }
}

fn voucher_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<balatro_rs::voucher::Voucher>,
) -> ShopOfferObs {
    // Vouchers are never discounted, and cannot be bought into debt.
    let cost = offer.effective_cost(0);
    ShopOfferObs {
        index,
        key: offer.item.id().to_string(),
        name: offer.item.name().to_string(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: !offer.owned && cost <= game.money,
        details: ShopOfferDetails::Voucher { owned: offer.owned },
    }
}

fn card_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<Card>,
    discount: usize,
) -> ShopOfferObs {
    let cost = offer.effective_cost(discount);
    ShopOfferObs {
        index,
        key: "playing_card".to_string(),
        name: offer.item.to_string(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: affordable(game, cost),
        details: ShopOfferDetails::PlayingCard {
            card: card_obs(index, &offer.item, false, false),
        },
    }
}

fn pack_offer_obs(
    game: &Game,
    index: usize,
    offer: &ShopOffer<balatro_rs::pack::Pack>,
    discount: usize,
) -> ShopOfferObs {
    let cost = offer.effective_cost(discount);
    ShopOfferObs {
        index,
        key: pack_key(&offer.item),
        name: offer.item.description(),
        listed_cost: offer.cost,
        effective_cost: cost,
        free: offer.free,
        affordable: affordable(game, cost),
        details: ShopOfferDetails::Pack {
            category: pack_category_key(offer.item.category).to_string(),
            size: pack_size_key(offer.item.size).to_string(),
            picks_allowed: offer.item.picks_allowed(),
        },
    }
}

pub(super) fn pack_content_obs(index: usize, content: &PackContent) -> PackContentObs {
    let (min_targets, max_targets, card) = match content {
        PackContent::Tarot(tarot) => (tarot.min_targets(), tarot.max_targets(), None),
        PackContent::Spectral(spectral) => (spectral.min_targets(), spectral.max_targets(), None),
        PackContent::PlayingCard(card) => (0, 0, Some(card_obs(index, card, false, false))),
        PackContent::Planet(_) | PackContent::Joker(_) => (0, 0, None),
    };
    let key = match content {
        PackContent::Tarot(tarot) => tarot.id().to_string(),
        PackContent::Spectral(spectral) => spectral.id().to_string(),
        PackContent::Planet(planet) => planet.id().to_string(),
        PackContent::Joker(joker) => joker.id().to_string(),
        PackContent::PlayingCard(card) => format!("card:{}", card_display_key(card)),
    };
    PackContentObs {
        index,
        key,
        name: content.name(),
        kind: content.type_label().to_string(),
        min_targets,
        max_targets,
        card,
    }
}

fn affordable(game: &Game, cost: usize) -> bool {
    if cost <= game.money {
        return true;
    }
    let shortfall = (cost - game.money) as i64;
    (game.debt as i64 + shortfall) <= game.credit_limit()
}
