//! Booster-pack offer and open-pack observation import helpers.

use balatro_rs::{
    consumable::Consumable,
    game::Game,
    pack::{OpenPackState, Pack, PackCategory, PackContent, PackSize},
    shop::PackOffer,
};
use log::warn;
use serde::Deserialize;

use super::cards::{parse_consumable, parse_playing_card};
use super::gamestate::{CardInfo, GameState};
use super::jokers::parse_joker;

/// The booster pack currently open, as recorded when the client opened it.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct BoosterInfo {
    /// Save id, e.g. `p_arcana_mega_1`.
    pub key: Option<String>,
    /// Display name, e.g. `Mega Arcana Pack`.
    pub name: Option<String>,
    /// Number of cards in the pack (`ability.extra`).
    pub size: Option<usize>,
}

/// Booster pack center keys are `p_<category>_<size>_<variant>`.
fn pack_kind(key: &str) -> Option<(PackCategory, PackSize)> {
    let rest = key.strip_prefix("p_")?;
    let mut parts = rest.split('_');
    let category = match parts.next()? {
        "arcana" => PackCategory::Arcana,
        "buffoon" => PackCategory::Buffoon,
        "celestial" => PackCategory::Celestial,
        "standard" => PackCategory::Standard,
        "spectral" => PackCategory::Spectral,
        _ => return None,
    };
    let size = match parts.next()? {
        "normal" => PackSize::Normal,
        "jumbo" => PackSize::Jumbo,
        "mega" => PackSize::Mega,
        _ => return None,
    };
    Some((category, size))
}

pub(super) fn import_pack_offer(game: &mut Game, info: &CardInfo, client_index: usize) {
    let Some((category, size)) = pack_kind(&info.key) else {
        warn!("unknown shop pack key {}", info.key);
        return;
    };
    let cost = info.cost.buy.max(0) as usize;
    let pack = Pack {
        category,
        size,
        // Shelf packs hide their contents until bought/opened.
        contents: Vec::new(),
    };
    game.shop
        .packs
        .push(PackOffer::with_cost(pack, cost, cost == 0).at_client_index(client_index));
}

fn pack_content(info: &CardInfo) -> Option<PackContent> {
    match info.set.as_str() {
        "JOKER" => parse_joker(info).map(PackContent::Joker),
        "TAROT" | "PLANET" | "SPECTRAL" => match parse_consumable(info)? {
            Consumable::Tarot(tarot) => Some(PackContent::Tarot(tarot)),
            Consumable::Planet(planet) => Some(PackContent::Planet(planet)),
            Consumable::Spectral(spectral) => Some(PackContent::Spectral(spectral)),
        },
        "DEFAULT" | "ENHANCED" => parse_playing_card(info).map(PackContent::PlayingCard),
        other => {
            warn!("unknown pack card set {other} for key {}", info.key);
            None
        }
    }
}

/// Import the contents of an open booster (`SMODS_BOOSTER_OPENED`).
///
/// The client exposes the picks-remaining counter as `G.GAME.pack_choices`
/// (Mega packs start at 2 and decrement after each pick) and the content count
/// as `G.GAME.pack_size`. When the client also records which booster was
/// opened, its key supplies the exact size. Older clients expose neither, so
/// the import falls back to the conservative single pick; a Mega pack then
/// reports one pick and the caller must re-read the gamestate after the first
/// pick instead of trusting `picks_remaining` alone.
///
/// Target requirements (hand-touching Tarots/Spectrals) are carried by the
/// imported `Consumable` variants and enforced by the normal pack-pick flow;
/// the client requires target indices for those cards.
pub(super) fn import_open_pack(game: &mut Game, obs: &GameState) {
    if obs.pack.cards.is_empty() {
        return;
    }
    let contents: Vec<PackContent> = obs.pack.cards.iter().filter_map(pack_content).collect();
    if contents.is_empty() {
        return;
    }

    let booster = obs
        .pack
        .booster
        .as_ref()
        .and_then(|booster| booster.key.as_deref())
        .and_then(pack_kind);
    // `G.GAME.pack_choices` is authoritative; without it, a known Mega
    // booster still implies two picks, otherwise stay conservative.
    let picks_remaining = obs
        .pack
        .pack_choices
        .filter(|picks| *picks > 0)
        .unwrap_or_else(|| {
            if booster.map(|(_, size)| size) == Some(PackSize::Mega) {
                2
            } else {
                1
            }
        });
    let category = booster
        .map(|(category, _)| category)
        .or_else(|| contents.first().map(pack_category));
    let item = category
        .map(pack_item_label)
        .unwrap_or("cards to choose from");
    let description = format!("Choose {picks_remaining} of {} {item}", contents.len());

    game.open_pack = Some(OpenPackState {
        contents,
        picks_remaining,
        description,
    });
}

fn pack_category(content: &PackContent) -> PackCategory {
    match content {
        PackContent::Tarot(_) => PackCategory::Arcana,
        PackContent::Joker(_) => PackCategory::Buffoon,
        PackContent::Planet(_) => PackCategory::Celestial,
        PackContent::PlayingCard(_) => PackCategory::Standard,
        PackContent::Spectral(_) => PackCategory::Spectral,
    }
}

/// The item wording `Pack::description` uses for each category.
fn pack_item_label(category: PackCategory) -> &'static str {
    match category {
        PackCategory::Arcana => "Tarot cards to use immediately",
        PackCategory::Celestial => "Planet cards to use immediately",
        PackCategory::Buffoon => "Jokers",
        PackCategory::Standard => "Playing Cards to add to your deck",
        PackCategory::Spectral => "Spectral cards to use immediately",
    }
}
