//! Joker scoring, roles, and lineup upgrade decisions.

use balatro_rs::{
    card::Edition,
    game::Game,
    joker::{Jokers, Rarity},
};

use super::shop::best_shop_joker_score;

/// Jokers below this score are not worth a shelf slot. This is only used to
/// keep deliberately downweighted Jokers out of the lineup; every ordinary
/// Joker scores well above it.
pub(crate) const MIN_JOKER_SCORE: i32 = 1;

/// How much better a shop Joker must be before a full lineup swaps its worst
/// Joker for it. The required margin grows with the current Joker's value so a
/// strong, synergistic Joker is not churned for a marginal upgrade.
const JOKER_UPGRADE_MARGIN: i32 = 30;

/// Above this score a current Joker counts as strong and needs a large upgrade
/// before it is worth selling.
const STRONG_JOKER_SCORE: i32 = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JokerRole {
    Copy,
    XMult,
    ScalingMult,
    FlatMult,
    Chips,
    Econ,
    Utility,
    Unusable,
}

pub(crate) fn upgrade_margin(worst_score: i32) -> i32 {
    if worst_score >= STRONG_JOKER_SCORE {
        // A top-tier Joker is only sold for an unmistakable upgrade.
        JOKER_UPGRADE_MARGIN * 2 + 20
    } else if worst_score >= 140 {
        JOKER_UPGRADE_MARGIN + 30
    } else {
        JOKER_UPGRADE_MARGIN
    }
}

pub(crate) fn worst_non_negative_joker(game: &Game) -> Option<(usize, i32)> {
    game.jokers
        .iter()
        .enumerate()
        .filter(|(_, joker)| joker.edition() != Edition::Negative)
        .map(|(index, joker)| (index, joker_score(&game, joker)))
        .min_by_key(|(index, score)| (*score, *index))
}

/// Unusable Jokers (DNA/Trading Card until Setup intents exist) are worth
/// selling even without a shop replacement: an empty slot can be filled by a
/// future shop, a pack, or Judgement.
pub(crate) fn unusable_joker_index(game: &Game) -> Option<usize> {
    game.jokers
        .iter()
        .enumerate()
        .filter(|(_, joker)| {
            joker.edition() != Edition::Negative && joker_score(&game, joker) < MIN_JOKER_SCORE
        })
        .min_by_key(|(index, joker)| (joker_score(&game, joker), *index))
        .map(|(index, _)| index)
}

/// When Joker slots are full, return the worst Joker to sell for a clearly
/// better affordable shop Joker. The next shop step buys the replacement.
pub(crate) fn joker_upgrade_sell(game: &Game, floor: usize) -> Option<usize> {
    if game.jokers.len() < game.joker_slots() {
        return None;
    }
    let (shop_score, _) = best_shop_joker_score(game, floor)?;
    let (worst_index, worst_score) = worst_non_negative_joker(game)?;
    (shop_score >= worst_score + upgrade_margin(worst_score)).then_some(worst_index)
}

pub(crate) fn has_joker(game: &Game, id: &str) -> bool {
    game.jokers.iter().any(|joker| joker.id() == id)
}

fn joker_role(id: &str) -> JokerRole {
    match id {
        "j_blueprint" | "j_brainstorm" => JokerRole::Copy,

        // Reliable xMult & scaling xMult
        "j_cavendish" | "j_card_sharp" | "j_blackboard" | "j_hologram" | "j_constellation"
        | "j_triboulet" | "j_yorick" | "j_photograph" | "j_ramen" | "j_acrobat"
        | "j_drivers_license" | "j_duo" | "j_trio" | "j_family" | "j_order" | "j_tribe"
        | "j_throwback" | "j_baseball" | "j_stencil" | "j_campfire" | "j_lucky_cat"
        | "j_steel_joker" | "j_glass" | "j_ancient" | "j_hit_the_road" | "j_loyalty_card" => {
            JokerRole::XMult
        }

        // Scaling +Mult
        "j_green_joker" | "j_spare_trousers" | "j_ride_the_bus" | "j_red_card" | "j_supernova"
        | "j_flash" | "j_fortune_teller" | "j_bootstraps" | "j_swashbuckler" => {
            JokerRole::ScalingMult
        }

        // Flat +Mult
        "j_gros_michel" | "j_abstract" | "j_half" | "j_mystic_summit" | "j_fibonacci"
        | "j_even_steven" | "j_scholar" | "j_popcorn" | "j_smiley" | "j_misprint"
        | "j_raised_fist" | "j_onyx_agate" | "j_bloodstone" | "j_shoot_the_moon" => {
            JokerRole::FlatMult
        }

        // +Chips
        "j_stuntman" | "j_bull" | "j_wee" | "j_runner" | "j_square" | "j_castle"
        | "j_blue_joker" | "j_banner" | "j_scary_face" | "j_odd_todd" | "j_ice_cream"
        | "j_arrowhead" => JokerRole::Chips,

        // Economy
        "j_rocket" | "j_golden" | "j_to_the_moon" | "j_cloud_9" | "j_mail" | "j_business"
        | "j_egg" | "j_midas_mask" | "j_reserved_parking" | "j_delayed_grat" | "j_rough_gem" => {
            JokerRole::Econ
        }

        // Traps / unsupported by current micro planner
        "j_dna" | "j_trading" | "j_ceremonial" | "j_madness" | "j_obelisk" => JokerRole::Unusable,

        _ => JokerRole::Utility,
    }
}

fn joker_base_score(id: &str) -> i32 {
    match id {
        // S-tier: run-winning engines and unconditional xMult
        "j_blueprint" | "j_brainstorm" | "j_cavendish" | "j_triboulet" | "j_yorick"
        | "j_hologram" | "j_constellation" => 220,

        // A-tier: strong xMult, top scaling, and elite retriggers
        "j_card_sharp" | "j_blackboard" | "j_photograph" | "j_hanging_chad" | "j_duo"
        | "j_trio" | "j_family" | "j_drivers_license" | "j_green_joker" | "j_spare_trousers"
        | "j_ride_the_bus" | "j_supernova" | "j_bull" | "j_stuntman" => 175,

        // B-tier: solid scaling, reliable econ, and strong early carries
        "j_ramen" | "j_acrobat" | "j_order" | "j_tribe" | "j_throwback" | "j_baseball"
        | "j_flash" | "j_fortune_teller" | "j_bootstraps" | "j_red_card" | "j_rocket"
        | "j_golden" | "j_to_the_moon" | "j_mail" | "j_cloud_9" | "j_gros_michel"
        | "j_abstract" | "j_fibonacci" | "j_half" | "j_wee" | "j_runner" | "j_riff_raff" => 140,

        // C-tier: decent early/mid-game or conditional/deck-dependent xMult
        "j_business" | "j_egg" | "j_midas_mask" | "j_scary_face" | "j_odd_todd"
        | "j_even_steven" | "j_scholar" | "j_banner" | "j_mystic_summit" | "j_blue_joker"
        | "j_square" | "j_popcorn" | "j_ice_cream" | "j_swashbuckler" | "j_campfire"
        | "j_ancient" | "j_steel_joker" | "j_lucky_cat" | "j_glass" | "j_loyalty_card"
        | "j_hit_the_road" | "j_stencil" => 105,

        // not harmful but not that useful
        "j_credit_card" => 0,

        // Unusable / actively harmful without dedicated micro support
        "j_dna" | "j_trading" | "j_ceremonial" | "j_madness" | "j_obelisk" => -125,

        _ => 65,
    }
}

/// Adjustment for a Joker's per-instance runtime state.
///
/// Shop offers are not initialized until purchase (`counter == 0`), so a zero
/// counter means "fresh offer" and must not be read as a spent decaying Joker.
/// Owned decaying Jokers drop sharply as they run out; scaling Jokers gain
/// value as they accumulate.
pub(crate) fn joker_state_adj(joker: &Jokers) -> i32 {
    match joker {
        // Decaying Jokers: tank their score once they are mostly spent.
        Jokers::IceCream(ice_cream) => match ice_cream.state.counter {
            chips if chips <= 0.0 => 0, // fresh shop offer
            chips if chips <= 35.0 => -90,
            chips if chips <= 60.0 => -40,
            _ => 0,
        },
        Jokers::Popcorn(popcorn) => match popcorn.state.counter {
            mult if mult <= 0.0 => 0,
            mult if mult <= 8.0 => -85,
            mult if mult <= 12.0 => -35,
            _ => 0,
        },
        Jokers::Ramen(ramen) => match ramen.state.counter {
            x_mult if x_mult <= 0.0 => 0,
            x_mult if x_mult <= 1.10 => -85,
            x_mult if x_mult <= 1.30 => -35,
            _ => 0,
        },
        Jokers::Seltzer(seltzer) => match seltzer.state.counter {
            hands if hands <= 0.0 => 0,
            hands if hands <= 1.0 => -70,
            hands if hands <= 3.0 => -30,
            _ => 0,
        },
        Jokers::TurtleBean(bean) => match bean.state.counter {
            hands if hands <= 0.0 => 0,
            hands if hands <= 1.0 => -30,
            hands if hands <= 2.0 => -15,
            _ => 0,
        },
        // Scaling Jokers: protect accumulated value from a fresh replacement.
        Jokers::Hologram(hologram) => ((hologram.state.counter - 1.0).max(0.0) * 80.0) as i32,
        Jokers::Constellation(constellation) => {
            ((constellation.state.counter - 1.0).max(0.0) * 100.0) as i32
        }
        Jokers::FortuneTeller(fortune) => (fortune.state.counter.clamp(0.0, 40.0) * 3.0) as i32,
        Jokers::GreenJoker(green) => (green.state.counter.clamp(0.0, 40.0) * 3.0) as i32,
        Jokers::SpareTrousers(trousers) => (trousers.state.counter.clamp(0.0, 40.0) * 3.0) as i32,
        Jokers::FlashCard(flash) => (flash.state.counter.clamp(0.0, 20.0) * 4.0) as i32,
        Jokers::RedCard(red) => (red.state.counter.clamp(0.0, 20.0) * 3.0) as i32,
        Jokers::LuckyCat(cat) => ((cat.state.counter - 1.0).max(0.0) * 100.0) as i32,
        Jokers::Campfire(campfire) => ((campfire.state.counter - 1.0).max(0.0) * 100.0) as i32,
        Jokers::GlassJoker(glass) => ((glass.state.counter - 1.0).max(0.0) * 60.0) as i32,
        Jokers::Vampire(vampire) => ((vampire.state.counter - 1.0).max(0.0) * 100.0) as i32,
        Jokers::Madness(madness) => ((madness.state.counter - 1.0).max(0.0) * 80.0) as i32,
        _ => 0,
    }
}

fn edition_bonus(edition: Edition) -> i32 {
    match edition {
        Edition::Negative => 120,   // Free slot: almost always worth taking
        Edition::Polychrome => 85,  // Unconditional x1.5 Mult
        Edition::Holographic => 45, // +10 Mult
        Edition::Foil => 25,        // +50 Chips
        _ => 0,
    }
}

#[rustfmt::skip]
pub(crate) fn joker_score(game: &Game, joker: &Jokers) -> i32 {
    let id = joker.id();
    let base = joker_base_score(id);
    if base < MIN_JOKER_SCORE {
        return base;
    }

    let role = joker_role(id);

    // Count roles among *other* owned Jokers (pointer check avoids double-counting
    // when scoring a Joker that is already in `game.jokers`).
    let mut flat_mults = 0;
    let mut scaling_mults = 0;
    let mut chips = 0;
    let mut x_mults = 0;
    let mut econs = 0;
    let mut has_photo = false;
    let mut has_chad = false;

    for owned in &game.jokers {
        if std::ptr::eq(owned, joker) {
            continue;
        }
        match joker_role(owned.id()) {
            JokerRole::FlatMult => flat_mults += 1,
            JokerRole::ScalingMult => scaling_mults += 1,
            JokerRole::Chips => chips += 1,
            JokerRole::XMult => x_mults += 1,
            JokerRole::Econ => econs += 1,
            _ => {}
        }
        if owned.id() == "j_photograph" {
            has_photo = true;
        }
        if owned.id() == "j_hanging_chad" {
            has_chad = true;
        }
    }

    let total_mult_sources = flat_mults + scaling_mults;

    // Balance the lineup: reward missing core roles, penalize stacking redundant ones.
    let role_adj = match role {
        JokerRole::FlatMult => match total_mult_sources {
            0 => 45,
            1 => 10,
            _ => -35,
        },
        JokerRole::ScalingMult => match total_mult_sources {
            0 => 50,
            1 => 20,
            _ => -15,
        },
        JokerRole::Chips => match chips {
            0 => 35,
            1 => 0,
            _ => -30,
        },
        JokerRole::XMult => {
            if total_mult_sources > 0 {
                35 // xMult shines once you have +Mult to multiply
            } else {
                -15 // Don't starve early blinds of base +Mult
            }
        }
        JokerRole::Econ => match econs {
            0 => 35,
            1 => -10,
            _ => -45,
        },
        JokerRole::Copy => {
            // Blueprint/Brainstorm are best when there's already a strong target.
            if x_mults > 0 || total_mult_sources > 0 {
                40
            } else {
                0
            }
        }
        JokerRole::Utility | JokerRole::Unusable => 0,
    };

    // Specific synergies and anti-synergies.
    let mut synergy_adj = 0;
    if id == "j_gros_michel" && !game.gros_michel_extinct {
        // Destroying Gros Michel is the only way to unlock Cavendish (x3
        // Mult), so the teacher should buy it and keep it in the lineup.
        synergy_adj += 80;
    }
    if (id == "j_photograph" && has_chad) || (id == "j_hanging_chad" && has_photo) {
        synergy_adj += 80; // Photochad is an instant run-winner
    }
    if id == "j_stencil" {
        let other_slots_used = game
            .jokers
            .iter()
            .filter(|o| !std::ptr::eq(*o, joker) && o.edition() != Edition::Negative)
            .count() as i32;
        let empty = (game.joker_slots() as i32 - other_slots_used - 1).max(0);
        synergy_adj += empty * 35 - other_slots_used * 25;
    }

    if id == "j_credit_card" {
      let money = game.money as f32;
      synergy_adj -= (-6.25 * money + 50.0) as i32;
    }

    // Ride the Bus keeps its streak in game-level state rather than JokerState.
    if id == "j_ride_the_bus" {
        synergy_adj += (game.consecutive_hands_without_face_card().min(40) as i32) * 3;
    }

    let rarity = match joker.rarity() {
        Rarity::Legendary => 25,
        Rarity::Rare => 15,
        Rarity::Uncommon => 8,
        Rarity::Common => 0,
    };

    base + role_adj
        + synergy_adj
        + edition_bonus(joker.edition())
        + rarity
        + joker_state_adj(joker)
}

pub(crate) fn joker_fits(game: &Game, joker: &Jokers) -> bool {
    // Negative Jokers raise the slot cap before the capacity check.
    joker.edition() == Edition::Negative || game.jokers.len() < game.joker_slots()
}
