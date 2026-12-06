//! Joker scoring, roles, and lineup upgrade decisions.

use balatro_rs::{
    card::{Edition, Suit},
    game::Game,
    joker::{Jokers, Rarity},
    rank::HandRank,
};
use balatro_types::Ante;

use super::evaluation::{
    BuildEstimate, COVERAGE_UPGRADE_MARGIN, COVERAGE_WEIGHT, EvalContext, MAX_COVERAGE_ADJ,
    evaluate_cached,
};
use super::shop::{T61_OPENING_ROLES, affordable};
use super::suits::{
    ALL_PLANETS, hand_contains, hand_share, hand_trigger_share, primary_hand, suit_share,
    total_plays,
};

/// Jokers below this score are not worth a shelf slot.
pub(crate) const MIN_JOKER_SCORE: i32 = 1;

/// Required heuristic lineup gain for a replacement; protects strong Jokers.
const JOKER_UPGRADE_MARGIN: i32 = 15;

/// Above this score a current Joker counts as strong.
const STRONG_JOKER_SCORE: i32 = 200;

pub(crate) fn upgrade_margin(worst_score: i32) -> i32 {
    if worst_score >= STRONG_JOKER_SCORE {
        JOKER_UPGRADE_MARGIN * 2 + 10
    } else if worst_score >= 140 {
        JOKER_UPGRADE_MARGIN + 10
    } else {
        JOKER_UPGRADE_MARGIN
    }
}

/// Plays needed before an off-focus hand-type Joker is treated as dead weight.
const FOCUS_EVIDENCE_PLAYS: i32 = 6;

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

pub(crate) fn worst_non_negative_joker(game: &Game) -> Option<(usize, i32)> {
    game.jokers
        .iter()
        .enumerate()
        .filter(|(_, joker)| joker.edition() != Edition::Negative && !joker.stickers().eternal)
        .map(|(index, joker)| (index, joker_score(game, joker)))
        .min_by_key(|(index, score)| (*score, *index))
}

/// Trap Jokers (DNA/Trading Card/... until micro support exists) are sold even
/// without a shop replacement. Decided on the *base* score so that a normal
/// Joker that is merely off-focus is only replaced by an upgrade, never sold
/// into an empty slot.
pub(crate) fn unusable_joker_index(game: &Game) -> Option<usize> {
    game.jokers
        .iter()
        .enumerate()
        .filter(|(_, joker)| {
            joker.edition() != Edition::Negative
                && !joker.stickers().eternal
                && joker_base_score(joker.id()) < MIN_JOKER_SCORE
        })
        .min_by_key(|(index, joker)| (joker_score(game, joker), *index))
        .map(|(index, _)| index)
}

/// Best improving shelf replacement, valued against the whole heuristic lineup.
/// A Negative offer never needs a sale. Account for the sale proceeds.
pub(crate) fn joker_upgrade_sell(game: &Game, floor: usize) -> Option<usize> {
    if game.jokers.len() < game.joker_slots() || game.shop.jokers.is_empty() {
        return None;
    }
    let before: Vec<&Jokers> = game.jokers.iter().collect();
    let baseline = lineup_score(game, &before);
    let ctx = EvalContext::new(game);
    let build_before = evaluate_cached(game, &game.jokers, game.money, &[], &ctx);
    let discount = game.vouchers.discount_pct();
    let mut best: Option<(f64, usize, usize)> = None;
    for (old_index, old) in game.jokers.iter().enumerate() {
        if old.edition() == Edition::Negative || old.stickers().eternal {
            continue;
        }
        let cash = game.money.saturating_add(old.sell_value());
        let margin = upgrade_margin(joker_score(game, old));
        let mut after: Vec<&Jokers> = before
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(i, joker)| (i != old_index).then_some(joker))
            .collect();
        for (offer_index, offer) in game.shop.jokers.iter().enumerate() {
            let new = &offer.item;
            let cost = offer.effective_cost(discount);
            if joker_fits(game, new)
                || joker_base_score(new.id()) < MIN_JOKER_SCORE
                || !affordable(cost, cash, floor)
            {
                continue;
            }
            after.push(new);
            let tier_gain = lineup_score(game, &after) - baseline;
            let mut fresh = vec![false; after.len()];
            if let Some(last) = fresh.last_mut() {
                *last = true;
            }
            let coverage_adj = coverage_adj_cached(
                game,
                &after,
                cash.saturating_sub(cost),
                &fresh,
                &ctx,
                &build_before,
            );
            after.pop();
            let utility = tier_gain as f64 + coverage_adj;
            let net = utility - cost.min(20) as f64;
            let tier_ok = tier_gain >= margin;
            let coverage_ok = coverage_adj >= COVERAGE_UPGRADE_MARGIN;
            let better = best
                .as_ref()
                .is_none_or(|(best_net, best_old, best_offer)| {
                    net > *best_net
                        || (net == *best_net && (old_index, offer_index) < (*best_old, *best_offer))
                });
            // Never trade away substantial immediate coverage for tier points
            // when the baseline is already fragile.
            let safe = build_before.coverage >= 1.2 || coverage_adj >= -20.0;
            if safe && (tier_ok || coverage_ok) && utility >= margin as f64 && better {
                best = Some((net, old_index, offer_index));
            }
        }
    }
    best.map(|(_, old_index, _)| old_index)
}

/// Static marginal utility of filling a slot. No simulation or random draws.
pub(crate) fn joker_purchase_gain(game: &Game, joker: &Jokers) -> i32 {
    joker_purchase_gain_from_baseline(game, joker, lineup_baseline(game))
}

/// Reuse the unchanged baseline across public-pool EV calculations.
pub(crate) fn lineup_baseline(game: &Game) -> i32 {
    let lineup: Vec<&Jokers> = game.jokers.iter().collect();
    lineup_score(game, &lineup)
}

pub(crate) fn joker_purchase_gain_from_baseline(game: &Game, joker: &Jokers, before: i32) -> i32 {
    let mut lineup: Vec<&Jokers> = game.jokers.iter().collect();
    lineup.push(joker);
    lineup_score(game, &lineup) - before
}

/// Bounded coverage contribution, in Teacher 3 tier-point units. The tier
/// score remains the primary ranker; coverage can promote or demote near ties
/// and provide a second reason to replace a marginal Joker.
pub(crate) fn coverage_adj(
    game: &Game,
    lineup: &[&Jokers],
    cash_after: usize,
    fresh_offers: &[bool],
) -> f64 {
    let ctx = EvalContext::new(game);
    let before = evaluate_cached(game, &game.jokers, game.money, &[], &ctx);
    coverage_adj_cached(game, lineup, cash_after, fresh_offers, &ctx, &before)
}

pub(crate) fn coverage_adj_cached(
    game: &Game,
    lineup: &[&Jokers],
    cash_after: usize,
    fresh_offers: &[bool],
    ctx: &EvalContext,
    before: &BuildEstimate,
) -> f64 {
    let owned: Vec<Jokers> = lineup.iter().map(|joker| (*joker).clone()).collect();
    let after = evaluate_cached(game, &owned, cash_after, fresh_offers, ctx);
    if !before.finite() || !after.finite() {
        return 0.0;
    }
    (after.coverage - before.coverage).clamp(-MAX_COVERAGE_ADJ, MAX_COVERAGE_ADJ) * COVERAGE_WEIGHT
}

fn lineup_score(game: &Game, lineup: &[&Jokers]) -> i32 {
    lineup
        .iter()
        .map(|&joker| joker_score_in_lineup(game, joker, lineup))
        .sum()
}

pub(crate) fn has_joker(game: &Game, id: &str) -> bool {
    game.jokers.iter().any(|joker| joker.id() == id)
}

fn credible_xmult(game: &Game, joker: &Jokers) -> bool {
    if joker_role(joker.id()) != JokerRole::XMult {
        return false;
    }
    if let Some(required) = hand_requirement(joker.id())
        && total_plays(game) >= FOCUS_EVIDENCE_PLAYS
        && hand_trigger_share(game, required) < 0.25
        && !primary_hand(game).is_some_and(|p| hand_contains(p, required))
    {
        return false;
    }
    activation_adj(game, joker.id()) > -65
}

fn joker_role(id: &str) -> JokerRole {
    match id {
        "j_blueprint" | "j_brainstorm" => JokerRole::Copy,

        "j_cavendish" | "j_card_sharp" | "j_blackboard" | "j_hologram" | "j_constellation"
        | "j_triboulet" | "j_yorick" | "j_caino" | "j_photograph" | "j_ramen" | "j_acrobat"
        | "j_drivers_license" | "j_duo" | "j_trio" | "j_family" | "j_order" | "j_tribe"
        | "j_throwback" | "j_stencil" | "j_campfire" | "j_lucky_cat" | "j_steel_joker"
        | "j_glass" | "j_ancient" | "j_hit_the_road" | "j_loyalty_card" | "j_bloodstone"
        | "j_vampire" | "j_baron" => JokerRole::XMult,

        "j_green_joker" | "j_spare_trousers" | "j_ride_the_bus" | "j_red_card" | "j_supernova"
        | "j_flash" | "j_fortune_teller" | "j_bootstraps" | "j_swashbuckler" => {
            JokerRole::ScalingMult
        }

        "j_joker" | "j_jolly" | "j_zany" | "j_mad" | "j_crazy" | "j_droll" | "j_greedy_joker"
        | "j_lusty_joker" | "j_wrathful_joker" | "j_gluttenous_joker" | "j_walkie_talkie"
        | "j_gros_michel" | "j_abstract" | "j_half" | "j_mystic_summit" | "j_fibonacci"
        | "j_even_steven" | "j_scholar" | "j_popcorn" | "j_smiley" | "j_misprint"
        | "j_raised_fist" | "j_onyx_agate" | "j_shoot_the_moon" => JokerRole::FlatMult,

        "j_sly" | "j_wily" | "j_clever" | "j_devious" | "j_crafty" | "j_hiker" | "j_stuntman"
        | "j_bull" | "j_wee" | "j_runner" | "j_square" | "j_castle" | "j_blue_joker"
        | "j_banner" | "j_scary_face" | "j_odd_todd" | "j_ice_cream" | "j_arrowhead" => {
            JokerRole::Chips
        }

        "j_rocket" | "j_golden" | "j_to_the_moon" | "j_cloud_9" | "j_mail" | "j_business"
        | "j_egg" | "j_midas_mask" | "j_reserved_parking" | "j_delayed_grat" | "j_rough_gem" => {
            JokerRole::Econ
        }

        "j_dna" | "j_trading" | "j_ceremonial" | "j_madness" | "j_obelisk" => JokerRole::Unusable,

        _ => JokerRole::Utility,
    }
}

pub(crate) fn joker_base_score(id: &str) -> i32 {
    match id {
        // S-tier: run-winning engines, unconditional xMult, boss insurance.
        "j_blueprint" | "j_brainstorm" | "j_cavendish" | "j_triboulet" | "j_yorick"
        | "j_hologram" | "j_constellation" | "j_caino" | "j_chicot" => 220,

        // A-tier.
        "j_card_sharp" | "j_blackboard" | "j_photograph" | "j_hanging_chad" | "j_duo"
        | "j_trio" | "j_family" | "j_drivers_license" | "j_green_joker" | "j_spare_trousers"
        | "j_ride_the_bus" | "j_supernova" | "j_bull" | "j_stuntman" => 175,

        // B-tier.
        "j_ramen" | "j_acrobat" | "j_order" | "j_tribe" | "j_baseball" | "j_flash"
        | "j_fortune_teller" | "j_bootstraps" | "j_red_card" | "j_rocket" | "j_golden"
        | "j_to_the_moon" | "j_mail" | "j_cloud_9" | "j_gros_michel" | "j_abstract"
        | "j_fibonacci" | "j_half" | "j_wee" | "j_runner" | "j_riff_raff" | "j_baron"
        | "j_vampire" | "j_perkeo" => 140,

        // Retriggers, extra hands/hand size.
        "j_sock_and_buskin" | "j_dusk" | "j_hack" | "j_mime" | "j_seltzer" => 115,
        "j_burglar" => 110,
        "j_juggler" | "j_drunkard" | "j_hiker" => 100,

        // C-tier.
        "j_business" | "j_egg" | "j_midas_mask" | "j_scary_face" | "j_odd_todd"
        | "j_even_steven" | "j_scholar" | "j_banner" | "j_mystic_summit" | "j_blue_joker"
        | "j_square" | "j_popcorn" | "j_ice_cream" | "j_swashbuckler" | "j_campfire"
        | "j_ancient" | "j_steel_joker" | "j_lucky_cat" | "j_glass" | "j_loyalty_card"
        | "j_hit_the_road" | "j_stencil" | "j_bloodstone" => 105,

        // Hand-type and suit +Mult/+Chips: decent when they match the focus
        // (see `focus_adj`), dead weight otherwise.
        "j_jolly" | "j_zany" | "j_mad" | "j_crazy" | "j_droll" => 85,
        "j_greedy_joker" | "j_lusty_joker" | "j_wrathful_joker" | "j_gluttenous_joker" => 80,
        "j_joker" | "j_walkie_talkie" | "j_sly" | "j_wily" | "j_clever" | "j_devious"
        | "j_crafty" => 75,
        "j_four_fingers" | "j_shortcut" | "j_smeared" => 70,

        // No skipping is supported by the observed policy. Do not pay a premium
        // for a multiplier that is normally x1; revisit when skip logic exists.
        "j_throwback" => 45,
        "j_credit_card" => 0,

        "j_dna" | "j_trading" | "j_ceremonial" | "j_madness" | "j_obelisk" => -125,

        _ => 45,
    }
}

/// Hand type a Joker needs to trigger.
fn hand_requirement(id: &str) -> Option<HandRank> {
    Some(match id {
        "j_jolly" | "j_sly" | "j_duo" => HandRank::OnePair,
        "j_mad" | "j_clever" | "j_spare_trousers" => HandRank::TwoPair,
        "j_zany" | "j_wily" | "j_trio" => HandRank::ThreeOfAKind,
        "j_crazy" | "j_devious" | "j_order" | "j_runner" => HandRank::Straight,
        "j_droll" | "j_crafty" | "j_tribe" => HandRank::Flush,
        "j_family" => HandRank::FourOfAKind,
        "j_seance" => HandRank::StraightFlush,
        _ => return None,
    })
}

/// Suit a Joker pays out on.
fn suit_requirement(id: &str) -> Option<Suit> {
    Some(match id {
        "j_greedy_joker" | "j_rough_gem" => Suit::Diamond,
        "j_lusty_joker" | "j_bloodstone" => Suit::Heart,
        "j_wrathful_joker" | "j_arrowhead" => Suit::Spade,
        "j_gluttenous_joker" | "j_onyx_agate" => Suit::Club,
        _ => return None,
    })
}

/// Reward Jokers that fit the hand/suit the run is building; penalise ones
/// that will rarely trigger.
fn focus_adj(game: &Game, id: &str) -> i32 {
    let primary = primary_hand(game);
    let evidence = total_plays(game) >= FOCUS_EVIDENCE_PLAYS;
    let fits = |required: HandRank| matches!(primary, Some(p) if hand_contains(p, required));
    let mut adj = 0;

    if let Some(required) = hand_requirement(id) {
        if fits(required) {
            adj += 50;
        } else if evidence {
            let share = hand_trigger_share(game, required);
            if share >= 0.35 {
                adj += 25;
            } else if share < 0.15 {
                adj -= if joker_role(id) == JokerRole::XMult {
                    155
                } else {
                    95
                };
            } else {
                adj -= 30;
            }
        }
    }
    if id == "j_four_fingers" && (fits(HandRank::Flush) || fits(HandRank::Straight)) {
        adj += 60;
    }
    if id == "j_shortcut" && fits(HandRank::Straight) {
        adj += 60;
    }
    if id == "j_smeared" && fits(HandRank::Flush) {
        adj += 60;
    }
    if let Some(suit) = suit_requirement(id) {
        let share = suit_share(game, suit);
        if share >= 0.32 {
            adj += 35;
        } else if share <= 0.18 {
            adj -= 40;
        }
    }
    adj
}

/// Ante-dependent preference. Late antes need multiplicative Mult; economy
/// and slow scaling stop paying off once there are few rounds left.
fn stage_adj(game: &Game, role: JokerRole) -> i32 {
    let mid = game.ante_current >= Ante::Three;
    let late = game.ante_current >= Ante::Five;
    match role {
        JokerRole::Econ if game.ante_current >= Ante::Eight => -140,
        JokerRole::Econ if late => -85,
        JokerRole::Econ if mid => -15,
        JokerRole::ScalingMult if late => -15,
        JokerRole::FlatMult | JokerRole::Chips if late => -20,
        JokerRole::XMult | JokerRole::Copy if late => 40,
        JokerRole::XMult | JokerRole::Copy if mid => 20,
        _ => 0,
    }
}

/// Adjustment for a Joker's per-instance runtime state.
///
/// Shop offers are not initialized until purchase (`counter == 0`), so a zero
/// counter means "fresh offer" and must not be read as a spent decaying Joker.
pub(crate) fn joker_state_adj(joker: &Jokers) -> i32 {
    match joker {
        Jokers::IceCream(ice_cream) => match ice_cream.state.counter {
            chips if chips <= 0.0 => 0,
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
        Edition::Negative => 120,
        Edition::Polychrome => 85,
        Edition::Holographic => 45,
        Edition::Foil => 25,
        _ => 0,
    }
}

/// Context-sensitive activation estimates using only visible run statistics.
fn activation_adj(game: &Game, id: &str) -> i32 {
    match id {
        "j_throwback" => -110, // no skip counter is exposed by these modules
        "j_drivers_license" => {
            let enhanced = game
                .deck
                .cards()
                .iter()
                .filter(|c| c.enhancement.is_some())
                .count()
                + game
                    .available
                    .cards()
                    .iter()
                    .filter(|c| c.enhancement.is_some())
                    .count()
                + game
                    .discarded
                    .iter()
                    .filter(|c| c.enhancement.is_some())
                    .count();
            match enhanced {
                0..=5 => -125,
                6..=11 => -80,
                12..=15 => -20,
                _ => 50,
            }
        }
        "j_card_sharp" => {
            if primary_hand(game).is_some_and(|p| hand_share(game, p) >= 0.45) {
                25
            } else if total_plays(game) >= FOCUS_EVIDENCE_PLAYS {
                -45
            } else {
                0
            }
        }
        "j_supernova" => {
            let max_plays = ALL_PLANETS
                .iter()
                .map(|p| game.planetarium.level(p.hand_rank()).plays as i32)
                .max()
                .unwrap_or(0);
            (max_plays * 3).min(100)
        }
        "j_bull" => (game.money.min(60) as i32 - 20) * 2,
        "j_bootstraps" => (game.money.min(60) as i32 - 20) * 2,
        "j_ancient" => {
            if primary_hand(game).is_some_and(|p| hand_contains(p, HandRank::Flush)) {
                -45
            } else {
                -20
            }
        }
        "j_baron" => {
            if primary_hand(game)
                .is_some_and(|p| matches!(p, HandRank::HighCard | HandRank::OnePair))
            {
                0
            } else {
                -65
            }
        }
        "j_hit_the_road" => -65, // no discard-target support established here
        _ => 0,
    }
}

pub(crate) fn joker_score(game: &Game, joker: &Jokers) -> i32 {
    let lineup: Vec<&Jokers> = game.jokers.iter().collect();
    joker_score_in_lineup(game, joker, &lineup)
}

/// T6.1-C: a scaling engine with no accumulated output yet should not count as
/// an established scoring role. Only verified observable counters are used.
fn opening_zero_output_engine(game: &Game, joker: &Jokers) -> bool {
    opening_zero_output_engine_with(game, joker, T61_OPENING_ROLES)
}

pub(crate) fn opening_zero_output_engine_with(game: &Game, joker: &Jokers, enabled: bool) -> bool {
    if !enabled || game.ante_current > Ante::Two {
        return false;
    }
    match joker.id() {
        "j_runner" | "j_square" | "j_green_joker" | "j_spare_trousers" | "j_flash"
        | "j_red_card" => joker.state().counter <= 0.0,
        "j_ride_the_bus" => game.consecutive_hands_without_face_card() == 0,
        "j_fortune_teller" => game.tarots_used == 0,
        _ => false,
    }
}

fn joker_score_in_lineup(game: &Game, joker: &Jokers, lineup: &[&Jokers]) -> i32 {
    let id = joker.id();
    if id == "j_riff_raff" {
        // Riff Raff creates up to two Common Jokers on blind select. It only
        // pays when there is room for those Jokers after it occupies a slot,
        // and it scales with the number of remaining empty slots.
        let empty_after = game.joker_slots().saturating_sub(lineup.len());
        return (empty_after * 60) as i32;
    }
    let base = joker_base_score(id);
    if base < MIN_JOKER_SCORE {
        return base;
    }

    let role = joker_role(id);

    // Count roles among *other* owned Jokers (pointer check avoids counting
    // the Joker being scored when it is already owned).
    let mut flat_mults = 0;
    let mut scaling_mults = 0;
    let mut chips = 0;
    let mut x_mults = 0;
    let mut econs = 0;
    let mut has_photo = false;
    let mut has_chad = false;

    for &owned in lineup {
        if std::ptr::eq(owned, joker) {
            continue;
        }
        match joker_role(owned.id()) {
            JokerRole::FlatMult => flat_mults += 1,
            JokerRole::ScalingMult => scaling_mults += 1,
            JokerRole::Chips => chips += 1,
            JokerRole::XMult if credible_xmult(game, owned) => x_mults += 1,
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
                35
            } else {
                -15
            }
        }
        JokerRole::Econ => match econs {
            0 => 35,
            1 => -10,
            _ => -45,
        },
        JokerRole::Copy => {
            if x_mults > 0 || total_mult_sources > 0 {
                40
            } else {
                -95
            }
        }
        JokerRole::Utility | JokerRole::Unusable => 0,
    };
    let role_adj = if opening_zero_output_engine(game, joker) {
        role_adj.min(0)
    } else {
        role_adj
    };

    let mut synergy_adj = 0;
    if id == "j_gros_michel" && !game.gros_michel_extinct {
        // Small nudge only: Cavendish needs Gros Michel to die first, but
        // Gros Michel itself is just +15 Mult with a 1-in-6 death roll.
        synergy_adj += 30;
    }
    if (id == "j_photograph" && has_chad) || (id == "j_hanging_chad" && has_photo) {
        synergy_adj += 80;
    }
    if id == "j_stencil" {
        let other_slots_used = lineup
            .iter()
            .copied()
            .filter(|o| !std::ptr::eq(*o, joker) && o.edition() != Edition::Negative)
            .count() as i32;
        let empty = (game.joker_slots() as i32 - other_slots_used - 1).max(0);
        synergy_adj += empty * 35 - other_slots_used * 25;
    }
    if id == "j_ride_the_bus" {
        let streak = game.consecutive_hands_without_face_card().min(40) as i32;
        synergy_adj += streak * 3;
        if game.ante_current >= Ante::Three && streak < 3 {
            synergy_adj -= 90;
        }
        if lineup.iter().any(|j| {
            matches!(
                j.id(),
                "j_scary_face"
                    | "j_business"
                    | "j_photograph"
                    | "j_smiley"
                    | "j_midas_mask"
                    | "j_sock_and_buskin"
            )
        }) {
            synergy_adj -= 85;
        }
    }
    // Only penalize an owned, stalled engine. Fresh offers still get a chance
    // to establish a new build. Avoid scanning the deck on each public-pool offer.
    let owned = game.jokers.iter().any(|j| std::ptr::eq(j, joker));
    if owned && game.ante_current >= Ante::Three {
        let counter = joker.state().counter;
        synergy_adj += match id {
            "j_lucky_cat" | "j_campfire" | "j_vampire" if counter <= 1.05 => -80,
            "j_green_joker" | "j_red_card" | "j_flash" if counter <= 2.0 => -70,
            "j_ramen" if counter <= 1.5 => -45,
            _ => 0,
        };
    }
    // If a copy engine has no plausible scoring target, its rarity must not
    // compensate for having no effect. Actual order is handled by coverage.
    if role == JokerRole::Copy && x_mults == 0 && total_mult_sources == 0 && chips == 0 {
        synergy_adj -= 70;
    }

    let rarity = match joker.rarity() {
        Rarity::Legendary => 25,
        Rarity::Rare => 15,
        Rarity::Uncommon => 8,
        Rarity::Common => 0,
    };

    base + role_adj
        + synergy_adj
        + focus_adj(game, id)
        + stage_adj(game, role)
        + edition_bonus(joker.edition())
        + rarity
        + joker_state_adj(joker)
        + activation_adj(game, id)
}

pub(crate) fn joker_fits(game: &Game, joker: &Jokers) -> bool {
    joker.edition() == Edition::Negative || game.jokers.len() < game.joker_slots()
}
