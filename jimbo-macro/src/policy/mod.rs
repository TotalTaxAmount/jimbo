//! Minimal run policy used by the CLI and the simulator.

mod blind;
mod consumables;
mod evaluation;
mod jokers;
mod packs;
mod shop;
mod suits;
mod threats;

pub(crate) use self::blind::blind_action;
pub(crate) use self::consumables::blind_consumable_action;
pub(crate) use self::packs::pack_action;
pub use self::shop::{INTEREST_FLOOR, POLICY_ID, POLICY_REVISION, policy_config_hash, shop_action};

// Re-exported for the policy tests, which use `super::*`.
#[cfg(test)]
pub(crate) use self::consumables::{
    CONSTELLATION_PLANET_BONUS, best_direct_consumable, planet_score, tarot_score,
};
#[cfg(test)]
pub(crate) use self::evaluation::{
    evaluate_build, evaluate_lineup, evaluate_lineup_with_fresh, next_target,
};
#[cfg(test)]
pub(crate) use self::jokers::{
    MIN_JOKER_SCORE, coverage_adj, joker_purchase_gain, joker_score, joker_state_adj,
    joker_upgrade_sell,
};
#[cfg(test)]
pub(crate) use self::packs::{
    HOLOGRAM_PLAYING_CARD_SCORE, best_pack, pack_content_base, pack_score,
};
#[cfg(test)]
pub(crate) use self::shop::{
    affordable, best_joker, best_voucher, coverage_floor_for, coverage_pressure_for,
    interest_target, voucher_score,
};
#[cfg(test)]
pub(crate) use self::suits::{hand_contains, primary_suit};
#[cfg(test)]
pub(crate) use self::threats::threat_state;

#[cfg(test)]
mod tests;
