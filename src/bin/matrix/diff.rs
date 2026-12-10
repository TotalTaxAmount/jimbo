//! State diffing for exact, invariant, boss, and run-level comparisons.

use std::collections::BTreeMap;

use balatro_rs::{
    card::{Card, Enhancement},
    game::Game,
    rank::HandRank,
    stage::Stage,
};
use balatro_types::BossBlind;
use jimbo::engine::macros::MacroAction;
use strum::IntoEnumIterator;

use super::spec::{DiffPolicy, InvariantFlags, Step};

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

fn hidden_hand_ids(game: &Game) -> Vec<usize> {
    let mut ids: Vec<usize> = game
        .available
        .cards()
        .into_iter()
        .filter(|card| game.is_card_hidden(card.id))
        .map(|card| card.id)
        .collect();
    ids.sort_unstable();
    ids
}

/// Which macro fields may diverge after a step because the live client and
/// the simulator draw from different shop/pack RNG streams.
#[derive(Clone, Copy)]
pub(crate) struct MacroFlags {
    pub(crate) ante: bool,
    pub(crate) money: bool,
    pub(crate) inventory: bool,
    pub(crate) shop: bool,
    pub(crate) open_pack: bool,
    pub(crate) reroll_cost: bool,
}

impl MacroFlags {
    pub(crate) const ALL: Self = Self {
        ante: true,
        money: true,
        inventory: true,
        shop: true,
        open_pack: true,
        reroll_cost: true,
    };

    pub(crate) fn for_step(step: &Step) -> Self {
        let mut flags = Self::ALL;
        match step {
            Step::ShopPolicy => {
                flags.money = false;
                flags.inventory = false;
                flags.shop = false;
                flags.open_pack = false;
            }
            Step::BuyFirstAffordablePack => {
                flags.money = false;
                flags.shop = false;
            }
            Step::BuyFirstVoucher => {
                // Voucher identity is distributional. Hieroglyph/Petroglyph
                // move the ante and Reroll Surplus/Glut move the reroll price,
                // so those fields cannot be hard after a shelf purchase.
                flags.ante = false;
                flags.reroll_cost = false;
                flags.money = false;
                flags.shop = false;
            }
            Step::BuyFirstConsumable | Step::BuyFirstPlayingCard => {
                flags.money = false;
                flags.shop = false;
            }
            Step::PickFirstPack | Step::SkipPack | Step::PickTargetPackCard => {
                flags.money = false;
                flags.inventory = false;
                flags.shop = false;
                flags.open_pack = false;
            }
            Step::Macro(action) => match action {
                MacroAction::BuyJoker(_)
                | MacroAction::BuyConsumable(_)
                | MacroAction::BuyAndUseConsumable(_)
                | MacroAction::BuyVoucher(_)
                | MacroAction::BuyPlayingCard(_)
                | MacroAction::BuyPack(_) => {
                    flags.money = false;
                    flags.inventory = false;
                    flags.shop = false;
                }
                MacroAction::Reroll | MacroAction::LeaveShop => {
                    // The price and the money spent are deterministic; the
                    // shelf contents are re-rolled.
                    flags.shop = false;
                }
                MacroAction::CashOut => {
                    // Cashing out generates the shop.
                    flags.shop = false;
                }
                MacroAction::PickPackCard { .. } => {
                    flags.money = false;
                    flags.inventory = false;
                    flags.shop = false;
                    flags.open_pack = false;
                }
                MacroAction::SkipPack => {
                    flags.shop = false;
                    flags.open_pack = false;
                }
                MacroAction::SelectBlind(_)
                | MacroAction::SkipBlind(_)
                | MacroAction::SellJoker(_)
                | MacroAction::SellConsumable(_)
                | MacroAction::UseConsumable { .. }
                | MacroAction::ContinueBlind => {}
            },
            Step::CashOut => flags.shop = false,
            _ => {}
        }
        flags
    }
}

/// Compare run-level state, splitting deterministic fields from fields that
/// depend on the live/sim shop or pack RNG streams.
///
/// Returns `(deterministic, distributional)`. A deterministic divergence is a
/// hard failure; a distributional one is reported but does not fail the row.
pub(crate) fn macro_diff(live: &Game, sim: &Game, flags: MacroFlags) -> (Vec<String>, Vec<String>) {
    let mut det = Vec::new();
    let mut dist = Vec::new();
    macro_rules! det_cmp {
        ($label:expr, $live:expr, $sim:expr) => {
            if $live != $sim {
                det.push(format!("{}: live {:?}, sim {:?}", $label, $live, $sim));
            }
        };
    }
    macro_rules! gated_cmp {
        ($flag:expr, $label:expr, $live:expr, $sim:expr) => {
            if $live != $sim {
                let message = format!("{}: live {:?}, sim {:?}", $label, $live, $sim);
                if $flag {
                    det.push(message);
                } else {
                    dist.push(message);
                }
            }
        };
    }

    // Blind progression and run counters.
    det_cmp!(
        "stage",
        format!("{:?}", live.stage),
        format!("{:?}", sim.stage)
    );
    gated_cmp!(
        flags.ante,
        "ante",
        format!("{:?}", live.ante_current),
        format!("{:?}", sim.ante_current)
    ); // `MacroAction::LeaveShop` runs the simulator's `next_round`, which bumps
    // `round` immediately. The client only bumps `G.GAME.round` when the next
    // blind is selected, so the two disagree by one while both sit at
    // BLIND_SELECT. Round is still checked in the shop/post-blind stages.
    let both_pre_blind =
        matches!(live.stage, Stage::PreBlind()) && matches!(sim.stage, Stage::PreBlind());
    if !both_pre_blind {
        det_cmp!("round", live.round, sim.round);
    } else {
        // At BLIND_SELECT the current-blind field is empty on the client, so
        // compare the on-deck blind instead. Older payloads are recovered from
        // the panes' SELECT status by the model import.
        det_cmp!(
            "next_blind",
            format!("{:?}", live.next_blind()),
            format!("{:?}", sim.next_blind())
        );
    }
    // At BLIND_SELECT the client exposes no CURRENT blind, so the imported
    // model is `None` while the simulator keeps the blind it just skipped.
    // The same happens in the shop and pack stages (the client has already
    // moved on). `stage`, `skips`, and the banked tag fields below carry the
    // select-state evidence instead.
    let blind_observable = matches!(live.stage, Stage::Blind(_) | Stage::PostBlind())
        && matches!(sim.stage, Stage::Blind(_) | Stage::PostBlind());
    if blind_observable {
        det_cmp!(
            "blind",
            format!("{:?}", live.blind),
            format!("{:?}", sim.blind)
        );
    }
    det_cmp!(
        "boss",
        format!("{:?}", live.current_boss),
        format!("{:?}", sim.current_boss)
    );
    det_cmp!("skips", live.skips, sim.skips);
    // `packs_skipped` and `rerolls_this_shop` are simulator-only counters the
    // client gamestate does not expose. They are deliberately not compared;
    // the derived money effects (Garbage/D6) are checked through `money` and
    // `reroll_cost` instead. `G.GAME.unused_discards` *is* exposed by the
    // current mod and drives the Garbage tag, so it is a hard field whenever
    // the observation carried it.
    if live.unused_discards_observed {
        det_cmp!("unused_discards", live.unused_discards, sim.unused_discards);
    }
    gated_cmp!(
        flags.reroll_cost,
        "reroll_cost",
        live.reroll_cost,
        sim.reroll_cost
    );
    det_cmp!("free_rerolls", live.free_rerolls, sim.free_rerolls);

    // Banked tags and the queued one-shot effects they produce.
    det_cmp!("tags", live.tags, sim.tags);
    det_cmp!("small_blind_tag", live.small_blind_tag, sim.small_blind_tag);
    det_cmp!("big_blind_tag", live.big_blind_tag, sim.big_blind_tag);
    det_cmp!(
        "next_shop_forced_rarities",
        live.next_shop_forced_rarities,
        sim.next_shop_forced_rarities
    );
    det_cmp!(
        "next_shop_free_initial",
        live.next_shop_free_initial,
        sim.next_shop_free_initial
    );
    det_cmp!(
        "next_shop_free_joker_editions",
        live.next_shop_free_joker_editions,
        sim.next_shop_free_joker_editions
    );
    det_cmp!(
        "next_shop_extra_vouchers",
        live.next_shop_extra_vouchers,
        sim.next_shop_extra_vouchers
    );
    det_cmp!(
        "next_shop_free_packs",
        live.next_shop_free_packs,
        sim.next_shop_free_packs
    );
    det_cmp!(
        "next_shop_free_rerolls",
        live.next_shop_free_rerolls,
        sim.next_shop_free_rerolls
    );
    det_cmp!(
        "next_shop_coupon",
        live.next_shop_coupon,
        sim.next_shop_coupon
    );
    det_cmp!(
        "next_round_hand_size_bonus",
        live.next_round_hand_size_bonus,
        sim.next_round_hand_size_bonus
    );

    // Economy and inventory counts. Purchases move these into the
    // distributional bucket because the shelves differ.
    gated_cmp!(flags.money, "money", live.money, sim.money);
    gated_cmp!(flags.money, "debt", live.debt, sim.debt);
    gated_cmp!(
        flags.inventory,
        "joker_count",
        live.jokers.len(),
        sim.jokers.len()
    );
    gated_cmp!(
        flags.inventory,
        "consumable_count",
        live.consumables.len() + live.negative_consumables.len(),
        sim.consumables.len() + sim.negative_consumables.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_joker_count",
        live.shop.jokers.len(),
        sim.shop.jokers.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_consumable_count",
        live.shop.consumables.len(),
        sim.shop.consumables.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_voucher_count",
        live.shop.vouchers.len(),
        sim.shop.vouchers.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_card_count",
        live.shop.cards.len(),
        sim.shop.cards.len()
    );
    gated_cmp!(
        flags.shop,
        "shop_pack_count",
        live.shop.packs.len(),
        sim.shop.packs.len()
    );
    gated_cmp!(
        flags.open_pack,
        "open_pack",
        live.open_pack.is_some(),
        sim.open_pack.is_some()
    );

    // Identities are always distributional: even a healthy run can roll
    // different Jokers/consumables/packs from the same seed position.
    let live_joker_ids: Vec<String> = live
        .jokers
        .iter()
        .map(|joker| joker.id().to_string())
        .collect();
    let sim_joker_ids: Vec<String> = sim
        .jokers
        .iter()
        .map(|joker| joker.id().to_string())
        .collect();
    if live_joker_ids != sim_joker_ids {
        dist.push(format!(
            "joker_ids: live {:?}, sim {:?}",
            live_joker_ids, sim_joker_ids
        ));
    }
    let live_consumable_ids: Vec<String> = live
        .consumables
        .iter()
        .chain(live.negative_consumables.iter())
        .map(|consumable| consumable.id().to_string())
        .collect();
    let sim_consumable_ids: Vec<String> = sim
        .consumables
        .iter()
        .chain(sim.negative_consumables.iter())
        .map(|consumable| consumable.id().to_string())
        .collect();
    if live_consumable_ids != sim_consumable_ids {
        dist.push(format!(
            "consumable_ids: live {:?}, sim {:?}",
            live_consumable_ids, sim_consumable_ids
        ));
    }

    let live_shop = shop_identity(live);
    let sim_shop = shop_identity(sim);
    if live_shop != sim_shop {
        dist.push(format!(
            "shop_identity: live {:?}, sim {:?}",
            live_shop, sim_shop
        ));
    }

    if let (Some(live_pack), Some(sim_pack)) = (&live.open_pack, &sim.open_pack) {
        let live_pack_id = format!(
            "{}|{}|{}",
            live_pack.description,
            live_pack.picks_remaining,
            live_pack.contents.len()
        );
        let sim_pack_id = format!(
            "{}|{}|{}",
            sim_pack.description,
            sim_pack.picks_remaining,
            sim_pack.contents.len()
        );
        if live_pack_id != sim_pack_id {
            dist.push(format!(
                "open_pack_identity: live {live_pack_id}, sim {sim_pack_id}"
            ));
        }
    }

    (det, dist)
}

/// Identity of every shop shelf, used only for the distributional report.
/// Costs are omitted: they are already part of the deterministic money check
/// when a purchase happens.
#[allow(clippy::type_complexity)]
fn shop_identity(
    game: &Game,
) -> (
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
) {
    let jokers = game
        .shop
        .jokers
        .iter()
        .map(|offer| offer.item.id().to_string())
        .collect();
    let consumables = game
        .shop
        .consumables
        .iter()
        .map(|offer| offer.item.id().to_string())
        .collect();
    let vouchers = game
        .shop
        .vouchers
        .iter()
        .map(|offer| format!("{:?}", offer.item))
        .collect();
    let cards = game
        .shop
        .cards
        .iter()
        .map(|offer| offer.item.id.to_string())
        .collect();
    let packs = game
        .shop
        .packs
        .iter()
        .map(|offer| format!("{:?}/{:?}", offer.item.category, offer.item.size))
        .collect();
    (jokers, consumables, vouchers, cards, packs)
}

pub(crate) fn diff_state(live: &Game, sim: &Game, policy: DiffPolicy) -> Vec<String> {
    if policy == DiffPolicy::Macro {
        return macro_diff(live, sim, MacroFlags::ALL).0;
    }
    let mut out = Vec::new();
    macro_rules! cmp {
        ($label:expr, $live:expr, $sim:expr) => {
            if $live != $sim {
                out.push(format!("{}: live {:?}, sim {:?}", $label, $live, $sim));
            }
        };
    }

    if matches!(policy, DiffPolicy::Boss | DiffPolicy::BossAction) {
        cmp!("current_boss", live.current_boss, sim.current_boss);
        cmp!(
            "required_score",
            live.required_score(),
            sim.required_score()
        );
        cmp!("plays", live.plays, sim.plays);
        cmp!("discards", live.discards_remaining, sim.discards_remaining);
        cmp!("forced_card_id", live.forced_card_id, sim.forced_card_id);
        if policy == DiffPolicy::BossAction {
            // Action rows must agree on the score and money the played hand
            // produced. `boss_triggered_this_hand` stays excluded because the
            // client gamestate does not expose it.
            cmp!("score", live.score, sim.score);
            cmp!("money", live.money, sim.money);
            cmp!("debt", live.debt, sim.debt);
            // The Fish/House/Mark hiding rules are deterministic, so the hand
            // must stay in sync. The Wheel rolls `pseudoseed('wheel')` per
            // draw in the client; its hidden set is distributionally but not
            // seed-equivalent, so it is excluded from the diff.
            if live.current_boss != Some(BossBlind::Wheel) {
                cmp!(
                    "hidden_hand_ids",
                    hidden_hand_ids(live),
                    hidden_hand_ids(sim)
                );
            }
        }
        // Amber Acorn's client shuffle is not seed-reproducible here, so
        // `run_boss` mirrors the live hidden set/order into the simulator for
        // this row. Comparing the id set still proves every Joker was flipped
        // face down at blind start; the order itself is never compared.
        if live.current_boss == Some(BossBlind::AmberAcorn) {
            let mut live_hidden: Vec<usize> = live.hidden_joker_ids().iter().copied().collect();
            live_hidden.sort_unstable();
            let mut sim_hidden: Vec<usize> = sim.hidden_joker_ids().iter().copied().collect();
            sim_hidden.sort_unstable();
            cmp!("hidden_joker_ids", live_hidden, sim_hidden);
        }
        if policy == DiffPolicy::Boss {
            cmp!(
                "boss_triggered_this_hand",
                live.boss_triggered_this_hand(),
                sim.boss_triggered_this_hand()
            );
        }
        let mut live_jokers: Vec<usize> = live.debuffed_joker_ids().iter().copied().collect();
        live_jokers.sort_unstable();
        let mut sim_jokers: Vec<usize> = sim.debuffed_joker_ids().iter().copied().collect();
        sim_jokers.sort_unstable();
        cmp!("debuffed_joker_ids", live_jokers, sim_jokers);
        cmp!(
            "boss_disabled_by_luchador",
            live.boss_disabled_by_luchador(),
            sim.boss_disabled_by_luchador()
        );
        cmp!(
            "boss_disabled_by_sale",
            live.boss_disabled_by_sale(),
            sim.boss_disabled_by_sale()
        );
        // The client only recomputes `most_played_poker_hand` at the end of a
        // boss round and starts the run with the "High Card" default. Before
        // any hand is recorded that value carries no signal, so compare only
        // once the run has real play counts.
        let has_recorded_plays =
            HandRank::iter().any(|rank| live.planetarium.level(rank).plays > 0);
        if has_recorded_plays {
            cmp!(
                "boss_start_most_played_hand",
                live.boss_start_most_played_hand,
                sim.boss_start_most_played_hand
            );
        }
        return out;
    }

    cmp!("money", live.money, sim.money);
    cmp!("debt", live.debt, sim.debt);
    let allow_random_side_effects = matches!(
        policy,
        DiffPolicy::Invariants(InvariantFlags {
            allow_random_side_effects: true,
            ..
        })
    );
    if policy != DiffPolicy::Economy {
        cmp!("score", live.score, sim.score);
        if !allow_random_side_effects {
            cmp!("plays", live.plays, sim.plays);
            cmp!("discards", live.discards_remaining, sim.discards_remaining);
        }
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
    } else if let DiffPolicy::Invariants(flags) = policy {
        if flags.joker_rarities {
            cmp!(
                "joker_rarities",
                joker_rarity_counts(live),
                joker_rarity_counts(sim)
            );
        }
        if flags.consumable_types {
            cmp!(
                "consumable_types",
                consumable_type_counts(live),
                consumable_type_counts(sim)
            );
        }
        if flags.stone_count {
            cmp!("stone_count", stone_count(live), stone_count(sim));
        }
        if flags.seal_count {
            cmp!("seal_count", seal_count(live), seal_count(sim));
        }
    }

    out
}
