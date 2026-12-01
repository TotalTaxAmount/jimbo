//! Legal macro-action enumeration.
//!
//! [`legal_macro_actions`] lists every run-controller action that should be
//! accepted by the simulator right now. It is intentionally stage-scoped:
//!
//! | Stage | Actions |
//! |---|---|
//! | `PreBlind` | `SelectBlind(next)`, `SkipBlind(next)` (Boss cannot be skipped) |
//! | `PostBlind` | `CashOut` |
//! | `Shop` | affordable buys, sells, usable consumables, `Reroll`, `LeaveShop` |
//! | `PackOpen` | `PickPackCard` for each legal pick/target set, `SkipPack` |
//! | `Blind` | `UseConsumable` for in-hand Tarots/Spectrals and legal target sets |
//! | `TarotHand`, `SpectralHand`, `End` | none (Micro/pack controller owns these) |
//!
//! Order is deterministic: shelf and inventory indices ascend, and the
//! transition actions come last. An action's position in this list is its
//! stable index for a legal mask / one-hot encoding.
//!
//! Legality mirrors the simulator's own checks (`Game::handle_action`):
//! affordability (including Credit Card debt), Joker/consumable/deck capacity,
//! voucher ownership, free/paid rerolls, and target cardinality.

use balatro_rs::{
    consumable::Consumable,
    game::Game,
    joker::Jokers,
    pack::{PackCategory, PackContent},
    stage::{Blind, Stage},
};
use itertools::Itertools;
use serde::{Deserialize, Serialize};

use super::{
    MacroAction,
    action::{consumable_target_range, content_targets},
};

/// One legal action plus its index in the enumerated list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalActionRecord {
    pub index: usize,
    pub key: String,
    pub action: MacroAction,
}

/// Enumerate the run controller's legal actions for the current stage.
pub fn legal_macro_actions(game: &Game) -> Vec<MacroAction> {
    match game.stage {
        Stage::PreBlind() => pre_blind_actions(game),
        Stage::PostBlind() => vec![MacroAction::CashOut],
        Stage::Shop() => shop_actions(game),
        Stage::PackOpen() => pack_actions(game),
        Stage::Blind(_) => blind_actions(game),
        Stage::TarotHand(_) | Stage::SpectralHand(_) | Stage::End(_) => Vec::new(),
    }
}

/// Index/action/key records for a legal-action list.
pub fn legal_action_records(actions: &[MacroAction]) -> Vec<LegalActionRecord> {
    actions
        .iter()
        .enumerate()
        .map(|(index, action)| LegalActionRecord {
            index,
            key: action.key(),
            action: action.clone(),
        })
        .collect()
}

/// Legal mask over the enumerated list. Every listed action is legal, so the
/// mask is all ones; the length is the action-space size for this step.
pub fn legal_mask(actions: &[MacroAction]) -> Vec<u8> {
    vec![1; actions.len()]
}

/// Position of `chosen` in `actions`, if present.
pub fn legal_action_index(actions: &[MacroAction], chosen: &MacroAction) -> Option<usize> {
    actions.iter().position(|action| action == chosen)
}

fn pre_blind_actions(game: &Game) -> Vec<MacroAction> {
    let next = game.next_blind();
    let mut actions = vec![MacroAction::SelectBlind(next)];
    // The client and simulator both refuse to skip a Boss Blind.
    if next != Blind::Boss {
        actions.push(MacroAction::SkipBlind(next));
    }
    actions
}

fn shop_actions(game: &Game) -> Vec<MacroAction> {
    let discount = game.vouchers.discount_pct();
    let mut actions = Vec::new();

    for (index, offer) in game.shop.jokers.iter().enumerate() {
        let cost = offer.effective_cost(discount);
        if joker_slots_after(game, &offer.item) > game.jokers.len() && can_afford(game, cost) {
            actions.push(MacroAction::BuyJoker(index));
        }
    }

    for index in 0..game.shop.consumables.len() {
        let cost = consumable_cost(game, index, discount);
        if game.consumables.len() < game.consumable_slots() && can_afford(game, cost) {
            actions.push(MacroAction::BuyConsumable(index));
        }
    }

    for (index, offer) in game.shop.vouchers.iter().enumerate() {
        // Vouchers are never discounted and cannot be bought into debt.
        let cost = offer.effective_cost(0);
        if !offer.owned && !game.vouchers.has(offer.item) && cost <= game.money {
            actions.push(MacroAction::BuyVoucher(index));
        }
    }

    for (index, offer) in game.shop.cards.iter().enumerate() {
        let cost = offer.effective_cost(discount);
        if deck_has_room(game) && can_afford(game, cost) {
            actions.push(MacroAction::BuyPlayingCard(index));
        }
    }

    for (index, offer) in game.shop.packs.iter().enumerate() {
        if can_afford(game, pack_cost(game, index, offer.item.category, discount)) {
            actions.push(MacroAction::BuyPack(index));
        }
    }

    for index in 0..game.jokers.len() {
        actions.push(MacroAction::SellJoker(index));
    }
    for index in 0..game.consumables.len() {
        actions.push(MacroAction::SellConsumable(index));
    }
    for (index, consumable) in game.consumables.iter().enumerate() {
        if let Some(action) = usable_consumable(index, consumable) {
            actions.push(action);
        }
    }

    if game.free_rerolls > 0 || can_afford(game, game.reroll_cost) {
        actions.push(MacroAction::Reroll);
    }
    actions.push(MacroAction::LeaveShop);
    actions
}

/// In-hand Tarot/Spectral uses that are legal while a blind is running.
///
/// Planets are excluded: the shop path already spends them. A target set is
/// enumerated with the same cardinality helper the pack path uses, so the list
/// never contains an out-of-range, duplicate, or wrong-size target.
fn blind_actions(game: &Game) -> Vec<MacroAction> {
    let hand_len = game.available.cards().len();
    let mut actions = Vec::new();
    for (index, consumable) in game.consumables.iter().enumerate() {
        if !matches!(consumable, Consumable::Tarot(_) | Consumable::Spectral(_)) {
            continue;
        }
        let (min_targets, max_targets) = consumable_target_range(consumable);
        for targets in target_combinations(hand_len, min_targets, max_targets) {
            actions.push(MacroAction::UseConsumable { index, targets });
        }
    }
    actions
}

fn pack_actions(game: &Game) -> Vec<MacroAction> {
    let Some(open) = game.open_pack.as_ref() else {
        return vec![MacroAction::SkipPack];
    };
    let mut actions = Vec::new();
    let hand_len = game.available.cards().len();

    for (index, content) in open.contents.iter().enumerate() {
        if !pack_content_legal(game, content) {
            continue;
        }
        let (min_targets, max_targets) = content_targets(content);
        for targets in target_combinations(hand_len, min_targets, max_targets) {
            actions.push(MacroAction::PickPackCard { index, targets });
        }
    }
    actions.push(MacroAction::SkipPack);
    actions
}

/// Target combinations in ascending cardinality/lexicographic order.
fn target_combinations(hand_len: usize, min_targets: usize, max_targets: usize) -> Vec<Vec<usize>> {
    let max_targets = max_targets.min(hand_len);
    if max_targets == 0 {
        return if min_targets == 0 {
            vec![Vec::new()]
        } else {
            Vec::new()
        };
    }
    if min_targets > max_targets {
        return Vec::new();
    }
    (min_targets..=max_targets)
        .flat_map(|count| (0..hand_len).combinations(count))
        .collect()
}

fn usable_consumable(index: usize, consumable: &Consumable) -> Option<MacroAction> {
    // Shop use is outside a blind: hand-touching Tarots/Spectrals are illegal
    // there. Planets and non-hand Tarots are legal and take no targets.
    let requires_hand = match consumable {
        Consumable::Planet(_) => false,
        Consumable::Tarot(tarot) => tarot.requires_hand(),
        Consumable::Spectral(spectral) => spectral.requires_hand(),
    };
    if requires_hand {
        return None;
    }
    let (min_targets, max_targets) = consumable_target_range(consumable);
    (min_targets == 0 && max_targets == 0).then_some(MacroAction::UseConsumable {
        index,
        targets: Vec::new(),
    })
}

fn pack_content_legal(game: &Game, content: &PackContent) -> bool {
    match content {
        PackContent::Joker(joker) => joker_slots_after(game, joker) > game.jokers.len(),
        // Picking a pack playing card is not gated on `deck_max`; only the
        // shop shelf purchase is.
        PackContent::PlayingCard(_) => true,
        PackContent::Planet(_) | PackContent::Tarot(_) | PackContent::Spectral(_) => true,
    }
}

fn joker_slots_after(game: &Game, joker: &Jokers) -> usize {
    if joker.edition() != balatro_rs::card::Edition::Negative {
        return game.joker_slots();
    }
    let base = (game.config.joker_slots + 1).min(game.config.joker_slots_max);
    (base + game.vouchers.joker_slot_bonus()).min(game.config.joker_slots_max)
}

fn deck_has_room(game: &Game) -> bool {
    game.deck.cards().len() + game.available.cards().len() + game.discarded.len()
        < game.config.deck_max
}

fn can_afford(game: &Game, cost: usize) -> bool {
    if cost <= game.money {
        return true;
    }
    let shortfall = (cost - game.money) as i64;
    (game.debt as i64 + shortfall) <= game.credit_limit()
}

fn astronomer(game: &Game) -> bool {
    game.jokers.iter().any(|joker| {
        matches!(joker, Jokers::Astronomer(_)) && !game.is_joker_debuffed(joker.instance_id())
    })
}

fn consumable_cost(game: &Game, index: usize, discount: usize) -> usize {
    let offer = &game.shop.consumables[index];
    if astronomer(game) && matches!(offer.item, Consumable::Planet(_)) {
        return 0;
    }
    offer.effective_cost(discount)
}

fn pack_cost(game: &Game, index: usize, category: PackCategory, discount: usize) -> usize {
    if astronomer(game) && category == PackCategory::Celestial {
        return 0;
    }
    game.shop.packs[index].effective_cost(discount)
}

#[cfg(test)]
mod tests {
    use balatro_rs::{
        available::Available,
        card::{Card, Suit, Value},
        config::Config,
        deck::Deck,
        joker::{Jokers, TheJoker},
        pack::{OpenPackState, Pack, PackCategory, PackContent, PackSize},
        shop::ShopOffer,
        spectral::Spectral,
        stage::Blind,
        tarot::Tarot,
        voucher::Voucher,
    };

    use super::*;

    fn shop_game(money: usize) -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Shop();
        game.money = money;
        game
    }

    fn blind_game() -> Game {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.deck = Deck::new();
        game.available = Available::from_cards(
            [
                Card::new(Value::Ace, Suit::Spade),
                Card::new(Value::King, Suit::Heart),
                Card::new(Value::Queen, Suit::Club),
            ]
            .into_iter()
            .map(|card| (card, false))
            .collect(),
        );
        game
    }

    fn open_pack_game(contents: Vec<PackContent>) -> Game {
        let mut game = blind_game();
        game.stage = Stage::PackOpen();
        game.open_pack = Some(OpenPackState {
            contents,
            picks_remaining: 1,
            description: "test pack".to_string(),
        });
        game
    }

    #[test]
    fn shop_enumerates_buys_sells_uses_and_transitions() {
        let mut game = shop_game(100);
        game.shop.jokers.push(ShopOffer::with_cost(
            Jokers::TheJoker(TheJoker::default()),
            4,
            false,
        ));
        game.shop.consumables.push(ShopOffer::with_cost(
            Consumable::Planet(balatro_rs::planet::Planets::Mercury),
            3,
            false,
        ));
        game.shop
            .vouchers
            .push(ShopOffer::with_cost(Voucher::Grabber, 10, false));
        game.shop.cards.push(ShopOffer::with_cost(
            Card::new(Value::Ace, Suit::Spade),
            4,
            false,
        ));
        game.shop.packs.push(ShopOffer::with_cost(
            Pack {
                category: PackCategory::Buffoon,
                size: PackSize::Normal,
                contents: vec![PackContent::Joker(Jokers::TheJoker(TheJoker::default()))],
            },
            4,
            false,
        ));
        game.jokers.push(Jokers::TheJoker(TheJoker::default()));
        game.consumables
            .push(Consumable::Planet(balatro_rs::planet::Planets::Mars));

        let actions = legal_macro_actions(&game);
        for expected in [
            MacroAction::BuyJoker(0),
            MacroAction::BuyConsumable(0),
            MacroAction::BuyVoucher(0),
            MacroAction::BuyPlayingCard(0),
            MacroAction::BuyPack(0),
            MacroAction::SellJoker(0),
            MacroAction::SellConsumable(0),
            MacroAction::UseConsumable {
                index: 0,
                targets: Vec::new(),
            },
            MacroAction::Reroll,
            MacroAction::LeaveShop,
        ] {
            assert!(
                actions.contains(&expected),
                "missing {expected:?} in {actions:?}"
            );
        }
        assert!(actions.iter().all(|action| match action {
            MacroAction::BuyJoker(index)
            | MacroAction::BuyConsumable(index)
            | MacroAction::BuyVoucher(index)
            | MacroAction::BuyPlayingCard(index)
            | MacroAction::BuyPack(index) => *index == 0,
            MacroAction::SellJoker(index) | MacroAction::SellConsumable(index) => *index == 0,
            MacroAction::UseConsumable { index, targets } => {
                *index == 0 && targets.is_empty()
            }
            _ => true,
        }));
    }

    #[test]
    fn shop_omits_unaffordable_buys_and_slot_blocked_jokers() {
        let mut game = shop_game(3);
        game.shop.jokers.push(ShopOffer::with_cost(
            Jokers::TheJoker(TheJoker::default()),
            4,
            false,
        ));
        game.jokers = (0..game.joker_slots())
            .map(|_| Jokers::TheJoker(TheJoker::default()))
            .collect();
        game.shop.jokers.push(ShopOffer::with_cost(
            Jokers::TheJoker(TheJoker::default()),
            0,
            true,
        ));

        let actions = legal_macro_actions(&game);
        assert!(!actions.contains(&MacroAction::BuyJoker(0)));
        // Free but the lineup is full.
        assert!(!actions.contains(&MacroAction::BuyJoker(1)));
        // Even with no purchases, leaving is always legal.
        assert!(actions.contains(&MacroAction::LeaveShop));
    }

    #[test]
    fn preblind_selects_and_skips_the_next_blind_but_not_a_boss() {
        let mut game = Game::new(Config::new());
        assert_eq!(game.next_blind(), Blind::Small);
        let actions = legal_macro_actions(&game);
        assert_eq!(
            actions,
            vec![
                MacroAction::SelectBlind(Blind::Small),
                MacroAction::SkipBlind(Blind::Small)
            ]
        );

        game.blind = Some(Blind::Big);
        game.stage = Stage::PreBlind();
        let actions = legal_macro_actions(&game);
        assert_eq!(actions, vec![MacroAction::SelectBlind(Blind::Boss)]);
    }

    #[test]
    fn pack_open_enumerates_target_combinations_and_skip() {
        let game = open_pack_game(vec![
            PackContent::Tarot(Tarot::Star),
            PackContent::Spectral(Spectral::Talisman),
            PackContent::Joker(Jokers::TheJoker(TheJoker::default())),
        ]);

        let actions = legal_macro_actions(&game);
        // The Star: 1, 2, and 3-card subsets of a 3-card hand.
        for targets in [
            vec![0],
            vec![1],
            vec![2],
            vec![0, 1],
            vec![0, 2],
            vec![1, 2],
            vec![0, 1, 2],
        ] {
            assert!(
                actions.contains(&MacroAction::PickPackCard { index: 0, targets }),
                "missing Star target set"
            );
        }
        // Talisman needs exactly one target.
        for target in 0..3 {
            assert!(actions.contains(&MacroAction::PickPackCard {
                index: 1,
                targets: vec![target]
            }));
        }
        assert!(actions.contains(&MacroAction::PickPackCard {
            index: 2,
            targets: Vec::new()
        }));
        assert_eq!(actions.last(), Some(&MacroAction::SkipPack));
        assert_eq!(
            actions
                .iter()
                .filter(|a| matches!(a, MacroAction::SkipPack))
                .count(),
            1
        );
    }

    #[test]
    fn pack_open_skips_out_of_range_targets() {
        let mut game = open_pack_game(vec![PackContent::Tarot(Tarot::Star)]);
        game.available = Available::from_cards(Vec::new());

        let actions = legal_macro_actions(&game);
        // A target Tarot with no hand cannot be picked.
        assert!(
            !actions
                .iter()
                .any(|action| matches!(action, MacroAction::PickPackCard { .. }))
        );
        assert_eq!(actions, vec![MacroAction::SkipPack]);
    }

    #[test]
    fn blind_without_consumables_has_no_macro_actions() {
        let game = blind_game();
        assert!(legal_macro_actions(&game).is_empty());

        let mut game = blind_game();
        game.stage = Stage::End(balatro_rs::stage::End::Lose);
        assert!(legal_macro_actions(&game).is_empty());
    }

    #[test]
    fn blind_enumerates_target_tarot_uses() {
        let mut game = blind_game();
        game.consumables = vec![Consumable::Tarot(Tarot::Star)];

        let actions = legal_macro_actions(&game);
        // The Star accepts 1..=3 targets from a 3-card hand.
        for targets in [
            vec![0],
            vec![1],
            vec![2],
            vec![0, 1],
            vec![0, 2],
            vec![1, 2],
            vec![0, 1, 2],
        ] {
            assert!(
                actions.contains(&MacroAction::UseConsumable { index: 0, targets }),
                "missing Star target set"
            );
        }
        assert_eq!(actions.len(), 7, "only the Star's legal sets are listed");
    }

    #[test]
    fn blind_enumerates_target_spectral_uses() {
        let mut game = blind_game();
        game.consumables = vec![Consumable::Spectral(Spectral::Talisman)];

        let actions = legal_macro_actions(&game);
        // Talisman takes exactly one target.
        for target in 0..3 {
            assert!(actions.contains(&MacroAction::UseConsumable {
                index: 0,
                targets: vec![target]
            }));
        }
        assert_eq!(actions.len(), 3);
    }

    #[test]
    fn blind_enumerates_a_no_target_tarot() {
        let mut game = blind_game();
        game.consumables = vec![Consumable::Tarot(Tarot::Hermit)];

        assert_eq!(
            legal_macro_actions(&game),
            vec![MacroAction::UseConsumable {
                index: 0,
                targets: Vec::new()
            }]
        );
    }

    #[test]
    fn blind_target_lists_are_legal_and_duplicate_free() {
        let mut game = blind_game();
        game.consumables = vec![
            Consumable::Tarot(Tarot::Death),
            Consumable::Spectral(Spectral::Talisman),
            Consumable::Tarot(Tarot::Star),
        ];

        let hand_len = game.available.cards().len();
        let actions = legal_macro_actions(&game);
        assert!(!actions.is_empty());
        for action in &actions {
            let MacroAction::UseConsumable { index, targets } = action else {
                panic!("blind action list must only contain consumable uses: {action:?}");
            };
            assert!(*index < game.consumables.len());
            let consumable = game.consumables[*index];
            let (min, max) = consumable_target_range(&consumable);
            assert!(targets.len() >= min && targets.len() <= max);
            let unique: std::collections::HashSet<_> = targets.iter().copied().collect();
            assert_eq!(
                unique.len(),
                targets.len(),
                "duplicate target in {targets:?}"
            );
            assert!(targets.iter().all(|target| *target < hand_len));
        }

        // Death needs two distinct targets and Star can take up to three.
        assert!(actions.iter().any(|action| matches!(
            action,
            MacroAction::UseConsumable { index: 0, targets } if targets.len() == 2
        )));
        assert!(actions.iter().any(|action| matches!(
            action,
            MacroAction::UseConsumable { index: 2, targets } if targets.len() == 3
        )));
    }

    #[test]
    fn enumeration_is_deterministic_and_indices_are_in_range() {
        let mut game = shop_game(100);
        for cost in [4, 5, 6] {
            game.shop.jokers.push(ShopOffer::with_cost(
                Jokers::TheJoker(TheJoker::default()),
                cost,
                false,
            ));
        }
        game.jokers.push(Jokers::TheJoker(TheJoker::default()));

        let first = legal_macro_actions(&game);
        let second = legal_macro_actions(&game);
        assert_eq!(first, second);

        for action in &first {
            match action {
                MacroAction::BuyJoker(index) => assert!(*index < game.shop.jokers.len()),
                MacroAction::BuyConsumable(index) => {
                    assert!(*index < game.shop.consumables.len())
                }
                MacroAction::BuyVoucher(index) => assert!(*index < game.shop.vouchers.len()),
                MacroAction::BuyPlayingCard(index) => assert!(*index < game.shop.cards.len()),
                MacroAction::BuyPack(index) => assert!(*index < game.shop.packs.len()),
                MacroAction::SellJoker(index) => assert!(*index < game.jokers.len()),
                MacroAction::SellConsumable(index) => assert!(*index < game.consumables.len()),
                MacroAction::PickPackCard { index, targets } => {
                    assert!(*index < game.open_pack.as_ref().map_or(0, |p| p.contents.len()));
                    assert!(
                        targets
                            .iter()
                            .all(|target| *target < game.available.cards().len())
                    );
                }
                MacroAction::UseConsumable { index, targets } => {
                    assert!(*index < game.consumables.len());
                    assert!(
                        targets
                            .iter()
                            .all(|target| *target < game.available.cards().len())
                    );
                }
                _ => {}
            }
        }

        // The legal list is exactly the action space, so the mask matches.
        let mask = legal_mask(&first);
        assert_eq!(mask.len(), first.len());
        assert!(mask.iter().all(|bit| *bit == 1));
        let records = legal_action_records(&first);
        assert_eq!(records.len(), first.len());
        assert_eq!(records[0].key, first[0].key());
        for (index, record) in records.iter().enumerate() {
            assert_eq!(record.index, index);
        }
        let position = legal_action_index(&first, &MacroAction::LeaveShop).expect("leave");
        assert_eq!(first[position], MacroAction::LeaveShop);
    }
}
