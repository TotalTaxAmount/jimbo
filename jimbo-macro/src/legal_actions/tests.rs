use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    joker::{Jokers, TheJoker},
    pack::{Pack, PackCategory, PackContent, PackSize},
    shop::ShopOffer,
    spectral::Spectral,
    stage::Blind,
    tarot::Tarot,
    voucher::Voucher,
};

use super::*;
use crate::test_support::{blind_game, open_pack_game, shop_game};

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
        MacroAction::BuyAndUseConsumable(0),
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
        | MacroAction::BuyAndUseConsumable(index)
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
fn shop_exposes_buy_and_use_for_targetless_consumables_when_full() {
    let mut game = shop_game(100);
    let slots = game.consumable_slots();
    game.consumables = (0..slots)
        .map(|_| Consumable::Planet(balatro_rs::planet::Planets::Mars))
        .collect();
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Planet(balatro_rs::planet::Planets::Mercury),
        3,
        false,
    ));
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Lovers),
        3,
        false,
    ));

    let actions = legal_macro_actions(&game);
    assert!(actions.contains(&MacroAction::BuyAndUseConsumable(0)));
    assert!(!actions.contains(&MacroAction::BuyConsumable(0)));
    assert!(!actions.contains(&MacroAction::BuyAndUseConsumable(1)));
}

#[test]
fn shop_filters_buy_and_use_when_effect_has_no_space() {
    let mut game = shop_game(100);
    let slots = game.consumable_slots();
    game.consumables = (0..slots)
        .map(|_| Consumable::Planet(balatro_rs::planet::Planets::Mars))
        .collect();
    game.last_consumable_used = Some(Consumable::Planet(balatro_rs::planet::Planets::Mercury));
    game.shop.consumables.extend([
        ShopOffer::with_cost(Consumable::Tarot(Tarot::Fool), 3, false),
        ShopOffer::with_cost(Consumable::Tarot(Tarot::HighPriestess), 3, false),
        ShopOffer::with_cost(Consumable::Tarot(Tarot::Emperor), 3, false),
    ]);
    let full = legal_macro_actions(&game);
    for index in 0..3 {
        assert!(!full.contains(&MacroAction::BuyAndUseConsumable(index)));
    }

    game.consumables.pop();
    let one_free = legal_macro_actions(&game);
    for index in 0..3 {
        assert!(one_free.contains(&MacroAction::BuyAndUseConsumable(index)));
    }
}

#[test]
fn shop_omits_owned_fool_when_full() {
    let mut game = shop_game(100);
    let slots = game.consumable_slots();
    game.consumables = (0..slots - 1)
        .map(|_| Consumable::Planet(balatro_rs::planet::Planets::Mars))
        .collect();
    game.consumables.push(Consumable::Tarot(Tarot::Fool));
    game.last_consumable_used = Some(Consumable::Planet(balatro_rs::planet::Planets::Mercury));
    let actions = legal_macro_actions(&game);
    assert!(!actions.iter().any(|action| matches!(
        action,
        MacroAction::UseConsumable { index, .. } if *index == slots - 1
    )));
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
fn joker_slot_gating_uses_effective_deck_slots() {
    fn game(deck: balatro_types::DeckVariant) -> Game {
        let mut game = Game::new(Config {
            deck,
            ..Config::new()
        });
        game.stage = Stage::Shop();
        game.money = 100;
        game
    }

    fn negative_offer() -> ShopOffer<Jokers> {
        let mut joker = Jokers::TheJoker(TheJoker::default());
        joker.set_edition(balatro_rs::card::Edition::Negative);
        ShopOffer::with_cost(joker, 0, true)
    }

    // Black Deck's extra slot is already accounted for by `joker_slots()`.
    // A full six-Joker lineup still has room for a Negative Joker.
    let mut black = game(balatro_types::DeckVariant::Black);
    black.jokers = (0..black.joker_slots())
        .map(|_| Jokers::TheJoker(TheJoker::default()))
        .collect();
    assert_eq!(black.jokers.len(), 6);
    assert_eq!(black.joker_slots(), 6);
    black.shop.jokers.push(negative_offer());
    black.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        0,
        true,
    ));
    let actions = legal_macro_actions(&black);
    assert!(
        actions.contains(&MacroAction::BuyJoker(0)),
        "Negative Joker must fit the effective Black Deck slots: {actions:?}"
    );
    assert!(
        !actions.contains(&MacroAction::BuyJoker(1)),
        "a base Joker must not exceed the full lineup: {actions:?}"
    );

    // Painted Deck's Joker-slot penalty must also come from the effective
    // limit, not the raw config baseline.
    let mut painted = game(balatro_types::DeckVariant::Painted);
    painted.jokers = (0..painted.joker_slots())
        .map(|_| Jokers::TheJoker(TheJoker::default()))
        .collect();
    assert_eq!(painted.jokers.len(), 4);
    assert_eq!(painted.joker_slots(), 4);
    painted.shop.jokers.push(negative_offer());
    painted.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        0,
        true,
    ));
    let actions = legal_macro_actions(&painted);
    assert!(
        actions.contains(&MacroAction::BuyJoker(0)),
        "Negative Joker must fit the effective Painted Deck slots: {actions:?}"
    );
    assert!(
        !actions.contains(&MacroAction::BuyJoker(1)),
        "a base Joker must not exceed the full Painted lineup: {actions:?}"
    );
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
fn pack_open_allows_selling_non_eternal_jokers() {
    use balatro_rs::joker::Luchador;
    use balatro_types::joker::Stickers;

    let mut game = open_pack_game(Vec::new());
    let mut eternal = Jokers::TheJoker(TheJoker::default());
    eternal.set_stickers(Stickers {
        eternal: true,
        ..Stickers::default()
    });
    game.jokers = vec![
        Jokers::TheJoker(TheJoker::default()),
        eternal,
        Jokers::Luchador(Luchador::default()),
    ];

    let actions = legal_macro_actions(&game);
    let sells: Vec<_> = actions
        .iter()
        .filter_map(|action| match action {
            MacroAction::SellJoker(index) => Some(*index),
            _ => None,
        })
        .collect();
    assert_eq!(sells, vec![0, 2], "eternal Jokers cannot be sold");
    assert_eq!(actions.last(), Some(&MacroAction::SkipPack));
}

#[test]
fn pack_open_hides_joker_generating_contents_until_a_slot_is_free() {
    let mut game = open_pack_game(vec![
        PackContent::Tarot(Tarot::Judgement),
        PackContent::Spectral(Spectral::Soul),
        PackContent::Spectral(Spectral::Wraith),
        PackContent::Joker(Jokers::TheJoker(TheJoker::default())),
    ]);
    game.jokers = (0..game.joker_slots())
        .map(|_| Jokers::TheJoker(TheJoker::default()))
        .collect();

    let full = legal_macro_actions(&game);
    assert!(
        !full
            .iter()
            .any(|action| matches!(action, MacroAction::PickPackCard { .. })),
        "no pack card that adds a Joker may be picked with a full lineup"
    );
    assert_eq!(
        full.iter()
            .filter(|action| matches!(action, MacroAction::SellJoker(_)))
            .count(),
        game.jokers.len()
    );

    game.jokers.pop();
    let free = legal_macro_actions(&game);
    for index in 0..4 {
        assert!(
            free.contains(&MacroAction::PickPackCard {
                index,
                targets: Vec::new(),
            }),
            "pack index {index} must be pickable after freeing a slot"
        );
    }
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
    assert_eq!(
        actions.len(),
        9,
        "the Star's legal sets, SellConsumable, and ContinueBlind are listed"
    );
    assert_eq!(actions.last(), Some(&MacroAction::ContinueBlind));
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
    assert_eq!(actions.len(), 5);
    assert_eq!(actions.last(), Some(&MacroAction::ContinueBlind));
}

#[test]
fn blind_enumerates_a_no_target_tarot() {
    let mut game = blind_game();
    game.consumables = vec![Consumable::Tarot(Tarot::Hermit)];

    assert_eq!(
        legal_macro_actions(&game),
        vec![
            MacroAction::SellConsumable(0),
            MacroAction::UseConsumable {
                index: 0,
                targets: Vec::new()
            },
            MacroAction::ContinueBlind,
        ]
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
    assert_eq!(actions.last(), Some(&MacroAction::ContinueBlind));
    for action in &actions[..actions.len() - 1] {
        match action {
            MacroAction::SellConsumable(index) => {
                assert!(*index < game.consumables.len());
            }
            MacroAction::UseConsumable { index, targets } => {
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
            other => {
                panic!("blind action list must only contain sells/uses before Continue: {other:?}")
            }
        }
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
            MacroAction::BuyConsumable(index) | MacroAction::BuyAndUseConsumable(index) => {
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

#[test]
fn death_pack_lists_both_target_orders() {
    let game = open_pack_game(vec![PackContent::Tarot(Tarot::Death)]);
    let actions = legal_macro_actions(&game);

    for targets in [vec![0, 1], vec![1, 0]] {
        let action = MacroAction::PickPackCard { index: 0, targets };
        assert!(
            actions.contains(&action),
            "missing Death target order {action:?}"
        );
        assert!(
            legal_action_index(&actions, &action).is_some(),
            "ordered Death action must have a legal index"
        );
    }
}

#[test]
fn death_use_lists_both_target_orders() {
    let mut game = blind_game();
    game.consumables = vec![Consumable::Tarot(Tarot::Death)];
    let actions = legal_macro_actions(&game);

    for targets in [vec![0, 1], vec![1, 0]] {
        let action = MacroAction::UseConsumable { index: 0, targets };
        assert!(
            actions.contains(&action),
            "missing Death target order {action:?}"
        );
        assert!(
            legal_action_index(&actions, &action).is_some(),
            "ordered Death action must have a legal index"
        );
    }
}

#[test]
fn unordered_tarots_keep_sorted_combinations_only() {
    let game = open_pack_game(vec![PackContent::Tarot(Tarot::Star)]);
    let actions = legal_macro_actions(&game);

    let ordered = MacroAction::PickPackCard {
        index: 0,
        targets: vec![1, 0],
    };
    assert!(
        !actions.contains(&ordered),
        "Star targets are order-insensitive; do not enumerate permutations"
    );
}

#[test]
fn blind_sells_are_non_eternal_stable_and_come_before_continue() {
    use balatro_rs::joker::Luchador;
    use balatro_types::joker::Stickers;

    let mut game = blind_game();
    let mut eternal = Jokers::TheJoker(TheJoker::default());
    eternal.set_stickers(Stickers {
        eternal: true,
        ..Stickers::default()
    });
    game.jokers = vec![
        Jokers::TheJoker(TheJoker::default()),
        eternal,
        Jokers::Luchador(Luchador::default()),
    ];
    game.consumables = vec![Consumable::Planet(balatro_rs::planet::Planets::Mars)];

    let actions = legal_macro_actions(&game);
    assert_eq!(
        &actions[..4],
        &[
            MacroAction::SellJoker(0),
            MacroAction::SellJoker(2),
            MacroAction::SellConsumable(0),
            MacroAction::UseConsumable {
                index: 0,
                targets: Vec::new(),
            },
        ],
        "sells ascend and skip the eternal Joker"
    );
    assert_eq!(actions.last(), Some(&MacroAction::ContinueBlind));
    assert_eq!(
        actions,
        legal_macro_actions(&game),
        "blind enumeration must be deterministic"
    );
}

#[test]
fn verdant_leaf_blind_exposes_only_non_eternal_sells_and_continue() {
    use balatro_types::{BossBlind, joker::Stickers};

    let mut game = blind_game();
    game.stage = Stage::Blind(Blind::Boss);
    game.blind = Some(Blind::Boss);
    game.current_boss = Some(BossBlind::VerdantLeaf);
    let mut eternal = Jokers::TheJoker(TheJoker::default());
    eternal.set_stickers(Stickers {
        eternal: true,
        ..Stickers::default()
    });
    game.jokers = vec![Jokers::TheJoker(TheJoker::default()), eternal];

    assert_eq!(
        legal_macro_actions(&game),
        vec![MacroAction::SellJoker(0), MacroAction::ContinueBlind]
    );
}

#[test]
fn blind_actions_include_consumable_sales() {
    let mut game = blind_game();
    game.consumables = vec![
        Consumable::Planet(balatro_rs::planet::Planets::Mars),
        Consumable::Tarot(Tarot::Hermit),
    ];
    let actions = legal_macro_actions(&game);
    assert!(actions.contains(&MacroAction::SellConsumable(0)));
    assert!(actions.contains(&MacroAction::SellConsumable(1)));
    assert_eq!(actions.last(), Some(&MacroAction::ContinueBlind));
}

#[test]
fn blind_actions_include_held_planets() {
    let mut game = blind_game();
    game.consumables = vec![Consumable::Planet(balatro_rs::planet::Planets::Mars)];
    let actions = legal_macro_actions(&game);
    let action = MacroAction::UseConsumable {
        index: 0,
        targets: Vec::new(),
    };
    assert!(actions.contains(&action));
    assert!(legal_action_index(&actions, &action).is_some());
}
