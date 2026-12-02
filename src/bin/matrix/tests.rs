use crate::diff::{MacroFlags, macro_diff};
use crate::report::{format_score, score_text};
use crate::runner::{
    first_affordable_consumable, first_affordable_playing_card, first_affordable_voucher,
    first_target_pack_pick, first_usable_consumable,
};
use crate::scenarios::macro_scenarios;
use crate::spec::{Row, Step};

use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    consumable::Consumable,
    game::Game,
    joker::Jokers,
    pack::{OpenPackState, PackContent},
    shop::ShopOffer,
    stage::{Blind, Stage},
    tarot::Tarot,
    voucher::Voucher,
};
use jimbo::engine::macros::MacroAction;

fn macro_seed() -> Game {
    jimbo::engine::run::new_run(7, 1)
}

#[test]
fn target_helpers_skip_empty_hands_and_accept_valid_targets() {
    let mut game = macro_seed();
    game.stage = Stage::Blind(Blind::Small);
    game.consumables = vec![
        Consumable::Tarot(Tarot::Star),
        Consumable::Tarot(Tarot::Hermit),
    ];
    // Star needs a card; Hermit does not.
    assert_eq!(first_usable_consumable(&game), Some((1, vec![])));
    game.available = Available::from_cards(
        [Card::new(Value::Ace, Suit::Spade)]
            .into_iter()
            .map(|card| (card, false))
            .collect(),
    );
    assert_eq!(first_usable_consumable(&game), Some((0, vec![0])));

    game.stage = Stage::PackOpen();
    game.open_pack = Some(OpenPackState {
        contents: vec![
            PackContent::Joker(Jokers::TheJoker(balatro_rs::joker::TheJoker::default())),
            PackContent::Tarot(Tarot::Star),
        ],
        picks_remaining: 1,
        description: "test pack".to_string(),
    });
    assert_eq!(first_target_pack_pick(&game), Some((1, vec![0])));

    game.available = Available::default();
    assert_eq!(first_target_pack_pick(&game), None);
}

#[test]
fn shop_helpers_choose_the_first_affordable_offer() {
    let mut game = macro_seed();
    game.stage = Stage::Shop();
    game.money = 10;
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Hermit),
        4,
        false,
    ));
    game.shop.cards.push(ShopOffer::with_cost(
        Card::new(Value::Ace, Suit::Spade),
        5,
        false,
    ));
    game.shop
        .vouchers
        .push(ShopOffer::with_cost(Voucher::Grabber, 10, false));

    assert_eq!(first_affordable_consumable(&game), Some(0));
    assert_eq!(first_affordable_playing_card(&game), Some(0));
    assert_eq!(first_affordable_voucher(&game), Some(0));

    game.money = 2;
    assert_eq!(first_affordable_consumable(&game), None);
    assert_eq!(first_affordable_playing_card(&game), None);
    assert_eq!(first_affordable_voucher(&game), None);

    // A full consumable area rejects the purchase even if it is free.
    game.money = 10;
    game.consumables = vec![Consumable::Tarot(Tarot::Hermit); game.consumable_slots()];
    assert_eq!(first_affordable_consumable(&game), None);
}

#[test]
fn macro_scenarios_keep_the_existing_rows_and_add_dynamic_steps() {
    let names: Vec<String> = macro_scenarios()
        .into_iter()
        .map(|scenario| scenario.name)
        .collect();
    for expected in [
        "macro:skip_small",
        "macro:cashout",
        "macro:shop",
        "macro:pack",
        "macro:pack_pick",
        "macro:continue",
        "macro:sell_use",
        "macro:buy_voucher",
        "macro:buy_consumable",
        "macro:buy_playing_card",
        "macro:pack_target",
        "macro:tag_shop",
    ] {
        assert!(
            names.iter().any(|name| name == expected),
            "missing {expected}: {names:?}"
        );
    }
}

#[test]
fn macro_diff_treats_unused_discards_as_hard_only_when_observed() {
    let seed = jimbo::engine::run::new_run(7, 1);
    let mut live = seed.clone();
    let mut sim = seed.clone();
    live.unused_discards = 3;
    sim.unused_discards = 0;

    live.unused_discards_observed = true;
    let (det, _) = macro_diff(&live, &sim, MacroFlags::ALL);
    assert!(
        det.iter()
            .any(|message| message.starts_with("unused_discards:")),
        "observed unused_discards must be hard: {det:?}"
    );

    live.unused_discards_observed = false;
    let (det, _) = macro_diff(&live, &sim, MacroFlags::ALL);
    assert!(
        !det.iter()
            .any(|message| message.starts_with("unused_discards:")),
        "legacy payloads must not compare an unobserved zero: {det:?}"
    );
}

#[test]
fn macro_diff_compares_the_on_deck_blind_at_blind_select() {
    let seed = jimbo::engine::run::new_run(7, 1);
    let mut live = seed.clone();
    let mut sim = seed;
    live.stage = Stage::PreBlind();
    sim.stage = Stage::PreBlind();
    live.blind = None;
    sim.blind = None;
    live.blind_on_deck = Some(Blind::Big);
    sim.blind_on_deck = Some(Blind::Big);
    let (det, _) = macro_diff(&live, &sim, MacroFlags::ALL);
    assert!(!det.iter().any(|message| message.starts_with("next_blind:")));

    sim.blind_on_deck = Some(Blind::Boss);
    let (det, _) = macro_diff(&live, &sim, MacroFlags::ALL);
    assert!(
        det.iter().any(|message| message.starts_with("next_blind:")),
        "different on-deck blinds must be hard: {det:?}"
    );
}

#[test]
fn score_text_keeps_low_scores_plain_and_high_scores_compact() {
    assert_eq!(score_text(0.0), "0");
    assert_eq!(score_text(120.0), "120");
    assert_eq!(score_text(114.5), "114.50");
    assert_eq!(score_text(1e17), "1.000e17");
    assert_eq!(score_text(4.5e288), "4.500e288");
    assert_eq!(score_text(f64::INFINITY), "inf");
}

#[test]
fn format_score_reports_low_and_endless_ranges() {
    let exact = Row {
        prediction: Some((300.0, 300.0, 300.0, 0.0, 0)),
        ..Row::default()
    };
    assert_eq!(format_score(&exact), "300");

    let range = Row {
        prediction: Some((1.5e17, 1e17, 2e17, 0.0, 0)),
        ..Row::default()
    };
    assert_eq!(format_score(&range), "1.000e17..2.000e17");

    assert_eq!(format_score(&Row::default()), "-");
}

#[test]
fn macro_diff_classifies_purchase_money_as_distributional() {
    let seed = jimbo::engine::run::new_run(7, 1);
    let mut live = seed.clone();
    let mut sim = seed.clone();
    live.money = 10;
    sim.money = 7;

    let (det, dist) = macro_diff(&live, &sim, MacroFlags::ALL);
    assert!(
        det.iter().any(|message| message.starts_with("money:")),
        "money must be a hard divergence when checked: {det:?}"
    );
    assert!(dist.is_empty());

    let flags = MacroFlags {
        money: false,
        ..MacroFlags::ALL
    };
    let (det, dist) = macro_diff(&live, &sim, flags);
    assert!(
        !det.iter().any(|message| message.starts_with("money:")),
        "distributional money must not hard-fail: {det:?}"
    );
    assert!(
        dist.iter().any(|message| message.starts_with("money:")),
        "distributional money must still be reported: {dist:?}"
    );
}

#[test]
fn macro_flags_mark_pack_and_shop_steps_as_distributional() {
    let buy = MacroFlags::for_step(&Step::BuyFirstAffordablePack);
    assert!(!buy.money && !buy.shop && buy.inventory);

    let policy = MacroFlags::for_step(&Step::ShopPolicy);
    assert!(!policy.money && !policy.inventory && !policy.shop && !policy.open_pack);

    let reroll = MacroFlags::for_step(&Step::Macro(MacroAction::Reroll));
    assert!(reroll.money, "reroll price and spend stay deterministic");
    assert!(!reroll.shop, "rerolled shelf contents are distributional");

    let voucher = MacroFlags::for_step(&Step::BuyFirstVoucher);
    assert!(!voucher.money && !voucher.shop);
    assert!(
        !voucher.ante && !voucher.reroll_cost,
        "voucher identity can move the ante and reroll price"
    );

    let skip = MacroFlags::for_step(&Step::Macro(MacroAction::SkipBlind(Blind::Small)));
    assert!(skip.money && skip.inventory && skip.shop && skip.open_pack);
}
