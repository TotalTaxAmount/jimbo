//! Pack offers, open packs, and pack contents.

use super::*;

#[test]
fn imports_shelf_packs_and_open_pack_contents() {
    let mut state = sample_state();
    state["state"] = json!("SMODS_BOOSTER_OPENED");
    state["packs"]["cards"] = json!([shop_card(
        70,
        "p_arcana_mega_1",
        "BOOSTER",
        "Mega Arcana Pack",
        8
    )]);
    state["pack"]["cards"] = json!([
        shop_card(71, "c_fool", "TAROT", "The Fool", 0),
        shop_card(72, "j_joker", "JOKER", "Joker", 0),
        shop_card(73, "S_A", "DEFAULT", "Ace of Spades", 0),
    ]);

    let game = parse_gamestate(state).expect("open pack state should parse");

    assert_eq!(game.shop.packs.len(), 1);
    let pack = &game.shop.packs[0];
    assert_eq!(pack.client_index(), Some(0));
    assert_eq!(pack.item.category, PackCategory::Arcana);
    assert_eq!(pack.item.size, PackSize::Mega);
    assert_eq!(pack.cost, 8);
    assert!(!pack.free);
    // Shelf packs hide their contents until opened.
    assert!(pack.item.contents.is_empty());

    let open = game.open_pack.as_ref().expect("open pack contents");
    assert_eq!(open.contents.len(), 3);
    assert_eq!(open.contents[0].name(), "The Fool");
    assert!(matches!(open.contents[0], PackContent::Tarot(_)));
    assert!(matches!(open.contents[1], PackContent::Joker(_)));
    assert!(matches!(
        open.contents[2],
        PackContent::PlayingCard(Card {
            value: Value::Ace,
            suit: Suit::Spade,
            ..
        })
    ));
    // This older payload exposes neither `pack_choices` nor the booster
    // key, so the import conservatively allows one pick; the caller must
    // re-read the gamestate after a pick instead of trusting this count.
    assert_eq!(open.picks_remaining, 1);
}

#[test]
fn imports_mega_pack_picks_and_booster_metadata() {
    let mut state = sample_state();
    state["state"] = json!("SMODS_BOOSTER_OPENED");
    state["pack"]["cards"] = json!([
        shop_card(71, "c_fool", "TAROT", "The Fool", 0),
        shop_card(72, "c_magician", "TAROT", "The Magician", 0),
        shop_card(73, "c_hermit", "TAROT", "The Hermit", 0),
        shop_card(74, "c_strength", "TAROT", "Strength", 0),
        shop_card(75, "c_death", "TAROT", "Death", 0),
    ]);
    // The live client exposes `G.GAME.pack_choices` (picks remaining) and
    // the center recorded by the `Card:open` hook.
    state["pack"]["pack_choices"] = json!(2);
    state["pack"]["pack_size"] = json!(5);
    state["pack"]["booster"] = json!({
        "key": "p_arcana_mega_1",
        "name": "Mega Arcana Pack",
        "size": 5,
    });

    let game = parse_gamestate(state).expect("mega pack state should parse");
    let open = game.open_pack.as_ref().expect("open pack contents");
    assert_eq!(open.contents.len(), 5);
    assert_eq!(open.picks_remaining, 2);
    assert_eq!(
        open.description,
        "Choose 2 of 5 Tarot cards to use immediately"
    );

    // After the first pick the client reports one choice left; the pack
    // stays open and can be picked again.
    let mut state = sample_state();
    state["state"] = json!("SMODS_BOOSTER_OPENED");
    state["pack"]["cards"] = json!([
        shop_card(71, "c_fool", "TAROT", "The Fool", 0),
        shop_card(72, "c_magician", "TAROT", "The Magician", 0),
        shop_card(73, "c_hermit", "TAROT", "The Hermit", 0),
        shop_card(74, "c_strength", "TAROT", "Strength", 0),
    ]);
    state["pack"]["pack_choices"] = json!(1);
    state["pack"]["pack_size"] = json!(5);
    state["pack"]["booster"] = json!({
        "key": "p_arcana_mega_1",
        "name": "Mega Arcana Pack",
        "size": 5,
    });
    let game = parse_gamestate(state).expect("mega pack second pick should parse");
    let open = game.open_pack.as_ref().expect("open pack contents");
    assert_eq!(open.picks_remaining, 1);
    assert_eq!(
        open.description,
        "Choose 1 of 4 Tarot cards to use immediately"
    );
}

#[test]
fn infers_mega_picks_from_booster_key_when_choices_are_missing() {
    let mut state = sample_state();
    state["state"] = json!("SMODS_BOOSTER_OPENED");
    state["pack"]["cards"] = json!([
        shop_card(71, "S_A", "DEFAULT", "Ace of Spades", 0),
        shop_card(72, "H_K", "DEFAULT", "King of Hearts", 0),
        shop_card(73, "D_Q", "DEFAULT", "Queen of Diamonds", 0),
        shop_card(74, "C_J", "DEFAULT", "Jack of Clubs", 0),
        shop_card(75, "S_T", "DEFAULT", "Ten of Spades", 0),
    ]);
    state["pack"]["booster"] = json!({
        "key": "p_standard_mega_1",
        "name": "Mega Standard Pack",
        "size": 5,
    });

    let game = parse_gamestate(state).expect("standard mega pack should parse");
    let open = game.open_pack.as_ref().expect("open pack contents");
    assert_eq!(open.picks_remaining, 2);
    assert_eq!(
        open.description,
        "Choose 2 of 5 Playing Cards to add to your deck"
    );
}

#[test]
fn imports_target_bearing_pack_tarots_for_the_targets_flow() {
    let mut state = sample_state();
    state["state"] = json!("SMODS_BOOSTER_OPENED");
    state["pack"]["cards"] = json!([
        shop_card(71, "c_lovers", "TAROT", "The Lovers", 0),
        shop_card(72, "c_hermit", "TAROT", "The Hermit", 0),
    ]);
    state["pack"]["pack_choices"] = json!(1);

    let game = parse_gamestate(state).expect("tarot pack should parse");
    let open = game.open_pack.as_ref().expect("open pack contents");
    // `pick_pack(card, targets)` must supply hand targets for the first
    // card; the second is usable without them.
    match &open.contents[0] {
        PackContent::Tarot(tarot) => {
            assert!(tarot.requires_targets(), "The Lovers takes a target")
        }
        other => panic!("expected a Tarot, got {other:?}"),
    }
    match &open.contents[1] {
        PackContent::Tarot(tarot) => {
            assert!(!tarot.requires_targets(), "The Hermit takes no target")
        }
        other => panic!("expected a Tarot, got {other:?}"),
    }
}
