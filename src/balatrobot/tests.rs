use super::*;
use serde_json::json;

fn live_shop() -> LiveState {
    LiveState(json!({
        "state": "SHOP",
        "hand": { "cards": [{ "key": "S_A", "set": "DEFAULT" }] },
        "shop": { "cards": [
            { "key": "j_joker", "set": "JOKER" },
            { "key": "c_fool", "set": "TAROT" },
            { "key": "S_A", "set": "DEFAULT" },
            // Older payloads omit `set`; the key prefix classifies it.
            { "key": "j_blueprint" },
            { "key": "c_soul" },
        ] },
    }))
}

#[test]
fn live_state_reports_out_of_range_indices() {
    let live = live_shop();
    assert!(live.require_card("shop", 4).is_ok());
    let error = live
        .require_card("shop", 5)
        .expect_err("index 5 is out of range");
    assert!(error.to_string().contains("shop index 5"));
    assert!(live.require_card("vouchers", 0).is_err());
}

#[test]
fn shop_offer_kinds_come_from_set_or_key_prefix() {
    let live = live_shop();
    assert_eq!(
        shop_offer_kind(live.require_card("shop", 0).unwrap()),
        "joker"
    );
    assert_eq!(
        shop_offer_kind(live.require_card("shop", 1).unwrap()),
        "consumable"
    );
    assert_eq!(
        shop_offer_kind(live.require_card("shop", 2).unwrap()),
        "playing card"
    );
    assert_eq!(
        shop_offer_kind(live.require_card("shop", 3).unwrap()),
        "joker"
    );
    assert_eq!(
        shop_offer_kind(live.require_card("shop", 4).unwrap()),
        "consumable"
    );
    assert_eq!(shop_offer_kind(&json!({ "set": "VOUCHER" })), "unknown");
}

#[test]
fn live_state_requires_an_open_pack() {
    let shop = live_shop();
    assert!(shop.require_pack_open().is_err());

    let open = LiveState(json!({
        "state": "SMODS_BOOSTER_OPENED",
        "pack": { "cards": [{ "key": "c_fool", "set": "TAROT" }] },
    }));
    assert!(open.require_pack_open().is_ok());
    assert!(open.require_card("pack", 0).is_ok());

    let empty = LiveState(json!({
        "state": "SMODS_BOOSTER_OPENED",
        "pack": { "cards": [] },
    }));
    assert!(empty.require_pack_open().is_err());
}
