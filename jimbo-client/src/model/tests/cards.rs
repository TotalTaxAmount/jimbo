//! Playing-card, enhancement, edition, seal, glass, and planetarium parsing.

use super::*;

#[test]
fn masked_planner_game_hides_hand_identity_but_keeps_ids_and_flags() {
    let mut state = sample_state();
    state["hand"]["cards"][0]["state"]["hidden"] = json!(true);
    state["cards"]["cards"][0]["state"]["hidden"] = json!(true);

    let game = parse_gamestate(state).expect("hidden state should parse");
    let hand_id = game.available.cards()[0].id;
    assert_eq!(game.available.cards()[0].value, Value::Ace);

    let masked = game.masked_for_planner();
    let card = masked.available.cards()[0];
    assert_eq!(card.id, hand_id);
    assert_ne!(card.value, Value::Ace);
    assert_eq!(masked.available.cards().len(), game.available.cards().len());
    assert!(masked.is_card_hidden(hand_id));
    // Draw-pile identities and Jokers are not secret.
    assert_eq!(masked.deck.cards(), game.deck.cards());
    assert_eq!(masked.jokers.len(), game.jokers.len());
}

#[test]
fn calibrates_glass_multiplier_from_client_effect_text() {
    let mut state = sample_state();
    state["hand"]["cards"]
        .as_array_mut()
        .expect("hand cards")
        .push(json!({
            "id": 30,
            "key": "S_K",
            "set": "ENHANCED",
            "label": "Glass Card",
            "value": {
                "rank": "K",
                "suit": "S",
                "effect": "+10 chips X1.5 Mult 1 in 4 chance to destroy card"
            },
            "modifier": { "enhancement": "GLASS" },
            "state": {},
            "cost": { "sell": 1, "buy": 1 }
        }));

    let game = parse_gamestate(state).expect("state with Glass should parse");
    assert!((game.glass_x_mult - 1.5).abs() < 1e-9);
}
