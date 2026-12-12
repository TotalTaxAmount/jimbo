use balatro_rs::{
    available::Available,
    card::{Card, Edition, Enhancement, Seal, Suit, Value},
    config::Config,
    deck::Deck,
    game::Game,
    rank::HandRank,
    stage::{Blind, Stage},
};

use super::*;

use crate::test_support::{blind_game, voucher_shop_game};

fn sample_context() -> MicroContext {
    MicroContext {
        last_blind: Some(LastBlindFeedback {
            p_clear: Some(0.75),
            expected_cash: Some(4.0),
            margin: Some(12.5),
            cleared: true,
            ante: 1,
            blind: Some("small".to_string()),
        }),
        current_blind: Some(MicroEstimate {
            p_clear: Some(0.5),
            expected_cash: Some(2.0),
        }),
    }
}

/// A shop-stage game whose draw pile is exactly `cards`, in that order.
fn deck_game_from(cards: Vec<Card>) -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Shop();
    let mut deck = Deck::new();
    for card in cards {
        deck.push(card);
    }
    game.deck = deck;
    game
}

#[test]
fn observation_round_trips_through_json() {
    let game = voucher_shop_game();
    let observation = MacroObservation::from_game(&game);
    let line = serde_json::to_string(&observation).expect("serialize");
    let decoded: MacroObservation = serde_json::from_str(&line).expect("deserialize");
    assert_eq!(decoded, observation);
    assert_eq!(observation.schema_version, SCHEMA_VERSION);
    assert_eq!(observation.schema_name, SCHEMA_NAME);
    assert_eq!(observation.deck, "Red");
    assert_eq!(observation.stake, "White");
    assert_eq!(observation.micro_context, MicroContextObs::default());
}

#[test]
fn observation_current_schema_round_trips_with_setup_and_micro_context() {
    let mut game = voucher_shop_game();
    game.config.deck = balatro_types::DeckVariant::Blue;
    game.config.stake = balatro_types::Stake::Red;
    game.deck_variant = balatro_types::DeckVariant::Blue;
    game.stake = balatro_types::Stake::Red;
    let observation = MacroObservation::from_game_with_context(&game, Some(&sample_context()));
    assert_eq!(observation.schema_version, 4);
    assert_eq!(observation.deck, "Blue");
    assert_eq!(observation.stake, "Red");
    let last = observation
        .micro_context
        .last_blind
        .as_ref()
        .expect("shop exposes last blind");
    assert_eq!(last.p_clear, Some(0.75));
    assert_eq!(last.expected_cash, Some(4.0));
    assert_eq!(last.margin, Some(12.5));
    assert!(last.cleared);
    assert_eq!(last.ante, 1);
    assert_eq!(last.blind.as_deref(), Some("small"));
    assert!(observation.micro_context.current_blind.is_none());

    let line = serde_json::to_string(&observation).expect("serialize");
    let decoded: MacroObservation = serde_json::from_str(&line).expect("deserialize");
    assert_eq!(decoded, observation);
    assert_eq!(decoded.deck, "Blue");
    assert_eq!(decoded.stake, "Red");
    assert_eq!(
        decoded.micro_context.last_blind,
        observation.micro_context.last_blind
    );
}

#[test]
fn version_two_observation_without_setup_defaults_to_red_white() {
    let observation = MacroObservation::from_game(&voucher_shop_game());
    let mut value = serde_json::to_value(&observation).expect("json value");
    value["schema_version"] = serde_json::json!(2);
    value.as_object_mut().expect("object").remove("deck");
    value.as_object_mut().expect("object").remove("stake");

    let decoded: MacroObservation = serde_json::from_value(value).expect("v2 observation");
    assert_eq!(decoded.schema_version, 2);
    assert_eq!(decoded.deck, "Red");
    assert_eq!(decoded.stake, "White");
}

#[test]
fn micro_context_is_phase_gated() {
    let context = sample_context();

    let shop = MacroObservation::from_game_with_context(&voucher_shop_game(), Some(&context));
    assert!(shop.micro_context.last_blind.is_some());
    assert!(shop.micro_context.current_blind.is_none());

    let mut pre_blind_game = Game::new(Config::new());
    pre_blind_game.stage = Stage::PreBlind();
    let pre_blind = MacroObservation::from_game_with_context(&pre_blind_game, Some(&context));
    assert!(pre_blind.micro_context.last_blind.is_some());
    assert!(pre_blind.micro_context.current_blind.is_none());

    let blind = MacroObservation::from_game_with_context(&blind_game(), Some(&context));
    assert!(blind.micro_context.last_blind.is_none());
    let current = blind
        .micro_context
        .current_blind
        .as_ref()
        .expect("blind exposes current estimate");
    assert_eq!(current.p_clear, Some(0.5));
    assert_eq!(current.expected_cash, Some(2.0));

    let mut end_game = voucher_shop_game();
    end_game.stage = Stage::End(balatro_rs::stage::End::Lose);
    let end = MacroObservation::from_game_with_context(&end_game, Some(&context));
    assert!(end.micro_context.last_blind.is_none());
    assert!(end.micro_context.current_blind.is_none());
}

#[test]
fn hidden_hand_card_identity_is_absent() {
    let hidden = Card::new(Value::Ace, Suit::Heart);
    let visible = Card::new(Value::Two, Suit::Club);
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.deck = Deck::new();
    game.available = Available::from_cards(vec![(hidden, false), (visible, false)]);
    game.hide_card(hidden.id);

    let observation = MacroObservation::from_game(&game);
    assert_eq!(observation.hidden_hand_count, 1);
    assert!(observation.hand[0].hidden);
    assert!(observation.hand[0].id.is_none());
    assert!(observation.hand[0].rank.is_none());
    assert!(observation.hand[0].suit.is_none());
    // The masked placeholder is a Two of Spades; it must not leak either.
    assert_ne!(observation.hand[0].rank.as_deref(), Some("two"));
    assert_ne!(observation.hand[0].suit.as_deref(), Some("spade"));

    let line = serde_json::to_string(&observation).expect("serialize");
    // The hidden Ace of Hearts is the only Ace/Heart in the state.
    assert!(!line.contains("\"ace\""), "leaked rank: {line}");
    assert!(!line.contains("\"heart\""), "leaked suit: {line}");
    // The visible card is still encoded.
    assert_eq!(observation.hand[1].rank.as_deref(), Some("two"));
    assert_eq!(observation.hand[1].suit.as_deref(), Some("club"));
    assert_eq!(observation.deck_composition.total, 1);
}

#[test]
fn shop_observation_carries_key_fields() {
    let observation = MacroObservation::from_game(&voucher_shop_game());
    assert_eq!(observation.stage, "shop");
    assert_eq!(observation.ante, 1);
    assert_eq!(observation.money, 12);
    assert_eq!(observation.shop.jokers.len(), 1);
    assert_eq!(observation.shop.vouchers.len(), 1);
    assert_eq!(observation.shop.consumables.len(), 1);
    assert_eq!(observation.shop.jokers[0].effective_cost, 4);
    assert!(observation.shop.jokers[0].affordable);
    assert!(matches!(
        observation.shop.vouchers[0].details,
        ShopOfferDetails::Voucher { owned: false }
    ));
    assert_eq!(observation.hand_levels.len(), SCORING_RANKS.len());
    assert_eq!(observation.hand_levels[0].rank, HandRank::HighCard.id());
}

#[test]
fn blind_observation_carries_target_and_hand() {
    let observation = MacroObservation::from_game(&blind_game());
    assert_eq!(observation.stage, "blind");
    assert_eq!(observation.blind.as_deref(), Some("small"));
    assert_eq!(observation.hand.len(), 3);
    assert_eq!(observation.hand_count, 3);
    assert!(observation.blind_target > 0.0);
    assert!(observation.score_ratio <= 1.0);
    assert!(observation.log10p1_target > 0.0);
    assert_eq!(observation.hidden_hand_count, 0);
    assert_eq!(observation.deck_composition.total, 3);
}

#[test]
fn blind_score_audit_fields_survive_serialization() {
    let mut game = blind_game();
    game.last_score = 1234.0;
    game.last_clear_target = Some(900.0);
    let observation = MacroObservation::from_game(&game);
    assert_eq!(observation.last_score, 1234.0);
    assert_eq!(observation.last_clear_target, Some(900.0));

    let line = serde_json::to_string(&observation).expect("serialize");
    let decoded: MacroObservation = serde_json::from_str(&line).expect("deserialize");
    assert_eq!(decoded.last_score, 1234.0);
    assert_eq!(decoded.last_clear_target, Some(900.0));
}

#[test]
fn deck_composition_is_counts_not_order() {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Shop();
    let mut deck = Deck::new();
    deck.push(Card::new(Value::Two, Suit::Spade));
    deck.push(Card::new(Value::Ace, Suit::Diamond));
    deck.push(Card::new(Value::Ace, Suit::Diamond));
    game.deck = deck;

    let observation = MacroObservation::from_game(&game);
    assert_eq!(observation.deck_composition.by_rank.get("ace"), Some(&2));
    assert_eq!(
        observation.deck_composition.by_suit.get("diamond"),
        Some(&2)
    );
    assert_eq!(observation.deck_composition.by_rank.get("two"), Some(&1));
    assert_eq!(observation.deck_composition.total, 3);
    assert_eq!(observation.draw_pile_size, 3);
}

#[test]
fn deck_cards_include_draw_visible_hand_and_discard() {
    let mut game = deck_game_from(vec![Card::new(Value::Two, Suit::Spade)]);
    game.available = Available::from_cards(vec![(Card::new(Value::Three, Suit::Club), false)]);
    game.discarded = vec![Card::new(Value::Four, Suit::Heart)];

    let observation = MacroObservation::from_game(&game);
    assert_eq!(observation.deck_composition.total, 3);
    assert_eq!(observation.deck_cards.len(), 3);
    assert_eq!(
        observation.deck_cards,
        vec![
            DeckCardObs {
                rank: "four".to_string(),
                suit: "heart".to_string(),
                enhancement: "none".to_string(),
                edition: "base".to_string(),
                seal: "none".to_string(),
                count: 1,
            },
            DeckCardObs {
                rank: "three".to_string(),
                suit: "club".to_string(),
                enhancement: "none".to_string(),
                edition: "base".to_string(),
                seal: "none".to_string(),
                count: 1,
            },
            DeckCardObs {
                rank: "two".to_string(),
                suit: "spade".to_string(),
                enhancement: "none".to_string(),
                edition: "base".to_string(),
                seal: "none".to_string(),
                count: 1,
            },
        ]
    );

    // Only the six public identity fields may appear in an entry.
    let entries = serde_json::to_value(&observation.deck_cards).expect("deck entries");
    let mut keys: Vec<&str> = entries[0]
        .as_object()
        .expect("entry object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["count", "edition", "enhancement", "rank", "seal", "suit"]
    );
}

#[test]
fn hidden_card_signature_is_absent_from_deck_cards() {
    let hidden = Card::new(Value::Ace, Suit::Heart);
    let visible = Card::new(Value::Two, Suit::Club);
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.deck = Deck::new();
    game.available = Available::from_cards(vec![(hidden, false), (visible, false)]);
    game.hide_card(hidden.id);

    let observation = MacroObservation::from_game(&game);
    assert_eq!(observation.hidden_hand_count, 1);
    assert_eq!(observation.deck_composition.total, 1);
    assert_eq!(observation.deck_cards.len(), 1);
    assert_eq!(observation.deck_cards[0].rank, "two");
    assert_eq!(observation.deck_cards[0].suit, "club");
    assert_eq!(observation.deck_cards[0].count, 1);

    let entries = serde_json::to_string(&observation.deck_cards).expect("deck entries");
    assert!(!entries.contains("ace"), "leaked hidden rank: {entries}");
    assert!(!entries.contains("heart"), "leaked hidden suit: {entries}");
}

#[test]
fn mutating_hidden_card_identity_does_not_change_deck_cards() {
    let visible = Card::new(Value::Two, Suit::Club);
    let build = |hidden: Card| {
        let mut game = Game::new(Config::new());
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.deck = Deck::new();
        game.available = Available::from_cards(vec![(hidden, false), (visible, false)]);
        game.hide_card(hidden.id);
        game
    };

    let first = MacroObservation::from_game(&build(Card::new(Value::Ace, Suit::Heart)));
    let second = MacroObservation::from_game(&build(Card::new(Value::King, Suit::Diamond)));
    assert_eq!(first.deck_cards, second.deck_cards);
    assert_eq!(first.deck_cards.len(), 1);
    assert_eq!(first.deck_cards[0].rank, "two");
    assert_eq!(first.deck_cards[0].suit, "club");
}

#[test]
fn duplicate_deck_signatures_collapse_with_count() {
    let cards = (0..4).map(|_| Card::new(Value::Two, Suit::Spade)).collect();
    let observation = MacroObservation::from_game(&deck_game_from(cards));
    assert_eq!(observation.deck_composition.total, 4);
    assert_eq!(observation.deck_cards.len(), 1);
    assert_eq!(observation.deck_cards[0].count, 4);
    assert_eq!(observation.deck_cards[0].rank, "two");
    assert_eq!(observation.deck_cards[0].suit, "spade");
}

#[test]
fn deck_card_counts_sum_to_composition_total() {
    let mut game = voucher_shop_game();
    game.discarded = vec![
        Card::new(Value::Five, Suit::Diamond),
        Card::new(Value::Five, Suit::Diamond),
    ];
    let observation = MacroObservation::from_game(&game);
    let sum: usize = observation.deck_cards.iter().map(|entry| entry.count).sum();
    assert!(sum > 0);
    assert_eq!(sum, observation.deck_composition.total);
}

#[test]
fn deck_cards_are_independent_of_draw_order() {
    let first = deck_game_from(vec![
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Ace, Suit::Diamond),
        Card::new(Value::Two, Suit::Spade),
    ]);
    let second = deck_game_from(vec![
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Two, Suit::Spade),
        Card::new(Value::Ace, Suit::Diamond),
    ]);

    let a = MacroObservation::from_game(&first);
    let b = MacroObservation::from_game(&second);
    assert_eq!(a.deck_cards, b.deck_cards);
    assert_eq!(
        serde_json::to_string(&a.deck_cards).expect("a entries"),
        serde_json::to_string(&b.deck_cards).expect("b entries")
    );
}

#[test]
fn deck_cards_carry_enhancement_edition_and_seal() {
    let mut card = Card::new(Value::King, Suit::Heart);
    card.enhancement = Some(Enhancement::Steel);
    card.edition = Edition::Polychrome;
    card.seal = Some(Seal::Red);
    let observation = MacroObservation::from_game(&deck_game_from(vec![card]));

    assert_eq!(observation.deck_cards.len(), 1);
    let entry = &observation.deck_cards[0];
    assert_eq!(entry.rank, "king");
    assert_eq!(entry.suit, "heart");
    assert_eq!(entry.enhancement, "steel");
    assert_eq!(entry.edition, "polychrome");
    assert_eq!(entry.seal, "red");
}

#[test]
fn legacy_observations_without_deck_cards_deserialize() {
    let observation = MacroObservation::from_game(&voucher_shop_game());
    for schema_version in [2, 3] {
        let mut value = serde_json::to_value(&observation).expect("json value");
        value["schema_version"] = serde_json::json!(schema_version);
        value.as_object_mut().expect("object").remove("deck_cards");

        let decoded: MacroObservation =
            serde_json::from_value(value).expect("legacy observation without deck_cards");
        assert_eq!(decoded.schema_version, schema_version);
        assert!(decoded.deck_cards.is_empty());
    }
}

#[test]
fn new_observation_reports_schema_version_four() {
    assert_eq!(SCHEMA_VERSION, 4);
    let observation = MacroObservation::from_game(&voucher_shop_game());
    assert_eq!(observation.schema_version, 4);
}
