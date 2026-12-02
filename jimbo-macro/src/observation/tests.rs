use balatro_rs::{
    available::Available,
    card::{Card, Suit, Value},
    config::Config,
    consumable::Consumable,
    deck::Deck,
    game::Game,
    joker::{Jokers, TheJoker},
    rank::HandRank,
    shop::ShopOffer,
    stage::{Blind, Stage},
    tarot::Tarot,
    voucher::Voucher,
};

use super::*;

fn blind_game() -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Blind(Blind::Small);
    game.blind = Some(Blind::Small);
    game.deck = Deck::new();
    game.available = Available::from_cards(
        [
            Card::new(Value::Ace, Suit::Heart),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Club),
        ]
        .into_iter()
        .map(|card| (card, false))
        .collect(),
    );
    game
}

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

fn shop_game() -> Game {
    let mut game = Game::new(Config::new());
    game.stage = Stage::Shop();
    game.money = 12;
    game.shop.jokers.push(ShopOffer::with_cost(
        Jokers::TheJoker(TheJoker::default()),
        4,
        false,
    ));
    game.shop
        .vouchers
        .push(ShopOffer::with_cost(Voucher::Grabber, 10, false));
    game.shop.consumables.push(ShopOffer::with_cost(
        Consumable::Tarot(Tarot::Hermit),
        3,
        false,
    ));
    game
}

#[test]
fn observation_round_trips_through_json() {
    let game = shop_game();
    let observation = MacroObservation::from_game(&game);
    let line = observation.to_json_line().expect("serialize");
    let decoded: MacroObservation = serde_json::from_str(&line).expect("deserialize");
    assert_eq!(decoded, observation);
    assert_eq!(observation.schema_version, SCHEMA_VERSION);
    assert_eq!(observation.schema_name, SCHEMA_NAME);
    assert_eq!(observation.deck, "Red");
    assert_eq!(observation.stake, "White");
    assert_eq!(observation.micro_context, MicroContextObs::default());
}

#[test]
fn observation_v3_round_trips_with_setup_and_micro_context() {
    let mut game = shop_game();
    game.config.deck = balatro_types::DeckVariant::Blue;
    game.config.stake = balatro_types::Stake::Red;
    game.deck_variant = balatro_types::DeckVariant::Blue;
    game.stake = balatro_types::Stake::Red;
    let observation = MacroObservation::from_game_with_context(&game, Some(&sample_context()));
    assert_eq!(observation.schema_version, 3);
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

    let line = observation.to_json_line().expect("serialize");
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
    let observation = MacroObservation::from_game(&shop_game());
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
fn version_one_observation_without_micro_context_is_empty() {
    let game = shop_game();
    let observation = MacroObservation::from_game_with_context(&game, Some(&sample_context()));
    let mut value = serde_json::to_value(&observation).expect("json value");
    value["schema_version"] = serde_json::json!(1);
    let object = value.as_object_mut().expect("object");
    object.remove("micro_context");
    object.remove("deck");
    object.remove("stake");

    let decoded: MacroObservation = serde_json::from_value(value).expect("v1 observation");
    assert_eq!(decoded.schema_version, 1);
    assert_eq!(decoded.deck, "Red");
    assert_eq!(decoded.stake, "White");
    assert_eq!(decoded.micro_context, MicroContextObs::default());
    assert!(decoded.micro_context.last_blind.is_none());
    assert!(decoded.micro_context.current_blind.is_none());
}

#[test]
fn micro_context_is_phase_gated() {
    let context = sample_context();

    let shop = MacroObservation::from_game_with_context(&shop_game(), Some(&context));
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

    let mut end_game = shop_game();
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

    let line = observation.to_json_line().expect("serialize");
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
    let observation = MacroObservation::from_game(&shop_game());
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
