use super::*;

fn card(value: Value, suit: Suit, id: usize) -> Card {
    Card {
        value,
        suit,
        id,
        edition: Edition::Base,
        enhancement: None,
        seal: None,
        bonus_chips: 0,
    }
}

fn ids(cards: &[Card]) -> HashSet<usize> {
    cards.iter().map(|card| card.id).collect()
}

/// Visible 10D, hidden middle, visible 10H. The client sorts descending:
/// 10H, hidden, 10D (or by id for an exact 10D tie).
fn canonical() -> (Vec<Card>, HashSet<usize>, usize) {
    let hidden_id = 200;
    let hand = vec![
        card(Value::Ten, Suit::Diamond, 100),
        card(Value::Ten, Suit::Club, hidden_id),
        card(Value::Ten, Suit::Heart, 300),
    ];
    (hand, HashSet::from([hidden_id]), hidden_id)
}

fn candidate(value: Value, suit: Suit) -> Card {
    // Distinct ids are overridden by the hidden slot id when assembled.
    card(value, suit, 900)
}

#[test]
fn boss_context_maps_hidden_bosses() {
    assert_eq!(
        BossContext::from_boss(Some(BossBlind::Mark)),
        BossContext::Mark
    );
    assert_eq!(
        BossContext::from_boss(Some(BossBlind::House)),
        BossContext::House
    );
    assert_eq!(
        BossContext::from_boss(Some(BossBlind::Fish)),
        BossContext::Fish
    );
    assert_eq!(
        BossContext::from_boss(Some(BossBlind::Wheel)),
        BossContext::Wheel
    );
    assert_eq!(
        BossContext::from_boss(Some(BossBlind::Hook)),
        BossContext::None
    );
    assert_eq!(BossContext::from_boss(None), BossContext::None);
    assert!(BossContext::Mark.hides_only_face_cards());
    assert!(!BossContext::House.hides_only_face_cards());
}

#[test]
fn rank_pattern_is_visible_hidden_visible() {
    let (hand, hidden, _) = canonical();
    let pattern = sort_pattern(&hand, &hidden, SortBy::Rank);
    assert_eq!(pattern, SortPattern::new(vec![false, true, false]));
}

#[test]
fn rank_sort_implies_hidden_card_is_a_ten() {
    let (hand, hidden, _) = canonical();
    let unseen = vec![
        candidate(Value::Nine, Suit::Club),
        candidate(Value::Ten, Suit::Club),
        candidate(Value::Ten, Suit::Spade),
        candidate(Value::Jack, Suit::Club),
        candidate(Value::King, Suit::Club),
    ];
    let belief = BeliefHand::from_observation(&hand, &hidden, unseen, BossContext::None)
        .with_patterns_from_hand(&hand, &hidden);

    let worlds = belief.sample_worlds_seeded(64, 42);
    assert!(!worlds.is_empty());
    for world in &worlds {
        let hidden_card = world.hand[1];
        assert_eq!(
            hidden_card.value,
            Value::Ten,
            "rank pattern admitted {:?}",
            hidden_card
        );
    }
}

#[test]
fn sampler_rejects_non_ten_assignments() {
    let (hand, hidden, _) = canonical();
    let unseen = vec![
        candidate(Value::Nine, Suit::Club),
        candidate(Value::Jack, Suit::Club),
        candidate(Value::Queen, Suit::Club),
    ];
    let belief = BeliefHand::from_observation(&hand, &hidden, unseen, BossContext::None)
        .with_patterns_from_hand(&hand, &hidden);

    assert!(belief.sample_worlds_seeded(8, 7).is_empty());
}

#[test]
fn suit_pattern_narrows_the_hidden_suit() {
    let (hand, hidden, _) = canonical();
    let unseen = vec![
        candidate(Value::Ten, Suit::Club),
        candidate(Value::Ten, Suit::Spade),
        candidate(Value::Ten, Suit::Diamond),
        candidate(Value::Ten, Suit::Heart),
    ];
    let belief = BeliefHand::from_observation(&hand, &hidden, unseen, BossContext::None)
        .with_patterns_from_hand(&hand, &hidden);

    let worlds = belief.sample_worlds_seeded(64, 11);
    assert!(!worlds.is_empty());
    for world in &worlds {
        assert_eq!(world.hand[1].value, Value::Ten);
        // Heart and spade sort outside the visible anchors; the diamond
        // tie loses the id tie-break to the visible diamond.
        assert_eq!(world.hand[1].suit, Suit::Club);
    }
}

#[test]
fn combined_rank_and_suit_patterns_pin_the_hidden_card() {
    let (hand, hidden, _) = canonical();
    let unseen = vec![
        candidate(Value::Ten, Suit::Club),
        candidate(Value::Ten, Suit::Spade),
        candidate(Value::Nine, Suit::Club),
        candidate(Value::Jack, Suit::Heart),
    ];
    let belief = BeliefHand::from_observation(&hand, &hidden, unseen, BossContext::None)
        .with_patterns_from_hand(&hand, &hidden);

    let worlds = belief.sample_worlds_seeded(32, 5);
    assert!(!worlds.is_empty());
    for world in &worlds {
        assert_eq!(world.hand[1].value, Value::Ten);
        assert_eq!(world.hand[1].suit, Suit::Club);
    }
}

#[test]
fn mark_only_assigns_face_cards_to_hidden_slots() {
    let hidden_id = 200;
    let hand = vec![
        card(Value::Two, Suit::Diamond, 100),
        card(Value::Two, Suit::Spade, hidden_id),
    ];
    let hidden = HashSet::from([hidden_id]);
    let unseen = vec![
        candidate(Value::Nine, Suit::Club),
        candidate(Value::Queen, Suit::Club),
        candidate(Value::King, Suit::Heart),
        candidate(Value::Ten, Suit::Club),
    ];
    let belief = BeliefHand::from_observation(&hand, &hidden, unseen, BossContext::Mark)
        .with_patterns_from_hand(&hand, &hidden);

    let worlds = belief.sample_worlds_seeded(32, 3);
    assert!(!worlds.is_empty());
    for world in &worlds {
        assert!(world.hand[1].is_face_card(), "non-face hidden card sampled");
    }
}

#[test]
fn mark_without_face_candidates_returns_no_worlds() {
    let hidden_id = 200;
    let hand = vec![
        card(Value::Two, Suit::Diamond, 100),
        card(Value::Two, Suit::Spade, hidden_id),
    ];
    let hidden = HashSet::from([hidden_id]);
    let unseen = vec![
        candidate(Value::Nine, Suit::Club),
        candidate(Value::Ten, Suit::Club),
    ];
    let belief = BeliefHand::from_observation(&hand, &hidden, unseen, BossContext::Mark)
        .with_patterns_from_hand(&hand, &hidden);

    assert!(belief.sample_worlds_seeded(8, 3).is_empty());
}

#[test]
fn house_all_hidden_samples_vary_and_match_the_pattern() {
    let hidden_ids: HashSet<usize> = (0..8).map(|i| 100 + i).collect();
    let hand: Vec<Card> = (0..8)
        .map(|i| card(Value::Two, Suit::Spade, 100 + i))
        .collect();
    let unseen: Vec<Card> = [
        (Value::Two, Suit::Club),
        (Value::Three, Suit::Heart),
        (Value::Four, Suit::Diamond),
        (Value::Five, Suit::Spade),
        (Value::Six, Suit::Club),
        (Value::Seven, Suit::Heart),
        (Value::Eight, Suit::Diamond),
        (Value::Nine, Suit::Spade),
        (Value::Ten, Suit::Club),
        (Value::Jack, Suit::Heart),
    ]
    .into_iter()
    .map(|(value, suit)| candidate(value, suit))
    .collect();
    let belief = BeliefHand::from_observation(&hand, &hidden_ids, unseen, BossContext::House)
        .with_patterns_from_hand(&hand, &hidden_ids);

    let worlds = belief.sample_worlds_seeded(8, 23);
    assert_eq!(worlds.len(), 8);
    assert!(worlds.iter().all(|world| belief.accepts(&world.hand)));
    assert!(
        worlds
            .iter()
            .map(|world| {
                world
                    .hand
                    .iter()
                    .map(|card| (card.value, card.suit))
                    .collect::<Vec<_>>()
            })
            .collect::<HashSet<_>>()
            .len()
            > 1,
        "all-hidden House worlds should not be identical"
    );
}

#[test]
fn samples_preserve_unseen_card_counts_without_duplicates() {
    let (hand, hidden, _) = canonical();
    let unseen = vec![
        candidate(Value::Ten, Suit::Club),
        candidate(Value::Ten, Suit::Club),
        candidate(Value::Ten, Suit::Spade),
        candidate(Value::Ten, Suit::Heart),
    ];
    let belief = BeliefHand::from_observation(&hand, &hidden, unseen.clone(), BossContext::None)
        .with_patterns_from_hand(&hand, &hidden);

    let worlds = belief.sample_worlds_seeded(16, 99);
    assert!(!worlds.is_empty());
    for world in &worlds {
        let mut remaining = unseen.clone();
        for &position in belief.hidden_positions().iter() {
            let sampled = world.hand[position];
            let index = remaining
                .iter()
                .position(|candidate| same_identity(candidate, &sampled))
                .unwrap_or_else(|| panic!("sampled {} not in unseen", sampled.value));
            remaining.remove(index);
        }
    }
}

#[test]
fn multiple_hidden_slots_draw_without_replacement() {
    let hidden_ids: HashSet<usize> = (0..3).map(|i| 100 + i).collect();
    let hand: Vec<Card> = (0..3)
        .map(|i| card(Value::Two, Suit::Spade, 100 + i))
        .collect();
    let unseen = vec![
        candidate(Value::Ten, Suit::Club),
        candidate(Value::Ten, Suit::Club),
        candidate(Value::Ten, Suit::Spade),
        candidate(Value::Nine, Suit::Heart),
        candidate(Value::Nine, Suit::Heart),
        candidate(Value::King, Suit::Diamond),
    ];
    let belief =
        BeliefHand::from_observation(&hand, &hidden_ids, unseen.clone(), BossContext::House)
            .with_patterns_from_hand(&hand, &hidden_ids);

    let worlds = belief.sample_worlds_seeded(32, 17);
    assert!(!worlds.is_empty());
    for world in &worlds {
        let mut remaining = unseen.clone();
        for &position in belief.hidden_positions().iter() {
            let sampled = world.hand[position];
            let index = remaining
                .iter()
                .position(|candidate| same_identity(candidate, &sampled))
                .unwrap_or_else(|| panic!("sampled {:?} not in unseen", sampled));
            remaining.remove(index);
        }
        assert_eq!(remaining.len(), unseen.len() - 3);
    }
}

#[test]
fn sampling_is_deterministic_for_a_fixed_seed() {
    let (hand, hidden, _) = canonical();
    let unseen = vec![
        candidate(Value::Ten, Suit::Club),
        candidate(Value::Ten, Suit::Spade),
        candidate(Value::Ten, Suit::Diamond),
    ];
    let belief = BeliefHand::from_observation(&hand, &hidden, unseen, BossContext::None)
        .with_patterns_from_hand(&hand, &hidden);

    let first = belief.sample_worlds_seeded(8, 1234);
    let second = belief.sample_worlds_seeded(8, 1234);
    assert_eq!(first, second);
    assert!(!first.is_empty());
}

#[test]
fn hidden_identity_is_not_required_input() {
    let (hand, hidden, hidden_id) = canonical();
    // The observed hidden slot is a placeholder; the true identity lives
    // only in the unseen multiset and the simulated pattern source.
    let mut masked = hand.clone();
    masked[1] = card(Value::Two, Suit::Spade, hidden_id);
    let unseen = vec![candidate(Value::Ten, Suit::Club)];

    let belief = BeliefHand::from_observation(&masked, &hidden, unseen, BossContext::None)
        .with_patterns_from_hand(&hand, &hidden);

    assert!(belief.slots[1].is_hidden());
    let worlds = belief.sample_worlds_seeded(4, 1);
    assert_eq!(worlds.len(), 4);
    assert_eq!(worlds[0].hand[1].value, Value::Ten);
}

#[test]
fn from_game_builds_slots_composition_and_boss_context() {
    use balatro_rs::{available::Available, config::Config, deck::Deck};

    let hidden_id = 200;
    let visible = card(Value::Two, Suit::Diamond, 100);
    let hidden = card(Value::Ten, Suit::Club, hidden_id);
    let deck = vec![
        card(Value::Nine, Suit::Heart, 300),
        card(Value::King, Suit::Spade, 301),
    ];
    let mut game = Game::new(Config::new());
    game.available = Available::from_cards(vec![(visible, false), (hidden, false)]);
    game.deck = Deck::from_cards(deck);
    game.hide_card(hidden_id);
    game.current_boss = Some(BossBlind::Mark);
    let pattern = SortPattern::new(vec![false, true, false]);

    let belief = BeliefHand::from_game(&game, Some(pattern.clone()), None);

    assert_eq!(belief.hand_len(), 2);
    assert_eq!(belief.hidden_positions(), vec![1]);
    assert_eq!(belief.boss, BossContext::Mark);
    assert_eq!(belief.rank_pattern, Some(pattern));
    // Composition only: the hidden identity appears in the unseen pool
    // together with the draw pile, but not in the slot.
    assert!(belief.slots[1].is_hidden());
    assert_eq!(belief.unseen.len(), 3);
    assert!(
        belief
            .unseen
            .iter()
            .any(|card| card.value == Value::Ten && card.suit == Suit::Club)
    );
    assert!(
        belief
            .unseen
            .iter()
            .any(|card| card.value == Value::Nine && card.suit == Suit::Heart)
    );
    assert!(
        belief
            .unseen
            .iter()
            .any(|card| card.value == Value::King && card.suit == Suit::Spade)
    );
}

#[test]
fn unseen_multiset_removes_visible_identities() {
    let full = vec![
        card(Value::Ten, Suit::Diamond, 1),
        card(Value::Ten, Suit::Heart, 2),
        card(Value::Ten, Suit::Club, 3),
        card(Value::Nine, Suit::Club, 4),
    ];
    let visible = vec![
        card(Value::Ten, Suit::Diamond, 1000),
        card(Value::Ten, Suit::Heart, 1001),
    ];
    let unseen = unseen_multiset(&full, &visible);
    assert_eq!(unseen.len(), 2);
    assert!(
        unseen
            .iter()
            .any(|c| c.value == Value::Ten && c.suit == Suit::Club)
    );
    assert!(
        unseen
            .iter()
            .any(|c| c.value == Value::Nine && c.suit == Suit::Club)
    );
}

#[test]
fn restore_order_maps_current_positions_to_the_original_sequence() {
    let order = restore_order(&[10, 20, 30], &[30, 10, 20]).unwrap();
    assert_eq!(order, vec![1, 2, 0]);
    let restored: Vec<usize> = order.iter().map(|&i| [30, 10, 20][i]).collect();
    assert_eq!(restored, vec![10, 20, 30]);
    assert_eq!(restore_order(&[1, 2], &[1]), None);
}

#[test]
fn accepts_rejects_pattern_length_mismatch() {
    let (hand, hidden, _) = canonical();
    let belief = BeliefHand::from_observation(&hand, &hidden, Vec::new(), BossContext::None)
        .with_patterns(Some(SortPattern::new(vec![false, true])), None);
    assert!(!belief.accepts(&hand));
}

#[test]
fn hidden_ids_are_exposed_without_values() {
    let (hand, hidden, hidden_id) = canonical();
    let belief = BeliefHand::from_observation(&hand, &hidden, Vec::new(), BossContext::None);
    assert_eq!(belief.hidden_ids(), HashSet::from([hidden_id]));
    assert_eq!(belief.hidden_positions(), vec![1]);
    assert_eq!(ids(&hand), HashSet::from([100, hidden_id, 300]));
}
