//! Deterministic generation of random bench states.

use std::collections::HashSet;

use balatro_rs::{
    available::Available,
    card::{Card, Edition, Enhancement, Seal, Suit, Value},
    config::Config as GameConfig,
    deck::Deck,
    game::Game,
    joker::{JokerEffects, JokerState, Jokers, SelectorValue, Stickers},
    rank::HandRank,
    stage::{Blind, Stage},
};
use balatro_types::{Ante, BossBlind, DeckVariant, Stake};
use rand::{
    RngExt, SeedableRng,
    rngs::StdRng,
    seq::{IndexedRandom, SliceRandom},
};
use strum::IntoEnumIterator;

use jimbo_types::rng::splitmix64;

use crate::config::BenchConfig;

const SUITS: [Suit; 4] = [Suit::Spade, Suit::Club, Suit::Heart, Suit::Diamond];
const VALUES: [Value; 13] = [
    Value::Two,
    Value::Three,
    Value::Four,
    Value::Five,
    Value::Six,
    Value::Seven,
    Value::Eight,
    Value::Nine,
    Value::Ten,
    Value::Jack,
    Value::Queen,
    Value::King,
    Value::Ace,
];

#[derive(Clone, Copy)]
pub(super) struct CaseMeta {
    pub(super) index: usize,
    pub(super) seed: u64,
    pub(super) case_seed: u64,
    pub(super) deck: DeckVariant,
    pub(super) stake: Stake,
    pub(super) virtual_ante: usize,
    pub(super) blind: Blind,
    pub(super) boss: BossBlind,
    pub(super) target: f64,
    pub(super) round: usize,
}

pub(super) struct GeneratedCase {
    pub(super) meta: CaseMeta,
    pub(super) game: Game,
}

pub(super) fn case_seed(campaign_seed: u64, index: usize) -> u64 {
    splitmix64(campaign_seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

pub(super) fn generate_case(
    config: &BenchConfig,
    campaign_seed: u64,
    index: usize,
) -> Result<GeneratedCase, String> {
    let seed = case_seed(campaign_seed, index);
    let mut rng = StdRng::seed_from_u64(seed);

    let virtual_ante = rng.random_range(config.ante_min..=config.ante_max);
    let blind = *[Blind::Small, Blind::Big, Blind::Boss]
        .choose(&mut rng)
        .expect("blind choices are non-empty");
    let boss = choose_boss(&mut rng, virtual_ante);
    let target = target_for(virtual_ante, blind, boss);
    let round = rng.random_range(1..=36usize);

    let ante_enum = Ante::new(u32::try_from(virtual_ante).unwrap_or(u32::MAX));
    let ante_end = if virtual_ante > 8 {
        Ante::new(u32::MAX)
    } else {
        Ante::Eight
    };

    let mut game_config = GameConfig::new();
    game_config.seed = Some(seed);
    game_config.seed_str = None;
    game_config.ante_start = virtual_ante;
    game_config.ante_end = ante_end.as_usize();
    game_config.round_start = round;
    game_config.deck = config.deck;
    game_config.stake = config.stake;
    if let Some(reason) = game_config.unsupported_simulation_reason() {
        return Err(format!(
            "case {index} uses an unsupported deck/stake combination: {reason}"
        ));
    }
    let mut game = Game::new(game_config);

    game.ante_start = ante_enum;
    game.ante_current = ante_enum;
    game.ante_end = ante_end;
    game.round = round;
    game.blind = Some(blind);
    game.current_boss = Some(boss);
    game.stage = Stage::Blind(blind);
    game.required_score_override = Some(target);

    let score = if rng.random_bool(0.2) {
        (target - 1.0 - rng.random_range(0.0..=target / 3.0)).max(0.0)
    } else {
        rng.random_range(0.0..target)
    };
    game.score = score;
    game.money = if rng.random_bool(0.25) {
        rng.random_range(0..=4usize)
    } else {
        rng.random_range(0..=60usize)
    };
    game.debt = 0;
    game.skips = rng.random_range(0..=6usize);
    game.prob_mult = 1;

    let jokers = generate_jokers(&mut rng, config, virtual_ante);
    let joker_count = jokers.len();
    game.jokers = jokers;
    // Generated states start mid-hand; let the boss pick its disabled Joker
    // before the base hand/play/discard sizes are derived.
    game.reroll_boss_hand_debuff();

    // Generate a hand of the requested size, back-solving the base hand size
    // from the deck and jokers' hand-size modifiers so the initial state is
    // coherent.
    let desired_hand = rng.random_range(config.hand_min..=config.hand_max);
    let hand_delta = game.config.deck_hand_size_delta() + game.joker_hand_delta();
    let base_hand =
        (desired_hand as isize - hand_delta).clamp(1, game.config.available_max as isize) as usize;
    game.config.available = base_hand;
    game.config.available_max = 24usize.max(base_hand + 16);
    // `config.joker_slots` is the unmodified baseline; back out the deck's
    // delta so the effective `Game::joker_slots()` still fits the lineup.
    let max_joker_slots = game.config.joker_slots_max.max(1) as isize;
    let base_joker_slots = joker_count.max(5) as isize - game.config.deck_joker_slot_delta();
    game.config.joker_slots = base_joker_slots.clamp(1, max_joker_slots) as usize;
    let hand_len = game.hand_size().clamp(1, 12);

    let play_jitter = rng.random_range(-1i64..=1i64);
    let plays = (4i64
        + game.config.deck_play_delta() as i64
        + game.joker_play_delta() as i64
        + play_jitter)
        .clamp(1, 10) as usize;
    let discard_jitter = rng.random_range(-1i64..=1i64);
    let discards = (4i64
        + game.config.deck_discard_delta() as i64
        + game.config.stake_discard_delta() as i64
        + game.joker_discard_delta() as i64
        + discard_jitter)
        .clamp(0, 10) as usize;
    game.plays = plays;
    game.discards_remaining = discards;

    let hand_cards: Vec<Card> = (0..hand_len).map(|_| random_card(&mut rng)).collect();
    let deck_len = rng.random_range(config.deck_min..=config.deck_max);
    let deck_cards: Vec<Card> = (0..deck_len).map(|_| random_card(&mut rng)).collect();
    let discard_len = rng.random_range(config.discard_min..=config.discard_max);
    let discarded_cards: Vec<Card> = (0..discard_len).map(|_| random_card(&mut rng)).collect();

    game.available =
        Available::from_cards(hand_cards.into_iter().map(|card| (card, false)).collect());
    game.deck = Deck::from_cards(deck_cards);
    game.discarded = discarded_cards;

    randomize_global_state(&mut game, &mut rng);
    game.register_jokers();

    if game.available.cards().is_empty() {
        return Err(format!("case {index} generated an empty hand"));
    }
    if !matches!(game.stage, Stage::Blind(_)) {
        return Err(format!("case {index} is not in a blind"));
    }

    Ok(GeneratedCase {
        meta: CaseMeta {
            index,
            seed: campaign_seed,
            case_seed: seed,
            deck: config.deck,
            stake: config.stake,
            virtual_ante,
            blind,
            boss,
            target,
            round,
        },
        game,
    })
}

fn choose_boss(rng: &mut StdRng, virtual_ante: usize) -> BossBlind {
    let boss_ante = virtual_ante.min(8) as i32;
    let eligible: Vec<BossBlind> = BossBlind::iter()
        .filter(|boss| boss.min_ante() <= boss_ante && (!boss.is_finisher() || virtual_ante == 8))
        .collect();
    *eligible
        .choose(rng)
        .expect("boss blind choices are non-empty")
}

pub(super) fn target_for(virtual_ante: usize, blind: Blind, boss: BossBlind) -> f64 {
    let base = ante_base(virtual_ante);
    match blind {
        Blind::Small => base,
        Blind::Big => base * 1.5,
        Blind::Boss => base * boss_multiplier(boss),
    }
}

pub(super) fn ante_base(ante: usize) -> f64 {
    Ante::new(u32::try_from(ante).unwrap_or(u32::MAX)).base()
}

pub(super) fn boss_multiplier(boss: BossBlind) -> f64 {
    match boss {
        BossBlind::Wall => 4.0,
        BossBlind::VioletVessel => 6.0,
        BossBlind::Needle => 1.0,
        _ => 2.0,
    }
}

fn random_value(rng: &mut StdRng) -> Value {
    *VALUES.choose(rng).expect("value choices are non-empty")
}

fn random_suit(rng: &mut StdRng) -> Suit {
    *SUITS.choose(rng).expect("suit choices are non-empty")
}

fn random_card(rng: &mut StdRng) -> Card {
    let mut card = Card::new(random_value(rng), random_suit(rng));
    card.enhancement = match rng.random_range(0..100u32) {
        0..=59 => None,
        60..=64 => Some(Enhancement::Bonus),
        65..=69 => Some(Enhancement::Mult),
        70..=74 => Some(Enhancement::Wild),
        75..=79 => Some(Enhancement::Glass),
        80..=84 => Some(Enhancement::Steel),
        85..=89 => Some(Enhancement::Stone),
        90..=94 => Some(Enhancement::Gold),
        _ => Some(Enhancement::Lucky),
    };
    card.edition = random_card_edition(rng);
    card.seal = match rng.random_range(0..100u32) {
        0..=84 => None,
        85..=88 => Some(Seal::Gold),
        89..=92 => Some(Seal::Red),
        93..=96 => Some(Seal::Blue),
        _ => Some(Seal::Purple),
    };
    if rng.random_bool(0.05) {
        card.bonus_chips = rng.random_range(1..=20i32);
    }
    card
}

fn random_card_edition(rng: &mut StdRng) -> Edition {
    match rng.random_range(0..100u32) {
        0..=79 => Edition::Base,
        80..=86 => Edition::Foil,
        87..=93 => Edition::Holographic,
        _ => Edition::Polychrome,
    }
}

fn random_joker_edition(rng: &mut StdRng, ante: usize) -> Edition {
    let base = 90u32.saturating_sub(ante as u32 * 3);
    match rng.random_range(0..100u32) {
        roll if roll < base => Edition::Base,
        roll if roll < base + 5 => Edition::Foil,
        roll if roll < base + 10 => Edition::Holographic,
        _ => Edition::Polychrome,
    }
}

fn implemented_joker_pool() -> Vec<&'static str> {
    let mut pool: Vec<&'static str> = Jokers::iter()
        .filter(|joker| joker.is_implemented())
        .map(|joker| joker.id())
        .collect();
    pool.sort_unstable();
    pool.dedup();
    pool
}

fn generate_jokers(rng: &mut StdRng, config: &BenchConfig, ante: usize) -> Vec<Jokers> {
    let pool = implemented_joker_pool();
    let count = rng.random_range(config.jokers_min..=config.jokers_max);
    let keys: Vec<&'static str> = if config.allow_duplicates {
        (0..count)
            .map(|_| {
                *pool
                    .choose(rng)
                    .expect("implemented joker pool is non-empty")
            })
            .collect()
    } else {
        let mut shuffled = pool;
        shuffled.shuffle(rng);
        shuffled.into_iter().take(count).collect()
    };

    keys.into_iter()
        .enumerate()
        .map(|(index, key)| {
            let mut joker = Jokers::from_id(key).expect("pool keys parse");
            joker.set_instance_id(index + 1);
            joker.set_edition(random_joker_edition(rng, ante));
            joker.set_stickers(Stickers {
                eternal: rng.random_bool(0.03),
                perishable: rng.random_bool(0.03),
                rental: rng.random_bool(0.03),
            });
            randomize_joker_state(&mut joker, rng, ante);
            joker
        })
        .collect()
}

#[allow(clippy::field_reassign_with_default)]
fn randomize_joker_state(joker: &mut Jokers, rng: &mut StdRng, ante: usize) {
    let key = joker.id();
    let mut state = JokerState::default();

    // Canonical gain/step values, matching the live client's `extra` fields
    // and the fork's unit fixtures. Effects capture `aux` at registration, so
    // this must be set before `register_jokers`.
    state.aux = match key {
        "j_turtle_bean" => 1.0,
        "j_runner" => 15.0,
        "j_ice_cream" => 5.0,
        "j_square" => 4.0,
        "j_popcorn" => 4.0,
        "j_flash" => 2.0,
        "j_red_card" => 3.0,
        "j_fortune_teller" => 1.0,
        "j_constellation" => 0.1,
        "j_hologram" => 0.25,
        "j_vampire" => 0.1,
        "j_glass" => 0.75,
        "j_canio" => 1.0,
        "j_lucky_cat" => 0.25,
        "j_ramen" => 0.01,
        "j_campfire" => 0.25,
        "j_ancient" => 1.5,
        "j_idol" => 2.0,
        "j_loyalty_card" => 5.0,
        "j_egg" => 3.0,
        "j_gift" => 1.0,
        "j_cloud_9" => 1.0,
        "j_golden" => 4.0,
        "j_rocket" => 2.0,
        "j_to_the_moon" => 1.0,
        "j_delayed_grat" => 2.0,
        "j_satellite" => 1.0,
        "j_gros_michel" => 15.0,
        "j_cavendish" => 3.0,
        "j_invisible" => 2.0,
        "j_marble" => 1.0,
        "j_burglar" => 3.0,
        "j_riff_raff" => 2.0,
        "j_eight_ball" => 4.0,
        "j_space" => 4.0,
        "j_vagabond" => 4.0,
        "j_hiker" => 5.0,
        "j_madness" => 0.5,
        "j_hallucination" => 2.0,
        "j_castle" => 3.0,
        "j_green_joker" => 1.0,
        _ => 0.0,
    };

    // Accumulated counters scale with the ante. A fresh Spare Trousers in
    // ante 11 is not a state that occurs in a real run.
    let ante_scale = ante.max(1) as f32;
    let chips_cap = (ante_scale * 40.0).max(40.0);
    let additive_cap = (ante_scale * 3.0).max(3.0);
    let xmult_low = if ante <= 1 {
        1.0
    } else {
        1.0 + (ante_scale - 1.0) * 0.1
    };
    let xmult_high = (1.0 + ante_scale * 0.45).min(8.0);
    state.counter = match key {
        "j_wee" | "j_castle" | "j_runner" | "j_square" => rng.random_range(0.0..=chips_cap).round(),
        "j_ice_cream" => rng.random_range(30.0..=300.0f32).round(),
        "j_spare_trousers" | "j_green_joker" => rng.random_range(0.0..=additive_cap).round(),
        "j_hit_the_road" => rng.random_range(0.0..=(ante_scale * 2.0).max(2.0)).round(),
        "j_popcorn" => rng
            .random_range(0.0..=(20.0 - ante_scale * 2.0).max(0.0))
            .round(),
        "j_flash" => rng.random_range(0.0..=(ante_scale * 4.0).max(4.0)).round(),
        "j_red_card" | "j_fortune_teller" => rng.random_range(0.0..=additive_cap).round(),
        "j_ceremonial" => rng.random_range(0.0..=(ante_scale * 5.0).max(5.0)).round(),
        "j_constellation" | "j_hologram" | "j_vampire" | "j_glass" | "j_canio" | "j_lucky_cat"
        | "j_campfire" | "j_madness" => rng.random_range(xmult_low..=xmult_high),
        "j_ramen" => rng.random_range(1.0..=2.0f32),
        "j_turtle_bean" => rng.random_range(0.0..=5.0f32).round(),
        "j_loyalty_card" => rng.random_range(0.0..=6.0f32).round(),
        "j_invisible" => rng.random_range(0.0..=2.0f32).round(),
        "j_selzer" => rng.random_range(1.0..=10.0f32).round(),
        "j_rocket" => rng.random_range(1.0..=(1.0 + ante_scale / 2.0)).round(),
        "j_to_do_list" => rng.random_range(0.0..=(ante_scale * 2.0).max(2.0)).round(),
        _ => 0.0,
    };

    state.selector = match joker {
        Jokers::Castle(_) | Jokers::AncientJoker(_) => Some(SelectorValue::Suit(random_suit(rng))),
        Jokers::MailInRebate(_) => Some(SelectorValue::Value(random_value(rng))),
        Jokers::TheIdol(_) => Some(SelectorValue::RankSuit(random_value(rng), random_suit(rng))),
        Jokers::ToDoList(_) => {
            let ranks: Vec<HandRank> = HandRank::iter()
                .filter(|rank| *rank != HandRank::RoyalFlush)
                .collect();
            Some(SelectorValue::HandRank(
                *ranks.choose(rng).expect("hand rank choices are non-empty"),
            ))
        }
        _ => None,
    };

    if matches!(joker, Jokers::Egg(_)) {
        state.sell_bonus = rng.random_range(0..=10usize);
    }

    joker.set_state(state);
}

fn randomize_global_state(game: &mut Game, rng: &mut StdRng) {
    game.set_consecutive_hands_without_face_card(rng.random_range(0..=8usize));
    game.set_consecutive_hands_not_most_played_type(rng.random_range(0..=8usize));
    game.set_total_cards_discarded(rng.random_range(0..=60usize));

    let mut played_this_round = HashSet::new();
    let ranks: Vec<HandRank> = HandRank::iter()
        .filter(|rank| *rank != HandRank::RoyalFlush)
        .collect();
    for _ in 0..rng.random_range(0..=6usize) {
        if let Some(rank) = ranks.choose(rng) {
            played_this_round.insert(*rank);
        }
    }
    game.set_hand_ranks_played_this_round(played_this_round);

    for _ in 0..rng.random_range(0..=12usize) {
        if let Some(rank) = ranks.choose(rng) {
            game.planetarium.level_up(*rank);
        }
    }
    for _ in 0..rng.random_range(0..=15usize) {
        if let Some(rank) = ranks.choose(rng) {
            game.planetarium.play(*rank);
        }
    }

    let ids: Vec<usize> = game
        .available
        .cards()
        .iter()
        .chain(game.deck.cards().iter())
        .chain(game.discarded.iter())
        .map(|card| card.id)
        .collect();
    let mut debuffed = HashSet::new();
    for id in ids {
        if rng.random_bool(0.08) {
            debuffed.insert(id);
        }
    }
    game.set_debuffed_cards(debuffed);
}
