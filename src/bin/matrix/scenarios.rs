//! The scenario table: hand types, jokers, exotics, bosses, and macro rows.

use balatro_rs::{
    joker::{JokerEffects, Jokers},
    stage::Blind,
};
use balatro_types::BossBlind;
use jimbo::engine::macros::MacroAction;
use strum::IntoEnumIterator;

use super::BASE_SELECT_SAVE;
use super::spec::{CardSpec, DiffPolicy, InvariantFlags, Scenario, Step, c, ce, cs, j, je};

// --- card sets ---------------------------------------------------------

const TOOLBOX: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_J", "BONUS"),
    c("H_T", "BONUS"),
];
const PAIR: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_9", "BONUS"),
    c("S_7", "BONUS"),
    c("H_4", "BONUS"),
];
const TWO_PAIR: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_Q", "BONUS"),
    c("H_9", "BONUS"),
];
const TRIPS: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_9", "BONUS"),
    c("H_7", "BONUS"),
];
const TRIPS_FACE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_Q", "BONUS"),
    c("H_J", "BONUS"),
];
const STRAIGHT: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_J", "BONUS"),
    c("H_T", "BONUS"),
];
const FLUSH: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("H_9", "BONUS"),
];
const FULL_HOUSE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_Q", "BONUS"),
    c("H_Q", "BONUS"),
];
const QUADS: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_K", "BONUS"),
    c("S_K", "BONUS"),
];
const STRAIGHT_FLUSH: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("H_T", "BONUS"),
];
const FLUSH_FIVE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
];
const BARON_RED_KINGS: [CardSpec; 5] = [
    cs("H_K", "BONUS", "RED"),
    cs("H_K", "BONUS", "RED"),
    cs("H_K", "BONUS", "RED"),
    cs("H_K", "BONUS", "RED"),
    cs("H_K", "BONUS", "RED"),
];
const FLUSH_HOUSE: [CardSpec; 5] = [
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_Q", "BONUS"),
];
const LOW: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_3", "BONUS"),
    c("C_5", "BONUS"),
    c("S_8", "BONUS"),
    c("H_A", "BONUS"),
];
const HEARTS: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("H_9", "BONUS"),
];
const DIAMONDS: [CardSpec; 5] = [
    c("D_A", "BONUS"),
    c("D_K", "BONUS"),
    c("D_Q", "BONUS"),
    c("D_J", "BONUS"),
    c("D_9", "BONUS"),
];
const FIB_HEARTS: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_2", "BONUS"),
    c("H_3", "BONUS"),
    c("H_5", "BONUS"),
    c("H_8", "BONUS"),
];
const TWOS: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_2", "BONUS"),
    c("C_2", "BONUS"),
    c("S_2", "BONUS"),
    c("H_3", "BONUS"),
];
const STRAIGHT_LOW: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_3", "BONUS"),
    c("C_4", "BONUS"),
    c("S_5", "BONUS"),
    c("H_6", "BONUS"),
];
const WILD_FLUSH: [CardSpec; 5] = [
    c("H_A", "BONUS"),
    c("H_K", "BONUS"),
    c("H_Q", "BONUS"),
    c("H_J", "BONUS"),
    c("S_9", "WILD"),
];
const STEEL_HELD: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_K", "BONUS"), c("H_K", "STEEL")];
const STEEL_TWO_HELD: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("H_K", "STEEL"),
    c("D_K", "STEEL"),
];
const STONE_TWO_HELD: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("H_K", "STONE"),
    c("D_K", "STONE"),
];
const RAISED_FIST: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_K", "BONUS"), c("H_2", "BONUS")];
const SHOOT_MOON: [CardSpec; 4] = [
    c("H_K", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_Q", "BONUS"),
];
const GOLD_HELD: [CardSpec; 2] = [c("H_K", "GOLD"), c("H_2", "BONUS")];
const GOLD_TRIPS: [CardSpec; 3] = [c("H_K", "GOLD"), c("D_K", "GOLD"), c("C_K", "GOLD")];
const FACE_HELD: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_Q", "BONUS"), c("C_9", "BONUS")];
const SINGLE_ACE: [CardSpec; 1] = [c("H_A", "BONUS")];
const SINGLE_SIX: [CardSpec; 1] = [c("H_6", "BONUS")];
const FOUR_CARDS: [CardSpec; 4] = [
    c("H_A", "BONUS"),
    c("D_K", "BONUS"),
    c("C_Q", "BONUS"),
    c("S_J", "BONUS"),
];
const FACELESS_CARDS: [CardSpec; 3] = [c("H_K", "BONUS"), c("D_Q", "BONUS"), c("C_J", "BONUS")];
const RAMEN_CARDS: [CardSpec; 5] = [
    c("H_2", "BONUS"),
    c("D_3", "BONUS"),
    c("C_4", "BONUS"),
    c("S_5", "BONUS"),
    c("H_6", "BONUS"),
];

fn planner_scenarios() -> Vec<Scenario> {
    vec![
        Scenario::planner(
            "planner:copy_order",
            &[j("j_blueprint"), j("j_mime"), j("j_baron")],
            &[c("S_K", "STEEL"), c("H_K", "BONUS"), c("S_2", "BONUS")],
        ),
        Scenario::planner(
            "planner:baron_duo",
            &[
                j("j_mime"),
                j("j_joker"),
                j("j_blueprint"),
                j("j_baron"),
                j("j_duo"),
            ],
            &[c("H_2", "BONUS"), c("D_2", "BONUS")],
        )
        .with_initial(None, Some(0)),
        Scenario::planner(
            "planner:cash_order",
            &[j("j_blueprint"), j("j_baron"), j("j_mime"), j("j_joker")],
            &[
                c("C_A", "BONUS"),
                c("D_A", "BONUS"),
                c("S_K", "GOLD"),
                c("H_K", "GOLD"),
            ],
        )
        .with_chips(49_990.0)
        .with_diff(DiffPolicy::Economy),
    ]
}

pub(crate) fn macro_scenarios() -> Vec<Scenario> {
    vec![
        // Blind-select rows start from the BLIND_SELECT base; the rest clear
        // the base small blind and then exercise one run-level subsystem.
        Scenario::macro_suite(
            "macro:skip_small",
            vec![Step::Macro(MacroAction::SkipBlind(Blind::Small))],
        )
        .with_base(BASE_SELECT_SAVE),
        Scenario::macro_suite(
            "macro:cashout",
            vec![Step::ClearBlind, Step::Macro(MacroAction::CashOut)],
        ),
        Scenario::macro_suite(
            "macro:shop",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                // The blind reward alone is below the reroll price and below
                // the policy's interest floor; seed both sides with the same
                // spendable money so reroll/buy are actually exercised.
                Step::SetMoney(20),
                Step::Macro(MacroAction::Reroll),
                Step::ShopPolicy,
            ],
        ),
        Scenario::macro_suite(
            "macro:pack",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(12),
                Step::BuyFirstAffordablePack,
                Step::SkipPack,
            ],
        ),
        Scenario::macro_suite(
            "macro:pack_pick",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(12),
                Step::BuyFirstAffordablePack,
                Step::PickFirstPack,
            ],
        ),
        // Cash out, leave the shop, and enter the next blind through the same
        // action the policy uses. This checks the client's on-deck blind and
        // the one-round offset between `LeaveShop` and `SelectBlind`.
        Scenario::macro_suite(
            "macro:continue",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::Macro(MacroAction::LeaveShop),
                Step::Macro(MacroAction::SelectBlind(Blind::Big)),
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
            ],
        ),
        // Deterministic inventory setup, then sell/use. The base save sits in
        // SELECTING_HAND, so The Star is used with a real target (the first
        // hand card); The Hermit has no targets and is sold instead.
        Scenario::macro_suite(
            "macro:sell_use",
            vec![
                Step::AddJoker("j_joker"),
                Step::AddConsumable("c_star"),
                Step::AddConsumable("c_hermit"),
                Step::SellFirstJoker,
                Step::Wait(250),
                Step::UseFirstConsumable,
                Step::SellFirstConsumable,
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
            ],
        ),
        Scenario::macro_suite(
            "macro:buy_voucher",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(30),
                Step::BuyFirstVoucher,
            ],
        ),
        // The sim's shelf roll is independent of the client's, so the row
        // rerolls both sides in lockstep until each has an affordable
        // consumable (or the reroll budget runs out and it reports SKIP).
        Scenario::macro_suite(
            "macro:buy_consumable",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(60),
                Step::BuyFirstConsumable,
            ],
        ),
        // Vanilla shops only stock playing cards once the Magic Trick voucher
        // is owned; without a reliable way to acquire it the row reports SKIP.
        Scenario::macro_suite(
            "macro:buy_playing_card",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(30),
                Step::BuyFirstPlayingCard,
            ],
        ),
        // The client can only target a hand card while SELECTING_HAND; a
        // shop-opened pack has no hand, so this row reports SKIP with that
        // reason instead of claiming parity.
        Scenario::macro_suite(
            "macro:pack_target",
            vec![
                Step::ClearBlind,
                Step::Macro(MacroAction::CashOut),
                Step::SetMoney(20),
                Step::BuyFirstAffordablePack,
                Step::PickTargetPackCard,
            ],
        ),
        // Live tag/shop invariants on a seeded ante-1 run.
        Scenario::tag_shop("macro:tag_shop"),
    ]
}

fn boss_scenarios() -> Vec<Scenario> {
    let mut out: Vec<Scenario> = BossBlind::iter().map(Scenario::boss).collect();
    // Start-state only: the Needle must clamp the round to a single play.
    out.push(Scenario::boss_steps(
        BossBlind::Needle,
        "boss:needle:one_play",
        Vec::new(),
    ));
    // Action coverage: the generic suite only compares the forced start
    // state, so play a hand to exercise the Flint rounding and the Psychic
    // full-hand debuff.
    out.push(Scenario::boss_steps(
        BossBlind::Flint,
        "boss:flint:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Psychic,
        "boss:psychic:four_cards",
        vec![Step::PlayIndices(vec![0, 1, 2, 3])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Psychic,
        "boss:psychic:five_cards",
        vec![Step::PlayIndices(vec![0, 1, 2, 3, 4])],
    ));
    // Money-changing bosses: known starting dollars make the deltas
    // meaningful. Tooth can go negative; Ox zeroes dollars.
    out.push(
        Scenario::boss_steps(
            BossBlind::Tooth,
            "boss:tooth:three_cards",
            vec![Step::PlayIndices(vec![0, 1, 2])],
        )
        .with_initial(Some(10), None),
    );
    out.push(
        Scenario::boss_steps(
            BossBlind::Tooth,
            "boss:tooth:debt",
            vec![Step::PlayIndices(vec![0, 1, 2])],
        )
        .with_initial(Some(1), None),
    );
    // The Tooth charges per played card on every hand, not only the first.
    out.push(
        Scenario::boss_steps(
            BossBlind::Tooth,
            "boss:tooth:two_plays",
            vec![Step::PlayIndices(vec![0]), Step::PlayIndices(vec![0])],
        )
        .with_initial(Some(10), None),
    );
    // A fresh run's default most-played hand is High Card, so a one-card
    // play matches The Ox.
    out.push(
        Scenario::boss_steps(
            BossBlind::Ox,
            "boss:ox:high_card",
            vec![Step::PlayIndices(vec![0])],
        )
        .with_initial(Some(10), None),
    );
    // Two matching hands: each play zeroes dollars. Money is restored to $5
    // between plays so the second zeroing is observable.
    out.push(
        Scenario::boss_steps(
            BossBlind::Ox,
            "boss:ox:two_plays",
            vec![
                Step::PlayIndices(vec![0]),
                Step::SetMoney(5),
                Step::PlayIndices(vec![0]),
            ],
        )
        .with_initial(Some(10), None),
    );
    // No cards were played earlier this ante, so the first play scores. The
    // cross-blind case (Small -> Big -> Boss in one ante) is covered by the
    // fork unit test `test_pillar_debuffs_cards_played_in_earlier_blinds_of_the_ante`;
    // the live matrix can only force a boss directly from BLIND_SELECT, so it
    // does not reproduce a live multi-blind ante.
    out.push(Scenario::boss_steps(
        BossBlind::Pillar,
        "boss:pillar:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    // Cerulean Bell forces one card into every play. The client adds it even
    // when the requested indices omit it.
    out.push(Scenario::boss_steps(
        BossBlind::CeruleanBell,
        "boss:cerulean:play_forced",
        vec![Step::PlayForcedPlus(Vec::new())],
    ));
    // Two hands: the client re-picks the forced card after every draw; the
    // loop in `run_boss` mirrors each observed pick before the next play.
    out.push(Scenario::boss_steps(
        BossBlind::CeruleanBell,
        "boss:cerulean:two_plays",
        vec![
            Step::PlayForcedPlus(Vec::new()),
            Step::PlayForcedPlus(Vec::new()),
        ],
    ));
    // The Hook discards two held cards before scoring but must leave the
    // score, money, and discard count matching the client.
    out.push(Scenario::boss_steps(
        BossBlind::Hook,
        "boss:hook:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    // Two hands in a row: still no discard spent. The client's hook discard
    // uses `pseudoseed('hook')`, so the simulator's random pick is
    // distributionally correct but not seed-exact. Mirror only the card zones
    // between plays so the second play addresses the same live cards; score,
    // money, and the discard counter remain the simulator's own.
    out.push(Scenario::boss_steps(
        BossBlind::Hook,
        "boss:hook:two_plays",
        vec![
            Step::PlayIndices(vec![0]),
            Step::MirrorLiveCards,
            Step::PlayIndices(vec![0]),
        ],
    ));
    // The Fish sets `prepped` only after a played hand, so replacements stay
    // face-down but a discard before any hand draws face-up.
    out.push(Scenario::boss_steps(
        BossBlind::Fish,
        "boss:fish:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Fish,
        "boss:fish:discard_first",
        vec![Step::DiscardFirst],
    ));
    // Fish hides every replacement draw after the first played hand. Play a
    // visible card, then play the hidden replacement: it must reveal and the
    // next replacement must hide again.
    out.push(Scenario::boss_steps(
        BossBlind::Fish,
        "boss:fish:two_plays",
        vec![Step::PlayIndices(vec![0]), Step::PlayFirstHidden],
    ));
    // The House hides the opening deal; the first discard makes every
    // replacement draw face-up.
    out.push(Scenario::boss_steps(
        BossBlind::House,
        "boss:house:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::House,
        "boss:house:discard_first",
        vec![Step::DiscardFirst],
    ));
    // Discard one hidden opening card, then play another: the discard ends
    // the hidden opening (its replacement is face-up), while the played
    // hidden original must reveal and its replacement stay face-up.
    out.push(Scenario::boss_steps(
        BossBlind::House,
        "boss:house:discard_then_play",
        vec![Step::DiscardFirst, Step::PlayFirstHidden],
    ));
    // The Mark hides only drawn face cards, including replacements.
    out.push(Scenario::boss_steps(
        BossBlind::Mark,
        "boss:mark:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Mark,
        "boss:mark:discard_first",
        vec![Step::DiscardFirst],
    ));
    // Play a hidden or visible face card, then discard another face card:
    // played/discarded faces reveal and drawn faces hide. Two face cards are
    // added as fixtures because a random deal can contain none.
    let mut mark_faces = Scenario::boss_steps(
        BossBlind::Mark,
        "boss:mark:face_play_discard",
        vec![Step::PlayFirstFace, Step::DiscardFirstFace],
    );
    mark_faces.cards = vec![c("S_K", "BONUS"), c("H_Q", "BONUS")];
    out.push(mark_faces);
    // The Wheel hides each draw independently at 1/7. The client's
    // `pseudoseed('wheel')` stream cannot be reproduced here, so these rows
    // validate score/money but skip the hidden-set diff.
    out.push(Scenario::boss_steps(
        BossBlind::Wheel,
        "boss:wheel:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(Scenario::boss_steps(
        BossBlind::Wheel,
        "boss:wheel:discard_first",
        vec![Step::DiscardFirst],
    ));
    // Two hands: only score and money are compared because the client's
    // `pseudoseed('wheel')` hide rolls are distributional, not seed-exact.
    out.push(Scenario::boss_steps(
        BossBlind::Wheel,
        "boss:wheel:two_plays",
        vec![Step::PlayIndices(vec![0]), Step::PlayIndices(vec![0])],
    ));
    // Amber Acorn flips the whole Joker lineup face down and shuffles it at
    // blind start. Its `aajk` shuffle is distributionally, not seed,
    // equivalent in the simulator, so this row compares the hidden-id set and
    // score/money; it never compares the Joker order.
    out.push(
        Scenario::boss_steps(
            BossBlind::AmberAcorn,
            "boss:amber:jokers",
            vec![Step::PlayIndices(vec![0])],
        )
        // One Joker keeps the live score independent of Amber's random lineup
        // order. Multi-Joker permutation scoring is covered by unit tests.
        .with_jokers(&[j("j_joker")])
        .with_diff(DiffPolicy::BossAction),
    );
    // Verdant Leaf debuffs every playing card; selling any Joker disables it.
    out.push(Scenario::boss_steps(
        BossBlind::VerdantLeaf,
        "boss:verdant:play_first",
        vec![Step::PlayIndices(vec![0])],
    ));
    out.push(
        Scenario::boss_steps(
            BossBlind::VerdantLeaf,
            "boss:verdant:sell_joker_play",
            vec![Step::SellJoker(0), Step::PlayIndices(vec![0])],
        )
        .with_jokers(&[j("j_joker")]),
    );
    // Sell then play two hands: the boss stays disabled and all cards score.
    out.push(
        Scenario::boss_steps(
            BossBlind::VerdantLeaf,
            "boss:verdant:sell_joker_two_plays",
            vec![
                Step::SellJoker(0),
                Step::PlayIndices(vec![0]),
                Step::PlayIndices(vec![0]),
            ],
        )
        .with_jokers(&[j("j_joker")]),
    );
    // Cross-blind Pillar case: Small -> Big -> Boss in one ante. Kept last
    // because it starts a fresh run and is live-only.
    out.push(Scenario::pillar("pillar:small_big_boss"));
    out
}

pub(crate) fn scenarios() -> (Vec<Scenario>, Vec<String>) {
    let mut out = Vec::new();
    let mut skipped = Vec::new();

    // --- hand types ---------------------------------------------------
    out.push(Scenario::new(
        "hand:high_card",
        &[],
        &[c("H_A", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new("hand:pair", &[], &PAIR, &[], 4));
    out.push(Scenario::new("hand:two_pair", &[], &TWO_PAIR, &[], 4));
    out.push(Scenario::new("hand:trips", &[], &TRIPS, &[], 4));
    out.push(Scenario::new("hand:straight", &[], &STRAIGHT, &[], 4));
    out.push(Scenario::new("hand:flush", &[], &FLUSH, &[], 4));
    out.push(Scenario::new("hand:full_house", &[], &FULL_HOUSE, &[], 4));
    out.push(Scenario::new("hand:quads", &[], &QUADS, &[], 4));
    out.push(Scenario::new(
        "hand:straight_flush",
        &[],
        &STRAIGHT_FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new("hand:flush_five", &[], &FLUSH_FIVE, &[], 4));
    out.push(Scenario::new("hand:flush_house", &[], &FLUSH_HOUSE, &[], 4));

    // --- card modifiers ----------------------------------------------
    out.push(Scenario::new(
        "card:glass_x2",
        &[],
        &[c("H_K", "GLASS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:glass_poly",
        &[],
        &[ce("H_K", "GLASS", "POLYCHROME")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:bonus",
        &[],
        &[c("H_K", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new("card:mult", &[], &[c("H_K", "MULT")], &[], 4));
    out.push(Scenario::new(
        "card:foil",
        &[],
        &[ce("H_K", "BONUS", "FOIL")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:holo",
        &[],
        &[ce("H_K", "BONUS", "HOLO")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:poly",
        &[],
        &[ce("H_K", "BONUS", "POLYCHROME")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:stone",
        &[],
        &[c("H_K", "STONE")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:stone_poly",
        &[],
        &[ce("H_K", "STONE", "POLYCHROME")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:gold_seal",
        &[],
        &[cs("H_K", "BONUS", "GOLD")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:red_seal_glass",
        &[],
        &[cs("H_K", "GLASS", "RED")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "card:lucky",
        &[],
        &[c("H_2", "LUCKY")],
        &[],
        4,
    ));
    out.push(Scenario::new("card:wild_flush", &[], &WILD_FLUSH, &[], 4));
    out.push(Scenario::new(
        "card:steel_held",
        &[],
        &STEEL_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new("card:gold_held", &[], &GOLD_HELD, &[1], 4));

    // --- every implemented joker with a toolbox hand -----------------
    for joker in Jokers::iter() {
        if !joker.is_implemented() {
            skipped.push(joker.id().to_string());
            continue;
        }
        let key = joker.id();
        out.push(Scenario::new(
            format!("joker:{key}"),
            &[j(key)],
            &TOOLBOX,
            &[],
            4,
        ));
    }

    // --- jokers with conditions the toolbox does not satisfy ---------
    out.push(Scenario::new(
        "joker:j_jolly@pair",
        &[j("j_jolly")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_sly@pair",
        &[j("j_sly")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_duo@pair",
        &[j("j_duo")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_zany@trips",
        &[j("j_zany")],
        &TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_wily@trips",
        &[j("j_wily")],
        &TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_trio@trips",
        &[j("j_trio")],
        &TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mad@two_pair",
        &[j("j_mad")],
        &TWO_PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_clever@two_pair",
        &[j("j_clever")],
        &TWO_PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_crazy@straight",
        &[j("j_crazy")],
        &STRAIGHT,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_devious@straight",
        &[j("j_devious")],
        &STRAIGHT,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_order@straight",
        &[j("j_order")],
        &STRAIGHT,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_droll@flush",
        &[j("j_droll")],
        &FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_crafty@flush",
        &[j("j_crafty")],
        &FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_tribe@flush",
        &[j("j_tribe")],
        &FLUSH,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_family@quads",
        &[j("j_family")],
        &QUADS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_half@three_cards",
        &[j("j_half")],
        &[c("H_A", "BONUS"), c("D_K", "BONUS"), c("C_Q", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_fibonacci@flush",
        &[j("j_fibonacci")],
        &FIB_HEARTS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_scary_face@trips",
        &[j("j_scary_face")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_smiley@trips",
        &[j("j_smiley")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@trips",
        &[j("j_photograph")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_sock_and_buskin@trips",
        &[j("j_sock_and_buskin")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_raised_fist@held_low",
        &[j("j_raised_fist")],
        &RAISED_FIST,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_shoot_the_moon@held_queens",
        &[j("j_shoot_the_moon")],
        &SHOOT_MOON,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_baron@held_kings",
        &[j("j_baron")],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_vampire@stone",
        &[j("j_vampire")],
        &[c("H_A", "BONUS"), c("H_2", "STONE")],
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blueprint@baron_mime",
        &[j("j_blueprint"), j("j_baron"), j("j_mime")],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blueprint@mime_baron",
        &[j("j_blueprint"), j("j_mime"), j("j_baron")],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blueprint@baron_mime_duo",
        &[
            j("j_blueprint"),
            j("j_baron"),
            j("j_mime"),
            j("j_joker"),
            j("j_duo"),
        ],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blueprint@baron_mime_duo_small",
        &[
            j("j_blueprint"),
            j("j_baron"),
            j("j_mime"),
            j("j_joker"),
            j("j_duo"),
        ],
        &[c("H_2", "BONUS"), c("D_2", "BONUS")],
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mime@baron_kings",
        &[j("j_mime"), j("j_baron")],
        &FLUSH_FIVE,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mime@baron_red_kings",
        &[j("j_mime"), j("j_baron")],
        &BARON_RED_KINGS,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mime@baron_red_kings_small",
        &[j("j_mime"), j("j_baron")],
        &BARON_RED_KINGS,
        &[0, 1, 2, 3],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_mime@held_steel",
        &[j("j_mime")],
        &STEEL_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_steel_joker@held_steel",
        &[j("j_steel_joker")],
        &STEEL_TWO_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_stone@held_stone",
        &[j("j_stone")],
        &STONE_TWO_HELD,
        &[0, 1],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_blue_joker@deck",
        &[j("j_blue_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_banner@discards",
        &[j("j_banner")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_bull@money",
        &[j("j_bull")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_stencil@slots",
        &[j("j_stencil")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_baseball@two_uncommon",
        &[j("j_baseball"), j("j_mime"), j("j_steel_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_bloodstone@hearts",
        &[j("j_bloodstone")],
        &HEARTS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_business@trips",
        &[j("j_business")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_ticket@gold",
        &[j("j_ticket")],
        &GOLD_TRIPS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_rough_gem@diamonds",
        &[j("j_rough_gem")],
        &DIAMONDS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_reserved_parking@held_faces",
        &[j("j_reserved_parking")],
        &FACE_HELD,
        &[2],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_hack@low_straight",
        &[j("j_hack")],
        &STRAIGHT_LOW,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_hanging_chad@toolbox",
        &[j("j_hanging_chad")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_ride_the_bus@no_face",
        &[j("j_ride_the_bus")],
        &LOW,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_green_joker@toolbox",
        &[j("j_green_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_trousers@two_pair",
        &[j("j_trousers")],
        &TWO_PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_obelisk@toolbox",
        &[j("j_obelisk")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_wee@twos",
        &[j("j_wee")],
        &TWOS,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_acrobat@final_hand",
        &[j("j_acrobat")],
        &TOOLBOX,
        &[],
        1,
    ));
    out.push(Scenario::new(
        "joker:j_dusk@final_hand",
        &[j("j_dusk")],
        &TOOLBOX,
        &[],
        1,
    ));
    out.push(Scenario::new(
        "joker:j_midas_mask@trips",
        &[j("j_midas_mask")],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_pareidolia@toolbox",
        &[j("j_pareidolia")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_baseball@with_edition",
        &[je("j_baseball", "POLYCHROME")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_green_joker@x2",
        &[j("j_green_joker"), j("j_green_joker")],
        &SINGLE_ACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_hanging_chad@glass_first",
        &[
            je("j_photograph", "FOIL"),
            je("j_abstract", "HOLO"),
            je("j_hanging_chad", "FOIL"),
            j("j_scary_face"),
            j("j_half"),
        ],
        &[
            c("H_K", "GLASS"),
            c("D_K", "BONUS"),
            c("C_9", "BONUS"),
            c("S_7", "BONUS"),
            c("H_4", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_smiley@full_order",
        &[
            j("j_smiley"),
            je("j_photograph", "FOIL"),
            j("j_gros_michel"),
            j("j_flash"),
            j("j_constellation"),
        ],
        &TRIPS_FACE,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_smiley@photo_order",
        &[j("j_smiley"), je("j_photograph", "FOIL")],
        &[c("H_K", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@smiley_order",
        &[je("j_photograph", "FOIL"), j("j_smiley")],
        &[c("H_K", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@additive_order",
        &[
            j("j_popcorn"),
            j("j_abstract"),
            j("j_photograph"),
            j("j_mime"),
            j("j_steel_joker"),
        ],
        &[c("H_J", "BONUS")],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "joker:j_photograph@holo_foil",
        &[
            j("j_popcorn"),
            je("j_abstract", "HOLO"),
            je("j_photograph", "FOIL"),
        ],
        &[c("H_J", "BONUS")],
        &[],
        4,
    ));

    // --- Structural jokers / hand rules ------------------------------
    out.push(Scenario::new(
        "rule:four_fingers_flush4",
        &[j("j_four_fingers")],
        &[
            c("H_A", "BONUS"),
            c("H_K", "BONUS"),
            c("H_Q", "BONUS"),
            c("H_9", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:four_fingers_straight4",
        &[j("j_four_fingers")],
        &[
            c("H_2", "BONUS"),
            c("D_3", "BONUS"),
            c("C_4", "BONUS"),
            c("S_5", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:shortcut_gapped_straight",
        &[j("j_shortcut")],
        &[
            c("H_2", "BONUS"),
            c("D_3", "BONUS"),
            c("C_5", "BONUS"),
            c("S_6", "BONUS"),
            c("H_7", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:smeared_red_flush",
        &[j("j_smeared")],
        &[
            c("H_A", "BONUS"),
            c("D_K", "BONUS"),
            c("H_Q", "BONUS"),
            c("D_J", "BONUS"),
            c("H_9", "BONUS"),
        ],
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:smeared_lusty",
        &[j("j_smeared"), j("j_lusty_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:splash_pair_kickers",
        &[j("j_splash")],
        &PAIR,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:blueprint_copies_right",
        &[j("j_blueprint"), j("j_joker")],
        &TOOLBOX,
        &[],
        4,
    ));
    out.push(Scenario::new(
        "rule:brainstorm_copies_left",
        &[j("j_joker"), j("j_brainstorm")],
        &TOOLBOX,
        &[],
        4,
    ));

    out.extend(exotic_scenarios());
    out.extend(planner_scenarios());
    out.extend(boss_scenarios());
    out.extend(macro_scenarios());

    (out, skipped)
}

fn advance_to_select() -> Vec<Step> {
    vec![
        Step::ClearBlind,
        Step::CashOut,
        Step::NextRound,
        Step::SelectBlind,
        Step::Wait(500),
        Step::Refresh,
    ]
}

fn exotic_scenarios() -> Vec<Scenario> {
    // --- blind selection / round start --------------------------------
    let mut out = vec![
        Scenario::exotic(
            "exotic:blind:marble",
            &[j("j_marble")],
            &[],
            advance_to_select(),
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            stone_count: true,
            ..Default::default()
        })),
    ];
    out.push(Scenario::exotic(
        "exotic:blind:burglar",
        &[j("j_burglar")],
        &[],
        advance_to_select(),
    ));
    out.push(
        Scenario::exotic(
            "exotic:blind:cartomancer",
            &[j("j_cartomancer")],
            &[],
            advance_to_select(),
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            consumable_types: true,
            ..Default::default()
        })),
    );
    out.push(
        Scenario::exotic(
            "exotic:blind:riff_raff",
            &[j("j_riff_raff")],
            &[],
            advance_to_select(),
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            joker_rarities: true,
            allow_random_side_effects: true,
            ..Default::default()
        })),
    );
    out.push(Scenario::exotic(
        "exotic:blind:ceremonial",
        &[j("j_ceremonial"), j("j_joker")],
        &[],
        advance_to_select(),
    ));
    out.push(Scenario::exotic(
        "exotic:blind:madness",
        &[j("j_madness"), j("j_joker")],
        &[],
        advance_to_select(),
    ));
    out.push(
        Scenario::exotic(
            "exotic:blind:certificate",
            &[j("j_certificate")],
            &[],
            vec![
                Step::ClearBlind,
                Step::CashOut,
                Step::NextRound,
                Step::SelectBlind,
                Step::Wait(2000),
                Step::Refresh,
            ],
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            seal_count: true,
            ..Default::default()
        })),
    );

    // --- first hand / first discard -----------------------------------
    out.push(Scenario::exotic(
        "exotic:first:dna",
        &[j("j_dna")],
        &SINGLE_ACE,
        vec![Step::PlayAdded(vec![0])],
    ));
    out.push(
        Scenario::exotic(
            "exotic:first:sixth_sense",
            &[j("j_sixth_sense")],
            &SINGLE_SIX,
            vec![Step::PlayAdded(vec![0])],
        )
        .with_diff(DiffPolicy::Invariants(InvariantFlags {
            consumable_types: true,
            ..Default::default()
        })),
    );
    out.push(Scenario::exotic(
        "exotic:first:burnt",
        &[j("j_burnt")],
        &STRAIGHT,
        vec![Step::DiscardAdded(vec![0, 1, 2, 3, 4])],
    ));
    out.push(
        Scenario::exotic(
            "exotic:first:trading",
            &[j("j_trading")],
            &SINGLE_ACE,
            vec![Step::DiscardAdded(vec![0])],
        )
        .with_initial(Some(0), None),
    );
    out.push(
        Scenario::exotic(
            "exotic:discard:faceless",
            &[j("j_faceless")],
            &FACELESS_CARDS,
            vec![Step::DiscardAdded(vec![0, 1, 2])],
        )
        .with_initial(Some(0), None),
    );

    // --- discard-specific / selectors ---------------------------------
    out.push(Scenario::exotic(
        "exotic:green:x2_play_discard",
        &[j("j_green_joker"), j("j_green_joker")],
        &[c("H_A", "BONUS"), c("D_K", "BONUS")],
        vec![Step::PlayAdded(vec![0]), Step::DiscardFirst],
    ));
    out.push(Scenario::exotic(
        "exotic:green:play_discard",
        &[j("j_green_joker")],
        &[c("H_A", "BONUS"), c("D_K", "BONUS")],
        vec![Step::PlayAdded(vec![0]), Step::DiscardFirst],
    ));
    out.push(Scenario::exotic(
        "exotic:discard:ramen",
        &[j("j_ramen")],
        &RAMEN_CARDS,
        vec![Step::DiscardAdded(vec![0, 1, 2, 3, 4])],
    ));
    out.push(Scenario::exotic(
        "exotic:discard:castle",
        &[j("j_castle")],
        &[],
        vec![
            Step::AddSelectorCards {
                key: "j_castle",
                count: 5,
            },
            Step::DiscardSelectorCards {
                key: "j_castle",
                count: 5,
            },
        ],
    ));
    out.push(
        Scenario::exotic(
            "exotic:discard:mail",
            &[j("j_mail")],
            &[],
            vec![
                Step::AddSelectorCards {
                    key: "j_mail",
                    count: 3,
                },
                Step::DiscardSelectorCards {
                    key: "j_mail",
                    count: 3,
                },
            ],
        )
        .with_initial(Some(0), None),
    );

    // --- end of blind / round end -------------------------------------
    out.push(
        Scenario::exotic(
            "exotic:end:golden",
            &[j("j_golden")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:cloud9",
            &[j("j_cloud_9")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:rocket",
            &[j("j_rocket")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:delayed",
            &[j("j_delayed_grat")],
            &[],
            vec![Step::ClearBlind, Step::CashOut],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic("exotic:end:egg", &[j("j_egg")], &[], vec![Step::ClearBlind])
            .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:turtle",
            &[j("j_turtle_bean")],
            &[],
            vec![Step::ClearBlind],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:popcorn",
            &[j("j_popcorn")],
            &[],
            vec![Step::ClearBlind],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:invisible",
            &[j("j_invisible")],
            &[],
            vec![Step::ClearBlind],
        )
        .with_diff(DiffPolicy::Economy),
    );
    out.push(
        Scenario::exotic(
            "exotic:end:gift",
            &[j("j_gift"), j("j_joker")],
            &[],
            vec![Step::ClearBlind],
        )
        .with_diff(DiffPolicy::Economy),
    );

    // --- base-scoring condition gaps ----------------------------------
    out.push(
        Scenario::exotic(
            "exotic:condition:mystic_summit",
            &[j("j_mystic_summit")],
            &SINGLE_ACE,
            vec![Step::PlayAdded(vec![0])],
        )
        .with_initial(None, Some(0)),
    );
    out.push(Scenario::exotic(
        "exotic:condition:square",
        &[j("j_square")],
        &FOUR_CARDS,
        vec![Step::PlayAdded(vec![0, 1, 2, 3])],
    ));
    out.push(
        Scenario::exotic(
            "exotic:condition:bootstraps",
            &[j("j_bootstraps")],
            &SINGLE_ACE,
            vec![Step::PlayAdded(vec![0])],
        )
        .with_initial(Some(23), None),
    );
    out.push(Scenario::exotic(
        "exotic:condition:swashbuckler",
        &[j("j_swashbuckler"), j("j_joker")],
        &SINGLE_ACE,
        vec![Step::PlayAdded(vec![0])],
    ));
    out.push(Scenario::exotic(
        "exotic:condition:hiker",
        &[j("j_hiker")],
        &SINGLE_ACE,
        vec![Step::PlayAdded(vec![0])],
    ));

    out
}
