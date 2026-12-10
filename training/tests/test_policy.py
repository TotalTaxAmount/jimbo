"""Standard-library tests for action features and Q targets."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.policy import (  # noqa: E402
    ACTION_FEATURE_DIM,
    ACTION_FEATURE_NAMES,
    ACTION_FEATURE_VERSION,
    ACTION_KINDS,
    INTENT_FEATURE_NAMES,
    INTENT_KINDS,
    MAX_ACTION_TARGETS,
    _game_win_rate,
    build_q_target,
    encode_action,
)


def _at(features: tuple[float, ...], name: str) -> float:
    return features[ACTION_FEATURE_NAMES.index(name)]


def _action(index: int, key: str, action: object) -> dict[str, object]:
    return {"index": index, "key": key, "action": action}


def _stat(
    key: str,
    legal_index: int,
    *,
    trials: int = 2,
    mean_final_ante: float = 1.0,
    final_antes: tuple[int, ...] = (1,),
    game_win_rate: float | None = None,
) -> dict[str, object]:
    stat: dict[str, object] = {
        "key": key,
        "legal_index": legal_index,
        "trials": trials,
        "mean_final_ante": mean_final_ante,
        "final_antes": list(final_antes),
    }
    if game_win_rate is not None:
        stat["game_win_rate"] = game_win_rate
    return stat


def _record(
    actions: list[dict[str, object]],
    stats: list[dict[str, object]],
    *,
    chosen_key: str | None = None,
    ante_cap: int | None = None,
    ante_end: int = 8,
    stage: str = "shop",
) -> dict[str, object]:
    search: dict[str, object] = {
        "stats": stats,
        "chosen_key": chosen_key,
    }
    if ante_cap is not None:
        search["ante_cap"] = ante_cap
    return {
        "stage": stage,
        "observation": {"stage": stage, "ante_end": ante_end},
        "legal_actions": actions,
        "search": search,
    }


class ActionFeatureTestCase(unittest.TestCase):
    def test_feature_manifest_is_consistent(self) -> None:
        self.assertEqual(ACTION_FEATURE_VERSION, 4)
        self.assertEqual(ACTION_FEATURE_DIM, len(ACTION_FEATURE_NAMES))
        self.assertEqual(ACTION_FEATURE_DIM, 52)
        self.assertEqual(len(set(ACTION_FEATURE_NAMES)), ACTION_FEATURE_DIM)
        self.assertEqual(len(ACTION_KINDS), 18)
        self.assertEqual(
            ACTION_KINDS[-3:],
            ("ContinueBlind", "BlindIntent", "BuyAndUseConsumable"),
        )
        self.assertEqual(len(INTENT_FEATURE_NAMES), 10)
        self.assertEqual(INTENT_KINDS, ("Clear", "Farm", "Dig", "Setup"))
        self.assertEqual(MAX_ACTION_TARGETS, 8)

        features = encode_action({"action": "CashOut"})
        self.assertEqual(len(features), ACTION_FEATURE_DIM)
        self.assertEqual(len(ACTION_FEATURE_NAMES), len(features))

    def test_buy_and_use_consumable_encodes_as_a_slot_action(self) -> None:
        features = encode_action({"BuyAndUseConsumable": 2})
        self.assertEqual(
            features[ACTION_KINDS.index("BuyAndUseConsumable")], 1.0
        )
        self.assertEqual(ACTION_KINDS.index("BuyAndUseConsumable"), 17)
        self.assertEqual(_at(features, "slot/has_slot"), 1.0)
        self.assertEqual(_at(features, "slot/slot_norm"), 2.0 / 8.0)
        self.assertEqual(_at(features, "blind/has_blind"), 0.0)
        self.assertEqual(_at(features, "targets/target_count"), 0.0)
        self.assertEqual(sum(_at(features, name) for name in INTENT_FEATURE_NAMES), 0.0)

    def test_old_kind_columns_keep_their_v3_values(self) -> None:
        # The v4 layout inserts BuyAndUseConsumable at 17, so every old column
        # from slot/has_slot (17) onward is now one position later.
        self.assertEqual(ACTION_FEATURE_NAMES[16], "action_kind/BlindIntent")
        self.assertEqual(ACTION_FEATURE_NAMES[17], "action_kind/BuyAndUseConsumable")
        self.assertEqual(ACTION_FEATURE_NAMES[18], "slot/has_slot")
        features = encode_action({"BuyJoker": 1})
        self.assertEqual(features[ACTION_KINDS.index("BuyJoker")], 1.0)
        self.assertEqual(features[17], 0.0)
        self.assertEqual(features[18], 1.0)
        self.assertEqual(features[19], 1.0 / 8.0)

    def test_unit_variant_encodes_only_the_kind(self) -> None:
        for kind in ("CashOut", "Reroll", "LeaveShop", "SkipPack", "ContinueBlind"):
            with self.subTest(kind=kind):
                features = encode_action({"action": kind})
                self.assertEqual(features[ACTION_KINDS.index(kind)], 1.0)
                self.assertEqual(sum(features[: len(ACTION_KINDS)]), 1.0)
                self.assertEqual(_at(features, "slot/has_slot"), 0.0)
                self.assertEqual(_at(features, "blind/has_blind"), 0.0)
                self.assertEqual(_at(features, "targets/target_count"), 0.0)
                self.assertEqual(sum(features[len(ACTION_KINDS) :]), 0.0)

    def test_continue_blind_round_trips_bare_and_wrapped(self) -> None:
        wrapped = encode_action({"action": "ContinueBlind"})
        bare = encode_action("ContinueBlind")
        null_payload = encode_action({"action": {"ContinueBlind": None}})

        self.assertEqual(wrapped, bare)
        self.assertEqual(wrapped, null_payload)
        self.assertEqual(wrapped[ACTION_KINDS.index("ContinueBlind")], 1.0)
        self.assertEqual(wrapped[ACTION_KINDS.index("BlindIntent")], 0.0)

    def test_blind_stage_sell_joker_encodes_slot_only(self) -> None:
        features = encode_action(
            {"action": {"SellJoker": 2}},
            stage="blind",
            observation={"stage": "blind"},
        )
        self.assertEqual(features[ACTION_KINDS.index("SellJoker")], 1.0)
        self.assertEqual(_at(features, "slot/has_slot"), 1.0)
        self.assertEqual(_at(features, "slot/slot_norm"), 2.0 / 8.0)
        self.assertEqual(_at(features, "blind/has_blind"), 0.0)
        self.assertEqual(_at(features, "targets/target_count"), 0.0)
        # The stage must not change the encoded structure; the index is the
        # only Joker information, never an identity or hidden-state field.
        self.assertEqual(features, encode_action({"action": {"SellJoker": 2}}))

    def test_tuple_variant_encodes_slot(self) -> None:
        features = encode_action({"action": {"BuyJoker": 3}})
        self.assertEqual(features[ACTION_KINDS.index("BuyJoker")], 1.0)
        self.assertEqual(_at(features, "slot/has_slot"), 1.0)
        self.assertEqual(_at(features, "slot/slot_norm"), 3.0 / 8.0)
        self.assertEqual(_at(features, "blind/has_blind"), 0.0)
        self.assertEqual(_at(features, "targets/target_count"), 0.0)

    def test_select_blind_encodes_blind(self) -> None:
        features = encode_action({"action": {"SelectBlind": "Small"}})
        self.assertEqual(features[ACTION_KINDS.index("SelectBlind")], 1.0)
        self.assertEqual(_at(features, "blind/has_blind"), 1.0)
        self.assertEqual(_at(features, "blind/small"), 1.0)
        self.assertEqual(_at(features, "blind/big"), 0.0)
        self.assertEqual(_at(features, "blind/boss"), 0.0)
        self.assertEqual(_at(features, "blind/none"), 0.0)
        self.assertEqual(_at(features, "slot/has_slot"), 0.0)
        self.assertEqual(_at(features, "targets/target_count"), 0.0)

    def test_use_consumable_encodes_slot_and_sorted_targets(self) -> None:
        features = encode_action(
            {"action": {"UseConsumable": {"index": 1, "targets": [2, 0]}}}
        )
        self.assertEqual(features[ACTION_KINDS.index("UseConsumable")], 1.0)
        self.assertEqual(_at(features, "slot/has_slot"), 1.0)
        self.assertEqual(_at(features, "slot/slot_norm"), 1.0 / 8.0)
        self.assertEqual(_at(features, "targets/target_count"), 2.0 / 8.0)
        self.assertEqual(_at(features, "target_0/present"), 1.0)
        self.assertEqual(_at(features, "target_0/index"), 0.0)
        self.assertEqual(_at(features, "target_1/present"), 1.0)
        self.assertEqual(_at(features, "target_1/index"), 2.0 / 8.0)
        self.assertEqual(_at(features, "target_2/present"), 0.0)

    def test_pick_pack_card_encodes_slot_and_targets(self) -> None:
        features = encode_action(
            {"action": {"PickPackCard": {"index": 2, "targets": [3]}}}
        )
        self.assertEqual(features[ACTION_KINDS.index("PickPackCard")], 1.0)
        self.assertEqual(_at(features, "slot/has_slot"), 1.0)
        self.assertEqual(_at(features, "slot/slot_norm"), 2.0 / 8.0)
        self.assertEqual(_at(features, "targets/target_count"), 1.0 / 8.0)
        self.assertEqual(_at(features, "target_0/present"), 1.0)
        self.assertEqual(_at(features, "target_0/index"), 3.0 / 8.0)

    def test_malformed_actions_are_finite_and_do_not_crash(self) -> None:
        malformed = (
            None,
            42,
            [1, 2],
            {"Bogus": 0},
            {"UseConsumable": "bad"},
            {"PickPackCard": {"index": "x", "targets": "bad"}},
            {"BuyJoker": "x"},
            {"SelectBlind": 3},
            {"CashOut": {"unexpected": True}},
            {},
        )
        for action in malformed:
            with self.subTest(action=action):
                features = encode_action({"action": action})
                self.assertEqual(len(features), ACTION_FEATURE_DIM)
                self.assertTrue(all(math.isfinite(value) for value in features))
                self.assertTrue(all(-10.0 <= value <= 10.0 for value in features))
                self.assertLessEqual(sum(features[: len(ACTION_KINDS)]), 1.0)

    def test_bare_serialized_action_is_accepted(self) -> None:
        self.assertEqual(
            encode_action({"BuyJoker": 1}),
            encode_action({"action": {"BuyJoker": 1}}),
        )

    def test_use_consumable_has_no_intent_block(self) -> None:
        features = encode_action(
            {"action": {"UseConsumable": {"index": 0, "targets": [1]}}}
        )
        self.assertEqual(features[ACTION_KINDS.index("BlindIntent")], 0.0)
        self.assertEqual(_at(features, "intent/has_intent"), 0.0)
        self.assertEqual(sum(_at(features, name) for name in INTENT_FEATURE_NAMES), 0.0)

    def _assert_intent_block(
        self,
        intent: object,
        kind: str,
        *,
        play_count: int = 0,
        discard_count: int = 0,
        risk_floor: float = 0.0,
        max_discards: int = 0,
        max_hands: int = 0,
    ) -> None:
        features = encode_action(intent)
        self.assertEqual(len(features), ACTION_FEATURE_DIM)
        self.assertTrue(all(math.isfinite(value) for value in features))
        self.assertEqual(features[ACTION_KINDS.index("BlindIntent")], 1.0)
        self.assertEqual(_at(features, "intent/has_intent"), 1.0)
        for candidate in INTENT_KINDS:
            self.assertEqual(
                _at(features, f"intent/kind/{candidate}"),
                1.0 if candidate == kind else 0.0,
            )
        self.assertAlmostEqual(
            _at(features, "intent/play_count_norm"), play_count / 8.0
        )
        self.assertAlmostEqual(
            _at(features, "intent/discard_count_norm"), discard_count / 8.0
        )
        self.assertAlmostEqual(_at(features, "intent/risk_floor"), risk_floor)
        self.assertAlmostEqual(
            _at(features, "intent/max_discards_norm"), max_discards / 8.0
        )
        self.assertAlmostEqual(
            _at(features, "intent/max_hands_norm"), max_hands / 8.0
        )

    def test_blind_intent_variants_encode_the_fixed_block(self) -> None:
        self._assert_intent_block("Clear", "Clear")
        self._assert_intent_block(
            {"Farm": {"risk_floor": 0.8}}, "Farm", risk_floor=0.8
        )
        self._assert_intent_block(
            {"Dig": {"risk_floor": 0.8, "max_discards": 2, "max_hands": 3}},
            "Dig",
            risk_floor=0.8,
            max_discards=2,
            max_hands=3,
        )
        self._assert_intent_block(
            {"Setup": {"play_count": 1, "discard_count": 0}},
            "Setup",
            play_count=1,
        )
        self._assert_intent_block(
            {"Setup": {"play_count": 0, "discard_count": 1}},
            "Setup",
            discard_count=1,
        )

    def test_bare_and_wrapped_intents_are_equivalent(self) -> None:
        farm = {"Farm": {"risk_floor": 0.8}}
        self.assertEqual(encode_action(farm), encode_action({"action": farm}))
        self.assertEqual(encode_action("Clear"), encode_action({"action": "Clear"}))

    def test_malformed_intents_keep_blind_intent_kind_and_zero_block(self) -> None:
        malformed = (
            "Farm",
            {"Farm": {"risk_floor": "high"}},
            {"Dig": {"risk_floor": 0.8, "max_discards": 2}},
            {"Setup": {"play_count": 1}},
            {"Clear": {"unexpected": True}},
        )
        for intent in malformed:
            with self.subTest(intent=intent):
                features = encode_action(intent)
                self.assertEqual(features[ACTION_KINDS.index("BlindIntent")], 1.0)
                self.assertEqual(
                    sum(_at(features, name) for name in INTENT_FEATURE_NAMES), 0.0
                )
                self.assertTrue(all(math.isfinite(value) for value in features))


class QTargetTestCase(unittest.TestCase):
    def test_q_win_uses_explicit_rate_then_fallback(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        stats = [
            _stat("a", 0, final_antes=(8, 8), game_win_rate=0.25),
            _stat("b", 1, final_antes=(4, 8)),
        ]
        target = build_q_target(_record(actions, stats, ante_cap=8))
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.stage, "shop")
        self.assertEqual(target.keys, ("a", "b"))
        self.assertEqual(target.legal_indices, (0, 1))
        self.assertEqual(target.action_mask, (True, True))
        self.assertAlmostEqual(target.q_win[0], 0.25)
        self.assertAlmostEqual(target.q_win[1], 0.5)
        self.assertEqual(len(target.action_features), 2)
        self.assertEqual(len(target.action_features[0]), ACTION_FEATURE_DIM)
        self.assertEqual(target.action_features[1], encode_action(actions[1]))

    def test_depth_histogram_sums_to_one_and_clamps_antes(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        stats = [
            _stat("a", 0, final_antes=(0, 1, 39, 40)),
            _stat("b", 1, final_antes=(5,)),
        ]
        target = build_q_target(_record(actions, stats))
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(len(target.q_depth), 2)
        self.assertEqual(len(target.q_depth[0]), 38)
        self.assertAlmostEqual(sum(target.q_depth[0]), 1.0)
        self.assertAlmostEqual(target.q_depth[0][0], 0.5)
        self.assertAlmostEqual(target.q_depth[0][-1], 0.5)
        self.assertAlmostEqual(sum(target.q_depth[1]), 1.0)
        self.assertAlmostEqual(target.q_depth[1][4], 1.0)

    def test_min_trials_filters_actions(self) -> None:
        actions = [
            _action(0, "a", "Reroll"),
            _action(1, "b", "LeaveShop"),
            _action(2, "c", "CashOut"),
        ]
        stats = [
            _stat("a", 0, trials=1, final_antes=(1,)),
            _stat("b", 1, trials=2, final_antes=(2,)),
            _stat("c", 2, trials=2, final_antes=(3,)),
        ]
        target = build_q_target(_record(actions, stats))
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.keys, ("b", "c"))

        relaxed = build_q_target(_record(actions, stats), min_trials=1)
        self.assertIsNotNone(relaxed)
        assert relaxed is not None
        self.assertEqual(relaxed.keys, ("a", "b", "c"))

    def test_missing_final_antes_and_fewer_than_two_actions(self) -> None:
        actions = [
            _action(0, "a", "Reroll"),
            _action(1, "b", "LeaveShop"),
            _action(2, "c", "CashOut"),
        ]
        stats = [
            _stat("a", 0, final_antes=()),
            _stat("b", 1, final_antes=(2,)),
            _stat("c", 2, final_antes=(3,)),
        ]
        target = build_q_target(_record(actions, stats))
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.keys, ("b", "c"))

        self.assertIsNone(
            build_q_target(
                _record(
                    actions[:2],
                    [
                        _stat("a", 0, final_antes=()),
                        _stat("b", 1, final_antes=(2,)),
                    ],
                )
            )
        )

        self.assertIsNone(build_q_target(_record(actions, [])))
        self.assertIsNone(
            build_q_target({"stage": "shop", "legal_actions": actions, "search": {}})
        )
        self.assertIsNone(build_q_target({"stage": "shop", "legal_actions": actions}))
        self.assertIsNone(
            build_q_target({"stage": "shop", "legal_actions": actions, "search": None})
        )

    def test_stale_and_unknown_indices_are_skipped(self) -> None:
        actions = [
            _action(0, "a", "Reroll"),
            _action(1, "b", "LeaveShop"),
            _action(2, "c", "CashOut"),
        ]
        stats = [
            # Stale index: "b" lives at 1, not 0. Q never recovers by key.
            _stat("b", 0, final_antes=(5,)),
            # Out-of-range index and unknown key.
            _stat("a", 5, final_antes=(9,)),
            _stat("ghost", 2, final_antes=(9,)),
            _stat("a", 0, final_antes=(1,)),
            _stat("c", 2, final_antes=(3,)),
        ]
        target = build_q_target(_record(actions, stats))
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.keys, ("a", "c"))
        self.assertEqual(target.legal_indices, (0, 2))
        self.assertEqual(len(target.q_win), 2)

        only_stale = build_q_target(
            _record(actions, [_stat("b", 0, final_antes=(5,))])
        )
        self.assertIsNone(only_stale)

    def test_tied_actions_keep_a_q_target(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        stats = [
            _stat("a", 0, mean_final_ante=5.0, final_antes=(5,)),
            _stat("b", 1, mean_final_ante=5.0, final_antes=(5,)),
        ]
        record = _record(actions, stats)
        target = build_q_target(record)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.q_win, (0.0, 0.0))
        self.assertEqual(target.q_depth[0], target.q_depth[1])


class GameWinRateFallbackTestCase(unittest.TestCase):
    def _rate(
        self,
        *,
        cap: int | None,
        final_antes: tuple[int, ...],
        ante_end: int = 8,
        wins: int | None = None,
        win_rate: float | None = None,
        game_win_rate: float | None = None,
    ) -> float:
        stat: dict[str, object] = {"final_antes": list(final_antes)}
        if wins is not None:
            stat["wins"] = wins
        if win_rate is not None:
            stat["win_rate"] = win_rate
        if game_win_rate is not None:
            stat["game_win_rate"] = game_win_rate
        search: dict[str, object] = {}
        if cap is not None:
            search["ante_cap"] = cap
        return _game_win_rate(stat, search, {"ante_end": ante_end})

    def test_cap_eight_boss_loss_is_not_a_game_win(self) -> None:
        self.assertEqual(
            self._rate(cap=8, final_antes=(8,), wins=0, win_rate=0.0), 0.0
        )

    def test_cap_eight_boss_win_is_a_game_win(self) -> None:
        self.assertEqual(
            self._rate(cap=8, final_antes=(8,), wins=1, win_rate=1.0), 1.0
        )

    def test_cap_eight_mixed_wins_use_the_cap_relative_count(self) -> None:
        self.assertAlmostEqual(self._rate(cap=8, final_antes=(8, 8), wins=1), 0.5)

    def test_cap_above_eight_only_deeper_antes_are_game_wins(self) -> None:
        self.assertAlmostEqual(self._rate(cap=10, final_antes=(8, 9)), 0.5)

    def test_explicit_game_win_rate_wins_over_the_fallback(self) -> None:
        self.assertAlmostEqual(
            self._rate(
                cap=10,
                final_antes=(8, 9),
                wins=0,
                win_rate=0.0,
                game_win_rate=0.25,
            ),
            0.25,
        )


if __name__ == "__main__":
    unittest.main()
