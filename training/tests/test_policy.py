"""Standard-library tests for action features and soft policy targets."""

from __future__ import annotations

import dataclasses
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.dataset import build_runs, iter_samples  # noqa: E402
from jimbo_rl.policy import (  # noqa: E402
    ACTION_FEATURE_DIM,
    ACTION_FEATURE_NAMES,
    ACTION_FEATURE_VERSION,
    ACTION_KINDS,
    INTENT_FEATURE_NAMES,
    INTENT_KINDS,
    MAX_ACTION_TARGETS,
    _game_win_rate,
    build_behavior_target,
    build_policy_target,
    build_q_target,
    encode_action,
)
from jimbo_rl.schema import load_jsonl  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = (
    REPOSITORY_ROOT / "src" / "engine" / "macros" / "fixtures" / "transitions_v3_sample.jsonl"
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
        self.assertEqual(ACTION_FEATURE_VERSION, 2)
        self.assertEqual(ACTION_FEATURE_DIM, len(ACTION_FEATURE_NAMES))
        self.assertEqual(ACTION_FEATURE_DIM, 50)
        self.assertEqual(len(set(ACTION_FEATURE_NAMES)), ACTION_FEATURE_DIM)
        self.assertEqual(len(ACTION_KINDS), 16)
        self.assertEqual(len(INTENT_FEATURE_NAMES), 10)
        self.assertEqual(INTENT_KINDS, ("Clear", "Farm", "Dig", "Setup"))
        self.assertEqual(MAX_ACTION_TARGETS, 8)

        features = encode_action({"action": "CashOut"})
        self.assertEqual(len(features), ACTION_FEATURE_DIM)
        self.assertEqual(len(ACTION_FEATURE_NAMES), len(features))

    def test_unit_variant_encodes_only_the_kind(self) -> None:
        for kind in ("CashOut", "Reroll", "LeaveShop", "SkipPack"):
            with self.subTest(kind=kind):
                features = encode_action({"action": kind})
                self.assertEqual(features[ACTION_KINDS.index(kind)], 1.0)
                self.assertEqual(sum(features[: len(ACTION_KINDS)]), 1.0)
                self.assertEqual(_at(features, "slot/has_slot"), 0.0)
                self.assertEqual(_at(features, "blind/has_blind"), 0.0)
                self.assertEqual(_at(features, "targets/target_count"), 0.0)
                self.assertEqual(sum(features[len(ACTION_KINDS) :]), 0.0)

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


class BehaviorTargetTestCase(unittest.TestCase):
    def _blind_record(self, *, micro=None, legal_actions=(), chosen_index=None):
        return {
            "stage": "blind",
            "observation": {
                "stage": "blind",
                "discards_left": 3,
                "hands_left": 2,
            },
            "micro": micro,
            "legal_actions": list(legal_actions),
            "chosen_action_index": chosen_index,
            "search": None,
        }

    def _macro_record(
        self,
        stage: str,
        *,
        chosen_index: int | None = 1,
        exploratory: bool = False,
        search=None,
    ):
        actions = [
            _action(0, f"{stage}:reroll", "Reroll"),
            _action(1, f"{stage}:leave", "LeaveShop"),
        ]
        return {
            "stage": stage,
            "observation": {"stage": stage},
            "legal_actions": actions,
            "chosen_action_index": chosen_index,
            "exploratory": exploratory,
            "search": search,
        }

    def test_intent_target_uses_fixed_candidates_and_one_hot(self) -> None:
        intent = {"Dig": {"risk_floor": 0.8, "max_discards": 2, "max_hands": 2}}
        target = build_behavior_target(self._blind_record(micro={"intent": intent}))
        self.assertIsNotNone(target)
        assert target is not None

        self.assertEqual(target.stage, "blind")
        self.assertEqual(len(target.action_features), 5)
        self.assertEqual(
            target.keys,
            (
                "Clear",
                "Farm(0.8)",
                "Dig(0.8,2,2)",
                "Setup(1,0)",
                "Setup(0,1)",
            ),
        )
        self.assertEqual(target.chosen_index, 2)
        self.assertEqual(target.best_index, 2)
        self.assertEqual(target.target_probs, (0.0, 0.0, 1.0, 0.0, 0.0))
        self.assertEqual(target.utilities, target.target_probs)
        self.assertEqual(target.legal_indices, (0, 1, 2, 3, 4))
        self.assertEqual(target.action_mask, (True, True, True, True, True))
        self.assertTrue(
            all(len(features) == ACTION_FEATURE_DIM for features in target.action_features)
        )
        chosen = target.action_features[2]
        self.assertEqual(chosen[ACTION_KINDS.index("BlindIntent")], 1.0)
        self.assertEqual(_at(chosen, "intent/kind/Dig"), 1.0)
        self.assertAlmostEqual(_at(chosen, "intent/max_hands_norm"), 2.0 / 8.0)

    def test_logged_intent_is_appended_when_not_in_the_fixed_set(self) -> None:
        intent = {"Setup": {"play_count": 3, "discard_count": 0}}
        target = build_behavior_target(self._blind_record(micro={"intent": intent}))
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(len(target.action_features), 6)
        self.assertEqual(target.chosen_index, 5)
        self.assertEqual(target.best_index, 5)
        self.assertEqual(target.target_probs[-1], 1.0)
        self.assertEqual(sum(target.target_probs), 1.0)
        self.assertEqual(_at(target.action_features[5], "intent/play_count_norm"), 3 / 8)

    def test_infeasible_intent_candidates_are_omitted(self) -> None:
        record = self._blind_record(micro={"intent": "Clear"})
        record["observation"]["discards_left"] = 0
        record["observation"]["hands_left"] = 0
        target = build_behavior_target(record)
        self.assertIsNotNone(target)
        assert target is not None
        # Only Clear and Farm remain: both Setup shapes and Dig are infeasible.
        self.assertEqual(target.keys, ("Clear", "Farm(0.8)"))
        self.assertEqual(target.chosen_index, 0)

    def test_blind_consumable_target_uses_logged_legal_actions(self) -> None:
        actions = [
            _action(
                0,
                "use_consumable:0:[0]",
                {"UseConsumable": {"index": 0, "targets": [0]}},
            ),
            _action(
                1,
                "use_consumable:1:[1,2]",
                {"UseConsumable": {"index": 1, "targets": [1, 2]}},
            ),
        ]
        record = self._blind_record(legal_actions=actions, chosen_index=1)
        record["chosen_action"] = actions[1]["action"]

        target = build_policy_target(record)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.stage, "blind")
        self.assertEqual(len(target.action_features), 2)
        self.assertEqual(
            target.keys,
            ("use_consumable:0:[0]", "use_consumable:1:[1,2]"),
        )
        self.assertEqual(target.legal_indices, (0, 1))
        self.assertEqual(target.target_probs, (0.0, 1.0))
        self.assertEqual(target.utilities, (0.0, 1.0))
        self.assertEqual(target.chosen_index, 1)
        self.assertEqual(target.best_index, 1)
        self.assertEqual(target.action_mask, (True, True))
        for features in target.action_features:
            self.assertEqual(len(features), ACTION_FEATURE_DIM)
            self.assertEqual(features[ACTION_KINDS.index("UseConsumable")], 1.0)

    def test_non_blind_and_plain_blind_records_have_no_behavior_target(self) -> None:
        self.assertIsNone(
            build_behavior_target(
                {
                    "stage": "shop",
                    "observation": {"stage": "shop"},
                    "legal_actions": [],
                    "search": None,
                }
            )
        )
        self.assertIsNone(
            build_behavior_target(
                self._blind_record(micro={"action": "play", "intent": None})
            )
        )

    def test_non_blind_shop_record_gets_one_hot_behavior_target(self) -> None:
        record = self._macro_record("shop", chosen_index=1)

        target = build_policy_target(record)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.stage, "shop")
        self.assertEqual(target.keys, ("shop:reroll", "shop:leave"))
        self.assertEqual(target.legal_indices, (0, 1))
        self.assertEqual(target.action_mask, (True, True))
        self.assertEqual(target.target_probs, (0.0, 1.0))
        self.assertEqual(target.utilities, target.target_probs)
        self.assertEqual(target.chosen_index, 1)
        self.assertEqual(target.best_index, 1)
        self.assertEqual(len(target.action_features), 2)
        self.assertEqual(
            target.action_features[0][ACTION_KINDS.index("Reroll")], 1.0
        )
        self.assertEqual(
            target.action_features[1][ACTION_KINDS.index("LeaveShop")], 1.0
        )

        self.assertEqual(build_behavior_target(record), target)

    def test_pack_open_and_blind_wrapper_stages_get_behavior_targets(self) -> None:
        for stage in ("pack_open", "pre_blind", "post_blind"):
            with self.subTest(stage=stage):
                record = self._macro_record(stage, chosen_index=0)
                target = build_behavior_target(record)
                self.assertIsNotNone(target)
                assert target is not None
                self.assertEqual(target.stage, stage)
                self.assertEqual(target.chosen_index, 0)
                self.assertEqual(target.best_index, 0)
                self.assertEqual(target.target_probs, (1.0, 0.0))
                self.assertEqual(target.utilities, target.target_probs)
                self.assertEqual(target.action_mask, (True, True))

    def test_exploratory_record_without_search_has_no_behavior_target(self) -> None:
        record = self._macro_record("shop", exploratory=True)
        self.assertIsNone(build_behavior_target(record))
        self.assertIsNone(build_policy_target(record))

        blind_actions = [
            _action(
                0,
                "use_consumable:0:[0]",
                {"UseConsumable": {"index": 0, "targets": [0]}},
            )
        ]
        blind = self._blind_record(legal_actions=blind_actions, chosen_index=0)
        blind["exploratory"] = True
        self.assertIsNone(build_policy_target(blind))

        intent = self._blind_record(micro={"intent": "Clear"})
        intent["exploratory"] = True
        self.assertIsNone(build_policy_target(intent))

    def test_exploratory_record_with_search_keeps_soft_search_target(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        stats = [
            _stat("a", 0, mean_final_ante=1.0, final_antes=(1,)),
            _stat("b", 1, mean_final_ante=5.0, final_antes=(5,)),
        ]
        record = _record(actions, stats, chosen_key="b")
        record["exploratory"] = True

        target = build_policy_target(record, min_signal=0.1)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.keys, ("a", "b"))
        self.assertEqual(target.chosen_index, 1)
        self.assertAlmostEqual(sum(target.target_probs), 1.0)
        self.assertGreater(target.target_probs[1], target.target_probs[0])

    def test_search_target_takes_precedence_over_macro_behavior(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        stats = [
            _stat("a", 0, mean_final_ante=1.0, final_antes=(1,)),
            _stat("b", 1, mean_final_ante=5.0, final_antes=(5,)),
        ]
        record = _record(actions, stats, chosen_key="a")
        record["chosen_action_index"] = 1
        record["exploratory"] = False

        target = build_policy_target(record, min_signal=0.1)
        self.assertIsNotNone(target)
        assert target is not None
        # The soft search target wins: chosen_key selects the logged action and
        # the search best index is independent of chosen_action_index.
        self.assertEqual(target.chosen_index, 0)
        self.assertEqual(target.best_index, 1)
        self.assertAlmostEqual(sum(target.target_probs), 1.0)
        self.assertLess(target.target_probs[0], 1.0)
        self.assertGreater(target.target_probs[1], target.target_probs[0])

    def test_search_stats_take_priority_over_behavior(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        stats = [
            _stat("a", 0, mean_final_ante=1.0, final_antes=(1,)),
            _stat("b", 1, mean_final_ante=5.0, final_antes=(5,)),
        ]
        record = _record(actions, stats, chosen_key="b", stage="blind")
        record["micro"] = {"intent": "Clear"}
        target = build_policy_target(record, min_signal=0.1)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.keys, ("a", "b"))
        self.assertEqual(target.chosen_index, 1)


class PolicyTargetTestCase(unittest.TestCase):
    def test_soft_target_probabilities_and_utility_formula(self) -> None:
        actions = [_action(0, "reroll", "Reroll"), _action(1, "leave_shop", "LeaveShop")]
        stats = [
            _stat(
                "reroll",
                0,
                trials=3,
                mean_final_ante=4.0,
                final_antes=(4,),
                game_win_rate=0.5,
            ),
            _stat(
                "leave_shop",
                1,
                trials=3,
                mean_final_ante=6.0,
                final_antes=(6,),
                game_win_rate=0.0,
            ),
        ]
        target = build_policy_target(
            _record(actions, stats), temperature=0.7, win_weight=2.0, min_signal=0.1
        )
        self.assertIsNotNone(target)
        assert target is not None

        self.assertEqual(target.stage, "shop")
        self.assertEqual(target.keys, ("reroll", "leave_shop"))
        self.assertEqual(target.legal_indices, (0, 1))
        self.assertEqual(target.action_mask, (True, True))
        self.assertEqual(target.utilities, (5.0, 6.0))
        self.assertAlmostEqual(sum(target.target_probs), 1.0)
        self.assertEqual(len(target.action_features), 2)
        self.assertTrue(all(len(f) == ACTION_FEATURE_DIM for f in target.action_features))
        self.assertEqual(
            target.action_features[0][ACTION_KINDS.index("Reroll")], 1.0
        )

        exponent_first = math.exp(5.0 / 0.7)
        exponent_second = math.exp(6.0 / 0.7)
        total = exponent_first + exponent_second
        self.assertAlmostEqual(target.target_probs[0], exponent_first / total)
        self.assertAlmostEqual(target.target_probs[1], exponent_second / total)

    def test_new_game_win_rate_is_used_when_present(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        stats = [
            # final_antes imply 0 game wins, but the explicit rate must win.
            _stat("a", 0, mean_final_ante=1.0, final_antes=(1,), game_win_rate=0.75),
            _stat("b", 1, mean_final_ante=0.0, final_antes=(0,), game_win_rate=0.0),
        ]
        target = build_policy_target(
            _record(actions, stats, ante_cap=8),
            win_weight=2.0,
            min_signal=0.1,
        )
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.utilities[0], 1.0 + 2.0 * 0.75)

    def test_game_win_fallback_derivation(self) -> None:
        cases = (
            (8, 8, 10.0),
            (10, 8, 8.0),
            (10, 9, 11.0),
        )
        for cap, final_ante, expected_utility in cases:
            with self.subTest(cap=cap, final_ante=final_ante):
                actions = [
                    _action(0, "a", "Reroll"),
                    _action(1, "b", "LeaveShop"),
                ]
                stats = [
                    _stat(
                        "a",
                        0,
                        mean_final_ante=float(final_ante),
                        final_antes=(final_ante,),
                    ),
                    _stat("b", 1, mean_final_ante=1.0, final_antes=(1,)),
                ]
                target = build_policy_target(
                    _record(actions, stats, ante_cap=cap),
                    win_weight=2.0,
                    min_signal=0.1,
                )
                self.assertIsNotNone(target)
                assert target is not None
                self.assertEqual(target.utilities[0], expected_utility)

    def test_game_win_fallback_uses_observation_ante_end(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        stats = [
            _stat("a", 0, mean_final_ante=8.0, final_antes=(8,)),
            _stat("b", 1, mean_final_ante=1.0, final_antes=(1,)),
        ]
        target = build_policy_target(
            _record(actions, stats, ante_end=8, ante_cap=None),
            win_weight=2.0,
            min_signal=0.1,
        )
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.utilities[0], 10.0)

    def test_low_signal_state_returns_none(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        equal_stats = [
            _stat("a", 0, mean_final_ante=5.0, final_antes=(5,)),
            _stat("b", 1, mean_final_ante=5.0, final_antes=(5,)),
        ]
        self.assertIsNone(build_policy_target(_record(actions, equal_stats), min_signal=1.0))

        close_stats = [
            _stat("a", 0, mean_final_ante=5.4, final_antes=(5,)),
            _stat("b", 1, mean_final_ante=5.0, final_antes=(5,)),
        ]
        self.assertIsNone(build_policy_target(_record(actions, close_stats), min_signal=1.0))

    def test_min_trials_filters_actions(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        stats = [
            _stat("a", 0, trials=1, mean_final_ante=10.0, final_antes=(10,)),
            _stat("b", 1, trials=2, mean_final_ante=1.0, final_antes=(1,)),
        ]
        self.assertIsNone(
            build_policy_target(_record(actions, stats), min_trials=2)
        )
        target = build_policy_target(
            _record(actions, stats), min_trials=1, min_signal=1.0
        )
        self.assertIsNotNone(target)

    def test_fewer_than_two_usable_actions_returns_none(self) -> None:
        actions = [_action(0, "a", "Reroll"), _action(1, "b", "LeaveShop")]
        self.assertIsNone(build_policy_target(_record(actions, [])))
        self.assertIsNone(
            build_policy_target(
                _record(
                    actions,
                    [_stat("a", 0, mean_final_ante=5.0, final_antes=(5,))],
                )
            )
        )
        self.assertIsNone(
            build_policy_target(
                {"stage": "shop", "legal_actions": actions, "search": {}}
            )
        )
        self.assertIsNone(
            build_policy_target({"stage": "shop", "legal_actions": actions})
        )

    def test_chosen_key_and_best_index(self) -> None:
        actions = [
            _action(0, "a", "Reroll"),
            _action(1, "b", "LeaveShop"),
            _action(2, "c", "CashOut"),
        ]
        stats = [
            _stat("a", 0, mean_final_ante=1.0, final_antes=(1,)),
            _stat("b", 1, mean_final_ante=5.0, final_antes=(5,)),
            _stat("c", 2, mean_final_ante=3.0, final_antes=(3,)),
        ]
        target = build_policy_target(
            _record(actions, stats, chosen_key="c"), min_signal=1.0
        )
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.chosen_index, 2)
        self.assertEqual(target.best_index, 1)
        self.assertEqual(target.utilities[target.best_index], 5.0)

        missing = build_policy_target(
            _record(actions, stats, chosen_key="ghost"), min_signal=1.0
        )
        assert missing is not None
        self.assertIsNone(missing.chosen_index)

    def test_stale_indices_are_recovered_or_skipped(self) -> None:
        actions = [
            _action(0, "a", "Reroll"),
            _action(1, "b", "LeaveShop"),
            _action(2, "c", "CashOut"),
        ]
        stats = [
            # Stale index: the key lives at 1, not 0.
            _stat("b", 0, mean_final_ante=5.0, final_antes=(5,)),
            # Unknown key: skipped entirely.
            _stat("ghost", 2, mean_final_ante=9.0, final_antes=(9,)),
            _stat("a", 0, mean_final_ante=1.0, final_antes=(1,)),
        ]
        target = build_policy_target(_record(actions, stats), min_signal=1.0)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.keys, ("b", "a"))
        self.assertEqual(target.legal_indices, (1, 0))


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
        self.assertIsNone(build_policy_target(record, min_signal=1.0))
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


class DatasetPolicyIntegrationTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = load_jsonl(FIXTURE)

    def _run_with_search(self, search):
        record = dataclasses.replace(self.records[0], search=search)
        build = build_runs([record], include_incomplete=True)
        return build.runs[0]

    def test_search_policy_attachment_and_disabling(self) -> None:
        stats = [
            _stat(
                "buy_joker:0",
                0,
                mean_final_ante=3.0,
                final_antes=(3,),
            ),
            _stat(
                "buy_consumable:0",
                1,
                mean_final_ante=7.0,
                final_antes=(7,),
            ),
        ]
        with_search = self._run_with_search(
            {"chosen_key": "buy_joker:0", "stats": stats}
        )
        samples = list(iter_samples([with_search]))
        self.assertEqual(len(samples), 1)
        self.assertIsNotNone(samples[0].policy)
        assert samples[0].policy is not None
        self.assertEqual(
            samples[0].policy.keys, ("buy_joker:0", "buy_consumable:0")
        )
        self.assertEqual(samples[0].policy.chosen_index, 0)

        # The fixture record is exploratory, so behavior cloning is skipped.
        without_search = self._run_with_search(None)
        self.assertIsNone(list(iter_samples([without_search]))[0].policy)

        empty_stats = self._run_with_search({"chosen_key": None, "stats": []})
        self.assertIsNone(list(iter_samples([empty_stats]))[0].policy)

        disabled = list(iter_samples([with_search], include_policy=False))
        self.assertIsNone(disabled[0].policy)
        # Q is independent of policy construction.
        self.assertIsNotNone(disabled[0].q)

    def test_q_attachment_is_search_only(self) -> None:
        stats = [
            _stat("buy_joker:0", 0, mean_final_ante=3.0, final_antes=(3,)),
            _stat("buy_consumable:0", 1, mean_final_ante=7.0, final_antes=(7,)),
        ]
        with_search = self._run_with_search(
            {"chosen_key": "buy_joker:0", "stats": stats}
        )
        samples = list(iter_samples([with_search]))
        self.assertEqual(len(samples), 1)
        self.assertIsNotNone(samples[0].q)
        assert samples[0].q is not None
        self.assertEqual(
            samples[0].q.keys, ("buy_joker:0", "buy_consumable:0")
        )
        self.assertEqual(samples[0].q.legal_indices, (0, 1))

        behavior_record = dataclasses.replace(
            self.records[0],
            search=None,
            exploratory=False,
            chosen_action_index=0,
        )
        behavior_run = build_runs([behavior_record], include_incomplete=True).runs[0]
        behavior_sample = list(iter_samples([behavior_run]))[0]
        self.assertIsNotNone(behavior_sample.policy)
        self.assertIsNone(behavior_sample.q)

    def test_next_observation_does_not_inherit_policy(self) -> None:
        stats = [
            _stat("buy_joker:0", 0, mean_final_ante=3.0, final_antes=(3,)),
            _stat("buy_consumable:0", 1, mean_final_ante=7.0, final_antes=(7,)),
        ]
        run = self._run_with_search(
            {"chosen_key": "buy_joker:0", "stats": stats}
        )
        samples = list(iter_samples([run], include_next_observation=True))
        self.assertEqual(len(samples), 2)
        self.assertFalse(samples[0].is_next_observation)
        self.assertIsNotNone(samples[0].policy)
        self.assertIsNotNone(samples[0].q)
        self.assertTrue(samples[1].is_next_observation)
        self.assertIsNone(samples[1].policy)
        self.assertIsNone(samples[1].q)

    def test_policy_is_attached_to_heuristic_macro_records(self) -> None:
        record = dataclasses.replace(
            self.records[0], search=None, exploratory=False
        )
        run = build_runs([record], include_incomplete=True).runs[0]

        sample = list(iter_samples([run]))[0]
        self.assertFalse(sample.exploratory)
        self.assertIsNotNone(sample.policy)
        assert sample.policy is not None
        self.assertEqual(
            sample.policy.keys,
            tuple(action["key"] for action in record.legal_actions),
        )
        self.assertEqual(
            sample.policy.legal_indices,
            tuple(range(len(record.legal_actions))),
        )
        self.assertEqual(sample.policy.chosen_index, record.chosen_action_index)
        self.assertEqual(sample.policy.best_index, record.chosen_action_index)
        self.assertEqual(sample.policy.target_probs[0], 1.0)
        self.assertEqual(sum(sample.policy.target_probs), 1.0)
        self.assertEqual(
            sample.policy.action_mask,
            tuple(True for _ in record.legal_actions),
        )

    def test_exploratory_macro_record_without_search_has_no_policy(self) -> None:
        record = dataclasses.replace(
            self.records[0], search=None, exploratory=True
        )
        run = build_runs([record], include_incomplete=True).runs[0]

        sample = list(iter_samples([run]))[0]
        self.assertTrue(sample.exploratory)
        self.assertIsNone(sample.policy)

    def test_exploratory_macro_record_with_search_keeps_search_policy(self) -> None:
        stats = [
            _stat("buy_joker:0", 0, mean_final_ante=1.0, final_antes=(1,)),
            _stat("leave_shop", 8, mean_final_ante=6.0, final_antes=(6,)),
        ]
        record = dataclasses.replace(
            self.records[0],
            search={"chosen_key": "leave_shop", "stats": stats},
            exploratory=True,
        )
        run = build_runs([record], include_incomplete=True).runs[0]

        sample = list(iter_samples([run]))[0]
        self.assertTrue(sample.exploratory)
        self.assertIsNotNone(sample.policy)
        assert sample.policy is not None
        self.assertEqual(sample.policy.keys, ("buy_joker:0", "leave_shop"))
        self.assertEqual(sample.policy.chosen_index, 1)
        self.assertEqual(sample.policy.best_index, 1)
        self.assertAlmostEqual(sum(sample.policy.target_probs), 1.0)
        self.assertGreater(
            sample.policy.target_probs[1], sample.policy.target_probs[0]
        )

    def _blind_run(self, **changes):
        base = dataclasses.replace(
            self.records[2],
            search=None,
            micro=None,
            legal_actions=(),
            legal_mask=(),
            chosen_action_index=None,
            chosen_action=None,
        )
        record = dataclasses.replace(base, **changes)
        return build_runs([record], include_incomplete=True).runs[0]

    def test_policy_is_attached_to_blind_intents_and_consumables(self) -> None:
        intent_run = self._blind_run(micro={"intent": "Clear"})
        intent_sample = list(iter_samples([intent_run]))[0]
        self.assertIsNotNone(intent_sample.policy)
        assert intent_sample.policy is not None
        self.assertEqual(intent_sample.policy.keys[0], "Clear")
        self.assertEqual(intent_sample.policy.chosen_index, 0)
        self.assertEqual(intent_sample.policy.target_probs[0], 1.0)

        actions = (
            _action(
                0,
                "use_consumable:0:[0]",
                {"UseConsumable": {"index": 0, "targets": [0]}},
            ),
            _action(
                1,
                "use_consumable:1:[1,2]",
                {"UseConsumable": {"index": 1, "targets": [1, 2]}},
            ),
        )
        consumable_run = self._blind_run(
            legal_actions=actions,
            legal_mask=(1, 1),
            chosen_action_index=1,
            chosen_action=actions[1]["action"],
        )
        consumable_sample = list(iter_samples([consumable_run]))[0]
        self.assertIsNotNone(consumable_sample.policy)
        assert consumable_sample.policy is not None
        self.assertEqual(consumable_sample.policy.chosen_index, 1)
        self.assertEqual(consumable_sample.policy.target_probs, (0.0, 1.0))
        self.assertEqual(
            consumable_sample.policy.keys,
            ("use_consumable:0:[0]", "use_consumable:1:[1,2]"),
        )

        plain_run = self._blind_run(micro={"action": "play"})
        self.assertIsNone(list(iter_samples([plain_run]))[0].policy)


if __name__ == "__main__":
    unittest.main()
