"""Tests for the public ante-progression and survival-weight contract."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.dataset import load_runs  # noqa: E402
from jimbo_rl.entities import EntityVocab, tokenize_observation  # noqa: E402
from jimbo_rl.online_q import (  # noqa: E402
    OUTCOME_KINDS,
    StepMetrics,
    Transition,
    _PendingTransition,
)
from jimbo_rl.policy import ACTION_FEATURE_DIM  # noqa: E402
from jimbo_rl.survival import (  # noqa: E402
    DEFAULT_LOSS_WEIGHTS,
    DEFAULT_POLICY_WEIGHTS,
    SURVIVAL_HORIZONS,
    SURVIVAL_MODES,
    cleared_through,
    normalized_policy_weights,
    parse_survival_weights,
    weighted_survival_score,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


class SurvivalConstantsTest(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(SURVIVAL_HORIZONS, 8)
        self.assertEqual(SURVIVAL_MODES, ("none", "survival_v1"))
        self.assertEqual(
            DEFAULT_POLICY_WEIGHTS,
            (0.05, 0.05, 0.10, 0.15, 0.35, 0.15, 0.10, 0.05),
        )
        self.assertEqual(len(DEFAULT_POLICY_WEIGHTS), SURVIVAL_HORIZONS)
        self.assertEqual(DEFAULT_LOSS_WEIGHTS, (1.0,) * SURVIVAL_HORIZONS)


class ClearedThroughTest(unittest.TestCase):
    def test_displayed_ante_to_cleared_count(self) -> None:
        self.assertEqual(cleared_through({"ante": 1}), 0)
        self.assertEqual(cleared_through({"ante": 5}), 4)
        self.assertEqual(cleared_through({"ante": 8}), 7)

    def test_ante_lowering_does_not_lose_cleared_milestones(self) -> None:
        # Hieroglyph/Petroglyph can drop the displayed ante below an already
        # cleared milestone; cleared progress stays monotonic.
        self.assertEqual(cleared_through({"ante": 4}, previous=5), 5)
        self.assertEqual(cleared_through({"ante": 1}, previous=5), 5)
        self.assertEqual(cleared_through({"ante": 2}, previous=None), 1)

    def test_cleared_count_is_clamped(self) -> None:
        # The displayed ante clamps to 1..8, so a displayed clear count from
        # the ante alone tops out at 7.
        self.assertEqual(cleared_through({"ante": 99}), 7)
        self.assertEqual(cleared_through({"ante": 0}), 0)
        self.assertEqual(cleared_through({"ante": -3}), 0)
        # Only an explicit previous count can reach the cap of 8.
        self.assertEqual(cleared_through({"ante": 8}, previous=20), 8)
        self.assertEqual(cleared_through({"ante": 8}, previous=8), 8)

    def test_previous_is_clamped_to_the_horizon_count(self) -> None:
        self.assertEqual(cleared_through({"ante": 1}, previous=8), 8)
        self.assertEqual(cleared_through({"ante": 3}, previous=0), 2)

    def test_missing_or_invalid_ante_falls_back_to_ante_one(self) -> None:
        self.assertEqual(cleared_through({}), 0)
        self.assertEqual(cleared_through({"ante": True}), 0)
        self.assertEqual(cleared_through({"ante": False}), 0)
        self.assertEqual(cleared_through({"ante": 5.0}), 0)
        self.assertEqual(cleared_through({"ante": "5"}), 0)
        self.assertEqual(cleared_through({"ante": None}), 0)
        # A fallback still preserves earlier cleared milestones.
        self.assertEqual(cleared_through({"ante": "bad"}, previous=3), 3)

    def test_invalid_previous_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cleared_through({"ante": 5}, previous=True)
        with self.assertRaises(ValueError):
            cleared_through({"ante": 5}, previous=4.0)


class ParseSurvivalWeightsTest(unittest.TestCase):
    def test_parses_comma_separated_string(self) -> None:
        parsed = parse_survival_weights(
            "0.05,0.05,0.10,0.15,0.35,0.15,0.10,0.05",
            name="survival-policy-weights",
        )
        self.assertEqual(parsed, DEFAULT_POLICY_WEIGHTS)

    def test_parses_sequence_input(self) -> None:
        parsed = parse_survival_weights(
            [1, 2, 3, 4, 5, 6, 7, 8], name="weights"
        )
        self.assertEqual(parsed, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0))

    def test_wrong_length_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights("0.1,0.9", name="weights")
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights([1.0] * 7, name="weights")
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights([1.0] * 9, name="weights")

    def test_negative_entries_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights(
                "0.1,0.1,0.1,0.1,-0.1,0.1,0.1,0.1", name="weights"
            )

    def test_non_finite_entries_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights(
                "nan,0.1,0.1,0.1,0.1,0.1,0.1,0.1", name="weights"
            )
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights(
                [float("inf")] + [1.0] * 7, name="weights"
            )

    def test_zero_total_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights(
                "0,0,0,0,0,0,0,0", name="weights"
            )

    def test_non_numeric_and_wrong_type_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights("a,b,c,d,e,f,g,h", name="weights")
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights([object()] * 8, name="weights")  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "weights"):
            parse_survival_weights(3.5, name="weights")  # type: ignore[arg-type]

    def test_error_message_contains_field_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "survival-loss-weights"):
            parse_survival_weights("0.1", name="survival-loss-weights")


class NormalizedPolicyWeightsTest(unittest.TestCase):
    def test_cleared_horizons_are_excluded_and_remaining_renormalized(
        self,
    ) -> None:
        active = normalized_policy_weights(4, DEFAULT_POLICY_WEIGHTS)
        self.assertEqual(len(active), SURVIVAL_HORIZONS)
        self.assertEqual(active[:4], (0.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(sum(active), 1.0)
        # Remaining raw weights are 0.35, 0.15, 0.10, 0.05 (total 0.65).
        self.assertAlmostEqual(active[4], 0.35 / 0.65)
        self.assertAlmostEqual(active[5], 0.15 / 0.65)
        self.assertAlmostEqual(active[6], 0.10 / 0.65)
        self.assertAlmostEqual(active[7], 0.05 / 0.65)

    def test_nothing_cleared_returns_normalized_full_vector(self) -> None:
        active = normalized_policy_weights(0, DEFAULT_POLICY_WEIGHTS)
        self.assertAlmostEqual(sum(active), 1.0)
        self.assertAlmostEqual(active[4], 0.35)

    def test_all_cleared_raises(self) -> None:
        with self.assertRaises(ValueError):
            normalized_policy_weights(8, DEFAULT_POLICY_WEIGHTS)
        with self.assertRaises(ValueError):
            normalized_policy_weights(8, DEFAULT_LOSS_WEIGHTS)

    def test_zero_active_weights_raise(self) -> None:
        with self.assertRaises(ValueError):
            normalized_policy_weights(4, (1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0))


class WeightedSurvivalScoreTest(unittest.TestCase):
    def setUp(self) -> None:
        # X is the A5 build; Y is the A8 build. All earlier horizons tie.
        self.x = (0.5, 0.5, 0.5, 0.5, 0.9, 0.5, 0.5, 0.1)
        self.y = (0.5, 0.5, 0.5, 0.5, 0.6, 0.5, 0.5, 0.4)

    def test_default_weights_prefer_the_intermediate_build(self) -> None:
        score_x = weighted_survival_score(
            self.x, cleared=0, weights=DEFAULT_POLICY_WEIGHTS
        )
        score_y = weighted_survival_score(
            self.y, cleared=0, weights=DEFAULT_POLICY_WEIGHTS
        )
        self.assertAlmostEqual(score_x, 0.62)
        self.assertAlmostEqual(score_y, 0.53)
        self.assertGreater(score_x, score_y)

    def test_cleared_horizons_change_the_ranking(self) -> None:
        # Only A8 remains active at cleared=7, so the A8 build wins.
        score_x = weighted_survival_score(
            self.x, cleared=7, weights=DEFAULT_POLICY_WEIGHTS
        )
        score_y = weighted_survival_score(
            self.y, cleared=7, weights=DEFAULT_POLICY_WEIGHTS
        )
        self.assertAlmostEqual(score_x, 0.1)
        self.assertAlmostEqual(score_y, 0.4)
        self.assertGreater(score_y, score_x)

    def test_ranking_example_from_the_specification(self) -> None:
        weights = (0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.75)
        x = (0.0, 0.0, 0.0, 0.90, 0.0, 0.0, 0.0, 0.10)
        y = (0.0, 0.0, 0.0, 0.60, 0.0, 0.0, 0.0, 0.40)
        self.assertAlmostEqual(
            weighted_survival_score(x, cleared=0, weights=weights), 0.30
        )
        self.assertAlmostEqual(
            weighted_survival_score(y, cleared=0, weights=weights), 0.45
        )

    def test_rejects_wrong_length_or_non_finite_probabilities(self) -> None:
        with self.assertRaises(ValueError):
            weighted_survival_score(
                self.x[:-1], cleared=0, weights=DEFAULT_POLICY_WEIGHTS
            )
        with self.assertRaises(ValueError):
            weighted_survival_score(
                self.x[:-1] + (math.nan,),
                cleared=0,
                weights=DEFAULT_POLICY_WEIGHTS,
            )
        with self.assertRaises(ValueError):
            weighted_survival_score(
                self.x[:-1] + (math.inf,),
                cleared=0,
                weights=DEFAULT_POLICY_WEIGHTS,
            )


class _TransitionFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _transition(self, **overrides) -> Transition:
        values = {
            "observation": self.tokens,
            "action_features": (self.row,),
            "action_mask": (True,),
            "action_index": 0,
            "reward": 0.0,
            "next_observation": self.tokens,
            "next_action_features": (self.row,),
            "next_action_mask": (True,),
            "done": False,
        }
        values.update(overrides)
        return Transition(**values)

    def _pending(self, **overrides) -> _PendingTransition:
        values = {
            "observation": self.tokens,
            "metrics": StepMetrics(ante=5, money=4.0, score=0.0, stage="blind"),
            "action_features": (self.row,),
            "action_mask": (True,),
            "action_index": 0,
            "step": 1,
            "stage": "blind",
            "seed": 7,
        }
        values.update(overrides)
        return _PendingTransition(**values)


class TransitionProgressionTest(_TransitionFixture):
    def test_defaults_are_accepted(self) -> None:
        transition = self._transition()
        self.assertEqual(transition.cleared_through_before, 0)
        self.assertEqual(transition.cleared_through_after, 0)
        self.assertEqual(transition.outcome_kind, "none")

    def test_explicit_progression_is_stored(self) -> None:
        transition = self._transition(
            cleared_through_before=4,
            cleared_through_after=5,
            outcome_kind="none",
        )
        self.assertEqual(transition.cleared_through_before, 4)
        self.assertEqual(transition.cleared_through_after, 5)

    def test_after_may_not_decrease_below_before(self) -> None:
        with self.assertRaises(ValueError):
            self._transition(cleared_through_before=5, cleared_through_after=4)

    def test_out_of_range_or_non_int_values_are_rejected(self) -> None:
        for value in (-1, 9, True, False, 4.5, "4"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self._transition(cleared_through_before=value)
                with self.assertRaises(ValueError):
                    self._transition(cleared_through_after=value)

    def test_invalid_outcome_kind_is_rejected(self) -> None:
        for value in ("invalid", "", None, "loss "):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self._transition(outcome_kind=value)

    def test_all_outcome_kinds_are_accepted(self) -> None:
        self.assertEqual(
            OUTCOME_KINDS, ("none", "win", "loss", "truncated")
        )
        for kind in OUTCOME_KINDS:
            with self.subTest(kind=kind):
                truncated = kind == "truncated"
                transition = self._transition(
                    done=True,
                    truncated=truncated,
                    win_mask=not truncated,
                    next_observation=None,
                    next_action_features=(),
                    next_action_mask=(),
                    outcome_kind=kind,
                )
                self.assertEqual(transition.outcome_kind, kind)


class PendingTransitionFinalizeTest(_TransitionFixture):
    def test_forwards_progression_and_outcome(self) -> None:
        pending = self._pending(cleared_through_before=4)
        transition = pending.finalize(
            reward=0.5,
            next_observation=self.tokens,
            next_action_features=(self.row,),
            next_action_mask=(True,),
            done=False,
            cleared_through_after=5,
            outcome_kind="none",
        )
        self.assertEqual(transition.cleared_through_before, 4)
        self.assertEqual(transition.cleared_through_after, 5)
        self.assertEqual(transition.outcome_kind, "none")

    def test_terminal_defaults_use_the_before_value(self) -> None:
        pending = self._pending(cleared_through_before=4)
        transition = pending.finalize(
            reward=0.0,
            next_observation=None,
            next_action_features=(),
            next_action_mask=(),
            done=True,
        )
        self.assertEqual(transition.cleared_through_before, 4)
        self.assertEqual(transition.cleared_through_after, 4)
        self.assertEqual(transition.outcome_kind, "none")

    def test_terminal_loss_and_truncation_forward(self) -> None:
        for kind, truncated in (("loss", False), ("truncated", True)):
            with self.subTest(kind=kind):
                pending = self._pending(cleared_through_before=5)
                transition = pending.finalize(
                    reward=0.0,
                    next_observation=None,
                    next_action_features=(),
                    next_action_mask=(),
                    done=True,
                    truncated=truncated,
                    cleared_through_after=5,
                    outcome_kind=kind,
                )
                self.assertEqual(transition.outcome_kind, kind)
                self.assertEqual(transition.cleared_through_after, 5)
                self.assertEqual(transition.truncated, truncated)


if __name__ == "__main__":
    unittest.main()
