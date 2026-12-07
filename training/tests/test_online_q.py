"""Focused CPU-only tests for the online Q-return trainer."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.closed_loop import QActionScore, choose_q_action  # noqa: E402
from jimbo_rl.entity_transformer import EntityTransformer  # noqa: E402
from jimbo_rl.hints import HINT_COUNT, HINT_NAMES, hint_payload  # noqa: E402
from jimbo_rl.online_q import (  # noqa: E402
    ActionCounts,
    RewardConfig,
    StepMetrics,
    _EpisodeReward,
    _eval_improves,
    _fixture_start_ante,
    _resolve_fixtures,
    set_q_train_scope,
)


class EpisodeRewardTest(unittest.TestCase):
    def test_ante_blind_money_and_score_rewards(self) -> None:
        reward_state = _EpisodeReward(RewardConfig())
        self.assertAlmostEqual(
            reward_state.compute(
                StepMetrics(ante=1, money=4.0, score=0.0, stage="pre_blind"),
                StepMetrics(ante=2, money=4.0, score=0.0, stage="pre_blind"),
                done=False,
                win=False,
                final_ante=None,
            ),
            2.0,
        )
        self.assertAlmostEqual(
            reward_state.compute(
                StepMetrics(ante=1, money=4.0, score=100.0, stage="blind"),
                StepMetrics(ante=1, money=4.0, score=0.0, stage="post_blind"),
                done=False,
                win=False,
                final_ante=None,
            ),
            0.25,
        )
        self.assertAlmostEqual(
            reward_state.compute(
                StepMetrics(ante=1, money=4.0, score=0.0, stage="post_blind"),
                StepMetrics(ante=1, money=12.0, score=0.0, stage="shop"),
                done=False,
                win=False,
                final_ante=None,
            ),
            0.16,
        )
        reward_state.compute(
            StepMetrics(ante=1, money=0.0, score=0.0, stage="blind"),
            StepMetrics(ante=1, money=0.0, score=100.0, stage="blind"),
            done=False,
            win=False,
            final_ante=None,
        )
        score_reward = reward_state.compute(
            StepMetrics(ante=1, money=0.0, score=100.0, stage="blind"),
            StepMetrics(ante=1, money=0.0, score=400.0, stage="blind"),
            done=False,
            win=False,
            final_ante=None,
        )
        self.assertAlmostEqual(
            score_reward,
            0.5 * (math.log1p(300.0) - math.log1p(100.0)),
        )

    def test_terminal_rewards(self) -> None:
        reward_state = _EpisodeReward(RewardConfig())
        self.assertAlmostEqual(
            reward_state.compute(
                StepMetrics(ante=8, money=0.0, score=0.0, stage="blind"),
                None,
                done=True,
                win=True,
                final_ante=8,
            ),
            10.0,
        )
        self.assertAlmostEqual(
            reward_state.compute(
                StepMetrics(ante=3, money=0.0, score=0.0, stage="blind"),
                None,
                done=True,
                win=False,
                final_ante=3,
            ),
            0.0,
        )


class SelectionTest(unittest.TestCase):
    def test_q_return_head_is_greedy_on_scalar_return(self) -> None:
        scores = [
            QActionScore(0, "keep", 0.9, 8.0, 4.0),
            QActionScore(1, "sell", 0.2, 2.0, 5.0),
        ]
        self.assertEqual(choose_q_action(scores, q_head="return"), 1)
        self.assertEqual(choose_q_action(scores, q_head="win"), 0)

    def test_zero_win_mean_improvement_needs_a_margin(self) -> None:
        best = {"valid": True, "wins": 0, "mean_final_ante": 2.0}
        self.assertFalse(
            _eval_improves(
                {"valid": True, "wins": 0, "mean_final_ante": 2.2}, best
            )
        )
        self.assertTrue(
            _eval_improves(
                {"valid": True, "wins": 0, "mean_final_ante": 2.3}, best
            )
        )
        self.assertTrue(
            _eval_improves(
                {"valid": True, "wins": 1, "mean_final_ante": 1.0}, best
            )
        )
        self.assertFalse(
            _eval_improves(
                {"valid": True, "wins": 0, "mean_final_ante": 9.0},
                {"valid": True, "wins": 1, "mean_final_ante": 2.0},
            )
        )


class FixtureSelectionTest(unittest.TestCase):
    def test_summary_json_is_not_treated_as_a_run_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "summary.json").write_text("{}", encoding="utf-8")
            (root / "seed_1_ante4.json").write_text("{}", encoding="utf-8")
            fixtures = _resolve_fixtures(root)
        self.assertEqual([path.name for path in fixtures], ["seed_1_ante4.json"])

    def test_fixture_start_ante_is_read_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_text('{"ante": 5}', encoding="utf-8")
            self.assertEqual(_fixture_start_ante(path), 5)
            path.write_text("{}", encoding="utf-8")
            self.assertIsNone(_fixture_start_ante(path))


class ActionCountsTest(unittest.TestCase):
    def test_snapshot_round_trip_restores_stage_kind_counts(self) -> None:
        counts = ActionCounts()
        counts.add("shop", "sell_joker")
        counts.add("shop", "sell_joker")
        counts.add("pre_blind", "skip_blind")
        snapshot = counts.snapshot()
        restored = ActionCounts()
        restored.load(snapshot)
        self.assertEqual(restored.snapshot(), snapshot)


class HintPresetTest(unittest.TestCase):
    def test_hint_count_and_payloads_match_the_model_head(self) -> None:
        self.assertEqual(HINT_COUNT, 12)
        self.assertEqual(len(HINT_NAMES), HINT_COUNT)
        self.assertEqual(hint_payload(0), "Clear")
        self.assertEqual(
            hint_payload(HINT_NAMES.index("bias_face")),
            {"Bias": {"bias": "Face", "risk_floor": 0.5}},
        )
        with self.assertRaises(ValueError):
            hint_payload(HINT_COUNT)


class TrainScopeTest(unittest.TestCase):
    def test_action_feature_projection_is_trainable_in_heads_scope(self) -> None:
        model = EntityTransformer()
        set_q_train_scope(model, "heads")
        projection = model.action_feature_proj[0]
        self.assertTrue(projection.weight.requires_grad)
        self.assertTrue(model.action_norm.weight.requires_grad)
        self.assertTrue(model.q_return_head.weight.requires_grad)
        self.assertFalse(
            next(model.encoder.layers[0].parameters()).requires_grad
        )
        self.assertFalse(model.value_win_head.weight.requires_grad)

    def test_last_block_scope_includes_the_last_encoder_layer(self) -> None:
        model = EntityTransformer()
        set_q_train_scope(model, "last_block")
        self.assertTrue(model.action_feature_proj[0].weight.requires_grad)
        self.assertTrue(
            next(model.encoder.layers[-1].parameters()).requires_grad
        )
        self.assertFalse(
            next(model.encoder.layers[0].parameters()).requires_grad
        )


if __name__ == "__main__":
    unittest.main()
