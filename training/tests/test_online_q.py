"""Focused CPU-only tests for the online Q-return trainer."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.closed_loop import QActionScore, choose_q_action  # noqa: E402
from jimbo_rl.online_q import (  # noqa: E402
    RewardConfig,
    StepMetrics,
    _EpisodeReward,
    _eval_improves,
    _resolve_fixtures,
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


if __name__ == "__main__":
    unittest.main()
