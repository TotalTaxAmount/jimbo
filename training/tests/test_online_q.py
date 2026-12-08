"""Focused CPU-only tests for the online Q-return trainer."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.closed_loop import QActionScore, choose_q_action  # noqa: E402
from jimbo_rl.dataset import load_runs  # noqa: E402
from jimbo_rl.entities import EntityVocab, tokenize_observation  # noqa: E402
from jimbo_rl.entity_transformer import (  # noqa: E402
    EntityTransformer,
    EntityTransformerConfig,
)
from jimbo_rl.hints import HINT_COUNT, HINT_NAMES, hint_payload  # noqa: E402
from jimbo_rl.online_q import (  # noqa: E402
    ActionCounts,
    RewardConfig,
    StepMetrics,
    Transition,
    _EpisodeReward,
    _eval_improves,
    _fixture_start_ante,
    _resolve_fixtures,
    q_win_ranking_metrics,
    score_probe_win_targets,
    set_q_train_scope,
)
from jimbo_rl.policy import ACTION_FEATURE_DIM  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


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


class ProbeWinTargetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.shop_record = next(
            record
            for record in build.runs[0].records
            if record.observation.stage == "shop"
        )
        cls.observation = cls.shop_record.raw["observation"]
        cls.legal_actions = cls.shop_record.raw["legal_actions"]
        cls.vocab = EntityVocab.from_runs(build.runs)
        config = EntityTransformerConfig(
            d_model=32,
            nhead=2,
            layers=1,
            ff=64,
            dropout=0.0,
            category_sizes=cls.vocab.category_sizes,
        )
        cls.model = EntityTransformer(config).eval()

    def test_terminal_targets_and_step_cap_mask(self) -> None:
        probes = [
            {
                "action_index": 0,
                "done": True,
                "win": True,
                "final_ante": 3,
                "end_reason": "win",
            },
            {
                "action_index": 1,
                "done": True,
                "win": False,
                "final_ante": 2,
                "end_reason": "lose",
            },
            {
                "action_index": 2,
                "done": True,
                "win": False,
                "final_ante": 3,
                "end_reason": "step_cap",
            },
        ]
        targets, valid = score_probe_win_targets(
            self.model,
            probes,
            vocab=self.vocab,
            device=next(self.model.parameters()).device,
        )
        self.assertEqual(targets, (1.0, 0.0, 0.0))
        self.assertEqual(valid, (True, True, False))

    def test_nonterminal_target_uses_the_value_head(self) -> None:
        targets, valid = score_probe_win_targets(
            self.model,
            [
                {
                    "action_index": 0,
                    "done": False,
                    "observation": self.observation,
                    "win": None,
                    "final_ante": None,
                    "end_reason": None,
                }
            ],
            vocab=self.vocab,
            device=next(self.model.parameters()).device,
        )
        self.assertTrue(valid[0])
        self.assertGreaterEqual(targets[0], 0.0)
        self.assertLessEqual(targets[0], 1.0)

    def test_probe_q_bootstraps_from_next_legal_actions(self) -> None:
        targets, valid = score_probe_win_targets(
            self.model,
            [
                {
                    "action_index": 0,
                    "done": False,
                    "observation": self.observation,
                    "legal_actions": self.legal_actions,
                    "legal_mask": [1] * len(self.legal_actions),
                    "win": None,
                    "final_ante": None,
                    "end_reason": None,
                }
            ],
            vocab=self.vocab,
            device=next(self.model.parameters()).device,
            mode="q",
        )
        self.assertTrue(valid[0])
        self.assertGreaterEqual(targets[0], 0.0)
        self.assertLessEqual(targets[0], 1.0)

    def test_probe_q_rejects_missing_next_legal_actions(self) -> None:
        with self.assertRaises(Exception):
            score_probe_win_targets(
                self.model,
                [
                    {
                        "action_index": 0,
                        "done": False,
                        "observation": self.observation,
                        "win": None,
                        "final_ante": None,
                        "end_reason": None,
                    }
                ],
                vocab=self.vocab,
                device=next(self.model.parameters()).device,
                mode="q",
            )

    def test_transition_rejects_probe_targets_on_illegal_actions(self) -> None:
        tokens = tokenize_observation(self.observation, self.vocab)
        with self.assertRaises(ValueError):
            Transition(
                observation=tokens,
                action_features=(
                    (0.0,) * ACTION_FEATURE_DIM,
                    (0.0,) * ACTION_FEATURE_DIM,
                ),
                action_mask=(True, False),
                action_index=0,
                reward=0.0,
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                done=True,
                q_win_targets=(0.5, 0.5),
                q_win_target_mask=(False, True),
            )


class QWinRankingMetricsTest(unittest.TestCase):
    def test_perfect_prediction_ranking(self) -> None:
        metrics = q_win_ranking_metrics(
            [[0.9, 0.5, 0.1]],
            [[1.0, 0.2, 0.0]],
            [[True, True, True]],
        )
        self.assertAlmostEqual(
            metrics["q_win_predicted_best_minus_second"], 0.4
        )
        self.assertAlmostEqual(
            metrics["q_win_target_best_minus_second"], 0.8
        )
        self.assertAlmostEqual(metrics["q_win_target_spread"], 1.0)
        self.assertAlmostEqual(metrics["q_win_top1_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["q_win_action_regret"], 0.0)
        self.assertAlmostEqual(
            metrics["q_win_action_rank_correlation"], 1.0
        )
        self.assertAlmostEqual(metrics["q_win_rank_states"], 1.0)
        self.assertAlmostEqual(metrics["q_win_rank_corr_states"], 1.0)

    def test_reversed_prediction_ranking_has_full_regret(self) -> None:
        metrics = q_win_ranking_metrics(
            [[0.1, 0.9]],
            [[1.0, 0.0]],
            [[True, True]],
        )
        self.assertAlmostEqual(
            metrics["q_win_predicted_best_minus_second"], 0.8
        )
        self.assertAlmostEqual(
            metrics["q_win_target_best_minus_second"], 1.0
        )
        self.assertAlmostEqual(metrics["q_win_top1_accuracy"], 0.0)
        self.assertAlmostEqual(metrics["q_win_action_regret"], 1.0)
        self.assertAlmostEqual(
            metrics["q_win_action_rank_correlation"], -1.0
        )

    def test_ties_are_tie_aware_and_constant_correlation_is_skipped(
        self,
    ) -> None:
        metrics = q_win_ranking_metrics(
            [[0.9, 0.8]],
            [[0.5, 0.5]],
            [[True, True]],
        )
        self.assertAlmostEqual(
            metrics["q_win_target_best_minus_second"], 0.0
        )
        self.assertAlmostEqual(metrics["q_win_target_spread"], 0.0)
        self.assertAlmostEqual(metrics["q_win_top1_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["q_win_action_regret"], 0.0)
        self.assertNotIn("q_win_action_rank_correlation", metrics)
        self.assertNotIn("q_win_rank_corr_states", metrics)

    def test_states_with_fewer_than_two_targets_are_skipped(self) -> None:
        self.assertEqual(
            q_win_ranking_metrics(
                [[0.9]],
                [[1.0]],
                [[True]],
            ),
            {},
        )

    def test_metrics_aggregate_across_states(self) -> None:
        metrics = q_win_ranking_metrics(
            [[0.9, 0.5], [0.2, 0.8], [0.9]],
            [[1.0, 0.2], [0.0, 1.0], [1.0]],
            [[True, True], [True, True], [True]],
        )
        self.assertAlmostEqual(metrics["q_win_rank_states"], 2.0)
        self.assertAlmostEqual(metrics["q_win_top1_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["q_win_action_regret"], 0.0)
        self.assertAlmostEqual(
            metrics["q_win_action_rank_correlation"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
