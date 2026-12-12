"""Focused CPU-only tests for the online Q-return trainer."""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
from unittest import mock

import torch
import torch.nn.functional as F
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.action_refs import ActionEntityRefs  # noqa: E402
from jimbo_rl.closed_loop import QActionScore, choose_q_action  # noqa: E402
from jimbo_rl.dataset import load_runs  # noqa: E402
from jimbo_rl.entities import (  # noqa: E402
    EntityVocab,
    collate_entity_tokens,
    tokenize_observation,
)
from jimbo_rl.entity_transformer import (  # noqa: E402
    EntityTransformer,
    EntityTransformerConfig,
    entity_batch_to_tensors,
    entity_states_to_tensors,
    load_checkpoint,
    save_checkpoint,
)
from jimbo_rl.hints import HINT_COUNT, HINT_NAMES, hint_payload  # noqa: E402
from jimbo_rl.online_q import (  # noqa: E402
    ActionCounts,
    EpisodeReplay,
    OnlineQError,
    QLearner,
    StratifiedReplay,
    RewardConfig,
    StepMetrics,
    Transition,
    HintSample,
    _EpisodeReward,
    _epsilon_at,
    _eval_improves,
    _fixture_start_ante,
    _head_parameters,
    _probe_legal_rows,
    _resolve_fixtures,
    _stage_epsilon_schedule,
    _trunk_parameters,
    _validate_args,
    action_kind_counts,
    ante_histogram,
    build_arg_parser,
    collect_episode,
    compute_win_event_targets,
    compute_survival_targets,
    compute_survival_mc_targets,
    compute_win_td_targets,
    cumulative_episode_stats,
    effective_legal_positions,
    evaluate_policy,
    flatten_numeric_metrics,
    load_metrics_history,
    make_select_action,
    pretrain_q,
    q_win_episode_diagnostics,
    q_win_ranking_metrics,
    q_win_values,
    q_return_values,
    q_survival_values,
    BatchedEntityScorer,
    resolve_survival_mc_mix,
    reward_statistics,
    rolling_episode_stats,
    score_probe_win_targets,
    set_q_train_scope,
    train,
)
from jimbo_rl.policy import ACTION_FEATURE_DIM, encode_action  # noqa: E402
from jimbo_rl.survival import (  # noqa: E402
    DEFAULT_LOSS_WEIGHTS,
    DEFAULT_POLICY_WEIGHTS,
    parse_survival_weights,
)
from jimbo_rl.telemetry import EventWriter, SCHEMA, VERSION  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


def _deck_entry(rank: str, *, count: int = 1) -> dict:
    return {
        "rank": rank,
        "suit": "spade",
        "enhancement": "none",
        "edition": "base",
        "seal": "none",
        "count": count,
    }


def _deck_tokens(base: dict, rank: str, vocab: EntityVocab):
    observation = dict(base)
    observation["schema_version"] = 4
    observation["deck_cards"] = [_deck_entry(rank, count=2)]
    return tokenize_observation(observation, vocab)


def _tiny_deck_model(vocab: EntityVocab, **overrides) -> EntityTransformer:
    values = {
        "d_model": 32,
        "nhead": 2,
        "layers": 2,
        "ff": 64,
        "dropout": 0.0,
        "deck_context_mode": "set_v1",
        "deck_summary_tokens": 32,
        "deck_encoder_layers": 1,
        "deck_encoder_heads": 4,
        "deck_signature_version": 1,
    }
    values.update(overrides)
    torch.manual_seed(0)
    return EntityTransformer(EntityTransformerConfig.from_vocab(vocab, **values))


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


class SurvivalHeadScopeTest(unittest.TestCase):
    def _survival_model(self) -> EntityTransformer:
        vocab = EntityVocab()
        torch.manual_seed(0)
        return EntityTransformer(
            EntityTransformerConfig.from_vocab(
                vocab,
                d_model=32,
                nhead=2,
                layers=2,
                ff=64,
                dropout=0.0,
                q_survival_mode="survival_v1",
            )
        )

    def test_head_parameters_include_survival_head(self) -> None:
        model = self._survival_model()
        head_ids = {id(parameter) for parameter in _head_parameters(model)}
        trunk_ids = {id(parameter) for parameter in _trunk_parameters(model)}
        self.assertIn(id(model.q_survival_head.weight), head_ids)
        self.assertIn(id(model.q_survival_head.bias), head_ids)
        self.assertNotIn(id(model.q_survival_head.weight), trunk_ids)
        self.assertNotIn(id(model.q_survival_head.bias), trunk_ids)
        self.assertFalse(head_ids & trunk_ids)

    def test_survival_head_is_trainable_in_heads_and_last_block_scopes(
        self,
    ) -> None:
        for scope in ("heads", "deck_heads", "last_block", "all"):
            model = self._survival_model()
            set_q_train_scope(model, scope)
            self.assertTrue(model.q_survival_head.weight.requires_grad)
            self.assertTrue(model.q_survival_head.bias.requires_grad)
            if scope in ("heads", "deck_heads"):
                self.assertFalse(
                    next(model.encoder.layers[0].parameters()).requires_grad
                )
            if scope == "last_block":
                self.assertFalse(
                    next(model.encoder.layers[0].parameters()).requires_grad
                )
                self.assertTrue(
                    next(model.encoder.layers[-1].parameters()).requires_grad
                )


class DeckContextArgTest(unittest.TestCase):
    def test_deck_mode_defaults_to_the_checkpoint_and_accepts_an_override(
        self,
    ) -> None:
        parser = build_arg_parser()
        default = parser.parse_args(["--checkpoint", "unused.pt"])
        self.assertIsNone(default.deck_context_mode)
        _validate_args(default)
        set_v1 = parser.parse_args(
            [
                "--checkpoint",
                "unused.pt",
                "--deck-context-mode",
                "set_v1",
            ]
        )
        self.assertEqual(set_v1.deck_context_mode, "set_v1")
        _validate_args(set_v1)

    def test_deck_training_scope_and_learning_rate_flags(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--checkpoint",
                "unused.pt",
                "--train-scope-after",
                "deck_heads",
                "--deck-lr",
                "1e-5",
            ]
        )
        self.assertEqual(args.train_scope_after, "deck_heads")
        self.assertEqual(args.deck_lr, 1e-5)
        _validate_args(args)
        with self.assertRaisesRegex(OnlineQError, "--deck-lr"):
            _validate_args(
                parser.parse_args(
                    [
                        "--checkpoint",
                        "unused.pt",
                        "--deck-lr",
                        "-1",
                    ]
                )
            )

    def test_deck_mode_cannot_override_a_resumed_checkpoint(self) -> None:
        parser = build_arg_parser()
        with self.assertRaisesRegex(
            OnlineQError, "cannot override a resumed checkpoint"
        ):
            _validate_args(
                parser.parse_args(
                    [
                        "--resume",
                        "unused.pt",
                        "--deck-context-mode",
                        "set_v1",
                    ]
                )
            )


class DeckTrainScopeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = EntityVocab()
        cls.model = _tiny_deck_model(cls.vocab).eval()

    def test_heads_scope_keeps_deck_parameters_frozen(self) -> None:
        set_q_train_scope(self.model, "heads")
        deck_parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if name.startswith("deck_")
        ]
        self.assertTrue(deck_parameters)
        for parameter in deck_parameters:
            self.assertFalse(parameter.requires_grad)
        self.assertTrue(self.model.q_return_head.weight.requires_grad)

    def test_deck_heads_scope_trains_deck_and_heads_but_not_trunk(self) -> None:
        set_q_train_scope(self.model, "deck_heads")
        deck_parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if name.startswith("deck_")
        ]
        self.assertTrue(deck_parameters)
        for parameter in deck_parameters:
            self.assertTrue(parameter.requires_grad)
        self.assertTrue(self.model.q_return_head.weight.requires_grad)
        self.assertTrue(self.model.action_feature_proj[0].weight.requires_grad)
        self.assertFalse(
            next(self.model.encoder.layers[-1].parameters()).requires_grad
        )
        self.assertFalse(
            next(self.model.encoder.layers[0].parameters()).requires_grad
        )

    def test_last_block_scope_trains_deck_parameters(self) -> None:
        set_q_train_scope(self.model, "last_block")
        deck_parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if name.startswith("deck_")
        ]
        self.assertTrue(deck_parameters)
        for parameter in deck_parameters:
            self.assertTrue(parameter.requires_grad)
        self.assertTrue(
            next(self.model.encoder.layers[-1].parameters()).requires_grad
        )
        self.assertFalse(
            next(self.model.encoder.layers[0].parameters()).requires_grad
        )


class DeckOfflineCorpusTest(unittest.TestCase):
    def _pretrain(self, version: int) -> dict:
        vocab = EntityVocab()
        model = _tiny_deck_model(vocab).eval()
        dataset = SimpleNamespace(
            corpus=SimpleNamespace(deck_context_version=version),
            shards=(),
        )
        return pretrain_q(
            model=model,
            dataset=dataset,  # type: ignore[arg-type]
            device=torch.device("cpu"),
            epochs=1,
            batch_size=1,
            lr=1e-4,
            weight_decay=0.0,
            reward_config=RewardConfig(),
            q_win_weight=0.25,
            q_depth_weight=0.1,
            gradient_clip=1.0,
            seed=0,
        )

    def test_set_v1_rejects_a_version_zero_offline_corpus(self) -> None:
        with self.assertRaisesRegex(
            OnlineQError, "deck context version 0"
        ):
            self._pretrain(0)

    def test_set_v1_accepts_a_version_one_offline_corpus(self) -> None:
        metrics = self._pretrain(1)
        self.assertFalse(metrics["enabled"])


class DeckCheckpointRoundTripTest(unittest.TestCase):
    def test_round_trip_preserves_deck_mode_and_deck_parameters(self) -> None:
        vocab = EntityVocab()
        model = _tiny_deck_model(vocab)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name.startswith("deck_"):
                    parameter.normal_(std=0.05)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deck.pt"
            save_checkpoint(path, model=model, vocab=vocab)
            payload = torch.load(
                path, map_location="cpu", weights_only=False
            )
            loaded = load_checkpoint(path, device="cpu")

        self.assertEqual(payload["deck_context_version"], 1)
        self.assertEqual(loaded["config"].deck_context_mode, "set_v1")
        self.assertEqual(loaded["config"].deck_summary_tokens, 32)
        self.assertEqual(loaded["config"].deck_encoder_layers, 1)
        self.assertEqual(loaded["config"].deck_encoder_heads, 4)
        self.assertEqual(loaded["config"].deck_signature_version, 1)
        loaded_model = loaded["model"]
        for key, value in model.state_dict().items():
            if key.startswith("deck_"):
                torch.testing.assert_close(
                    loaded_model.state_dict()[key].cpu(), value.cpu()
                )

        target = EntityTransformer(model.config)
        missing, unexpected = target.load_state_dict(model.state_dict())
        self.assertEqual(missing, [])
        self.assertEqual(unexpected, [])
        deck_keys = [
            key for key in model.state_dict() if key.startswith("deck_")
        ]
        self.assertTrue(deck_keys)
        for key in deck_keys:
            torch.testing.assert_close(
                target.state_dict()[key], model.state_dict()[key]
            )


class _DeckRecordingQModel:
    """Model stub that records the deck tensor seen by a target forward."""

    def __init__(self) -> None:
        self.training = True
        self.deck_inputs: list = []
        self.config = SimpleNamespace(
            action_link_mode="none", action_secondary_slots=0
        )

    def eval(self) -> "_DeckRecordingQModel":
        self.training = False
        return self

    def train(self, mode: bool = True) -> "_DeckRecordingQModel":
        self.training = mode
        return self

    def __call__(self, **kwargs):
        deck = kwargs.get("deck_signatures")
        self.deck_inputs.append(None if deck is None else deck.detach().clone())
        mask = kwargs["action_mask"]
        values = torch.zeros(
            (mask.shape[0], mask.shape[1]), dtype=torch.float32
        )
        return SimpleNamespace(q_win_logits=values, q_return=values)


class DeckSuccessorTargetTest(unittest.TestCase):
    def test_five_step_target_uses_the_successor_deck(self) -> None:
        build = load_runs([FIXTURE])
        vocab = EntityVocab.from_runs(build.runs)
        base = build.runs[0].records[0].raw["observation"]
        decision_tokens = _deck_tokens(base, "ace", vocab)
        successor_tokens = _deck_tokens(base, "king", vocab)
        row = (0.0,) * ACTION_FEATURE_DIM

        def transition(position: int, next_tokens) -> Transition:
            return Transition(
                observation=decision_tokens,
                action_features=(row, row),
                action_mask=(True, True),
                action_index=0,
                reward=0.0,
                next_observation=next_tokens,
                next_action_features=(row, row),
                next_action_mask=(True, True),
                done=False,
                episode_id=1,
                episode_position=position,
            )

        episode = [
            transition(
                position,
                successor_tokens if position == 4 else decision_tokens,
            )
            for position in range(5)
        ]
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        replay.add(1, episode)
        online = _DeckRecordingQModel()
        target = _DeckRecordingQModel()
        targets, mask, missing = compute_win_td_targets(
            online,  # type: ignore[arg-type]
            target,  # type: ignore[arg-type]
            [episode[0]],
            replay,
            steps=5,
            device=torch.device("cpu"),
        )
        self.assertEqual(missing, 0)
        self.assertEqual(mask, (True,))
        self.assertEqual(len(online.deck_inputs), 1)
        self.assertEqual(len(target.deck_inputs), 1)

        expected = entity_batch_to_tensors(
            collate_entity_tokens([successor_tokens])
        )["deck_signatures"]
        decision_deck = entity_batch_to_tensors(
            collate_entity_tokens([decision_tokens])
        )["deck_signatures"]
        torch.testing.assert_close(online.deck_inputs[0], expected)
        torch.testing.assert_close(target.deck_inputs[0], expected)
        self.assertFalse(
            torch.equal(target.deck_inputs[0], decision_deck)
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


class EventWriterTest(unittest.TestCase):
    def test_writer_truncates_appends_and_adds_the_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            writer = EventWriter(path, run_id="test-run", append=False)
            first = writer.emit({"event": "run_start", "fresh": True})
            writer.close()
            resumed = EventWriter(path, run_id="test-run", append=True)
            resumed.emit("episode", episode=0, win=False)
            resumed.close()

            self.assertEqual(first["schema"], SCHEMA)
            self.assertEqual(first["version"], VERSION)
            self.assertEqual(first["source"], "online_q")
            self.assertEqual(first["run_id"], "test-run")
            self.assertIsInstance(first["ts"], float)

            lines = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["event"], "run_start")
            self.assertEqual(lines[1]["event"], "episode")
            self.assertEqual(lines[1]["episode"], 0)

    def test_concurrent_emits_are_whole_lines(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            writer = EventWriter(path, run_id="threaded", append=False)

            def worker(worker_id: int) -> None:
                for index in range(25):
                    writer.emit(
                        {
                            "event": "decision",
                            "worker": worker_id,
                            "index": index,
                            "legal_actions": ["shop/leave_shop"],
                        }
                    )

            threads = [
                threading.Thread(target=worker, args=(worker_id,))
                for worker_id in range(4)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            writer.close()

            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 100)
            for line in lines:
                payload = json.loads(line)
                self.assertEqual(payload["event"], "decision")
                self.assertEqual(payload["run_id"], "threaded")

    def test_emit_after_close_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = EventWriter(
                Path(directory) / "events.jsonl", run_id="closed", append=False
            )
            writer.close()
            with self.assertRaises(ValueError):
                writer.emit({"event": "late"})


class DecisionEventTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        records = list(build.runs[0].records)
        cls.shop_record = next(
            record for record in records if record.observation.stage == "shop"
        )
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
        cls.device = next(cls.model.parameters()).device

    def _select(
        self,
        record: object,
        *,
        events: list[dict[str, object]],
        shop_explore: float = 0.0,
        epsilon: float = 0.0,
        q_head: str = "return",
    ) -> tuple[int, tuple[dict[str, object], ...]]:
        raw = record.raw
        legal = raw["legal_actions"]
        tokens = tokenize_observation(raw["observation"], self.vocab)
        rows = tuple(encode_action(entry) for entry in legal)
        positions = tuple(range(len(rows)))
        selector = make_select_action(
            model=self.model,
            device=self.device,
            epsilon=epsilon,
            rng=random.Random(7),
            counts=ActionCounts(),
            shop_explore=shop_explore,
            blind_explore=0.0,
            count_bonus=0.0,
            q_head=q_head,
            on_select=events.append,
        )
        chosen = selector(raw, tokens, rows, positions)
        return chosen, tuple(events)

    def test_decision_event_has_public_scores_and_chosen_action(self) -> None:
        events: list[dict[str, object]] = []
        chosen, captured = self._select(self.shop_record, events=events)
        self.assertEqual(len(captured), 1)
        event = captured[0]
        legal = self.shop_record.raw["legal_actions"]
        self.assertEqual(event["event"], "decision")
        self.assertEqual(event["stage"], "shop")
        self.assertEqual(event["chosen"], chosen)
        self.assertEqual(event["chosen_index"], chosen)
        self.assertEqual(event["chosen_key"], legal[chosen]["key"])
        self.assertEqual(event["legal_count"], len(legal))
        self.assertEqual(
            event["legal_actions"], [entry["key"] for entry in legal]
        )
        self.assertEqual(
            event["legal_action_keys"], [entry["key"] for entry in legal]
        )
        self.assertEqual(event["q_head"], "return")
        self.assertEqual(len(event["q_values"]), len(legal))
        self.assertTrue(
            all(
                isinstance(value, float) and math.isfinite(value)
                for value in event["q_values"]
            )
        )
        self.assertFalse(event["exploration"])
        self.assertIsInstance(event["latency_ms"], float)
        for hidden_key in ("hand", "jokers", "deck_composition", "draw_pile"):
            self.assertNotIn(hidden_key, event)

    def test_targeted_shop_exploration_omits_q_values(self) -> None:
        build = load_runs([FIXTURE])
        record = next(
            (
                item
                for item in build.runs[0].records
                if item.observation.stage == "shop"
                and any(
                    str(action.get("key", "")).split(":", 1)[0]
                    in ("sell_joker", "sell_consumable", "use_consumable")
                    for action in item.raw["legal_actions"]
                )
            ),
            None,
        )
        if record is None:
            self.skipTest("fixture has no shop sell/use action")
        events: list[dict[str, object]] = []
        _, captured = self._select(record, events=events, shop_explore=1.0)
        self.assertEqual(len(captured), 1)
        event = captured[0]
        self.assertTrue(event["exploration"])
        self.assertEqual(event["exploration_branch"], "shop_targeted")
        self.assertIsNone(event["q_values"])
        self.assertEqual(
            event["active_count"], event["legal_count"]
        )

    def test_shop_sell_probability_telemetry(self) -> None:
        build = load_runs([FIXTURE])
        record = next(
            (
                item
                for item in build.runs[0].records
                if item.observation.stage == "shop"
                and any(
                    str(action.get("key", "")).split(":", 1)[0]
                    == "sell_joker"
                    for action in item.raw["legal_actions"]
                )
            ),
            None,
        )
        if record is None:
            self.skipTest("fixture has no shop Joker sale")
        events: list[dict[str, object]] = []
        _, captured = self._select(
            record, events=events, q_head="win"
        )
        event = captured[0]
        self.assertIn("chosen_probability", event)
        self.assertIn("best_non_sell_probability", event)
        self.assertIn("best_sell_probability", event)
        self.assertIn("sell_probability_gap", event)
        self.assertIsInstance(event["owned_jokers"], list)

    def test_blind_decisions_do_not_emit(self) -> None:
        raw = dict(self.shop_record.raw)
        raw["stage"] = "blind"
        legal = raw["legal_actions"]
        tokens = tokenize_observation(raw["observation"], self.vocab)
        rows = tuple(encode_action(entry) for entry in legal)
        events: list[dict[str, object]] = []
        selector = make_select_action(
            model=self.model,
            device=self.device,
            epsilon=0.0,
            rng=random.Random(7),
            counts=ActionCounts(),
            shop_explore=0.0,
            blind_explore=0.0,
            count_bonus=0.0,
            q_head="return",
            on_select=events.append,
        )
        selector(raw, tokens, rows, tuple(range(len(rows))))
        self.assertEqual(events, [])

    def test_deck_and_run_stats_telemetry_at_pre_blind(self) -> None:
        raw = json.loads(json.dumps(self.shop_record.raw))
        raw["stage"] = "pre_blind"
        observation = raw["observation"]
        observation["deck_composition"] = {
            "total": 52,
            "by_rank": {"ace": 4},
            "by_suit": {"hearts": 13},
            "by_enhancement": {},
            "by_edition": {},
            "by_seal": {},
        }
        observation["run_stats"] = {"cards_added": 2, "tarots_used": 1}
        tokens = tokenize_observation(observation, self.vocab)
        rows = tuple(encode_action(entry) for entry in raw["legal_actions"])
        positions = tuple(range(len(rows)))
        events: list[dict[str, object]] = []
        selector = make_select_action(
            model=self.model,
            device=self.device,
            epsilon=0.0,
            rng=random.Random(7),
            counts=ActionCounts(),
            shop_explore=0.0,
            blind_explore=0.0,
            count_bonus=0.0,
            q_head="return",
            on_select=events.append,
        )
        selector(raw, tokens, rows, positions)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["deck"]["total"], 52)
        self.assertEqual(events[0]["run_stats"]["cards_added"], 2)
        self.assertNotIn("deck_cards", events[0])

    def test_last_blind_score_and_target_telemetry(self) -> None:
        raw = json.loads(json.dumps(self.shop_record.raw))
        raw["stage"] = "post_blind"
        observation = raw["observation"]
        observation["last_score"] = 308.0
        observation["last_clear_target"] = 300.0
        observation["micro_context"] = {
            "last_blind": {
                "ante": 1,
                "blind": "small",
                "cleared": True,
            }
        }
        tokens = tokenize_observation(observation, self.vocab)
        rows = tuple(encode_action(entry) for entry in raw["legal_actions"])
        positions = tuple(range(len(rows)))
        events: list[dict[str, object]] = []
        selector = make_select_action(
            model=self.model,
            device=self.device,
            epsilon=0.0,
            rng=random.Random(7),
            counts=ActionCounts(),
            shop_explore=0.0,
            blind_explore=0.0,
            count_bonus=0.0,
            q_head="return",
            on_select=events.append,
        )
        selector(raw, tokens, rows, positions)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["last_blind_score"], 308.0)
        self.assertEqual(events[0]["last_blind_target"], 300.0)


class MetricsRowHelpersTest(unittest.TestCase):
    def test_flatten_numeric_metrics_skips_flags_and_non_finite(self) -> None:
        flattened = flatten_numeric_metrics(
            {
                "loss": 0.5,
                "flag": True,
                "bad": float("nan"),
                "count": 3,
                "skipped": "text",
            }
        )
        self.assertEqual(
            flattened, {"train_loss": 0.5, "train_count": 3.0}
        )
        self.assertEqual(
            flatten_numeric_metrics({"x": 1}, prefix="hint_"),
            {"hint_x": 1.0},
        )

    def test_reward_statistics(self) -> None:
        stats = reward_statistics([0.0, 2.0, -1.0])
        self.assertEqual(stats["sum"], 1.0)
        self.assertAlmostEqual(stats["mean"], 1.0 / 3.0)
        self.assertEqual(stats["min"], -1.0)
        self.assertEqual(stats["max"], 2.0)
        self.assertEqual(stats["positive_count"], 1)
        self.assertEqual(stats["negative_count"], 1)
        self.assertEqual(stats["zero_count"], 1)
        self.assertEqual(reward_statistics([])["mean"], None)

    def test_cumulative_and_rolling_episode_stats(self) -> None:
        history = [
            {"win": True, "final_ante": 8},
            {"win": False, "final_ante": 3},
            {"win": True, "final_ante": 5},
        ]
        cumulative = cumulative_episode_stats(history)
        self.assertEqual(cumulative["episodes"], 3)
        self.assertEqual(cumulative["wins"], 2)
        self.assertAlmostEqual(cumulative["win_rate"], 2.0 / 3.0)
        self.assertAlmostEqual(cumulative["mean_final_ante"], 16.0 / 3.0)
        rolling = rolling_episode_stats(history, 2)
        self.assertEqual(rolling["episodes"], 2)
        self.assertEqual(rolling["wins"], 1)
        self.assertAlmostEqual(rolling["mean_final_ante"], 4.0)

    def test_ante_histogram_and_action_kinds(self) -> None:
        self.assertEqual(
            ante_histogram([1, 1, 3, 8]),
            {"1": 2, "3": 1, "8": 1},
        )
        self.assertEqual(
            action_kind_counts(
                {"shop/buy_joker": 2, "shop/leave_shop": 1, "blind/x": 4}
            ),
            {"buy_joker": 2, "leave_shop": 1, "x": 4},
        )

    def test_load_metrics_history_skips_failures_and_partial_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text(
                json.dumps({"episode": 0, "win": True, "final_ante": 8})
                + "\n"
                + json.dumps({"episode": 1, "failed": True})
                + "\n"
                + json.dumps({"episode": 2, "win": False, "final_ante": 3})
                + "\n"
                + '{"episode": 3, "win":',
                encoding="utf-8",
            )
            history = load_metrics_history(path)
            self.assertEqual([row["episode"] for row in history], [0, 2])
            self.assertEqual(history[0]["fixture"], False)


_STATIC_Q_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None, "deck": "Red", "stake": "White"})
emit({
    "type": "decision",
    "step": 0,
    "stage": "pre_blind",
    "ante": 1,
    "observation": {"stage": "pre_blind", "ante": 1},
    "legal_actions": [
        {"index": 0, "key": "select_blind:small",
         "action": {"SelectBlind": "Small"}},
        {"index": 1, "key": "skip_blind:small",
         "action": {"SkipBlind": "Small"}},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
line = sys.stdin.readline()
if not line:
    sys.exit(2)
emit({"type": "done", "win": False, "final_ante": 1,
      "end_reason": "lose", "steps": 1})
'''

_NONCONSECUTIVE_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None, "deck": "Red", "stake": "White"})
emit({
    "type": "decision",
    "step": 0,
    "stage": "shop",
    "ante": 1,
    "observation": {"stage": "shop", "ante": 1},
    "legal_actions": [
        {"index": 0, "key": "cash_out", "action": "CashOut"},
        {"index": 1, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
        {"index": 2, "key": "leave_shop", "action": "LeaveShop"},
    ],
    "legal_mask": [1, 0, 1],
    "micro_context": {},
})
line = sys.stdin.readline()
if json.loads(line) != {"action_index": 2}:
    sys.exit(3)
emit({"type": "done", "win": True, "final_ante": 2,
      "end_reason": "win", "steps": 1})
'''

_STEP_CAP_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None, "deck": "Red", "stake": "White"})
emit({
    "type": "decision",
    "step": 0,
    "stage": "shop",
    "ante": 1,
    "observation": {"stage": "shop", "ante": 1},
    "legal_actions": [
        {"index": 0, "key": "cash_out", "action": "CashOut"},
        {"index": 1, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
line = sys.stdin.readline()
if not line:
    sys.exit(2)
emit({"type": "done", "win": False, "final_ante": 1,
      "end_reason": "step_cap", "steps": 1})
'''

_ROUNDTRIP_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None, "deck": "Red", "stake": "White"})
emit({
    "type": "decision",
    "step": 0,
    "stage": "shop",
    "ante": 1,
    "observation": {
        "stage": "shop", "ante": 1, "money": 10,
        "jokers": [],
        "shop": {"jokers": [{"key": "j_red_card", "index": 0}]},
    },
    "legal_actions": [
        {"index": 0, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
        {"index": 1, "key": "leave_shop", "action": "LeaveShop"},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
if json.loads(sys.stdin.readline()) != {"action_index": 0}:
    sys.exit(3)
emit({
    "type": "decision",
    "step": 1,
    "stage": "shop",
    "ante": 1,
    "observation": {
        "stage": "shop", "ante": 1, "money": 6,
        "jokers": [{"key": "j_red_card", "sell_value": 4}],
        "shop": {"jokers": []},
    },
    "legal_actions": [
        {"index": 0, "key": "sell_joker:0", "action": {"SellJoker": 0}},
        {"index": 1, "key": "leave_shop", "action": "LeaveShop"},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
if json.loads(sys.stdin.readline()) != {"action_index": 0}:
    sys.exit(4)
emit({"type": "done", "win": False, "final_ante": 1,
      "end_reason": "lose", "steps": 2})
'''

_PROBE_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None, "deck": "Red", "stake": "White"})
emit({
    "type": "decision",
    "step": 0,
    "stage": "pre_blind",
    "ante": 1,
    "observation": {"stage": "pre_blind", "ante": 1},
    "legal_actions": [
        {"index": 0, "key": "select_blind:small",
         "action": {"SelectBlind": "Small"}},
        {"index": 1, "key": "skip_blind:small",
         "action": {"SkipBlind": "Small"}},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
request = json.loads(sys.stdin.readline())
if request != {"probe": [0]}:
    sys.exit(3)
emit({"type": "probes", "probes": [{
    "action_index": 0,
    "done": False,
    "stage": "pre_blind",
    "ante": 1,
    "observation": {"stage": "pre_blind", "ante": 1},
    "micro_context": {},
    "legal_actions": [
        {"index": 0, "key": "select_blind:small",
         "action": {"SelectBlind": "Small"}},
    ],
    "legal_mask": [1],
    "win": None,
    "final_ante": None,
    "end_reason": None,
}]})
line = sys.stdin.readline()
if json.loads(line) != {"action_index": 0}:
    sys.exit(4)
emit({"type": "done", "win": False, "final_ante": 1,
      "end_reason": "lose", "steps": 1})
'''


class _StaticQModel:
    """Minimal model stub for selector/mask tests."""

    def __init__(self, win_values: list[float]) -> None:
        self.training = True
        self.win_values = win_values
        self.config = SimpleNamespace(action_link_mode="none")
        self.action_masks: list[list[list[bool]]] = []

    def eval(self) -> "_StaticQModel":
        self.training = False
        return self

    def train(self, mode: bool = True) -> "_StaticQModel":
        self.training = mode
        return self

    def __call__(self, **kwargs):
        mask = kwargs["action_mask"].detach().cpu().tolist()
        self.action_masks.append(mask)
        count = int(kwargs["action_features"].shape[1])
        batch_size = int(kwargs["action_features"].shape[0])
        row = self.win_values[:count]
        values = torch.tensor(
            [row for _ in range(batch_size)], dtype=torch.float32
        )
        return SimpleNamespace(q_win_logits=values, q_return=values)


class EffectiveMaskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.select = {
            "index": 0,
            "key": "select_blind:small",
            "action": {"SelectBlind": "Small"},
        }
        cls.skip = {
            "index": 1,
            "key": "skip_blind:small",
            "action": {"SkipBlind": "Small"},
        }

    def _decision(
        self,
        *,
        ante: int = 1,
        legal: list[dict] | None = None,
        mask: list[int] | None = None,
    ) -> dict:
        legal = legal or [self.select, self.skip]
        return {
            "stage": "pre_blind",
            "ante": ante,
            "legal_actions": legal,
            "legal_mask": mask or [1] * len(legal),
        }

    def test_skip_filter_and_fallback(self) -> None:
        decision = self._decision()
        self.assertEqual(
            effective_legal_positions(
                decision, 2, skip_min_ante=9
            ),
            (0,),
        )
        self.assertEqual(
            effective_legal_positions(
                decision, 2, skip_min_ante=0
            ),
            (0, 1),
        )
        only_skip = self._decision(
            legal=[dict(self.skip, index=0)], mask=[1]
        )
        self.assertEqual(
            effective_legal_positions(
                only_skip, 1, skip_min_ante=9
            ),
            (0,),
            "filtering must fall back when it would remove every action",
        )

    def test_nonconsecutive_positions_keep_full_row_indices(self) -> None:
        decision = self._decision(
            legal=[self.select, self.skip, {
                "index": 2,
                "key": "skip_blind:big",
                "action": {"SkipBlind": "Big"},
            }],
            mask=[1, 0, 1],
        )
        self.assertEqual(
            effective_legal_positions(
                decision, 3, skip_min_ante=9
            ),
            (0,),
        )
        self.assertEqual(
            effective_legal_positions(
                decision, 3, skip_min_ante=0
            ),
            (0, 2),
        )

    def test_successor_probe_uses_its_own_stage_and_ante(self) -> None:
        probe = {
            "stage": "pre_blind",
            "ante": 1,
            "legal_actions": [self.select, self.skip],
            "legal_mask": [1, 1],
        }
        rows, mask = _probe_legal_rows(probe, skip_min_ante=9)
        self.assertEqual(len(rows), 2)
        self.assertEqual(mask, (True, False))
        probe_at_nine = dict(probe, ante=9)
        _, later_mask = _probe_legal_rows(
            probe_at_nine, skip_min_ante=9
        )
        self.assertEqual(later_mask, (True, True))

    def test_behavior_and_inference_use_the_effective_mask(self) -> None:
        decision = self._decision()
        rows = tuple(
            encode_action(entry) for entry in decision["legal_actions"]
        )
        model = _StaticQModel([0.0, 10.0])
        allowed = make_select_action(
            model=model,
            device=torch.device("cpu"),
            epsilon=0.0,
            rng=random.Random(0),
            counts=ActionCounts(),
            shop_explore=0.0,
            blind_explore=0.0,
            count_bonus=0.0,
            skip_min_ante=9,
            q_head="win",
        )(decision, self.tokens, rows, (0, 1))
        self.assertEqual(allowed, 0)
        self.assertEqual(model.action_masks[-1], [[True, False]])

        model = _StaticQModel([0.0, 10.0])
        unrestricted = make_select_action(
            model=model,
            device=torch.device("cpu"),
            epsilon=0.0,
            rng=random.Random(0),
            counts=ActionCounts(),
            shop_explore=0.0,
            blind_explore=0.0,
            count_bonus=0.0,
            skip_min_ante=0,
            q_head="win",
        )(decision, self.tokens, rows, (0, 1))
        self.assertEqual(unrestricted, 1)
        self.assertEqual(model.action_masks[-1], [[True, True]])

    def test_evaluation_uses_the_effective_mask(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "fake_env.py"
            script.write_text(
                f"#!{sys.executable}\n{_STATIC_Q_ENV}", encoding="utf-8"
            )
            script.chmod(0o755)
            config = root / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")
            model = _StaticQModel([0.0, 10.0])
            restricted = evaluate_policy(
                model=model,  # type: ignore[arg-type]
                vocab=self.vocab,
                device=torch.device("cpu"),
                env_bin=script,
                config=config,
                seeds=[7],
                ante_cap=1,
                max_steps=1,
                deck="Red",
                stake="White",
                workers=1,
                episode_timeout=None,
                completed_episodes=0,
                trigger="test",
                q_head="win",
                skip_min_ante=9,
            )
            self.assertEqual(
                restricted["eval_action_counts"].get(
                    "pre_blind/select_blind"
                ),
                1,
            )
            self.assertNotIn(
                "pre_blind/skip_blind", restricted["eval_action_counts"]
            )
            self.assertEqual(model.action_masks[-1], [[True, False]])

            model = _StaticQModel([0.0, 10.0])
            unrestricted = evaluate_policy(
                model=model,  # type: ignore[arg-type]
                vocab=self.vocab,
                device=torch.device("cpu"),
                env_bin=script,
                config=config,
                seeds=[7],
                ante_cap=1,
                max_steps=1,
                deck="Red",
                stake="White",
                workers=1,
                episode_timeout=None,
                completed_episodes=0,
                trigger="test",
                q_head="win",
                skip_min_ante=0,
            )
            self.assertEqual(
                unrestricted["eval_action_counts"].get(
                    "pre_blind/skip_blind"
                ),
                1,
            )
            self.assertEqual(model.action_masks[-1], [[True, True]])


class CollectionMaskAndTruncationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)

    def _env(self, directory: Path, body: str) -> tuple[Path, Path]:
        script = directory / "fake_env.py"
        script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        script.chmod(0o755)
        config = directory / "bench.yaml"
        config.write_text("micro: {}\n", encoding="utf-8")
        return script, config

    def test_nonconsecutive_positions_preserve_telemetry_and_mask(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            script, config = self._env(
                Path(temporary), _NONCONSECUTIVE_ENV
            )
            seen_positions: list[tuple[int, ...]] = []

            def select_action(
                decision, tokens, rows, positions
            ) -> int:
                del decision, tokens, rows
                seen_positions.append(tuple(positions))
                return 2

            episode = collect_episode(
                vocab=self.vocab,
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=1,
                deck="Red",
                stake="White",
                reward_config=RewardConfig(),
                select_action=select_action,
                q_win_target_mode="mc",
                skip_min_ante=0,
            )
            self.assertEqual(seen_positions, [(0, 2)])
            self.assertEqual(
                episode.action_counts, {"shop/leave_shop": 1}
            )
            transition = episode.transitions[0]
            self.assertEqual(transition.action_index, 2)
            self.assertEqual(
                transition.action_mask, (True, False, True)
            )
            self.assertEqual(len(transition.action_refs), 3)
            self.assertTrue(transition.done)
            self.assertFalse(transition.truncated)
            self.assertTrue(transition.win_mask)

    def test_win_td_collection_does_not_request_probes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            script, config = self._env(
                Path(temporary), _NONCONSECUTIVE_ENV
            )

            def select_action(
                decision, tokens, rows, positions
            ) -> int:
                del decision, tokens, rows, positions
                return 2

            episode = collect_episode(
                vocab=self.vocab,
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=1,
                deck="Red",
                stake="White",
                reward_config=RewardConfig(),
                select_action=select_action,
                q_win_target_mode="win-td",
                skip_min_ante=0,
            )
            self.assertIsNone(episode.transitions[0].q_win_targets)

    def test_probe_request_and_target_mask_respect_skip_filter(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            script, config = self._env(Path(temporary), _PROBE_ENV)
            seen_positions: list[tuple[int, ...]] = []

            def select_action(
                decision, tokens, rows, positions
            ) -> int:
                del decision, tokens, rows
                seen_positions.append(tuple(positions))
                return 0

            def probe_scorer(probes):
                self.assertEqual(len(probes), 1)
                return ((0.25,), (True,))

            episode = collect_episode(
                vocab=self.vocab,
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=1,
                deck="Red",
                stake="White",
                reward_config=RewardConfig(),
                select_action=select_action,
                q_win_target_mode="probe-q",
                probe_win_scorer=probe_scorer,
                skip_min_ante=9,
            )
            self.assertEqual(seen_positions, [(0,)])
            transition = episode.transitions[0]
            self.assertEqual(transition.action_mask, (True, False))
            self.assertEqual(len(transition.action_refs), 2)
            self.assertEqual(
                transition.q_win_targets, (0.25, 0.0)
            )
            self.assertEqual(
                transition.q_win_target_mask, (True, False)
            )

    def test_money_and_same_shop_joker_roundtrip_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            script, config = self._env(
                Path(temporary), _ROUNDTRIP_ENV
            )

            def select_action(
                decision, tokens, rows, positions
            ) -> int:
                del decision, tokens, rows, positions
                return 0

            episode = collect_episode(
                vocab=self.vocab,
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=4,
                deck="Red",
                stake="White",
                reward_config=RewardConfig(),
                select_action=select_action,
                q_win_target_mode="mc",
                skip_min_ante=0,
            )
            self.assertEqual(episode.joker_buys, 1)
            self.assertEqual(episode.joker_sells, 1)
            self.assertEqual(episode.same_shop_joker_roundtrips, 1)
            self.assertEqual(episode.final_money, 6.0)
            self.assertEqual(episode.money_spent, 4.0)
            self.assertEqual(
                [transition.money for transition in episode.transitions],
                [10.0, 6.0],
            )

    def test_step_cap_is_truncation_not_a_terminal_loss(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            script, config = self._env(Path(temporary), _STEP_CAP_ENV)

            def select_action(
                decision, tokens, rows, positions
            ) -> int:
                del decision, tokens, rows, positions
                return 0

            episode = collect_episode(
                vocab=self.vocab,
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=1,
                deck="Red",
                stake="White",
                reward_config=RewardConfig(),
                select_action=select_action,
                q_win_target_mode="mc",
                skip_min_ante=0,
            )
            transition = episode.transitions[0]
            self.assertTrue(transition.done)
            self.assertTrue(transition.truncated)
            self.assertFalse(transition.win_mask)
            self.assertIsNone(transition.win_target)
            self.assertEqual(transition.reward, 0.0)
            self.assertIsNone(transition.final_ante)


class QLearnerTruncationAndTargetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = next(
            record.raw["observation"]
            for record in build.runs[0].records
            if record.observation.stage == "shop"
        )
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _learner(
        self,
        *,
        q_return_weight: float = 1.0,
        q_win_weight: float = 1.0,
        q_depth_weight: float = 1.0,
        q_win_target_mode: str = "mc",
    ) -> tuple[QLearner, EntityTransformer, EntityTransformer]:
        config = EntityTransformerConfig(
            d_model=32,
            nhead=2,
            layers=1,
            ff=64,
            dropout=0.0,
            category_sizes=self.vocab.category_sizes,
        )
        model = EntityTransformer(config)
        target = EntityTransformer(config)
        target.load_state_dict(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        learner = QLearner(
            model=model,
            target_model=target,
            vocab=self.vocab,
            optimizer=optimizer,
            device=torch.device("cpu"),
            gamma=0.99,
            q_return_weight=q_return_weight,
            q_win_weight=q_win_weight,
            q_depth_weight=q_depth_weight,
            positive_class_weight=1.0,
            gradient_clip=1.0,
            q_win_target_mode=q_win_target_mode,
        )
        return learner, model, target

    def _terminal(self) -> Transition:
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=0,
            reward=10.0,
            next_observation=None,
            next_action_features=(),
            next_action_mask=(),
            done=True,
            win_target=True,
            win_mask=True,
            final_ante=3,
        )

    def _loss(self) -> Transition:
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=0,
            reward=0.0,
            next_observation=None,
            next_action_features=(),
            next_action_mask=(),
            done=True,
            win_target=False,
            win_mask=True,
            final_ante=1,
        )

    def _truncated(self) -> Transition:
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=0,
            reward=0.0,
            next_observation=None,
            next_action_features=(),
            next_action_mask=(),
            done=True,
            truncated=True,
            win_target=None,
            win_mask=False,
            final_ante=None,
        )

    def test_truncated_transition_has_no_false_td_or_aux_loss(self) -> None:
        learner, _, _ = self._learner()
        metrics = learner.train_step([self._truncated()])
        self.assertEqual(metrics["q_return_loss"], 0.0)
        self.assertEqual(metrics["q_depth_loss"], 0.0)
        self.assertEqual(metrics["q_win_loss"], 0.0)
        self.assertEqual(metrics["loss"], 0.0)
        self.assertTrue(math.isfinite(metrics["loss"]))

    def test_win_td_uses_terminal_outcome_and_skips_truncation(self) -> None:
        learner, _, _ = self._learner(q_win_target_mode="win-td")
        metrics = learner.train_step(
            [self._terminal(), self._truncated()]
        )
        self.assertEqual(metrics["q_win_labels"], 1.0)
        self.assertEqual(metrics["q_win_target_mean"], 1.0)
        self.assertEqual(metrics["q_win_positive_rate"], 1.0)
        self.assertGreater(metrics["q_win_loss"], 0.0)
        self.assertTrue(math.isfinite(metrics["loss"]))

    def test_win_td_accepts_supplied_n_step_targets(self) -> None:
        learner, _, _ = self._learner(q_win_target_mode="win-td")
        metrics = learner.train_step(
            [self._terminal(), self._loss()],
            win_td_targets=(1.0, 0.0),
            win_td_mask=(True, True),
        )
        self.assertEqual(metrics["q_win_labels"], 2.0)
        self.assertAlmostEqual(metrics["q_win_target_mean"], 0.5)
        self.assertGreaterEqual(metrics["q_win_td_error_abs_mean"], 0.0)
        self.assertGreaterEqual(metrics["q_win_td_error_p90"], 0.0)
        self.assertTrue(math.isfinite(metrics["q_win_td_error_abs_mean"]))
        self.assertTrue(math.isfinite(metrics["q_win_td_error_p90"]))
        self.assertAlmostEqual(metrics["q_win_mc_outcome_mean"], 0.5)

    def test_mc_outcome_mean_counts_only_non_truncated_rows(self) -> None:
        learner, _, _ = self._learner(q_win_target_mode="mc")
        metrics = learner.train_step(
            [self._terminal(), self._loss(), self._truncated()]
        )
        self.assertAlmostEqual(metrics["q_win_mc_outcome_mean"], 0.5)
        self.assertEqual(metrics["q_win_labels"], 2.0)

    def test_win_event_accepts_supplied_event_targets(self) -> None:
        learner, _, _ = self._learner(q_win_target_mode="win-td-event")
        metrics = learner.train_step(
            [self._terminal(), self._loss()],
            win_td_targets=(1.0, 0.0),
            win_td_mask=(True, True),
        )
        self.assertEqual(metrics["q_win_labels"], 2.0)
        self.assertAlmostEqual(metrics["q_win_target_mean"], 0.5)
        self.assertTrue(math.isfinite(metrics["q_win_loss"]))

    def test_win_only_event_targets_skip_return_bootstrap(self) -> None:
        learner, _, _ = self._learner(
            q_return_weight=0.0,
            q_win_target_mode="win-td-event",
        )
        metrics = learner.train_step(
            [self._terminal(), self._loss()],
            win_td_targets=(1.0, 0.0),
            win_td_mask=(True, True),
        )
        self.assertEqual(metrics["q_return_loss"], 0.0)
        self.assertEqual(metrics["q_win_labels"], 2.0)

    def test_win_td_bootstraps_from_an_observed_successor(self) -> None:
        learner, _, _ = self._learner(q_win_target_mode="win-td")
        transition = Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=0,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            final_ante=None,
        )
        metrics = learner.train_step([transition])
        self.assertEqual(metrics["q_win_labels"], 1.0)
        self.assertGreaterEqual(metrics["q_win_target_mean"], 0.0)
        self.assertLessEqual(metrics["q_win_target_mean"], 1.0)
        self.assertTrue(math.isfinite(metrics["q_win_loss"]))

    def test_truncated_episode_depth_labels_are_masked(self) -> None:
        learner, _, _ = self._learner()
        transition = Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=0,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            final_ante=None,
        )
        metrics = learner.train_step([transition])
        self.assertEqual(metrics["q_depth_loss"], 0.0)
        self.assertGreater(metrics["q_return_loss"], 0.0)
        self.assertTrue(math.isfinite(metrics["loss"]))

    def test_genuine_terminal_keeps_reward_and_aux_labels(self) -> None:
        learner, _, _ = self._learner()
        metrics = learner.train_step([self._terminal()])
        self.assertGreater(metrics["q_return_loss"], 0.0)
        self.assertGreater(metrics["q_win_loss"], 0.0)
        self.assertGreater(metrics["q_depth_loss"], 0.0)
        self.assertAlmostEqual(metrics["target_mean"], 10.0)
        self.assertTrue(math.isfinite(metrics["loss"]))

        loss = Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=0,
            reward=0.0,
            next_observation=None,
            next_action_features=(),
            next_action_mask=(),
            done=True,
            win_target=False,
            win_mask=True,
            final_ante=1,
        )
        metrics = learner.train_step([loss])
        self.assertGreater(metrics["q_return_loss"], 0.0)
        self.assertGreater(metrics["q_win_loss"], 0.0)
        self.assertGreater(metrics["q_depth_loss"], 0.0)
        self.assertAlmostEqual(metrics["target_mean"], 0.0)
        self.assertTrue(math.isfinite(metrics["loss"]))

    def test_zero_auxiliary_weights_are_finite_and_trainable(self) -> None:
        learner, _, _ = self._learner(
            q_return_weight=0.0,
            q_win_weight=0.0,
            q_depth_weight=0.0,
        )
        metrics = learner.train_step([self._terminal()])
        self.assertEqual(metrics["loss"], 0.0)
        self.assertTrue(math.isfinite(metrics["loss"]))

    def test_truncated_hint_sample_is_excluded_from_both_losses(self) -> None:
        learner, _, _ = self._learner()
        metrics = learner.train_hint_step(
            [
                HintSample(
                    observation=self.tokens,
                    hint_index=0,
                    blind_clear=None,
                    win_target=None,
                    win_mask=False,
                )
            ]
        )
        self.assertEqual(metrics["hint_win_loss"], 0.0)
        self.assertEqual(metrics["hint_clear_loss"], 0.0)
        self.assertEqual(metrics["hint_mean"], 0.0)
        self.assertEqual(metrics["hint_loss"], 0.0)

    def test_target_network_matches_the_online_model_after_sync(self) -> None:
        learner, model, target = self._learner()
        self.assertTrue(
            torch.equal(
                model.q_win_head.weight,
                target.q_win_head.weight,
            ),
            "a fresh target network must start as a copy of the online model",
        )
        with torch.no_grad():
            model.q_win_head.weight.add_(1.0)
        learner.sync_target()
        self.assertTrue(
            torch.equal(
                model.q_win_head.weight,
                target.q_win_head.weight,
            )
        )
        self.assertTrue(
            all(
                not parameter.requires_grad
                for parameter in target.parameters()
            )
        )

    def test_inference_q_win_values_use_the_effective_mask(self) -> None:
        model = _StaticQModel([0.0, 10.0])
        values = q_win_values(
            model,  # type: ignore[arg-type]
            self.tokens,
            (self.row, self.row),
            device=torch.device("cpu"),
            positions=(0,),
        )
        self.assertEqual(len(values), 2)
        self.assertEqual(model.action_masks[-1], [[True, False]])


class EntityLinkedOnlineQTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _model(self) -> EntityTransformer:
        config = EntityTransformerConfig(
            d_model=32,
            nhead=2,
            layers=1,
            ff=64,
            dropout=0.0,
            category_sizes=self.vocab.category_sizes,
            action_link_mode="entity_v1",
            action_secondary_slots=8,
        )
        torch.manual_seed(11)
        model = EntityTransformer(config).eval()
        with torch.no_grad():
            model.action_primary_proj.weight.normal_(std=0.02)
            model.action_secondary_proj.weight.normal_(std=0.02)
        return model

    def _learner(self) -> tuple[QLearner, EntityTransformer, EntityTransformer]:
        model = self._model()
        target = EntityTransformer(model.config).eval()
        target.load_state_dict(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        learner = QLearner(
            model=model,
            target_model=target,
            vocab=self.vocab,
            optimizer=optimizer,
            device=torch.device("cpu"),
            gamma=0.99,
            q_return_weight=0.1,
            q_win_weight=1.0,
            q_depth_weight=0.15,
            positive_class_weight=1.0,
            gradient_clip=1.0,
            q_win_target_mode="win-td",
        )
        return learner, model, target

    def _refs(self, count: int) -> tuple[ActionEntityRefs, ...]:
        return tuple(
            ActionEntityRefs(primary=0, secondary=(0,))
            for _ in range(count)
        )

    def _transition(
        self,
        *,
        done: bool = False,
        win: bool | None = None,
        episode_id: int = 1,
        position: int = 0,
    ) -> Transition:
        refs = self._refs(2)
        if done:
            return Transition(
                observation=self.tokens,
                action_features=(self.row, self.row),
                action_mask=(True, True),
                action_index=0,
                reward=1.0 if win else 0.0,
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                next_action_refs=(),
                done=True,
                win_target=win,
                win_mask=True,
                final_ante=3 if win else 1,
                episode_id=episode_id,
                episode_position=position,
                action_refs=refs,
            )
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=0,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            next_action_refs=refs,
            done=False,
            win_target=win,
            win_mask=True,
            episode_id=episode_id,
            episode_position=position,
            action_refs=refs,
        )

    def test_linked_train_step_is_finite_and_uses_refs(self) -> None:
        learner, model, _ = self._learner()
        metrics = learner.train_step(
            [self._transition(done=True, win=True), self._transition(done=True, win=False)],
            win_td_targets=(1.0, 0.0),
            win_td_mask=(True, True),
        )
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertEqual(metrics["q_win_labels"], 2.0)
        self.assertGreater(metrics["q_win_td_error_abs_mean"], 0.0)
        self.assertIsNotNone(model.action_primary_proj.weight.grad)

    def test_linked_model_rejects_missing_transition_refs(self) -> None:
        learner, _, _ = self._learner()
        transition = self._transition(done=True, win=True)
        transition = Transition(
            observation=transition.observation,
            action_features=transition.action_features,
            action_mask=transition.action_mask,
            action_index=transition.action_index,
            reward=transition.reward,
            next_observation=None,
            next_action_features=(),
            next_action_mask=(),
            done=True,
            win_target=True,
            win_mask=True,
            final_ante=3,
        )
        with self.assertRaises(OnlineQError):
            learner.train_step([transition])

    def test_linked_inference_requires_refs(self) -> None:
        model = self._model()
        refs = self._refs(2)
        values = q_win_values(
            model,
            self.tokens,
            (self.row, self.row),
            device=torch.device("cpu"),
            references=refs,
        )
        self.assertEqual(len(values), 2)
        with self.assertRaises(OnlineQError):
            q_win_values(
                model,
                self.tokens,
                (self.row, self.row),
                device=torch.device("cpu"),
            )

    def test_linked_episode_diagnostics_run(self) -> None:
        model = self._model()
        target = EntityTransformer(model.config).eval()
        target.load_state_dict(model.state_dict())
        transitions = [
            self._transition(win=True, episode_id=1, position=0),
            self._transition(done=True, win=True, episode_id=1, position=1),
        ]
        metrics = q_win_episode_diagnostics(
            model,
            target,
            transitions,
            device=torch.device("cpu"),
        )
        self.assertIn("q_win_initial_state_mean", metrics)
        self.assertIn("q_win_terminal_win_prob", metrics)

    def test_linked_five_step_bootstrap_uses_successor_refs(self) -> None:
        model = self._model()
        target = EntityTransformer(model.config).eval()
        target.load_state_dict(model.state_dict())
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        episode = [
            self._transition(win=True, episode_id=1, position=position)
            for position in range(5)
        ] + [self._transition(done=True, win=True, episode_id=1, position=5)]
        replay.add(1, episode)
        targets, mask, missing = compute_win_td_targets(
            model,
            target,
            [episode[0]],
            replay,
            steps=5,
            device=torch.device("cpu"),
        )
        self.assertEqual(missing, 0)
        self.assertEqual(mask, (True,))
        self.assertGreaterEqual(targets[0], 0.0)
        self.assertLessEqual(targets[0], 1.0)

    def test_link_projection_is_trainable_in_heads_scope(self) -> None:
        model = self._model()
        set_q_train_scope(model, "heads")
        self.assertTrue(model.action_primary_proj.weight.requires_grad)
        self.assertTrue(model.action_secondary_proj.weight.requires_grad)


class WinEventCLITest(unittest.TestCase):
    def test_win_event_flags_and_validation(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--checkpoint",
                "unused.pt",
                "--q-win-target",
                "win-td-event",
                "--win-td-event-kind",
                "exit",
                "--win-td-event-count",
                "2",
                "--win-td-event-max-steps",
                "32",
                "--win-td-event-cut-nongreedy",
                "off",
                "--win-td-event-cut-tolerance",
                "1e-4",
            ]
        )
        _validate_args(args)
        self.assertEqual(args.q_win_target, "win-td-event")
        self.assertEqual(args.win_td_event_kind, "exit")
        self.assertEqual(args.win_td_event_count, 2)
        self.assertEqual(args.win_td_event_max_steps, 32)
        self.assertEqual(args.win_td_event_cut_nongreedy, "off")
        self.assertEqual(args.win_td_event_cut_tolerance, 1e-4)

        for flag, value in (
            ("--win-td-event-count", "0"),
            ("--win-td-event-max-steps", "0"),
            ("--win-td-event-cut-tolerance", "-1"),
        ):
            with self.subTest(flag=flag):
                with self.assertRaises(OnlineQError):
                    _validate_args(
                        parser.parse_args(
                            [
                                "--checkpoint",
                                "unused.pt",
                                "--q-win-target",
                                "win-td-event",
                                flag,
                                value,
                            ]
                        )
                    )


class StageEpsilonTest(unittest.TestCase):
    def test_stage_schedule_and_choice_clock(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--checkpoint",
                "unused.pt",
                "--epsilon-start",
                "0.30",
                "--epsilon-end",
                "0.05",
                "--epsilon-decay-decisions",
                "100",
                "--epsilon-clock",
                "choice",
                "--blind-epsilon-start",
                "0.02",
                "--blind-epsilon-end",
                "0.005",
                "--pre-blind-epsilon-start",
                "0.05",
                "--pre-blind-epsilon-end",
                "0.02",
            ]
        )
        _validate_args(args)
        self.assertEqual(_epsilon_at(args, 10000, 0), 0.30)
        self.assertAlmostEqual(_epsilon_at(args, 0, 50), 0.175)
        schedule = _stage_epsilon_schedule(args, 0, 50)
        self.assertAlmostEqual(schedule["blind"], 0.0125)
        self.assertAlmostEqual(schedule["pre_blind"], 0.035)

    def test_stage_overrides_must_be_complete_and_valid(self) -> None:
        parser = build_arg_parser()
        for values in (
            ["--blind-epsilon-start", "0.02"],
            ["--pre-blind-epsilon-end", "0.02"],
            ["--blind-epsilon-start", "1.5", "--blind-epsilon-end", "0.2"],
        ):
            with self.subTest(values=values):
                with self.assertRaises(OnlineQError):
                    _validate_args(
                        parser.parse_args(
                            ["--checkpoint", "unused.pt", *values]
                        )
                    )


class StratifiedReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _transition(
        self,
        stage: str,
        kind: str | None,
        *,
        episode_id: int = 1,
        position: int = 0,
    ) -> Transition:
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=0,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            stage=stage,
            action_kind=kind,
            episode_id=episode_id,
            episode_position=position,
        )

    def test_bucket_classification_and_sampling(self) -> None:
        replay = StratifiedReplay(
            100,
            shop_fraction=0.5,
            blind_intervention_fraction=0.2,
            continue_fraction=0.2,
        )
        replay.add_many(
            [
                self._transition("shop", "leave_shop", position=0),
                self._transition("pack_open", "pick_pack_card", position=1),
                self._transition("blind", "sell_joker", position=2),
                self._transition("blind", "continue_blind", position=3),
                self._transition("pre_blind", "select_blind", position=4),
            ]
        )
        self.assertEqual(replay.live_counts(), {
            "shop_pack": 2,
            "blind_intervention": 1,
            "blind_continue": 1,
            "other": 1,
        })
        items = replay.sample(10, random.Random(7))
        self.assertEqual(len(items), 10)
        self.assertTrue(all(isinstance(item, Transition) for item in items))

    def test_unknown_blind_kind_is_rejected(self) -> None:
        replay = StratifiedReplay(10)
        with self.assertRaisesRegex(ValueError, "blind action kind"):
            replay.add_many([self._transition("blind", None)])

    def test_remove_episode_clears_all_sampled_rows(self) -> None:
        replay = StratifiedReplay(100)
        replay.add_many(
            [
                self._transition("shop", "cash_out", episode_id=1),
                self._transition("blind", "sell_joker", episode_id=1, position=1),
                self._transition("blind", "continue_blind", episode_id=2, position=0),
            ]
        )
        replay.remove_episode(1)
        self.assertEqual(sum(replay.live_counts().values()), 1)
        for _ in range(20):
            items = replay.sample(1, random.Random(3))
            self.assertEqual(items[0].episode_id, 2)

    def test_episode_eviction_reports_ids(self) -> None:
        episodes = EpisodeReplay(max_episodes=1, max_transitions=10)
        first = [self._transition("shop", "cash_out", episode_id=1)]
        second = [self._transition("shop", "cash_out", episode_id=2)]
        self.assertEqual(episodes.add(1, first), ())
        self.assertEqual(episodes.add(2, second), (1,))
        self.assertIsNone(episodes.episode(1))
        self.assertIsNotNone(episodes.episode(2))

    def test_cli_per_hand_replay_validation(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--checkpoint",
                "unused.pt",
                "--replay-stratification",
                "per_hand",
                "--shop-replay-fraction",
                "0.5",
                "--blind-intervention-replay-fraction",
                "0.2",
                "--continue-replay-fraction",
                "0.2",
            ]
        )
        _validate_args(args)
        with self.assertRaisesRegex(OnlineQError, "must sum to at most 1"):
            _validate_args(
                parser.parse_args(
                    [
                        "--checkpoint",
                        "unused.pt",
                        "--replay-stratification",
                        "per_hand",
                        "--shop-replay-fraction",
                        "0.8",
                        "--blind-intervention-replay-fraction",
                        "0.3",
                    ]
                )
            )
        with self.assertRaisesRegex(OnlineQError, "win-replay-extra"):
            _validate_args(
                parser.parse_args(
                    [
                        "--checkpoint",
                        "unused.pt",
                        "--replay-stratification",
                        "per_hand",
                        "--win-replay-extra",
                        "1",
                    ]
                )
            )

    def test_oversized_episode_is_not_live(self) -> None:
        episodes = EpisodeReplay(max_episodes=10, max_transitions=2)
        transitions = [
            self._transition("shop", "cash_out", episode_id=1, position=position)
            for position in range(3)
        ]
        evicted = episodes.add(1, transitions)
        self.assertEqual(evicted, (1,))
        self.assertIsNone(episodes.episode(1))


class ProbeSafetyGateTest(unittest.TestCase):
    def test_probe_modes_require_explicit_opt_in(self) -> None:
        parser = build_arg_parser()
        with self.assertRaises(OnlineQError):
            _validate_args(
                parser.parse_args(
                    ["--checkpoint", "unused.pt", "--q-win-target", "probe-q"]
                )
            )
        _validate_args(
            parser.parse_args(
                [
                    "--checkpoint",
                    "unused.pt",
                    "--q-win-target",
                    "probe-q",
                    "--allow-unsafe-probes",
                ]
            )
        )
        _validate_args(
            parser.parse_args(
                ["--checkpoint", "unused.pt", "--q-win-target", "mc"]
            )
        )
        with self.assertRaises(OnlineQError):
            _validate_args(
                parser.parse_args(
                    [
                        "--checkpoint",
                        "unused.pt",
                        "--action-link-mode",
                        "entity_v1",
                        "--offline-q-corpus",
                        "unused",
                    ]
                )
            )
        with self.assertRaises(OnlineQError):
            _validate_args(
                parser.parse_args(
                    [
                        "--checkpoint",
                        "unused.pt",
                        "--action-link-mode",
                        "entity_v1",
                        "--q-win-target",
                        "probe-q",
                        "--allow-unsafe-probes",
                    ]
                )
            )
        with self.assertRaises(OnlineQError):
            _validate_args(
                parser.parse_args(
                    [
                        "--resume",
                        "unused.pt",
                        "--action-link-mode",
                        "entity_v1",
                    ]
                )
            )
        _validate_args(
            parser.parse_args(
                [
                    "--checkpoint",
                    "unused.pt",
                    "--q-win-target",
                    "win-td",
                ]
            )
        )


class WinTDReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _transition(
        self,
        position: int,
        *,
        done: bool = False,
        truncated: bool = False,
        win: bool | None = None,
        episode_id: int = 1,
    ) -> Transition:
        if done:
            return Transition(
                observation=self.tokens,
                action_features=(self.row, self.row),
                action_mask=(True, True),
                action_index=0,
                reward=0.0,
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                done=True,
                truncated=truncated,
                win_target=None if truncated else win,
                win_mask=not truncated,
                final_ante=None if truncated else (3 if win is not None else None),
                episode_id=episode_id,
                episode_position=position,
            )
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=0,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            win_target=win,
            win_mask=True,
            episode_id=episode_id,
            episode_position=position,
        )

    def test_episode_replay_round_trip_and_eviction(self) -> None:
        replay = EpisodeReplay(max_episodes=10, max_transitions=3)
        replay.add(1, [self._transition(0), self._transition(1)])
        self.assertEqual(len(replay), 2)
        self.assertEqual(len(replay.episode(1)), 2)
        replay.add(2, [self._transition(0), self._transition(1)])
        self.assertIsNone(replay.episode(1))
        self.assertIsNotNone(replay.episode(2))
        self.assertLessEqual(len(replay), 3)

    def test_terminal_within_window_uses_outcome(self) -> None:
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        episode = [
            self._transition(0),
            self._transition(1),
            self._transition(2, done=True, win=True),
        ]
        replay.add(1, episode)
        online = _StaticQModel([0.0, 10.0])
        target = _StaticQModel([0.0, 10.0])
        targets, mask, missing = compute_win_td_targets(
            online,  # type: ignore[arg-type]
            target,  # type: ignore[arg-type]
            [episode[0], episode[1]],
            replay,
            steps=5,
            device=torch.device("cpu"),
        )
        self.assertEqual(targets, (1.0, 1.0))
        self.assertEqual(mask, (True, True))
        self.assertEqual(missing, 0)

    def test_terminal_at_exact_five_steps_bootstraps(self) -> None:
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        episode = [
            self._transition(0),
            self._transition(1),
            self._transition(2),
            self._transition(3),
            self._transition(4),
            self._transition(5, done=True, win=True),
        ]
        replay.add(1, episode)
        online = _StaticQModel([0.0, 10.0])
        target = _StaticQModel([0.0, 10.0])
        targets, mask, missing = compute_win_td_targets(
            online,  # type: ignore[arg-type]
            target,  # type: ignore[arg-type]
            [episode[0], episode[1]],
            replay,
            steps=5,
            device=torch.device("cpu"),
        )
        self.assertTrue(mask[0])
        self.assertGreater(targets[0], 0.9)
        self.assertEqual(targets[1], 1.0)
        self.assertEqual(mask, (True, True))
        self.assertEqual(missing, 0)

    def test_truncation_in_window_masks_sample(self) -> None:
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        episode = [
            self._transition(0),
            self._transition(1),
            self._transition(2, done=True, truncated=True),
        ]
        replay.add(1, episode)
        online = _StaticQModel([0.0, 10.0])
        target = _StaticQModel([0.0, 10.0])
        targets, mask, missing = compute_win_td_targets(
            online,  # type: ignore[arg-type]
            target,  # type: ignore[arg-type]
            [episode[0], episode[2]],
            replay,
            steps=5,
            device=torch.device("cpu"),
        )
        self.assertEqual(mask, (False, False))
        self.assertEqual(targets, (0.0, 0.0))
        self.assertEqual(missing, 0)

    def test_missing_episode_reference_masks(self) -> None:
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        transition = self._transition(0, episode_id=99)
        targets, mask, missing = compute_win_td_targets(
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            [transition],
            replay,
            steps=5,
            device=torch.device("cpu"),
        )
        self.assertEqual(mask, (False,))
        self.assertEqual(targets, (0.0,))
        self.assertEqual(missing, 1)

    def test_bootstrap_batch_matches_singletons_across_state_lengths(
        self,
    ) -> None:
        build = load_runs([FIXTURE])
        vocab = EntityVocab.from_runs(build.runs)
        observations = [
            record.raw["observation"]
            for record in build.runs[0].records
        ]
        tokens = [
            tokenize_observation(observation, vocab)
            for observation in observations
        ]
        short_index = min(range(len(tokens)), key=lambda i: len(tokens[i]))
        long_index = max(range(len(tokens)), key=lambda i: len(tokens[i]))
        if short_index == long_index:  # pragma: no cover - fixture invariant
            self.skipTest("fixture observations all have the same length")
        config = EntityTransformerConfig(
            d_model=32,
            nhead=2,
            layers=1,
            ff=64,
            dropout=0.0,
            category_sizes=vocab.category_sizes,
        )
        torch.manual_seed(4)
        online = EntityTransformer(config).eval()
        target = EntityTransformer(config).eval()
        target.load_state_dict(online.state_dict())
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)

        def episode(
            episode_id: int,
            next_tokens,
        ) -> list[Transition]:
            return [
                Transition(
                    observation=tokens[short_index],
                    action_features=(self.row, self.row),
                    action_mask=(True, True),
                    action_index=0,
                    reward=0.0,
                    next_observation=next_tokens,
                    next_action_features=(self.row, self.row),
                    next_action_mask=(True, True),
                    done=False,
                    episode_id=episode_id,
                    episode_position=0,
                ),
                self._transition(
                    1,
                    done=True,
                    win=True,
                    episode_id=episode_id,
                ),
            ]

        short_episode = episode(1, tokens[short_index])
        long_episode = episode(2, tokens[long_index])
        replay.add(1, short_episode)
        replay.add(2, long_episode)
        batch_targets, batch_mask, missing = compute_win_td_targets(
            online,
            target,
            [short_episode[0], long_episode[0]],
            replay,
            steps=1,
            device=torch.device("cpu"),
        )
        short_targets, short_mask, _ = compute_win_td_targets(
            online,
            target,
            [short_episode[0]],
            replay,
            steps=1,
            device=torch.device("cpu"),
        )
        long_targets, long_mask, _ = compute_win_td_targets(
            online,
            target,
            [long_episode[0]],
            replay,
            steps=1,
            device=torch.device("cpu"),
        )
        self.assertEqual(missing, 0)
        self.assertEqual(batch_mask, (True, True))
        self.assertTrue(short_mask[0] and long_mask[0])
        self.assertAlmostEqual(batch_targets[0], short_targets[0], places=5)
        self.assertAlmostEqual(batch_targets[1], long_targets[0], places=5)

    def test_one_step_bootstrap_matches_observed_successor(self) -> None:
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        episode = [
            self._transition(0),
            self._transition(1, done=True, win=True),
        ]
        replay.add(1, episode)
        targets, mask, _ = compute_win_td_targets(
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            [episode[0]],
            replay,
            steps=1,
            device=torch.device("cpu"),
        )
        self.assertTrue(mask[0])
        self.assertGreater(targets[0], 0.9)


class WinEventTargetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _transition(
        self,
        position: int,
        stage: str,
        *,
        done: bool = False,
        truncated: bool = False,
        win: bool | None = None,
        action_index: int = 1,
        mask: tuple[bool, ...] = (True, True),
        episode_id: int = 1,
    ) -> Transition:
        if done:
            return Transition(
                observation=self.tokens,
                action_features=(self.row, self.row),
                action_mask=(True, True),
                action_index=action_index,
                reward=0.0,
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                done=True,
                truncated=truncated,
                win_target=None if truncated else win,
                win_mask=not truncated,
                stage=stage,
                episode_id=episode_id,
                episode_position=position,
            )
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=mask,
            action_index=action_index,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            win_target=None,
            win_mask=True,
            stage=stage,
            episode_id=episode_id,
            episode_position=position,
        )

    def _run(
        self,
        episode: list[Transition],
        positions: list[int],
        *,
        event_count: int = 1,
        max_steps: int = 64,
        event_kind: str = "boundary",
        cut_nongreedy: str = "watkins",
        online_values: list[float] | None = None,
        replay_episode_id: int = 1,
    ):
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        replay.add(1, episode)
        values = online_values or [0.0, 10.0]
        return compute_win_event_targets(
            _StaticQModel(values),  # type: ignore[arg-type]
            _StaticQModel(values),  # type: ignore[arg-type]
            [episode[position] for position in positions],
            replay,
            event_count=event_count,
            max_steps=max_steps,
            event_kind=event_kind,
            cut_nongreedy=cut_nongreedy,
            device=torch.device("cpu"),
        )

    def test_shop_to_blind_entry_bootstraps_at_boundary(self) -> None:
        episode = [
            self._transition(0, "shop"),
            self._transition(1, "pre_blind"),
            self._transition(2, "blind"),
            self._transition(3, "blind"),
        ]
        targets, mask, missing, metrics = self._run(
            episode, [0], cut_nongreedy="off"
        )
        self.assertEqual(missing, 0)
        self.assertTrue(mask[0])
        self.assertGreater(targets[0], 0.9)
        self.assertEqual(metrics["q_win_event_boundary"], 1.0)
        self.assertEqual(metrics["q_win_event_bootstrap"], 1.0)

    def test_blind_exit_bootstraps_from_post_blind(self) -> None:
        episode = [
            self._transition(0, "blind"),
            self._transition(1, "post_blind"),
        ]
        targets, mask, _, metrics = self._run(
            episode, [0], cut_nongreedy="off"
        )
        self.assertTrue(mask[0])
        self.assertGreater(targets[0], 0.9)
        self.assertEqual(metrics["q_win_event_boundary"], 1.0)

    def test_two_events_include_entry_and_exit(self) -> None:
        episode = [
            self._transition(0, "pre_blind"),
            self._transition(1, "blind"),
            self._transition(2, "blind"),
            self._transition(3, "post_blind"),
        ]
        targets, mask, _, metrics = self._run(
            episode, [0], event_count=2, cut_nongreedy="off"
        )
        self.assertTrue(mask[0])
        self.assertGreater(targets[0], 0.9)
        self.assertEqual(metrics["q_win_event_boundary"], 1.0)
        self.assertEqual(metrics["q_win_event_count_mean"], 2.0)

    def test_terminal_before_boundary_uses_outcome(self) -> None:
        episode = [
            self._transition(0, "shop"),
            self._transition(1, "blind", done=True, win=True),
        ]
        targets, mask, _, metrics = self._run(
            episode, [0], cut_nongreedy="off"
        )
        self.assertEqual(targets, (1.0,))
        self.assertEqual(mask, (True,))
        self.assertEqual(metrics["q_win_event_terminal"], 1.0)

    def test_truncation_masks_event_target(self) -> None:
        episode = [
            self._transition(0, "blind"),
            self._transition(1, "blind", done=True, truncated=True),
        ]
        targets, mask, _, metrics = self._run(
            episode, [0], cut_nongreedy="off"
        )
        self.assertEqual(mask, (False,))
        self.assertEqual(metrics["q_win_event_end"], 1.0)

    def test_event_horizon_cap_masks(self) -> None:
        episode = [
            self._transition(0, "shop"),
            self._transition(1, "shop"),
            self._transition(2, "shop"),
        ]
        _, mask, _, metrics = self._run(
            episode, [0], max_steps=2, cut_nongreedy="off"
        )
        self.assertEqual(mask, (False,))
        self.assertEqual(metrics["q_win_event_cap"], 1.0)

    def test_exit_kind_skips_entry_boundary(self) -> None:
        episode = [
            self._transition(0, "shop"),
            self._transition(1, "pre_blind"),
            self._transition(2, "blind"),
            self._transition(3, "post_blind"),
        ]
        _, mask, _, metrics = self._run(
            episode,
            [0],
            event_kind="exit",
            cut_nongreedy="off",
        )
        self.assertTrue(mask[0])
        self.assertEqual(metrics["q_win_event_boundary"], 1.0)
        self.assertEqual(metrics["q_win_event_steps_mean"], 3.0)

    def test_watkins_cuts_before_first_nongreedy_action(self) -> None:
        episode = [
            self._transition(0, "shop", action_index=0),
            self._transition(1, "shop", action_index=0),
            self._transition(2, "pre_blind", action_index=0),
            self._transition(3, "blind"),
        ]
        targets, mask, _, metrics = self._run(episode, [0])
        self.assertTrue(mask[0])
        self.assertGreater(targets[0], 0.9)
        self.assertEqual(metrics["q_win_event_cut"], 1.0)
        self.assertEqual(metrics["q_win_event_bootstrap"], 1.0)
        self.assertEqual(metrics["q_win_event_candidate_states"], 2.0)

    def test_all_greedy_interventions_use_boundary(self) -> None:
        episode = [
            self._transition(0, "shop", action_index=0),
            self._transition(1, "shop", action_index=1),
            self._transition(2, "pre_blind", action_index=1),
            self._transition(3, "blind"),
        ]
        _, mask, _, metrics = self._run(episode, [0])
        self.assertTrue(mask[0])
        self.assertEqual(metrics["q_win_event_cut"], 0.0)
        self.assertEqual(metrics["q_win_event_bootstrap"], 1.0)

    def test_start_action_is_never_cut(self) -> None:
        episode = [
            self._transition(0, "shop", action_index=0),
            self._transition(1, "shop", action_index=1),
            self._transition(2, "pre_blind", action_index=1),
            self._transition(3, "blind"),
        ]
        _, mask, _, metrics = self._run(episode, [0])
        self.assertTrue(mask[0])
        self.assertEqual(metrics["q_win_event_cut"], 0.0)

    def test_singleton_candidates_are_not_evaluated_for_watkins(self) -> None:
        episode = [
            self._transition(0, "shop", action_index=0),
            self._transition(
                1,
                "shop",
                action_index=0,
                mask=(True, False),
            ),
            self._transition(2, "pre_blind", action_index=0),
            self._transition(3, "blind"),
        ]
        _, mask, _, metrics = self._run(episode, [0])
        self.assertTrue(mask[0])
        self.assertEqual(metrics["q_win_event_singleton_candidates_skipped"], 1.0)
        self.assertEqual(metrics["q_win_event_candidate_states"], 1.0)
        self.assertEqual(metrics["q_win_event_cut"], 1.0)

    def test_overlapping_batch_rows_reuse_candidate_and_endpoint_states(
        self,
    ) -> None:
        episode = [
            self._transition(0, "shop", action_index=0),
            self._transition(1, "shop", action_index=1),
            self._transition(2, "pre_blind", action_index=1),
            self._transition(3, "blind"),
        ]
        targets, mask, missing, metrics = self._run(
            episode, [0, 0]
        )
        self.assertEqual(missing, 0)
        self.assertEqual(mask, (True, True))
        self.assertAlmostEqual(targets[0], targets[1], places=6)
        self.assertEqual(metrics["q_win_event_candidate_scanned"], 4.0)
        self.assertEqual(metrics["q_win_event_candidate_states"], 2.0)
        self.assertEqual(metrics["q_win_event_endpoint_states"], 1.0)

    def test_cut_off_disables_correction(self) -> None:
        episode = [
            self._transition(0, "shop", action_index=0),
            self._transition(1, "shop", action_index=0),
            self._transition(2, "pre_blind", action_index=0),
            self._transition(3, "blind"),
        ]
        _, mask, _, metrics = self._run(
            episode, [0], cut_nongreedy="off"
        )
        self.assertTrue(mask[0])
        self.assertEqual(metrics["q_win_event_cut"], 0.0)

    def test_real_transformer_event_bootstrap_is_finite(self) -> None:
        torch.manual_seed(4)
        config = EntityTransformerConfig(
            d_model=32,
            nhead=2,
            layers=1,
            ff=64,
            dropout=0.0,
            category_sizes=self.vocab.category_sizes,
        )
        online = EntityTransformer(config).eval()
        target = EntityTransformer(config).eval()
        target.load_state_dict(online.state_dict())
        episode = [
            self._transition(0, "shop", action_index=0),
            self._transition(1, "pre_blind"),
            self._transition(2, "blind"),
        ]
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        replay.add(1, episode)
        targets, mask, missing, metrics = compute_win_event_targets(
            online,
            target,
            [episode[0]],
            replay,
            event_count=1,
            max_steps=64,
            event_kind="boundary",
            cut_nongreedy="off",
            device=torch.device("cpu"),
        )
        self.assertEqual(missing, 0)
        self.assertTrue(mask[0])
        self.assertTrue(math.isfinite(targets[0]))
        self.assertEqual(metrics["q_win_event_boundary"], 1.0)

    def test_missing_episode_masks(self) -> None:
        episode = [self._transition(0, "blind")]
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        targets, mask, missing, metrics = compute_win_event_targets(
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            [episode[0]],
            replay,
            device=torch.device("cpu"),
        )
        self.assertEqual(mask, (False,))
        self.assertEqual(targets, (0.0,))
        self.assertEqual(missing, 1)
        self.assertEqual(metrics["q_win_event_missing_episode"], 1.0)


class QWinEpisodeDiagnosticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _transition(
        self,
        *,
        stage: str,
        done: bool = False,
        truncated: bool = False,
        win: bool | None = None,
        win_mask: bool = True,
        mask: tuple[bool, ...] = (True, True),
    ) -> Transition:
        if done:
            return Transition(
                observation=self.tokens,
                action_features=tuple(
                    self.row for _ in range(len(mask))
                ),
                action_mask=mask,
                action_index=0,
                reward=0.0,
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                done=True,
                truncated=truncated,
                stage=stage,
                win_target=None if truncated else win,
                win_mask=not truncated,
                final_ante=None if truncated else (3 if win_mask else None),
            )
        return Transition(
            observation=self.tokens,
            action_features=tuple(
                self.row for _ in range(len(mask))
            ),
            action_mask=mask,
            action_index=0,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            stage=stage,
            win_target=win,
            win_mask=win_mask,
        )

    def test_initial_terminal_shop_and_disagreement_metrics(self) -> None:
        transitions = [
            self._transition(
                stage="pre_blind", win=True, mask=(True, True)
            ),
            self._transition(stage="shop", win=True, mask=(True, True)),
            self._transition(
                stage="blind", done=True, win=True, mask=(True, True)
            ),
        ]
        online = _StaticQModel([0.0, 10.0])
        target = _StaticQModel([10.0, 0.0])
        metrics = q_win_episode_diagnostics(
            online,  # type: ignore[arg-type]
            target,  # type: ignore[arg-type]
            transitions,
            device=torch.device("cpu"),
        )
        self.assertAlmostEqual(metrics["q_win_initial_state_mean"], 0.99995, places=4)
        self.assertEqual(metrics["q_win_initial_state_actual"], 1.0)
        self.assertAlmostEqual(metrics["q_win_initial_state_abs_error"], 0.00005, places=4)
        self.assertAlmostEqual(metrics["q_win_terminal_win_prob"], 0.5)
        self.assertAlmostEqual(metrics["q_win_shop_prob_spread"], 0.49995, places=4)
        self.assertAlmostEqual(metrics["q_win_shop_best_minus_second"], 0.49995, places=4)
        self.assertEqual(metrics["q_win_shop_states"], 1.0)
        self.assertAlmostEqual(
            metrics["q_win_online_target_disagreement"], 1.0
        )
        self.assertAlmostEqual(
            metrics["q_win_online_target_prob_mae"], 0.49995, places=4
        )
        self.assertEqual(metrics["q_win_online_target_states"], 3.0)

    def test_terminal_loss_and_truncation_are_distinguished(self) -> None:
        loss = self._transition(
            stage="blind", done=True, win=False, mask=(True, True)
        )
        metrics = q_win_episode_diagnostics(
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            [self._transition(stage="pre_blind", win=False), loss],
            device=torch.device("cpu"),
        )
        self.assertAlmostEqual(metrics["q_win_terminal_loss_prob"], 0.5)
        self.assertNotIn("q_win_terminal_win_prob", metrics)

        truncated = [
            self._transition(
                stage="shop", win=None, win_mask=False
            ),
            self._transition(
                stage="blind",
                done=True,
                truncated=True,
                win=None,
                win_mask=False,
            ),
        ]
        metrics = q_win_episode_diagnostics(
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            truncated,
            device=torch.device("cpu"),
        )
        self.assertNotIn("q_win_initial_state_mean", metrics)
        self.assertNotIn("q_win_terminal_win_prob", metrics)
        self.assertNotIn("q_win_terminal_loss_prob", metrics)

    def test_single_action_shop_is_excluded(self) -> None:
        shop = self._transition(
            stage="shop", win=True, mask=(True, False)
        )
        metrics = q_win_episode_diagnostics(
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            _StaticQModel([0.0, 10.0]),  # type: ignore[arg-type]
            [shop],
            device=torch.device("cpu"),
        )
        self.assertNotIn("q_win_shop_prob_spread", metrics)




# --- weighted survival scoring and selection --------------------------------


def _logit(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


def _manual_weighted_score(
    probabilities: Sequence[float],
    *,
    cleared: int,
    weights: Sequence[float],
) -> float:
    """Independent reference implementation of the masked weighted score."""

    active = [
        0.0 if index + 1 <= cleared else float(weight)
        for index, weight in enumerate(weights)
    ]
    total = sum(active)
    normalized = [weight / total for weight in active]
    return sum(
        float(probability) * weight
        for probability, weight in zip(probabilities, normalized)
    )


_SURVIVAL_ACTION_A = (
    0.5,
    0.5,
    0.5,
    0.5,
    0.9,
    0.5,
    0.5,
    0.1,
)
_SURVIVAL_ACTION_B = (
    0.5,
    0.5,
    0.5,
    0.5,
    0.1,
    0.5,
    0.5,
    0.9,
)
_SURVIVAL_LOGITS_A = tuple(_logit(value) for value in _SURVIVAL_ACTION_A)
_SURVIVAL_LOGITS_B = tuple(_logit(value) for value in _SURVIVAL_ACTION_B)


class _FixedSurvivalHead(torch.nn.Module):
    """Real-model head replacement handing back fixed per-action logits."""

    def __init__(self, rows: Sequence[Sequence[float]]) -> None:
        super().__init__()
        self.register_buffer(
            "fixed", torch.tensor([rows], dtype=torch.float32)
        )

    def forward(self, action_output: Tensor) -> Tensor:
        return self.fixed.to(action_output.device).expand(
            action_output.shape[0], -1, -1
        )


class SurvivalScoringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _model(self, *, survival: bool = True) -> EntityTransformer:
        config = EntityTransformerConfig(
            d_model=32,
            nhead=2,
            layers=1,
            ff=64,
            dropout=0.0,
            category_sizes=self.vocab.category_sizes,
            q_survival_mode="survival_v1" if survival else "none",
        )
        torch.manual_seed(0)
        return EntityTransformer(config).eval()

    def test_weighted_scores_match_manual_sigmoid_sums(self) -> None:
        model = self._model()
        model.q_survival_head = _FixedSurvivalHead(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        values = q_survival_values(
            model,
            self.tokens,
            (self.row, self.row),
            cleared=0,
            policy_weights=DEFAULT_POLICY_WEIGHTS,
            device=torch.device("cpu"),
        )
        self.assertEqual(len(values), 2)
        for value, probabilities in zip(
            values, (_SURVIVAL_ACTION_A, _SURVIVAL_ACTION_B)
        ):
            expected = _manual_weighted_score(
                probabilities,
                cleared=0,
                weights=DEFAULT_POLICY_WEIGHTS,
            )
            self.assertAlmostEqual(value, expected, places=6)
        self.assertGreater(values[0], values[1])

    def test_cleared_horizons_change_the_ranking(self) -> None:
        model = self._model()
        model.q_survival_head = _FixedSurvivalHead(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        early = q_survival_values(
            model,
            self.tokens,
            (self.row, self.row),
            cleared=0,
            policy_weights=DEFAULT_POLICY_WEIGHTS,
            device=torch.device("cpu"),
        )
        # Ante 5 is the highest-weight intermediate horizon, so A dominates.
        self.assertGreater(early[0], early[1])

        late = q_survival_values(
            model,
            self.tokens,
            (self.row, self.row),
            cleared=5,
            policy_weights=DEFAULT_POLICY_WEIGHTS,
            device=torch.device("cpu"),
        )
        # Once A1..A5 are cleared only A6..A8 remain, so B dominates.
        self.assertGreater(late[1], late[0])
        expected = _manual_weighted_score(
            _SURVIVAL_ACTION_B,
            cleared=5,
            weights=DEFAULT_POLICY_WEIGHTS,
        )
        self.assertAlmostEqual(late[1], expected, places=6)

    def test_a8_only_weights_prefer_the_late_build(self) -> None:
        model = self._model()
        model.q_survival_head = _FixedSurvivalHead(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        values = q_survival_values(
            model,
            self.tokens,
            (self.row, self.row),
            cleared=0,
            policy_weights=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            device=torch.device("cpu"),
        )
        self.assertGreater(values[1], values[0])

    def test_legacy_model_without_the_head_is_rejected(self) -> None:
        model = self._model(survival=False)
        with self.assertRaisesRegex(OnlineQError, "q_survival_logits"):
            q_survival_values(
                model,
                self.tokens,
                (self.row,),
                cleared=0,
                policy_weights=DEFAULT_POLICY_WEIGHTS,
                device=torch.device("cpu"),
            )

    def test_wrong_shape_and_non_finite_scores_are_rejected(self) -> None:
        model = self._model()
        model.q_survival_head = _FixedSurvivalHead(
            [_SURVIVAL_LOGITS_A[:4]]
        )
        with self.assertRaisesRegex(OnlineQError, "unexpected shape"):
            q_survival_values(
                model,
                self.tokens,
                (self.row,),
                cleared=0,
                policy_weights=DEFAULT_POLICY_WEIGHTS,
                device=torch.device("cpu"),
            )

        model = self._model()
        nan_logits = list(_SURVIVAL_LOGITS_A)
        nan_logits[0] = float("nan")
        model.q_survival_head = _FixedSurvivalHead([nan_logits])
        with self.assertRaisesRegex(OnlineQError, "non-finite"):
            q_survival_values(
                model,
                self.tokens,
                (self.row,),
                cleared=0,
                policy_weights=DEFAULT_POLICY_WEIGHTS,
                device=torch.device("cpu"),
            )


class _StaticSurvivalModel:
    """Minimal model stub returning fixed per-action survival logits."""

    def __init__(
        self,
        survival_logits: Sequence[Sequence[float]],
        *,
        win_logits: Sequence[float] | None = None,
        return_values: Sequence[float] | None = None,
    ) -> None:
        self.training = True
        self.survival_logits = survival_logits
        self.win_logits = win_logits or [0.0] * len(survival_logits)
        self.return_values = return_values or [0.0] * len(survival_logits)
        self.q_survival_head = object()
        self.config = SimpleNamespace(action_link_mode="none")
        self.action_masks: list[list[list[bool]]] = []

    def eval(self) -> "_StaticSurvivalModel":
        self.training = False
        return self

    def train(self, mode: bool = True) -> "_StaticSurvivalModel":
        self.training = mode
        return self

    def __call__(self, **kwargs):
        mask = kwargs["action_mask"].detach().cpu().tolist()
        self.action_masks.append(mask)
        count = int(kwargs["action_features"].shape[1])
        batch_size = int(kwargs["action_features"].shape[0])
        rows = self.survival_logits[:count]
        logits = torch.tensor(
            [rows for _ in range(batch_size)], dtype=torch.float32
        )
        win = torch.tensor(
            [list(self.win_logits[:count]) for _ in range(batch_size)],
            dtype=torch.float32,
        )
        returns = torch.tensor(
            [list(self.return_values[:count]) for _ in range(batch_size)],
            dtype=torch.float32,
        )
        return SimpleNamespace(
            q_survival_logits=logits,
            q_win_logits=win,
            q_return=returns,
        )


class _NoDrawRandom(random.Random):
    def random(self) -> float:
        raise AssertionError("singleton selection must not draw from rng")


class SurvivalSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.legal = [
            {"index": 0, "key": "cash_out", "action": "CashOut"},
            {"index": 1, "key": "leave_shop", "action": "LeaveShop"},
        ]
        cls.rows = tuple(
            encode_action(entry) for entry in cls.legal
        )

    def _decision(self, **overrides) -> dict:
        decision = {
            "step": 0,
            "stage": "shop",
            "ante": 1,
            "observation": dict(self.observation, stage="shop", ante=1),
            "legal_actions": [dict(entry) for entry in self.legal],
            "legal_mask": [1, 1],
        }
        decision.update(overrides)
        return decision

    def _selector(
        self,
        model: _StaticSurvivalModel,
        *,
        epsilon: float = 0.0,
        rng: random.Random | None = None,
        policy_weights: Sequence[float] = DEFAULT_POLICY_WEIGHTS,
        legal: Sequence[dict] | None = None,
    ):
        return make_select_action(
            model=model,  # type: ignore[arg-type]
            device=torch.device("cpu"),
            epsilon=epsilon,
            rng=rng if rng is not None else random.Random(0),
            counts=ActionCounts(),
            shop_explore=0.0,
            blind_explore=0.0,
            count_bonus=0.0,
            q_head="survival",
            policy_weights=policy_weights,
        )

    def test_default_weights_prefer_the_intermediate_build(self) -> None:
        model = _StaticSurvivalModel(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        chosen = self._selector(model)(
            self._decision(), self.tokens, self.rows, (0, 1)
        )
        self.assertEqual(chosen, 0)
        self.assertEqual(model.action_masks[-1], [[True, True]])

    def test_a8_only_weights_prefer_the_late_build(self) -> None:
        model = _StaticSurvivalModel(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        chosen = self._selector(
            model,
            policy_weights=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        )(self._decision(), self.tokens, self.rows, (0, 1))
        self.assertEqual(chosen, 1)

    def test_collection_hint_excludes_cleared_horizons(self) -> None:
        model = _StaticSurvivalModel(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        chosen = self._selector(model)(
            self._decision(cleared_through=5),
            self.tokens,
            self.rows,
            (0, 1),
        )
        self.assertEqual(chosen, 1)

        model = _StaticSurvivalModel(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        chosen = self._selector(model)(
            self._decision(ante=6, observation=dict(
                self.observation, stage="shop", ante=6
            )),
            self.tokens,
            self.rows,
            (0, 1),
        )
        self.assertEqual(
            chosen,
            1,
            "direct callers derive cleared horizons from the displayed ante",
        )

    def test_invalid_cleared_hint_falls_back_to_the_observation(self) -> None:
        model = _StaticSurvivalModel(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        for invalid in (True, 9, -1, "5", 2.0):
            with self.subTest(cleared_through=invalid):
                chosen = self._selector(model)(
                    self._decision(cleared_through=invalid),
                    self.tokens,
                    self.rows,
                    (0, 1),
                )
                self.assertEqual(chosen, 0)

    def test_singleton_keeps_the_only_legal_action(self) -> None:
        model = _StaticSurvivalModel([_SURVIVAL_LOGITS_B])
        chosen = self._selector(
            model,
            epsilon=1.0,
            rng=_NoDrawRandom(),
            legal=self.legal[:1],
        )(
            self._decision(legal_actions=[dict(self.legal[0])]),
            self.tokens,
            self.rows[:1],
            (0,),
        )
        self.assertEqual(chosen, 0)

    def test_epsilon_exploration_matches_the_legacy_draw(self) -> None:
        model = _StaticSurvivalModel(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        probe = random.Random(0)
        probe.random()
        expected = probe.choice((0, 1))
        chosen = self._selector(
            model, epsilon=1.0, rng=random.Random(0)
        )(self._decision(), self.tokens, self.rows, (0, 1))
        self.assertEqual(chosen, expected)

    def test_survival_head_requires_a_real_head(self) -> None:
        model = _StaticSurvivalModel(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B]
        )
        model.q_survival_head = None  # type: ignore[assignment]
        with self.assertRaisesRegex(OnlineQError, "q_survival_logits"):
            self._selector(model)(
                self._decision(), self.tokens, self.rows, (0, 1)
            )

    def test_bad_q_head_message_lists_every_mode(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "'return', 'win' or 'survival'"
        ):
            make_select_action(
                model=_StaticSurvivalModel([]),  # type: ignore[arg-type]
                device=torch.device("cpu"),
                epsilon=0.0,
                rng=random.Random(0),
                counts=ActionCounts(),
                shop_explore=0.0,
                blind_explore=0.0,
                count_bonus=0.0,
                q_head="depth",
            )


class EvaluateSurvivalSelectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)

    def test_survival_head_is_the_primary_eval_choice(self) -> None:
        legal = [
            {"index": 0, "key": "cash_out", "action": "CashOut"},
            {"index": 1, "key": "leave_shop", "action": "LeaveShop"},
        ]
        rows = tuple(encode_action(entry) for entry in legal)
        decision = {
            "step": 0,
            "stage": "shop",
            "ante": 1,
            "observation": dict(self.observation, stage="shop", ante=1),
            "legal_actions": legal,
            "legal_mask": [1, 1],
        }
        # q_return and q_win both prefer action 1; survival prefers action 0.
        model = _StaticSurvivalModel(
            [_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B],
            win_logits=[-10.0, 10.0],
            return_values=[-10.0, 10.0],
        )
        chosen: list[int] = []

        def fake_collect(**kwargs):
            select = kwargs["select_builder"](7, random.Random(0))
            chosen.append(select(decision, self.tokens, rows, (0, 1)))
            return []

        with mock.patch(
            "jimbo_rl.online_q.collect_batch", side_effect=fake_collect
        ):
            evaluation = evaluate_policy(
                model=model,  # type: ignore[arg-type]
                vocab=self.vocab,
                device=torch.device("cpu"),
                env_bin=Path("unused-env"),
                config=Path("unused-config"),
                seeds=[7],
                ante_cap=8,
                max_steps=None,
                deck="Red",
                stake="White",
                workers=1,
                episode_timeout=None,
                completed_episodes=0,
                trigger="test",
                q_head="survival",
            )

        self.assertEqual(chosen, [0])
        self.assertEqual(evaluation["q_head"], "survival")
        self.assertEqual(
            evaluation["eval_action_counts"], {"shop/cash_out": 1}
        )
        self.assertEqual(evaluation["q_return_win_checks"], 1)
        self.assertEqual(evaluation["q_return_win_agreement"], 1.0)


class CollectionClearedThroughTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)

    def test_select_action_receives_the_computed_cleared_horizon(self) -> None:
        script_body = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


emit({"type": "start", "seed": 7, "ante_cap": 8, "policy": "external",
      "fixture": None, "deck": "Red", "stake": "White"})
emit({
    "type": "decision",
    "step": 0,
    "stage": "shop",
    "ante": 3,
    "observation": {"stage": "shop", "ante": 3},
    "legal_actions": [
        {"index": 0, "key": "cash_out", "action": "CashOut"},
        {"index": 1, "key": "leave_shop", "action": "LeaveShop"},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
line = sys.stdin.readline()
if not line:
    sys.exit(2)
emit({"type": "done", "win": False, "final_ante": 3,
      "end_reason": "lose", "steps": 1})
'''
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = root / "fake_env.py"
            script.write_text(
                f"#!{sys.executable}\n{script_body}", encoding="utf-8"
            )
            script.chmod(0o755)
            config = root / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")
            seen: list[Mapping[str, Any]] = []

            def select_action(
                decision: Mapping[str, Any],
                tokens,
                rows,
                positions,
            ) -> int:
                seen.append(decision)
                return 0

            episode = collect_episode(
                vocab=self.vocab,
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=8,
                max_steps=1,
                deck="Red",
                stake="White",
                reward_config=RewardConfig(),
                select_action=select_action,
            )

        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["cleared_through"], 2)
        self.assertIsInstance(seen[0], dict)
        self.assertEqual(
            episode.transitions[0].cleared_through_before, 2
        )
        # The shallow copy keeps every other field identical to the env row.
        self.assertEqual(seen[0]["stage"], "shop")
        self.assertEqual(seen[0]["ante"], 3)


class SurvivalTrainCliTest(unittest.TestCase):
    def test_flag_default_parses_to_the_default_policy_weights(self) -> None:
        args = build_arg_parser().parse_args([])
        self.assertIsNone(args.survival_policy_weights)
        self.assertEqual(
            parse_survival_weights(
                DEFAULT_POLICY_WEIGHTS,
                name="--survival-policy-weights",
            ),
            DEFAULT_POLICY_WEIGHTS,
        )
        self.assertIn(
            "action-selection", build_arg_parser().format_help()
        )
        self.assertIn(
            "not training loss weights", build_arg_parser().format_help()
        )

    def test_invalid_weights_raise_before_the_checkpoint_loads(self) -> None:
        args = build_arg_parser().parse_args(
            [
                "--checkpoint",
                "missing.pt",
                "--survival-policy-weights",
                "1,2",
            ]
        )
        with self.assertRaisesRegex(
            OnlineQError, "survival-policy-weights"
        ):
            train(args)


class SurvivalTargetTest(unittest.TestCase):
    """Worked-example regression tests for multi-horizon event targets."""

    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _transition(
        self,
        position: int,
        stage: str,
        *,
        cleared_before: int = 4,
        cleared_after: int | None = None,
        action_index: int = 0,
        mask: tuple[bool, ...] = (True, True),
        done: bool = False,
        truncated: bool = False,
        win: bool | None = None,
        final_ante: int | None = None,
        episode_id: int = 1,
        outcome_kind: str = "none",
    ) -> Transition:
        after = cleared_before if cleared_after is None else cleared_after
        if done:
            return Transition(
                observation=self.tokens,
                action_features=(self.row, self.row),
                action_mask=mask,
                action_index=action_index,
                reward=0.0,
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                done=True,
                truncated=truncated,
                win_target=None if truncated else win,
                win_mask=not truncated,
                stage=stage,
                final_ante=None if truncated else final_ante,
                cleared_through_before=cleared_before,
                cleared_through_after=after,
                outcome_kind=outcome_kind,
                episode_id=episode_id,
                episode_position=position,
            )
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=mask,
            action_index=action_index,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            win_target=None,
            win_mask=True,
            stage=stage,
            cleared_through_before=cleared_before,
            cleared_through_after=after,
            outcome_kind=outcome_kind,
            episode_id=episode_id,
            episode_position=position,
        )

    def _assert_valid(self, result) -> None:
        targets, mask, _missing, _metrics = result
        self.assertEqual(len(targets), len(mask))
        for target_row, mask_row in zip(targets, mask):
            self.assertEqual(len(target_row), 8)
            self.assertEqual(len(mask_row), 8)
            for target, valid in zip(target_row, mask_row):
                self.assertIsInstance(valid, bool)
                self.assertTrue(math.isfinite(target))
                self.assertGreaterEqual(target, 0.0)
                self.assertLessEqual(target, 1.0)
                if not valid:
                    self.assertEqual(target, 0.0)

    def _run(
        self,
        episode: list[Transition],
        positions: list[int] | None = None,
        *,
        online: Sequence[Sequence[float]] | None = None,
        target: Sequence[Sequence[float]] | None = None,
        weights: Sequence[float] = DEFAULT_POLICY_WEIGHTS,
        ante_cap: int = 8,
        event_count: int = 1,
        max_steps: int = 64,
        event_kind: str = "boundary",
        cut_nongreedy: str = "watkins",
        cut_tolerance: float = 1e-6,
        replay_episode_id: int = 1,
        replay: EpisodeReplay | None = None,
    ):
        if replay is None:
            replay = EpisodeReplay(max_episodes=10, max_transitions=100)
            replay.add(replay_episode_id, episode)
        online_rows = online or (_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B)
        target_rows = target or online_rows
        result = compute_survival_targets(
            _StaticSurvivalModel(online_rows),  # type: ignore[arg-type]
            _StaticSurvivalModel(target_rows),  # type: ignore[arg-type]
            [episode[position] for position in (positions or [0])],
            replay,
            policy_weights=weights,
            ante_cap=ante_cap,
            event_count=event_count,
            max_steps=max_steps,
            event_kind=event_kind,
            cut_nongreedy=cut_nongreedy,
            cut_tolerance=cut_tolerance,
            device=torch.device("cpu"),
        )
        self._assert_valid(result)
        return result

    def test_clear_a5_then_boundary_successor(self) -> None:
        episode = [
            self._transition(0, "shop", cleared_after=5),
            self._transition(1, "pre_blind", cleared_before=5),
            self._transition(2, "blind", cleared_before=5),
            self._transition(3, "blind", cleared_before=5),
        ]
        targets, mask, missing, metrics = self._run(episode, [0])
        self.assertEqual(missing, 0)
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)
        self.assertEqual(targets[0][:5], (0.0, 0.0, 0.0, 0.0, 1.0))
        # The endpoint policy prefers action B once A5 is cleared.
        self.assertAlmostEqual(targets[0][5], 0.5, places=6)
        self.assertAlmostEqual(targets[0][6], 0.5, places=6)
        self.assertAlmostEqual(targets[0][7], 0.9, places=6)
        self.assertEqual(metrics["q_survival_boundary"], 1.0)
        self.assertEqual(metrics["q_survival_bootstrap"], 1.0)
        self.assertEqual(metrics["q_survival_success_count_ante_5"], 1.0)
        self.assertEqual(metrics["q_survival_already_cleared_count_ante_4"], 1.0)
        self.assertEqual(metrics["q_survival_valid_count_ante_8"], 1.0)

    def test_genuine_loss_sets_all_active_horizons_to_zero(self) -> None:
        episode = [
            self._transition(
                0,
                "blind",
                done=True,
                win=False,
                final_ante=5,
                outcome_kind="loss",
            )
        ]
        targets, mask, _, metrics = self._run(episode, [0])
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)
        self.assertEqual(targets[0], (0.0,) * 8)
        self.assertEqual(metrics["q_survival_terminal_loss"], 1.0)
        for horizon in (5, 6, 7, 8):
            self.assertEqual(
                metrics[f"q_survival_loss_count_ante_{horizon}"], 1.0
            )

    def test_clear_then_loss_at_a6_keeps_the_absorbing_success(self) -> None:
        episode = [
            self._transition(0, "blind", cleared_after=5),
            self._transition(
                1,
                "blind",
                cleared_before=5,
                done=True,
                win=False,
                final_ante=6,
                outcome_kind="loss",
            ),
        ]
        targets, mask, _, _ = self._run(episode, [0])
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)
        self.assertEqual(targets[0][:5], (0.0, 0.0, 0.0, 0.0, 1.0))
        self.assertEqual(targets[0][5:], (0.0, 0.0, 0.0))

    def test_clear_then_truncation_keeps_only_verified_success(self) -> None:
        episode = [
            self._transition(0, "blind", cleared_after=5),
            self._transition(
                1,
                "blind",
                cleared_before=5,
                done=True,
                truncated=True,
                outcome_kind="truncated",
            ),
        ]
        targets, mask, _, metrics = self._run(episode, [0])
        self.assertEqual(mask[0], (False,) * 4 + (True,) + (False,) * 3)
        self.assertEqual(targets[0][4], 1.0)
        self.assertEqual(metrics["q_survival_truncated"], 1.0)

    def test_short_cap_win_censors_horizons_above_the_cap(self) -> None:
        episode = [
            self._transition(
                0,
                "blind",
                done=True,
                win=True,
                final_ante=5,
                cleared_after=5,
                outcome_kind="win",
            )
        ]
        targets, mask, _, metrics = self._run(episode, [0], ante_cap=5)
        self.assertEqual(mask[0], (False,) * 4 + (True,) + (False,) * 3)
        self.assertEqual(targets[0][4], 1.0)
        self.assertEqual(metrics["q_survival_success_count_ante_5"], 1.0)
        for horizon in (6, 7, 8):
            self.assertEqual(
                metrics[f"q_survival_censored_count_ante_{horizon}"], 1.0
            )

    def test_watkins_cut_before_the_a5_clear_uses_only_soft_targets(self) -> None:
        episode = [
            self._transition(0, "shop", action_index=0),
            self._transition(
                1, "pre_blind", action_index=1, cleared_after=5
            ),
            self._transition(2, "blind", cleared_before=5),
        ]
        targets, mask, _, metrics = self._run(episode, [0])
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)
        self.assertEqual(metrics["q_survival_cut"], 1.0)
        self.assertEqual(metrics["q_survival_bootstrap"], 1.0)
        self.assertEqual(metrics["q_survival_endpoint_reused_online"], 1.0)
        self.assertNotIn(1.0, targets[0][4:])
        for horizon in (5, 6, 7, 8):
            self.assertEqual(
                metrics[f"q_survival_bootstrap_count_ante_{horizon}"], 1.0
            )

    def test_watkins_cut_after_the_a5_clear_keeps_success(self) -> None:
        episode = [
            self._transition(0, "shop", cleared_after=5, action_index=1),
            self._transition(1, "pre_blind", cleared_before=5, action_index=0),
            self._transition(2, "blind", cleared_before=5),
        ]
        targets, mask, _, metrics = self._run(episode, [0])
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)
        self.assertEqual(targets[0][4], 1.0)
        self.assertAlmostEqual(targets[0][5], 0.5, places=6)
        self.assertAlmostEqual(targets[0][6], 0.5, places=6)
        self.assertAlmostEqual(targets[0][7], 0.9, places=6)
        self.assertEqual(metrics["q_survival_cut"], 1.0)
        self.assertEqual(metrics["q_survival_success_count_ante_5"], 1.0)
        self.assertEqual(metrics["q_survival_bootstrap_count_ante_6"], 1.0)

    def test_max_step_bound_after_a5_clear_has_no_endpoint(self) -> None:
        episode = [
            self._transition(0, "shop", cleared_after=5),
            self._transition(1, "shop", cleared_before=5),
            self._transition(2, "shop", cleared_before=5),
            self._transition(3, "shop", cleared_before=5),
        ]
        targets, mask, _, metrics = self._run(episode, [0], max_steps=2)
        self.assertEqual(mask[0], (False,) * 4 + (True,) + (False,) * 3)
        self.assertEqual(targets[0][4], 1.0)
        self.assertEqual(metrics["q_survival_cap"], 1.0)
        self.assertEqual(metrics["q_survival_boundary"], 0.0)
        self.assertEqual(metrics["q_survival_bootstrap"], 0.0)

    def test_entry_boundary_without_a_clear_bootstraps_everything(self) -> None:
        episode = [
            self._transition(0, "shop"),
            self._transition(1, "pre_blind", action_index=0),
            self._transition(2, "blind"),
        ]
        targets, mask, _, metrics = self._run(episode, [0])
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)
        self.assertEqual(metrics["q_survival_boundary"], 1.0)
        self.assertEqual(metrics["q_survival_bootstrap"], 1.0)
        self.assertEqual(metrics["q_survival_success_count_ante_5"], 0.0)
        for horizon, expected in zip(
            (5, 6, 7, 8), (0.9, 0.5, 0.5, 0.1)
        ):
            self.assertAlmostEqual(
                targets[0][horizon - 1], expected, places=6
            )

    def test_start_at_a8_loss_and_win_mask_prior_horizons(self) -> None:
        loss = [
            self._transition(
                0,
                "blind",
                cleared_before=7,
                done=True,
                win=False,
                final_ante=8,
                outcome_kind="loss",
            )
        ]
        targets, mask, _, _ = self._run(loss, [0])
        self.assertEqual(mask[0], (False,) * 7 + (True,))
        self.assertEqual(targets[0][7], 0.0)
        win = [
            self._transition(
                0,
                "blind",
                cleared_before=7,
                cleared_after=8,
                done=True,
                win=True,
                final_ante=8,
                outcome_kind="win",
            )
        ]
        targets, mask, _, _ = self._run(win, [0])
        self.assertEqual(mask[0], (False,) * 7 + (True,))
        self.assertEqual(targets[0][7], 1.0)

    def test_shop_after_a5_cleared_masks_a5_and_trains_later_horizons(
        self,
    ) -> None:
        episode = [
            self._transition(0, "shop", cleared_before=5, cleared_after=5),
            self._transition(1, "pre_blind", cleared_before=5),
            self._transition(2, "blind", cleared_before=5),
        ]
        targets, mask, _, metrics = self._run(episode, [0])
        self.assertEqual(mask[0], (False,) * 5 + (True,) * 3)
        self.assertAlmostEqual(targets[0][5], 0.5, places=6)
        self.assertAlmostEqual(targets[0][7], 0.9, places=6)
        self.assertEqual(metrics["q_survival_already_cleared_count_ante_5"], 1.0)

    def test_shared_endpoint_uses_one_combined_policy_action(self) -> None:
        episode = [
            self._transition(0, "shop", action_index=1),
            self._transition(1, "pre_blind", action_index=1),
            self._transition(2, "blind"),
        ]
        weights = (0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.75)
        target_a = tuple(
            _logit(value)
            for value in (0.5, 0.5, 0.5, 0.5, 0.9, 0.8, 0.7, 0.9)
        )
        target_b = tuple(
            _logit(value)
            for value in (0.5, 0.5, 0.5, 0.5, 0.55, 0.45, 0.4, 0.35)
        )
        targets, mask, _, metrics = self._run(
            episode,
            [0],
            weights=weights,
            target=(target_a, target_b),
        )
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)
        # Online action Y (horizon mix .25/.75) wins the shared argmax, so the
        # whole vector is gathered from Y rather than per-horizon maxima.
        self.assertAlmostEqual(targets[0][4], 0.55, places=6)
        self.assertAlmostEqual(targets[0][5], 0.45, places=6)
        self.assertAlmostEqual(targets[0][6], 0.4, places=6)
        self.assertAlmostEqual(targets[0][7], 0.35, places=6)
        self.assertNotAlmostEqual(targets[0][4], 0.9, places=6)
        self.assertNotAlmostEqual(targets[0][7], 0.9, places=6)
        self.assertEqual(metrics["q_survival_cut"], 0.0)

    def test_shared_policy_cut_uses_the_same_combined_argmax(self) -> None:
        episode = [
            self._transition(0, "shop", action_index=1),
            self._transition(1, "pre_blind", action_index=0),
            self._transition(2, "blind"),
        ]
        weights = (0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.75)
        target_a = tuple(
            _logit(value)
            for value in (0.5, 0.5, 0.5, 0.5, 0.9, 0.8, 0.7, 0.9)
        )
        target_b = tuple(
            _logit(value)
            for value in (0.5, 0.5, 0.5, 0.5, 0.55, 0.45, 0.4, 0.35)
        )
        targets, _, _, metrics = self._run(
            episode,
            [0],
            weights=weights,
            target=(target_a, target_b),
        )
        self.assertEqual(metrics["q_survival_cut"], 1.0)
        self.assertAlmostEqual(targets[0][4], 0.55, places=6)
        self.assertAlmostEqual(targets[0][7], 0.35, places=6)

    def test_missing_episode_masks_every_horizon(self) -> None:
        transition = self._transition(
            0, "blind", episode_id=99, cleared_before=4
        )
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        targets, mask, missing, metrics = compute_survival_targets(
            _StaticSurvivalModel(
                (_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B)
            ),  # type: ignore[arg-type]
            _StaticSurvivalModel(
                (_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B)
            ),  # type: ignore[arg-type]
            [transition],
            replay,
            policy_weights=DEFAULT_POLICY_WEIGHTS,
            ante_cap=8,
            device=torch.device("cpu"),
        )
        self.assertEqual(missing, 1)
        self.assertEqual(targets, ((0.0,) * 8,))
        self.assertEqual(mask, ((False,) * 8,))
        self.assertEqual(metrics["q_survival_missing_episode"], 1.0)
        self.assertEqual(metrics["q_survival_valid_fraction"], 0.0)

    def test_terminal_takes_precedence_over_a_boundary(self) -> None:
        episode = [
            self._transition(0, "shop"),
            self._transition(
                1,
                "blind",
                done=True,
                win=True,
                final_ante=8,
                cleared_after=8,
                outcome_kind="win",
            ),
        ]
        targets, mask, _, metrics = self._run(episode, [0])
        self.assertEqual(metrics["q_survival_terminal_win"], 1.0)
        self.assertEqual(metrics["q_survival_boundary"], 0.0)
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)
        self.assertEqual(targets[0][4:], (1.0, 1.0, 1.0, 1.0))

    def test_boundary_on_the_exact_max_step_is_valid(self) -> None:
        episode = [
            self._transition(0, "shop"),
            self._transition(1, "pre_blind"),
            self._transition(2, "blind"),
        ]
        _, mask, _, metrics = self._run(episode, [0], max_steps=2)
        self.assertEqual(metrics["q_survival_boundary"], 1.0)
        self.assertEqual(metrics["q_survival_bootstrap"], 1.0)
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)

    def test_singleton_candidates_skip_watkins_evaluation(self) -> None:
        episode = [
            self._transition(0, "shop"),
            self._transition(1, "pre_blind", mask=(True, False)),
            self._transition(2, "blind"),
        ]
        _, mask, _, metrics = self._run(episode, [0])
        self.assertTrue(all(mask[0][4:]))
        self.assertEqual(
            metrics["q_survival_singleton_candidates_skipped"], 1.0
        )
        self.assertEqual(metrics["q_survival_candidate_states"], 0.0)
        self.assertEqual(metrics["q_survival_candidate_scanned"], 1.0)
        self.assertEqual(metrics["q_survival_cut"], 0.0)
        self.assertEqual(metrics["q_survival_bootstrap"], 1.0)

    def test_real_survival_transformer_bootstrap_is_finite(self) -> None:
        torch.manual_seed(4)
        config = EntityTransformerConfig(
            d_model=32,
            nhead=2,
            layers=1,
            ff=64,
            dropout=0.0,
            category_sizes=self.vocab.category_sizes,
            q_survival_mode="survival_v1",
        )
        online = EntityTransformer(config).eval()
        target = EntityTransformer(config).eval()
        target.load_state_dict(online.state_dict())
        episode = [
            self._transition(0, "shop", cleared_after=5),
            self._transition(1, "pre_blind", cleared_before=5),
            self._transition(2, "blind", cleared_before=5),
        ]
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        replay.add(1, episode)
        targets, mask, missing, metrics = compute_survival_targets(
            online,
            target,
            [episode[0]],
            replay,
            policy_weights=DEFAULT_POLICY_WEIGHTS,
            ante_cap=8,
            device=torch.device("cpu"),
        )
        self.assertEqual(missing, 0)
        self.assertEqual(mask[0], (False,) * 4 + (True,) * 4)
        self.assertEqual(targets[0][4], 1.0)
        for value in targets[0][5:]:
            self.assertTrue(math.isfinite(value))
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        self.assertEqual(metrics["q_survival_boundary"], 1.0)
        self.assertEqual(metrics["q_survival_bootstrap"], 1.0)

    def test_duplicate_rows_share_candidate_and_endpoint_work(self) -> None:
        episode = [
            self._transition(0, "shop", cleared_after=5, action_index=1),
            self._transition(1, "pre_blind", cleared_before=5, action_index=0),
            self._transition(2, "blind", cleared_before=5),
        ]
        targets, mask, missing, metrics = self._run(episode, [0, 0])
        self.assertEqual(missing, 0)
        self.assertEqual(mask, ((False,) * 4 + (True,) * 4,) * 2)
        self.assertAlmostEqual(targets[0][4], targets[1][4], places=6)
        self.assertEqual(metrics["q_survival_candidate_scanned"], 2.0)
        self.assertEqual(metrics["q_survival_candidate_states"], 1.0)
        self.assertEqual(metrics["q_survival_candidate_duplicates"], 1.0)
        self.assertEqual(metrics["q_survival_endpoint_states"], 1.0)
        self.assertEqual(
            metrics["q_survival_endpoint_reused_online"], 1.0
        )
        self.assertEqual(metrics["q_survival_target_states"], 1.0)

    def test_invalid_target_head_shape_raises(self) -> None:
        episode = [
            self._transition(0, "shop", cleared_after=5),
            self._transition(1, "pre_blind", cleared_before=5),
            self._transition(2, "blind", cleared_before=5),
        ]
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        replay.add(1, episode)
        with self.assertRaisesRegex(OnlineQError, "unexpected shape"):
            compute_survival_targets(
                _StaticSurvivalModel(
                    (_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B)
                ),  # type: ignore[arg-type]
                _StaticSurvivalModel(
                    (_SURVIVAL_LOGITS_A[:4], _SURVIVAL_LOGITS_B[:4])
                ),  # type: ignore[arg-type]
                [episode[0]],
                replay,
                policy_weights=DEFAULT_POLICY_WEIGHTS,
                ante_cap=8,
                device=torch.device("cpu"),
            )

    def test_missing_survival_output_raises(self) -> None:
        class _MissingSurvivalOutput(_StaticSurvivalModel):
            def __call__(self, **kwargs):
                output = super().__call__(**kwargs)
                return SimpleNamespace(
                    q_win_logits=output.q_win_logits,
                    q_return=output.q_return,
                )

        episode = [
            self._transition(0, "shop", cleared_after=5),
            self._transition(1, "pre_blind", cleared_before=5),
            self._transition(2, "blind", cleared_before=5),
        ]
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        replay.add(1, episode)
        with self.assertRaisesRegex(OnlineQError, "q_survival_logits"):
            compute_survival_targets(
                _StaticSurvivalModel(
                    (_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B)
                ),  # type: ignore[arg-type]
                _MissingSurvivalOutput(
                    (_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B)
                ),  # type: ignore[arg-type]
                [episode[0]],
                replay,
                policy_weights=DEFAULT_POLICY_WEIGHTS,
                ante_cap=8,
                device=torch.device("cpu"),
            )

    def test_masked_terminal_leaves_unresolved_horizons_masked(self) -> None:
        episode = [
            self._transition(
                0,
                "blind",
                done=True,
                win=None,
                final_ante=None,
            )
        ]
        targets, mask, _, metrics = self._run(episode, [0])
        self.assertEqual(mask[0], (False,) * 8)
        self.assertEqual(targets[0], (0.0,) * 8)
        self.assertEqual(metrics["q_survival_masked_terminal"], 1.0)

    def test_invalid_arguments_are_rejected(self) -> None:
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        episode = [self._transition(0, "shop")]
        model = _StaticSurvivalModel(
            (_SURVIVAL_LOGITS_A, _SURVIVAL_LOGITS_B)
        )
        for ante_cap in (0, 9):
            with self.subTest(ante_cap=ante_cap):
                with self.assertRaisesRegex(ValueError, "ante_cap"):
                    compute_survival_targets(
                        model,  # type: ignore[arg-type]
                        model,  # type: ignore[arg-type]
                        [episode[0]],
                        replay,
                        policy_weights=DEFAULT_POLICY_WEIGHTS,
                        ante_cap=ante_cap,
                        device=torch.device("cpu"),
                    )
        with self.assertRaisesRegex(ValueError, "policy_weights"):
            compute_survival_targets(
                model,  # type: ignore[arg-type]
                model,  # type: ignore[arg-type]
                [episode[0]],
                replay,
                policy_weights=(0.0,) * 8,
                ante_cap=8,
                device=torch.device("cpu"),
            )


class SurvivalMCTargetTest(unittest.TestCase):
    """Observed-outcome MC targets from the last validated transition."""

    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = build.runs[0].records[0].raw["observation"]
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _transition(
        self,
        position: int,
        *,
        before: int = 0,
        after: int | None = None,
        done: bool = False,
        truncated: bool = False,
        win: bool | None = None,
        outcome_kind: str = "none",
        episode_id: int | None = 1,
    ) -> Transition:
        after = before if after is None else after
        episode_position = None if episode_id is None else position
        common: dict[str, Any] = {
            "observation": self.tokens,
            "action_features": (self.row, self.row),
            "action_mask": (True, True),
            "action_index": 0,
            "reward": 0.0,
            "stage": "shop",
            "cleared_through_before": before,
            "cleared_through_after": after,
            "outcome_kind": outcome_kind,
            "episode_id": episode_id,
            "episode_position": episode_position,
        }
        if done:
            return Transition(
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                done=True,
                truncated=truncated,
                win_target=None if truncated else win,
                win_mask=not truncated,
                final_ante=None,
                **common,
            )
        return Transition(
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            win_target=None,
            win_mask=True,
            **common,
        )

    def _episode(
        self,
        start: int,
        final_cleared: int,
        outcome: str,
        *,
        episode_id: int = 1,
    ) -> list[Transition]:
        truncated = outcome == "truncated"
        win = outcome == "win"
        return [
            self._transition(
                0, before=start, after=start, episode_id=episode_id
            ),
            self._transition(
                1,
                before=final_cleared,
                after=final_cleared,
                done=True,
                truncated=truncated,
                win=win,
                outcome_kind=outcome,
                episode_id=episode_id,
            ),
        ]

    def _run(
        self,
        episodes: Mapping[int, Sequence[Transition]],
        sampled: Sequence[Transition],
        *,
        ante_cap: int = 8,
    ):
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        for episode_id, episode in episodes.items():
            replay.add(episode_id, episode)
        return compute_survival_mc_targets(
            sampled, replay, ante_cap=ante_cap
        )

    def _assert_row(
        self, result, expected: Sequence[float | None]
    ) -> None:
        targets, masks, _missing, _metrics = result
        self.assertEqual(len(targets), 1)
        self.assertEqual(len(masks), 1)
        self.assertEqual(len(targets[0]), 8)
        for horizon, label in enumerate(expected, start=1):
            mask = masks[0][horizon - 1]
            target = targets[0][horizon - 1]
            if label is None:
                self.assertFalse(mask, f"A{horizon} should be masked")
                self.assertEqual(target, 0.0)
            else:
                self.assertTrue(mask, f"A{horizon} should be valid")
                self.assertEqual(target, label)

    def test_section_4_3_worked_examples(self) -> None:
        cases = (
            ("loss_a1", 0, 0, "loss", 8, (0.0,) * 8),
            (
                "loss_a6",
                0,
                5,
                "loss",
                8,
                (1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
            ),
            (
                "start_a2_loss_a7",
                1,
                6,
                "loss",
                8,
                (None, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
            ),
            (
                "start_a5_boss_loss_a8",
                4,
                7,
                "loss",
                8,
                (None, None, None, None, 1.0, 1.0, 1.0, 0.0),
            ),
            (
                "start_a8_win",
                7,
                8,
                "win",
                8,
                (None, None, None, None, None, None, None, 1.0),
            ),
            (
                "start_a2_truncated_after_a4",
                1,
                4,
                "truncated",
                8,
                (None, 1.0, 1.0, 1.0, None, None, None, None),
            ),
            (
                "start_a1_cap5_success",
                0,
                5,
                "win",
                5,
                (1.0, 1.0, 1.0, 1.0, 1.0, None, None, None),
            ),
            (
                "start_a5_truncated_before_a5",
                4,
                4,
                "truncated",
                8,
                (None,) * 8,
            ),
            (
                "start_a5_ante_lowered_loss_a4",
                4,
                5,
                "loss",
                8,
                (None, None, None, None, 1.0, 0.0, 0.0, 0.0),
            ),
            (
                "start_a3_display_lag_loss_a4",
                2,
                3,
                "loss",
                8,
                (None, None, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            ),
        )
        for name, start, final_cleared, outcome, ante_cap, expected in cases:
            with self.subTest(case=name):
                episode = self._episode(
                    start, final_cleared, outcome
                )
                result = self._run(
                    {1: episode}, [episode[0]], ante_cap=ante_cap
                )
                self._assert_row(result, expected)

    def test_a8_boss_loss_differs_from_a8_win(self) -> None:
        loss_episode = self._episode(7, 7, "loss")
        loss = self._run({1: loss_episode}, [loss_episode[0]])
        win_episode = self._episode(7, 8, "win")
        win = self._run({1: win_episode}, [win_episode[0]])
        self.assertEqual(loss[0][0][7], 0.0)
        self.assertEqual(win[0][0][7], 1.0)
        self.assertTrue(loss[1][0][7])
        self.assertTrue(win[1][0][7])

    def test_already_cleared_horizons_are_masked(self) -> None:
        episode = self._episode(4, 6, "loss")
        result = self._run({1: episode}, [episode[0]])
        self._assert_row(
            result, (None, None, None, None, 1.0, 1.0, 0.0, 0.0)
        )

    def test_repeated_clears_and_loss_keep_earned_horizons_positive(self) -> None:
        # Start A5 with A1-A4 cleared; the episode clears A5-A7 then loses A8.
        episode = self._episode(4, 7, "loss")
        result = self._run({1: episode}, [episode[0]])
        self._assert_row(
            result, (None, None, None, None, 1.0, 1.0, 1.0, 0.0)
        )

    def test_missing_evicted_and_malformed_metadata_are_masked(self) -> None:
        episode = self._episode(2, 5, "loss")
        sampled = episode[0]

        no_metadata = compute_survival_mc_targets(
            [
                Transition(
                    observation=sampled.observation,
                    action_features=sampled.action_features,
                    action_mask=sampled.action_mask,
                    action_index=sampled.action_index,
                    reward=0.0,
                    next_observation=sampled.next_observation,
                    next_action_features=sampled.next_action_features,
                    next_action_mask=sampled.next_action_mask,
                    done=False,
                    cleared_through_before=2,
                    cleared_through_after=2,
                )
            ],
            EpisodeReplay(max_episodes=10, max_transitions=100),
            ante_cap=8,
        )
        self._assert_row(no_metadata, (None,) * 8)
        self.assertEqual(no_metadata[2], 1)
        self.assertEqual(
            no_metadata[3]["q_survival_mc_missing_episode"], 1.0
        )

        empty_replay = EpisodeReplay(max_episodes=1, max_transitions=1)
        empty_replay.add(1, episode)
        empty_replay.add(2, self._episode(0, 0, "loss", episode_id=2))
        evicted = compute_survival_mc_targets(
            [episode[0]], empty_replay, ante_cap=8
        )
        self._assert_row(evicted, (None,) * 8)
        self.assertEqual(evicted[2], 1)

        bad_position = Transition(
            observation=sampled.observation,
            action_features=sampled.action_features,
            action_mask=sampled.action_mask,
            action_index=sampled.action_index,
            reward=0.0,
            next_observation=sampled.next_observation,
            next_action_features=sampled.next_action_features,
            next_action_mask=sampled.next_action_mask,
            done=False,
            episode_id=1,
            episode_position=99,
            cleared_through_before=2,
            cleared_through_after=2,
        )
        replay = EpisodeReplay(max_episodes=10, max_transitions=100)
        replay.add(1, episode)
        out_of_range = compute_survival_mc_targets(
            [bad_position], replay, ante_cap=8
        )
        self._assert_row(out_of_range, (None,) * 8)
        self.assertEqual(out_of_range[2], 1)

        class _StubReplay:
            def __init__(self, final: object) -> None:
                self._final = final

            def episode(self, _episode_id: int):
                return (SimpleNamespace(), self._final)

        bad_cleared = SimpleNamespace(
            cleared_through_after=9,
            outcome_kind="loss",
            truncated=False,
            win_target=False,
            done=True,
        )
        malformed = compute_survival_mc_targets(
            [episode[0]], _StubReplay(bad_cleared), ante_cap=8
        )
        self._assert_row(malformed, (None,) * 8)
        self.assertEqual(malformed[3]["q_survival_mc_malformed"], 1.0)
        self.assertEqual(
            malformed[3]["q_survival_mc_malformed_cleared"], 1.0
        )

        lowered = SimpleNamespace(
            cleared_through_after=1,
            outcome_kind="loss",
            truncated=False,
            win_target=False,
            done=True,
        )
        not_monotonic = compute_survival_mc_targets(
            [episode[0]], _StubReplay(lowered), ante_cap=8
        )
        self._assert_row(not_monotonic, (None,) * 8)
        self.assertEqual(
            not_monotonic[3]["q_survival_mc_malformed_cleared"], 1.0
        )

        bad_outcome = SimpleNamespace(
            cleared_through_after=5,
            outcome_kind="bogus",
            truncated=False,
            win_target=False,
            done=True,
        )
        malformed_outcome = compute_survival_mc_targets(
            [episode[0]], _StubReplay(bad_outcome), ante_cap=8
        )
        self._assert_row(malformed_outcome, (None,) * 8)
        self.assertEqual(
            malformed_outcome[3]["q_survival_mc_malformed_outcome"], 1.0
        )

    def test_unique_episode_horizon_valid_fraction(self) -> None:
        episode = [
            self._transition(0, before=0, after=0),
            self._transition(1, before=2, after=2),
            self._transition(
                2,
                before=4,
                after=4,
                done=True,
                truncated=True,
                outcome_kind="truncated",
            ),
        ]
        result = self._run(
            {1: episode}, [episode[0], episode[1]], ante_cap=8
        )
        targets, masks, _missing, metrics = result
        self.assertEqual(len(targets), 2)
        # The A1-A4 successes are unique episode-horizon pairs even though
        # both sampled rows label A3-A4. Truncation masks A5-A8.
        self.assertEqual(metrics["q_survival_mc_episode_horizons"], 4.0)
        self.assertEqual(metrics["q_survival_mc_episode_rows"], 2.0)
        self.assertEqual(metrics["q_survival_mc_eligible_horizons"], 8.0)
        self.assertAlmostEqual(
            metrics["q_survival_mc_valid_fraction"], 0.5
        )
        self.assertGreaterEqual(metrics["q_survival_mc_build_ms"], 0.0)
        for row_targets, row_masks in zip(targets, masks):
            for target, valid in zip(row_targets, row_masks):
                self.assertTrue(math.isfinite(target))
                if not valid:
                    self.assertEqual(target, 0.0)

    def test_builder_needs_no_model_or_forward(self) -> None:
        episode = self._episode(1, 3, "loss")
        with mock.patch.object(
            EntityTransformer, "forward", side_effect=AssertionError("forward")
        ):
            result = self._run({1: episode}, [episode[0]])
        self._assert_row(
            result, (None, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        )

    def test_invalid_ante_cap_is_rejected(self) -> None:
        episode = self._episode(0, 1, "win")
        with self.assertRaisesRegex(ValueError, "ante_cap"):
            self._run({1: episode}, [episode[0]], ante_cap=0)
        with self.assertRaisesRegex(ValueError, "ante_cap"):
            self._run({1: episode}, [episode[0]], ante_cap=9)


class SurvivalLearnerLossTest(unittest.TestCase):
    """Masked, weighted survival BCE and optimizer-step gating."""

    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = next(
            record.raw["observation"]
            for record in build.runs[0].records
            if record.observation.stage == "shop"
        )
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _learner(
        self,
        *,
        survival: bool = True,
        q_survival_weight: float = 1.0,
        survival_loss_weights: Sequence[float] = DEFAULT_LOSS_WEIGHTS,
        q_return_weight: float = 0.0,
        q_win_weight: float = 0.0,
        q_depth_weight: float = 0.0,
    ) -> tuple[QLearner, EntityTransformer, EntityTransformer]:
        torch.manual_seed(0)
        kwargs: dict[str, Any] = {
            "d_model": 32,
            "nhead": 2,
            "layers": 1,
            "ff": 64,
            "dropout": 0.0,
            "category_sizes": self.vocab.category_sizes,
        }
        if survival:
            kwargs["q_survival_mode"] = "survival_v1"
        config = EntityTransformerConfig(**kwargs)
        model = EntityTransformer(config)
        target = EntityTransformer(config)
        target.load_state_dict(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        learner = QLearner(
            model=model,
            target_model=target,
            vocab=self.vocab,
            optimizer=optimizer,
            device=torch.device("cpu"),
            gamma=0.99,
            q_return_weight=q_return_weight,
            q_win_weight=q_win_weight,
            q_depth_weight=q_depth_weight,
            positive_class_weight=1.0,
            gradient_clip=1.0,
            q_survival_weight=q_survival_weight,
            survival_loss_weights=survival_loss_weights,
        )
        return learner, model, target

    def _transition(
        self,
        action_index: int = 0,
        *,
        cleared_before: int = 0,
    ) -> Transition:
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=action_index,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            cleared_through_before=cleared_before,
            cleared_through_after=cleared_before,
        )

    def _manual(
        self,
        model: EntityTransformer,
        batch: Sequence[Transition],
        targets: Sequence[Sequence[float]],
        mask: Sequence[Sequence[bool]],
        weights: Sequence[float],
    ):
        device = torch.device("cpu")
        state = entity_states_to_tensors(
            [transition.observation for transition in batch], device=device
        )
        actions = torch.tensor(
            [
                [list(row) for row in transition.action_features]
                for transition in batch
            ],
            dtype=torch.float32,
            device=device,
        )
        action_mask = torch.tensor(
            [list(transition.action_mask) for transition in batch],
            dtype=torch.bool,
            device=device,
        )
        chosen = torch.tensor(
            [transition.action_index for transition in batch],
            dtype=torch.long,
            device=device,
        )
        target_tensor = torch.tensor(targets, dtype=torch.float32)
        mask_tensor = torch.tensor(mask, dtype=torch.bool)
        weight_grid = (
            torch.tensor(weights, dtype=torch.float32)
            .unsqueeze(0)
            .expand_as(target_tensor)
        )
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                output = model(
                    **state,
                    action_features=actions,
                    action_mask=action_mask,
                )
                logits = output.q_survival_logits.gather(
                    1,
                    chosen.unsqueeze(1)
                    .unsqueeze(2)
                    .expand(-1, -1, len(weights)),
                ).squeeze(1).float()
                bce = F.binary_cross_entropy_with_logits(
                    logits, target_tensor, reduction="none"
                ).float()
                expected = (bce * weight_grid)[mask_tensor].sum() / (
                    weight_grid[mask_tensor].sum()
                )
        finally:
            model.train(was_training)
        return logits, bce, target_tensor, mask_tensor, expected

    def test_weighted_loss_and_gradients_reach_the_survival_head(self) -> None:
        learner, model, _ = self._learner()
        batch = [self._transition(0), self._transition(1, cleared_before=2)]
        targets = (
            (1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
            (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0),
        )
        mask = (
            (False, False, True, True, True, True, True, True),
            (False, False, True, True, True, True, True, True),
        )
        weights = (1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 0.5, 0.5)
        logits, bce, target_tensor, mask_tensor, expected = self._manual(
            model, batch, targets, mask, weights
        )
        learner.survival_loss_weights = torch.tensor(weights)
        metrics = learner.train_step(
            batch,
            survival_targets=targets,
            survival_mask=mask,
        )

        self.assertEqual(metrics["q_survival_skipped_update"], 0.0)
        self.assertEqual(metrics["q_survival_weight"], 1.0)
        self.assertEqual(metrics["q_survival_labels"], float(mask_tensor.sum()))
        self.assertEqual(
            metrics["q_survival_valid_count"], float(mask_tensor.sum())
        )
        self.assertAlmostEqual(
            metrics["q_survival_loss"], float(expected), places=5
        )
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertGreater(metrics["loss"], 0.0)

        probabilities = torch.sigmoid(logits)
        for horizon in range(8):
            suffix = f"_ante_{horizon + 1}"
            valid = mask_tensor[:, horizon]
            count = int(valid.sum())
            self.assertEqual(
                metrics["q_survival_valid_count" + suffix], float(count)
            )
            if not count:
                self.assertEqual(metrics["q_survival_loss" + suffix], 0.0)
                self.assertEqual(
                    metrics["q_survival_target_mean" + suffix], 0.0
                )
                self.assertEqual(
                    metrics["q_survival_prob_mean" + suffix], 0.0
                )
                continue
            self.assertAlmostEqual(
                metrics["q_survival_loss" + suffix],
                float(bce[:, horizon][valid].mean()),
                places=5,
            )
            self.assertAlmostEqual(
                metrics["q_survival_target_mean" + suffix],
                float(target_tensor[:, horizon][valid].mean()),
                places=5,
            )
            self.assertAlmostEqual(
                metrics["q_survival_prob_mean" + suffix],
                float(probabilities[:, horizon][valid].mean()),
                places=5,
            )
            self.assertGreaterEqual(
                metrics["q_survival_prob_mean" + suffix], 0.0
            )
            self.assertLessEqual(
                metrics["q_survival_prob_mean" + suffix], 1.0
            )

        gradient = model.q_survival_head.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_masked_entries_are_ignored_with_invalid_labels(self) -> None:
        batch = [self._transition(0)]
        targets_with_nan = ((float("nan"), 0.25, 0.5, 0.75, 1.0, 0.0, 0.5, 1.0),)
        mask = ((False, True, True, True, True, True, True, True),)
        learner, _, _ = self._learner()
        metrics = learner.train_step(
            batch,
            survival_targets=targets_with_nan,
            survival_mask=mask,
        )
        self.assertEqual(metrics["q_survival_labels"], 7.0)
        self.assertTrue(math.isfinite(metrics["q_survival_loss"]))

        # Replacing the masked NaN with any other value must not change the
        # loss or the per-horizon metrics.
        targets_replaced = (
            (0.75, 0.25, 0.5, 0.75, 1.0, 0.0, 0.5, 1.0),
        )
        learner_other, _, _ = self._learner()
        other = learner_other.train_step(
            batch,
            survival_targets=targets_replaced,
            survival_mask=mask,
        )
        self.assertAlmostEqual(
            metrics["q_survival_loss"], other["q_survival_loss"], places=6
        )
        self.assertAlmostEqual(
            metrics["q_survival_loss_ante_1"],
            other["q_survival_loss_ante_1"],
            places=6,
        )
        self.assertAlmostEqual(
            metrics["q_survival_target_mean_ante_1"],
            other["q_survival_target_mean_ante_1"],
            places=6,
        )

    def test_unmasked_invalid_labels_raise(self) -> None:
        batch = [self._transition(0)]
        learner, _, _ = self._learner()
        for bad in (float("nan"), float("inf"), 1.5, -0.5):
            with self.subTest(target=bad):
                with self.assertRaisesRegex(ValueError, "must be in \\[0, 1\\]"):
                    learner.train_step(
                        batch,
                        survival_targets=((bad,) + (0.5,) * 7,),
                        survival_mask=((True,) * 8,),
                    )

    def test_all_masked_survival_batch_skips_the_optimizer_step(self) -> None:
        learner, model, _ = self._learner()
        batch = [self._transition(0)]
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        metrics = learner.train_step(
            batch,
            survival_targets=((0.0,) * 8,),
            survival_mask=((False,) * 8,),
        )
        self.assertEqual(metrics["q_survival_skipped_update"], 1.0)
        self.assertEqual(metrics["q_survival_labels"], 0.0)
        self.assertEqual(metrics["loss"], 0.0)
        self.assertTrue(math.isfinite(metrics["loss"]))
        for name, parameter in model.named_parameters():
            self.assertTrue(
                torch.equal(parameter.detach(), before[name]),
                f"parameter {name} changed on a skipped update",
            )
        self.assertIsNone(model.q_survival_head.weight.grad)

    def test_wrong_shapes_and_non_bool_masks_raise(self) -> None:
        learner, _, _ = self._learner()
        batch = [self._transition(0), self._transition(1)]
        with self.assertRaisesRegex(ValueError, "batch size"):
            learner.train_step(
                batch,
                survival_targets=((0.5,) * 8,),
                survival_mask=((True,) * 8,),
            )
        with self.assertRaisesRegex(ValueError, "8 entries"):
            learner.train_step(
                batch,
                survival_targets=((0.5,) * 7, (0.5,) * 8),
                survival_mask=((True,) * 7, (True,) * 8),
            )
        with self.assertRaisesRegex(ValueError, "8 entries"):
            learner.train_step(
                batch,
                survival_targets=((0.5,) * 8, (0.5,) * 8),
                survival_mask=((True,) * 7, (True,) * 8),
            )
        with self.assertRaisesRegex(ValueError, "must be a bool"):
            learner.train_step(
                batch,
                survival_targets=((0.5,) * 8, (0.5,) * 8),
                survival_mask=((1,) * 8, (True,) * 8),
            )

    def test_positive_survival_weight_requires_targets(self) -> None:
        learner, _, _ = self._learner()
        with self.assertRaisesRegex(ValueError, "no survival targets"):
            learner.train_step([self._transition(0)])

    def test_targets_without_a_survival_head_raise(self) -> None:
        learner, _, _ = self._learner(survival=False)
        with self.assertRaisesRegex(ValueError, "q_survival_logits"):
            learner.train_step(
                [self._transition(0)],
                survival_targets=((0.5,) * 8,),
                survival_mask=((True,) * 8,),
            )

    def test_zero_survival_weight_keeps_legacy_behavior(self) -> None:
        batch = [self._transition(0)]
        targets = ((0.25, 0.5, 0.75, 0.0, 1.0, 0.5, 0.5, 0.25),)
        mask = ((True,) * 8,)

        legacy, _, _ = self._learner(
            survival=False,
            q_survival_weight=0.0,
            q_return_weight=1.0,
            q_win_weight=1.0,
            q_depth_weight=1.0,
        )
        metrics = legacy.train_step(batch)
        self.assertEqual(metrics["q_survival_skipped_update"], 0.0)
        self.assertEqual(metrics["q_survival_labels"], 0.0)
        self.assertEqual(metrics["q_survival_loss"], 0.0)
        self.assertEqual(metrics["q_survival_weight"], 0.0)
        self.assertGreater(metrics["loss"], 0.0)

        # On a survival model, a zero survival weight must not change the
        # legacy loss even when survival targets are supplied.
        without, _, _ = self._learner(
            q_survival_weight=0.0,
            q_return_weight=1.0,
            q_win_weight=1.0,
            q_depth_weight=1.0,
        )
        baseline = without.train_step(batch)
        ignored, _, _ = self._learner(
            q_survival_weight=0.0,
            q_return_weight=1.0,
            q_win_weight=1.0,
            q_depth_weight=1.0,
        )
        with_targets = ignored.train_step(
            batch,
            survival_targets=targets,
            survival_mask=mask,
        )
        self.assertAlmostEqual(
            with_targets["loss"], baseline["loss"], places=6
        )
        self.assertAlmostEqual(
            with_targets["q_return_loss"],
            baseline["q_return_loss"],
            places=6,
        )


class SurvivalMCLossTest(unittest.TestCase):
    """Episode-balanced MC loss, mix semantics and empty-label fallback."""

    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        cls.observation = next(
            record.raw["observation"]
            for record in build.runs[0].records
            if record.observation.stage == "shop"
        )
        cls.tokens = tokenize_observation(cls.observation, cls.vocab)
        cls.row = (0.0,) * ACTION_FEATURE_DIM

    def _learner(
        self,
        *,
        survival_mc_mix: float = 0.0,
        q_survival_weight: float = 1.0,
        survival_loss_weights: Sequence[float] = DEFAULT_LOSS_WEIGHTS,
        device: torch.device = torch.device("cpu"),
        amp_enabled: bool = False,
    ) -> tuple[QLearner, EntityTransformer, EntityTransformer]:
        torch.manual_seed(0)
        config = EntityTransformerConfig(
            d_model=32,
            nhead=2,
            layers=1,
            ff=64,
            dropout=0.0,
            category_sizes=self.vocab.category_sizes,
            q_survival_mode="survival_v1",
        )
        model = EntityTransformer(config).to(device)
        target = EntityTransformer(config).to(device)
        target.load_state_dict(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        learner = QLearner(
            model=model,
            target_model=target,
            vocab=self.vocab,
            optimizer=optimizer,
            device=device,
            gamma=0.99,
            q_return_weight=0.0,
            q_win_weight=0.0,
            q_depth_weight=0.0,
            positive_class_weight=4.0,
            gradient_clip=1.0,
            q_survival_weight=q_survival_weight,
            survival_loss_weights=survival_loss_weights,
            survival_mc_mix=survival_mc_mix,
            amp_enabled=amp_enabled,
        )
        return learner, model, target

    def _transition(
        self,
        *,
        episode_id: int | None = 1,
        cleared_before: int = 0,
        truncated: bool = False,
        action_index: int = 0,
    ) -> Transition:
        return Transition(
            observation=self.tokens,
            action_features=(self.row, self.row),
            action_mask=(True, True),
            action_index=action_index,
            reward=0.0,
            next_observation=self.tokens,
            next_action_features=(self.row, self.row),
            next_action_mask=(True, True),
            done=False,
            truncated=truncated,
            episode_id=episode_id,
            episode_position=0 if episode_id is not None else None,
            cleared_through_before=cleared_before,
            cleared_through_after=cleared_before,
        )

    def _manual(
        self,
        model: EntityTransformer,
        batch: Sequence[Transition],
        targets: Sequence[Sequence[float]],
        mask: Sequence[Sequence[bool]],
        weights: Sequence[float],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, float, float]:
        device = torch.device("cpu")
        state = entity_states_to_tensors(
            [transition.observation for transition in batch], device=device
        )
        actions = torch.tensor(
            [
                [list(row) for row in transition.action_features]
                for transition in batch
            ],
            dtype=torch.float32,
            device=device,
        )
        action_mask = torch.tensor(
            [list(transition.action_mask) for transition in batch],
            dtype=torch.bool,
            device=device,
        )
        chosen = torch.tensor(
            [transition.action_index for transition in batch],
            dtype=torch.long,
            device=device,
        )
        target_tensor = torch.tensor(
            [
                [
                    float(value) if bool(valid) else 0.0
                    for value, valid in zip(row, mask_row)
                ]
                for row, mask_row in zip(targets, mask)
            ],
            dtype=torch.float32,
            device=device,
        )
        mask_tensor = torch.tensor(mask, dtype=torch.bool, device=device)
        truncated = torch.tensor(
            [transition.truncated for transition in batch],
            dtype=torch.bool,
            device=device,
        )
        valid = mask_tensor & ~truncated.unsqueeze(1)
        weight_grid = (
            torch.tensor(weights, dtype=torch.float32, device=device)
            .unsqueeze(0)
            .expand_as(target_tensor)
        )
        episode_indices = [-1] * len(batch)
        by_id: dict[int, int] = {}
        for index, transition in enumerate(batch):
            if transition.episode_id is None:
                continue
            episode_indices[index] = by_id.setdefault(
                transition.episode_id, len(by_id)
            )
        episode_index_tensor = torch.tensor(
            episode_indices, dtype=torch.long, device=device
        )
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                output = model(
                    **state,
                    action_features=actions,
                    action_mask=action_mask,
                )
                logits = output.q_survival_logits.gather(
                    1,
                    chosen.unsqueeze(1)
                    .unsqueeze(2)
                    .expand(-1, -1, len(weights)),
                ).squeeze(1).float()
                bce = F.binary_cross_entropy_with_logits(
                    logits, target_tensor, reduction="none"
                ).float()
                row_weighted = (
                    (bce * weight_grid)[valid].sum()
                    / weight_grid[valid].sum()
                )
                same_episode = (
                    episode_index_tensor.unsqueeze(1)
                    == episode_index_tensor.unsqueeze(0)
                ).to(bce.dtype)
                pair_counts = same_episode @ valid.to(bce.dtype)
                pair_weights = (
                    weight_grid / pair_counts.clamp(min=1.0)
                ) * valid.to(bce.dtype)
                balanced = (bce * pair_weights).sum() / pair_weights.sum()
        finally:
            model.train(was_training)
        return logits, bce, valid, target_tensor, float(balanced), float(
            row_weighted
        )

    def test_episode_balanced_weighting_differs_from_row_weighting(self) -> None:
        batch = [
            self._transition(episode_id=1),
            self._transition(episode_id=1),
            self._transition(episode_id=2),
        ]
        targets = (
            (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
        )
        mask = (
            (True, True, True, True, False, False, False, False),
            (True, True, True, True, False, False, False, False),
            (False, False, False, False, True, True, True, False),
        )
        weights = (1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        learner, model, _ = self._learner(
            survival_mc_mix=1.0, survival_loss_weights=weights
        )
        _logits, _bce, _valid, _targets, balanced, row_weighted = (
            self._manual(model, batch, targets, mask, weights)
        )
        self.assertNotAlmostEqual(balanced, row_weighted, places=6)
        metrics = learner.train_step(
            batch,
            survival_mc_targets=targets,
            survival_mc_mask=mask,
        )
        self.assertAlmostEqual(
            metrics["q_survival_mc_loss"], balanced, places=5
        )
        self.assertAlmostEqual(
            metrics["q_survival_loss"], balanced, places=5
        )
        self.assertAlmostEqual(
            metrics["q_survival_mc_mix_effective"], 1.0, places=6
        )
        self.assertAlmostEqual(
            metrics["q_survival_mc_weight_sum"], 8.0, places=6
        )
        self.assertEqual(metrics["q_survival_mc_valid_count"], 11.0)

    def test_one_episode_batch_matches_row_weighting(self) -> None:
        batch = [
            self._transition(episode_id=1),
            self._transition(episode_id=1),
            self._transition(episode_id=1),
        ]
        targets = (
            (1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        )
        mask = (
            (True,) * 8,
            (True,) * 8,
            (True,) * 8,
        )
        weights = (1.0, 2.0, 3.0, 0.5, 1.5, 2.5, 1.0, 0.25)
        learner, model, _ = self._learner(
            survival_mc_mix=1.0, survival_loss_weights=weights
        )
        _logits, _bce, _valid, _targets, balanced, row_weighted = (
            self._manual(model, batch, targets, mask, weights)
        )
        self.assertAlmostEqual(balanced, row_weighted, places=6)
        metrics = learner.train_step(
            batch,
            survival_mc_targets=targets,
            survival_mc_mask=mask,
        )
        self.assertAlmostEqual(
            metrics["q_survival_mc_loss"], row_weighted, places=5
        )

    def test_mix_zero_preserves_td_and_ignores_mc(self) -> None:
        batch = [self._transition()]
        td_targets = ((0.25, 0.5, 0.75, 1.0, 0.0, 1.0, 0.5, 0.0),)
        td_mask = ((True,) * 8,)
        mc_targets = ((1.0,) * 8,)
        mc_mask = ((True,) * 8,)

        learner, _, _ = self._learner(survival_mc_mix=0.0)
        baseline = learner.train_step(
            batch,
            survival_targets=td_targets,
            survival_mask=td_mask,
        )
        self.assertEqual(baseline["q_survival_mc_mix"], 0.0)
        self.assertEqual(baseline["q_survival_mc_loss"], 0.0)
        self.assertEqual(baseline["q_survival_mc_valid_count"], 0.0)
        self.assertEqual(
            baseline["q_survival_loss"], baseline["q_survival_td_loss"]
        )

        with_mc, _, _ = self._learner(survival_mc_mix=0.0)
        ignored = with_mc.train_step(
            batch,
            survival_targets=td_targets,
            survival_mask=td_mask,
            survival_mc_targets=mc_targets,
            survival_mc_mask=mc_mask,
        )
        self.assertAlmostEqual(
            ignored["q_survival_loss"], baseline["q_survival_loss"], places=6
        )
        self.assertAlmostEqual(
            ignored["q_survival_td_loss"],
            baseline["q_survival_td_loss"],
            places=6,
        )
        self.assertEqual(ignored["q_survival_mc_loss"], 0.0)
        self.assertEqual(ignored["q_survival_mc_valid_count"], 0.0)

    def test_mix_one_needs_no_td_targets(self) -> None:
        batch = [self._transition(episode_id=1)]
        targets = ((1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),)
        mask = ((True,) * 8,)
        learner, _, _ = self._learner(survival_mc_mix=1.0)
        metrics = learner.train_step(
            batch,
            survival_mc_targets=targets,
            survival_mc_mask=mask,
        )
        self.assertEqual(metrics["q_survival_skipped_update"], 0.0)
        self.assertEqual(metrics["q_survival_valid_count"], 0.0)
        self.assertEqual(metrics["q_survival_labels"], 0.0)
        self.assertEqual(metrics["q_survival_td_loss"], 0.0)
        self.assertAlmostEqual(
            metrics["q_survival_loss"],
            metrics["q_survival_mc_loss"],
            places=6,
        )
        self.assertAlmostEqual(
            metrics["q_survival_mc_mix_effective"], 1.0, places=6
        )
        self.assertEqual(metrics["q_survival_mc_fallback_batches"], 0.0)

    def test_mixed_loss_combines_components(self) -> None:
        batch = [self._transition(episode_id=1)]
        td_targets = ((0.2, 0.4, 0.6, 0.8, 0.0, 1.0, 0.5, 0.25),)
        mc_targets = ((1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),)
        mask = ((True,) * 8,)
        learner, _, _ = self._learner(survival_mc_mix=0.2)
        metrics = learner.train_step(
            batch,
            survival_targets=td_targets,
            survival_mask=mask,
            survival_mc_targets=mc_targets,
            survival_mc_mask=mask,
        )
        self.assertAlmostEqual(
            metrics["q_survival_loss"],
            0.8 * metrics["q_survival_td_loss"]
            + 0.2 * metrics["q_survival_mc_loss"],
            places=6,
        )
        self.assertAlmostEqual(
            metrics["q_survival_mc_mix_effective"], 0.2, places=6
        )
        self.assertEqual(metrics["q_survival_mc_fallback_batches"], 0.0)
        self.assertGreater(metrics["q_survival_mc_valid_count"], 0.0)
        self.assertTrue(math.isfinite(metrics["q_survival_td_mc_abs_diff"]))
        expected_diff = sum(
            abs(td - mc)
            for td, mc in zip(td_targets[0], mc_targets[0])
        ) / 8.0
        self.assertAlmostEqual(
            metrics["q_survival_td_mc_abs_diff"], expected_diff, places=6
        )

    def test_empty_component_renormalizes_and_logs_fallback(self) -> None:
        batch = [self._transition(episode_id=1)]
        valid = ((True,) * 8,)
        empty = ((False,) * 8,)
        td_targets = ((0.5,) * 8,)
        mc_targets = ((1.0,) * 8,)

        learner, _, _ = self._learner(survival_mc_mix=0.2)
        td_only = learner.train_step(
            batch,
            survival_targets=td_targets,
            survival_mask=valid,
            survival_mc_targets=mc_targets,
            survival_mc_mask=empty,
        )
        self.assertEqual(
            td_only["q_survival_mc_fallback_batches"], 1.0
        )
        self.assertEqual(td_only["q_survival_mc_mix_effective"], 0.0)
        self.assertAlmostEqual(
            td_only["q_survival_loss"],
            td_only["q_survival_td_loss"],
            places=6,
        )

        learner, _, _ = self._learner(survival_mc_mix=0.2)
        mc_only = learner.train_step(
            batch,
            survival_targets=td_targets,
            survival_mask=empty,
            survival_mc_targets=mc_targets,
            survival_mc_mask=valid,
        )
        self.assertEqual(
            mc_only["q_survival_mc_fallback_batches"], 1.0
        )
        self.assertAlmostEqual(
            mc_only["q_survival_mc_mix_effective"], 1.0, places=6
        )
        self.assertAlmostEqual(
            mc_only["q_survival_loss"],
            mc_only["q_survival_mc_loss"],
            places=6,
        )

        learner, model, _ = self._learner(survival_mc_mix=0.2)
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        neither = learner.train_step(
            batch,
            survival_targets=td_targets,
            survival_mask=empty,
            survival_mc_targets=mc_targets,
            survival_mc_mask=empty,
        )
        self.assertEqual(neither["q_survival_skipped_update"], 1.0)
        self.assertEqual(neither["q_survival_mc_fallback_batches"], 1.0)
        self.assertEqual(neither["loss"], 0.0)
        for name, parameter in model.named_parameters():
            self.assertTrue(
                torch.equal(parameter.detach(), before[name]),
                f"parameter {name} changed on a skipped update",
            )

    def test_invalid_mc_targets_are_rejected(self) -> None:
        batch = [self._transition(episode_id=1)]
        for bad in (float("nan"), float("inf"), 1.5, -0.5):
            with self.subTest(target=bad):
                learner, _, _ = self._learner(survival_mc_mix=1.0)
                with self.assertRaisesRegex(
                    ValueError, "must be in \\[0, 1\\]"
                ):
                    learner.train_step(
                        batch,
                        survival_mc_targets=((bad,) + (0.0,) * 7,),
                        survival_mc_mask=((True,) * 8,),
                    )
        learner, _, _ = self._learner(survival_mc_mix=1.0)
        with self.assertRaisesRegex(ValueError, "must be a bool"):
            learner.train_step(
                batch,
                survival_mc_targets=((1.0,) * 8,),
                survival_mc_mask=((1,) * 8,),
            )
        with self.assertRaisesRegex(ValueError, "batch size"):
            learner.train_step(
                batch,
                survival_mc_targets=((1.0,) * 8, (1.0,) * 8),
                survival_mc_mask=((True,) * 8, (True,) * 8),
            )

    def test_mc_targets_without_episode_are_masked(self) -> None:
        batch = [self._transition(episode_id=None)]
        learner, _, _ = self._learner(survival_mc_mix=1.0)
        metrics = learner.train_step(
            batch,
            survival_mc_targets=((1.0,) * 8,),
            survival_mc_mask=((True,) * 8,),
        )
        self.assertEqual(metrics["q_survival_mc_valid_count"], 0.0)
        self.assertEqual(metrics["q_survival_mc_weight_sum"], 0.0)
        self.assertEqual(metrics["q_survival_mc_missing_episode"], 1.0)
        self.assertEqual(metrics["q_survival_skipped_update"], 1.0)

    def test_mix_one_without_mc_targets_raises(self) -> None:
        learner, _, _ = self._learner(survival_mc_mix=1.0)
        with self.assertRaisesRegex(ValueError, "no survival MC targets"):
            learner.train_step([self._transition()])

    def test_mc_gradients_reach_the_survival_head(self) -> None:
        batch = [self._transition(episode_id=1)]
        learner, model, _ = self._learner(survival_mc_mix=1.0)
        learner.train_step(
            batch,
            survival_mc_targets=((1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0),),
            survival_mc_mask=((True,) * 8,),
        )
        gradient = model.q_survival_head.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_mix_does_not_add_a_model_forward(self) -> None:
        batch = [self._transition(episode_id=1)]
        td_targets = ((0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25),)
        mc_targets = ((1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0),)
        mask = ((True,) * 8,)
        learner_zero, model_zero, _ = self._learner(survival_mc_mix=0.0)
        with mock.patch.object(
            model_zero, "forward", wraps=model_zero.forward
        ) as zero_forward:
            learner_zero.train_step(
                batch,
                survival_targets=td_targets,
                survival_mask=mask,
            )
        learner_mixed, model_mixed, _ = self._learner(survival_mc_mix=0.2)
        with mock.patch.object(
            model_mixed, "forward", wraps=model_mixed.forward
        ) as mixed_forward:
            learner_mixed.train_step(
                batch,
                survival_targets=td_targets,
                survival_mask=mask,
                survival_mc_targets=mc_targets,
                survival_mc_mask=mask,
            )
        self.assertEqual(zero_forward.call_count, mixed_forward.call_count)

    def test_invalid_mix_and_amp_finite(self) -> None:
        for bad in (1.5, -0.1, float("nan"), float("inf")):
            with self.subTest(mix=bad):
                with self.assertRaisesRegex(ValueError, "survival_mc_mix"):
                    self._learner(survival_mc_mix=bad)
        if not torch.cuda.is_available():
            return
        batch = [self._transition(episode_id=1)]
        learner, _, _ = self._learner(
            survival_mc_mix=0.2,
            device=torch.device("cuda"),
            amp_enabled=True,
        )
        metrics = learner.train_step(
            batch,
            survival_targets=((0.5,) * 8,),
            survival_mask=((True,) * 8,),
            survival_mc_targets=((1.0,) * 8,),
            survival_mc_mask=((True,) * 8,),
        )
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertTrue(math.isfinite(metrics["q_survival_loss"]))


class SurvivalHybridCliTest(unittest.TestCase):
    """CLI, resume and checkpoint contract for the survival MC mix."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        root = Path(cls._temporary.name)
        vocab = EntityVocab()
        torch.manual_seed(0)
        legacy = EntityTransformer(
            EntityTransformerConfig.from_vocab(
                vocab,
                d_model=32,
                nhead=2,
                layers=1,
                ff=64,
                dropout=0.0,
            )
        )
        cls.legacy_checkpoint = root / "legacy.pt"
        save_checkpoint(cls.legacy_checkpoint, model=legacy, vocab=vocab)
        cls.survival_checkpoint = root / "survival.pt"
        cls.survival_model = EntityTransformer(
            EntityTransformerConfig.from_vocab(
                vocab,
                d_model=32,
                nhead=2,
                layers=1,
                ff=64,
                dropout=0.0,
                q_survival_mode="survival_v1",
            )
        )
        save_checkpoint(
            cls.survival_checkpoint,
            model=cls.survival_model,
            vocab=vocab,
            extra={"survival_mc_mix": 0.2},
        )
        cls.root = root

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_flag_defaults_to_none_and_parses(self) -> None:
        self.assertIsNone(build_arg_parser().parse_args([]).survival_mc_mix)
        args = build_arg_parser().parse_args(
            ["--survival-mc-mix", "0.2"]
        )
        self.assertAlmostEqual(args.survival_mc_mix, 0.2)
        self.assertIn("survival-mc-mix", build_arg_parser().format_help())

    def test_range_is_rejected_before_checkpoint_io(self) -> None:
        for value in ("1.5", "-0.1", "nan", "inf"):
            with self.subTest(value=value):
                args = build_arg_parser().parse_args(
                    [
                        "--checkpoint",
                        "missing.pt",
                        "--survival-mc-mix",
                        value,
                    ]
                )
                with self.assertRaisesRegex(
                    OnlineQError, "survival-mc-mix"
                ):
                    _validate_args(args)

    def test_nonzero_mix_is_rejected_on_a_legacy_checkpoint(self) -> None:
        args = build_arg_parser().parse_args(
            [
                "--checkpoint",
                str(self.legacy_checkpoint),
                "--survival-mc-mix",
                "0.2",
                "--output-dir",
                str(self.root / "legacy_out"),
            ]
        )
        with self.assertRaisesRegex(
            OnlineQError, "survival-mc-mix > 0 requires a survival_v1"
        ):
            train(args)

    def test_resume_override_is_rejected(self) -> None:
        args = build_arg_parser().parse_args(
            [
                "--resume",
                str(self.survival_checkpoint),
                "--train-q-head",
                "survival",
                "--eval-q-head",
                "survival",
                "--q-return-weight",
                "0",
                "--q-win-weight",
                "0",
                "--q-depth-weight",
                "0",
                "--survival-mc-mix",
                "0.5",
                "--output-dir",
                str(self.root / "resume_out"),
            ]
        )
        with self.assertRaisesRegex(
            OnlineQError, "cannot change when resuming"
        ):
            train(args)

    def test_resolve_defaults_and_round_trip(self) -> None:
        self.assertEqual(
            resolve_survival_mc_mix(None, None, resume=False), 0.0
        )
        self.assertEqual(
            resolve_survival_mc_mix(None, 0.2, resume=True), 0.2
        )
        self.assertEqual(
            resolve_survival_mc_mix(0.5, 0.2, resume=False), 0.5
        )
        with self.assertRaisesRegex(OnlineQError, "cannot change"):
            resolve_survival_mc_mix(0.5, 0.2, resume=True)
        with self.assertRaisesRegex(OnlineQError, "in \\[0, 1\\]"):
            resolve_survival_mc_mix(None, 1.5, resume=False)
        with self.assertRaisesRegex(OnlineQError, "in \\[0, 1\\]"):
            resolve_survival_mc_mix(None, "0.2", resume=False)

        loaded = load_checkpoint(self.survival_checkpoint, device="cpu")
        self.assertEqual(loaded["extra"]["survival_mc_mix"], 0.2)
        legacy_loaded = load_checkpoint(
            self.legacy_checkpoint, device="cpu"
        )
        self.assertNotIn(
            "survival_mc_mix", legacy_loaded.get("extra", {})
        )
        self.assertEqual(
            resolve_survival_mc_mix(
                None,
                legacy_loaded.get("extra", {}).get("survival_mc_mix"),
                resume=False,
            ),
            0.0,
        )


class SurvivalTrainValidationTest(unittest.TestCase):
    """CLI gates for survival_v1 training configurations."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        root = Path(cls._temporary.name)
        vocab = EntityVocab()
        torch.manual_seed(0)
        model = EntityTransformer(
            EntityTransformerConfig.from_vocab(
                vocab,
                d_model=32,
                nhead=2,
                layers=1,
                ff=64,
                dropout=0.0,
                q_survival_mode="survival_v1",
            )
        )
        cls.checkpoint = root / "survival.pt"
        save_checkpoint(cls.checkpoint, model=model, vocab=vocab)
        cls.root = root

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def _train_args(self, *extra: str) -> SimpleNamespace:
        return build_arg_parser().parse_args(
            [
                "--checkpoint",
                str(self.checkpoint),
                "--train-q-head",
                "survival",
                "--eval-q-head",
                "survival",
                "--output-dir",
                str(self.root / "out"),
                *extra,
            ]
        )

    def test_survival_model_rejects_nonzero_legacy_losses(self) -> None:
        with self.assertRaisesRegex(
            OnlineQError, "must not mix legacy losses"
        ):
            train(self._train_args())

    def test_survival_model_rejects_win_td_targets(self) -> None:
        with self.assertRaisesRegex(OnlineQError, "q-win-target mc"):
            train(
                self._train_args(
                    "--q-return-weight",
                    "0",
                    "--q-win-weight",
                    "0",
                    "--q-depth-weight",
                    "0",
                    "--q-win-target",
                    "win-td",
                )
            )
        with self.assertRaisesRegex(OnlineQError, "q-win-target mc"):
            train(
                self._train_args(
                    "--q-return-weight",
                    "0",
                    "--q-win-weight",
                    "0",
                    "--q-depth-weight",
                    "0",
                    "--q-win-target",
                    "win-td-event",
                )
            )

    def test_survival_model_requires_positive_survival_weight(self) -> None:
        with self.assertRaisesRegex(OnlineQError, "positive"):
            train(
                self._train_args(
                    "--q-return-weight",
                    "0",
                    "--q-win-weight",
                    "0",
                    "--q-depth-weight",
                    "0",
                    "--q-survival-weight",
                    "0",
                )
            )

    def test_survival_loss_weight_parsing_errors(self) -> None:
        args = build_arg_parser().parse_args(
            [
                "--checkpoint",
                "missing.pt",
                "--survival-loss-weights",
                "1,2",
            ]
        )
        with self.assertRaisesRegex(
            OnlineQError, "survival-loss-weights"
        ):
            train(args)

    def test_defaults_parse_to_equal_loss_weights(self) -> None:
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.q_survival_target, "event-td")
        self.assertEqual(args.q_survival_weight, 1.0)
        self.assertEqual(
            parse_survival_weights(
                args.survival_loss_weights,
                name="--survival-loss-weights",
            ),
            DEFAULT_LOSS_WEIGHTS,
        )


if __name__ == "__main__":
    unittest.main()


class BatchedInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = load_runs([FIXTURE])
        cls.vocab = EntityVocab.from_runs(build.runs)
        observations = [record.observation for record in build.runs[0].records]
        cls.tokens = [tokenize_observation(obs, cls.vocab) for obs in observations[:3]]
        cls.row = (0.0,) * ACTION_FEATURE_DIM
        cls.rows = (cls.row, cls.row)
        cls.rows_three = (cls.row, cls.row, cls.row)

    def _model(self) -> EntityTransformer:
        config = EntityTransformerConfig.from_vocab(
            self.vocab,
            d_model=32,
            nhead=2,
            layers=1,
            ff=64,
            dropout=0.0,
            q_survival_mode="survival_v1",
        )
        torch.manual_seed(0)
        model = EntityTransformer(config).eval()
        return model

    def _close(self, scorer: BatchedEntityScorer) -> None:
        scorer.close()

    def test_batched_scores_match_sequential_heads(self) -> None:
        model = self._model()
        scorer = BatchedEntityScorer(
            model, torch.device("cpu"), max_batch=8, wait_ms=20.0
        )
        try:
            for q_head in ("win", "return", "survival"):
                with self.subTest(q_head=q_head):
                    first = scorer.score(
                        tokens=self.tokens[0],
                        action_features=self.rows,
                        positions=(0, 1),
                        references=None,
                        cleared=4,
                        q_head=q_head,
                    )
                    second = scorer.score(
                        tokens=self.tokens[1],
                        action_features=self.rows_three,
                        positions=(0, 2),
                        references=None,
                        cleared=0,
                        q_head=q_head,
                    )
                    if q_head == "win":
                        expected_first = q_win_values(
                            model, self.tokens[0], self.rows,
                            device=torch.device("cpu"), positions=(0, 1),
                        )
                        expected_second = q_win_values(
                            model, self.tokens[1], self.rows_three,
                            device=torch.device("cpu"), positions=(0, 2),
                        )
                    elif q_head == "return":
                        expected_first = q_return_values(
                            model, self.tokens[0], self.rows,
                            device=torch.device("cpu"), positions=(0, 1),
                        )
                        expected_second = q_return_values(
                            model, self.tokens[1], self.rows_three,
                            device=torch.device("cpu"), positions=(0, 2),
                        )
                    else:
                        expected_first = q_survival_values(
                            model, self.tokens[0], self.rows,
                            cleared=4,
                            policy_weights=DEFAULT_POLICY_WEIGHTS,
                            device=torch.device("cpu"),
                            positions=(0, 1),
                        )
                        expected_second = q_survival_values(
                            model, self.tokens[1], self.rows_three,
                            cleared=0,
                            policy_weights=DEFAULT_POLICY_WEIGHTS,
                            device=torch.device("cpu"),
                            positions=(0, 2),
                        )
                    self.assertEqual(len(first), 2)
                    self.assertEqual(len(second), 3)
                    for actual, expected in zip(first, expected_first):
                        self.assertAlmostEqual(actual, expected, places=6)
                    for actual, expected in zip(second, expected_second):
                        self.assertAlmostEqual(actual, expected, places=6)
        finally:
            self._close(scorer)

    def test_concurrent_requests_are_batched_and_match(self) -> None:
        model = self._model()
        scorer = BatchedEntityScorer(
            model, torch.device("cpu"), max_batch=4, wait_ms=50.0
        )
        try:
            def one(index: int) -> list[float]:
                return scorer.score(
                    tokens=self.tokens[index % len(self.tokens)],
                    action_features=self.rows,
                    positions=(0, 1),
                    references=None,
                    cleared=index % 5,
                    q_head="win",
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(one, range(4)))
            for index, values in enumerate(results):
                expected = q_win_values(
                    model,
                    self.tokens[index % len(self.tokens)],
                    self.rows,
                    device=torch.device("cpu"),
                    positions=(0, 1),
                )
                for actual, value in zip(values, expected):
                    self.assertAlmostEqual(actual, value, places=6)
            stats = scorer.stats()
            self.assertEqual(stats["requests"], 4)
            self.assertGreaterEqual(stats["batches"], 1)
            self.assertLessEqual(stats["max_batch"], 4)
        finally:
            self._close(scorer)

    def test_close_is_idempotent_and_rejects_new_work(self) -> None:
        model = self._model()
        scorer = BatchedEntityScorer(
            model, torch.device("cpu"), max_batch=2, wait_ms=0.0
        )
        scorer.close()
        scorer.close()
        with self.assertRaisesRegex(OnlineQError, "closed"):
            scorer.score(
                tokens=self.tokens[0],
                action_features=self.rows,
                positions=(0, 1),
                references=None,
                cleared=0,
                q_head="win",
            )

    def test_cli_batch_flags_default_off(self) -> None:
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.inference_batch_size, 0)
        self.assertEqual(args.inference_batch_wait_ms, 2.0)
        enabled = build_arg_parser().parse_args(
            [
                "--inference-batch-size",
                "64",
                "--inference-batch-wait-ms",
                "5",
            ]
        )
        self.assertEqual(enabled.inference_batch_size, 64)
        self.assertEqual(enabled.inference_batch_wait_ms, 5.0)

    def test_make_select_action_uses_shared_scorer(self) -> None:
        model = self._model()
        scorer = BatchedEntityScorer(
            model, torch.device("cpu"), max_batch=2, wait_ms=0.0
        )
        try:
            decision = {
                "stage": "shop",
                "ante": 5,
                "cleared_through": 4,
                "legal_actions": [
                    {"index": 0, "key": "leave_shop"},
                    {"index": 1, "key": "reroll"},
                ],
                "observation": {"ante": 5},
            }
            selector = make_select_action(
                model=model,
                device=torch.device("cpu"),
                epsilon=0.0,
                rng=random.Random(7),
                counts=ActionCounts(),
                shop_explore=0.0,
                blind_explore=0.0,
                count_bonus=0.0,
                q_head="survival",
                policy_weights=DEFAULT_POLICY_WEIGHTS,
                scorer=scorer,
            )
            chosen = selector(decision, self.tokens[0], self.rows, (0, 1))
            self.assertIn(chosen, (0, 1))
            self.assertEqual(scorer.stats()["requests"], 1)
        finally:
            self._close(scorer)
