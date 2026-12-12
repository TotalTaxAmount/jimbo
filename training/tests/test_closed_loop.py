"""Tests for closed-loop action selection, metrics, and env framing."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.closed_loop import (  # noqa: E402
    ClosedLoopError,
    EpisodeFailure,
    QActionScore,
    ValueCandidate,
    _episode_from_messages,
    _legal_positions,
    _make_q_selector,
    _make_value_selector,
    _resolve_seeds,
    _run,
    _score_observation_value,
    _score_q_decision,
    _score_value_probe,
    _seed_token,
    aggregate_episodes,
    build_arg_parser,
    choose_action,
    choose_q_action,
    choose_value_action,
    load_entity_model,
    load_q_model,
    percentile,
    run_episode,
    softmax_probabilities,
)
from jimbo_rl.entities import EntityVocab, tokenize_observation  # noqa: E402
from jimbo_rl.entity_transformer import (  # noqa: E402
    EntityTransformer,
    EntityTransformerConfig,
    save_checkpoint,
)
from jimbo_rl.online_q import q_survival_values  # noqa: E402
from jimbo_rl.policy import ACTION_FEATURE_DIM, encode_action  # noqa: E402
from jimbo_rl.schema import DEPTH_BINS  # noqa: E402
from jimbo_rl.survival import (  # noqa: E402
    DEFAULT_POLICY_WEIGHTS,
    parse_survival_weights,
)


class _FixedRandom:
    """Minimal ``random.Random`` stand-in returning one fixed draw."""

    def __init__(self, value: float) -> None:
        self.value = value

    def random(self) -> float:
        return self.value


class ChooseActionTest(unittest.TestCase):
    def test_greedy_returns_the_argmax_and_breaks_ties_low(self) -> None:
        self.assertEqual(choose_action([0.5, -1.0, 0.5]), 0)
        self.assertEqual(choose_action([-2.0, 4.0, 1.0]), 1)
        self.assertEqual(choose_action([7.0]), 0)

    def test_greedy_accepts_a_torch_tensor(self) -> None:
        logits = torch.tensor([0.1, 2.5, -0.3], dtype=torch.float32)
        self.assertEqual(choose_action(logits), 1)

    def test_softmax_temperature_probabilities(self) -> None:
        probabilities = softmax_probabilities([0.0, 0.0, 0.0], 1.0)
        self.assertEqual(len(probabilities), 3)
        for probability in probabilities:
            self.assertAlmostEqual(probability, 1.0 / 3.0)

        peaked = softmax_probabilities([0.0, 10.0], 1.0)
        self.assertAlmostEqual(sum(peaked), 1.0)
        self.assertGreater(peaked[1], 0.999)

        flatter = softmax_probabilities([0.0, 10.0], 100.0)
        self.assertLess(flatter[1], peaked[1])
        self.assertGreater(flatter[1], 0.5)

        underflowed = softmax_probabilities([1e308, -1e308], 1e-308)
        self.assertEqual(underflowed, [1.0, 0.0])

    def test_temperature_sampling_uses_the_draw(self) -> None:
        low = _FixedRandom(0.0)
        high = _FixedRandom(0.999999)
        self.assertEqual(
            choose_action([0.0, 0.0], temperature=1.0, rng=low), 0
        )
        self.assertEqual(
            choose_action([0.0, 0.0], temperature=1.0, rng=high), 1
        )

    def test_temperature_sampling_can_pick_both_actions(self) -> None:
        choices = {
            choose_action(
                [0.0, 0.0],
                temperature=1.0,
                rng=random.Random(seed),
            )
            for seed in range(16)
        }
        self.assertEqual(choices, {0, 1})

    def test_invalid_logits_and_temperatures_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            choose_action([])
        with self.assertRaises(ValueError):
            choose_action([1.0], temperature=-1.0)
        with self.assertRaises(ValueError):
            choose_action([1.0], temperature=math.nan)
        with self.assertRaises(ValueError):
            choose_action([1.0, math.inf])
        with self.assertRaises(ValueError):
            softmax_probabilities([1.0], 0.0)

    def test_legal_positions_honours_the_mask(self) -> None:
        self.assertEqual(
            _legal_positions({"legal_mask": [1, 0, 1]}, 3), [0, 2]
        )
        self.assertEqual(_legal_positions({}, 2), [0, 1])
        with self.assertRaises(ClosedLoopError):
            _legal_positions({"legal_mask": [0, 0]}, 2)
        with self.assertRaises(ClosedLoopError):
            _legal_positions({"legal_mask": [1]}, 2)

    def test_legal_action_features_have_the_model_dim(self) -> None:
        entry = {
            "index": 0,
            "key": "buy_joker:0",
            "action": {"BuyJoker": 0},
        }
        features = encode_action(entry)
        self.assertEqual(len(features), ACTION_FEATURE_DIM)
        self.assertEqual(ACTION_FEATURE_DIM, 52)
        self.assertTrue(all(math.isfinite(value) for value in features))


class ChooseValueActionTest(unittest.TestCase):
    def test_higher_win_probability_wins(self) -> None:
        candidates = [
            ValueCandidate(0, 0.70, 5.0),
            ValueCandidate(1, 0.50, 20.0),
        ]
        self.assertEqual(
            choose_value_action(candidates, risk_epsilon=0.05), 0
        )

    def test_within_epsilon_higher_depth_wins(self) -> None:
        candidates = [
            ValueCandidate(0, 0.60, 5.0),
            ValueCandidate(1, 0.57, 9.0),
        ]
        self.assertEqual(
            choose_value_action(candidates, risk_epsilon=0.05), 1
        )

    def test_outside_epsilon_higher_win_wins(self) -> None:
        candidates = [
            ValueCandidate(0, 0.60, 2.0),
            ValueCandidate(1, 0.50, 30.0),
        ]
        self.assertEqual(
            choose_value_action(candidates, risk_epsilon=0.05), 0
        )

    def test_terminal_win_beats_non_terminal_depth(self) -> None:
        candidates = [
            ValueCandidate(0, 1.0, 2.0, done=True, end_reason="win"),
            ValueCandidate(1, 0.50, 38.0),
        ]
        self.assertEqual(
            choose_value_action(candidates, risk_epsilon=0.05), 0
        )

    def test_ties_choose_the_lower_action_index(self) -> None:
        candidates = [
            ValueCandidate(2, 0.60, 8.0),
            ValueCandidate(1, 0.60, 8.0),
        ]
        self.assertEqual(
            choose_value_action(candidates, risk_epsilon=0.05), 1
        )

    def test_invalid_candidates_and_epsilon_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            choose_value_action([], risk_epsilon=0.05)
        with self.assertRaises(ValueError):
            choose_value_action(
                [ValueCandidate(0, 1.5, 3.0)], risk_epsilon=0.05
            )
        with self.assertRaises(ValueError):
            choose_value_action(
                [ValueCandidate(0, 0.5, 3.0)], risk_epsilon=-0.1
            )


class ValueScoringTest(unittest.TestCase):
    def _entity_model(self) -> tuple[EntityTransformer, EntityVocab]:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "entity.pt"
            return _save_entity_checkpoint(path)

    def test_terminal_win_and_step_cap_scores(self) -> None:
        model, vocab = self._entity_model()
        device = torch.device("cpu")

        win = _score_value_probe(
            model,
            {
                "action_index": 0,
                "done": True,
                "win": True,
                "final_ante": 8,
                "end_reason": "win",
                "observation": None,
                "micro_context": None,
            },
            device,
            vocab=vocab,
        )
        self.assertEqual(win.action_index, 0)
        self.assertEqual(win.p_win, 1.0)
        self.assertEqual(win.expected_ante, 8.0)
        self.assertTrue(win.done)

        step_cap = _score_value_probe(
            model,
            {
                "action_index": 1,
                "done": True,
                "win": False,
                "final_ante": 12,
                "end_reason": "step_cap",
                "observation": None,
                "micro_context": None,
            },
            device,
            vocab=vocab,
        )
        self.assertEqual(step_cap.p_win, 0.0)
        self.assertEqual(step_cap.expected_ante, 12.0)

    def test_non_terminal_observation_uses_the_value_heads(self) -> None:
        model, vocab = self._entity_model()
        p_win, expected_ante = _score_observation_value(
            model, {}, torch.device("cpu"), vocab=vocab
        )
        self.assertGreaterEqual(p_win, 0.0)
        self.assertLessEqual(p_win, 1.0)
        self.assertGreaterEqual(expected_ante, 1.0)
        self.assertLessEqual(expected_ante, 38.0)


class ChooseQActionTest(unittest.TestCase):
    def test_higher_win_probability_wins(self) -> None:
        scores = [
            QActionScore(0, "cash_out", 0.70, 5.0),
            QActionScore(1, "buy_joker:0", 0.50, 20.0),
        ]
        self.assertEqual(choose_q_action(scores, risk_epsilon=0.05), 0)

    def test_within_epsilon_higher_depth_wins(self) -> None:
        scores = [
            QActionScore(0, "cash_out", 0.60, 5.0),
            QActionScore(1, "buy_joker:0", 0.57, 9.0),
        ]
        self.assertEqual(choose_q_action(scores, risk_epsilon=0.05), 1)

    def test_outside_epsilon_higher_win_wins(self) -> None:
        scores = [
            QActionScore(0, "cash_out", 0.60, 2.0),
            QActionScore(1, "buy_joker:0", 0.50, 30.0),
        ]
        self.assertEqual(choose_q_action(scores, risk_epsilon=0.05), 0)

    def test_ties_choose_the_lower_action_index(self) -> None:
        scores = [
            QActionScore(2, "buy_joker:1", 0.60, 8.0),
            QActionScore(1, "buy_joker:0", 0.60, 8.0),
        ]
        self.assertEqual(choose_q_action(scores, risk_epsilon=0.05), 1)

    def test_invalid_scores_and_epsilon_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            choose_q_action([], risk_epsilon=0.05)
        with self.assertRaises(ValueError):
            choose_q_action(
                [QActionScore(0, None, 1.5, 3.0)], risk_epsilon=0.05
            )
        with self.assertRaises(ValueError):
            choose_q_action(
                [QActionScore(0, None, 0.5, 3.0)], risk_epsilon=-0.1
            )


class _FakeQModel:
    """Duck-typed entity transformer exposing only what Q scoring reads."""

    def __init__(
        self,
        win_logits: list[float],
        depth_logits: list[list[float]],
        survival_logits: list[list[float]] | None = None,
    ) -> None:
        self.config = SimpleNamespace(action_feature_dim=ACTION_FEATURE_DIM)
        self.device = torch.device("cpu")
        self.entity_vocab = EntityVocab()
        self._win = torch.tensor([win_logits], dtype=torch.float32)
        self._depth = torch.tensor([depth_logits], dtype=torch.float32)
        self._survival = (
            torch.tensor([survival_logits], dtype=torch.float32)
            if survival_logits is not None
            else None
        )
        self.scored_actions: int | None = None

    def __call__(
        self,
        *,
        action_features: torch.Tensor,
        **tensors: object,
    ) -> SimpleNamespace:
        del tensors
        self.scored_actions = int(action_features.shape[1])
        output = SimpleNamespace(
            q_win_logits=self._win.to(action_features.device),
            q_depth_logits=self._depth.to(action_features.device),
        )
        if self._survival is not None:
            output.q_survival_logits = self._survival.to(
                action_features.device
            )
        return output


def _q_decision(legal_mask: list[int] | None = None) -> dict[str, object]:
    decision: dict[str, object] = {
        "step": 0,
        "stage": "shop",
        "ante": 1,
        "observation": {},
        "legal_actions": [
            {"index": 0, "key": "cash_out", "action": "CashOut"},
            {"index": 1, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
            {"index": 2, "key": "leave_shop", "action": "LeaveShop"},
        ],
    }
    if legal_mask is not None:
        decision["legal_mask"] = legal_mask
    return decision


def _save_entity_checkpoint(
    path: Path,
) -> tuple[EntityTransformer, EntityVocab]:
    """Write a tiny deterministic entity checkpoint: zero heads, tied scores."""

    vocab = EntityVocab()
    config = EntityTransformerConfig.from_vocab(
        vocab,
        d_model=16,
        nhead=4,
        layers=1,
        ff=32,
        dropout=0.0,
    )
    torch.manual_seed(0)
    model = EntityTransformer(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    model.eval()
    save_checkpoint(path, model=model, vocab=vocab)
    return model, vocab


class QScoringTest(unittest.TestCase):
    def test_linked_q_scoring_resolves_public_refs(self) -> None:
        vocab = EntityVocab()
        config = EntityTransformerConfig.from_vocab(
            vocab,
            d_model=16,
            nhead=4,
            layers=1,
            ff=32,
            dropout=0.0,
            action_link_mode="entity_v1",
            action_secondary_slots=8,
        )
        torch.manual_seed(0)
        model = EntityTransformer(config).eval()
        scores = _score_q_decision(
            model,
            _q_decision(),
            torch.device("cpu"),  # type: ignore[arg-type]
            vocab=vocab,
        )
        self.assertEqual(len(scores), 3)
        for score in scores:
            self.assertGreaterEqual(score.p_win, 0.0)
            self.assertLessEqual(score.p_win, 1.0)

    def test_q_scores_use_sigmoid_and_expected_depth(self) -> None:
        uniform = [0.0] * DEPTH_BINS
        peaked = [0.0] * DEPTH_BINS
        peaked[-1] = 100.0
        model = _FakeQModel([0.0, 1.0, -2.0], [uniform, peaked, uniform])

        scores = _score_q_decision(
            model, _q_decision(), torch.device("cpu")  # type: ignore[arg-type]
        )

        self.assertEqual(
            [score.action_index for score in scores], [0, 1, 2]
        )
        self.assertEqual(
            [score.key for score in scores],
            ["cash_out", "buy_joker:0", "leave_shop"],
        )
        self.assertAlmostEqual(scores[0].p_win, 0.5)
        self.assertAlmostEqual(
            scores[1].p_win, 1.0 / (1.0 + math.exp(-1.0))
        )
        # A uniform 38-bin distribution has mean ante (1 + 38) / 2.
        self.assertAlmostEqual(scores[0].expected_ante, 19.5)
        self.assertAlmostEqual(scores[1].expected_ante, 38.0)
        self.assertEqual(model.scored_actions, 3)

    def test_only_legal_positions_are_returned(self) -> None:
        uniform = [0.0] * DEPTH_BINS
        model = _FakeQModel([0.0, 10.0, -1.0], [uniform, uniform, uniform])

        scores = _score_q_decision(
            model,
            _q_decision([1, 0, 1]),
            torch.device("cpu"),  # type: ignore[arg-type]
        )

        # The illegitimate middle action scored best but is excluded.
        self.assertEqual([score.action_index for score in scores], [0, 2])
        self.assertEqual(model.scored_actions, 3)

    def test_blind_decisions_score_sell_use_and_continue_actions(self) -> None:
        uniform = [0.0] * DEPTH_BINS
        model = _FakeQModel([0.0, 0.5, 2.0], [uniform, uniform, uniform])
        decision: dict[str, object] = {
            "step": 0,
            "stage": "blind",
            "ante": 1,
            "observation": {},
            "legal_actions": [
                {"index": 0, "key": "sell_joker:0", "action": {"SellJoker": 0}},
                {
                    "index": 1,
                    "key": "use_consumable:0:[0]",
                    "action": {
                        "UseConsumable": {"index": 0, "targets": [0]}
                    },
                },
                {"index": 2, "key": "continue_blind", "action": "ContinueBlind"},
            ],
            "legal_mask": [1, 1, 1],
        }

        scores = _score_q_decision(
            model,  # type: ignore[arg-type]
            decision,
            torch.device("cpu"),
        )

        self.assertEqual(
            [score.key for score in scores],
            ["sell_joker:0", "use_consumable:0:[0]", "continue_blind"],
        )
        self.assertEqual(choose_q_action(scores), 2)
        self.assertEqual(model.scored_actions, 3)

    def test_action_feature_dimension_mismatch_is_rejected(self) -> None:
        model = _FakeQModel([0.0, 0.0, 0.0], [[0.0] * DEPTH_BINS] * 3)
        model.config.action_feature_dim = ACTION_FEATURE_DIM + 1
        with self.assertRaises(ClosedLoopError):
            _score_q_decision(
                model, _q_decision(), torch.device("cpu")  # type: ignore[arg-type]
            )

    def test_real_entity_q_scores_are_in_range(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "entity.pt"
            _save_entity_checkpoint(path)
            model = load_q_model(path, torch.device("cpu"))
        scores = _score_q_decision(
            model, _q_decision(), torch.device("cpu")
        )
        self.assertEqual([score.action_index for score in scores], [0, 1, 2])
        for score in scores:
            self.assertGreaterEqual(score.p_win, 0.0)
            self.assertLessEqual(score.p_win, 1.0)
            self.assertGreaterEqual(score.expected_ante, 1.0)
            self.assertLessEqual(score.expected_ante, 38.0)


class QCliTest(unittest.TestCase):
    def test_default_policy_is_heuristic(self) -> None:
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.policy, "heuristic")
        self.assertIsNone(args.checkpoint)

    def test_q_policy_and_defaults(self) -> None:
        args = build_arg_parser().parse_args(["--policy", "q"])
        self.assertEqual(args.policy, "q")
        self.assertIsNone(args.checkpoint)
        self.assertEqual(args.risk_epsilon, 0.05)

    def test_value_and_q_require_an_explicit_checkpoint(self) -> None:
        for policy in ("value", "q"):
            with self.subTest(policy=policy):
                with self.assertRaisesRegex(
                    ClosedLoopError, "requires an explicit --checkpoint"
                ):
                    _run(build_arg_parser().parse_args(["--policy", policy]))


class DeckStakeCliTest(unittest.TestCase):
    def test_defaults_are_red_and_white(self) -> None:
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.deck, "Red")
        self.assertEqual(args.stake, "White")

    def test_custom_values_pass_through_unchanged(self) -> None:
        args = build_arg_parser().parse_args(
            ["--deck", "b_blue", "--stake", "RED STAKE"]
        )
        self.assertEqual(args.deck, "b_blue")
        self.assertEqual(args.stake, "RED STAKE")

    def test_empty_deck_name_is_rejected_before_spawning(self) -> None:
        with self.assertRaises(ClosedLoopError):
            run_episode(
                env_bin=Path("jimbo-env"),
                config=Path("bench.yaml"),
                seed=1,
                ante_cap=8,
                max_steps=None,
                fixture=None,
                deck="  ",
                select_action=None,
            )


class StartMessageSetupTest(unittest.TestCase):
    def _done(self) -> dict[str, object]:
        return {
            "type": "done",
            "win": True,
            "final_ante": 2,
            "end_reason": "win",
            "steps": 1,
        }

    def test_old_start_messages_default_to_red_and_white(self) -> None:
        episode = _episode_from_messages(
            {"type": "start", "seed": 7}, self._done(), None
        )
        self.assertEqual(episode["seed"], 7)
        self.assertEqual(episode["deck"], "Red")
        self.assertEqual(episode["stake"], "White")

    def test_start_message_deck_and_stake_are_reported(self) -> None:
        episode = _episode_from_messages(
            {
                "type": "start",
                "seed": 7,
                "deck": "Blue",
                "stake": "Red",
            },
            self._done(),
            7,
        )
        self.assertEqual(episode["seed"], 7)
        self.assertEqual(episode["deck"], "Blue")
        self.assertEqual(episode["stake"], "Red")

    def test_null_setup_falls_back_and_non_strings_are_rejected(self) -> None:
        episode = _episode_from_messages(
            {"type": "start", "seed": 7, "deck": None, "stake": None},
            self._done(),
            7,
        )
        self.assertEqual(episode["deck"], "Red")
        self.assertEqual(episode["stake"], "White")

        with self.assertRaises(EpisodeFailure):
            _episode_from_messages(
                {"type": "start", "seed": 7, "deck": 3},
                self._done(),
                7,
            )
        with self.assertRaises(EpisodeFailure):
            _episode_from_messages(
                {"type": "start", "seed": 7, "stake": ""},
                self._done(),
                7,
            )

    def test_final_blind_score_and_target_are_optional(self) -> None:
        done = dict(self._done())
        done["final_score"] = 308.0
        done["final_target"] = 300.0
        episode = _episode_from_messages(
            {"type": "start", "seed": 7}, done, 7
        )
        self.assertEqual(episode["final_score"], 308.0)
        self.assertEqual(episode["final_target"], 300.0)

        invalid = dict(self._done())
        invalid["final_score"] = "low"
        with self.assertRaises(EpisodeFailure):
            _episode_from_messages(
                {"type": "start", "seed": 7}, invalid, 7
            )


class EntityCheckpointTest(unittest.TestCase):
    def test_entity_loader_detects_checkpoint_and_freezes_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "entity.pt"
            source, vocab = _save_entity_checkpoint(path)
            model, loaded_vocab = load_entity_model(
                path, torch.device("cpu")
            )

        self.assertIsNotNone(model)
        assert model is not None  # narrow for type checkers
        self.assertIsInstance(model, EntityTransformer)
        self.assertEqual(loaded_vocab, vocab)
        self.assertIs(model.entity_vocab, loaded_vocab)
        self.assertFalse(model.training)
        self.assertTrue(
            all(not parameter.requires_grad for parameter in model.parameters())
        )
        for key, value in source.state_dict().items():
            torch.testing.assert_close(model.state_dict()[key].cpu(), value.cpu())

    def test_entity_q_model_loader_accepts_entity_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "entity.pt"
            _save_entity_checkpoint(path)
            model = load_q_model(path, torch.device("cpu"))

        self.assertIsInstance(model, EntityTransformer)
        self.assertFalse(model.training)

    def test_entity_q_scores_follow_the_legal_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "entity.pt"
            _save_entity_checkpoint(path)
            model, vocab = load_entity_model(path, torch.device("cpu"))

        assert model is not None
        scores = _score_q_decision(
            model,
            _q_decision([1, 0, 1]),
            torch.device("cpu"),
            vocab=vocab,
        )
        self.assertEqual([score.action_index for score in scores], [0, 2])
        for score in scores:
            self.assertAlmostEqual(score.p_win, 0.5)
            self.assertAlmostEqual(score.expected_ante, 19.5)

    def test_non_entity_checkpoint_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "old.pt"
            torch.save({"model_state": {}, "model_config": {}}, path)
            with self.assertRaisesRegex(
                ClosedLoopError, "not an entity-transformer"
            ):
                load_entity_model(path, torch.device("cpu"))
            with self.assertRaisesRegex(
                ClosedLoopError, "not an entity-transformer"
            ):
                load_q_model(path, torch.device("cpu"))

class DeckCheckpointServingTest(unittest.TestCase):
    def _save_deck_checkpoint(
        self, path: Path
    ) -> tuple[EntityTransformer, EntityVocab]:
        vocab = EntityVocab()
        config = EntityTransformerConfig.from_vocab(
            vocab,
            d_model=16,
            nhead=4,
            layers=1,
            ff=32,
            dropout=0.0,
            deck_context_mode="set_v1",
            deck_summary_tokens=32,
            deck_encoder_layers=1,
            deck_encoder_heads=4,
            deck_signature_version=1,
        )
        torch.manual_seed(0)
        model = EntityTransformer(config)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        model.eval()
        save_checkpoint(path, model=model, vocab=vocab)
        return model, vocab

    def test_loader_uses_the_checkpoints_stored_deck_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "deck.pt"
            source, vocab = self._save_deck_checkpoint(path)
            model = load_q_model(path, torch.device("cpu"))

        self.assertEqual(model.config.deck_context_mode, "set_v1")
        self.assertEqual(model.entity_vocab, vocab)
        deck_keys = [
            key for key in model.state_dict() if key.startswith("deck_")
        ]
        self.assertTrue(deck_keys)
        for key in deck_keys:
            torch.testing.assert_close(
                model.state_dict()[key], source.state_dict()[key]
            )

    def test_set_v1_rejects_a_schema_three_observation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "deck.pt"
            _source, vocab = self._save_deck_checkpoint(path)
            model = load_q_model(path, torch.device("cpu"))

        decision = _q_decision()
        decision["observation"] = {"schema_version": 3}
        with self.assertRaisesRegex(
            ClosedLoopError, "requires observation schema 4"
        ):
            _score_q_decision(
                model,
                decision,
                torch.device("cpu"),
                vocab=vocab,
            )

        decision["observation"] = {
            "schema_version": 4,
            "deck_cards": [
                {
                    "rank": "ace",
                    "suit": "spade",
                    "enhancement": "none",
                    "edition": "base",
                    "seal": "none",
                    "count": 2,
                }
            ],
        }
        scores = _score_q_decision(
            model,
            decision,
            torch.device("cpu"),
            vocab=vocab,
        )
        self.assertEqual(len(scores), 3)


@unittest.skipUnless(os.name == "posix", "fake env needs a POSIX shebang")
class EntitySelectorTest(unittest.TestCase):
    def _write_script(self, directory: Path, name: str, body: str) -> Path:
        script = directory / name
        script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        script.chmod(0o755)
        return script

    def test_entity_q_selector_chooses_without_a_probe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "entity.pt"
            _save_entity_checkpoint(checkpoint)
            model, vocab = load_entity_model(
                checkpoint, torch.device("cpu")
            )
            assert model is not None
            script = self._write_script(
                directory, "fake-entity-q-env", _FAKE_ENTITY_Q_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            select_action = _make_q_selector(
                model,
                torch.device("cpu"),
                risk_epsilon=0.05,
                vocab=vocab,
            )
            episode = run_episode(
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=4,
                fixture=None,
                select_action=select_action,
                supports_probes=False,
            )

        self.assertEqual(episode["win"], True)
        self.assertEqual(episode["steps"], 1)

    def test_entity_value_selector_uses_probes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "entity.pt"
            _save_entity_checkpoint(checkpoint)
            model, vocab = load_entity_model(
                checkpoint, torch.device("cpu")
            )
            assert model is not None
            script = self._write_script(
                directory, "fake-entity-value-env", _FAKE_VALUE_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            select_action = _make_value_selector(
                model,
                torch.device("cpu"),
                risk_epsilon=0.05,
                vocab=vocab,
            )
            episode = run_episode(
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=4,
                fixture=None,
                select_action=select_action,
                supports_probes=True,
            )

        self.assertEqual(episode["win"], True)
        self.assertEqual(episode["steps"], 1)

    def test_run_accepts_an_entity_q_checkpoint_without_a_probe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "entity.pt"
            _save_entity_checkpoint(checkpoint)
            script = self._write_script(
                directory, "fake-entity-q-env", _FAKE_ENTITY_Q_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            code = _run(
                build_arg_parser().parse_args(
                    [
                        "--policy",
                        "q",
                        "--checkpoint",
                        str(checkpoint),
                        "--env-bin",
                        str(script),
                        "--config",
                        str(config),
                        "--device",
                        "cpu",
                        "--seeds",
                        "7",
                        "--ante-cap",
                        "1",
                        "--max-steps",
                        "4",
                    ]
                )
            )

        self.assertEqual(code, 0)

    def test_run_accepts_an_entity_value_checkpoint_with_probes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "entity.pt"
            _save_entity_checkpoint(checkpoint)
            script = self._write_script(
                directory, "fake-entity-value-env", _FAKE_VALUE_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            code = _run(
                build_arg_parser().parse_args(
                    [
                        "--policy",
                        "value",
                        "--checkpoint",
                        str(checkpoint),
                        "--env-bin",
                        str(script),
                        "--config",
                        str(config),
                        "--device",
                        "cpu",
                        "--seeds",
                        "7",
                        "--ante-cap",
                        "1",
                        "--max-steps",
                        "4",
                    ]
                )
            )

        self.assertEqual(code, 0)



class MetricsTest(unittest.TestCase):
    def test_percentile_interpolates(self) -> None:
        values = [4.0, 8.0, 8.0, 10.0]
        self.assertEqual(percentile(values, 0.0), 4.0)
        self.assertEqual(percentile(values, 50.0), 8.0)
        self.assertAlmostEqual(percentile(values, 90.0), 9.4)
        self.assertEqual(percentile(values, 100.0), 10.0)
        self.assertEqual(percentile([3.0], 90.0), 3.0)
        with self.assertRaises(ValueError):
            percentile([], 50.0)

    def test_aggregate_episodes(self) -> None:
        episodes = [
            {
                "seed": 1,
                "win": True,
                "final_ante": 8,
                "end_reason": "win",
                "steps": 10,
            },
            {
                "seed": 2,
                "win": False,
                "final_ante": 8,
                "end_reason": "lose",
                "steps": 20,
            },
            {
                "seed": 3,
                "win": True,
                "final_ante": 10,
                "end_reason": "win",
                "steps": 30,
            },
            {
                "seed": 4,
                "win": False,
                "final_ante": 4,
                "end_reason": "lose",
                "steps": 40,
            },
        ]
        summary = aggregate_episodes(episodes)

        self.assertEqual(summary["episodes"], 4)
        self.assertEqual(summary["wins"], 2)
        self.assertAlmostEqual(summary["win_rate"], 0.5)
        self.assertAlmostEqual(summary["final_ante"]["mean"], 7.5)
        self.assertAlmostEqual(summary["final_ante"]["median"], 8.0)
        self.assertAlmostEqual(summary["final_ante"]["p90"], 9.4)
        self.assertAlmostEqual(summary["final_ante"]["max"], 10.0)
        self.assertAlmostEqual(summary["reach_probability"]["8"], 0.75)
        self.assertAlmostEqual(summary["reach_probability"]["10"], 0.25)
        self.assertAlmostEqual(summary["reach_probability"]["15"], 0.0)
        self.assertAlmostEqual(summary["reach_probability"]["38"], 0.0)
        self.assertAlmostEqual(summary["mean_steps"], 25.0)
        self.assertEqual(summary["end_reasons"], {"lose": 2, "win": 2})

    def test_aggregate_empty_episodes(self) -> None:
        summary = aggregate_episodes([])
        self.assertEqual(summary["episodes"], 0)
        self.assertEqual(summary["wins"], 0)
        self.assertIsNone(summary["win_rate"])
        self.assertIsNone(summary["final_ante"]["mean"])
        self.assertIsNone(summary["final_ante"]["p90"])
        self.assertIsNone(summary["mean_steps"])
        self.assertTrue(
            all(value is None for value in summary["reach_probability"].values())
        )

    def test_seed_tokens_accept_lists_and_hex(self) -> None:
        self.assertEqual(_seed_token("1"), [1])
        self.assertEqual(_seed_token("1,2,3"), [1, 2, 3])
        self.assertEqual(_seed_token("0x10"), [16])
        with self.assertRaises(argparse.ArgumentTypeError):
            _seed_token("")
        with self.assertRaises(argparse.ArgumentTypeError):
            _seed_token("nope")
        with self.assertRaises(argparse.ArgumentTypeError):
            _seed_token("-1")

    def test_resolve_seeds_supports_start_count_and_lists(self) -> None:
        listed = argparse.Namespace(
            seeds=[[1, 2], [3]], seed_count=None, seed_start=1
        )
        self.assertEqual(_resolve_seeds(listed), [1, 2, 3])

        counted = argparse.Namespace(
            seeds=None, seed_count=3, seed_start=5
        )
        self.assertEqual(_resolve_seeds(counted), [5, 6, 7])

        with self.assertRaises(ClosedLoopError):
            _resolve_seeds(
                argparse.Namespace(
                    seeds=[[1]], seed_count=2, seed_start=1
                )
            )


_FAKE_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None})


def ask(step, actions):
    emit({
        "type": "decision",
        "step": step,
        "stage": "shop",
        "ante": 1,
        "observation": {},
        "legal_actions": actions,
        "legal_mask": [1] * len(actions),
        "micro_context": {},
    })
    return json.loads(sys.stdin.readline())["action_index"]


first = ask(0, [
    {"index": 0, "key": "cash_out", "action": "CashOut"},
    {"index": 1, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
])
second = ask(1, [
    {"index": 0, "key": "leave_shop", "action": "LeaveShop"},
])

if (first, second) == (1, 0):
    emit({"type": "done", "win": True, "final_ante": 2,
          "end_reason": "win", "steps": 2})
else:
    sys.stderr.write("unexpected policy responses\n")
    emit({"type": "error", "message": "unexpected policy responses"})
    sys.exit(1)
'''

_FAKE_ERROR_ENV = r'''
import json
import sys

print(json.dumps({"type": "start", "seed": 9, "ante_cap": 1,
                  "policy": "heuristic", "fixture": None}), flush=True)
sys.stderr.write("fake stderr detail\n")
print(json.dumps({"type": "error", "message": "boom"}, separators=(",", ":")),
      flush=True)
sys.exit(1)
'''

_FAKE_MALFORMED_ENV = r'''
import sys

sys.stdout.write("this is not json\n")
sys.stdout.flush()
sys.exit(0)
'''

_FAKE_VALUE_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


def fail(message):
    sys.stderr.write(message + "\n")
    emit({"type": "error", "message": message})
    sys.exit(1)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None})
emit({
    "type": "decision",
    "step": 0,
    "stage": "shop",
    "ante": 1,
    "observation": {},
    "legal_actions": [
        {"index": 0, "key": "cash_out", "action": "CashOut"},
        {"index": 1, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
request = json.loads(sys.stdin.readline())
if request != {"probe": [0, 1]}:
    fail("unexpected probe request: %r" % (request,))

emit({"type": "probes", "probes": [
    {"action_index": 0, "done": True, "stage": "end", "ante": 2,
     "observation": None, "micro_context": None, "win": True,
     "final_ante": 2, "end_reason": "win"},
    {"action_index": 1, "done": False, "stage": "shop", "ante": 1,
     "observation": {}, "micro_context": {}, "win": None,
     "final_ante": None, "end_reason": None},
]})
chosen = json.loads(sys.stdin.readline())
if chosen != {"action_index": 0}:
    fail("unexpected chosen action: %r" % (chosen,))
emit({"type": "done", "win": True, "final_ante": 2,
      "end_reason": "win", "steps": 1})
'''

_FAKE_BAD_PROBES_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None})
emit({
    "type": "decision",
    "step": 0,
    "stage": "shop",
    "ante": 1,
    "observation": {},
    "legal_actions": [
        {"index": 0, "key": "cash_out", "action": "CashOut"},
        {"index": 1, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
sys.stdin.readline()
emit({"type": "probes", "probes": [
    {"action_index": 0, "done": True, "stage": "end", "ante": 2,
     "observation": None, "micro_context": None, "win": True,
     "final_ante": 2, "end_reason": "win"},
]})
sys.exit(0)
'''


_FAKE_BLIND_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


def fail(message):
    sys.stderr.write(message + "\n")
    emit({"type": "error", "message": message})
    sys.exit(1)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None})
emit({
    "type": "decision",
    "step": 0,
    "stage": "blind",
    "ante": 1,
    "observation": {},
    "legal_actions": [
        {"index": 0, "key": "sell_joker:0", "action": {"SellJoker": 0}},
        {"index": 1, "key": "use_consumable:0:[0]",
         "action": {"UseConsumable": {"index": 0, "targets": [0]}}},
        {"index": 2, "key": "continue_blind", "action": "ContinueBlind"},
    ],
    "legal_mask": [1, 1, 1],
    "micro_context": {},
})
request = json.loads(sys.stdin.readline())
if request != {"action_index": 2}:
    fail("unexpected blind response: %r" % (request,))
emit({"type": "done", "win": True, "final_ante": 2,
      "end_reason": "win", "steps": 1})
'''


_FAKE_Q_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


def fail(message):
    sys.stderr.write(message + "\n")
    emit({"type": "error", "message": message})
    sys.exit(1)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None})
emit({
    "type": "decision",
    "step": 0,
    "stage": "shop",
    "ante": 1,
    "observation": {},
    "legal_actions": [
        {"index": 0, "key": "cash_out", "action": "CashOut"},
        {"index": 1, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
request = json.loads(sys.stdin.readline())
if request != {"action_index": 1}:
    fail("unexpected Q response: %r" % (request,))
emit({"type": "done", "win": True, "final_ante": 2,
      "end_reason": "win", "steps": 1})
'''


_FAKE_ENTITY_Q_ENV = r'''
import json
import sys


def emit(message):
    print(json.dumps(message, separators=(",", ":")), flush=True)


def fail(message):
    sys.stderr.write(message + "\n")
    emit({"type": "error", "message": message})
    sys.exit(1)


emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "external",
      "fixture": None})
emit({
    "type": "decision",
    "step": 0,
    "stage": "shop",
    "ante": 1,
    "observation": {},
    "legal_actions": [
        {"index": 0, "key": "cash_out", "action": "CashOut"},
        {"index": 1, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
    ],
    "legal_mask": [1, 1],
    "micro_context": {},
})
request = json.loads(sys.stdin.readline())
if request != {"action_index": 0}:
    fail("unexpected entity Q response: %r" % (request,))
emit({"type": "done", "win": True, "final_ante": 2,
      "end_reason": "win", "steps": 1})
'''


_ARGV_ENV = r'''
import json
import os
import sys

with open(os.environ["CLOSED_LOOP_ARGV_LOG"], "w", encoding="utf-8") as handle:
    json.dump(sys.argv[1:], handle)

emit = lambda message: print(
    json.dumps(message, separators=(",", ":")), flush=True
)

emit({"type": "start", "seed": 7, "ante_cap": 1, "policy": "heuristic",
      "fixture": None, "deck": "Blue", "stake": "Red"})
emit({"type": "done", "win": True, "final_ante": 2,
      "end_reason": "win", "steps": 1})
'''


@unittest.skipUnless(os.name == "posix", "fake env needs a POSIX shebang")
class ProtocolTest(unittest.TestCase):
    def _write_script(self, directory: Path, name: str, body: str) -> Path:
        script = directory / name
        script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        script.chmod(0o755)
        return script

    def test_external_round_trip_uses_returned_indices(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            script = self._write_script(directory, "fake-env", _FAKE_ENV)
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            steps: list[int] = []

            def select_action(decision: dict[str, object]) -> int:
                step = int(decision["step"])
                steps.append(step)
                return 1 if step == 0 else 0

            episode = run_episode(
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=4,
                fixture=None,
                select_action=select_action,
            )

            self.assertEqual(steps, [0, 1])
            self.assertEqual(
                episode,
                {
                    "seed": 7,
                    "deck": "Red",
                    "stake": "White",
                    "win": True,
                    "final_ante": 2,
                    "end_reason": "win",
                    "steps": 2,
                },
            )

    def test_value_mode_probes_all_actions_then_chooses(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            script = self._write_script(
                directory, "fake-value-env", _FAKE_VALUE_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            model, vocab = _save_entity_checkpoint(directory / "entity.pt")
            select_action = _make_value_selector(
                model,
                torch.device("cpu"),
                risk_epsilon=0.05,
                vocab=vocab,
            )
            episode = run_episode(
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=4,
                fixture=None,
                select_action=select_action,
                supports_probes=True,
            )

            self.assertEqual(
                episode,
                {
                    "seed": 7,
                    "deck": "Red",
                    "stake": "White",
                    "win": True,
                    "final_ante": 2,
                    "end_reason": "win",
                    "steps": 1,
                },
            )

    def test_blind_decision_is_offered_to_the_external_policy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            script = self._write_script(
                directory, "fake-blind-env", _FAKE_BLIND_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            seen: list[tuple[str, list[str]]] = []

            def select_action(decision: dict[str, object]) -> int:
                legal = decision["legal_actions"]
                assert isinstance(legal, list)
                seen.append(
                    (
                        str(decision["stage"]),
                        [str(entry["key"]) for entry in legal],
                    )
                )
                return len(legal) - 1

            episode = run_episode(
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=4,
                fixture=None,
                select_action=select_action,
            )

            self.assertEqual(
                seen,
                [
                    (
                        "blind",
                        [
                            "sell_joker:0",
                            "use_consumable:0:[0]",
                            "continue_blind",
                        ],
                    )
                ],
            )
            self.assertTrue(episode["win"])
            self.assertEqual(episode["end_reason"], "win")

    def test_q_mode_chooses_without_a_probe_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            script = self._write_script(
                directory, "fake-q-env", _FAKE_Q_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            uniform = [0.0] * DEPTH_BINS
            model = _FakeQModel([0.0, 2.0], [uniform, uniform])
            select_action = _make_q_selector(
                model,  # type: ignore[arg-type]
                torch.device("cpu"),
                risk_epsilon=0.05,
            )
            episode = run_episode(
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=1,
                max_steps=4,
                fixture=None,
                select_action=select_action,
                supports_probes=False,
            )

            self.assertEqual(model.scored_actions, 2)
            self.assertEqual(
                episode,
                {
                    "seed": 7,
                    "deck": "Red",
                    "stake": "White",
                    "win": True,
                    "final_ante": 2,
                    "end_reason": "win",
                    "steps": 1,
                },
            )

    def test_value_mode_rejects_a_probe_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            script = self._write_script(
                directory, "fake-bad-probes-env", _FAKE_BAD_PROBES_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            model, vocab = _save_entity_checkpoint(directory / "entity.pt")
            select_action = _make_value_selector(
                model,
                torch.device("cpu"),
                risk_epsilon=0.05,
                vocab=vocab,
            )

            with self.assertRaises(EpisodeFailure) as caught:
                run_episode(
                    env_bin=script,
                    config=config,
                    seed=7,
                    ante_cap=1,
                    max_steps=4,
                    fixture=None,
                    select_action=select_action,
                    supports_probes=True,
                )

            self.assertIn("1 entries", str(caught.exception))
            self.assertIn("2 requested", str(caught.exception))

    def test_error_message_and_stderr_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            script = self._write_script(
                directory, "fake-error-env", _FAKE_ERROR_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            with self.assertRaises(EpisodeFailure) as caught:
                run_episode(
                    env_bin=script,
                    config=config,
                    seed=9,
                    ante_cap=1,
                    max_steps=None,
                    fixture=None,
                    select_action=None,
                )

            self.assertIn("boom", str(caught.exception))
            self.assertIn("fake stderr detail", caught.exception.stderr_tail)

    def test_malformed_json_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            script = self._write_script(
                directory, "fake-malformed-env", _FAKE_MALFORMED_ENV
            )
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")

            with self.assertRaises(EpisodeFailure) as caught:
                run_episode(
                    env_bin=script,
                    config=config,
                    seed=9,
                    ante_cap=1,
                    max_steps=None,
                    fixture=None,
                    select_action=None,
                )

            self.assertIn("malformed JSON", str(caught.exception))


@unittest.skipUnless(os.name == "posix", "fake env needs a POSIX shebang")
class EnvCommandTest(unittest.TestCase):
    def _write_script(self, directory: Path, name: str, body: str) -> Path:
        script = directory / name
        script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        script.chmod(0o755)
        return script

    def _capture_command(
        self, fixture: Path | None, **kwargs: str
    ) -> list[str]:
        """Run the argv-recording fake env and return its command line."""

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            script = self._write_script(directory, "fake-argv-env", _ARGV_ENV)
            config = directory / "bench.yaml"
            config.write_text("micro: {}\n", encoding="utf-8")
            log = directory / "argv.json"
            with mock.patch.dict(
                os.environ, {"CLOSED_LOOP_ARGV_LOG": str(log)}
            ):
                episode = run_episode(
                    env_bin=script,
                    config=config,
                    seed=7,
                    ante_cap=1,
                    max_steps=None,
                    fixture=fixture,
                    select_action=None,
                    **kwargs,
                )
            command = json.loads(log.read_text(encoding="utf-8"))

        # The fake env always reports Blue/Red, so the episode result follows
        # the start message rather than the requested flags.
        self.assertEqual(episode["seed"], 7)
        self.assertEqual(episode["deck"], "Blue")
        self.assertEqual(episode["stake"], "Red")
        self.assertTrue(episode["win"])
        return command

    @staticmethod
    def _flag_value(command: list[str], flag: str) -> str:
        return command[command.index(flag) + 1]

    def test_generated_runs_pass_the_requested_deck_and_stake(self) -> None:
        command = self._capture_command(None, deck="Blue", stake="Red")
        self.assertEqual(self._flag_value(command, "--deck"), "Blue")
        self.assertEqual(self._flag_value(command, "--stake"), "Red")

    def test_generated_runs_default_to_red_and_white(self) -> None:
        command = self._capture_command(None)
        self.assertEqual(self._flag_value(command, "--deck"), "Red")
        self.assertEqual(self._flag_value(command, "--stake"), "White")

    def test_fixture_runs_do_not_pass_deck_or_stake(self) -> None:
        command = self._capture_command(Path("test_fixture.json"))
        self.assertIn("--fixture", command)
        self.assertNotIn("--deck", command)
        self.assertNotIn("--stake", command)




# --- weighted survival scoring and selection --------------------------------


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


def _survival_checkpoint(
    path: Path,
) -> tuple[EntityTransformer, EntityVocab]:
    """Write a tiny survival checkpoint with a known per-horizon bias."""

    vocab = EntityVocab()
    config = EntityTransformerConfig.from_vocab(
        vocab,
        d_model=16,
        nhead=4,
        layers=1,
        ff=32,
        dropout=0.0,
        q_survival_mode="survival_v1",
    )
    torch.manual_seed(0)
    model = EntityTransformer(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.q_survival_head.bias.copy_(
            torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0])
        )
    model.eval()
    save_checkpoint(path, model=model, vocab=vocab)
    return model, vocab


class ChooseQActionSurvivalTest(unittest.TestCase):
    def test_survival_max_ignores_p_win_and_depth(self) -> None:
        scores = [
            QActionScore(0, "cash_out", 0.99, 30.0, None, 0.2),
            QActionScore(1, "leave_shop", 0.10, 2.0, None, 0.9),
        ]
        self.assertEqual(
            choose_q_action(scores, risk_epsilon=0.05, q_head="survival"),
            1,
        )

    def test_survival_ties_choose_the_lower_action_index(self) -> None:
        scores = [
            QActionScore(2, "leave_shop", 0.10, 2.0, None, 0.75),
            QActionScore(1, "buy_joker:0", 0.90, 30.0, None, 0.75),
        ]
        self.assertEqual(
            choose_q_action(scores, risk_epsilon=0.0, q_head="survival"),
            1,
        )

    def test_missing_survival_scores_raise(self) -> None:
        scores = [QActionScore(0, "cash_out", 0.50, 3.0)]
        with self.assertRaisesRegex(ValueError, "requires survival_score"):
            choose_q_action(scores, q_head="survival")

    def test_non_finite_survival_scores_raise(self) -> None:
        scores = [
            QActionScore(0, "cash_out", 0.50, 3.0, None, float("nan"))
        ]
        with self.assertRaisesRegex(ValueError, "survival_score must be"):
            choose_q_action(scores, q_head="survival")

    def test_unknown_head_is_rejected(self) -> None:
        scores = [QActionScore(0, "cash_out", 0.50, 3.0)]
        with self.assertRaises(ValueError):
            choose_q_action(scores, q_head="depth")


class QSurvivalScoringTest(unittest.TestCase):
    def test_fake_model_rows_follow_the_shared_weighted_score(self) -> None:
        # Two actions: A favours A5, B favours A8.
        action_a = [0.0, 0.0, 0.0, 0.0, math.log(9.0), 0.0, 0.0, math.log(1 / 9)]
        action_b = [0.0, 0.0, 0.0, 0.0, math.log(1 / 9), 0.0, 0.0, math.log(9.0)]
        uniform = [0.0] * DEPTH_BINS
        model = _FakeQModel(
            [0.0, 0.0, 0.0],
            [uniform, uniform, uniform],
            survival_logits=[action_a, action_b, action_b],
        )

        scores = _score_q_decision(
            model,  # type: ignore[arg-type]
            _q_decision([1, 0, 1]),
            torch.device("cpu"),
            cleared=0,
        )
        self.assertEqual([score.action_index for score in scores], [0, 2])
        for score in scores:
            self.assertIsNotNone(score.survival_score)
        probabilities = [1.0 / (1.0 + math.exp(-value)) for value in action_a]
        expected = _manual_weighted_score(
            probabilities,
            cleared=0,
            weights=DEFAULT_POLICY_WEIGHTS,
        )
        self.assertAlmostEqual(scores[0].survival_score, expected, places=6)

        late = _score_q_decision(
            model,  # type: ignore[arg-type]
            _q_decision([1, 0, 1]),
            torch.device("cpu"),
            cleared=5,
        )
        self.assertGreater(late[1].survival_score, late[0].survival_score)

    def test_real_survival_model_matches_online_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "entity.pt"
            _survival_checkpoint(path)
            model = load_q_model(path, torch.device("cpu"))

        decision = _q_decision()
        decision["observation"] = {"stage": "shop", "ante": 3}
        scores = _score_q_decision(
            model,
            decision,
            torch.device("cpu"),
            cleared=3,
        )

        vocab = model.entity_vocab
        self.assertIsInstance(vocab, EntityVocab)
        tokens = tokenize_observation(decision["observation"], vocab)
        rows = tuple(
            encode_action(entry)
            for entry in decision["legal_actions"]
        )
        values = q_survival_values(
            model,
            tokens,
            rows,
            cleared=3,
            policy_weights=DEFAULT_POLICY_WEIGHTS,
            device=torch.device("cpu"),
        )
        for score in scores:
            self.assertIsNotNone(score.survival_score)
            self.assertAlmostEqual(
                score.survival_score,
                values[score.action_index],
                places=6,
            )

        # Zeroed horizons except A8: the masked weighted mean of the sigmoid
        # row with default weights at cleared=3.
        a8 = 1.0 / (1.0 + math.exp(-6.0))
        probabilities = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, a8]
        expected = _manual_weighted_score(
            probabilities,
            cleared=3,
            weights=DEFAULT_POLICY_WEIGHTS,
        )
        for score in scores:
            self.assertAlmostEqual(score.survival_score, expected, places=6)

    def test_displayed_ante_supplies_the_default_cleared_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "entity.pt"
            _survival_checkpoint(path)
            model = load_q_model(path, torch.device("cpu"))

        decision = _q_decision()
        decision["observation"] = {"stage": "shop", "ante": 6}
        derived = _score_q_decision(
            model, decision, torch.device("cpu")
        )
        explicit = _score_q_decision(
            model,
            decision,
            torch.device("cpu"),
            cleared=5,
            policy_weights=DEFAULT_POLICY_WEIGHTS,
        )
        self.assertEqual(
            [score.survival_score for score in derived],
            [score.survival_score for score in explicit],
        )

    def test_legacy_model_leaves_survival_scores_unset(self) -> None:
        model = _FakeQModel(
            [0.0, 1.0, -2.0],
            [[0.0] * DEPTH_BINS] * 3,
        )
        scores = _score_q_decision(
            model, _q_decision(), torch.device("cpu")  # type: ignore[arg-type]
        )
        self.assertTrue(
            all(score.survival_score is None for score in scores)
        )


class QSelectorClearedTrackingTest(unittest.TestCase):
    def test_selector_keeps_cleared_monotone_and_forwards_weights(
        self,
    ) -> None:
        model = _FakeQModel(
            [0.0, 1.0, -2.0],
            [[0.0] * DEPTH_BINS] * 3,
            survival_logits=[
                [0.0] * 8,
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0],
                [0.0] * 8,
            ],
        )
        scores = [
            QActionScore(0, "cash_out", 0.5, 5.0, None, 0.2),
            QActionScore(1, "buy_joker:0", 0.5, 5.0, None, 0.8),
            QActionScore(2, "leave_shop", 0.5, 5.0, None, 0.1),
        ]
        weights = (0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3)
        selector = _make_q_selector(
            model,  # type: ignore[arg-type]
            torch.device("cpu"),
            risk_epsilon=0.05,
            q_head="survival",
            policy_weights=weights,
        )
        later = dict(_q_decision())
        later["observation"] = {"stage": "shop", "ante": 3}
        lowered = dict(_q_decision())
        lowered["observation"] = {"stage": "shop", "ante": 1}

        with mock.patch(
            "jimbo_rl.closed_loop._score_q_decision",
            return_value=scores,
        ) as scorer:
            self.assertEqual(selector(later), 1)
            self.assertEqual(selector(lowered), 1)

        cleared_calls = [
            call.kwargs["cleared"] for call in scorer.call_args_list
        ]
        self.assertEqual(cleared_calls, [2, 2])
        for call in scorer.call_args_list:
            self.assertEqual(call.kwargs["policy_weights"], weights)
            self.assertEqual(call.kwargs["vocab"], model.entity_vocab)


class SurvivalCliTest(unittest.TestCase):
    def test_survival_head_and_default_weights(self) -> None:
        args = build_arg_parser().parse_args(
            ["--policy", "q", "--q-head", "survival"]
        )
        self.assertEqual(args.q_head, "survival")
        self.assertIsNone(args.survival_policy_weights)
        self.assertEqual(
            parse_survival_weights(
                DEFAULT_POLICY_WEIGHTS, name="weights"
            ),
            DEFAULT_POLICY_WEIGHTS,
        )

    def test_invalid_policy_weights_are_rejected_before_spawning(self) -> None:
        with self.assertRaisesRegex(
            ClosedLoopError, "survival-policy-weights"
        ):
            _run(
                build_arg_parser().parse_args(
                    ["--survival-policy-weights", "0.1,0.9"]
                )
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
