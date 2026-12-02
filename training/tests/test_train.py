"""Tests for the pointer policy head, loss, batch encoding, and metrics."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.dataset import DatasetSplit, RunGroup  # noqa: E402
from jimbo_rl.features import FEATURE_DIM  # noqa: E402
from jimbo_rl.policy import ACTION_FEATURE_DIM  # noqa: E402

try:  # Torch is optional in this environment.
    import torch
    from torch.utils.data import DataLoader

    _HAS_TORCH = True
except Exception:  # pragma: no cover - depends on the host environment
    _HAS_TORCH = False

if _HAS_TORCH:
    from jimbo_rl.model import ValueNet, ValueNetConfig  # noqa: E402
    from jimbo_rl.train import (  # noqa: E402
        EncodedData,
        TransitionDataset,
        _empty_encoded,
        batch_loss,
        compute_policy_metrics,
        compute_q_metrics,
        encode_runs,
        load_checkpoint,
        load_model_weights,
        metrics_to_float,
        missing_q_weights,
        policy_checkpoint_score,
        q_checkpoint_score,
        run_loader,
        save_checkpoint,
    )


class _Obs(dict):
    """Mapping observation that also exposes ``.stage`` like ``Observation``."""

    @property
    def stage(self) -> str:
        return str(self.get("stage", ""))


def _stat(key: str, legal_index: int, utility: float) -> dict[str, object]:
    return {
        "key": key,
        "legal_index": legal_index,
        "trials": 2,
        "mean_final_ante": utility,
        "final_antes": [2, 2],
        "wins": 0,
    }


def _record(
    actions: list[dict[str, object]],
    stats: list[dict[str, object]] | None,
    *,
    chosen_key: str | None = None,
    step: int = 0,
    exploratory: bool = False,
) -> SimpleNamespace:
    search = None
    if stats is not None:
        search = {"stats": stats, "chosen_key": chosen_key, "ante_cap": 8}
    return SimpleNamespace(
        run_id="run-1",
        seed=1,
        step=step,
        stage="shop",
        observation=_Obs(stage="shop", ante_end=8),
        next_observation=None,
        legal_actions=tuple(actions),
        search=search,
        exploratory=exploratory,
    )


def _action(index: int, key: str, action: object) -> dict[str, object]:
    return {"index": index, "key": key, "action": action}


def _run(records: list[SimpleNamespace]) -> RunGroup:
    return RunGroup(
        run_id="run-1",
        seed=1,
        records=tuple(records),
        terminal=None,
        win_label=1,
        depth_label=5,
        depth_label_raw=5,
        depth_label_exact=True,
        end_reason="win",
        labeled=True,
        exclusion_reason=None,
    )


def _policy_runs() -> tuple[RunGroup, RunGroup]:
    actions_two = [
        _action(0, "cash_out", "CashOut"),
        _action(1, "buy_joker:0", {"BuyJoker": 0}),
    ]
    actions_three = [
        _action(0, "cash_out", "CashOut"),
        _action(1, "buy_joker:0", {"BuyJoker": 0}),
        _action(2, "buy_pack:0", {"BuyPack": 0}),
    ]
    with_policy = _run(
        [
            _record(
                actions_two,
                [_stat("cash_out", 0, 1.0), _stat("buy_joker:0", 1, 3.0)],
                chosen_key="cash_out",
                step=0,
            ),
            _record(
                actions_three,
                [
                    _stat("cash_out", 0, 1.0),
                    _stat("buy_joker:0", 1, 2.0),
                    _stat("buy_pack:0", 2, 4.0),
                ],
                chosen_key="buy_joker:0",
                step=1,
            ),
            _record(actions_two, None, step=2),
        ]
    )
    without_policy = _run(
        [
            _record(actions_two, None, step=0),
            _record(actions_two, None, step=1),
        ]
    )
    return with_policy, without_policy


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class ModelPolicyTestCase(unittest.TestCase):
    def test_value_forward_is_unchanged(self) -> None:
        model = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        model.eval()
        features = torch.zeros((2, FEATURE_DIM), dtype=torch.float32)
        win_logits, depth_logits = model(features)
        self.assertEqual(tuple(win_logits.shape), (2,))
        self.assertEqual(tuple(depth_logits.shape), (2, 38))

    def test_forward_with_policy_empty_and_nonempty(self) -> None:
        model = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        model.eval()
        features = torch.zeros((2, FEATURE_DIM), dtype=torch.float32)

        win, depth, logits = model.forward_with_policy(
            features, torch.zeros((2, 0, ACTION_FEATURE_DIM))
        )
        self.assertEqual(tuple(win.shape), (2,))
        self.assertEqual(tuple(depth.shape), (2, 38))
        self.assertEqual(tuple(logits.shape), (2, 0))

        actions = torch.randn((2, 4, ACTION_FEATURE_DIM))
        win, depth, logits = model.forward_with_policy(features, actions)
        self.assertEqual(tuple(logits.shape), (2, 4))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_action_scorer_is_mask_safe_and_padding_independent(self) -> None:
        model = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        model.eval()
        features = torch.zeros((3, FEATURE_DIM), dtype=torch.float32)
        hidden = model.encode(features)

        actions = torch.randn((3, 5, ACTION_FEATURE_DIM))
        mask = torch.zeros((3, 5), dtype=torch.bool)
        mask[:, :2] = True
        logits = model.score_actions(hidden, actions, mask)
        self.assertTrue(bool(torch.isfinite(logits).all()))
        masked = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        self.assertTrue(bool(torch.isfinite(masked).all()))

        padded = actions.clone()
        padded[:, 2:, :] = 1.0e4
        padded_logits = model.score_actions(hidden, padded, mask)
        self.assertTrue(torch.allclose(logits[:, :2], padded_logits[:, :2]))
        self.assertTrue(bool(torch.isfinite(padded_logits[:, :2]).all()))

    def test_q_scorer_empty_and_nonempty(self) -> None:
        model = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        model.eval()
        features = torch.zeros((2, FEATURE_DIM), dtype=torch.float32)
        hidden = model.encode(features)

        empty_win, empty_depth = model.score_q(
            hidden, torch.zeros((2, 0, ACTION_FEATURE_DIM))
        )
        self.assertEqual(tuple(empty_win.shape), (2, 0))
        self.assertEqual(tuple(empty_depth.shape), (2, 0, 38))

        actions = torch.randn((2, 4, ACTION_FEATURE_DIM))
        q_win, q_depth = model.score_q(hidden, actions)
        self.assertEqual(tuple(q_win.shape), (2, 4))
        self.assertEqual(tuple(q_depth.shape), (2, 4, 38))
        self.assertTrue(bool(torch.isfinite(q_win).all()))
        self.assertTrue(bool(torch.isfinite(q_depth).all()))

    def test_config_round_trip_and_old_config_defaults(self) -> None:
        config = ValueNetConfig(
            input_dim=FEATURE_DIM,
            hidden_sizes=(32,),
            dropout=0.0,
            action_feature_dim=ACTION_FEATURE_DIM,
            action_hidden_sizes=(8, 4),
            policy_hidden_sizes=(16,),
            q_hidden_sizes=(32, 16),
        )
        restored = ValueNetConfig.from_dict(config.to_dict())
        self.assertEqual(restored, config)
        self.assertEqual(restored.action_feature_dim, ACTION_FEATURE_DIM)
        self.assertEqual(restored.q_hidden_sizes, (32, 16))

        old = {
            "input_dim": FEATURE_DIM,
            "hidden_sizes": [32],
            "dropout": 0.0,
            "depth_min": 1,
            "depth_max": 38,
        }
        loaded = ValueNetConfig.from_dict(old)
        self.assertEqual(loaded.action_feature_dim, ACTION_FEATURE_DIM)
        self.assertEqual(loaded.action_hidden_sizes, (64, 64))
        self.assertEqual(loaded.policy_hidden_sizes, (128,))
        self.assertEqual(loaded.q_hidden_sizes, (128,))

    def test_invalid_action_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ValueNetConfig(action_feature_dim=0)
        with self.assertRaises(ValueError):
            ValueNetConfig(action_hidden_sizes=())
        with self.assertRaises(ValueError):
            ValueNetConfig(policy_hidden_sizes=(0,))
        with self.assertRaises(ValueError):
            ValueNetConfig(q_hidden_sizes=())
        with self.assertRaises(ValueError):
            ValueNetConfig(q_hidden_sizes=(0,))

    def test_old_checkpoint_state_loads_without_policy_weights(self) -> None:
        source = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        state = {
            key: value
            for key, value in source.state_dict().items()
            if not key.startswith(("action_encoder.", "policy_head."))
        }
        target = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        missing = load_model_weights(target, state)
        self.assertTrue(missing)
        self.assertTrue(
            all(
                key.startswith(("action_encoder.", "policy_head."))
                for key in missing
            )
        )

        unexpected = dict(state)
        unexpected["not_a_real_weight"] = torch.zeros(1)
        with self.assertRaises(ValueError):
            load_model_weights(target, unexpected)

    def test_old_checkpoint_without_q_heads_requires_q_only_in_q_mode(self) -> None:
        source = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        state = {
            key: value
            for key, value in source.state_dict().items()
            if not key.startswith(("q_encoder.", "q_win_head.", "q_depth_head."))
        }

        value_target = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        self.assertEqual(load_model_weights(value_target, state), ())
        self.assertTrue(missing_q_weights(value_target, state))

        q_target = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        with self.assertRaisesRegex(ValueError, "no Q-head weights"):
            load_model_weights(q_target, state, require_q=True)

    def test_checkpoint_config_round_trip_includes_q(self) -> None:
        model = ValueNet(
            input_dim=FEATURE_DIM,
            hidden_sizes=(8,),
            dropout=0.0,
            q_hidden_sizes=(4,),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            save_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                epoch=0,
                train_config={"q_loss_weight": 0.25},
                split=DatasetSplit(train=(), val=(), test=()),
                metrics={},
            )
            checkpoint = load_checkpoint(path)
        self.assertEqual(checkpoint["model_config"]["q_hidden_sizes"], [4])
        self.assertEqual(checkpoint["q_args"], {"q_loss_weight": 0.25})
        restored = ValueNetConfig.from_dict(checkpoint["model_config"])
        self.assertEqual(restored.q_hidden_sizes, (4,))


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class EncodeRunsTestCase(unittest.TestCase):
    def test_padded_policy_tensors(self) -> None:
        with_policy, _ = _policy_runs()
        data = encode_runs([with_policy], policy_min_signal=0.5)

        self.assertIsInstance(data, EncodedData)
        self.assertEqual(len(data), 3)
        self.assertEqual(data.action_count, 3)
        self.assertEqual(
            tuple(data.action_features.shape), (3, 3, ACTION_FEATURE_DIM)
        )
        self.assertEqual(tuple(data.action_mask.shape), (3, 3))
        self.assertEqual(tuple(data.policy_targets.shape), (3, 3))
        self.assertEqual(tuple(data.policy_utilities.shape), (3, 3))
        self.assertEqual(tuple(data.policy_loss_mask.shape), (3,))
        self.assertEqual(tuple(data.policy_chosen.shape), (3,))
        self.assertEqual(tuple(data.policy_best.shape), (3,))

        self.assertEqual(data.policy_loss_mask.tolist(), [True, True, False])
        self.assertEqual(data.action_mask.sum(dim=1).tolist(), [2, 3, 0])
        self.assertEqual(data.policy_chosen.tolist(), [0, 1, -1])
        self.assertEqual(data.policy_best.tolist(), [1, 2, -1])

        for row in range(2):
            self.assertAlmostEqual(
                float(data.policy_targets[row].sum()), 1.0, places=5
            )
        # Padded action slots stay zero and masked.
        self.assertTrue(bool((data.policy_targets[2] == 0).all()))
        self.assertTrue(bool((data.action_features[2] == 0).all()))
        self.assertTrue(bool((data.policy_utilities[2] == 0).all()))
        self.assertFalse(bool(data.action_mask[2].any()))

        # Value tensors are unchanged by the policy fields.
        self.assertEqual(tuple(data.features.shape), (3, FEATURE_DIM))
        self.assertTrue(bool(data.win_mask.all()))
        self.assertTrue(bool(data.depth_mask.all()))

    def test_blind_intent_behavior_target_sets_policy_loss_mask(self) -> None:
        record = SimpleNamespace(
            run_id="run-1",
            seed=1,
            step=0,
            stage="blind",
            observation=_Obs(
                stage="blind",
                ante_end=8,
                discards_left=3,
                hands_left=2,
            ),
            next_observation=None,
            legal_actions=(),
            search=None,
            micro={"intent": {"Farm": {"risk_floor": 0.8}}},
            chosen_action_index=None,
            chosen_action=None,
            exploratory=False,
        )
        data = encode_runs([_run([record])])
        self.assertEqual(data.action_count, 5)
        self.assertEqual(data.policy_loss_mask.tolist(), [True])
        self.assertEqual(data.policy_chosen.tolist(), [1])
        self.assertEqual(data.policy_best.tolist(), [1])
        self.assertAlmostEqual(float(data.policy_targets[0].sum()), 1.0)
        self.assertAlmostEqual(float(data.policy_utilities[0].sum()), 1.0)
        self.assertEqual(tuple(data.action_features.shape), (1, 5, ACTION_FEATURE_DIM))
        self.assertEqual(data.action_mask.sum(dim=1).tolist(), [5])

    def test_macro_behavior_target_sets_policy_loss_mask(self) -> None:
        actions = [
            _action(0, "cash_out", "CashOut"),
            _action(1, "buy_joker:0", {"BuyJoker": 0}),
        ]
        record = _record(actions, None)
        record.chosen_action_index = 1
        data = encode_runs([_run([record])])

        self.assertEqual(data.action_count, 2)
        self.assertEqual(data.policy_loss_mask.tolist(), [True])
        self.assertEqual(data.policy_chosen.tolist(), [1])
        self.assertEqual(data.policy_best.tolist(), [1])
        self.assertEqual(data.policy_targets[0].tolist(), [0.0, 1.0])
        self.assertEqual(data.policy_utilities[0].tolist(), [0.0, 1.0])
        self.assertEqual(data.action_mask.sum(dim=1).tolist(), [2])

    def test_empty_dataset_and_disabled_policy(self) -> None:
        empty = encode_runs([])
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.action_count, 0)
        self.assertEqual(empty.q_action_count, 0)
        self.assertEqual(
            tuple(empty.action_features.shape), (0, 0, ACTION_FEATURE_DIM)
        )
        self.assertEqual(
            tuple(empty.q_action_features.shape), (0, 0, ACTION_FEATURE_DIM)
        )
        self.assertEqual(tuple(empty.q_action_mask.shape), (0, 0))
        self.assertEqual(tuple(empty.q_win_targets.shape), (0, 0))
        self.assertEqual(tuple(empty.q_depth_targets.shape), (0, 0, 38))
        self.assertEqual(tuple(empty.q_loss_mask.shape), (0, 0))
        self.assertIsInstance(empty, EncodedData)
        self.assertEqual(len(_empty_encoded()), 0)

        with_policy, _ = _policy_runs()
        disabled = encode_runs([with_policy], include_policy=False)
        self.assertFalse(bool(disabled.policy_loss_mask.any()))
        self.assertEqual(disabled.action_count, 0)
        # Q targets are independent of policy-target construction.
        self.assertEqual(disabled.q_action_count, 3)
        self.assertEqual(disabled.q_loss_mask.sum(dim=1).tolist(), [2, 3, 0])

    def test_q_tensors_are_padded_and_masked(self) -> None:
        with_policy, _ = _policy_runs()
        data = encode_runs([with_policy], policy_min_signal=0.5)

        self.assertEqual(data.q_action_count, 3)
        self.assertEqual(
            tuple(data.q_action_features.shape), (3, 3, ACTION_FEATURE_DIM)
        )
        self.assertEqual(tuple(data.q_action_mask.shape), (3, 3))
        self.assertEqual(tuple(data.q_win_targets.shape), (3, 3))
        self.assertEqual(tuple(data.q_depth_targets.shape), (3, 3, 38))
        self.assertEqual(tuple(data.q_loss_mask.shape), (3, 3))

        self.assertEqual(data.q_loss_mask.sum(dim=1).tolist(), [2, 3, 0])
        self.assertEqual(data.q_action_mask.sum(dim=1).tolist(), [2, 3, 0])
        self.assertEqual(data.policy_loss_mask.tolist(), [True, True, False])
        for row in range(2):
            self.assertAlmostEqual(
                float(data.q_depth_targets[row].sum(dim=1).max()), 1.0, places=5
            )
        # Behavior-only row has no Q target and all Q padding stays zero.
        self.assertTrue(bool((data.q_loss_mask[2] == 0).all()))
        self.assertTrue(bool((data.q_action_features[2] == 0).all()))
        self.assertTrue(bool((data.q_win_targets[2] == 0).all()))
        self.assertTrue(bool((data.q_depth_targets[2] == 0).all()))

    def test_q_is_attached_when_policy_is_low_signal(self) -> None:
        actions = [
            _action(0, "cash_out", "CashOut"),
            _action(1, "buy_joker:0", {"BuyJoker": 0}),
        ]
        tied_stats = [
            _stat("cash_out", 0, 5.0),
            _stat("buy_joker:0", 1, 5.0),
        ]
        q_only = _record(actions, tied_stats, step=0)
        behavior_only = _record(actions, None, step=1)
        behavior_only.chosen_action_index = 0
        data = encode_runs([_run([q_only, behavior_only])], policy_min_signal=1.0)

        # The tied search row has no policy target but keeps its Q target.
        self.assertEqual(data.policy_loss_mask.tolist(), [False, True])
        self.assertEqual(data.q_loss_mask.sum(dim=1).tolist(), [2, 0])
        self.assertEqual(data.action_count, 2)
        self.assertEqual(data.q_action_count, 2)
        self.assertEqual(data.policy_chosen.tolist(), [-1, 0])
        self.assertEqual(data.q_win_targets[0].tolist(), [0.0, 0.0])

    def test_dataset_item_has_extended_tuple(self) -> None:
        with_policy, _ = _policy_runs()
        data = encode_runs([with_policy], policy_min_signal=0.5)
        item = TransitionDataset(data)[0]
        self.assertEqual(len(item), 18)
        self.assertEqual(tuple(item[0].shape), (FEATURE_DIM,))
        self.assertEqual(tuple(item[6].shape), (3, ACTION_FEATURE_DIM))
        self.assertEqual(tuple(item[13].shape), (3, ACTION_FEATURE_DIM))
        self.assertEqual(tuple(item[14].shape), (3,))
        self.assertEqual(tuple(item[15].shape), (3,))
        self.assertEqual(tuple(item[16].shape), (3, 38))
        self.assertEqual(tuple(item[17].shape), (3,))


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class BatchLossTestCase(unittest.TestCase):
    def _batch(self, data: EncodedData) -> list[torch.Tensor]:
        loader = DataLoader(TransitionDataset(data), batch_size=len(data))
        return next(iter(loader))

    def _model(self) -> ValueNet:
        model = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(16,), dropout=0.0)
        model.eval()
        return model

    def test_policy_loss_is_finite_and_added(self) -> None:
        with_policy, _ = _policy_runs()
        data = encode_runs([with_policy], policy_min_signal=0.5)
        batch = self._batch(data)
        model = self._model()
        pos_weight = torch.tensor([1.0])

        loss, components = batch_loss(
            model,
            batch,
            pos_weight=pos_weight,
            depth_loss_weight=1.0,
            policy_weight=0.5,
            q_loss_weight=0.0,
        )
        self.assertTrue(math.isfinite(float(loss.detach())))
        self.assertIn("policy_loss", components)
        self.assertEqual(components["policy_count"], 2.0)
        expected = (
            components["win_loss"]
            + components["depth_loss"]
            + 0.5 * components["policy_loss"]
        )
        self.assertAlmostEqual(float(loss.detach()), expected, places=5)

    def test_zero_policy_weight_matches_value_only(self) -> None:
        with_policy, _ = _policy_runs()
        data = encode_runs([with_policy], policy_min_signal=0.5)
        batch = self._batch(data)
        model = self._model()
        pos_weight = torch.tensor([1.0])

        loss, components = batch_loss(
            model,
            batch,
            pos_weight=pos_weight,
            depth_loss_weight=0.5,
            policy_weight=0.0,
            q_loss_weight=0.0,
        )
        self.assertEqual(components["policy_loss"], 0.0)
        value_only = components["win_loss"] + 0.5 * components["depth_loss"]
        self.assertAlmostEqual(float(loss.detach()), value_only, places=5)

    def test_no_policy_samples_does_not_nan(self) -> None:
        _, without_policy = _policy_runs()
        data = encode_runs([without_policy])
        self.assertEqual(data.action_count, 0)
        batch = self._batch(data)
        model = self._model()

        loss, components = batch_loss(
            model,
            batch,
            pos_weight=torch.tensor([1.0]),
            depth_loss_weight=1.0,
            policy_weight=0.5,
        )
        self.assertTrue(math.isfinite(float(loss.detach())))
        self.assertEqual(components["policy_loss"], 0.0)
        self.assertEqual(components["policy_count"], 0.0)
        self.assertEqual(components["q_loss"], 0.0)
        self.assertEqual(components["q_count"], 0.0)

    def test_q_loss_is_finite_and_added(self) -> None:
        with_policy, _ = _policy_runs()
        data = encode_runs([with_policy], policy_min_signal=0.5)
        batch = self._batch(data)
        model = self._model()

        loss, components = batch_loss(
            model,
            batch,
            pos_weight=torch.tensor([1.0]),
            depth_loss_weight=1.0,
            policy_weight=0.0,
            q_loss_weight=0.5,
        )
        self.assertTrue(math.isfinite(float(loss.detach())))
        self.assertTrue(math.isfinite(components["q_loss"]))
        self.assertTrue(math.isfinite(components["q_win_loss"]))
        self.assertTrue(math.isfinite(components["q_depth_loss"]))
        self.assertEqual(components["q_count"], 5.0)
        self.assertAlmostEqual(
            components["q_loss"],
            components["q_win_loss"] + components["q_depth_loss"],
            places=5,
        )
        expected = (
            components["win_loss"]
            + components["depth_loss"]
            + 0.5 * components["q_loss"]
        )
        self.assertAlmostEqual(float(loss.detach()), expected, places=5)

    def test_zero_q_loss_weight_matches_value_and_policy_only(self) -> None:
        with_policy, _ = _policy_runs()
        data = encode_runs([with_policy], policy_min_signal=0.5)
        batch = self._batch(data)
        model = self._model()

        loss, components = batch_loss(
            model,
            batch,
            pos_weight=torch.tensor([1.0]),
            depth_loss_weight=1.0,
            policy_weight=0.5,
            q_loss_weight=0.0,
        )
        self.assertEqual(components["q_loss"], 0.0)
        self.assertEqual(components["q_win_loss"], 0.0)
        self.assertEqual(components["q_depth_loss"], 0.0)
        self.assertEqual(components["q_count"], 5.0)
        expected = (
            components["win_loss"]
            + components["depth_loss"]
            + 0.5 * components["policy_loss"]
        )
        self.assertAlmostEqual(float(loss.detach()), expected, places=5)

    def test_run_loader_merges_policy_metrics(self) -> None:
        with_policy, _ = _policy_runs()
        data = encode_runs([with_policy], policy_min_signal=0.5)
        loader = DataLoader(TransitionDataset(data), batch_size=2)
        metrics, components = run_loader(
            self._model(),
            loader,
            device=torch.device("cpu"),
            pos_weight=torch.tensor([1.0]),
            depth_loss_weight=1.0,
            policy_weight=0.5,
        )
        self.assertIn("policy", metrics)
        self.assertEqual(metrics["policy"]["count"], 2)
        self.assertIn("q", metrics)
        self.assertEqual(metrics["q"]["count"], 2)
        self.assertIsNotNone(metrics["q"]["top1"])
        flattened = metrics_to_float(metrics)
        self.assertIn("policy_count", flattened)
        self.assertIn("policy_top1_best", flattened)
        self.assertIn("q_count", flattened)
        self.assertIn("q_top1", flattened)
        self.assertTrue(math.isfinite(components["loss"]))

    def test_run_loader_without_q_targets_is_finite(self) -> None:
        _, without_policy = _policy_runs()
        data = encode_runs([without_policy])
        self.assertEqual(data.q_action_count, 0)
        loader = DataLoader(TransitionDataset(data), batch_size=2)
        metrics, components = run_loader(
            self._model(),
            loader,
            device=torch.device("cpu"),
            pos_weight=torch.tensor([1.0]),
            depth_loss_weight=1.0,
            policy_weight=0.5,
            q_loss_weight=0.5,
        )
        self.assertEqual(metrics["q"]["count"], 0)
        self.assertIsNone(metrics["q"]["top1"])
        self.assertIsNone(metrics["q"]["mean_regret"])
        self.assertTrue(math.isfinite(components["loss"]))


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class PolicyMetricsTestCase(unittest.TestCase):
    def test_ranking_metrics(self) -> None:
        logits = torch.tensor(
            [[0.0, 2.0, 1.0], [0.0, 1.0, 2.0], [5.0, 0.0, 0.0]]
        )
        mask = torch.tensor(
            [[True, True, True], [True, True, True], [True, True, False]]
        )
        loss_mask = torch.tensor([True, True, False])
        utilities = torch.tensor([[1.0, 3.0, 2.0], [1.0, 2.0, 1.0], [0, 0, 0]])
        chosen = torch.tensor([1, -1, 0])
        best = torch.tensor([1, 1, 0])

        metrics = compute_policy_metrics(
            logits, mask, loss_mask, utilities, chosen, best
        )
        self.assertEqual(metrics["count"], 2)
        self.assertEqual(metrics["top1_search"], 1.0)
        self.assertAlmostEqual(metrics["top1_best"], 0.5)
        self.assertAlmostEqual(metrics["ndcg_at_1"], 0.5)
        self.assertAlmostEqual(metrics["mean_regret"], 0.5)

    def test_undefined_metrics_are_none(self) -> None:
        metrics = compute_policy_metrics(
            torch.zeros((2, 2)),
            torch.zeros((2, 2), dtype=torch.bool),
            torch.zeros((2,), dtype=torch.bool),
            torch.zeros((2, 2)),
            torch.tensor([-1, -1]),
            torch.tensor([-1, -1]),
        )
        self.assertEqual(metrics["count"], 0)
        for key in ("top1_search", "top1_best", "ndcg_at_1", "mean_regret"):
            self.assertIsNone(metrics[key])

    def test_chosen_minus_one_is_ignored_for_search(self) -> None:
        metrics = compute_policy_metrics(
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([[True, True]]),
            torch.tensor([True]),
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([-1]),
            torch.tensor([1]),
        )
        self.assertEqual(metrics["count"], 1)
        self.assertIsNone(metrics["top1_search"])
        self.assertEqual(metrics["top1_best"], 1.0)
        self.assertEqual(metrics["mean_regret"], 0.0)


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class QMetricsTestCase(unittest.TestCase):
    def test_ranking_uses_masks_and_expected_depth_tie_break(self) -> None:
        q_win_logits = torch.tensor(
            [[2.0, 0.0, 100.0], [2.0, 0.0, 100.0], [0.0, 0.0, 100.0]]
        )
        q_win_targets = torch.tensor(
            [[0.9, 0.1, 1.0], [0.2, 0.5, 1.0], [0.5, 0.5, 1.0]]
        )
        q_depth_logits = torch.zeros((3, 3, 38))
        q_depth_logits[2, 0, 0] = 1.0
        q_depth_logits[2, 1, 10] = 1.0
        q_depth_targets = torch.zeros((3, 3, 38))
        q_depth_targets[2, 0, 0] = 1.0
        q_depth_targets[2, 1, 10] = 1.0
        mask = torch.tensor(
            [[True, True, False], [True, True, False], [True, True, False]]
        )

        metrics = compute_q_metrics(
            q_win_logits,
            q_depth_logits,
            q_win_targets,
            q_depth_targets,
            mask,
        )
        self.assertEqual(metrics["count"], 3)
        self.assertAlmostEqual(metrics["top1"], 2 / 3)
        self.assertAlmostEqual(metrics["mean_regret"], 0.1)

    def test_undefined_metrics_are_none(self) -> None:
        metrics = compute_q_metrics(
            torch.zeros((2, 2)),
            torch.zeros((2, 2, 38)),
            torch.zeros((2, 2)),
            torch.zeros((2, 2, 38)),
            torch.zeros((2, 2), dtype=torch.bool),
        )
        self.assertEqual(metrics["count"], 0)
        self.assertIsNone(metrics["top1"])
        self.assertIsNone(metrics["mean_regret"])


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class PolicyCheckpointSelectionTestCase(unittest.TestCase):
    def test_no_policy_rows_returns_none(self) -> None:
        self.assertIsNone(
            policy_checkpoint_score(
                {"count": 0, "top1_search": None, "mean_regret": None}
            )
        )
        self.assertIsNone(policy_checkpoint_score({"policy": {"count": 0}}))
        self.assertIsNone(policy_checkpoint_score({}))

    def test_higher_top1_wins(self) -> None:
        lower = policy_checkpoint_score(
            {"count": 4, "top1_search": 0.25, "mean_regret": 0.1}
        )
        higher = policy_checkpoint_score(
            {"count": 4, "top1_search": 0.50, "mean_regret": 0.9}
        )
        self.assertIsNotNone(lower)
        self.assertIsNotNone(higher)
        self.assertGreater(higher, lower)

    def test_equal_top1_lower_regret_wins(self) -> None:
        better = policy_checkpoint_score(
            {"count": 4, "top1_search": 0.5, "mean_regret": 0.2}
        )
        worse = policy_checkpoint_score(
            {"count": 4, "top1_search": 0.5, "mean_regret": 0.4}
        )
        self.assertIsNotNone(better)
        self.assertIsNotNone(worse)
        self.assertGreater(better, worse)
        # A full tie compares equal, so an order-preserving selector keeps the
        # earliest epoch.
        tie = policy_checkpoint_score(
            {"count": 4, "top1_search": 0.5, "mean_regret": 0.2}
        )
        self.assertEqual(better, tie)

    def test_non_finite_metrics_are_ignored(self) -> None:
        # A non-finite primary metric makes the epoch ineligible.
        for top1 in (math.nan, math.inf, -math.inf):
            self.assertIsNone(
                policy_checkpoint_score(
                    {"count": 3, "top1_search": top1, "mean_regret": 0.1}
                )
            )
        self.assertIsNone(
            policy_checkpoint_score(
                {"count": math.nan, "top1_search": 0.5, "mean_regret": 0.1}
            )
        )
        # A non-finite regret is ignored for the tie-break and ranks last, but
        # it does not disqualify an otherwise valid top-1 score.
        finite = policy_checkpoint_score(
            {"count": 3, "top1_search": 0.5, "mean_regret": 0.4}
        )
        non_finite = policy_checkpoint_score(
            {"count": 3, "top1_search": 0.5, "mean_regret": math.nan}
        )
        self.assertIsNotNone(finite)
        self.assertIsNotNone(non_finite)
        self.assertGreater(finite, non_finite)


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class QCheckpointSelectionTestCase(unittest.TestCase):
    def test_no_q_rows_returns_none(self) -> None:
        self.assertIsNone(
            q_checkpoint_score(
                {"count": 0, "top1": None, "mean_regret": None}
            )
        )
        self.assertIsNone(q_checkpoint_score({"q": {"count": 0}}))
        self.assertIsNone(q_checkpoint_score({}))

    def test_higher_top1_wins(self) -> None:
        lower = q_checkpoint_score(
            {"count": 4, "top1": 0.25, "mean_regret": 0.1}
        )
        higher = q_checkpoint_score(
            {"count": 4, "top1": 0.50, "mean_regret": 0.9}
        )
        self.assertIsNotNone(lower)
        self.assertIsNotNone(higher)
        self.assertGreater(higher, lower)

    def test_equal_top1_lower_regret_wins(self) -> None:
        better = q_checkpoint_score(
            {"count": 4, "top1": 0.5, "mean_regret": 0.2}
        )
        worse = q_checkpoint_score(
            {"count": 4, "top1": 0.5, "mean_regret": 0.4}
        )
        self.assertIsNotNone(better)
        self.assertIsNotNone(worse)
        self.assertGreater(better, worse)

    def test_non_finite_metrics_are_ignored(self) -> None:
        for top1 in (math.nan, math.inf, -math.inf):
            self.assertIsNone(
                q_checkpoint_score(
                    {"count": 3, "top1": top1, "mean_regret": 0.1}
                )
            )
        finite = q_checkpoint_score(
            {"count": 3, "top1": 0.5, "mean_regret": 0.4}
        )
        non_finite = q_checkpoint_score(
            {"count": 3, "top1": 0.5, "mean_regret": math.nan}
        )
        self.assertIsNotNone(finite)
        self.assertIsNotNone(non_finite)
        self.assertGreater(finite, non_finite)


if __name__ == "__main__":
    unittest.main()
