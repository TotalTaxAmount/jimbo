"""Tests for the value-based online RL helpers (skipped without PyTorch)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover - depends on the host environment
    _HAS_TORCH = False

if _HAS_TORCH:
    from jimbo_rl.dataset import load_runs  # noqa: E402
    from jimbo_rl.entities import EntityVocab, tokenize_observation  # noqa: E402
    from jimbo_rl.entity_transformer import (  # noqa: E402
        EntityTransformer,
        EntityTransformerConfig,
    )
    from jimbo_rl.train_entity import collect_samples  # noqa: E402
    from jimbo_rl.value_rl import (  # noqa: E402
        ValueLearner,
        ValueReplay,
        ValueSample,
        improves_on_best,
        set_train_scope,
        value_samples_for_episode,
    )

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


@unittest.skipUnless(_HAS_TORCH, "PyTorch is unavailable")
class ValueRLTests(unittest.TestCase):
    def test_value_targets_for_win_loss_and_step_cap(self) -> None:
        states = [object(), object()]
        win = value_samples_for_episode(
            states, {"win": True, "final_ante": 8, "end_reason": "win"}
        )
        self.assertEqual([sample.win_target for sample in win], [1.0, 1.0])
        self.assertTrue(all(sample.win_mask for sample in win))
        self.assertEqual([sample.depth_target for sample in win], [7, 7])

        loss = value_samples_for_episode(
            states, {"win": False, "final_ante": 5, "end_reason": "lose"}
        )
        self.assertEqual([sample.win_target for sample in loss], [0.0, 0.0])
        self.assertTrue(all(sample.win_mask for sample in loss))
        self.assertEqual([sample.depth_target for sample in loss], [4, 4])

        capped = value_samples_for_episode(
            states, {"win": False, "final_ante": 3, "end_reason": "step_cap"}
        )
        self.assertFalse(any(sample.win_mask for sample in capped))
        self.assertEqual([sample.depth_target for sample in capped], [2, 2])

        clamped = value_samples_for_episode(
            [object()], {"win": False, "final_ante": 99, "end_reason": "lose"}
        )
        self.assertEqual(clamped[0].depth_target, 37)

    def test_value_replay_and_best_selection(self) -> None:
        replay = ValueReplay(2)
        self.assertEqual(len(replay), 0)
        sample = ValueSample(
            observation=object(),
            win_target=1.0,
            win_mask=True,
            depth_target=3,
        )
        replay.add_many([sample, sample, sample])
        self.assertEqual(len(replay), 2)
        self.assertEqual(len(replay.sample(3)), 3)

        self.assertTrue(improves_on_best(
            {"valid": True, "wins": 1, "mean_final_ante": 2.0}, None
        ))
        self.assertTrue(improves_on_best(
            {"valid": True, "wins": 1, "mean_final_ante": 2.1},
            {"valid": True, "wins": 1, "mean_final_ante": 2.0},
        ))
        self.assertFalse(improves_on_best(
            {"valid": True, "wins": 0, "mean_final_ante": 9.0},
            {"valid": True, "wins": 1, "mean_final_ante": 2.0},
        ))
        self.assertFalse(improves_on_best(
            {"valid": False, "wins": 2, "mean_final_ante": 9.0},
            {"valid": True, "wins": 1, "mean_final_ante": 2.0},
        ))

    def test_train_step_and_frozen_trunk(self) -> None:
        build = load_runs([FIXTURE])
        vocab = EntityVocab.from_runs(build.runs)
        samples = collect_samples(build.runs)
        value_samples = [
            ValueSample(
                observation=tokenize_observation(sample.observation, vocab),
                win_target=0.0 if sample.win_label is None else float(sample.win_label),
                win_mask=sample.win_label is not None,
                depth_target=(
                    min(max(int(sample.depth_label or 1), 1), 38) - 1
                ),
            )
            for sample in samples
        ]
        self.assertTrue(value_samples)

        config = EntityTransformerConfig.from_vocab(
            vocab,
            d_model=32,
            nhead=4,
            layers=1,
            ff=64,
            dropout=0.0,
            max_tokens=256,
            max_positions=1024,
        )
        model = EntityTransformer(config)
        set_train_scope(model, "heads")
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        )
        learner = ValueLearner(
            model,
            optimizer,
            device=torch.device("cpu"),
            depth_loss_weight=1.0,
            positive_class_weight=2.0,
            gradient_clip=1.0,
            train_scope="heads",
        )
        metrics = learner.train_step(value_samples)
        self.assertTrue(all(isinstance(value, float) for value in metrics.values()))
        self.assertTrue(metrics["loss"] == metrics["loss"])  # finite
        trunk_grads = [
            p.grad for p in model.encoder.parameters() if p.grad is not None
        ]
        self.assertEqual(trunk_grads, [])
        value_grads = [
            p.grad for p in model.value_win_head.parameters() if p.grad is not None
        ]
        self.assertTrue(value_grads)

        set_train_scope(model, "all")
        self.assertTrue(all(p.requires_grad for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
