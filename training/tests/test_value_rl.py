"""Tests for the value-based online RL helpers (skipped without PyTorch)."""

from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover - depends on the host environment
    _HAS_TORCH = False

if _HAS_TORCH:
    from jimbo_rl.closed_loop import EpisodeFailure, run_episode  # noqa: E402
    from jimbo_rl.dataset import load_runs  # noqa: E402
    from jimbo_rl.entities import EntityVocab, tokenize_observation  # noqa: E402
    from jimbo_rl.entity_transformer import (  # noqa: E402
        EntityTransformer,
        EntityTransformerConfig,
    )
    from jimbo_rl.train_entity import (  # noqa: E402
        collect_samples,
        encode_samples,
        make_batch,
    )
    from jimbo_rl.value_rl import (  # noqa: E402
        EpisodeCollection,
        ValueLearner,
        ValueReplay,
        ValueSample,
        collect_value_batch,
        evaluate_value_policy,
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

    def test_parallel_episode_batch_preserves_order_and_errors(self) -> None:
        seen: list[int] = []

        def fake_collector(**kwargs) -> EpisodeCollection:
            seen.append(int(kwargs["seed"]))
            time.sleep(0.01)
            if kwargs["seed"] == 30002:
                raise RuntimeError("synthetic episode failure")
            return EpisodeCollection(
                result={
                    "win": False,
                    "final_ante": 2,
                    "end_reason": "lose",
                    "steps": 1,
                },
                states=(),
            )

        results = collect_value_batch(
            model=object(),
            vocab=object(),
            device=torch.device("cpu"),
            env_bin=Path("jimbo-env"),
            config=Path("bench.yaml"),
            start_episode=0,
            count=6,
            seed_base=30000,
            ante_cap=8,
            max_steps=None,
            deck="Red",
            stake="White",
            risk_epsilon=0.05,
            explore_epsilon=0.0,
            workers=4,
            collector=fake_collector,
        )
        self.assertEqual(sorted(seen), list(range(30000, 30006)))
        self.assertEqual([item[0] for item in results], list(range(6)))
        self.assertEqual(sum(1 for item in results if item[3] is not None), 1)
        self.assertEqual(
            str(results[2][3]), "synthetic episode failure"
        )

    def test_eval_logs_progress_per_completed_seed(self) -> None:
        result = {
            "win": False,
            "final_ante": 2,
            "end_reason": "lose",
            "steps": 1,
        }
        stderr = io.StringIO()
        with (
            mock.patch(
                "jimbo_rl.value_rl._make_value_selector",
                return_value=lambda decision, probe: 0,
            ),
            mock.patch("jimbo_rl.value_rl.run_episode", return_value=result),
            contextlib.redirect_stderr(stderr),
        ):
            entry = evaluate_value_policy(
                model=torch.nn.Module(),
                vocab=object(),
                device=torch.device("cpu"),
                env_bin=Path("jimbo-env"),
                config=Path("bench.yaml"),
                seeds=[1, 2, 3],
                ante_cap=8,
                max_steps=None,
                deck="Red",
                stake="White",
                risk_epsilon=0.05,
                completed_episodes=0,
                trigger="initial",
                workers=2,
                log_every=1,
            )
        text = stderr.getvalue()
        self.assertEqual(text.count("eval progress"), 3)
        self.assertIn("3/3", text)
        self.assertEqual(entry["episodes"], 3)
        self.assertEqual(entry["wins"], 0)
        self.assertAlmostEqual(entry["mean_final_ante"], 2.0)

    def test_fixture_batch_uses_deep_start(self) -> None:
        seen: list[tuple[Path | None, int | None]] = []

        def fake_collector(**kwargs) -> EpisodeCollection:
            seen.append((kwargs["fixture"], kwargs["seed"]))
            return EpisodeCollection(
                result={
                    "seed": 777,
                    "win": True,
                    "final_ante": 8,
                    "end_reason": "win",
                    "steps": 10,
                },
                states=(),
            )

        results = collect_value_batch(
            model=object(),
            vocab=object(),
            device=torch.device("cpu"),
            env_bin=Path("jimbo-env"),
            config=Path("bench.yaml"),
            start_episode=0,
            count=3,
            seed_base=30000,
            ante_cap=8,
            max_steps=None,
            deck="Red",
            stake="White",
            risk_epsilon=0.05,
            explore_epsilon=0.0,
            workers=1,
            fixtures=[Path("ante8_win.json")],
            fixture_ratio=1.0,
            collector=fake_collector,
        )
        self.assertTrue(all(fixture is not None for fixture, _ in seen))
        self.assertTrue(all(seed is None for _, seed in seen))
        self.assertEqual([item[1] for item in results], [777, 777, 777])

    def test_run_episode_timeout_kills_hung_env(self) -> None:
        script = r'''#!/usr/bin/env python3
import json
import sys
import time

print(json.dumps({
    "type": "start",
    "policy": "external",
    "teacher": "timeout-test",
    "seed": "TEST",
    "ante": 1,
    "deck": "Red",
    "stake": "White",
}), flush=True)
print(json.dumps({
    "type": "decision",
    "step": 0,
    "stage": "shop",
    "ante": 1,
    "legal_actions": [
        {"index": 0, "key": "leave_shop", "action": "LeaveShop"},
        {"index": 1, "key": "reroll", "action": "Reroll"},
    ],
    "legal_mask": [1, 1],
    "observation": {},
    "micro_context": {},
}), flush=True)
time.sleep(60)
'''
        with tempfile.TemporaryDirectory() as directory:
            bridge = Path(directory) / "hung_env.py"
            bridge.write_text(script, encoding="utf-8")
            bridge.chmod(0o755)
            with self.assertRaises(EpisodeFailure) as raised:
                run_episode(
                    env_bin=bridge,
                    config=Path("unused.yaml"),
                    seed=1,
                    ante_cap=8,
                    max_steps=None,
                    fixture=None,
                    select_action=lambda decision: 1,
                    supports_probes=False,
                    episode_timeout=0.5,
                )
        self.assertIn("timed out", str(raised.exception))

    def test_eval_counts_timeouts_as_ante_one_losses(self) -> None:
        result = {
            "win": False,
            "final_ante": 2,
            "end_reason": "lose",
            "steps": 1,
        }
        with (
            mock.patch(
                "jimbo_rl.value_rl._make_value_selector",
                return_value=lambda decision, probe: 0,
            ),
            mock.patch(
                "jimbo_rl.value_rl.run_episode",
                side_effect=[result, EpisodeFailure("timed out")],
            ),
        ):
            entry = evaluate_value_policy(
                model=torch.nn.Module(),
                vocab=object(),
                device=torch.device("cpu"),
                env_bin=Path("jimbo-env"),
                config=Path("bench.yaml"),
                seeds=[1, 2],
                ante_cap=8,
                max_steps=None,
                deck="Red",
                stake="White",
                risk_epsilon=0.05,
                completed_episodes=0,
                trigger="periodic",
                workers=1,
                log_every=0,
            )
        self.assertEqual(entry["episodes"], 2)
        self.assertEqual(entry["completed"], 1)
        self.assertEqual(entry["wins"], 0)
        self.assertEqual(entry["failures"], 1)
        self.assertAlmostEqual(entry["mean_final_ante"], 1.5)
        self.assertEqual(entry["end_reasons"]["timeout"], 1)
        self.assertTrue(entry["valid"])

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

        offline_batch = make_batch(
            encode_samples(samples),
            range(min(4, len(samples))),
            vocab,
        )
        offline_metrics = learner.train_offline_batch(offline_batch)
        self.assertTrue(math.isfinite(offline_metrics["loss"]))

        set_train_scope(model, "all")
        self.assertTrue(all(p.requires_grad for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
