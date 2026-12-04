"""Focused tests for the bounded online RL pilot (CPU only)."""

from __future__ import annotations

import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.entities import EntityVocab, tokenize_observation  # noqa: E402
from jimbo_rl.entity_transformer import (  # noqa: E402
    EntityTransformer,
    EntityTransformerConfig,
    load_checkpoint as load_entity_checkpoint,
    save_checkpoint,
)
from jimbo_rl.online_rl import (  # noqa: E402
    DEFAULT_ENV_BIN,
    DEFAULT_OUTPUT_DIR,
    OnlineLearner,
    ReplayBuffer,
    Transition,
    build_arg_parser,
    collect_episode,
    double_dqn_targets,
    epsilon_greedy_action,
)
from jimbo_rl.policy import ACTION_FEATURE_DIM, encode_action  # noqa: E402

FAKE_BRIDGE = '''#!/usr/bin/env python3
import json
import sys

received = []


def emit(payload):
    print(json.dumps(payload), flush=True)


emit(
    {
        "type": "start",
        "seed": 7,
        "ante_cap": 8,
        "policy": "external",
        "teacher": "test-teacher",
        "deck": "Red",
        "stake": "White",
    }
)

for step in range(2):
    emit(
        {
            "type": "decision",
            "step": step,
            "stage": "shop",
            "ante": 1,
            "legal_actions": [
                {"index": 0, "key": "leave_shop", "action": "LeaveShop"},
                {"index": 1, "key": "cash_out", "action": "CashOut"},
            ],
            "legal_mask": [1, 1],
            "observation": {
                "stage": "shop",
                "ante": 1,
                "deck": "Red",
                "stake": "White",
            },
            "micro_context": {},
        }
    )
    line = sys.stdin.readline()
    if not line:
        sys.exit("fake bridge: missing action response")
    received.append(json.loads(line)["action_index"])

with open(__LOG_PATH__, "w", encoding="utf-8") as handle:
    json.dump(received, handle)

emit(
    {
        "type": "done",
        "win": True,
        "final_ante": 8,
        "end_reason": "win",
        "steps": 2,
    }
)
'''


class _StubRng:
    """Deterministic RNG: always explores and always picks the first legal."""

    def random(self) -> float:
        return 0.0

    def choice(self, values):
        return values[0]


class ArgParserTest(unittest.TestCase):
    def test_defaults_and_required_checkpoint(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--checkpoint", "entity.pt"])
        self.assertEqual(args.env_bin, DEFAULT_ENV_BIN)
        self.assertEqual(args.output_dir, DEFAULT_OUTPUT_DIR)
        self.assertEqual(args.episodes, 10)
        self.assertEqual(args.seed, 0)
        self.assertEqual(args.ante_cap, 8)
        self.assertEqual(args.deck, "Red")
        self.assertEqual(args.stake, "White")
        self.assertEqual(args.batch_size, 64)
        self.assertAlmostEqual(args.lr, 5e-4)
        self.assertAlmostEqual(args.gamma, 0.99)
        self.assertAlmostEqual(args.epsilon_start, 1.0)
        self.assertAlmostEqual(args.epsilon_end, 0.1)
        self.assertAlmostEqual(args.epsilon_decay, 0.995)
        self.assertEqual(args.target_update, 200)
        self.assertEqual(args.warmup, 256)
        self.assertEqual(args.train_every, 1)
        self.assertEqual(args.gradient_steps, 1)

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            parser.parse_args([])


class ReplayBufferTest(unittest.TestCase):
    def test_capacity_is_bounded_and_sampling_is_uniform(self) -> None:
        replay = ReplayBuffer(3)
        for value in range(5):
            replay.add(value)

        self.assertEqual(len(replay), 3)
        self.assertEqual(list(replay), [2, 3, 4])

        rng = random.Random(0)
        draws = [replay.sample(1, rng=rng)[0] for _ in range(100)]
        self.assertEqual(set(draws), {2, 3, 4})
        self.assertEqual(len(replay.sample(10, rng=rng)), 10)

    def test_empty_sample_and_bad_capacity_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ReplayBuffer(0)
        with self.assertRaises(ValueError):
            ReplayBuffer(1).sample(1)


class EpsilonGreedyTest(unittest.TestCase):
    def test_greedy_uses_only_legal_actions(self) -> None:
        # The illegal action 1 has the highest q value.
        self.assertEqual(
            epsilon_greedy_action(
                [0.1, 9.0, 0.5],
                [0, 2],
                epsilon=0.0,
            ),
            2,
        )
        self.assertEqual(
            epsilon_greedy_action(
                [0.1, 9.0, 0.8],
                [0, 2],
                epsilon=0.0,
            ),
            2,
        )

    def test_forced_exploration_and_greedy_paths(self) -> None:
        rng = _StubRng()
        # Exploration returns the first legal action, not the greedy one.
        self.assertEqual(
            epsilon_greedy_action(
                [0.1, 0.9, 0.5],
                [0, 1],
                epsilon=1.0,
                rng=rng,
            ),
            0,
        )
        # Greedy mode ignores the rng and takes the best legal action.
        self.assertEqual(
            epsilon_greedy_action(
                [0.1, 0.9, 0.5],
                [0, 1],
                epsilon=0.0,
                rng=rng,
            ),
            1,
        )

    def test_invalid_epsilon_and_empty_legals_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            epsilon_greedy_action([0.0], [0], epsilon=1.5)
        with self.assertRaises(ValueError):
            epsilon_greedy_action([0.0], [], epsilon=0.0)


class DoubleDQNTargetTest(unittest.TestCase):
    def test_terminal_rows_use_reward_and_legal_mask_is_respected(self) -> None:
        rewards = torch.tensor([1.0, 0.0, 0.0])
        dones = torch.tensor([True, False, False])
        online_next = torch.tensor(
            [
                [100.0, -100.0],
                [5.0, 0.0],
                [100.0, -100.0],
            ]
        )
        target_next = torch.tensor(
            [
                [0.0, 0.0],
                [torch.logit(torch.tensor(0.8)), torch.logit(torch.tensor(0.2))],
                [torch.logit(torch.tensor(0.3)), torch.logit(torch.tensor(0.9))],
            ]
        )
        legal_next = torch.tensor(
            [
                [True, False],
                [True, True],
                [False, True],
            ]
        )

        targets = double_dqn_targets(
            rewards=rewards,
            dones=dones,
            online_q_next_logits=online_next,
            target_q_next_logits=target_next,
            next_action_mask=legal_next,
            gamma=0.5,
        )

        torch.testing.assert_close(
            targets,
            torch.tensor([1.0, 0.4, 0.45]),
        )

    def test_terminal_only_batch_with_no_next_actions(self) -> None:
        targets = double_dqn_targets(
            rewards=torch.tensor([0.0]),
            dones=torch.tensor([True]),
            online_q_next_logits=torch.zeros((1, 0)),
            target_q_next_logits=torch.zeros((1, 0)),
            next_action_mask=torch.zeros((1, 0), dtype=torch.bool),
            gamma=0.99,
        )
        torch.testing.assert_close(targets, torch.tensor([0.0]))


class CollectorTest(unittest.TestCase):
    def _write_bridge(self, directory: Path) -> tuple[Path, Path]:
        log_path = directory / "received.json"
        script = directory / "fake_bridge.py"
        script.write_text(
            FAKE_BRIDGE.replace("__LOG_PATH__", repr(str(log_path))),
            encoding="utf-8",
        )
        script.chmod(0o755)
        return script, log_path

    def test_two_decisions_are_stored_with_next_state_and_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script, log_path = self._write_bridge(root)
            config = root / "bench.yaml"
            config.write_text("", encoding="utf-8")

            vocab = EntityVocab()
            choices = iter([1, 0])

            def select(decision, tokens, rows, positions):
                del decision, tokens, rows
                chosen = next(choices)
                self.assertIn(chosen, positions)
                return chosen

            collected = collect_episode(
                env_bin=script,
                config=config,
                seed=7,
                ante_cap=8,
                max_steps=4,
                deck="Red",
                stake="White",
                vocab=vocab,
                select_action=select,
            )

            received = json.loads(log_path.read_text(encoding="utf-8"))

        self.assertEqual(received, [1, 0])
        self.assertEqual(len(collected.transitions), 2)
        first, second = collected.transitions

        self.assertEqual(first.action_index, 1)
        self.assertEqual(first.reward, 0.0)
        self.assertFalse(first.done)
        self.assertEqual(first.next_action_features, second.action_features)
        self.assertEqual(first.next_action_mask, second.action_mask)
        self.assertIsNotNone(first.next_observation)
        expected_next = tokenize_observation(
            {
                "stage": "shop",
                "ante": 1,
                "deck": "Red",
                "stake": "White",
            },
            vocab,
        )
        self.assertEqual(first.next_observation, expected_next)

        self.assertEqual(second.action_index, 0)
        self.assertEqual(second.reward, 1.0)
        self.assertTrue(second.done)
        self.assertEqual(second.terminal_ante, 8)
        self.assertIsNone(second.next_observation)
        self.assertEqual(second.next_action_features, ())
        self.assertEqual(second.next_action_mask, ())


class _TransitionFactory:
    def __init__(self) -> None:
        self.vocab = EntityVocab()
        self.observation = tokenize_observation(
            {"stage": "shop", "ante": 1, "deck": "Red", "stake": "White"},
            self.vocab,
        )
        self.rows = (
            encode_action({"action": "LeaveShop"}),
            encode_action({"action": "CashOut"}),
        )
        self.mask = (True, True)

    def make(self, *, done: bool, reward: float) -> Transition:
        if done:
            return Transition(
                observation=self.observation,
                action_features=self.rows,
                action_mask=self.mask,
                action_index=1,
                reward=reward,
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                done=True,
                terminal_ante=8,
                seed=1,
                step=1,
                stage="shop",
            )
        return Transition(
            observation=self.observation,
            action_features=self.rows,
            action_mask=self.mask,
            action_index=0,
            reward=reward,
            next_observation=self.observation,
            next_action_features=self.rows,
            next_action_mask=self.mask,
            done=False,
            terminal_ante=None,
            seed=1,
            step=0,
            stage="shop",
        )

    def model(self) -> EntityTransformer:
        torch.manual_seed(0)
        config = EntityTransformerConfig.from_vocab(
            self.vocab,
            d_model=16,
            nhead=2,
            layers=1,
            ff=32,
            dropout=0.0,
            max_tokens=64,
            max_positions=64,
        )
        return EntityTransformer(config)


class TrainingStepTest(unittest.TestCase):
    def test_masked_train_step_and_checkpoint_round_trip(self) -> None:
        factory = _TransitionFactory()
        model = factory.model()
        target = factory.model()
        target.load_state_dict(model.state_dict())
        target.eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        learner = OnlineLearner(
            model=model,
            target_model=target,
            vocab=factory.vocab,
            optimizer=optimizer,
            device=torch.device("cpu"),
            gamma=0.99,
            gradient_clip=1.0,
        )

        metrics = learner.train_step(
            [
                factory.make(done=False, reward=0.0),
                factory.make(done=True, reward=1.0),
            ]
        )

        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))
        self.assertTrue(torch.isfinite(torch.tensor(metrics["target_mean"])))
        self.assertTrue(torch.isfinite(torch.tensor(metrics["chosen_q_mean"])))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(
                path,
                model=model,
                vocab=factory.vocab,
                optimizer=optimizer,
                extra={"target_state": learner.target_model.state_dict()},
            )
            loaded = load_entity_checkpoint(path, device="cpu")

        self.assertEqual(
            loaded["extra"]["target_state"].keys(),
            learner.target_model.state_dict().keys(),
        )
        self.assertEqual(loaded["vocab"], factory.vocab)
        self.assertEqual(loaded["config"].d_model, model.config.d_model)

    def test_action_features_keep_the_public_dimension(self) -> None:
        self.assertEqual(
            len(encode_action({"action": "LeaveShop"})),
            ACTION_FEATURE_DIM,
        )


if __name__ == "__main__":
    unittest.main()
