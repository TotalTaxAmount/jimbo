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
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.closed_loop import EpisodeFailure  # noqa: E402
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
    CollectedEpisode,
    OnlineLearner,
    OnlineRLError,
    ReplayBuffer,
    Transition,
    _validate_args,
    build_arg_parser,
    collect_episode,
    double_dqn_targets,
    epsilon_greedy_action,
    evaluate_policy,
    improves_on_best,
    train,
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
    def test_defaults_and_checkpoint_or_resume(self) -> None:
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
        self.assertEqual(args.eval_seed_count, 0)
        self.assertIsNone(args.eval_seed_start)
        self.assertEqual(args.eval_every, 50)
        self.assertIsNone(args.eval_max_steps)
        self.assertIsNone(args.resume)

        resume_args = parser.parse_args(["--resume", "checkpoint.pt"])
        _validate_args(resume_args)
        with self.assertRaises(OnlineRLError):
            _validate_args(parser.parse_args([]))
        with self.assertRaises(OnlineRLError):
            _validate_args(
                parser.parse_args(
                    ["--checkpoint", "a.pt", "--resume", "checkpoint.pt"]
                )
            )
        with self.assertRaises(OnlineRLError):
            _validate_args(
                parser.parse_args(
                    [
                        "--checkpoint",
                        "a.pt",
                        "--eval-seed-count",
                        "-1",
                    ]
                )
            )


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


def _write_entity_checkpoint(
    path: Path, factory: _TransitionFactory
) -> None:
    save_checkpoint(
        path,
        model=factory.model(),
        vocab=factory.vocab,
    )


def _prepare_training_root(
    root: Path, factory: _TransitionFactory
) -> Path:
    env = root / "jimbo-env"
    env.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    env.chmod(0o755)
    (root / "bench.yaml").write_text("", encoding="utf-8")
    checkpoint = root / "init.pt"
    _write_entity_checkpoint(checkpoint, factory)
    return checkpoint


def _training_args(
    root: Path,
    *,
    checkpoint: Path | None = None,
    resume: Path | None = None,
    episodes: int = 1,
    extra: tuple[str, ...] = (),
):
    argv = [
        "--env-bin",
        str(root / "jimbo-env"),
        "--config",
        str(root / "bench.yaml"),
        "--output-dir",
        str(root / "out"),
        "--device",
        "cpu",
        "--episodes",
        str(episodes),
        "--seed",
        "0",
        "--warmup",
        "0",
        "--batch-size",
        "1",
        "--train-every",
        "1",
        "--gradient-steps",
        "1",
        "--target-update",
        "1",
        "--log-every",
        "1000",
    ]
    if resume is not None:
        argv.extend(["--resume", str(resume)])
    else:
        assert checkpoint is not None
        argv.extend(["--checkpoint", str(checkpoint)])
    argv.extend(extra)
    return build_arg_parser().parse_args(argv)


class _FakeCollector:
    """Mock env collector with separate training and eval outcomes.

    Eval outcomes are consumed in call order. Training defaults to a terminal
    transition worth one decision.
    """

    def __init__(
        self,
        factory: _TransitionFactory,
        *,
        eval_outcomes: tuple[object, ...] = (),
        train_outcomes: tuple[object, ...] = (),
    ) -> None:
        self.factory = factory
        self.eval_outcomes = list(eval_outcomes)
        self.train_outcomes = list(train_outcomes)
        self.calls: list[dict[str, object]] = []
        self.eval_calls = 0
        self.train_calls = 0

    def _outcome(
        self, outcomes: list[object], index: int, default: object
    ) -> object:
        if not outcomes:
            return default
        return outcomes[min(index, len(outcomes) - 1)]

    def __call__(
        self,
        *,
        env_bin,
        config,
        seed,
        ante_cap,
        max_steps,
        deck,
        stake,
        vocab,
        select_action,
        on_transition=None,
    ) -> CollectedEpisode:
        del env_bin, config, ante_cap, max_steps
        self.calls.append(
            {
                "seed": seed,
                "eval": on_transition is None,
                "on_transition": on_transition,
            }
        )
        tokens = tokenize_observation(
            {"stage": "shop", "ante": 1, "deck": deck, "stake": stake},
            vocab,
        )
        rows = (
            encode_action({"action": "LeaveShop"}),
            encode_action({"action": "CashOut"}),
        )
        positions = (0, 1)
        chosen = select_action(
            {"step": 0, "stage": "shop"}, tokens, rows, positions
        )
        if chosen not in positions:
            raise AssertionError("fake collector received an illegal action")

        if on_transition is None:
            outcome = self._outcome(
                self.eval_outcomes, self.eval_calls, (False, 2)
            )
            self.eval_calls += 1
            if outcome == "fail":
                raise EpisodeFailure("fake eval failure")
            win, final_ante = outcome  # type: ignore[misc]
            return CollectedEpisode(
                result={
                    "seed": seed,
                    "deck": deck,
                    "stake": stake,
                    "win": win,
                    "final_ante": final_ante,
                    "end_reason": "win" if win else "lose",
                    "steps": 3,
                },
                transitions=(),
            )

        outcome = self._outcome(
            self.train_outcomes,
            self.train_calls,
            (seed % 2 == 0, 2),
        )
        self.train_calls += 1
        win, final_ante = outcome  # type: ignore[misc]
        transition = Transition(
            observation=tokens,
            action_features=rows,
            action_mask=(True, True),
            action_index=chosen,
            reward=1.0 if win else 0.0,
            next_observation=None,
            next_action_features=(),
            next_action_mask=(),
            done=True,
            terminal_ante=final_ante,
            seed=seed,
            step=0,
            stage="shop",
        )
        on_transition(transition)
        return CollectedEpisode(
            result={
                "seed": seed,
                "deck": deck,
                "stake": stake,
                "win": win,
                "final_ante": final_ante,
                "end_reason": "win" if win else "lose",
                "steps": 2,
            },
            transitions=(transition,),
        )


def _run_train(
    args,
    collector: _FakeCollector,
) -> tuple[dict, io.StringIO, io.StringIO]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with mock.patch("jimbo_rl.online_rl.collect_episode", collector):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
            stderr
        ):
            summary = train(args)
    return summary, stdout, stderr


def _make_learner(factory: _TransitionFactory) -> OnlineLearner:
    model = factory.model()
    target = factory.model()
    target.load_state_dict(model.state_dict())
    target.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return OnlineLearner(
        model=model,
        target_model=target,
        vocab=factory.vocab,
        optimizer=optimizer,
        device=torch.device("cpu"),
        gamma=0.99,
        gradient_clip=1.0,
    )


class EvaluationTest(unittest.TestCase):
    def test_lexicographic_best_selection(self) -> None:
        best = {
            "valid": True,
            "wins": 2,
            "mean_final_ante": 3.0,
        }
        self.assertFalse(
            improves_on_best(
                {"valid": True, "wins": 1, "mean_final_ante": 99.0},
                best,
            )
        )
        self.assertTrue(
            improves_on_best(
                {"valid": True, "wins": 3, "mean_final_ante": 1.0},
                best,
            )
        )
        self.assertFalse(
            improves_on_best(
                {"valid": True, "wins": 2, "mean_final_ante": 2.9},
                best,
            )
        )
        self.assertTrue(
            improves_on_best(
                {"valid": True, "wins": 2, "mean_final_ante": 3.1},
                best,
            )
        )
        self.assertFalse(
            improves_on_best(
                {"valid": False, "wins": 9, "mean_final_ante": 9.0},
                best,
            )
        )
        self.assertTrue(
            improves_on_best(
                {"valid": True, "wins": 0, "mean_final_ante": 0.0},
                None,
            )
        )

    def test_eval_is_greedy_and_does_not_produce_transitions(self) -> None:
        factory = _TransitionFactory()
        learner = _make_learner(factory)
        collector = _FakeCollector(
            factory,
            eval_outcomes=((False, 2), (True, 5)),
        )
        self.assertTrue(learner.model.training)
        with mock.patch(
            "jimbo_rl.online_rl.collect_episode", collector
        ), mock.patch(
            "jimbo_rl.online_rl.epsilon_greedy_action",
            wraps=epsilon_greedy_action,
        ) as spy:
            entry = evaluate_policy(
                learner=learner,
                env_bin=Path("unused-env"),
                config=Path("unused-config"),
                seeds=(10, 11),
                ante_cap=8,
                max_steps=4,
                deck="Red",
                stake="White",
                completed_episodes=6,
                trigger="periodic",
            )

        self.assertTrue(learner.model.training)
        self.assertEqual(collector.eval_calls, 2)
        self.assertEqual(collector.train_calls, 0)
        self.assertTrue(
            all(call["on_transition"] is None for call in collector.calls)
        )
        self.assertTrue(
            all(
                call.kwargs["epsilon"] == 0.0
                for call in spy.call_args_list
            )
        )
        self.assertEqual(entry["episode"], 6)
        self.assertEqual(entry["wins"], 1)
        self.assertAlmostEqual(entry["win_rate"], 0.5)
        self.assertAlmostEqual(entry["mean_final_ante"], 3.5)
        self.assertAlmostEqual(entry["median_final_ante"], 3.5)
        self.assertAlmostEqual(entry["mean_steps"], 3.0)
        self.assertEqual(entry["end_reasons"], {"lose": 1, "win": 1})
        self.assertEqual(entry["failures"], 0)
        self.assertTrue(entry["valid"])


class OnlineTrainIntegrationTest(unittest.TestCase):
    def test_metrics_summary_and_no_eval_preserves_existing_best(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            factory = _TransitionFactory()
            checkpoint = _prepare_training_root(root, factory)
            output_dir = root / "out"
            output_dir.mkdir()
            sentinel = output_dir / "best.pt"
            sentinel.write_text("pre-existing best", encoding="utf-8")

            args = _training_args(
                root, checkpoint=checkpoint, episodes=1
            )
            summary, stdout, stderr = _run_train(
                args, _FakeCollector(factory)
            )

            metrics = [
                json.loads(line)
                for line in (output_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            on_disk = json.loads(
                (output_dir / "summary.json").read_text(encoding="utf-8")
            )
            best_text = sentinel.read_text(encoding="utf-8")

        self.assertEqual(best_text, "pre-existing best")
        self.assertEqual(len(metrics), 1)
        self.assertEqual(
            set(metrics[0]),
            {
                "episode",
                "seed",
                "failed",
                "error",
                "win",
                "final_ante",
                "end_reason",
                "steps",
                "transitions",
                "episode_decisions",
                "decisions",
                "epsilon",
                "replay_size",
                "training_steps",
                "episode_training_steps",
                "loss_mean",
                "target_mean",
                "chosen_q_mean",
                "wall_seconds",
                "episode_wall_seconds",
                "episodes_per_second",
                "decisions_per_second",
                "env_failures",
            },
        )
        self.assertEqual(metrics[0]["episode"], 0)
        self.assertFalse(metrics[0]["failed"])
        self.assertEqual(metrics[0]["replay_size"], 1)
        self.assertEqual(metrics[0]["training_steps"], 1)
        self.assertIsNotNone(metrics[0]["loss_mean"])
        self.assertIsNotNone(metrics[0]["target_mean"])
        self.assertIsNotNone(metrics[0]["chosen_q_mean"])

        self.assertEqual(on_disk, summary)
        self.assertEqual(summary["episodes"], 1)
        self.assertEqual(summary["training_steps"], 1)
        self.assertEqual(summary["train"]["decisions"], 1)
        self.assertEqual(summary["train"]["episodes"], 1)
        self.assertFalse(summary["replay_restored"])
        self.assertEqual(summary["eval"]["enabled"], False)
        self.assertIsNone(summary["best_eval"])
        self.assertIsNone(summary["best_checkpoint"])
        self.assertIn("episodes", summary["config"])
        self.assertIn("episode 0 seed 0", stderr.getvalue())
        self.assertTrue(stdout.getvalue().strip())

    def test_best_checkpoint_uses_wins_then_mean_ante(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            factory = _TransitionFactory()
            checkpoint = _prepare_training_root(root, factory)
            collector = _FakeCollector(
                factory,
                eval_outcomes=(
                    (False, 2),
                    (True, 4),
                    (True, 6),
                    (True, 4),
                    (True, 3),
                    (True, 4),
                ),
            )
            args = _training_args(
                root,
                checkpoint=checkpoint,
                episodes=4,
                extra=(
                    "--eval-seed-start",
                    "1000",
                    "--eval-seed-count",
                    "2",
                    "--eval-every",
                    "2",
                ),
            )
            summary, _, _ = _run_train(args, collector)

            output_dir = root / "out"
            metrics = [
                json.loads(line)
                for line in (output_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            best_extra = load_entity_checkpoint(
                output_dir / "best.pt", device="cpu"
            )["extra"]
            latest_extra = load_entity_checkpoint(
                output_dir / "checkpoint.pt", device="cpu"
            )["extra"]

        self.assertEqual(collector.eval_calls, 6)
        self.assertEqual(len(metrics), 4)
        self.assertEqual(
            [row["replay_size"] for row in metrics], [1, 2, 3, 4]
        )
        self.assertEqual(
            [item["trigger"] for item in summary["eval_history"]],
            ["initial", "periodic", "periodic"],
        )
        self.assertEqual(summary["best_eval"]["wins"], 2)
        self.assertAlmostEqual(
            summary["best_eval"]["mean_final_ante"], 5.0
        )
        self.assertEqual(summary["best_eval"]["trigger"], "periodic")
        self.assertAlmostEqual(
            summary["eval_history"][2]["mean_final_ante"], 3.5
        )
        self.assertEqual(best_extra["best_eval"]["wins"], 2)
        self.assertAlmostEqual(
            best_extra["best_eval"]["mean_final_ante"], 5.0
        )
        self.assertEqual(best_extra["online_rl"]["episode"], 1)
        self.assertEqual(latest_extra["online_rl"]["episode"], 3)
        self.assertEqual(latest_extra["best_eval"], best_extra["best_eval"])

    def test_resume_restores_counters_and_appends_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            factory = _TransitionFactory()
            checkpoint = _prepare_training_root(root, factory)
            first_args = _training_args(
                root, checkpoint=checkpoint, episodes=2
            )
            first_summary, _, _ = _run_train(
                first_args, _FakeCollector(factory)
            )
            output_dir = root / "out"
            first_extra = load_entity_checkpoint(
                output_dir / "checkpoint.pt", device="cpu"
            )["extra"]
            first_state = first_extra["online_rl"]

            second_args = _training_args(
                root,
                resume=output_dir / "checkpoint.pt",
                episodes=1,
            )
            second_summary, _, _ = _run_train(
                second_args, _FakeCollector(factory)
            )
            metrics = [
                json.loads(line)
                for line in (output_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            second_extra = load_entity_checkpoint(
                output_dir / "checkpoint.pt", device="cpu"
            )["extra"]
            second_state = second_extra["online_rl"]

        self.assertEqual(first_summary["decisions"], 2)
        self.assertEqual(first_summary["training_steps"], 2)
        self.assertEqual(len(metrics), 3)
        self.assertEqual(metrics[2]["episode"], 2)
        self.assertEqual(metrics[2]["seed"], 2)
        # Replay is deliberately not persisted on resume.
        self.assertEqual(metrics[2]["replay_size"], 1)
        self.assertFalse(second_summary["replay_restored"])
        self.assertEqual(
            second_summary["episodes"], first_summary["episodes"] + 1
        )
        self.assertEqual(
            second_summary["decisions"], first_summary["decisions"] + 1
        )
        self.assertEqual(
            second_summary["training_steps"],
            first_summary["training_steps"] + 1,
        )
        self.assertEqual(second_summary["next_episode"], 3)
        self.assertEqual(
            second_summary["epsilon"],
            max(
                second_args.epsilon_end,
                first_state["epsilon"] * second_args.epsilon_decay,
            ),
        )
        self.assertEqual(second_state["decisions"], 3)
        self.assertEqual(second_state["training_steps"], 3)
        self.assertEqual(second_state["episode"], 2)

    def test_failed_eval_does_not_overwrite_best(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            factory = _TransitionFactory()
            checkpoint = _prepare_training_root(root, factory)
            output_dir = root / "out"
            eval_extra = (
                "--eval-seed-start",
                "2000",
                "--eval-seed-count",
                "1",
                "--eval-every",
                "1",
            )
            first_args = _training_args(
                root,
                checkpoint=checkpoint,
                episodes=1,
                extra=eval_extra,
            )
            first_summary, _, _ = _run_train(
                first_args,
                _FakeCollector(
                    factory, eval_outcomes=((True, 5), (True, 5))
                ),
            )
            best_path = output_dir / "best.pt"
            best_before = best_path.read_bytes()

            second_args = _training_args(
                root,
                resume=output_dir / "checkpoint.pt",
                episodes=1,
                extra=eval_extra,
            )
            second_summary, _, second_stderr = _run_train(
                second_args,
                _FakeCollector(factory, eval_outcomes=("fail",)),
            )
            best_after = best_path.read_bytes()

        self.assertEqual(best_after, best_before)
        self.assertEqual(first_summary["best_eval"]["wins"], 1)
        self.assertEqual(second_summary["best_eval"]["wins"], 1)
        self.assertAlmostEqual(
            second_summary["best_eval"]["mean_final_ante"], 5.0
        )
        self.assertEqual(second_summary["best_checkpoint"], str(best_path))
        self.assertEqual(len(second_summary["eval_history"]), 4)
        for entry in second_summary["eval_history"][-2:]:
            self.assertEqual(entry["failures"], 1)
            self.assertFalse(entry["valid"])
            self.assertEqual(entry["wins"], 0)
        self.assertIn("fake eval failure", second_stderr.getvalue())


class ResumeCheckpointTest(unittest.TestCase):
    def test_restores_model_target_optimizer_and_counters(self) -> None:
        factory = _TransitionFactory()
        learner = _make_learner(factory)
        learner.train_step(
            [
                factory.make(done=False, reward=0.0),
                factory.make(done=True, reward=1.0),
            ]
        )
        expected_model = {
            key: value.detach().clone()
            for key, value in learner.model.state_dict().items()
        }
        expected_target = {
            key: value.detach().clone()
            for key, value in learner.target_model.state_dict().items()
        }
        extra = {
            "target_state": learner.target_model.state_dict(),
            "online_rl": {
                "episode": 4,
                "decisions": 11,
                "training_steps": 7,
                "epsilon": 0.25,
                "failures": 2,
            },
            "episodes": [{"win": True, "final_ante": 8}],
            "eval_history": [
                {
                    "valid": True,
                    "wins": 1,
                    "mean_final_ante": 4.0,
                }
            ],
            "best_eval": {
                "valid": True,
                "wins": 1,
                "mean_final_ante": 4.0,
            },
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(
                path,
                model=learner.model,
                vocab=factory.vocab,
                optimizer=learner.optimizer,
                extra=extra,
            )
            resumed, state = OnlineLearner.resume_from_checkpoint(
                path,
                device=torch.device("cpu"),
                learning_rate=1e-5,
                weight_decay=0.5,
                gamma=0.9,
                gradient_clip=1.0,
            )

        self.assertEqual(state.start_episode, 5)
        self.assertEqual(state.decisions, 11)
        self.assertEqual(state.training_steps, 7)
        self.assertEqual(state.epsilon, 0.25)
        self.assertEqual(state.failures, 2)
        self.assertEqual(state.episode_results, ({"win": True, "final_ante": 8},))
        self.assertEqual(state.eval_history[0]["wins"], 1)
        self.assertEqual(state.best_eval["mean_final_ante"], 4.0)
        self.assertEqual(resumed.gamma, 0.9)
        for key, value in expected_model.items():
            torch.testing.assert_close(resumed.model.state_dict()[key], value)
        for key, value in expected_target.items():
            torch.testing.assert_close(
                resumed.target_model.state_dict()[key], value
            )
        self.assertTrue(
            all(
                parameter.requires_grad
                for parameter in resumed.model.parameters()
            )
        )
        self.assertFalse(
            any(
                parameter.requires_grad
                for parameter in resumed.target_model.parameters()
            )
        )
        # The checkpoint's optimiser hyperparameters win over the CLI defaults.
        self.assertEqual(
            resumed.optimizer.param_groups[0]["lr"],
            learner.optimizer.param_groups[0]["lr"],
        )
        self.assertAlmostEqual(
            resumed.optimizer.param_groups[0]["lr"], 1e-3
        )
        self.assertEqual(
            len(resumed.optimizer.state), len(learner.optimizer.state)
        )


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
