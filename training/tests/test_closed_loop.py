"""Tests for closed-loop action selection, metrics, and env framing."""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.closed_loop import (  # noqa: E402
    ClosedLoopError,
    EpisodeFailure,
    ValueCandidate,
    _legal_positions,
    _make_value_selector,
    _resolve_seeds,
    _score_observation_value,
    _score_value_probe,
    _seed_token,
    aggregate_episodes,
    choose_action,
    choose_value_action,
    percentile,
    run_episode,
    softmax_probabilities,
)
from jimbo_rl.model import ValueNet  # noqa: E402
from jimbo_rl.policy import ACTION_FEATURE_DIM, encode_action  # noqa: E402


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
        self.assertEqual(ACTION_FEATURE_DIM, 50)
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
    def test_terminal_win_and_step_cap_scores(self) -> None:
        model = ValueNet()
        model.eval()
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
        )
        self.assertEqual(step_cap.p_win, 0.0)
        self.assertEqual(step_cap.expected_ante, 12.0)

    def test_non_terminal_observation_uses_the_value_heads(self) -> None:
        model = ValueNet()
        model.eval()
        p_win, expected_ante = _score_observation_value(
            model, {}, torch.device("cpu")
        )
        self.assertGreaterEqual(p_win, 0.0)
        self.assertLessEqual(p_win, 1.0)
        self.assertGreaterEqual(expected_ante, 1.0)
        self.assertLessEqual(expected_ante, 38.0)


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

            model = ValueNet()
            model.eval()
            with torch.no_grad():
                model.win_head.weight.zero_()
                model.win_head.bias.fill_(-20.0)

            select_action = _make_value_selector(
                model,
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
                supports_probes=True,
            )

            self.assertEqual(
                episode,
                {
                    "seed": 7,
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

            model = ValueNet()
            model.eval()
            select_action = _make_value_selector(
                model,
                torch.device("cpu"),
                risk_epsilon=0.05,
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


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
