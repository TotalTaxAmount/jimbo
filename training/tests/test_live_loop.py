"""Tests for the live Q-model bridge server."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.closed_loop import QActionScore  # noqa: E402
from jimbo_rl.survival import (  # noqa: E402
    DEFAULT_POLICY_WEIGHTS,
    parse_survival_weights,
)
from jimbo_rl.live_loop import (  # noqa: E402
    LiveLoopError,
    _resolve_binary_path,
    _resolve_skip_min_ante,
    _run,
    _validate_done,
    build_arg_parser,
    build_bridge_command,
    drive_bridge,
    select_q_action,
)

FAKE_BLIND_BRIDGE = r'''#!/usr/bin/env python3
import json
import sys

print(json.dumps({
    "type": "start",
    "policy": "external",
    "teacher": "test-teacher",
    "seed": "TEST",
    "ante": 1,
    "deck": "Red",
    "stake": "White",
}), flush=True)
print(json.dumps({
    "type": "decision",
    "step": 0,
    "stage": "blind",
    "ante": 1,
    "legal_actions": [
        {"index": 0, "key": "sell_consumable:0", "action": {"SellConsumable": 0}},
        {"index": 1, "key": "continue_blind", "action": "ContinueBlind"},
    ],
    "legal_mask": [1, 1],
    "observation": {"stage": "blind"},
    "micro_context": {},
}), flush=True)
line = sys.stdin.readline()
if not line:
    sys.exit("fake blind bridge: missing action response")
response = json.loads(line)
if response != {"action_index": 1}:
    sys.exit(f"fake blind bridge: unexpected response {response!r}")
print(json.dumps({
    "type": "done",
    "win": False,
    "final_ante": 1,
    "end_reason": "step_cap",
    "steps": 1,
}), flush=True)
'''


FAKE_VALUE_BRIDGE = r'''#!/usr/bin/env python3
import json
import sys

print(json.dumps({
    "type": "start",
    "policy": "external",
    "teacher": "test-teacher",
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
        {"index": 0, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
        {"index": 1, "key": "leave_shop", "action": "LeaveShop"},
    ],
    "legal_mask": [1, 1],
    "observation": {},
    "micro_context": {},
}), flush=True)

probe_line = sys.stdin.readline()
if not probe_line:
    sys.exit("fake bridge: missing probe request")
if json.loads(probe_line) != {"probe": [0, 1]}:
    sys.exit("fake bridge: unexpected probe request")
print(json.dumps({
    "type": "probes",
    "probes": [
        {
            "action_index": 0,
            "done": False,
            "stage": "shop",
            "ante": 1,
            "observation": {},
            "micro_context": {},
            "win": None,
            "final_ante": None,
            "end_reason": None,
        },
        {
            "action_index": 1,
            "done": False,
            "stage": "shop",
            "ante": 1,
            "observation": {},
            "micro_context": {},
            "win": None,
            "final_ante": None,
            "end_reason": None,
        },
    ],
}), flush=True)

action_line = sys.stdin.readline()
if not action_line:
    sys.exit("fake bridge: missing action response")
if json.loads(action_line) != {"action_index": 1}:
    sys.exit("fake bridge: unexpected action response")
print(json.dumps({
    "type": "done",
    "win": False,
    "final_ante": 1,
    "end_reason": "lose",
    "steps": 1,
}), flush=True)
'''

FAKE_BRIDGE = r'''#!/usr/bin/env python3
import json
import sys

print(
    json.dumps(
        {
            "type": "start",
            "policy": "external",
            "teacher": "test-teacher",
            "seed": "TEST",
            "ante": 1,
            "deck": "Red",
            "stake": "White",
        }
    ),
    flush=True,
)
print(
    json.dumps(
        {
            "type": "decision",
            "step": 0,
            "stage": "shop",
            "ante": 1,
            "legal_actions": [
                {"index": 0, "key": "buy_joker:0", "action": {"BuyJoker": 0}},
                {"index": 1, "key": "leave_shop", "action": "LeaveShop"},
            ],
            "legal_mask": [1, 1],
            "observation": {},
            "micro_context": {},
        }
    ),
    flush=True,
)
line = sys.stdin.readline()
if not line:
    sys.exit("fake bridge: missing action response")
response = json.loads(line)
if response != {"action_index": 1}:
    sys.exit(f"fake bridge: unexpected response {response!r}")
print(
    json.dumps(
        {
            "type": "done",
            "win": False,
            "final_ante": 1,
            "end_reason": "lose",
            "steps": 1,
        }
    ),
    flush=True,
)
'''


class ArgParserTest(unittest.TestCase):
    def test_defaults_and_required_checkpoint(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--checkpoint", "model.pt"])
        self.assertEqual(args.policy, "q")
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 12346)
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.binary, Path("target/release/jimbo-live"))
        self.assertEqual(args.config, Path("datasets/m3/bench.yaml"))
        self.assertIsNone(args.max_steps)
        self.assertAlmostEqual(args.risk_epsilon, 0.05)

        value = parser.parse_args(
            ["--checkpoint", "model.pt", "--policy", "value"]
        )
        self.assertEqual(value.policy, "value")

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            parser.parse_args([])

    def test_binary_path_accepts_cargo_underscore_spelling(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            underscored = root / "jimbo_live"
            underscored.write_text("", encoding="utf-8")
            resolved = _resolve_binary_path(root / "jimbo-live")
        self.assertEqual(resolved, root / "jimbo_live")

    def test_bridge_command_is_attach_only(self) -> None:
        command = build_bridge_command(
            binary=Path("/tmp/jimbo-live"),
            config=Path("bench.yaml"),
            host="10.0.0.2",
            port=9000,
            max_steps=7,
        )
        self.assertEqual(command[0], "/tmp/jimbo-live")
        self.assertIn("--policy", command)
        self.assertEqual(command[command.index("--policy") + 1], "external")
        self.assertEqual(command[command.index("--host") + 1], "10.0.0.2")
        self.assertEqual(command[command.index("--port") + 1], "9000")
        self.assertEqual(command[command.index("--max-steps") + 1], "7")
        for forbidden in ("start", "restore", "force_blind", "seed", "deck"):
            self.assertNotIn(forbidden, command)


class QSelectionTest(unittest.TestCase):
    def test_scores_are_chosen_by_q_and_risk(self) -> None:
        decision = {
            "legal_actions": [
                {"index": 0, "key": "a", "action": "LeaveShop"},
                {"index": 1, "key": "b", "action": "Reroll"},
            ],
            "legal_mask": [1, 1],
            "observation": {},
        }
        scores = [
            QActionScore(0, "a", 0.20, 3.0),
            QActionScore(1, "b", 0.90, 2.0),
        ]
        with mock.patch(
            "jimbo_rl.live_loop._score_q_decision", return_value=scores
        ) as score:
            chosen = select_q_action(
                object(),
                decision,
                device=torch.device("cpu"),
                risk_epsilon=0.05,
            )
        self.assertEqual(chosen, 1)
        score.assert_called_once()

    def test_skip_is_masked_before_q_selection(self) -> None:
        decision = {
            "stage": "pre_blind",
            "ante": 1,
            "legal_actions": [
                {
                    "index": 0,
                    "key": "select_blind:small",
                    "action": {"SelectBlind": "Small"},
                },
                {
                    "index": 1,
                    "key": "skip_blind:small",
                    "action": {"SkipBlind": "Small"},
                },
            ],
            "legal_mask": [1, 1],
            "observation": {},
        }
        scores = [
            QActionScore(0, "select_blind:small", 0.20, 3.0),
            QActionScore(1, "skip_blind:small", 0.90, 2.0),
        ]
        with mock.patch(
            "jimbo_rl.live_loop._score_q_decision",
            return_value=scores,
        ):
            masked = select_q_action(
                object(),
                decision,
                device=torch.device("cpu"),
                risk_epsilon=0.05,
                skip_min_ante=9,
            )
            unmasked = select_q_action(
                object(),
                decision,
                device=torch.device("cpu"),
                risk_epsilon=0.05,
                skip_min_ante=0,
            )
        self.assertEqual(masked, 0)
        self.assertEqual(unmasked, 1)

    def test_skip_fallback_keeps_skip_when_it_is_the_only_action(self) -> None:
        decision = {
            "stage": "pre_blind",
            "ante": 1,
            "legal_actions": [
                {
                    "index": 0,
                    "key": "skip_blind:small",
                    "action": {"SkipBlind": "Small"},
                }
            ],
            "legal_mask": [1],
            "observation": {},
        }
        scores = [QActionScore(0, "skip_blind:small", 0.90, 2.0)]
        with mock.patch(
            "jimbo_rl.live_loop._score_q_decision",
            return_value=scores,
        ):
            chosen = select_q_action(
                object(),
                decision,
                device=torch.device("cpu"),
                risk_epsilon=0.05,
                skip_min_ante=9,
            )
        self.assertEqual(chosen, 0)

    def test_skip_mask_defaults_to_checkpoint_training_value(self) -> None:
        model = mock.Mock()
        model.checkpoint_extra = {"args": {"skip_min_ante": 9}}
        self.assertEqual(_resolve_skip_min_ante(None, model), 9)
        self.assertEqual(_resolve_skip_min_ante(0, model), 0)
        model.checkpoint_extra = {}
        self.assertEqual(_resolve_skip_min_ante(None, model), 0)


class DriveBridgeTest(unittest.TestCase):
    def _write_fake_bridge(self, directory: Path) -> Path:
        path = directory / "fake_bridge.py"
        path.write_text(FAKE_BRIDGE, encoding="utf-8")
        path.chmod(0o755)
        return path

    def _write_fake_value_bridge(self, directory: Path) -> Path:
        path = directory / "fake_value_bridge.py"
        path.write_text(FAKE_VALUE_BRIDGE, encoding="utf-8")
        path.chmod(0o755)
        return path

    def test_value_bridge_probe_round_trip(self) -> None:
        seen: list[int] = []

        def selector(decision, probe):
            probes = probe([0, 1])
            seen.extend(entry["action_index"] for entry in probes)
            return 1

        with tempfile.TemporaryDirectory() as directory:
            bridge = self._write_fake_value_bridge(Path(directory))
            result = drive_bridge(
                [str(bridge)],
                selector,
                supports_probes=True,
            )

        self.assertEqual(seen, [0, 1])
        self.assertEqual(result["decisions"], 1)
        self.assertEqual(result["done"]["end_reason"], "lose")

    def test_blind_decision_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fake_blind_bridge.py"
            path.write_text(FAKE_BLIND_BRIDGE, encoding="utf-8")
            path.chmod(0o755)
            result = drive_bridge([str(path)], lambda decision: 1)

        self.assertEqual(result["decisions"], 1)
        self.assertEqual(result["done"]["end_reason"], "step_cap")

    def test_fake_bridge_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bridge = self._write_fake_bridge(Path(directory))
            result = drive_bridge([str(bridge)], lambda decision: 1)

        self.assertEqual(result["decisions"], 1)
        self.assertEqual(result["start"]["teacher"], "test-teacher")
        self.assertEqual(result["done"]["end_reason"], "lose")
        self.assertFalse(result["done"]["win"])

    def test_invalid_action_is_rejected_before_sending(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bridge = self._write_fake_bridge(Path(directory))
            with self.assertRaises(LiveLoopError):
                drive_bridge([str(bridge)], lambda decision: 9)

    def test_done_validation_rejects_bad_terminal_fields(self) -> None:
        _validate_done(
            {
                "win": True,
                "final_ante": 8,
                "end_reason": "win",
                "steps": 42,
            }
        )
        with self.assertRaises(LiveLoopError):
            _validate_done(
                {
                    "win": True,
                    "final_ante": 8,
                    "end_reason": "lose",
                    "steps": 42,
                }
            )
        with self.assertRaises(LiveLoopError):
            _validate_done({"win": True, "final_ante": 8, "steps": 42})


class SurvivalQSelectionTest(unittest.TestCase):
    def _decision(self) -> dict:
        return {
            "stage": "shop",
            "ante": 1,
            "legal_actions": [
                {"index": 0, "key": "cash_out", "action": "CashOut"},
                {"index": 1, "key": "leave_shop", "action": "LeaveShop"},
            ],
            "legal_mask": [1, 1],
            "observation": {"stage": "shop", "ante": 1},
        }

    def test_survival_head_selects_by_survival_score(self) -> None:
        scores = [
            QActionScore(0, "cash_out", 0.90, 30.0, None, 0.20),
            QActionScore(1, "leave_shop", 0.10, 2.0, None, 0.80),
        ]
        weights = (0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3)
        with mock.patch(
            "jimbo_rl.live_loop._score_q_decision", return_value=scores
        ) as scorer:
            survived = select_q_action(
                object(),
                self._decision(),
                device=torch.device("cpu"),
                risk_epsilon=0.05,
                q_head="survival",
                policy_weights=weights,
                cleared=4,
            )
            legacy = select_q_action(
                object(),
                self._decision(),
                device=torch.device("cpu"),
                risk_epsilon=0.05,
                q_head="win",
            )
        self.assertEqual(survived, 1)
        self.assertEqual(legacy, 0)
        self.assertEqual(scorer.call_args_list[0].kwargs["cleared"], 4)
        self.assertEqual(scorer.call_args_list[0].kwargs["policy_weights"], weights)
        self.assertEqual(
            scorer.call_args_list[1].kwargs["policy_weights"],
            DEFAULT_POLICY_WEIGHTS,
        )

    def test_missing_survival_scores_raise(self) -> None:
        scores = [QActionScore(0, "cash_out", 0.90, 30.0)]
        with mock.patch(
            "jimbo_rl.live_loop._score_q_decision", return_value=scores
        ):
            with self.assertRaisesRegex(ValueError, "requires survival_score"):
                select_q_action(
                    object(),
                    self._decision(),
                    device=torch.device("cpu"),
                    risk_epsilon=0.05,
                    q_head="survival",
                )

    def test_parser_accepts_survival_and_default_weights(self) -> None:
        args = build_arg_parser().parse_args(["--checkpoint", "model.pt"])
        self.assertEqual(args.q_head, "win")
        self.assertIsNone(args.survival_policy_weights)
        self.assertEqual(
            parse_survival_weights(
                DEFAULT_POLICY_WEIGHTS,
                name="--survival-policy-weights",
            ),
            DEFAULT_POLICY_WEIGHTS,
        )
        survival = build_arg_parser().parse_args(
            ["--checkpoint", "model.pt", "--q-head", "survival"]
        )
        self.assertEqual(survival.q_head, "survival")

    def test_invalid_weights_are_rejected_before_spawning(self) -> None:
        args = build_arg_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--survival-policy-weights",
                "1,2",
            ]
        )
        with self.assertRaisesRegex(
            LiveLoopError, "survival-policy-weights"
        ):
            _run(args)


if __name__ == "__main__":
    unittest.main()
