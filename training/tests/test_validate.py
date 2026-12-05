"""F0/F1 dataset validation tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from jimbo_rl.schema import validate_transition
from jimbo_rl.validate import _log_provenance, validate_records

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


def _records():
    raw = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
    for record in raw:
        record["schema_version"] = 5
    terminal = next(record for record in raw if record["done"])
    terminal["ante_cap"] = 8
    terminal["won_game"] = False
    return [validate_transition(record) for record in raw]


class DatasetValidationTest(unittest.TestCase):
    def test_valid_fixture_passes(self) -> None:
        report = validate_records(_records())
        self.assertEqual(report.errors, [])
        self.assertEqual(report.runs, 1)
        self.assertEqual(report.records, 4)
        self.assertEqual(report.losses, 1)
        self.assertEqual(report.wins, 0)

    def test_terminal_reward_must_match(self) -> None:
        records = _records()
        terminal = next(record for record in records if record.done)
        report = validate_records([replace(terminal, reward=1.0) if r is terminal else r for r in records])
        self.assertTrue(any("win terminal reward" in error or "lose terminal reward" in error for error in report.errors))

    def test_nonterminal_reward_must_be_zero(self) -> None:
        records = _records()
        report = validate_records(
            [replace(record, reward=0.5) if not record.done else record for record in records]
        )
        self.assertTrue(any("non-terminal reward" in error for error in report.errors))

    def test_chosen_action_must_match_legal_index(self) -> None:
        records = _records()
        record = next(record for record in records if record.chosen_action_index is not None)
        report = validate_records(
            [replace(item, chosen_action={"BuyJoker": 99}) if item is record else item for item in records]
        )
        self.assertTrue(any("chosen_action does not match" in error for error in report.errors))

    def test_blind_sell_and_continue_actions_are_allowed(self) -> None:
        records = _records()
        blind = next(
            record
            for record in records
            if record.stage == "blind" and not record.done
        )
        legal_actions = (
            {
                "index": 0,
                "key": "sell_joker:0",
                "action": {"SellJoker": 0},
            },
            {
                "index": 1,
                "key": "continue_blind",
                "action": "ContinueBlind",
            },
        )
        updated = replace(
            blind,
            legal_actions=legal_actions,
            legal_mask=(1, 1),
            chosen_action_index=1,
            chosen_action="ContinueBlind",
        )
        report = validate_records(
            [updated if record is blind else record for record in records]
        )
        self.assertEqual(report.errors, [])

    def test_won_game_must_match_terminal(self) -> None:
        records = _records()
        terminal = next(record for record in records if record.done)
        report = validate_records(
            [replace(terminal, won_game=True) if r is terminal else r for r in records]
        )
        self.assertTrue(any("won_game" in error for error in report.errors))

    def test_win_terminal_must_end_at_cap(self) -> None:
        records = _records()
        terminal = next(record for record in records if record.done)
        win = replace(
            terminal,
            end_reason="win",
            win=True,
            final_ante=5,
            ante_cap=8,
            won_game=False,
            reward=1.0,
        )
        report = validate_records([win if record is terminal else record for record in records])
        self.assertTrue(any("final_ante 5 != ante_cap 8" in error for error in report.errors))

    def test_terminal_requires_ante_cap(self) -> None:
        records = _records()
        terminal = next(record for record in records if record.done)
        report = validate_records(
            [replace(terminal, ante_cap=None) if r is terminal else r for r in records]
        )
        self.assertTrue(any("must set ante_cap" in error for error in report.errors))

    def test_step_cap_has_zero_reward_and_no_win(self) -> None:
        records = _records()
        terminal = next(record for record in records if record.done)
        capped = replace(
            terminal,
            end_reason="step_cap",
            win=None,
            final_ante=terminal.final_ante,
            ante_cap=8,
            won_game=None,
            reward=0.0,
        )
        report = validate_records([capped if r is terminal else r for r in records])
        self.assertEqual(report.errors, [])
        self.assertEqual(report.step_caps, 1)

    def test_log_provenance_is_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            path.write_text(
                "build: rev=abc123 dirty=clean sim_rev=def456 sim_dirty=dirty "
                "threads=16 config_hash=0xfeed\n"
                "runtime: rev=abc123 dirty=clean sim_rev=def456 sim_dirty=dirty\n"
                "micro: MicroConfig { worlds: 8 }\n",
                encoding="utf-8",
            )
            provenance = _log_provenance(Path(directory))
        self.assertEqual(provenance["git_rev"], ["abc123"])
        self.assertEqual(provenance["sim_rev"], ["def456"])
        self.assertEqual(provenance["threads"], [16])
        self.assertEqual(provenance["config_hash"], ["0xfeed"])
        self.assertEqual(provenance["micro"], ["MicroConfig { worlds: 8 }"])

    def test_log_provenance_accepts_policy_hash_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            path.write_text(
                "build: rev=abc123 dirty=dirty sim_rev=def456 sim_dirty=clean "
                "threads=16 policy=teacher5 policy_hash=0xabc config_hash=0xfeed\n"
                "runtime: rev=abc123 dirty=dirty sim_rev=def456 sim_dirty=clean\n",
                encoding="utf-8",
            )
            provenance = _log_provenance(Path(directory))
        self.assertEqual(provenance["git_rev"], ["abc123"])
        self.assertEqual(provenance["threads"], [16])
        self.assertEqual(provenance["config_hash"], ["0xfeed"])

    def test_manifest_records_counts_and_policy(self) -> None:
        report = validate_records(_records(), policy="teacher3", role="winning-corpus")
        payload = report.as_dict(policy="teacher3", role="winning-corpus")
        self.assertEqual(payload["dataset"]["runs"], 1)
        self.assertEqual(payload["dataset"]["records"], 4)
        self.assertEqual(payload["policy"], "teacher3")
        self.assertEqual(payload["role"], "winning-corpus")
        self.assertIn("provenance", payload)
        self.assertIn("coverage", payload)


if __name__ == "__main__":
    unittest.main()
