"""Standard-library tests for JSONL loading, run labels, and run-level splits."""

from __future__ import annotations

import copy
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.dataset import (  # noqa: E402
    build_runs,
    clamp_depth,
    dataset_summary,
    expand_paths,
    iter_samples,
    split_run_groups,
)
from jimbo_rl.schema import (  # noqa: E402
    DEPTH_MAX_ANTE,
    DEPTH_MIN_ANTE,
    SchemaError,
    load_jsonl,
    validate_transition,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = (
    REPOSITORY_ROOT / "src" / "engine" / "macros" / "fixtures" / "transitions_v3_sample.jsonl"
)


class FixtureTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = load_jsonl(FIXTURE)

    def test_fixture_loads_and_validates(self) -> None:
        self.assertEqual(len(self.records), 4)
        for record in self.records:
            self.assertEqual(record.schema_version, 3)
            self.assertEqual(record.schema_name, "jimbo.macro.transition")
            self.assertEqual(record.observation.schema_version, 1)
            self.assertEqual(record.observation.schema_name, "jimbo.macro.observation")
        self.assertEqual({record.run_id for record in self.records}, {"24301-0"})
        self.assertEqual(sum(1 for record in self.records if record.exploratory), 2)

    def test_hidden_hand_identity_leak_is_rejected(self) -> None:
        raw = copy.deepcopy(self.records[1].raw)
        raw["observation"]["hand"][0]["hidden"] = True
        # Keep the id/rank/suit in place: this is exactly the leak we reject.
        raw["observation"]["hidden_hand_count"] = 1
        raw["observation"]["hidden_card_count"] = max(
            1, raw["observation"]["hidden_card_count"]
        )
        with self.assertRaisesRegex(SchemaError, "leaked"):
            validate_transition(raw)

    def test_hidden_joker_identity_leak_is_rejected(self) -> None:
        raw = copy.deepcopy(self.records[3].raw)
        joker = raw["observation"]["jokers"][0]
        joker["hidden"] = True
        raw["observation"]["hidden_joker_count"] = 1
        # key/name/edition/state still identify the Joker.
        with self.assertRaisesRegex(SchemaError, "leaked"):
            validate_transition(raw)

    def test_build_runs_attaches_terminal_labels(self) -> None:
        build = build_runs(self.records)
        self.assertEqual(len(build.runs), 1)
        self.assertEqual(build.skipped, ())
        run = build.runs[0]
        self.assertEqual(run.run_id, "24301-0")
        self.assertEqual(run.terminal.end_reason, "lose")
        self.assertEqual(run.win_label, 0)
        self.assertEqual(run.depth_label_raw, 5)
        self.assertEqual(run.depth_label, DEPTH_MIN_ANTE)  # clamped 5 -> 7
        self.assertFalse(run.depth_label_exact)
        self.assertTrue(run.labeled)
        self.assertEqual(run.exclusion_reason, None)

    def test_complete_runs_are_not_skipped(self) -> None:
        summary = dataset_summary(build_runs(self.records).runs)
        self.assertEqual(summary["runs"], 1)
        self.assertEqual(summary["records"], 4)
        self.assertEqual(summary["labeled_runs"], 1)

    def test_clamp_depth_bounds(self) -> None:
        self.assertEqual(clamp_depth(1), 7)
        self.assertEqual(clamp_depth(7), 7)
        self.assertEqual(clamp_depth(38), 38)
        self.assertEqual(clamp_depth(99), DEPTH_MAX_ANTE)

    def test_incomplete_run_is_excluded_by_default(self) -> None:
        terminal = self.records[-1]
        incomplete = dataclasses.replace(
            terminal,
            done=False,
            win=None,
            final_ante=None,
            end_reason=None,
        )
        build = build_runs([incomplete])
        self.assertEqual(build.runs, ())
        self.assertEqual(build.skipped[0].reason, "incomplete")

        included = build_runs([incomplete], include_incomplete=True)
        self.assertEqual(len(included.runs), 1)
        self.assertFalse(included.runs[0].labeled)
        self.assertIsNone(included.runs[0].win_label)
        self.assertIsNone(included.runs[0].depth_label)

    def test_step_cap_is_masked_when_included(self) -> None:
        terminal = self.records[-1]
        step_capped = dataclasses.replace(
            terminal,
            win=None,
            final_ante=None,
            end_reason="step_cap",
        )
        build = build_runs([step_capped])
        self.assertEqual(build.runs, ())
        self.assertEqual(build.skipped[0].reason, "step_cap")

        included = build_runs([step_capped], include_step_cap=True)
        self.assertEqual(len(included.runs), 1)
        run = included.runs[0]
        self.assertFalse(run.labeled)
        self.assertIsNone(run.win_label)
        self.assertIsNone(run.depth_label)
        self.assertEqual(run.exclusion_reason, "step_cap")

    def test_split_by_run_is_deterministic_and_disjoint(self) -> None:
        runs = build_runs(
            [
                dataclasses.replace(
                    self.records[-1],
                    run_id=f"run-{index:02d}",
                    seed=1000 + index,
                )
                for index in range(10)
            ]
        ).runs
        self.assertEqual(len(runs), 10)

        first = split_run_groups(runs, seed=7, val_fraction=0.2, test_fraction=0.2)
        second = split_run_groups(runs, seed=7, val_fraction=0.2, test_fraction=0.2)
        self.assertEqual(
            [run.run_id for run in first.train],
            [run.run_id for run in second.train],
        )
        self.assertEqual(
            [run.run_id for run in first.val],
            [run.run_id for run in second.val],
        )
        self.assertEqual(
            [run.run_id for run in first.test],
            [run.run_id for run in second.test],
        )
        self.assertEqual(len(first.train), 6)
        self.assertEqual(len(first.val), 2)
        self.assertEqual(len(first.test), 2)
        self.assertEqual(
            len(first.train) + len(first.val) + len(first.test),
            len(runs),
        )
        ids = [run.run_id for run in first.all_runs()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_next_observation_is_not_expanded_by_default(self) -> None:
        run = build_runs(self.records).runs[0]
        default_samples = list(iter_samples([run]))
        expanded = list(iter_samples([run], include_next_observation=True))
        self.assertEqual(len(default_samples), len(run.records))
        self.assertEqual(
            len(expanded),
            len(run.records) + sum(1 for record in run.records if record.next_observation),
        )
        self.assertTrue(all(not sample.is_next_observation for sample in default_samples))

    def test_exploratory_is_retained_on_samples(self) -> None:
        run = build_runs(self.records).runs[0]
        samples = list(iter_samples([run]))
        self.assertEqual(sum(1 for sample in samples if sample.exploratory), 2)

    def test_expand_paths_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "a.jsonl"
            second = Path(temporary) / "b.jsonl"
            first.write_text("", encoding="utf-8")
            second.write_text("", encoding="utf-8")
            paths = expand_paths([str(first), str(first), str(Path(temporary) / "*.jsonl")])
            self.assertEqual(len(paths), 2)
            self.assertEqual({path.name for path in paths}, {"a.jsonl", "b.jsonl"})

    def test_v4_search_metadata_is_accepted(self) -> None:
        raw = copy.deepcopy(self.records[0].raw)
        raw["schema_version"] = 4
        raw["search"] = {
            "chosen_by_search": True,
            "chosen_key": "leave_shop",
            "stats": [],
        }
        record = validate_transition(raw)
        self.assertEqual(record.schema_version, 4)
        self.assertEqual(record.search["chosen_key"], "leave_shop")

    def test_unknown_top_level_version_is_rejected(self) -> None:
        raw = copy.deepcopy(self.records[0].raw)
        raw["schema_version"] = 2
        with self.assertRaisesRegex(SchemaError, "schema_version"):
            validate_transition(raw)

    def test_legal_mask_and_nonfinite_values_are_rejected(self) -> None:
        raw = copy.deepcopy(self.records[0].raw)
        raw["legal_mask"] = raw["legal_mask"][:-1]
        with self.assertRaisesRegex(SchemaError, "legal_mask"):
            validate_transition(raw)

        raw = copy.deepcopy(self.records[0].raw)
        raw["observation"]["money_over_interest_cap"] = float("nan")
        with self.assertRaisesRegex(SchemaError, "non-finite"):
            validate_transition(raw)


if __name__ == "__main__":
    unittest.main()
