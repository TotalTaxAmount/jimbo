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
    load_runs,
    split_run_groups,
)
from jimbo_rl.schema import (  # noqa: E402
    DEPTH_BINS,
    DEPTH_MAX_ANTE,
    DEPTH_MIN_ANTE,
    SchemaError,
    load_jsonl,
    validate_transition,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


class FixtureTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = load_jsonl(FIXTURE)

    def test_fixture_loads_and_validates(self) -> None:
        self.assertEqual(len(self.records), 4)
        for record in self.records:
            self.assertEqual(record.schema_version, 5)
            self.assertEqual(record.schema_name, "jimbo.macro.transition")
            self.assertEqual(record.observation.schema_version, 3)
            self.assertEqual(record.observation.schema_name, "jimbo.macro.observation")
        self.assertEqual({record.run_id for record in self.records}, {"24301-0"})
        self.assertEqual(sum(1 for record in self.records if record.exploratory), 2)

    def test_load_runs_reports_file_progress(self) -> None:
        calls: list[tuple[int, int, Path | None]] = []
        build = load_runs(
            [FIXTURE],
            progress=lambda done, total, path: calls.append((done, total, path)),
        )
        self.assertEqual(len(build.runs), 1)
        self.assertEqual(calls[0], (0, 1, None))
        self.assertEqual(calls[-1][0:2], (1, 1))
        self.assertEqual(calls[-1][2], FIXTURE)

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

    def test_transition_v5_accepts_observation_v2(self) -> None:
        raw = copy.deepcopy(self.records[0].raw)
        raw["schema_version"] = 5
        raw["observation"]["schema_version"] = 2
        raw["observation"]["micro_context"] = {
            "last_blind": {
                "p_clear": 0.75,
                "expected_cash": 4.0,
                "margin": 12.5,
                "cleared": True,
                "ante": 1,
                "blind": "small",
            }
        }
        raw["next_observation"]["schema_version"] = 2
        raw["next_observation"]["micro_context"] = {
            "current_blind": {"p_clear": 0.5, "expected_cash": 2.0}
        }
        v2 = validate_transition(raw)
        self.assertEqual(v2.observation.schema_version, 2)
        self.assertIsNone(v2.observation.deck)
        self.assertIsNone(v2.observation.stake)
        last = v2.observation.micro_context["last_blind"]
        self.assertEqual(last["p_clear"], 0.75)
        self.assertEqual(last["margin"], 12.5)
        self.assertTrue(last["cleared"])
        current = v2.next_observation.micro_context["current_blind"]
        self.assertEqual(current["expected_cash"], 2.0)

    def test_transition_v5_accepts_observation_v3_setup(self) -> None:
        raw = copy.deepcopy(self.records[0].raw)
        raw["schema_version"] = 5
        raw["observation"]["schema_version"] = 3
        raw["observation"]["deck"] = "Erratic"
        raw["observation"]["stake"] = "Gold"

        record = validate_transition(raw)
        self.assertEqual(record.observation.schema_version, 3)
        self.assertEqual(record.observation.deck, "Erratic")
        self.assertEqual(record.observation.stake, "Gold")

    def test_observation_v3_requires_deck_and_stake(self) -> None:
        base = copy.deepcopy(self.records[0].raw)
        base["schema_version"] = 5
        base["observation"]["schema_version"] = 3
        base["observation"]["deck"] = "Red"
        base["observation"]["stake"] = "White"

        for field in ("deck", "stake"):
            with self.subTest(field=field, case="missing"):
                raw = copy.deepcopy(base)
                del raw["observation"][field]
                with self.assertRaisesRegex(SchemaError, field):
                    validate_transition(raw)
            with self.subTest(field=field, case="empty"):
                raw = copy.deepcopy(base)
                raw["observation"][field] = ""
                with self.assertRaisesRegex(SchemaError, field):
                    validate_transition(raw)
            with self.subTest(field=field, case="not-a-string"):
                raw = copy.deepcopy(base)
                raw["observation"][field] = 3
                with self.assertRaisesRegex(SchemaError, field):
                    validate_transition(raw)

    def test_v2_micro_context_rejects_bad_fields(self) -> None:
        raw = copy.deepcopy(self.records[0].raw)
        raw["observation"]["schema_version"] = 2

        raw["observation"]["micro_context"] = {"last_blind": {"p_clear": "high"}}
        with self.assertRaisesRegex(SchemaError, "expected finite number"):
            validate_transition(raw)

        raw["observation"]["micro_context"] = {"last_blind": {"cleared": "yes"}}
        with self.assertRaisesRegex(SchemaError, "expected boolean"):
            validate_transition(raw)

        raw["observation"]["micro_context"] = {"last_blind": {"ante": -1}}
        with self.assertRaisesRegex(SchemaError, "must be >= 0"):
            validate_transition(raw)

        raw["observation"]["micro_context"] = {"current_blind": {"p_clear": float("nan")}}
        with self.assertRaisesRegex(SchemaError, "non-finite"):
            validate_transition(raw)


    def _blind_with_legal_actions(self, actions, *, mask=None):
        raw = copy.deepcopy(self.records[2].raw)
        raw["schema_version"] = 5
        raw["legal_actions"] = actions
        raw["legal_mask"] = mask if mask is not None else [1] * len(actions)
        return raw

    def test_blind_accepts_use_consumable_legal_actions(self) -> None:
        raw = self._blind_with_legal_actions(
            [
                {
                    "index": 0,
                    "key": "use_consumable:0:[0]",
                    "action": {"UseConsumable": {"index": 0, "targets": [0]}},
                },
                {
                    "index": 1,
                    "key": "use_consumable:0:[0,1]",
                    "action": {"UseConsumable": {"index": 0, "targets": [0, 1]}},
                },
            ]
        )
        raw["chosen_action_index"] = 1
        raw["chosen_action"] = {"UseConsumable": {"index": 0, "targets": [0, 1]}}

        record = validate_transition(raw)
        self.assertEqual(record.stage, "blind")
        self.assertEqual(len(record.legal_actions), 2)
        self.assertEqual(record.chosen_action_index, 1)
        self.assertEqual(
            record.chosen_action,
            {"UseConsumable": {"index": 0, "targets": [0, 1]}},
        )

    def test_blind_accepts_sell_and_continue_legal_actions(self) -> None:
        raw = self._blind_with_legal_actions(
            [
                {
                    "index": 0,
                    "key": "sell_joker:1",
                    "action": {"SellJoker": 1},
                },
                {
                    "index": 1,
                    "key": "sell_consumable:0",
                    "action": {"SellConsumable": 0},
                },
                {
                    "index": 2,
                    "key": "use_consumable:0:[0]",
                    "action": {"UseConsumable": {"index": 0, "targets": [0]}},
                },
                {
                    "index": 3,
                    "key": "continue_blind",
                    "action": "ContinueBlind",
                },
            ]
        )
        raw["chosen_action_index"] = 3
        raw["chosen_action"] = "ContinueBlind"

        record = validate_transition(raw)
        self.assertEqual(record.stage, "blind")
        self.assertEqual(len(record.legal_actions), 4)
        self.assertEqual(record.chosen_action_index, 3)
        self.assertEqual(record.chosen_action, "ContinueBlind")

    def test_blind_rejects_other_legal_actions(self) -> None:
        for action in (
            "Reroll",
            {"BuyJoker": 0},
            {"PickPackCard": {"index": 0, "targets": []}},
            {"SellJoker": -1},
            {"ContinueBlind": {"unexpected": True}},
        ):
            raw = self._blind_with_legal_actions(
                [{"index": 0, "key": "other", "action": action}]
            )
            with self.assertRaisesRegex(SchemaError, "SellJoker"):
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
        self.assertEqual(run.depth_label, 5)  # ante 5 stays exact
        self.assertTrue(run.depth_label_exact)
        self.assertTrue(run.labeled)
        self.assertEqual(run.exclusion_reason, None)

    def test_complete_runs_are_not_skipped(self) -> None:
        summary = dataset_summary(build_runs(self.records).runs)
        self.assertEqual(summary["runs"], 1)
        self.assertEqual(summary["records"], 4)
        self.assertEqual(summary["labeled_runs"], 1)

    def test_clamp_depth_bounds(self) -> None:
        self.assertEqual(clamp_depth(1), 1)
        self.assertEqual(clamp_depth(3), 3)
        self.assertEqual(clamp_depth(6), 6)
        self.assertEqual(clamp_depth(7), 7)
        self.assertEqual(clamp_depth(38), 38)
        self.assertEqual(clamp_depth(99), DEPTH_MAX_ANTE)
        self.assertEqual(clamp_depth(0), DEPTH_MIN_ANTE)

    def test_depth_constants_cover_the_full_terminal_range(self) -> None:
        self.assertEqual(DEPTH_MIN_ANTE, 1)
        self.assertEqual(DEPTH_MAX_ANTE, 38)
        self.assertEqual(DEPTH_BINS, 38)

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

    def test_v5_terminal_labels_are_accepted_and_typed(self) -> None:
        raw = copy.deepcopy(self.records[-1].raw)
        raw["schema_version"] = 5
        raw["final_ante"] = 9
        raw["ante_cap"] = 10
        raw["won_game"] = True
        record = validate_transition(raw)
        self.assertEqual(record.schema_version, 5)
        self.assertEqual(record.ante_cap, 10)
        self.assertTrue(record.won_game)

        negative = copy.deepcopy(raw)
        negative["ante_cap"] = -1
        with self.assertRaisesRegex(SchemaError, "ante_cap"):
            validate_transition(negative)

        wrong_type = copy.deepcopy(raw)
        wrong_type["won_game"] = "yes"
        with self.assertRaisesRegex(SchemaError, "won_game"):
            validate_transition(wrong_type)

    def _v5_terminal(
        self,
        run_id: str,
        *,
        final_ante: int,
        end_reason: str,
        win: bool | None,
        won_game: bool | None,
        ante_cap: int,
    ):
        return dataclasses.replace(
            self.records[-1],
            run_id=run_id,
            seed=100,
            schema_version=5,
            final_ante=final_ante,
            end_reason=end_reason,
            win=win,
            won_game=won_game,
            ante_cap=ante_cap,
        )

    def test_v5_endless_loss_at_nine_is_a_game_win(self) -> None:
        terminal = self._v5_terminal(
            "endless-9",
            final_ante=9,
            end_reason="lose",
            win=False,
            won_game=True,
            ante_cap=10,
        )
        run = build_runs([terminal]).runs[0]
        self.assertEqual(run.win_label, 1)
        self.assertEqual(run.depth_label_raw, 9)
        self.assertEqual(run.depth_label, 9)
        self.assertTrue(run.depth_label_exact)
        self.assertTrue(run.labeled)

    def test_v5_loss_at_eight_is_a_game_loss(self) -> None:
        terminal = self._v5_terminal(
            "loss-8",
            final_ante=8,
            end_reason="lose",
            win=False,
            won_game=False,
            ante_cap=10,
        )
        run = build_runs([terminal]).runs[0]
        self.assertEqual(run.win_label, 0)
        self.assertEqual(run.depth_label_raw, 8)
        self.assertEqual(run.depth_label, 8)
        self.assertTrue(run.depth_label_exact)
        self.assertTrue(run.labeled)

    def test_v5_win_at_eight_is_a_game_win(self) -> None:
        terminal = self._v5_terminal(
            "win-8",
            final_ante=8,
            end_reason="win",
            win=True,
            won_game=True,
            ante_cap=8,
        )
        run = build_runs([terminal]).runs[0]
        self.assertEqual(run.win_label, 1)
        self.assertEqual(run.depth_label, 8)
        self.assertTrue(run.depth_label_exact)
        self.assertTrue(run.labeled)

    def test_v5_endless_win_at_ten_keeps_depth_ten(self) -> None:
        terminal = self._v5_terminal(
            "win-10",
            final_ante=10,
            end_reason="win",
            win=True,
            won_game=True,
            ante_cap=10,
        )
        run = build_runs([terminal]).runs[0]
        self.assertEqual(run.win_label, 1)
        self.assertEqual(run.depth_label, 10)
        self.assertTrue(run.depth_label_exact)
        self.assertTrue(run.labeled)

    def test_early_losses_keep_exact_depth_labels(self) -> None:
        for ante in (1, 3, 6):
            with self.subTest(ante=ante):
                terminal = self._v5_terminal(
                    f"early-loss-{ante}",
                    final_ante=ante,
                    end_reason="lose",
                    win=False,
                    won_game=False,
                    ante_cap=10,
                )
                run = build_runs([terminal]).runs[0]
                self.assertEqual(run.depth_label_raw, ante)
                self.assertEqual(run.depth_label, ante)
                self.assertTrue(run.depth_label_exact)
                self.assertTrue(run.labeled)

    def test_v5_cap_below_eight_masks_win_but_keeps_depth(self) -> None:
        terminal = self._v5_terminal(
            "cap-1",
            final_ante=1,
            end_reason="win",
            win=True,
            won_game=None,
            ante_cap=1,
        )
        build = build_runs([terminal])
        self.assertEqual(build.skipped, ())
        run = build.runs[0]
        self.assertIsNone(run.win_label)
        self.assertEqual(run.depth_label_raw, 1)
        self.assertEqual(run.depth_label, 1)
        self.assertTrue(run.depth_label_exact)
        self.assertFalse(run.labeled)
        self.assertEqual(run.exclusion_reason, "masked_win")

    def test_dataset_summary_reflects_v5_game_labels(self) -> None:
        records = [
            self._v5_terminal(
                "win-8",
                final_ante=8,
                end_reason="win",
                win=True,
                won_game=True,
                ante_cap=8,
            ),
            self._v5_terminal(
                "endless-9",
                final_ante=9,
                end_reason="lose",
                win=False,
                won_game=True,
                ante_cap=10,
            ),
            self._v5_terminal(
                "loss-8",
                final_ante=8,
                end_reason="lose",
                win=False,
                won_game=False,
                ante_cap=10,
            ),
            self._v5_terminal(
                "masked-cap-1",
                final_ante=1,
                end_reason="win",
                win=True,
                won_game=None,
                ante_cap=1,
            ),
        ]
        summary = dataset_summary(build_runs(records).runs)
        self.assertEqual(summary["runs"], 4)
        self.assertEqual(summary["labeled_runs"], 3)
        self.assertEqual(summary["wins"], 2)
        self.assertEqual(summary["losses"], 1)
        self.assertEqual(summary["masked_runs"], 1)

    def test_unknown_top_level_version_is_rejected(self) -> None:
        for version in (2, 6):
            raw = copy.deepcopy(self.records[0].raw)
            raw["schema_version"] = version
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
