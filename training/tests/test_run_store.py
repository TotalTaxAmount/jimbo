"""Tests for the SQLite telemetry store."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.run_store import (  # noqa: E402
    RunStore,
    blind_summary,
    catalog,
    connect_readonly,
    counts,
    episodes_page,
    flatten_numeric,
    import_run_dir,
    max_ids,
    recent_decisions,
    recent_events,
    run_start,
    runs,
    series,
)


def decision_event(episode: int = 0, seed: int = 7) -> dict:
    return {
        "event": "decision",
        "ts": 10.0 + episode,
        "episode": episode,
        "seed": seed,
        "step": 4,
        "stage": "shop",
        "ante": 2,
        "blind": "big",
        "next_blind": "boss",
        "money": 12.0,
        "chosen_key": "shop/buy_joker:0",
        "q_head": "win",
        "legal_actions": ["shop/buy_joker:0", "shop/leave_shop"],
        "q_values": [0.1, -0.2],
        "epsilon": 0.05,
        "micro_context": {
            "last_blind": {
                "ante": 1,
                "blind": "small",
                "cleared": True,
                "p_clear": 0.9,
                "expected_cash": 10.0,
                "margin": 44.0,
            }
        },
    }


def episode_event(episode: int = 0, seed: int = 7, win: bool = True) -> dict:
    return {
        "event": "episode",
        "ts": 20.0 + episode,
        "episode": episode,
        "seed": seed,
        "win": win,
        "final_ante": 3,
        "steps": 80,
        "reward_sum": 3.5,
        "epsilon": 0.04,
        "training_steps": 60,
        "end_reason": "win" if win else "lose",
        "fixture": False,
        "episode_action_kind_counts": {"buy_joker": 3, "sell_joker": 1},
        "extra": {"batch_size": 4},
    }


class FlattenNumericTest(unittest.TestCase):
    def test_nested_numeric_values_are_dotted(self) -> None:
        values = flatten_numeric(
            {
                "episode": 4,
                "win": 1.0,
                "flag": True,
                "ratio": float("nan"),
                "nested": {"buy_joker": 3, "ratio": 0.25},
                "extra": {"batch_size": 4},
                "ante_histogram": {"1": 2},
            }
        )
        self.assertEqual(values["win"], 1.0)
        self.assertEqual(values["nested.buy_joker"], 3.0)
        self.assertEqual(values["nested.ratio"], 0.25)
        self.assertEqual(values["extra.batch_size"], 4.0)
        self.assertNotIn("episode", values)
        self.assertNotIn("flag", values)
        self.assertNotIn("ratio", values)
        self.assertNotIn("ante_histogram.1", values)


class RunStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.path = self.root / "telemetry.sqlite3"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_sample(self, retention: int = 100) -> None:
        store = RunStore(
            self.path, run_id="test-run", retention=retention, batch_seconds=0.01
        )
        store.emit({"event": "run_start", "ts": 1.0, "seed": 7, "config": {"a": 1}})
        store.emit(decision_event(0))
        store.emit(episode_event(0, win=True))
        store.emit({"event": "train_step", "ts": 15.0, "episode": 0, "loss": 0.3})
        store.emit(decision_event(1))
        store.emit(episode_event(1, win=False))
        store.flush()
        store.close()

    def test_rows_are_queryable(self) -> None:
        self._write_sample()
        conn = connect_readonly(self.path)
        try:
            self.assertEqual(
                counts(conn)["episodes"],
                2,
            )
            self.assertEqual(counts(conn)["wins"], 1)
            page = episodes_page(conn)
            self.assertEqual(page["total"], 2)
            self.assertEqual(page["episodes"][0]["episode"], 1)
            self.assertEqual(
                page["episodes"][0]["episode_action_kind_counts"]["buy_joker"],
                3,
            )
            self.assertIn(
                "episode_action_kind_counts.buy_joker",
                [item["key"] for item in catalog(conn)],
            )
            self.assertIn("extra.batch_size", [item["key"] for item in catalog(conn)])
            live = runs(conn)
            self.assertEqual(len(live), 2)
            self.assertEqual({item["status"] for item in live}, {"done"})
            blinds = blind_summary(conn)
            self.assertEqual(len(blinds), 1)
            self.assertEqual(blinds[0]["cleared"], 2)
            self.assertEqual(run_start(conn)["seed"], 7)
            self.assertEqual(max_ids(conn)["episode"], 1)
        finally:
            conn.close()

    def test_series_supports_rolling_and_buckets(self) -> None:
        self._write_sample()
        conn = connect_readonly(self.path)
        try:
            raw = series(conn, "win")
            self.assertEqual(raw["points"], [[0, 1.0], [1, 0.0]])
            rolled = series(conn, "win", rolling=2)
            self.assertEqual(rolled["points"][0][1], 1.0)
            self.assertEqual(rolled["points"][1][1], 0.5)
            bucketed = series(conn, "win", points=1)
            self.assertEqual(bucketed["bucket"], 2)
            self.assertEqual(len(bucketed["points"]), 1)
            self.assertEqual(bucketed["points"][0][1], 0.5)
            missing = series(conn, "missing")
            self.assertEqual(missing["points"], [])
        finally:
            conn.close()

    def test_recent_rows_expose_their_ids(self) -> None:
        self._write_sample()
        conn = connect_readonly(self.path)
        try:
            decisions = recent_decisions(conn, after_id=0, limit=10)
            self.assertEqual(len(decisions), 2)
            self.assertEqual(decisions[-1]["chosen_key"], "shop/buy_joker:0")
            self.assertIn("_id", decisions[0])
            self.assertIn("ts", decisions[0])
            events = recent_events(conn, after_id=0, limit=10)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event"], "train_step")
        finally:
            conn.close()

    def test_retention_prunes_old_decisions(self) -> None:
        store = RunStore(self.path, retention=1, batch_seconds=0.01)
        store.emit(decision_event(0))
        store.emit(episode_event(0))
        store.emit(decision_event(5))
        store.emit(episode_event(5))
        store.flush()
        store.close()
        conn = connect_readonly(self.path)
        try:
            remaining = recent_decisions(conn, after_id=0, limit=10)
            self.assertEqual([item["episode"] for item in remaining], [5])
            self.assertEqual(counts(conn)["episodes"], 2)
        finally:
            conn.close()


class ImportTest(unittest.TestCase):
    def test_import_metrics_and_events(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = [
                {
                    "episode": 0,
                    "seed": 5,
                    "win": True,
                    "final_ante": 4,
                    "ante_histogram": {"1": 1, "2": 1},
                },
                {"episode": 1, "seed": 6, "win": False, "final_ante": 2},
            ]
            (root / "metrics.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in metrics),
                encoding="utf-8",
            )
            events = [
                {"event": "run_start", "ts": 1.0, "seed": 5},
                decision_event(0, seed=5),
            ]
            (root / "events.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in events),
                encoding="utf-8",
            )
            result = import_run_dir(root)
            self.assertTrue(Path(result["db"]).is_file())
            conn = connect_readonly(result["db"])
            try:
                self.assertEqual(counts(conn)["episodes"], 2)
                self.assertEqual(len(recent_decisions(conn)), 1)
                self.assertEqual(series(conn, "final_ante")["points"][0], [0, 4.0])
                page = episodes_page(conn)
                first = next(
                    row for row in page["episodes"] if row["episode"] == 0
                )
                self.assertEqual(first["ante_histogram"], {"1": 1, "2": 1})
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
