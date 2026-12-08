"""Focused tests for the local training dashboard."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.dashboard import (  # noqa: E402
    build_state,
    create_server,
    metric_catalog,
    read_jsonl,
    read_summary,
    render_index,
    rolling_series,
    run_status,
)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


class JsonlReadingTest(unittest.TestCase):
    def test_missing_files_are_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(read_jsonl(root / "metrics.jsonl"), [])
            self.assertEqual(read_summary(root / "summary.json"), {})

    def test_malformed_and_partial_final_lines_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_bytes(
                b'{"episode": 0}\n'
                b"not json\n"
                b'{"episode": 1}\n'
                b'{"episode": 2'
            )
            self.assertEqual(read_jsonl(path), [{"episode": 0}, {"episode": 1}])

    def test_tail_returns_latest_rows_in_file_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            rows = [{"event": "tick", "n": index} for index in range(8)]
            write_jsonl(path, rows)
            tail = read_jsonl(path, limit=3, tail=True)
            self.assertEqual([row["n"] for row in tail], [5, 6, 7])

    def test_tail_skips_partial_last_line_and_keeps_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            prefix = "".join(
                json.dumps({"event": "tick", "n": index}) + "\n"
                for index in range(5)
            )
            path.write_text(prefix + '{"event": "tick", "n": 5', encoding="utf-8")
            tail = read_jsonl(path, limit=3, tail=True)
            self.assertEqual([row["n"] for row in tail], [2, 3, 4])

    def test_malformed_summary_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            path.write_text("{not json", encoding="utf-8")
            self.assertEqual(read_summary(path), {})


class MetricCatalogTest(unittest.TestCase):
    def test_discovers_numeric_top_level_and_nested_extra(self) -> None:
        rows = [
            {
                "episode": 0,
                "train_loss": 1.0,
                "extra": {"custom": 2.0, "note": "public"},
                "action_counts": {"shop/buy": 3},
                "win": True,
            },
            {
                "episode": 1,
                "train_loss": 0.5,
                "extra": {"custom": 4.0},
                "action_counts": {"shop/buy": 4},
                "win": False,
            },
        ]
        catalog = {entry["key"]: entry for entry in metric_catalog(rows)}
        self.assertIn("train_loss", catalog)
        self.assertIn("extra.custom", catalog)
        self.assertNotIn("action_counts.shop/buy", catalog)
        self.assertNotIn("episode", catalog)
        self.assertNotIn("win", catalog)
        loss = catalog["train_loss"]
        self.assertEqual(loss["latest"], 0.5)
        self.assertEqual(loss["min"], 0.5)
        self.assertEqual(loss["max"], 1.0)
        self.assertEqual(loss["count"], 2)
        self.assertEqual(catalog["extra.custom"]["latest"], 4.0)

    def test_boolean_and_non_finite_values_are_ignored(self) -> None:
        catalog = metric_catalog(
            [{"flag": True, "bad": float("nan"), "good": 3}]
        )
        self.assertEqual([entry["key"] for entry in catalog], ["good"])

    def test_empty_rows_have_empty_catalog(self) -> None:
        self.assertEqual(metric_catalog([]), [])


class RollingSeriesTest(unittest.TestCase):
    def test_trailing_mean_uses_available_prefix(self) -> None:
        rows = [
            {"episode": 0, "value": 1.0},
            {"episode": 1, "value": 3.0},
            {"episode": 2, "value": 5.0},
        ]
        series = rolling_series(rows, "value", 2)
        self.assertEqual([point["y"] for point in series], [1.0, 2.0, 4.0])
        self.assertEqual([point["x"] for point in series], [0, 1, 2])

    def test_missing_values_are_skipped(self) -> None:
        rows = [
            {"episode": 0, "value": None},
            {"episode": 1},
            {"episode": 2, "value": 4.0},
        ]
        series = rolling_series(rows, "value", 2)
        self.assertEqual(len(series), 1)
        self.assertEqual(series[0]["x"], 2)

    def test_window_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            rolling_series([], "value", 0)


class RunStatusTest(unittest.TestCase):
    def test_complete_summary_is_stopped(self) -> None:
        now = time.time()
        status = run_status(
            {"episodes_run": 10, "next_episode": 10},
            now - 1.0,
            now=now,
        )
        self.assertEqual(status["state"], "stopped")
        self.assertTrue(status["complete"])

    def test_fresh_incomplete_run_is_running_then_stale(self) -> None:
        now = time.time()
        summary = {"episodes_run": 3, "next_episode": 10}
        self.assertEqual(
            run_status(summary, now - 1.0, now=now)["state"], "running"
        )
        self.assertEqual(
            run_status(summary, now - 120.0, now=now)["state"], "stale"
        )

    def test_no_files_is_stale(self) -> None:
        status = run_status({}, None)
        self.assertEqual(status["state"], "stale")
        self.assertIsNone(status["updated_at"])


class BuildStateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        metrics = [
            {
                "episode": 0,
                "seed": 100,
                "win": True,
                "final_ante": 8,
                "steps": 40,
                "reward_sum": 10.0,
                "epsilon": 0.2,
                "train_loss": 0.5,
                "extra": {"custom": 7.0},
                "action_counts": {"shop/buy_joker": 2},
            },
            {
                "episode": 1,
                "seed": 101,
                "win": False,
                "final_ante": 4,
                "steps": 30,
                "reward_sum": 2.0,
                "epsilon": 0.1,
                "train_loss": 0.4,
                "extra": {"custom": 9.0},
                "action_counts": {"shop/buy_joker": 3},
            },
        ]
        write_jsonl(self.root / "metrics.jsonl", metrics)
        events = [
            {
                "schema": "jimbo.dashboard.event",
                "version": 1,
                "ts": 100.0,
                "run_id": "test-run",
                "source": "online_q",
                "event": "decision",
                "episode": 1,
                "stage": "shop",
                "ante": 3,
                "chosen": 0,
                "chosen_key": "leave_shop",
                "legal_actions": ["leave_shop"],
                "q_values": [0.25],
                "micro_context": {"current_blind": {"p_clear": 0.75}},
            }
        ]
        write_jsonl(self.root / "events.jsonl", events)
        (self.root / "summary.json").write_text(
            json.dumps(
                {
                    "episodes_run": 2,
                    "next_episode": 2,
                    "wins": 1,
                    "mean_final_ante": 6.0,
                    "fresh": {"episodes": 2, "wins": 1},
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_build_state_includes_summary_metrics_events_and_catalog(self) -> None:
        state = build_state(self.root)
        self.assertEqual(state["run_dir"], str(self.root))
        self.assertEqual(state["run_id"], "test-run")
        self.assertEqual(state["summary"]["episodes_run"], 2)
        self.assertEqual(len(state["metrics"]), 2)
        self.assertEqual(len(state["events"]), 1)
        self.assertEqual(state["counts"]["metrics_returned"], 2)
        self.assertEqual(state["status"]["state"], "stopped")
        keys = {entry["key"] for entry in state["metric_catalog"]}
        self.assertIn("train_loss", keys)
        self.assertIn("extra.custom", keys)
        payload = json.dumps(state, allow_nan=False)
        self.assertIn("train_loss", payload)

    def test_build_state_ignores_partial_rows(self) -> None:
        with (self.root / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('{"episode": 2, "train_loss":')
        state = build_state(self.root)
        self.assertEqual(len(state["metrics"]), 2)

    def test_missing_run_directory_is_usable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = build_state(Path(directory))
            self.assertEqual(state["metrics"], [])
            self.assertEqual(state["events"], [])
            self.assertEqual(state["metric_catalog"], [])
            self.assertEqual(state["status"]["state"], "stale")


class HttpServerTest(unittest.TestCase):
    def test_api_state_and_index_are_served(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(
                root / "metrics.jsonl",
                [
                    {
                        "episode": 0,
                        "seed": 7,
                        "win": True,
                        "final_ante": 5,
                        "reward_sum": 1.0,
                    }
                ],
            )
            (root / "summary.json").write_text(
                json.dumps({"episodes_run": 1, "next_episode": 1}),
                encoding="utf-8",
            )
            server = create_server(root, host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                host, port = server.server_address[:2]
                with urllib.request.urlopen(
                    f"http://{host}:{port}/api/state", timeout=5
                ) as response:
                    self.assertEqual(response.status, 200)
                    state = json.loads(response.read().decode("utf-8"))
                self.assertEqual(state["summary"]["episodes_run"], 1)
                self.assertEqual(state["status"]["state"], "stopped")
                self.assertEqual(len(state["metrics"]), 1)
                # Floats must survive JSON encoding as numbers, not strings.
                self.assertIsInstance(state["metrics"][0]["reward_sum"], float)
                self.assertIsInstance(state["status"]["age_s"], float)
                with urllib.request.urlopen(
                    f"http://{host}:{port}/", timeout=5
                ) as response:
                    html = response.read().decode("utf-8")
                self.assertIn("Jimbo RL dashboard", html)
                self.assertIn("Current decision", html)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


class RenderIndexTest(unittest.TestCase):
    def test_refresh_interval_is_embedded(self) -> None:
        html = render_index(1.5)
        self.assertIn("const REFRESH_SECONDS = 1.5;", html)
        self.assertNotIn("__REFRESH_SECONDS__", html)


if __name__ == "__main__":
    unittest.main()
