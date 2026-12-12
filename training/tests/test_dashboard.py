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

from jimbo_rl.run_store import RunStore  # noqa: E402

from jimbo_rl.dashboard import (  # noqa: E402
    blind_results,
    build_runs,
    build_run_detail,
    build_shop,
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


def fetch_json(port: int, path: str) -> object:
    with urllib.request.urlopen(
        f"http://127.0.0.1:{port}{path}", timeout=5
    ) as response:
        return json.loads(response.read().decode("utf-8"))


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


class RunGroupingTest(unittest.TestCase):
    def test_interleaved_decisions_group_by_seed_and_episode(self) -> None:
        events = [
            {
                "event": "decision",
                "seed": 10,
                "episode": 0,
                "stage": "shop",
                "ante": 1,
                "next_blind": "small",
                "money": 4,
                "chosen_key": "shop/leave_shop",
                "ts": 1.0,
            },
            {
                "event": "decision",
                "seed": 11,
                "episode": 1,
                "stage": "pre_blind",
                "ante": 1,
                "next_blind": "small",
                "money": 2,
                "chosen_key": "pre_blind/select_blind",
                "ts": 2.0,
            },
            {
                "event": "decision",
                "seed": 10,
                "episode": 0,
                "stage": "pre_blind",
                "ante": 1,
                "next_blind": "small",
                "money": 5,
                "chosen_key": "pre_blind/select_blind",
                "ts": 3.0,
            },
        ]
        runs = build_runs(events)
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0]["seed"], 10)
        self.assertEqual(runs[0]["decisions"], 2)
        self.assertEqual(runs[0]["last_action"], "pre_blind/select_blind")
        self.assertEqual(runs[0]["money"], 5.0)
        self.assertEqual(runs[1]["seed"], 11)
        self.assertEqual(runs[1]["decisions"], 1)

    def test_terminal_episode_marks_done_and_keeps_result(self) -> None:
        events = [
            {
                "event": "decision",
                "seed": 20,
                "episode": 2,
                "stage": "shop",
                "ts": 1.0,
            },
            {
                "event": "episode",
                "seed": 20,
                "episode": 2,
                "win": True,
                "final_ante": 8,
                "end_reason": "win",
                "steps": 90,
                "fixture": False,
                "ts": 2.0,
            },
        ]
        runs = build_runs(events)
        self.assertEqual(runs[0]["status"], "done")
        self.assertTrue(runs[0]["win"])
        self.assertEqual(runs[0]["final_ante"], 8)
        self.assertEqual(runs[0]["end_reason"], "win")
        self.assertEqual(runs[0]["steps"], 90)

    def test_live_runs_sort_before_finished_runs(self) -> None:
        events = [
            {
                "event": "episode",
                "seed": 1,
                "episode": 0,
                "win": False,
                "final_ante": 2,
                "ts": 99.0,
            },
            {
                "event": "decision",
                "seed": 2,
                "episode": 1,
                "stage": "shop",
                "ts": 1.0,
            },
        ]
        runs = build_runs(events)
        self.assertEqual([run["status"] for run in runs], ["live", "done"])

    def test_missing_identifiers_share_unknown_key(self) -> None:
        events = [{"event": "decision", "stage": "shop", "ts": 1.0}]
        runs = build_runs(events)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["key"], "-:-")
        self.assertIsNone(runs[0]["seed"])
        self.assertIsNone(runs[0]["episode"])


class BlindResultsTest(unittest.TestCase):
    def test_repeated_last_blind_collapses_to_one_row(self) -> None:
        micro = {
            "last_blind": {
                "ante": 2,
                "blind": "big",
                "cleared": True,
                "p_clear": 0.9,
                "expected_cash": 12.0,
                "margin": 300.0,
            }
        }
        events = [
            {"event": "decision", "seed": 1, "episode": 0, "micro_context": micro, "ts": 1.0},
            {"event": "decision", "seed": 1, "episode": 0, "micro_context": micro, "ts": 2.0},
        ]
        results = blind_results(events)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["ante"], 2)
        self.assertEqual(results[0]["blind"], "big")
        self.assertTrue(results[0]["cleared"])
        self.assertEqual(results[0]["margin"], 300.0)

    def test_decisions_without_micro_feedback_are_ignored(self) -> None:
        events = [
            {"event": "decision", "seed": 1, "episode": 0, "ts": 1.0},
            {"event": "episode", "seed": 1, "episode": 0, "micro_context": {}, "ts": 2.0},
        ]
        self.assertEqual(blind_results(events), [])


class SqliteApiTest(unittest.TestCase):
    def test_bootstrap_pages_series_and_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(
                root / "metrics.jsonl",
                [
                    {
                        "episode": 0,
                        "seed": 11,
                        "win": True,
                        "final_ante": 4,
                        "training_steps": 10,
                        "train_loss": 0.4,
                    },
                    {
                        "episode": 1,
                        "seed": 12,
                        "win": False,
                        "final_ante": 2,
                        "training_steps": 20,
                        "train_loss": 0.3,
                    },
                ],
            )
            (root / "summary.json").write_text(
                json.dumps({"episodes_run": 2, "next_episode": 2}),
                encoding="utf-8",
            )
            write_jsonl(
                root / "events.jsonl",
                [
                    {"event": "run_start", "ts": 1.0, "seed": 11},
                    {
                        "event": "decision",
                        "ts": 2.0,
                        "episode": 0,
                        "seed": 11,
                        "stage": "shop",
                        "chosen_key": "buy_joker:0",
                        "owned_jokers": [
                            {
                                "slot": 0,
                                "key": "joker",
                                "name": "Joker",
                                "hidden": False,
                                "price": 2.0,
                            }
                        ],
                        "owned_consumables": [],
                        "shop_jokers": [
                            {
                                "slot": 0,
                                "key": "blueprint",
                                "name": "Blueprint",
                                "hidden": False,
                                "price": 10.0,
                            }
                        ],
                        "shop_consumables": [],
                        "shop_vouchers": [],
                        "shop_packs": [],
                        "shop_playing_cards": [],
                        "pack_items": [],
                        "chosen_item": {
                            "action": "buy",
                            "source": "buy_joker",
                            "kind": "joker",
                            "slot": 0,
                            "key": "blueprint",
                            "name": "Blueprint",
                            "price": 10.0,
                            "hidden": False,
                        },
                        "micro_context": {
                            "last_blind": {
                                "ante": 1,
                                "blind": "small",
                                "cleared": True,
                                "p_clear": 1.0,
                                "expected_cash": 4.0,
                                "margin": 12.0,
                            }
                        },
                    },
                ],
            )
            server = create_server(root, host="127.0.0.1", port=0)
            self.assertIsNotNone(server.db_path)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_address[1]
                state = fetch_json(port, "/api/bootstrap")
                self.assertEqual(state["counts"]["episodes"], 2)
                self.assertEqual(state["counts"]["wins"], 1)
                self.assertEqual(state["episodes"]["total"], 2)
                self.assertEqual(len(state["episodes"]["episodes"]), 2)
                self.assertIn(
                    "train_loss",
                    [item["key"] for item in state["metric_catalog"]],
                )
                self.assertEqual(len(state["blind_summary"]), 1)
                self.assertEqual(state["blind_summary"][0]["cleared"], 1)

                page = fetch_json(port, "/api/episodes?offset=1&limit=1")
                self.assertEqual(page["total"], 2)
                self.assertEqual(page["episodes"][0]["episode"], 0)

                series = fetch_json(port, "/api/series?key=final_ante")
                self.assertEqual(series["points"], [[0, 4.0], [1, 2.0]])

                decisions = fetch_json(port, "/api/decisions?episode=0")
                self.assertEqual(decisions[0]["chosen_key"], "buy_joker:0")

                run = fetch_json(port, "/api/run?episode=0")
                self.assertTrue(run["available"])
                self.assertGreaterEqual(len(run["timeline"]), 1)
                self.assertEqual(len(run["blinds"]), 1)

                summary = fetch_json(port, "/api/items/summary")
                self.assertEqual(summary["offers"], 1)
                self.assertEqual(summary["bought"], 1)
                self.assertEqual(summary["conversion"], 1.0)
                self.assertEqual(summary["spend"], 10.0)

                items = fetch_json(port, "/api/items?kind=joker")
                row = items["items"][0]
                self.assertEqual(row["name"], "Blueprint")
                self.assertEqual(row["offered"], 1)
                self.assertEqual(row["bought"], 1)
                self.assertEqual(row["win_rate_bought"], 1.0)

                detail = fetch_json(
                    port, "/api/items/detail?kind=joker&key=blueprint"
                )
                self.assertEqual(detail["name"], "Blueprint")
                self.assertEqual(detail["events"][0]["action"], "buy")

                update = fetch_json(port, "/api/update?after_episode=-1")
                self.assertEqual(len(update["episodes"]), 2)
                self.assertEqual(update["max_ids"]["episode"], 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


class SynergyApiTest(unittest.TestCase):
    def test_synergy_endpoint_returns_conditional_rates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(
                root / "metrics.jsonl",
                [
                    {"episode": 0, "seed": 11, "win": True, "final_ante": 4},
                    {"episode": 1, "seed": 12, "win": False, "final_ante": 2},
                ],
            )
            (root / "summary.json").write_text(
                json.dumps({"episodes_run": 2, "next_episode": 2}),
                encoding="utf-8",
            )
            blueprint_offer = {
                "slot": 0,
                "kind": "joker",
                "key": "blueprint",
                "name": "Blueprint",
                "price": 10.0,
            }
            photograph_offer = {
                "slot": 1,
                "kind": "joker",
                "key": "photograph",
                "name": "Photograph",
                "price": 5.0,
            }
            blueprint = {
                "action": "buy",
                "source": "buy_joker",
                "kind": "joker",
                "slot": 0,
                "key": "blueprint",
                "name": "Blueprint",
                "price": 10.0,
                "hidden": False,
            }
            photograph = {
                "action": "buy",
                "source": "buy_joker",
                "kind": "joker",
                "slot": 1,
                "key": "photograph",
                "name": "Photograph",
                "price": 5.0,
                "hidden": False,
            }
            write_jsonl(
                root / "events.jsonl",
                [
                    {
                        "event": "decision",
                        "ts": 1.0,
                        "episode": 0,
                        "seed": 11,
                        "stage": "shop",
                        "chosen_key": "buy_joker:0",
                        "shop_jokers": [blueprint_offer, photograph_offer],
                        "shop_consumables": [],
                        "shop_vouchers": [],
                        "shop_packs": [],
                        "shop_playing_cards": [],
                        "pack_items": [],
                        "owned_jokers": [],
                        "owned_consumables": [],
                        "chosen_item": blueprint,
                    },
                    {
                        "event": "decision",
                        "ts": 2.0,
                        "episode": 0,
                        "seed": 11,
                        "stage": "shop",
                        "chosen_key": "buy_joker:0",
                        "shop_jokers": [dict(photograph_offer, slot=0)],
                        "shop_consumables": [],
                        "shop_vouchers": [],
                        "shop_packs": [],
                        "shop_playing_cards": [],
                        "pack_items": [],
                        "owned_jokers": [],
                        "owned_consumables": [],
                        "chosen_item": dict(photograph, slot=0),
                    },
                ],
            )
            server = create_server(root, host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_address[1]
                data = fetch_json(
                    port,
                    "/api/synergy?source_kind=joker&source_key=blueprint"
                    "&target_kind=joker&min_targets=1",
                )
                self.assertEqual(data["source"]["episodes"], 1)
                target = next(
                    item
                    for item in data["targets"]
                    if item["key"] == "photograph"
                )
                self.assertEqual(target["episodes_after"], 1)
                self.assertEqual(target["episode_lift"], 2.0)
                self.assertEqual(target["offers_after"], 1)
                self.assertEqual(target["bought_after"], 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


class ShopPageTest(unittest.TestCase):
    def test_same_shop_purchase_sale_and_q_margin(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = RunStore(root / "telemetry.sqlite3", batch_seconds=0.01)
            joker = {
                "action": "buy",
                "source": "buy_joker",
                "kind": "joker",
                "slot": 0,
                "key": "j_joker",
                "name": "Joker",
                "price": 5.0,
                "hidden": False,
            }
            sale = {
                "action": "sell",
                "source": "sell_joker",
                "kind": "joker",
                "slot": 0,
                "key": "j_joker",
                "name": "Joker",
                "price": 2.0,
                "hidden": False,
            }
            store.emit(
                {
                    "event": "decision",
                    "ts": 1.0,
                    "episode": 0,
                    "seed": 7,
                    "stage": "shop",
                    "ante": 1,
                    "chosen": 0,
                    "chosen_key": "buy_joker:0",
                    "greedy_index": 0,
                    "q_head": "win",
                    "q_values": [0.4, -0.4],
                    "q_values_effective": [0.4, -0.4],
                    "legal_actions": ["buy_joker:0", "leave_shop"],
                    "owned_jokers": [],
                    "owned_consumables": [],
                    "chosen_item": joker,
                }
            )
            store.emit(
                {
                    "event": "decision",
                    "ts": 2.0,
                    "episode": 0,
                    "seed": 7,
                    "stage": "shop",
                    "ante": 1,
                    "chosen": 0,
                    "chosen_key": "sell_joker:0",
                    "greedy_index": 0,
                    "q_head": "win",
                    "q_values": [0.5, -0.5],
                    "q_values_effective": [0.5, -0.5],
                    "legal_actions": ["sell_joker:0", "leave_shop"],
                    "owned_jokers": [
                        {
                            "slot": 0,
                            "kind": "joker",
                            "key": "j_joker",
                            "name": "Joker",
                            "hidden": False,
                            "price": 2.0,
                        }
                    ],
                    "owned_consumables": [],
                    "chosen_item": sale,
                }
            )
            store.emit(
                {
                    "event": "decision",
                    "ts": 3.0,
                    "episode": 0,
                    "seed": 7,
                    "stage": "shop",
                    "ante": 1,
                    "chosen": 0,
                    "chosen_key": "leave_shop",
                    "greedy_index": 0,
                    "q_head": "win",
                    "q_values": [0.1],
                    "q_values_effective": [0.1],
                    "legal_actions": ["leave_shop"],
                    "owned_jokers": [],
                    "owned_consumables": [],
                }
            )
            store.emit(
                {
                    "event": "episode",
                    "ts": 4.0,
                    "episode": 0,
                    "seed": 7,
                    "win": False,
                    "final_ante": 1,
                    "end_reason": "lose",
                }
            )
            store.flush()
            store.close()
            shop = build_shop(
                root,
                db_path=root / "telemetry.sqlite3",
                window_episodes=100,
            )
            self.assertTrue(shop["available"])
            self.assertEqual(shop["totals"]["visits"], 1)
            self.assertEqual(shop["totals"]["buy_then_sell"], 1)
            items = {
                (item["kind"], item["key"]): item for item in shop["items"]
            }
            joker_item = items[("joker", "j_joker")]
            self.assertEqual(joker_item["bought"], 1)
            self.assertEqual(joker_item["sold"], 1)
            self.assertEqual(joker_item["same_shop_sales"], 1)
            self.assertEqual(joker_item["known_net"], -3.0)
            occupancy = shop["occupancy"]["joker"]
            self.assertEqual(len(occupancy), 1)
            self.assertEqual(occupancy[0]["count"], 1)
            self.assertEqual(occupancy[0]["selected"], 1)
            self.assertEqual(occupancy[0]["greedy"], 1)
            self.assertGreater(occupancy[0]["chosen_margin_median"], 0.2)
            self.assertEqual(shop["q_bins"]["joker"][-1]["greedy"], 1)


class RunDetailTest(unittest.TestCase):
    def test_run_detail_merges_blinds_economy_lineup_and_deck(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = RunStore(root / "telemetry.sqlite3", batch_seconds=0.01)
            joker = {
                "slot": 0,
                "kind": "joker",
                "key": "j_joker",
                "name": "Joker",
                "hidden": False,
                "price": 2.0,
                "rarity": "common",
                "negative": False,
            }
            store.emit(
                {
                    "event": "decision",
                    "ts": 1.0,
                    "episode": 0,
                    "seed": 7,
                    "stage": "pre_blind",
                    "ante": 1,
                    "chosen": 0,
                    "chosen_key": "select_blind:small",
                    "greedy_index": 0,
                    "q_head": "win",
                    "q_values": [0.2],
                    "legal_actions": ["select_blind:small"],
                    "money": 4.0,
                    "score": 0.0,
                    "target": 300.0,
                    "owned_jokers": [],
                    "owned_consumables": [],
                    "deck": {
                        "total": 52,
                        "by_rank": {"ace": 4},
                        "by_suit": {"hearts": 13},
                        "by_enhancement": {},
                        "by_edition": {},
                        "by_seal": {},
                    },
                    "run_stats": {"cards_added": 1, "tarots_used": 0},
                }
            )
            store.emit(
                {
                    "event": "decision",
                    "ts": 2.0,
                    "episode": 0,
                    "seed": 7,
                    "stage": "post_blind",
                    "ante": 1,
                    "blind": "small",
                    "chosen": 0,
                    "chosen_key": "cash_out",
                    "q_head": "win",
                    "q_values": [0.2],
                    "legal_actions": ["cash_out"],
                    "money": 4.0,
                    "score": 0.0,
                    "target": 300.0,
                    "last_blind_score": 308.0,
                    "last_blind_target": 300.0,
                    "micro_context": {
                        "last_blind": {
                            "ante": 1,
                            "blind": "small",
                            "cleared": True,
                            "p_clear": 1.0,
                            "expected_cash": 10.0,
                            "margin": 8.0,
                        }
                    },
                    "owned_jokers": [joker],
                    "owned_consumables": [],
                }
            )
            store.emit(
                {
                    "event": "decision",
                    "ts": 3.0,
                    "episode": 0,
                    "seed": 7,
                    "stage": "shop",
                    "ante": 1,
                    "blind": "small",
                    "chosen": 0,
                    "chosen_key": "buy_joker:1",
                    "greedy_index": 0,
                    "q_head": "win",
                    "q_values": [0.2],
                    "legal_actions": ["buy_joker:1"],
                    "money": 10.0,
                    "owned_jokers": [
                        joker,
                        {
                            "slot": 1,
                            "kind": "joker",
                            "key": "j_mystic_summit",
                            "name": "Mystic Summit",
                            "hidden": False,
                            "price": 4.0,
                            "rarity": "common",
                            "negative": False,
                        },
                    ],
                    "owned_consumables": [],
                    "chosen_item": {
                        "action": "buy",
                        "source": "buy_joker",
                        "kind": "joker",
                        "slot": 1,
                        "key": "j_mystic_summit",
                        "name": "Mystic Summit",
                        "price": 5.0,
                        "hidden": False,
                    },
                }
            )
            store.emit(
                {
                    "event": "episode",
                    "ts": 4.0,
                    "episode": 0,
                    "seed": 7,
                    "win": False,
                    "final_ante": 1,
                    "end_reason": "lose",
                    "steps": 3,
                    "final_money": 9.0,
                    "money_spent": 5.0,
                    "joker_buys": 1,
                    "joker_sells": 0,
                    "same_shop_joker_roundtrips": 0,
                    "final_blind": "small",
                    "final_blind_ante": 1,
                    "final_blind_cleared": True,
                    "final_blind_score": 308.0,
                    "final_blind_target": 300.0,
                    "extra": {"deck": "Red", "stake": "White"},
                }
            )
            store.flush()
            store.close()
            detail = build_run_detail(
                root,
                db_path=root / "telemetry.sqlite3",
                episode=0,
            )
            self.assertTrue(detail["available"])
            self.assertEqual(detail["summary"]["seed"], 7)
            self.assertEqual(detail["summary"]["deck"], "Red")
            self.assertEqual(len(detail["timeline"]), 3)
            self.assertEqual(detail["blinds"][0]["score"], 308.0)
            self.assertEqual(detail["blinds"][0]["target"], 300.0)
            self.assertEqual(detail["blinds"][0]["cash"], 6.0)
            self.assertEqual(detail["blinds"][0]["predicted_margin"], 8.0)
            self.assertEqual(detail["stats"]["blinds"]["actual_scores"], 1)
            self.assertTrue(detail["deck"]["available"])
            self.assertEqual(detail["deck"]["final"]["total"], 52)
            self.assertEqual(detail["stats"]["deck"]["final_total"], 52)
            self.assertEqual(detail["stats"]["lineup"]["joker_buys"], 1)
            self.assertEqual(len(detail["items"]), 1)
            self.assertEqual(detail["items"][0]["name"], "Mystic Summit")
            self.assertFalse(
                any("Actual blind score is not recorded" in note
                    for note in detail["notes"])
            )
            self.assertFalse(
                any("Deck composition is not recorded" in note
                    for note in detail["notes"])
            )

    def test_missing_deck_and_blind_score_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = RunStore(root / "telemetry.sqlite3", batch_seconds=0.01)
            store.emit(
                {
                    "event": "decision",
                    "ts": 1.0,
                    "episode": 0,
                    "seed": 7,
                    "stage": "shop",
                    "ante": 1,
                    "chosen": 0,
                    "chosen_key": "leave_shop",
                    "q_head": "survival",
                    "q_values": [0.2],
                    "legal_actions": ["leave_shop"],
                    "money": 4.0,
                    "owned_jokers": [],
                    "owned_consumables": [],
                }
            )
            store.emit(
                {
                    "event": "episode",
                    "ts": 2.0,
                    "episode": 0,
                    "seed": 7,
                    "win": False,
                    "final_ante": 1,
                    "end_reason": "lose",
                    "steps": 1,
                }
            )
            store.flush()
            store.close()
            detail = build_run_detail(
                root,
                db_path=root / "telemetry.sqlite3",
                episode=0,
            )
            notes = " ".join(detail["notes"])
            self.assertIn("Actual blind score is not recorded", notes)
            self.assertIn("Deck composition is not recorded", notes)
            self.assertFalse(detail["deck"]["available"])


class BlindsApiTest(unittest.TestCase):
    def test_blinds_and_throughput_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = RunStore(root / "telemetry.sqlite3", batch_seconds=0.01)
            store.emit({"event": "run_start", "ts": 0.0, "seed": 7})
            for episode in range(5):
                store.emit(
                    {
                        "event": "episode",
                        "ts": episode * 60.0,
                        "episode": episode,
                        "seed": 7,
                        "win": episode == 0,
                        "final_ante": 2,
                        "end_reason": "win" if episode == 0 else "lose",
                        "final_blind_ante": 1 + episode % 2,
                        "final_blind": ("small", "big", "boss")[episode % 3],
                        "final_blind_cleared": episode == 0,
                    }
                )
            store.flush()
            store.close()
            server = create_server(root, host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_address[1]
                blinds = fetch_json(port, "/api/blinds")
                self.assertEqual(blinds["attempts"], 5)
                self.assertEqual(blinds["clears"], 1)
                self.assertEqual(blinds["deaths"], 4)
                self.assertTrue(blinds["has_losses"])
                self.assertTrue(blinds["death_leaders"])
                throughput = fetch_json(
                    port, "/api/throughput?window=3&points=100"
                )
                self.assertGreaterEqual(len(throughput["points"]), 1)
                self.assertEqual(throughput["points"][-1][0], 4)
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/", timeout=5
                ) as response:
                    html = response.read().decode("utf-8")
                self.assertIn("panel-blinds", html)
                self.assertIn("Throughput", html)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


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
                self.assertIn("Selected run", html)
                self.assertIn("Runs", html)
                self.assertIn("panel-shop", html)
                self.assertIn("run-inspector", html)
                self.assertIn("inspector-blind-chart", html)
                self.assertIn("panel-items", html)
                self.assertIn("panel-synergy", html)
                self.assertIn("Synergy", html)
                self.assertIn("Items", html)
                self.assertIn("/static/uplot.js", html)
                with urllib.request.urlopen(
                    f"http://{host}:{port}/static/uplot.js", timeout=5
                ) as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn(
                        "uPlot",
                        response.read(400).decode("utf-8", errors="replace"),
                    )
                with urllib.request.urlopen(
                    f"http://{host}:{port}/static/uplot.css", timeout=5
                ) as response:
                    self.assertEqual(response.status, 200)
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
