"""Tests for the SQLite telemetry store."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.run_store import (  # noqa: E402
    RunStore,
    blind_stats,
    ensure_schema,
    blind_summary,
    catalog,
    connect_readonly,
    counts,
    episodes_page,
    flatten_numeric,
    import_run_dir,
    item_detail,
    item_rows,
    item_summary,
    max_ids,
    recent_decisions,
    recent_events,
    run_start,
    runs,
    series,
    synergy,
    throughput_series,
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


def item_decision(
    episode: int,
    *,
    action: str,
    chosen_key: str,
    item_key: str,
    item_name: str,
    price: float | None,
) -> dict:
    return {
        "event": "decision",
        "ts": 10.0 + episode,
        "episode": episode,
        "seed": 7,
        "stage": "shop",
        "ante": 2,
        "chosen_key": chosen_key,
        "owned_jokers": [
            {
                "slot": 0,
                "kind": "joker",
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
                "kind": "joker",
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
            "action": action,
            "source": chosen_key.split(":", 1)[0],
            "kind": "joker",
            "slot": 0,
            "key": item_key,
            "name": item_name,
            "price": price,
            "hidden": False,
        },
    }


class ThroughputTest(unittest.TestCase):
    def test_overall_recent_and_rolling_rates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.sqlite3"
            store = RunStore(path, retention=100, batch_seconds=0.01)
            store.emit({"event": "run_start", "ts": 0.0, "seed": 7})
            for episode in range(10):
                store.emit(dict(episode_event(episode), ts=episode * 60.0))
            store.flush()
            store.close()
            conn = connect_readonly(path)
            try:
                summary = counts(conn)
                self.assertEqual(summary["episodes"], 10)
                self.assertAlmostEqual(summary["run_seconds"], 540.0)
                self.assertAlmostEqual(summary["episodes_per_hour"], 10 / 540 * 3600)
                self.assertAlmostEqual(summary["episodes_per_hour_20"], 9 / 540 * 3600)
                self.assertAlmostEqual(summary["episodes_per_hour_15m"], 10 / 540 * 3600)
                series = throughput_series(conn, window=20, points=500)
                self.assertEqual(len(series["points"]), 9)
                self.assertAlmostEqual(series["points"][-1][1], 60.0)
                self.assertEqual(series["points"][-1][0], 9)
            finally:
                conn.close()


class ItemStoreTest(unittest.TestCase):
    def test_offers_actions_and_ownership_are_queryable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.sqlite3"
            store = RunStore(path, retention=100, batch_seconds=0.01)
            store.emit(
                item_decision(
                    0,
                    action="buy",
                    chosen_key="buy_joker:0",
                    item_key="blueprint",
                    item_name="Blueprint",
                    price=10.0,
                )
            )
            store.emit(episode_event(0, win=True))
            store.emit(
                item_decision(
                    1,
                    action="sell",
                    chosen_key="sell_joker:0",
                    item_key="joker",
                    item_name="Joker",
                    price=2.0,
                )
            )
            store.emit(episode_event(1, win=False))
            store.flush()
            store.close()

            conn = connect_readonly(path)
            try:
                summary = item_summary(conn)
                self.assertEqual(summary["offers"], 2)
                self.assertEqual(summary["bought"], 1)
                self.assertEqual(summary["conversion"], 0.5)
                self.assertEqual(summary["spend"], 10.0)
                self.assertEqual(summary["sold"], 1)
                self.assertEqual(summary["recovered"], 2.0)

                rows = {
                    (row["kind"], row["key"]): row
                    for row in item_rows(conn, kind="joker")
                }
                blueprint = rows[("joker", "blueprint")]
                self.assertEqual(blueprint["offered"], 2)
                self.assertEqual(blueprint["bought"], 1)
                self.assertEqual(blueprint["buy_rate"], 0.5)
                self.assertEqual(blueprint["win_rate_bought"], 1.0)
                joker = rows[("joker", "joker")]
                self.assertEqual(joker["sold"], 1)
                self.assertEqual(joker["owned_episodes"], 2)
                self.assertEqual(joker["win_rate_owned"], 0.5)
                self.assertAlmostEqual(joker["win_lift"], 0.5 - 0.5)

                detail = item_detail(conn, kind="joker", key="joker")
                self.assertEqual(detail["name"], "Joker")
                self.assertEqual(detail["events"][-1]["action"], "sell")
                self.assertEqual(detail["events"][-1]["episode"], 1)
            finally:
                conn.close()

    def test_retention_prunes_item_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.sqlite3"
            store = RunStore(path, retention=1, batch_seconds=0.01)
            store.emit(
                item_decision(
                    0,
                    action="buy",
                    chosen_key="buy_joker:0",
                    item_key="blueprint",
                    item_name="Blueprint",
                    price=10.0,
                )
            )
            store.emit(episode_event(0))
            store.emit(episode_event(5))
            store.flush()
            store.close()
            conn = connect_readonly(path)
            try:
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM shop_offers").fetchone()[0],
                    0,
                )
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM item_events").fetchone()[0],
                    0,
                )
            finally:
                conn.close()


def shop_buy(
    episode: int,
    offers: list[dict],
    chosen: dict,
) -> dict:
    return {
        "event": "decision",
        "ts": 10.0 + episode,
        "episode": episode,
        "seed": 7,
        "stage": "shop",
        "ante": 2,
        "chosen_key": chosen["source"] + ":" + str(chosen["slot"]),
        "owned_jokers": [],
        "owned_consumables": [],
        "shop_jokers": offers,
        "shop_consumables": [],
        "shop_vouchers": [],
        "shop_packs": [],
        "shop_playing_cards": [],
        "pack_items": [],
        "chosen_item": chosen,
    }


class SynergyTest(unittest.TestCase):
    def test_episode_and_offer_conditioned_lift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.sqlite3"
            store = RunStore(path, retention=100, batch_seconds=0.01)
            blueprint_offer = {
                "slot": 0, "kind": "joker", "key": "blueprint",
                "name": "Blueprint", "price": 10.0,
            }
            photograph_offer = {
                "slot": 1, "kind": "joker", "key": "photograph",
                "name": "Photograph", "price": 5.0,
            }
            blueprint = {
                "action": "buy", "source": "buy_joker", "kind": "joker",
                "slot": 0, "key": "blueprint", "name": "Blueprint",
                "price": 10.0, "hidden": False,
            }
            photograph = {
                "action": "buy", "source": "buy_joker", "kind": "joker",
                "slot": 1, "key": "photograph", "name": "Photograph",
                "price": 5.0, "hidden": False,
            }
            store.emit(shop_buy(0, [blueprint_offer, photograph_offer], blueprint))
            store.emit(shop_buy(0, [dict(photograph_offer, slot=0)], photograph))
            store.emit(shop_buy(1, [dict(photograph_offer, slot=0)], photograph))
            store.emit(episode_event(0, win=True))
            store.emit(episode_event(1, win=False))
            store.flush()
            store.close()

            conn = connect_readonly(path)
            try:
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM offer_sightings").fetchone()[0],
                    4,
                )
                self.assertEqual(
                    conn.execute(
                        """
                        SELECT COUNT(*) FROM offer_sightings
                        WHERE key = 'blueprint' AND bought = 1
                        """
                    ).fetchone()[0],
                    1,
                )
                data = synergy(
                    conn,
                    source_kind="joker",
                    source_key="blueprint",
                    target_kind="joker",
                    min_targets=1,
                )
                self.assertEqual(data["source"]["episodes"], 1)
                self.assertTrue(data["sightings_available"])
                photograph_row = next(
                    item
                    for item in data["targets"]
                    if item["key"] == "photograph"
                )
                self.assertEqual(photograph_row["episodes_after"], 1)
                self.assertEqual(photograph_row["episode_rate"], 1.0)
                self.assertEqual(photograph_row["baseline_episode_rate"], 1.0)
                self.assertEqual(photograph_row["episode_lift"], 1.0)
                self.assertEqual(photograph_row["offers_after"], 1)
                self.assertEqual(photograph_row["bought_after"], 1)
                self.assertEqual(photograph_row["offer_rate"], 1.0)
                self.assertAlmostEqual(
                    photograph_row["baseline_offer_rate"], 2 / 3
                )
                self.assertAlmostEqual(photograph_row["offer_lift"], 1.5)
            finally:
                conn.close()


class BlindStatsTest(unittest.TestCase):
    def test_final_blind_and_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.sqlite3"
            store = RunStore(path, retention=100, batch_seconds=0.01)
            final = dict(episode_event(0, win=False))
            final.update(
                {
                    "final_blind_ante": 2,
                    "final_blind": "boss",
                    "final_blind_cleared": False,
                }
            )
            store.emit(final)
            store.emit(
                {
                    "event": "decision",
                    "ts": 21.0,
                    "episode": 1,
                    "seed": 7,
                    "stage": "pre_blind",
                    "ante": 3,
                    "next_blind": "boss",
                }
            )
            store.emit(dict(episode_event(1, win=True), final_ante=3))
            store.flush()
            store.close()

            ensure_schema(path)
            conn = connect_readonly(path)
            try:
                rows = conn.execute(
                    "SELECT episode, ante, blind, cleared FROM blinds ORDER BY episode"
                ).fetchall()
                self.assertEqual(len(rows), 2)
                self.assertEqual(tuple(rows[0]), (0, 2, "boss", 0))
                self.assertEqual(tuple(rows[1]), (1, 3, "boss", 1))
                stats = blind_stats(conn)
                self.assertEqual(stats["attempts"], 2)
                self.assertEqual(stats["clears"], 1)
                self.assertEqual(stats["deaths"], 1)
                self.assertEqual(stats["clear_rate"], 0.5)
                self.assertEqual(stats["most_common_death"]["blind"], "boss")
                self.assertTrue(stats["has_losses"])
                self.assertEqual(len(stats["by_ante"]), 2)
                self.assertEqual(len(stats["by_type"]), 1)
                self.assertEqual(stats["grid"][0]["attempts"], 1)
            finally:
                conn.close()

    def test_blind_aggregation_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.sqlite3"
            store = RunStore(path, retention=100, batch_seconds=0.01)
            for episode, ante, blind, cleared in (
                (0, 1, "small", True),
                (1, 1, "small", False),
                (2, 1, "big", True),
                (3, 2, "boss", False),
                (4, 2, "boss", False),
            ):
                event = dict(episode_event(episode, win=cleared))
                event.update(
                    {
                        "final_blind_ante": ante,
                        "final_blind": blind,
                        "final_blind_cleared": cleared,
                    }
                )
                store.emit(event)
            store.flush()
            store.close()
            conn = connect_readonly(path)
            try:
                stats = blind_stats(conn)
                self.assertEqual(stats["attempts"], 5)
                self.assertEqual(stats["clears"], 2)
                self.assertEqual(stats["deaths"], 3)
                self.assertEqual(stats["clear_rate"], 2 / 5)
                self.assertEqual(stats["most_common_death"]["blind"], "boss")
                self.assertEqual(stats["most_common_death"]["deaths"], 2)
                grid = {
                    (item["ante"], item["blind"]): item
                    for item in stats["grid"]
                }
                self.assertEqual(grid[(1, "small")]["attempts"], 2)
                self.assertEqual(grid[(1, "small")]["clears"], 1)
                self.assertEqual(grid[(2, "boss")]["deaths"], 2)
            finally:
                conn.close()


class SchemaMigrationTest(unittest.TestCase):
    def test_missing_item_tables_and_columns_are_added(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.sqlite3"
            conn = sqlite3.connect(path)
            conn.execute(
                """
                CREATE TABLE item_events (
                    id INTEGER PRIMARY KEY, decision_id INTEGER, episode INTEGER,
                    ts REAL, ante INTEGER, action TEXT, kind TEXT, slot INTEGER,
                    key TEXT, name TEXT, price REAL, hidden INTEGER
                )
                """
            )
            conn.commit()
            conn.close()
            ensure_schema(path)
            conn = sqlite3.connect(path)
            try:
                columns = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(item_events)"
                    ).fetchall()
                }
                self.assertIn("hold", columns)
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                self.assertIn("shop_offers", tables)
                self.assertIn("owned_items", tables)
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
