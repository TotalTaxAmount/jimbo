"""SQLite run store for online training telemetry.

One ``telemetry.sqlite3`` lives beside each run directory. The trainer writes
events from a background thread; the dashboard opens the same file read-only
and pulls only the rows it needs. WAL mode keeps readers from blocking the
writer.

The store is deliberately additive: episode rows keep their full JSON payload,
and every finite numeric field is also mirrored into ``metric_values`` so a new
metric needs no schema change. Hidden card/Joker identities are never written;
only public observation fields and legal action keys are stored.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sqlite3
import statistics
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = 3
DB_FILENAME = "telemetry.sqlite3"
DEFAULT_RETENTION = 10_000
DEFAULT_BATCH_SECONDS = 0.2

SKIP_NUMERIC_KEYS = frozenset({"episode", "seed", "episodes_run", "ts"})
SKIP_NUMERIC_PREFIXES = (
    "ante_histogram.",
    "train_metrics.",
    "hint_metrics.",
    "action_counts.",
    "episode_action_counts.",
)

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_start (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    episode INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    seed INTEGER,
    win INTEGER,
    final_ante INTEGER,
    steps INTEGER,
    reward_sum REAL,
    epsilon REAL,
    training_steps INTEGER,
    end_reason TEXT,
    fixture TEXT,
    json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(ts);

CREATE TABLE IF NOT EXISTS metric_values (
    key TEXT NOT NULL,
    episode INTEGER NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (key, episode)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    episode INTEGER,
    seed INTEGER,
    step INTEGER,
    stage TEXT,
    ante INTEGER,
    blind TEXT,
    money REAL,
    chosen TEXT,
    q_head TEXT,
    json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_episode ON decisions(episode, id);

CREATE TABLE IF NOT EXISTS blinds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    episode INTEGER,
    seed INTEGER,
    ante INTEGER,
    blind TEXT,
    cleared INTEGER NOT NULL,
    p_clear REAL,
    expected_cash REAL,
    margin REAL,
    UNIQUE(episode, ante, blind)
);

CREATE TABLE IF NOT EXISTS shop_offers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER NOT NULL,
    episode INTEGER,
    ts REAL NOT NULL,
    ante INTEGER,
    offer_kind TEXT NOT NULL,
    slot INTEGER,
    key TEXT,
    name TEXT,
    cost REAL,
    bought INTEGER NOT NULL DEFAULT 0,
    UNIQUE(episode, offer_kind, slot, key, name)
);
CREATE INDEX IF NOT EXISTS idx_shop_offers_kind
    ON shop_offers(offer_kind, name);
CREATE INDEX IF NOT EXISTS idx_shop_offers_episode
    ON shop_offers(episode);
CREATE INDEX IF NOT EXISTS idx_shop_offers_agg
    ON shop_offers(offer_kind, key, name, bought, cost);

CREATE TABLE IF NOT EXISTS offer_sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER NOT NULL,
    episode INTEGER,
    ts REAL NOT NULL,
    ante INTEGER,
    offer_kind TEXT NOT NULL,
    slot INTEGER,
    key TEXT,
    name TEXT,
    cost REAL,
    bought INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_offer_sightings_episode
    ON offer_sightings(episode, decision_id);
CREATE INDEX IF NOT EXISTS idx_offer_sightings_agg
    ON offer_sightings(offer_kind, key, name, bought);

CREATE TABLE IF NOT EXISTS owned_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER NOT NULL,
    episode INTEGER,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    slot INTEGER,
    key TEXT,
    name TEXT,
    hidden INTEGER NOT NULL DEFAULT 0,
    UNIQUE(episode, kind, slot, key, name)
);
CREATE INDEX IF NOT EXISTS idx_owned_items_kind ON owned_items(kind, name);
CREATE INDEX IF NOT EXISTS idx_owned_items_episode ON owned_items(episode);

CREATE TABLE IF NOT EXISTS item_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER NOT NULL,
    episode INTEGER,
    ts REAL NOT NULL,
    ante INTEGER,
    action TEXT NOT NULL,
    kind TEXT NOT NULL,
    slot INTEGER,
    key TEXT,
    name TEXT,
    price REAL,
    hidden INTEGER NOT NULL DEFAULT 0,
    hold INTEGER
);
CREATE INDEX IF NOT EXISTS idx_item_events_kind
    ON item_events(kind, name, action);
CREATE INDEX IF NOT EXISTS idx_item_events_episode
    ON item_events(episode, id);
CREATE INDEX IF NOT EXISTS idx_item_events_match
    ON item_events(episode, kind, key, action, id);
CREATE INDEX IF NOT EXISTS idx_item_events_agg
    ON item_events(kind, key, name, action, price);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    episode INTEGER,
    seed INTEGER,
    json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind, id);

CREATE TABLE IF NOT EXISTS event_values (
    event_id INTEGER NOT NULL,
    key TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (event_id, key)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS runs (
    key TEXT PRIMARY KEY,
    seed INTEGER,
    episode INTEGER,
    status TEXT NOT NULL DEFAULT 'live',
    stage TEXT,
    ante INTEGER,
    blind TEXT,
    next_blind TEXT,
    decisions INTEGER NOT NULL DEFAULT 0,
    last_action TEXT,
    money REAL,
    epsilon REAL,
    updated_at REAL,
    win INTEGER,
    final_ante INTEGER,
    end_reason TEXT,
    steps INTEGER
);
CREATE INDEX IF NOT EXISTS idx_runs_updated ON runs(updated_at);
"""


# --- helpers ----------------------------------------------------------------


def flatten_numeric(
    payload: Mapping[str, Any],
    *,
    prefix: str = "",
    target: dict[str, float] | None = None,
) -> dict[str, float]:
    """Flatten finite numeric leaves into dotted keys."""

    output = {} if target is None else target
    for key, value in payload.items():
        if not isinstance(key, str):
            continue
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            flatten_numeric(value, prefix=name, target=output)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if not math.isfinite(number):
            continue
        if name in SKIP_NUMERIC_KEYS:
            continue
        if any(name.startswith(item) for item in SKIP_NUMERIC_PREFIXES):
            continue
        output[name] = number
    return output


def _event_time(event: Mapping[str, Any], fallback: float | None = None) -> float:
    value = event.get("ts")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number):
            return number
    text = event.get("finished_at")
    if isinstance(text, str):
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            pass
    return time.time() if fallback is None else fallback


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _bool_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return 1 if value else 0
    return None


def run_key(seed: Any, episode: Any) -> str:
    seed_part = str(seed) if _optional_int(seed) is not None else "-"
    episode_part = str(episode) if _optional_int(episode) is not None else "-"
    return f"{seed_part}:{episode_part}"


def _json(event: Mapping[str, Any]) -> str:
    return json.dumps(event, sort_keys=True, separators=(",", ":"))


def ensure_schema(path: str | Path) -> None:
    """Create missing tables/indexes on an existing run database."""

    conn = sqlite3.connect(str(path), timeout=10.0)
    try:
        conn.executescript(SCHEMA)
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(item_events)").fetchall()
        }
        if "hold" not in columns:
            conn.execute("ALTER TABLE item_events ADD COLUMN hold INTEGER")
        flagged = conn.execute(
            "SELECT value FROM meta WHERE key = 'blinds_backfill'"
        ).fetchone()
        if flagged is None:
            conn.execute(
                """
                INSERT OR IGNORE INTO blinds(
                    ts, episode, seed, ante, blind, cleared, p_clear,
                    expected_cash, margin
                )
                SELECT e.ts, e.episode, e.seed,
                       CAST(json_extract(d.json, '$.ante') AS INTEGER),
                       json_extract(d.json, '$.next_blind'),
                       CASE WHEN e.win = 1 THEN 1 ELSE 0 END,
                       NULL, NULL, NULL
                FROM episodes e
                JOIN decisions d ON d.episode = e.episode
                WHERE d.stage = 'pre_blind'
                  AND e.end_reason IN ('win', 'lose')
                  AND d.id = (
                      SELECT MAX(d2.id) FROM decisions d2
                      WHERE d2.episode = e.episode AND d2.stage = 'pre_blind'
                  )
                  AND json_extract(d.json, '$.next_blind') IS NOT NULL
                  AND json_extract(d.json, '$.ante') IS NOT NULL
                """
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) "
                "VALUES('blinds_backfill', '1')"
            )
        conn.execute(
            """
            INSERT INTO meta(key, value) VALUES('schema_version', ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value
            """,
            (str(SCHEMA_VERSION),),
        )
        conn.commit()
    finally:
        conn.close()


# --- writer -----------------------------------------------------------------


class RunStore:
    """Thread-safe batched writer for one run database."""

    def __init__(
        self,
        path: str | Path,
        *,
        run_id: str | None = None,
        retention: int = DEFAULT_RETENTION,
        batch_seconds: float = DEFAULT_BATCH_SECONDS,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or self.path.parent.name
        self.retention = max(0, int(retention))
        self.batch_seconds = max(0.01, float(batch_seconds))
        self._queue: queue.Queue[Mapping[str, Any] | None] = queue.Queue()
        self._error: BaseException | None = None
        self._closed = False
        self._conn = sqlite3.connect(
            str(self.path), timeout=10.0, check_same_thread=False
        )
        self._conn.executescript(SCHEMA)
        columns = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(item_events)"
            ).fetchall()
        }
        if "hold" not in columns:
            self._conn.execute(
                "ALTER TABLE item_events ADD COLUMN hold INTEGER"
            )
        self._conn.execute(
            """
            INSERT INTO meta(key, value) VALUES('schema_version', ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value
            """,
            (str(SCHEMA_VERSION),),
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES('run_id', ?)",
            (self.run_id,),
        )
        self._conn.commit()
        self._thread = threading.Thread(
            target=self._writer_loop,
            name="jimbo-run-store",
            daemon=True,
        )
        self._thread.start()

    # -- producer API -------------------------------------------------------

    def emit(self, event: Mapping[str, Any]) -> None:
        if self._error is not None:
            return
        self._queue.put(dict(event))

    def flush(self, timeout: float = 10.0) -> None:
        done = threading.Event()
        self._queue.put(_Flush(done))
        deadline = time.monotonic() + timeout
        while not done.wait(0.02):
            if self._error is not None:
                raise self._error
            if time.monotonic() > deadline:
                raise TimeoutError("run store flush timed out")

    def close(self, timeout: float = 10.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout)
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    @property
    def error(self) -> BaseException | None:
        return self._error

    # -- writer thread ------------------------------------------------------

    def _writer_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                if isinstance(item, _Flush):
                    item.done.set()
                    continue
                batch: list[Mapping[str, Any]] = [item]
                flushed: list[_Flush] = []
                deadline = time.monotonic() + self.batch_seconds
                while time.monotonic() < deadline:
                    try:
                        extra = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if extra is None:
                        self._write(batch)
                        return
                    if isinstance(extra, _Flush):
                        flushed.append(extra)
                        break
                    batch.append(extra)
                self._write(batch)
                for marker in flushed:
                    marker.done.set()
        except BaseException as error:  # noqa: BLE001 - surfaced via .error
            self._error = error

    def _write(self, batch: Sequence[Mapping[str, Any]]) -> None:
        if not batch:
            return
        self._conn.execute("BEGIN")
        try:
            for event in batch:
                self._write_event(event)
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def _write_event(self, event: Mapping[str, Any]) -> None:
        kind = event.get("event")
        ts = _event_time(event)
        event = {**event, "ts": ts}
        if kind == "run_start":
            self._conn.execute(
                "INSERT INTO run_start(ts, json) VALUES(?, ?)",
                (ts, _json(event)),
            )
            return
        if kind == "decision":
            self._write_decision(event, ts)
            return
        if kind == "episode":
            self._write_episode(event, ts)
            return
        self._write_generic_event(event, ts, str(kind or "event"))

    def _write_decision(self, event: Mapping[str, Any], ts: float) -> None:
        episode = _optional_int(event.get("episode"))
        seed = _optional_int(event.get("seed"))
        cursor = self._conn.execute(
            """
            INSERT INTO decisions(
                ts, episode, seed, step, stage, ante, blind, money, chosen,
                q_head, json
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                episode,
                seed,
                _optional_int(event.get("step")),
                event.get("stage"),
                _optional_int(event.get("ante")),
                event.get("blind"),
                _optional_float(event.get("money")),
                event.get("chosen_key"),
                event.get("q_head"),
                _json(event),
            ),
        )
        self._write_items(
            event,
            ts,
            int(cursor.lastrowid),
            episode,
            _optional_int(event.get("ante")),
        )
        self._upsert_run_live(event, ts, decisions=1)
        micro = event.get("micro_context")
        if isinstance(micro, Mapping):
            last = micro.get("last_blind")
            if isinstance(last, Mapping) and isinstance(last.get("cleared"), bool):
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO blinds(
                        ts, episode, seed, ante, blind, cleared, p_clear,
                        expected_cash, margin
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        episode,
                        seed,
                        _optional_int(last.get("ante")),
                        last.get("blind"),
                        1 if last["cleared"] else 0,
                        _optional_float(last.get("p_clear")),
                        _optional_float(last.get("expected_cash")),
                        _optional_float(last.get("margin")),
                    ),
                )

    def _write_items(
        self,
        event: Mapping[str, Any],
        ts: float,
        decision_id: int,
        episode: int | None,
        ante: int | None,
    ) -> None:
        for field, kind in (
            ("owned_jokers", "joker"),
            ("owned_consumables", "consumable"),
        ):
            for entry in event.get(field) or []:
                if not isinstance(entry, Mapping):
                    continue
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO owned_items(
                        decision_id, episode, ts, kind, slot, key, name, hidden
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision_id,
                        episode,
                        ts,
                        kind,
                        _optional_int(entry.get("slot")),
                        entry.get("key") or "",
                        entry.get("name") or "",
                        1 if entry.get("hidden") else 0,
                    ),
                )

        for field, default_kind in (
            ("shop_jokers", "joker"),
            ("shop_consumables", "consumable"),
            ("shop_vouchers", "voucher"),
            ("shop_packs", "pack"),
            ("shop_playing_cards", "playing_card"),
            ("pack_items", "pack_card"),
        ):
            for entry in event.get(field) or []:
                if not isinstance(entry, Mapping):
                    continue
                kind = default_kind
                if field == "pack_items" and isinstance(
                    entry.get("kind"), str
                ):
                    kind = entry["kind"]
                self._insert_offer(
                    decision_id,
                    ts,
                    episode,
                    ante,
                    kind,
                    entry,
                )

        chosen = event.get("chosen_item")
        if not isinstance(chosen, Mapping):
            return
        action = chosen.get("action")
        kind = chosen.get("kind")
        if not isinstance(action, str) or not isinstance(kind, str):
            return
        if action not in ("buy", "sell", "use", "pick"):
            return
        name = chosen.get("name")
        key = chosen.get("key")
        if not name and not key:
            return
        hold = None
        if action == "sell" and episode is not None:
            previous = self._conn.execute(
                """
                SELECT decision_id FROM item_events
                WHERE episode = ? AND kind = ? AND key = ? AND action = 'buy'
                ORDER BY id DESC LIMIT 1
                """,
                (episode, kind, key),
            ).fetchone()
            if previous is not None:
                hold = max(0, decision_id - int(previous[0]))
        self._conn.execute(
            """
            INSERT INTO item_events(
                decision_id, episode, ts, ante, action, kind, slot, key,
                name, price, hidden, hold
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                episode,
                ts,
                ante,
                action,
                kind,
                _optional_int(chosen.get("slot")),
                key,
                name,
                _optional_float(chosen.get("price")),
                1 if chosen.get("hidden") else 0,
                hold,
            ),
        )
        if action in ("buy", "pick"):
            self._conn.execute(
                """
                UPDATE shop_offers SET bought = 1
                WHERE episode IS ? AND offer_kind = ? AND slot IS ?
                  AND key IS ? AND name IS ?
                """,
                (
                    episode,
                    kind,
                    _optional_int(chosen.get("slot")),
                    key,
                    name,
                ),
            )
            self._conn.execute(
                """
                UPDATE offer_sightings SET bought = 1
                WHERE id = (
                    SELECT id FROM offer_sightings
                    WHERE episode IS ? AND offer_kind = ? AND key IS ?
                      AND name IS ? AND decision_id <= ?
                    ORDER BY decision_id DESC, id DESC LIMIT 1
                )
                """,
                (
                    episode,
                    kind,
                    key,
                    name,
                    decision_id,
                ),
            )

    def _insert_offer(
        self,
        decision_id: int,
        ts: float,
        episode: int | None,
        ante: int | None,
        kind: str,
        entry: Mapping[str, Any],
    ) -> None:
        self._conn.execute(
            """
            INSERT OR IGNORE INTO shop_offers(
                decision_id, episode, ts, ante, offer_kind, slot, key, name,
                cost
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                episode,
                ts,
                ante,
                kind,
                _optional_int(entry.get("slot")),
                entry.get("key") or "",
                entry.get("name") or "",
                _optional_float(entry.get("price")),
            ),
        )
        self._conn.execute(
            """
            INSERT INTO offer_sightings(
                decision_id, episode, ts, ante, offer_kind, slot, key, name,
                cost
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                episode,
                ts,
                ante,
                kind,
                _optional_int(entry.get("slot")),
                entry.get("key") or "",
                entry.get("name") or "",
                _optional_float(entry.get("price")),
            ),
        )

    def _write_episode(self, event: Mapping[str, Any], ts: float) -> None:
        episode = _optional_int(event.get("episode"))
        if episode is None:
            return
        seed = _optional_int(event.get("seed"))
        end_reason = event.get("end_reason")
        if not isinstance(end_reason, str):
            extra = event.get("extra")
            if isinstance(extra, Mapping) and isinstance(
                extra.get("end_reason"), str
            ):
                end_reason = extra["end_reason"]
        fixture = event.get("fixture")
        fixture_text = (
            str(fixture)
            if fixture not in (None, False, "", True)
            else (None if fixture in (None, False) else "fixture")
        )
        self._conn.execute(
            """
            INSERT INTO episodes(
                episode, ts, seed, win, final_ante, steps, reward_sum,
                epsilon, training_steps, end_reason, fixture, json
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(episode) DO UPDATE SET
                ts=excluded.ts, seed=excluded.seed, win=excluded.win,
                final_ante=excluded.final_ante, steps=excluded.steps,
                reward_sum=excluded.reward_sum, epsilon=excluded.epsilon,
                training_steps=excluded.training_steps,
                end_reason=excluded.end_reason, fixture=excluded.fixture,
                json=excluded.json
            """,
            (
                episode,
                ts,
                seed,
                _bool_int(event.get("win")),
                _optional_int(event.get("final_ante")),
                _optional_int(event.get("steps")),
                _optional_float(event.get("reward_sum")),
                _optional_float(event.get("epsilon")),
                _optional_int(event.get("training_steps")),
                end_reason,
                fixture_text,
                _json(event),
            ),
        )
        values = flatten_numeric(event)
        win_value = _bool_int(event.get("win"))
        if win_value is not None:
            values["win"] = float(win_value)
        self._conn.executemany(
            """
            INSERT INTO metric_values(key, episode, value)
            VALUES(?, ?, ?)
            ON CONFLICT(key, episode) DO UPDATE SET value=excluded.value
            """,
            [(key, episode, value) for key, value in values.items()],
        )
        final_blind = event.get("final_blind")
        final_blind_ante = _optional_int(event.get("final_blind_ante"))
        final_blind_cleared = event.get("final_blind_cleared")
        if (
            isinstance(final_blind, str)
            and final_blind_ante is not None
            and isinstance(final_blind_cleared, bool)
        ):
            self._conn.execute(
                """
                INSERT OR IGNORE INTO blinds(
                    ts, episode, seed, ante, blind, cleared, p_clear,
                    expected_cash, margin
                ) VALUES(?, ?, ?, ?, ?, ?, NULL, NULL, NULL)
                """,
                (
                    ts,
                    episode,
                    seed,
                    final_blind_ante,
                    final_blind,
                    1 if final_blind_cleared else 0,
                ),
            )
        self._upsert_run_done(event, ts)
        if self.retention:
            cutoff = episode - self.retention
            for table in (
                "decisions",
                "shop_offers",
                "offer_sightings",
                "owned_items",
                "item_events",
            ):
                self._conn.execute(
                    f"DELETE FROM {table} WHERE episode < ?", (cutoff,)
                )

    def _write_generic_event(
        self, event: Mapping[str, Any], ts: float, kind: str
    ) -> None:
        cursor = self._conn.execute(
            "INSERT INTO events(ts, kind, episode, seed, json) VALUES(?, ?, ?, ?, ?)",
            (
                ts,
                kind,
                _optional_int(event.get("episode")),
                _optional_int(event.get("seed")),
                _json(event),
            ),
        )
        event_id = int(cursor.lastrowid)
        values = flatten_numeric(event)
        self._conn.executemany(
            "INSERT OR REPLACE INTO event_values(event_id, key, value) VALUES(?, ?, ?)",
            [(event_id, key, value) for key, value in values.items()],
        )

    def _upsert_run_live(
        self, event: Mapping[str, Any], ts: float, *, decisions: int
    ) -> None:
        episode = _optional_int(event.get("episode"))
        seed = _optional_int(event.get("seed"))
        self._conn.execute(
            """
            INSERT INTO runs(
                key, seed, episode, status, stage, ante, blind, next_blind,
                decisions, last_action, money, epsilon, updated_at
            ) VALUES(?, ?, ?, 'live', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                stage=excluded.stage,
                ante=excluded.ante,
                blind=excluded.blind,
                next_blind=excluded.next_blind,
                decisions=runs.decisions + ?,
                last_action=excluded.last_action,
                money=excluded.money,
                epsilon=excluded.epsilon,
                updated_at=excluded.updated_at
            """,
            (
                run_key(seed, episode),
                seed,
                episode,
                event.get("stage"),
                _optional_int(event.get("ante")),
                event.get("blind"),
                event.get("next_blind"),
                decisions,
                event.get("chosen_key"),
                _optional_float(event.get("money")),
                _optional_float(event.get("epsilon")),
                ts,
                decisions,
            ),
        )

    def _upsert_run_done(self, event: Mapping[str, Any], ts: float) -> None:
        episode = _optional_int(event.get("episode"))
        seed = _optional_int(event.get("seed"))
        end_reason = event.get("end_reason")
        extra = event.get("extra")
        if not isinstance(end_reason, str) and isinstance(extra, Mapping):
            end_reason = extra.get("end_reason")
        self._conn.execute(
            """
            INSERT INTO runs(
                key, seed, episode, status, updated_at, win, final_ante,
                end_reason, steps
            ) VALUES(?, ?, ?, 'done', ?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                status='done',
                updated_at=excluded.updated_at,
                win=excluded.win,
                final_ante=excluded.final_ante,
                end_reason=excluded.end_reason,
                steps=excluded.steps
            """,
            (
                run_key(seed, episode),
                seed,
                episode,
                ts,
                _bool_int(event.get("win")),
                _optional_int(event.get("final_ante")),
                end_reason if isinstance(end_reason, str) else None,
                _optional_int(event.get("steps")),
            ),
        )


class _Flush:
    def __init__(self, done: threading.Event) -> None:
        self.done = done


# --- read-only queries ------------------------------------------------------


def connect_readonly(path: str | Path) -> sqlite3.Connection:
    uri = f"file:{Path(path)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _hourly_rate(count: int, seconds: float | None) -> float | None:
    if count <= 0 or seconds is None or seconds <= 0:
        return None
    return float(count) * 3600.0 / float(seconds)


def throughput_series(
    conn: sqlite3.Connection,
    *,
    window: int = 20,
    points: int = 500,
) -> dict[str, Any]:
    """Rolling episodes/hour over the run's episode order."""

    window = max(2, int(window))
    rows = conn.execute(
        "SELECT episode, ts FROM episodes WHERE ts IS NOT NULL ORDER BY ts, episode"
    ).fetchall()
    if len(rows) < 2:
        return {"points": [], "total": len(rows), "window": window}
    step = max(1, math.ceil(len(rows) / max(1, int(points))))
    output = []
    for index, row in enumerate(rows):
        if index % step and index != len(rows) - 1:
            continue
        first = max(0, index - window + 1)
        span = float(row["ts"]) - float(rows[first]["ts"])
        rate = _hourly_rate(index - first, span)
        if rate is not None:
            output.append([int(row["episode"]), rate])
    return {"points": output, "total": len(rows), "window": window}


def counts(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute(
        """
        SELECT COUNT(*) AS episodes,
               COALESCE(SUM(win), 0) AS wins,
               AVG(final_ante) AS mean_final_ante,
               MAX(episode) AS last_episode,
               MIN(ts) AS first_ts,
               MAX(ts) AS last_ts,
               SUM(CASE WHEN training_steps > 0 THEN 1 ELSE 0 END) AS trained_episodes
        FROM episodes
        """
    ).fetchone()
    decisions = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
    start_row = conn.execute("SELECT MIN(ts) FROM run_start").fetchone()
    first_ts = row["first_ts"]
    if start_row is not None and start_row[0] is not None:
        first_ts = (
            float(start_row[0])
            if first_ts is None
            else min(float(first_ts), float(start_row[0]))
        )
    last_ts = row["last_ts"]
    run_seconds = (
        max(0.0, float(last_ts) - float(first_ts))
        if last_ts is not None and first_ts is not None
        else None
    )
    overall = _hourly_rate(int(row["episodes"] or 0), run_seconds)
    recent = conn.execute(
        "SELECT ts FROM episodes WHERE ts IS NOT NULL ORDER BY ts DESC LIMIT 20"
    ).fetchall()
    recent_rate = None
    if len(recent) >= 2:
        recent_rate = _hourly_rate(
            len(recent) - 1,
            float(recent[0]["ts"]) - float(recent[-1]["ts"]),
        )
    rate_15m = None
    if last_ts is not None:
        window_start = float(last_ts) - 900.0
        if first_ts is not None:
            window_start = max(window_start, float(first_ts))
        window_rows = conn.execute(
            "SELECT ts FROM episodes WHERE ts IS NOT NULL AND ts >= ?",
            (window_start,),
        ).fetchall()
        if len(window_rows) >= 2:
            rate_15m = _hourly_rate(
                len(window_rows),
                float(last_ts) - float(window_rows[0]["ts"]),
            )
    return {
        "episodes": int(row["episodes"] or 0),
        "wins": int(row["wins"] or 0),
        "mean_final_ante": row["mean_final_ante"],
        "last_episode": row["last_episode"],
        "trained_episodes": int(row["trained_episodes"] or 0),
        "decisions": int(decisions),
        "first_ts": first_ts,
        "last_ts": last_ts,
        "run_seconds": run_seconds,
        "episodes_per_hour": overall,
        "episodes_per_hour_20": recent_rate,
        "episodes_per_hour_15m": rate_15m,
    }


def episodes_page(
    conn: sqlite3.Connection,
    *,
    offset: int = 0,
    limit: int = 100,
    win: bool | None = None,
    fixture: bool | None = None,
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if win is True:
        clauses.append("win = 1")
    elif win is False:
        clauses.append("(win = 0 OR win IS NULL)")
    if fixture is True:
        clauses.append("fixture IS NOT NULL")
    elif fixture is False:
        clauses.append("fixture IS NULL")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    total = conn.execute(
        f"SELECT COUNT(*) FROM episodes {where}", params
    ).fetchone()[0]
    rows = conn.execute(
        f"""
        SELECT json FROM episodes {where}
        ORDER BY episode DESC LIMIT ? OFFSET ?
        """,
        [*params, max(1, int(limit)), max(0, int(offset))],
    ).fetchall()
    episodes = []
    for row in rows:
        try:
            episodes.append(json.loads(row["json"]))
        except (TypeError, json.JSONDecodeError):
            continue
    return {
        "episodes": episodes,
        "total": int(total),
        "offset": max(0, int(offset)),
        "limit": max(1, int(limit)),
    }


def series(
    conn: sqlite3.Connection,
    key: str,
    *,
    rolling: int = 1,
    start: int | None = None,
    end: int | None = None,
    points: int = 2000,
) -> dict[str, Any]:
    clauses = ["key = ?"]
    params: list[Any] = [key]
    if start is not None:
        clauses.append("episode >= ?")
        params.append(int(start))
    if end is not None:
        clauses.append("episode <= ?")
        params.append(int(end))
    where = " AND ".join(clauses)
    total = conn.execute(
        f"SELECT COUNT(*) FROM metric_values WHERE {where}", params
    ).fetchone()[0]
    if not total:
        return {"key": key, "rolling": rolling, "points": [], "total": 0, "bucket": 1}
    window = max(1, min(int(rolling), 10_000))
    bucket = max(1, math.ceil(total / max(1, int(points))))
    if window == 1 and bucket == 1:
        rows = conn.execute(
            f"SELECT episode, value FROM metric_values WHERE {where} ORDER BY episode",
            params,
        ).fetchall()
        data = [[int(row[0]), float(row[1])] for row in rows]
        return {
            "key": key,
            "rolling": window,
            "points": data,
            "total": int(total),
            "bucket": 1,
        }
    rows = conn.execute(
        f"""
        SELECT (episode / ?) * ? AS x, AVG(y) AS y FROM (
            SELECT episode,
                   AVG(value) OVER (
                       ORDER BY episode ROWS BETWEEN ? PRECEDING AND CURRENT ROW
                   ) AS y
            FROM metric_values WHERE {where}
        ) GROUP BY x ORDER BY x
        """,
        [bucket, bucket, window - 1, *params],
    ).fetchall()
    data = [[int(row["x"]), float(row["y"])] for row in rows if row["y"] is not None]
    return {
        "key": key,
        "rolling": window,
        "points": data,
        "total": int(total),
        "bucket": bucket,
    }


def series_many(
    conn: sqlite3.Connection,
    specs: Sequence[Mapping[str, Any]],
    *,
    points: int = 2000,
) -> list[dict[str, Any]]:
    return [
        series(
            conn,
            str(spec["key"]),
            rolling=int(spec.get("rolling", 1)),
            start=spec.get("from"),
            end=spec.get("to"),
            points=points,
        )
        for spec in specs
        if isinstance(spec, Mapping) and spec.get("key")
    ]


def catalog(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT m.key AS key, MIN(m.value) AS min, MAX(m.value) AS max,
               COUNT(*) AS count,
               (SELECT m2.value FROM metric_values m2
                WHERE m2.key = m.key ORDER BY m2.episode DESC LIMIT 1) AS latest
        FROM metric_values m
        GROUP BY m.key
        ORDER BY m.key
        """
    ).fetchall()
    output = []
    for row in rows:
        key = row["key"]
        output.append(
            {
                "key": key,
                "label": key.replace("_", " ").replace(".", " · "),
                "latest": row["latest"],
                "min": row["min"],
                "max": row["max"],
                "count": int(row["count"]),
            }
        )
    return output


def runs(
    conn: sqlite3.Connection,
    *,
    live_limit: int = 30,
    finished_limit: int = 50,
) -> list[dict[str, Any]]:
    live = conn.execute(
        """
        SELECT * FROM runs WHERE status = 'live'
        ORDER BY updated_at DESC LIMIT ?
        """,
        (max(0, int(live_limit)),),
    ).fetchall()
    finished = conn.execute(
        """
        SELECT * FROM runs WHERE status = 'done'
        ORDER BY updated_at DESC LIMIT ?
        """,
        (max(0, int(finished_limit)),),
    ).fetchall()
    output = []
    for row in [*live, *finished]:
        item = dict(row)
        item["win"] = None if item["win"] is None else bool(item["win"])
        output.append(item)
    return output


def blind_summary(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT ante, COUNT(*) AS total, COALESCE(SUM(cleared), 0) AS cleared,
               AVG(p_clear) AS p_clear, AVG(expected_cash) AS cash,
               AVG(margin) AS margin
        FROM blinds GROUP BY ante ORDER BY ante
        """
    ).fetchall()
    return [dict(row) for row in rows]


def blind_stats(conn: sqlite3.Connection) -> dict[str, Any]:
    rows = conn.execute(
        """
        SELECT ante, blind, COUNT(*) AS attempts,
               COALESCE(SUM(cleared), 0) AS clears,
               AVG(CASE WHEN cleared = 1 THEN p_clear END) AS p_clear,
               AVG(CASE WHEN cleared = 1 THEN margin END) AS margin
        FROM blinds
        GROUP BY ante, blind
        ORDER BY ante, blind
        """
    ).fetchall()
    grid = []
    by_ante: dict[int, dict[str, Any]] = {}
    by_type: dict[str, dict[str, Any]] = {}
    total_attempts = 0
    total_clears = 0
    total_deaths = 0
    for row in rows:
        ante = _optional_int(row["ante"])
        blind = row["blind"] if isinstance(row["blind"], str) else "unknown"
        attempts = int(row["attempts"] or 0)
        clears = int(row["clears"] or 0)
        deaths = max(0, attempts - clears)
        item = {
            "ante": ante,
            "blind": blind,
            "attempts": attempts,
            "clears": clears,
            "deaths": deaths,
            "clear_rate": _rate(clears, attempts),
            "p_clear": row["p_clear"],
            "margin": row["margin"],
        }
        grid.append(item)
        if ante is not None:
            bucket = by_ante.setdefault(
                ante, {"ante": ante, "attempts": 0, "clears": 0, "deaths": 0}
            )
            bucket["attempts"] += attempts
            bucket["clears"] += clears
            bucket["deaths"] += deaths
        bucket = by_type.setdefault(
            blind, {"blind": blind, "attempts": 0, "clears": 0, "deaths": 0}
        )
        bucket["attempts"] += attempts
        bucket["clears"] += clears
        bucket["deaths"] += deaths
        total_attempts += attempts
        total_clears += clears
        total_deaths += deaths
    for bucket in [*by_ante.values(), *by_type.values()]:
        bucket["clear_rate"] = _rate(bucket["clears"], bucket["attempts"])
    deaths = sorted(
        [item for item in grid if item["deaths"] > 0],
        key=lambda item: (-item["deaths"], item["clear_rate"] or 1.0),
    )
    clears = sorted(
        [item for item in grid if item["clears"] > 0],
        key=lambda item: (-item["clears"], -(item["clear_rate"] or 0.0)),
    )
    for item in deaths:
        item["death_share"] = (
            item["deaths"] / total_deaths if total_deaths else None
        )
    return {
        "attempts": total_attempts,
        "clears": total_clears,
        "deaths": total_deaths,
        "clear_rate": _rate(total_clears, total_attempts),
        "grid": grid,
        "by_ante": sorted(by_ante.values(), key=lambda item: item["ante"]),
        "by_type": sorted(by_type.values(), key=lambda item: item["blind"]),
        "death_leaders": deaths,
        "clear_leaders": clears,
        "most_common_death": deaths[0] if deaths else None,
        "most_cleared": clears[0] if clears else None,
        "has_losses": any(item["deaths"] > 0 for item in grid),
        "avg_p_clear": conn.execute(
            "SELECT AVG(p_clear) FROM blinds WHERE cleared = 1"
        ).fetchone()[0],
        "avg_margin": conn.execute(
            "SELECT AVG(margin) FROM blinds WHERE cleared = 1"
        ).fetchone()[0],
    }


def _rate(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or not denominator:
        return None
    return float(numerator) / float(denominator)


def item_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    offers = conn.execute(
        """
        SELECT COUNT(*) AS offered,
               COALESCE(SUM(bought), 0) AS bought,
               COALESCE(SUM(CASE WHEN bought = 1 THEN cost ELSE 0 END), 0) AS spend
        FROM shop_offers
        """
    ).fetchone()
    actions = {
        row["action"]: row
        for row in conn.execute(
            """
            SELECT action, COUNT(*) AS total,
                   COALESCE(SUM(price), 0) AS value
            FROM item_events GROUP BY action
            """
        ).fetchall()
    }
    baseline = conn.execute(
        "SELECT AVG(win) AS win, AVG(final_ante) AS ante FROM episodes"
    ).fetchone()
    offered = int(offers["offered"] or 0)
    bought = int(offers["bought"] or 0)
    return {
        "offers": offered,
        "bought": bought,
        "conversion": _rate(bought, offered),
        "spend": float(offers["spend"] or 0.0),
        "sold": int(actions["sell"]["total"]) if "sell" in actions else 0,
        "recovered": (
            float(actions["sell"]["value"]) if "sell" in actions else 0.0
        ),
        "used": int(actions["use"]["total"]) if "use" in actions else 0,
        "picked": int(actions["pick"]["total"]) if "pick" in actions else 0,
        "baseline_win_rate": baseline["win"],
        "baseline_mean_ante": baseline["ante"],
    }


def item_rows(
    conn: sqlite3.Connection,
    *,
    kind: str | None = None,
    min_offered: int = 0,
    sort: str = "bought",
    limit: int = 300,
) -> list[dict[str, Any]]:
    kind_clause = " AND offer_kind = ?" if kind else ""
    kind_params: list[Any] = [kind] if kind else []
    rows: dict[tuple[str, str], dict[str, Any]] = {}

    def entry(item_kind: str, key: Any, name: Any) -> dict[str, Any] | None:
        if not isinstance(item_kind, str) or not item_kind:
            return None
        key_text = key if isinstance(key, str) else ""
        name_text = name if isinstance(name, str) else ""
        if not key_text and not name_text:
            return None
        identity = (item_kind, key_text or name_text)
        item = rows.get(identity)
        if item is None:
            item = rows[identity] = {
                "kind": item_kind,
                "key": key_text,
                "name": name_text or key_text,
                "offered": 0,
                "bought": 0,
                "sold": 0,
                "used": 0,
                "picked": 0,
                "price_sum": 0.0,
                "price_count": 0,
                "buy_episodes": set(),
                "bought_wins": 0,
                "bought_ante": 0.0,
                "owned_episodes": set(),
                "owned_wins": 0,
                "owned_ante": 0.0,
                "hold_gaps": [],
            }
        return item

    for row in conn.execute(
        f"""
        SELECT offer_kind, key, name, COUNT(*) AS offered,
               COALESCE(SUM(bought), 0) AS bought, AVG(cost) AS price
        FROM shop_offers WHERE 1 = 1 {kind_clause}
        GROUP BY offer_kind, key, name
        """,
        kind_params,
    ).fetchall():
        item = entry(row["offer_kind"], row["key"], row["name"])
        if item is None:
            continue
        item["offered"] = int(row["offered"] or 0)
        item["bought"] = int(row["bought"] or 0)
        if row["price"] is not None:
            item["price_sum"] += float(row["price"])
            item["price_count"] += 1

    action_kind_clause = " WHERE kind = ?" if kind else ""
    for row in conn.execute(
        f"""
        SELECT kind, key, name, action, COUNT(*) AS total, AVG(price) AS price
        FROM item_events {action_kind_clause}
        GROUP BY kind, key, name, action
        """,
        kind_params,
    ).fetchall():
        item = entry(row["kind"], row["key"], row["name"])
        if item is None:
            continue
        action = row["action"]
        if action == "buy":
            item["bought"] = max(item["bought"], int(row["total"] or 0))
        elif action == "sell":
            item["sold"] = int(row["total"] or 0)
        elif action == "use":
            item["used"] = int(row["total"] or 0)
        elif action == "pick":
            item["picked"] = int(row["total"] or 0)

    outcome_kind_clause = " AND e.kind = ?" if kind else ""
    for row in conn.execute(
        f"""
        SELECT e.kind, e.key, e.name, e.episode, ep.win, ep.final_ante
        FROM item_events e
        JOIN episodes ep ON ep.episode = e.episode
        WHERE e.action = 'buy' {outcome_kind_clause}
        GROUP BY e.kind, e.key, e.name, e.episode
        """,
        kind_params,
    ).fetchall():
        item = entry(row["kind"], row["key"], row["name"])
        if item is None:
            continue
        item["buy_episodes"].add(int(row["episode"]))
        if row["win"] is not None:
            item["bought_wins"] += int(row["win"])
        if row["final_ante"] is not None:
            item["bought_ante"] += float(row["final_ante"])

    owned_kind_clause = " AND o.kind = ?" if kind else ""
    for row in conn.execute(
        f"""
        SELECT o.kind, o.key, o.name, o.episode, ep.win, ep.final_ante
        FROM owned_items o
        JOIN episodes ep ON ep.episode = o.episode
        WHERE o.hidden = 0 {owned_kind_clause}
        GROUP BY o.kind, o.key, o.name, o.episode
        """,
        kind_params,
    ).fetchall():
        item = entry(row["kind"], row["key"], row["name"])
        if item is None:
            continue
        item["owned_episodes"].add(int(row["episode"]))
        if row["win"] is not None:
            item["owned_wins"] += int(row["win"])
        if row["final_ante"] is not None:
            item["owned_ante"] += float(row["final_ante"])

    for row in conn.execute(
        f"""
        SELECT kind, key, name, hold FROM item_events
        WHERE action = 'sell' AND hold IS NOT NULL
        {'AND kind = ?' if kind else ''}
        """,
        kind_params,
    ).fetchall():
        item = entry(row["kind"], row["key"], row["name"])
        if item is not None and row["hold"] is not None:
            item["hold_gaps"].append(int(row["hold"]))

    episodes = int(
        conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] or 0
    )
    baseline_win = conn.execute("SELECT AVG(win) FROM episodes").fetchone()[0]
    output: list[dict[str, Any]] = []
    for item in rows.values():
        offered = item["offered"]
        bought = item["bought"]
        buy_episodes = len(item["buy_episodes"])
        owned_episodes = len(item["owned_episodes"])
        if (
            min_offered > 0
            and offered < min_offered
            and not bought
            and not item["sold"]
            and not owned_episodes
        ):
            continue
        output.append(
            {
                "kind": item["kind"],
                "key": item["key"],
                "name": item["name"],
                "offered": offered,
                "bought": bought,
                "buy_rate": (
                    min(1.0, _rate(bought, offered) or 0.0)
                    if offered
                    else None
                ),
                "sold": item["sold"],
                "sold_after_buy": (
                    min(1.0, _rate(item["sold"], bought) or 0.0)
                    if bought
                    else None
                ),
                "used": item["used"],
                "picked": item["picked"],
                "mean_price": (
                    item["price_sum"] / item["price_count"]
                    if item["price_count"]
                    else None
                ),
                "buy_episodes": buy_episodes,
                "win_rate_bought": (
                    _rate(item["bought_wins"], buy_episodes)
                    if buy_episodes
                    else None
                ),
                "mean_ante_bought": (
                    item["bought_ante"] / buy_episodes if buy_episodes else None
                ),
                "owned_episodes": owned_episodes,
                "owned_share": (
                    owned_episodes / episodes if episodes else None
                ),
                "win_rate_owned": (
                    _rate(item["owned_wins"], owned_episodes)
                    if owned_episodes
                    else None
                ),
                "mean_ante_owned": (
                    item["owned_ante"] / owned_episodes
                    if owned_episodes
                    else None
                ),
                "win_lift": (
                    (
                        _rate(item["owned_wins"], owned_episodes)
                        - float(baseline_win)
                    )
                    if owned_episodes and baseline_win is not None
                    else None
                ),
                "median_hold": (
                    statistics.median(item["hold_gaps"])
                    if item["hold_gaps"]
                    else None
                ),
            }
        )

    if sort == "name":
        output.sort(key=lambda item: item["name"].lower())
    else:
        output.sort(
            key=lambda item: (
                item.get(sort) is None,
                -(item.get(sort) or 0),
                item["name"].lower(),
            )
        )
    return output[: max(1, int(limit))]


def item_detail(
    conn: sqlite3.Connection,
    *,
    kind: str,
    key: str,
    limit: int = 300,
) -> dict[str, Any]:
    rows = conn.execute(
        """
        SELECT e.id, e.action, e.episode, e.ts, e.ante, e.price, e.name,
               e.hidden, ep.win, ep.final_ante
        FROM item_events e
        LEFT JOIN episodes ep ON ep.episode = e.episode
        WHERE e.kind = ? AND (e.key = ? OR e.name = ?)
        ORDER BY e.id DESC LIMIT ?
        """,
        (kind, key, key, max(1, min(1000, int(limit)))),
    ).fetchall()
    events = [dict(row) for row in rows]
    name = next(
        (event["name"] for event in events if event.get("name")),
        key,
    )
    episodes: dict[int, dict[str, Any]] = {}
    for event in reversed(events):
        episode = event.get("episode")
        if episode is None:
            continue
        item = episodes.setdefault(
            int(episode),
            {
                "episode": int(episode),
                "win": None if event["win"] is None else bool(event["win"]),
                "final_ante": event["final_ante"],
                "bought": 0,
                "sold": 0,
                "used": 0,
                "picked": 0,
                "spend": 0.0,
                "recovered": 0.0,
            },
        )
        action = event["action"]
        if action == "buy":
            item["bought"] += 1
            item["spend"] += float(event["price"] or 0.0)
        elif action == "sell":
            item["sold"] += 1
            item["recovered"] += float(event["price"] or 0.0)
        elif action == "use":
            item["used"] += 1
        elif action == "pick":
            item["picked"] += 1
    return {
        "kind": kind,
        "key": key,
        "name": name,
        "events": list(reversed(events)),
        "episodes": sorted(episodes.values(), key=lambda item: item["episode"]),
    }


def synergy(
    conn: sqlite3.Connection,
    *,
    source_kind: str,
    source_key: str,
    target_kind: str | None = None,
    min_targets: int = 2,
    sort: str = "episode_lift",
    limit: int = 300,
) -> dict[str, Any]:
    """Conditional acquisition rates for targets after a source is picked up."""

    source_sql = """
        WITH source AS (
            SELECT episode, MIN(decision_id) AS first_id,
                   COUNT(*) AS acquisitions
            FROM item_events
            WHERE action IN ('buy', 'pick') AND kind = ? AND key = ?
            GROUP BY episode
        )
    """
    source_rows = conn.execute(
        source_sql + "SELECT episode, first_id, acquisitions FROM source",
        (source_kind, source_key),
    ).fetchall()
    source_episodes = len(source_rows)
    total_episodes = int(
        conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] or 0
    )
    source_name = conn.execute(
        """
        SELECT name FROM item_events
        WHERE kind = ? AND key = ? ORDER BY id DESC LIMIT 1
        """,
        (source_kind, source_key),
    ).fetchone()
    source_win = conn.execute(
        source_sql
        + """
        SELECT AVG(ep.win) AS win FROM episodes ep
        JOIN source s ON s.episode = ep.episode
        """,
        (source_kind, source_key),
    ).fetchone()
    baseline_win = conn.execute("SELECT AVG(win) FROM episodes").fetchone()[0]
    sightings_available = bool(
        conn.execute("SELECT COUNT(*) FROM offer_sightings").fetchone()[0]
    )

    rows: dict[tuple[str, str], dict[str, Any]] = {}

    def entry(kind: Any, key: Any, name: Any) -> dict[str, Any] | None:
        if not isinstance(kind, str) or not kind:
            return None
        key_text = key if isinstance(key, str) else ""
        name_text = name if isinstance(name, str) else ""
        if not key_text and not name_text:
            return None
        identity = (kind, key_text or name_text)
        item = rows.get(identity)
        if item is None:
            item = rows[identity] = {
                "kind": kind,
                "key": key_text,
                "name": name_text or key_text,
                "episodes_after": 0,
                "picks_after": 0,
                "baseline_episodes": 0,
                "baseline_picks": 0,
                "offers_after": 0,
                "bought_after": 0,
                "baseline_offers": 0,
                "baseline_bought": 0,
            }
        return item

    target_clause = " AND e.kind = ?" if target_kind else ""
    target_params: list[Any] = [target_kind] if target_kind else []
    for row in conn.execute(
        source_sql
        + f"""
        SELECT e.kind, e.key, e.name,
               COUNT(DISTINCT e.episode) AS episodes,
               COUNT(*) AS picks
        FROM item_events e
        JOIN source s ON s.episode = e.episode AND e.decision_id > s.first_id
        WHERE e.action IN ('buy', 'pick')
          AND NOT (e.kind = ? AND e.key = ?) {target_clause}
        GROUP BY e.kind, e.key, e.name
        """,
        (source_kind, source_key, source_kind, source_key, *target_params),
    ).fetchall():
        item = entry(row["kind"], row["key"], row["name"])
        if item is not None:
            item["episodes_after"] = int(row["episodes"] or 0)
            item["picks_after"] = int(row["picks"] or 0)

    for row in conn.execute(
        f"""
        SELECT kind, key, name, COUNT(DISTINCT episode) AS episodes,
               COUNT(*) AS picks
        FROM item_events WHERE action IN ('buy', 'pick')
        {('AND kind = ?' if target_kind else '')}
        GROUP BY kind, key, name
        """,
        target_params,
    ).fetchall():
        item = entry(row["kind"], row["key"], row["name"])
        if item is not None:
            item["baseline_episodes"] = int(row["episodes"] or 0)
            item["baseline_picks"] = int(row["picks"] or 0)

    offer_clause = " AND o.offer_kind = ?" if target_kind else ""
    for row in conn.execute(
        source_sql
        + f"""
        SELECT o.offer_kind, o.key, o.name, COUNT(*) AS sightings,
               COALESCE(SUM(o.bought), 0) AS bought
        FROM offer_sightings o
        JOIN source s ON s.episode = o.episode AND o.decision_id > s.first_id
        WHERE NOT (o.offer_kind = ? AND o.key = ?) {offer_clause}
        GROUP BY o.offer_kind, o.key, o.name
        """,
        (source_kind, source_key, source_kind, source_key, *target_params),
    ).fetchall():
        item = entry(row["offer_kind"], row["key"], row["name"])
        if item is not None:
            item["offers_after"] = int(row["sightings"] or 0)
            item["bought_after"] = int(row["bought"] or 0)

    for row in conn.execute(
        f"""
        SELECT offer_kind, key, name, COUNT(*) AS sightings,
               COALESCE(SUM(bought), 0) AS bought
        FROM offer_sightings
        {('WHERE offer_kind = ?' if target_kind else '')}
        GROUP BY offer_kind, key, name
        """,
        target_params,
    ).fetchall():
        item = entry(row["offer_kind"], row["key"], row["name"])
        if item is not None:
            item["baseline_offers"] = int(row["sightings"] or 0)
            item["baseline_bought"] = int(row["bought"] or 0)

    def rate(numerator: Any, denominator: Any) -> float | None:
        if not denominator:
            return None
        return float(numerator or 0) / float(denominator)

    output: list[dict[str, Any]] = []
    for item in rows.values():
        if (
            item["episodes_after"] < int(min_targets)
            and item["offers_after"] < int(min_targets)
        ):
            continue
        episode_rate = rate(item["episodes_after"], source_episodes)
        baseline_episode_rate = rate(item["baseline_episodes"], total_episodes)
        offer_rate = rate(item["bought_after"], item["offers_after"])
        baseline_offer_rate = rate(
            item["baseline_bought"], item["baseline_offers"]
        )
        output.append(
            {
                **item,
                "episode_rate": episode_rate,
                "baseline_episode_rate": baseline_episode_rate,
                "episode_lift": (
                    episode_rate / baseline_episode_rate
                    if episode_rate is not None and baseline_episode_rate
                    else None
                ),
                "offer_rate": offer_rate,
                "baseline_offer_rate": baseline_offer_rate,
                "offer_lift": (
                    offer_rate / baseline_offer_rate
                    if offer_rate is not None and baseline_offer_rate
                    else None
                ),
            }
        )

    sort_key = {
        "episode_lift": "episode_lift",
        "offer_lift": "offer_lift",
        "episodes_after": "episodes_after",
        "picks_after": "picks_after",
        "offers_after": "offers_after",
        "bought_after": "bought_after",
    }.get(sort, "episode_lift")
    if sort_key == "episode_lift" or sort_key == "offer_lift":
        output.sort(
            key=lambda item: (
                item.get(sort_key) is None,
                -(item.get(sort_key) or 0),
                -item["episodes_after"],
                item["name"].lower(),
            )
        )
    else:
        output.sort(
            key=lambda item: (
                -(item.get(sort_key) or 0),
                item["name"].lower(),
            )
        )
    return {
        "source": {
            "kind": source_kind,
            "key": source_key,
            "name": (
                source_name["name"]
                if source_name is not None and source_name["name"]
                else source_key
            ),
            "episodes": source_episodes,
            "acquisitions": sum(
                int(row["acquisitions"] or 0) for row in source_rows
            ),
            "win_rate": source_win["win"] if source_win is not None else None,
            "baseline_win_rate": baseline_win,
        },
        "targets": output[: max(1, min(1000, int(limit)))],
        "total_episodes": total_episodes,
        "sightings_available": sightings_available,
        "min_targets": int(min_targets),
        "sort": sort,
    }


def recent_decisions(
    conn: sqlite3.Connection,
    *,
    after_id: int = 0,
    limit: int = 100,
    episode: int | None = None,
) -> list[dict[str, Any]]:
    clauses = ["id > ?"]
    params: list[Any] = [max(0, int(after_id))]
    if episode is not None:
        clauses.append("episode = ?")
        params.append(int(episode))
    newest = int(after_id) == 0
    order = "DESC" if newest else "ASC"
    rows = conn.execute(
        f"""
        SELECT id, json FROM decisions WHERE {' AND '.join(clauses)}
        ORDER BY id {order} LIMIT ?
        """,
        [*params, max(1, int(limit))],
    ).fetchall()
    if newest:
        rows = list(reversed(rows))
    output = []
    for row in rows:
        try:
            item = json.loads(row["json"])
        except (TypeError, json.JSONDecodeError):
            continue
        item["_id"] = int(row["id"])
        output.append(item)
    return output


def recent_events(
    conn: sqlite3.Connection,
    *,
    after_id: int = 0,
    limit: int = 100,
) -> list[dict[str, Any]]:
    newest = int(after_id) == 0
    order = "DESC" if newest else "ASC"
    rows = conn.execute(
        f"""
        SELECT id, json FROM events WHERE id > ?
        ORDER BY id {order} LIMIT ?
        """,
        (max(0, int(after_id)), max(1, int(limit))),
    ).fetchall()
    if newest:
        rows = list(reversed(rows))
    output = []
    for row in rows:
        try:
            item = json.loads(row["json"])
        except (TypeError, json.JSONDecodeError):
            continue
        item["_id"] = int(row["id"])
        output.append(item)
    return output


def run_start(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute(
        "SELECT json FROM run_start ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return {}
    try:
        return json.loads(row["json"])
    except (TypeError, json.JSONDecodeError):
        return {}


def max_ids(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        "episode": int(
            conn.execute("SELECT COALESCE(MAX(episode), -1) FROM episodes").fetchone()[0]
        ),
        "decision": int(
            conn.execute("SELECT COALESCE(MAX(id), 0) FROM decisions").fetchone()[0]
        ),
        "event": int(
            conn.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]
        ),
    }


# --- import -----------------------------------------------------------------


def import_run_dir(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    force: bool = False,
    retention: int = DEFAULT_RETENTION,
) -> dict[str, Any]:
    """Stream an existing run's JSONL files into a fresh database."""

    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / DB_FILENAME
    if target.exists():
        if not force:
            raise FileExistsError(f"{target} already exists; pass --force")
        target.unlink()
    store = RunStore(target, run_id=run_dir.name, retention=retention)
    imported = {"episodes": 0, "decisions": 0, "events": 0}
    metric_episodes: set[int] = set()
    try:
        metrics_path = run_dir / "metrics.jsonl"
        if metrics_path.is_file():
            with metrics_path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(row, Mapping):
                        continue
                    if "event" not in row:
                        row = {"event": "episode", **row}
                    if _optional_int(row.get("episode")) is not None:
                        metric_episodes.add(int(row["episode"]))
                    store.emit(row)
                    imported["episodes" if row.get("event") == "episode" else "events"] += 1
        events_path = run_dir / "events.jsonl"
        if events_path.is_file():
            with events_path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(row, Mapping):
                        continue
                    kind = row.get("event")
                    episode = _optional_int(row.get("episode"))
                    if kind == "episode" and episode in metric_episodes:
                        # metrics.jsonl rows are richer than event rows
                        continue
                    store.emit(row)
                    if kind == "decision":
                        imported["decisions"] += 1
                    else:
                        imported["events"] += 1
        store.flush()
    finally:
        store.close()
    if store.error is not None:
        raise store.error
    return {"db": str(target), **imported}


def ensure_store(
    run_dir: str | Path,
    *,
    retention: int = DEFAULT_RETENTION,
) -> Path:
    """Return the run database, importing JSONL artifacts when missing."""

    run_dir = Path(run_dir)
    target = run_dir / DB_FILENAME
    if target.is_file():
        ensure_schema(target)
        return target
    metrics = run_dir / "metrics.jsonl"
    events = run_dir / "events.jsonl"
    if metrics.is_file() or events.is_file():
        import_run_dir(run_dir, db_path=target, retention=retention)
    return target


# --- CLI --------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SQLite telemetry store for Jimbo runs."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import", help="Import metrics/events JSONL into SQLite")
    imp.add_argument("--run-dir", type=Path, required=True)
    imp.add_argument("--db", type=Path, default=None)
    imp.add_argument("--force", action="store_true")
    imp.add_argument("--retention", type=int, default=DEFAULT_RETENTION)
    stats = sub.add_parser("stats", help="Print row counts for a database")
    stats.add_argument("--db", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "import":
        result = import_run_dir(
            args.run_dir,
            db_path=args.db,
            force=args.force,
            retention=args.retention,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "stats":
        conn = connect_readonly(args.db)
        try:
            print(json.dumps(counts(conn), indent=2, sort_keys=True))
        finally:
            conn.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
