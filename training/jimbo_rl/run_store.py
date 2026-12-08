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
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = 1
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
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES('schema_version', ?)",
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
        self._conn.execute(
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
        self._upsert_run_done(event, ts)
        if self.retention:
            self._conn.execute(
                "DELETE FROM decisions WHERE episode < ?",
                (episode - self.retention,),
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


def counts(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute(
        """
        SELECT COUNT(*) AS episodes,
               COALESCE(SUM(win), 0) AS wins,
               AVG(final_ante) AS mean_final_ante,
               MAX(episode) AS last_episode,
               SUM(CASE WHEN training_steps > 0 THEN 1 ELSE 0 END) AS trained_episodes
        FROM episodes
        """
    ).fetchone()
    decisions = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
    return {
        "episodes": int(row["episodes"] or 0),
        "wins": int(row["wins"] or 0),
        "mean_final_ante": row["mean_final_ante"],
        "last_episode": row["last_episode"],
        "trained_episodes": int(row["trained_episodes"] or 0),
        "decisions": int(decisions),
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
