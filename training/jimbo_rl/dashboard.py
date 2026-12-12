"""Local, standard-library-only training dashboard for ``online_q`` runs.

Run from ``training/``::

    python -m jimbo_rl.dashboard --run-dir ../datasets/runs/online_q_example

The server reads ``telemetry.sqlite3`` from the run directory. If the database
is missing but ``metrics.jsonl`` or ``events.jsonl`` exist, they are imported
once on first open. The page loads a bounded bootstrap payload, then polls for
incremental rows; full-history charts are aggregated server-side and episode
tables are paged, so a 10k-episode run stays fast.

Design notes:

* SQLite (WAL) is the run store; JSONL remains the portable per-episode log;
* embedded HTML/CSS/JS with a vendored uPlot build for interactive charts;
* no external scripts, fonts, frameworks, animations, or glow effects;
* the metric catalog is discovered from stored numeric values, so new fields
  appear in the training-metric picker without a schema change;
* only public telemetry is displayed. The dashboard never reconstructs hidden
  card or Joker identities from observations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

from . import run_store as run_db

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_REFRESH = 1.0
DEFAULT_METRICS_LIMIT = 1200
DEFAULT_EVENTS_LIMIT = 1500
DEFAULT_STALE_AFTER = 60.0

METRICS_FILENAME = "metrics.jsonl"
SUMMARY_FILENAME = "summary.json"
EVENTS_FILENAME = "events.jsonl"

# Vendored chart runtime (uPlot, MIT). Only these names are served.
STATIC_DIR = Path(__file__).with_name("static")
STATIC_ROUTES = {
    "/static/uplot.js": ("uplot.min.js", "text/javascript; charset=utf-8"),
    "/static/uplot.css": ("uplot.min.css", "text/css; charset=utf-8"),
    "/static/uplot-license": ("uPlot.LICENSE", "text/plain; charset=utf-8"),
}

# Numeric identifiers are not useful as chart series.
CATALOG_SKIP_KEYS = frozenset(
    {
        "episode",
        "seed",
        "episodes_run",
    }
)
# Nested maps that are visualised separately or are too large for a picker.
CATALOG_SKIP_NESTED = frozenset(
    {
        "action_counts",
        "episode_action_counts",
        "ante_histogram",
        "eval_history",
        "hint_counts",
        "best_eval",
    }
)


# --- JSONL reading ----------------------------------------------------------


def _decode_json_line(line: bytes | str) -> dict[str, Any] | None:
    try:
        text = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
        text = text.strip()
        if not text:
            return None
        value = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return dict(value) if isinstance(value, Mapping) else None


def _read_tail_lines(path: Path, limit: int, chunk_size: int = 65536) -> list[bytes]:
    """Read only the final ``limit`` complete lines of a file."""

    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        position = size
        block = b""
        while position > 0 and block.count(b"\n") <= limit:
            step = min(chunk_size, position)
            position -= step
            handle.seek(position)
            block = handle.read(step) + block
    lines = block.split(b"\n")
    if position > 0 and lines:
        # The read started in the middle of a line.
        lines = lines[1:]
    if block and not block.endswith(b"\n"):
        # A writer may be halfway through the final line.
        lines = lines[:-1]
    lines = [line for line in lines if line.strip()]
    return lines[-limit:]


def read_jsonl(
    path: str | Path,
    *,
    limit: int | None = None,
    tail: bool = False,
) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping malformed and partial lines.

    With ``tail=True`` and a ``limit``, only the end of the file is read. The
    returned objects stay in file order (oldest first).
    """

    path = Path(path)
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if limit == 0:
        return []
    if not path.is_file():
        return []
    try:
        if tail and limit is not None:
            raw_lines: Sequence[bytes | str] = _read_tail_lines(path, limit)
        else:
            with path.open("rb") as handle:
                raw_lines = handle.read().split(b"\n")
            if tail and limit is not None:
                raw_lines = raw_lines[-limit:]
    except OSError:
        return []

    rows: list[dict[str, Any]] = []
    for line in raw_lines:
        row = _decode_json_line(line)
        if row is not None:
            rows.append(row)
    return rows


def read_summary(path: str | Path) -> dict[str, Any]:
    """Read ``summary.json``; a missing or malformed file is empty."""

    path = Path(path)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, Mapping) else {}


# --- state building ---------------------------------------------------------


def _iso_utc(timestamp: float | None = None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _collect_numeric(
    value: Any,
    prefix: str,
    target: dict[str, float],
) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                continue
            _collect_numeric(item, f"{prefix}{key}.", target)
        return
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        target[prefix[:-1]] = float(value)


def metric_catalog(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Discover scalar numeric metrics in recent rows.

    Values keep their most recent observation and carry min/max/count so the
    picker can show useful context. Nested public ``extra`` values are exposed
    with a dotted key and are chartable like any top-level metric.
    """

    stats: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        numeric: dict[str, float] = {}
        for key, value in row.items():
            if not isinstance(key, str) or key in CATALOG_SKIP_KEYS:
                continue
            if isinstance(value, Mapping):
                if key in CATALOG_SKIP_NESTED:
                    continue
                _collect_numeric(value, f"{key}.", numeric)
                continue
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                numeric[key] = float(value)
        for key, value in numeric.items():
            if key in CATALOG_SKIP_KEYS:
                continue
            entry = stats.get(key)
            if entry is None:
                stats[key] = {
                    "key": key,
                    "label": key.replace("_", " ").replace(".", " · "),
                    "latest": value,
                    "min": value,
                    "max": value,
                    "count": 1,
                }
                continue
            entry["latest"] = value
            entry["min"] = min(entry["min"], value)
            entry["max"] = max(entry["max"], value)
            entry["count"] += 1
    return [stats[key] for key in sorted(stats)]


def rolling_series(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    window: int,
    *,
    episode_key: str = "episode",
) -> list[dict[str, float | int]]:
    """Trailing mean of a metric; used by tests and chart fallbacks."""

    if window < 1:
        raise ValueError("rolling window must be positive")
    values: list[float] = []
    output: list[dict[str, float | int]] = []
    for index, row in enumerate(rows):
        value = row.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            continue
        values.append(float(value))
        if len(values) > window:
            values.pop(0)
        x = row.get(episode_key)
        output.append(
            {
                "x": x
                if isinstance(x, int) and not isinstance(x, bool)
                else index,
                "y": sum(values) / len(values),
            }
        )
    return output


def _newest_mtime(run_dir: Path) -> float | None:
    newest: float | None = None
    for name in (
        METRICS_FILENAME,
        SUMMARY_FILENAME,
        EVENTS_FILENAME,
        run_db.DB_FILENAME,
        f"{run_db.DB_FILENAME}-wal",
    ):
        path = run_dir / name
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        newest = mtime if newest is None else max(newest, mtime)
    return newest


def run_status(
    summary: Mapping[str, Any],
    updated_mtime: float | None,
    *,
    now: float | None = None,
    stale_after: float = DEFAULT_STALE_AFTER,
) -> dict[str, Any]:
    """Classify a run as running, stale, or stopped."""

    moment = time.time() if now is None else now
    episodes_run = summary.get("episodes_run")
    next_episode = summary.get("next_episode")
    complete = (
        isinstance(episodes_run, int)
        and not isinstance(episodes_run, bool)
        and isinstance(next_episode, int)
        and not isinstance(next_episode, bool)
        and next_episode >= 0
        and episodes_run >= next_episode
    )
    age = (
        max(0.0, moment - updated_mtime)
        if updated_mtime is not None
        else None
    )
    if updated_mtime is None:
        state = "stale"
    elif complete:
        state = "stopped"
    elif age is not None and age <= stale_after:
        state = "running"
    else:
        state = "stale"
    return {
        "state": state,
        "complete": complete,
        "updated_at": _iso_utc(updated_mtime),
        "updated_mtime": updated_mtime,
        "age_s": age,
        "stale_after_s": float(stale_after),
    }


def run_key(seed: Any, episode: Any) -> str:
    """Stable grouping key for one episode across interleaved workers."""

    seed_part = (
        str(seed)
        if isinstance(seed, int) and not isinstance(seed, bool)
        else "-"
    )
    episode_part = (
        str(episode)
        if isinstance(episode, int) and not isinstance(episode, bool)
        else "-"
    )
    return f"{seed_part}:{episode_part}"


def _event_ts(event: Mapping[str, Any]) -> float | None:
    value = event.get("ts")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def build_runs(
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Group interleaved decision/episode events by seed and episode.

    Parallel episode workers write into one stream, so a single "latest
    decision" jumps between seeds. Each returned run keeps the most recent
    public decision fields plus the terminal result when it exists.
    """

    runs: dict[str, dict[str, Any]] = {}
    for event in events:
        if not isinstance(event, Mapping):
            continue
        kind = event.get("event")
        if kind not in ("decision", "episode"):
            continue
        seed = event.get("seed")
        episode = event.get("episode")
        key = run_key(seed, episode)
        run = runs.get(key)
        if run is None:
            run = runs[key] = {
                "key": key,
                "seed": seed if isinstance(seed, int) and not isinstance(seed, bool) else None,
                "episode": (
                    episode
                    if isinstance(episode, int) and not isinstance(episode, bool)
                    else None
                ),
                "fixture": False,
                "status": "live",
                "stage": None,
                "ante": None,
                "blind": None,
                "next_blind": None,
                "decisions": 0,
                "last_action": None,
                "money": None,
                "epsilon": None,
                "updated_at": None,
                "win": None,
                "final_ante": None,
                "end_reason": None,
                "steps": None,
            }
        timestamp = _event_ts(event)
        if timestamp is not None:
            run["updated_at"] = timestamp
        if kind == "decision":
            run["decisions"] += 1
            for field in ("stage", "blind", "next_blind"):
                value = event.get(field)
                if isinstance(value, str):
                    run[field] = value
            ante = event.get("ante")
            if isinstance(ante, int) and not isinstance(ante, bool):
                run["ante"] = ante
            money = event.get("money")
            if isinstance(money, (int, float)) and not isinstance(money, bool):
                run["money"] = float(money)
            epsilon = event.get("epsilon")
            if isinstance(epsilon, (int, float)) and not isinstance(epsilon, bool):
                run["epsilon"] = float(epsilon)
            action = event.get("chosen_key")
            if isinstance(action, str):
                run["last_action"] = action
            continue
        run["status"] = "done"
        win = event.get("win")
        if isinstance(win, bool):
            run["win"] = win
        final_ante = event.get("final_ante")
        if isinstance(final_ante, int) and not isinstance(final_ante, bool):
            run["final_ante"] = final_ante
        steps = event.get("steps")
        if isinstance(steps, int) and not isinstance(steps, bool):
            run["steps"] = steps
        end_reason = event.get("end_reason")
        if isinstance(end_reason, str):
            run["end_reason"] = end_reason
        fixture = event.get("fixture")
        if isinstance(fixture, bool):
            run["fixture"] = fixture
    return sorted(
        runs.values(),
        key=lambda item: (
            item["status"] != "live",
            -(item["updated_at"] or 0.0),
        ),
    )


def blind_results(
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Deduplicate ``micro_context.last_blind`` feedback per blind.

    Macro decisions never carry a live blind score, so the last-blind summary
    is the only public blind outcome in the event stream. Repeats of the same
    blind collapse to one row.
    """

    results: dict[str, dict[str, Any]] = {}
    for event in events:
        if not isinstance(event, Mapping) or event.get("event") != "decision":
            continue
        micro = event.get("micro_context")
        if not isinstance(micro, Mapping):
            continue
        last = micro.get("last_blind")
        if not isinstance(last, Mapping):
            continue
        cleared = last.get("cleared")
        if not isinstance(cleared, bool):
            continue
        ante = last.get("ante")
        blind = last.get("blind")
        key = f"{run_key(event.get('seed'), event.get('episode'))}:{ante}:{blind}"
        if key in results:
            continue
        row: dict[str, Any] = {
            "seed": event.get("seed")
            if isinstance(event.get("seed"), int)
            and not isinstance(event.get("seed"), bool)
            else None,
            "episode": event.get("episode")
            if isinstance(event.get("episode"), int)
            and not isinstance(event.get("episode"), bool)
            else None,
            "ante": ante if isinstance(ante, int) and not isinstance(ante, bool) else None,
            "blind": blind if isinstance(blind, str) else None,
            "cleared": cleared,
            "ts": _event_ts(event),
        }
        for field in ("p_clear", "expected_cash", "margin"):
            value = last.get(field)
            row[field] = (
                float(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else None
            )
        results[key] = row
    return sorted(results.values(), key=lambda item: item.get("ts") or 0.0)


def build_state(
    run_dir: str | Path,
    *,
    metrics_limit: int = DEFAULT_METRICS_LIMIT,
    events_limit: int = DEFAULT_EVENTS_LIMIT,
    stale_after: float = DEFAULT_STALE_AFTER,
    now: float | None = None,
) -> dict[str, Any]:
    """Build one bounded JSON state payload for ``/api/state``."""

    run_dir = Path(run_dir)
    summary = read_summary(run_dir / SUMMARY_FILENAME)
    metrics = read_jsonl(
        run_dir / METRICS_FILENAME, limit=metrics_limit, tail=True
    )
    events = read_jsonl(
        run_dir / EVENTS_FILENAME, limit=events_limit, tail=True
    )
    updated = _newest_mtime(run_dir)
    status = run_status(summary, updated, now=now, stale_after=stale_after)
    run_id = None
    if events:
        candidate = events[-1].get("run_id")
        if isinstance(candidate, str) and candidate:
            run_id = candidate
    if run_id is None:
        config = summary.get("config")
        if isinstance(config, Mapping):
            candidate = config.get("output_dir")
            if isinstance(candidate, str) and candidate:
                run_id = Path(candidate).name
    if run_id is None:
        run_id = run_dir.name
    return {
        "schema": "jimbo.dashboard.state",
        "version": 1,
        "generated_at": _iso_utc(now if now is not None else time.time()),
        "run_dir": str(run_dir),
        "run_id": run_id,
        "summary": summary,
        "metrics": metrics,
        "events": events,
        "runs": build_runs(events),
        "blind_results": blind_results(events),
        "metric_catalog": metric_catalog(metrics),
        "status": status,
        "counts": {
            "metrics_returned": len(metrics),
            "events_returned": len(events),
            "metrics_limit": metrics_limit,
            "events_limit": events_limit,
        },
    }


# --- HTTP server ------------------------------------------------------------


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    run_dir: Path
    db_path: Path | None
    refresh_seconds: float
    stale_after: float
    metrics_limit: int
    events_limit: int


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "JimboDashboard/1.0"

    def log_message(self, _format: str, *_args: Any) -> None:  # noqa: D401
        """Keep the console quiet during normal polling."""

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        try:
            body = json.dumps(
                _json_safe(payload),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except Exception as error:  # noqa: BLE001 - never break the server
            body = json.dumps(
                {"error": str(error), "run_dir": str(self.server.run_dir)}
            ).encode("utf-8")
            status = 500
        self._send(status, body, "application/json; charset=utf-8")

    def do_HEAD(self) -> None:  # noqa: N802 - http.server API
        self._handle_get()

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        self._handle_get()

    def _handle_get(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = render_index(self.server.refresh_seconds).encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")
            return
        if parsed.path in STATIC_ROUTES:
            filename, content_type = STATIC_ROUTES[parsed.path]
            try:
                body = (STATIC_DIR / filename).read_bytes()
            except OSError:
                self._send(
                    404, b"not found\n", "text/plain; charset=utf-8"
                )
                return
            self._send(200, body, content_type)
            return
        if parsed.path == "/api/bootstrap":
            query = parse_qs(parsed.query)
            self._send_json(
                build_bootstrap(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    episodes_limit=_query_limit(
                        query, "episodes_limit", 100, 1000
                    ),
                    event_limit=_query_limit(query, "event_limit", 100, 1000),
                    stale_after=self.server.stale_after,
                )
            )
            return
        if parsed.path == "/api/update":
            query = parse_qs(parsed.query)
            self._send_json(
                build_update(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    after_episode=_query_int(query, "after_episode", -1) or -1,
                    after_decision=_query_int(query, "after_decision", 0) or 0,
                    after_event=_query_int(query, "after_event", 0) or 0,
                    event_limit=_query_limit(query, "event_limit", 200, 1000),
                    stale_after=self.server.stale_after,
                )
            )
            return
        if parsed.path == "/api/episodes":
            query = parse_qs(parsed.query)
            self._send_json(
                build_episodes(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    offset=_query_int(query, "offset", 0) or 0,
                    limit=_query_limit(query, "limit", 100, 1000),
                    win=_query_flag(query, "win"),
                    fixture=_query_flag(query, "fixture"),
                )
            )
            return
        if parsed.path == "/api/series":
            query = parse_qs(parsed.query)
            key = (query.get("key") or [""])[0]
            if not key:
                self._send_json({"error": "missing key"}, status=400)
                return
            self._send_json(
                build_series(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    key=key,
                    rolling=_query_int(query, "rolling", 1) or 1,
                    start=_query_int(query, "from"),
                    end=_query_int(query, "to"),
                    points=_query_limit(query, "points", 2000, 5000),
                )
            )
            return
        if parsed.path == "/api/items/summary":
            self._send_json(
                build_item_summary(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                )
            )
            return
        if parsed.path == "/api/items":
            query = parse_qs(parsed.query)
            kind = (query.get("kind") or [""])[0] or None
            if kind in ("all", ""):
                kind = None
            sort = (query.get("sort") or ["bought"])[0]
            if sort not in (
                "bought",
                "offered",
                "buy_rate",
                "win_rate_bought",
                "win_rate_owned",
                "win_lift",
                "sold",
                "name",
            ):
                sort = "bought"
            self._send_json(
                build_items(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    kind=kind,
                    min_offered=_query_int(query, "min_offered", 0) or 0,
                    sort=sort,
                    limit=_query_limit(query, "limit", 300, 1000),
                )
            )
            return
        if parsed.path == "/api/items/detail":
            query = parse_qs(parsed.query)
            kind = (query.get("kind") or [""])[0]
            key = (query.get("key") or [""])[0]
            if not kind or not key:
                self._send_json({"error": "missing kind or key"}, status=400)
                return
            self._send_json(
                build_item_detail(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    kind=kind,
                    key=key,
                    limit=_query_limit(query, "limit", 300, 1000),
                )
            )
            return
        if parsed.path == "/api/run":
            query = parse_qs(parsed.query)
            episode = _query_int(query, "episode")
            if episode is None:
                self._send_json({"error": "missing episode"}, status=400)
                return
            self._send_json(
                build_run_detail(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    episode=episode,
                )
            )
            return
        if parsed.path == "/api/shop":
            query = parse_qs(parsed.query)
            self._send_json(
                build_shop(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    window_episodes=_query_int(query, "window", 500) or 0,
                )
            )
            return
        if parsed.path == "/api/blinds":
            self._send_json(
                build_blind_stats(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                )
            )
            return
        if parsed.path == "/api/throughput":
            query = parse_qs(parsed.query)
            self._send_json(
                build_throughput(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    window=_query_int(query, "window", 20) or 20,
                    points=_query_limit(query, "points", 500, 5000),
                )
            )
            return
        if parsed.path == "/api/synergy":
            query = parse_qs(parsed.query)
            source_kind = (query.get("source_kind") or [""])[0]
            source_key = (query.get("source_key") or [""])[0]
            if not source_kind or not source_key:
                self._send_json(
                    {"error": "missing source_kind or source_key"}, status=400
                )
                return
            target_kind = (query.get("target_kind") or [""])[0] or None
            if target_kind in ("all", "any"):
                target_kind = None
            sort = (query.get("sort") or ["episode_lift"])[0]
            if sort not in (
                "episode_lift",
                "offer_lift",
                "episodes_after",
                "picks_after",
                "offers_after",
                "bought_after",
            ):
                sort = "episode_lift"
            self._send_json(
                build_synergy(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    source_kind=source_kind,
                    source_key=source_key,
                    target_kind=target_kind,
                    min_targets=_query_int(query, "min_targets", 2) or 0,
                    sort=sort,
                    limit=_query_limit(query, "limit", 300, 1000),
                )
            )
            return
        if parsed.path == "/api/decisions":
            query = parse_qs(parsed.query)
            episode = _query_int(query, "episode")
            if episode is None:
                self._send_json({"error": "missing episode"}, status=400)
                return
            self._send_json(
                build_decisions(
                    self.server.run_dir,
                    db_path=self.server.db_path,
                    episode=episode,
                    limit=_query_limit(query, "limit", 100, 500),
                )
            )
            return
        if parsed.path == "/api/state":
            query = parse_qs(parsed.query)
            metrics_limit = _query_limit(
                query, "metrics_limit", self.server.metrics_limit, 5000
            )
            events_limit = _query_limit(
                query, "events_limit", self.server.events_limit, 6000
            )
            try:
                state = build_state(
                    self.server.run_dir,
                    metrics_limit=metrics_limit,
                    events_limit=events_limit,
                    stale_after=self.server.stale_after,
                )
                body = json.dumps(
                    _json_safe(state),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            except Exception as error:  # noqa: BLE001 - return a JSON error
                body = json.dumps(
                    {
                        "error": str(error),
                        "run_dir": str(self.server.run_dir),
                    }
                ).encode("utf-8")
                self._send(500, body, "application/json; charset=utf-8")
                return
            self._send(200, body, "application/json; charset=utf-8")
            return
        self._send(404, b"not found\n", "text/plain; charset=utf-8")


def _query_int(
    query: Mapping[str, Sequence[str]],
    key: str,
    default: int | None = None,
) -> int | None:
    values = query.get(key)
    if not values:
        return default
    try:
        return int(values[0])
    except (TypeError, ValueError):
        return default


def _query_flag(
    query: Mapping[str, Sequence[str]],
    key: str,
) -> bool | None:
    values = query.get(key)
    if not values:
        return None
    text = values[0].lower()
    if text in ("1", "true", "yes", "win"):
        return True
    if text in ("0", "false", "no", "loss"):
        return False
    return None


def _run_identity(
    summary: Mapping[str, Any],
    start: Mapping[str, Any],
    run_dir: Path,
) -> str | None:
    for candidate in (
        start.get("run_id"),
        summary.get("run_id"),
    ):
        if isinstance(candidate, str) and candidate:
            return candidate
    outputs = start.get("outputs")
    if isinstance(outputs, Mapping):
        output_dir = outputs.get("output_dir")
        if isinstance(output_dir, str) and output_dir:
            return Path(output_dir).name
    return run_dir.name or None


def _empty_state(run_dir: Path, summary: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": "jimbo.dashboard.bootstrap",
        "version": 1,
        "generated_at": _iso_utc(),
        "run_dir": str(run_dir),
        "run_id": run_dir.name or None,
        "status": run_status(summary, _newest_mtime(run_dir)),
        "summary": summary,
        "counts": {
            "episodes": 0,
            "wins": 0,
            "mean_final_ante": None,
            "decisions": 0,
            "last_episode": -1,
            "trained_episodes": 0,
        },
        "episodes": {
            "episodes": [],
            "total": 0,
            "offset": 0,
            "limit": 100,
        },
        "runs": [],
        "blind_summary": [],
        "metric_catalog": [],
        "decisions": [],
        "events": [],
        "max_ids": {"episode": -1, "decision": 0, "event": 0},
        "run_start": {},
    }


def build_bootstrap(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    episodes_limit: int = 100,
    event_limit: int = 100,
    stale_after: float = DEFAULT_STALE_AFTER,
) -> dict[str, Any]:
    """One bounded payload for the first dashboard load."""

    run_dir = Path(run_dir)
    summary = read_summary(run_dir / SUMMARY_FILENAME)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return _empty_state(run_dir, summary)
    conn = run_db.connect_readonly(target)
    try:
        state = _empty_state(run_dir, summary)
        counts_value = run_db.counts(conn)
        page = run_db.episodes_page(
            conn, offset=0, limit=max(1, int(episodes_limit))
        )
        start = run_db.run_start(conn)
        state.update(
            {
                "run_id": _run_identity(summary, start, run_dir),
                "status": run_status(
                    summary, _newest_mtime(run_dir), stale_after=stale_after
                ),
                "counts": counts_value,
                "episodes": page,
                "runs": run_db.runs(conn),
                "blind_summary": run_db.blind_summary(conn),
                "metric_catalog": run_db.catalog(conn),
                "decisions": run_db.recent_decisions(conn, limit=event_limit),
                "events": run_db.recent_events(conn, limit=event_limit),
                "max_ids": run_db.max_ids(conn),
                "run_start": start,
            }
        )
        return state
    finally:
        conn.close()


def build_update(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    after_episode: int = -1,
    after_decision: int = 0,
    after_event: int = 0,
    episode_limit: int = 500,
    event_limit: int = 200,
    stale_after: float = DEFAULT_STALE_AFTER,
) -> dict[str, Any]:
    """Incremental rows written since the client's last ids."""

    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {
            "schema": "jimbo.dashboard.update",
            "version": 1,
            "episodes": [],
            "decisions": [],
            "events": [],
            "catalog": None,
            "truncated": False,
        }
    conn = run_db.connect_readonly(target)
    try:
        rows = conn.execute(
            "SELECT json FROM episodes WHERE episode > ? ORDER BY episode LIMIT ?",
            (int(after_episode), max(1, int(episode_limit))),
        ).fetchall()
        episodes = []
        for row in rows:
            try:
                episodes.append(json.loads(row["json"]))
            except (TypeError, json.JSONDecodeError):
                continue
        summary = read_summary(run_dir / SUMMARY_FILENAME)
        decisions = run_db.recent_decisions(
            conn, after_id=max(0, int(after_decision)), limit=event_limit
        )
        events = run_db.recent_events(
            conn, after_id=max(0, int(after_event)), limit=event_limit
        )
        next_episode = (
            episodes[-1]["episode"] if episodes else int(after_episode)
        )
        next_decision = max(
            [after_decision, *(item.get("_id", 0) for item in decisions)]
        )
        next_event = max(
            [after_event, *(item.get("_id", 0) for item in events)]
        )
        return {
            "schema": "jimbo.dashboard.update",
            "version": 1,
            "generated_at": _iso_utc(),
            "status": run_status(
                summary, _newest_mtime(run_dir), stale_after=stale_after
            ),
            "counts": run_db.counts(conn),
            "episodes": episodes,
            "decisions": decisions,
            "events": events,
            "catalog": run_db.catalog(conn) if episodes else None,
            "runs": run_db.runs(conn),
            "blind_summary": run_db.blind_summary(conn),
            "max_ids": {
                "episode": next_episode,
                "decision": int(next_decision),
                "event": int(next_event),
            },
            "latest_ids": run_db.max_ids(conn),
            "truncated": len(episodes) >= int(episode_limit),
        }
    finally:
        conn.close()


def build_episodes(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    offset: int = 0,
    limit: int = 100,
    win: bool | None = None,
    fixture: bool | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {"episodes": [], "total": 0, "offset": offset, "limit": limit}
    conn = run_db.connect_readonly(target)
    try:
        return run_db.episodes_page(
            conn,
            offset=max(0, int(offset)),
            limit=max(1, min(1000, int(limit))),
            win=win,
            fixture=fixture,
        )
    finally:
        conn.close()


def build_series(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    key: str,
    rolling: int = 1,
    start: int | None = None,
    end: int | None = None,
    points: int = 2000,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {"key": key, "rolling": rolling, "points": [], "total": 0, "bucket": 1}
    conn = run_db.connect_readonly(target)
    try:
        return run_db.series(
            conn,
            key,
            rolling=max(1, min(10_000, int(rolling))),
            start=start,
            end=end,
            points=max(1, min(5000, int(points))),
        )
    finally:
        conn.close()


def build_decisions(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    episode: int,
    limit: int = 100,
) -> list[dict[str, Any]]:
    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return []
    conn = run_db.connect_readonly(target)
    try:
        return run_db.recent_decisions(
            conn, limit=max(1, min(500, int(limit))), episode=int(episode)
        )
    finally:
        conn.close()


def build_item_summary(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {
            "offers": 0,
            "bought": 0,
            "conversion": None,
            "spend": 0.0,
            "sold": 0,
            "recovered": 0.0,
            "used": 0,
            "picked": 0,
            "baseline_win_rate": None,
            "baseline_mean_ante": None,
        }
    conn = run_db.connect_readonly(target)
    try:
        return run_db.item_summary(conn)
    finally:
        conn.close()


def build_items(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    kind: str | None = None,
    min_offered: int = 0,
    sort: str = "bought",
    limit: int = 300,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {"items": [], "kind": kind, "sort": sort}
    conn = run_db.connect_readonly(target)
    try:
        return {
            "items": run_db.item_rows(
                conn,
                kind=kind,
                min_offered=max(0, int(min_offered)),
                sort=sort,
                limit=max(1, min(1000, int(limit))),
            ),
            "kind": kind,
            "sort": sort,
        }
    finally:
        conn.close()


def build_item_detail(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    kind: str,
    key: str,
    limit: int = 300,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {"kind": kind, "key": key, "name": key, "events": [], "episodes": []}
    conn = run_db.connect_readonly(target)
    try:
        return run_db.item_detail(
            conn, kind=kind, key=key, limit=max(1, min(1000, int(limit)))
        )
    finally:
        conn.close()


def build_synergy(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    source_kind: str,
    source_key: str,
    target_kind: str | None = None,
    min_targets: int = 2,
    sort: str = "episode_lift",
    limit: int = 300,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {
            "source": {"kind": source_kind, "key": source_key, "name": source_key},
            "targets": [],
            "total_episodes": 0,
            "sightings_available": False,
        }
    conn = run_db.connect_readonly(target)
    try:
        return run_db.synergy(
            conn,
            source_kind=source_kind,
            source_key=source_key,
            target_kind=target_kind,
            min_targets=max(0, int(min_targets)),
            sort=sort,
            limit=max(1, min(1000, int(limit))),
        )
    finally:
        conn.close()


def build_blind_stats(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {"attempts": 0, "clears": 0, "deaths": 0, "grid": []}
    conn = run_db.connect_readonly(target)
    try:
        return run_db.blind_stats(conn)
    finally:
        conn.close()


def _sigmoid(value: float) -> float:
    if value >= 0:
        exp = math.exp(-value)
        return 1.0 / (1.0 + exp)
    exp = math.exp(value)
    return exp / (1.0 + exp)


def _shop_window_start(conn: Any, window_episodes: int) -> int:
    max_episode = conn.execute("SELECT MAX(episode) FROM episodes").fetchone()[0]
    if max_episode is None:
        return 0
    if window_episodes <= 0:
        return 0
    return max(0, int(max_episode) - int(window_episodes) + 1)


def _shop_q_stats(
    legal: Sequence[Any],
    probs: Sequence[float],
    chosen: Any,
    greedy: Any,
    *,
    prefix: str,
) -> dict[str, Any] | None:
    sell = [
        index
        for index, key in enumerate(legal)
        if isinstance(key, str) and key.startswith(prefix)
    ]
    non_sell = [
        index
        for index, key in enumerate(legal)
        if not (isinstance(key, str) and key.startswith(prefix))
    ]
    if not sell or not non_sell:
        return None
    best_non_sell = max(probs[index] for index in non_sell)
    best_sell = max(probs[index] for index in sell)
    chosen_sale = isinstance(chosen, int) and chosen in sell
    greedy_sale = isinstance(greedy, int) and greedy in sell
    chosen_margin = (
        probs[chosen] - best_non_sell if chosen_sale else None
    )
    return {
        "candidates": len(sell),
        "best_sell": best_sell,
        "best_non_sell": best_non_sell,
        "best_margin": best_sell - best_non_sell,
        "selected_sale": chosen_sale,
        "greedy_sale": greedy_sale,
        "chosen_margin": chosen_margin,
    }


_SHOP_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def build_shop(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    window_episodes: int = 500,
) -> dict[str, Any]:
    """Shop/pack purchase, sale, churn, occupancy, and Q-margin diagnostics."""

    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {"available": False, "notes": ["no telemetry database"]}
    conn = run_db.connect_readonly(target)
    try:
        max_decision = int(
            conn.execute("SELECT COALESCE(MAX(id), 0) FROM decisions").fetchone()[0]
        )
        cache_key = (str(target), max_decision, int(window_episodes))
        cached = _SHOP_CACHE.get(cache_key)
        if cached is not None:
            return cached
        start_episode = _shop_window_start(conn, window_episodes)
        items_by_decision: dict[int, list[Any]] = defaultdict(list)
        for row in conn.execute(
            """
            SELECT decision_id, action, kind, slot, key, name, price
            FROM item_events WHERE episode >= ?
            """,
            (start_episode,),
        ):
            items_by_decision[int(row["decision_id"])].append(row)

        item_stats: dict[tuple[str, str], dict[str, Any]] = {}
        lifecycle: list[dict[str, Any]] = []
        bin_names = ("<-2", "-2..0", "0..1", "1..2", ">=2")
        q_bins = {
            "joker": {name: {"greedy": 0, "explore": 0} for name in bin_names},
            "consumable": {
                name: {"greedy": 0, "explore": 0} for name in bin_names
            },
        }
        occupancy: dict[str, dict[tuple[str, int], dict[str, Any]]] = {
            "joker": {},
            "consumable": {},
        }
        visits: list[dict[str, Any]] = []
        instances_by_episode: dict[int, list[dict[str, Any]]] = defaultdict(list)
        current_episode: int | None = None
        current_visit: dict[str, Any] | None = None
        shop_counter = 0
        visit_counter = 0

        def item_entry(kind: str, key: str, name: str) -> dict[str, Any]:
            identity = (kind, key or name)
            entry = item_stats.get(identity)
            if entry is None:
                entry = item_stats[identity] = {
                    "kind": kind,
                    "key": key,
                    "name": name or key,
                    "bought": 0,
                    "sold": 0,
                    "used": 0,
                    "picked": 0,
                    "same_shop_sales": 0,
                    "matched_sales": 0,
                    "unmatched_sales": 0,
                    "known_net": 0.0,
                    "known_net_count": 0,
                    "hold": [],
                }
            return entry

        def close_visit() -> None:
            nonlocal current_visit
            if current_visit is None:
                return
            visits.append(current_visit)
            current_visit = None

        def match_instance(
            episode: int,
            kind: str,
            key: str,
            slot: int | None,
        ) -> tuple[dict[str, Any] | None, bool]:
            candidates = [
                instance
                for instance in instances_by_episode[episode]
                if not instance["sold"]
                and instance["kind"] == kind
                and instance["key"] == key
            ]
            if slot is not None:
                same_slot = [
                    instance for instance in candidates if instance["slot"] == slot
                ]
                if len(same_slot) == 1:
                    return same_slot[0], True
                if len(same_slot) > 1:
                    return min(same_slot, key=lambda item: item["decision_id"]), False
            if not candidates:
                return None, False
            if len(candidates) == 1:
                return candidates[0], True
            return min(candidates, key=lambda item: item["decision_id"]), False

        decisions = conn.execute(
            """
            SELECT id, episode, stage, chosen, json FROM decisions
            WHERE episode >= ? ORDER BY episode, id
            """,
            (start_episode,),
        )
        for decision in decisions:
            decision_id = int(decision["id"])
            episode = int(decision["episode"])
            stage = decision["stage"] or "unknown"
            chosen_key = decision["chosen"] or ""
            if episode != current_episode:
                close_visit()
                current_episode = episode
            if stage not in ("shop", "pack_open"):
                close_visit()
                continue
            try:
                observation = json.loads(decision["json"])
            except (TypeError, json.JSONDecodeError):
                continue
            owned_jokers = observation.get("owned_jokers") or []
            owned_consumables = observation.get("owned_consumables") or []
            if current_visit is None:
                visit_counter += 1
                current_visit = {
                    "id": visit_counter,
                    "episode": episode,
                    "first_count": len(owned_jokers),
                    "last_count": len(owned_jokers),
                    "buys": 0,
                    "sells": 0,
                    "buy_then_sell": False,
                    "sell_then_buy": False,
                    "saw_buy": False,
                    "saw_sell": False,
                }
            shop_counter += 1
            current_visit["last_count"] = len(owned_jokers)
            legal = observation.get("legal_actions") or []
            chosen = observation.get("chosen")
            greedy = observation.get("greedy_index")
            q_values = (
                observation.get("q_values_effective")
                or observation.get("q_values")
            )
            probs: list[float] | None = None
            if (
                observation.get("q_head") == "win"
                and isinstance(q_values, Sequence)
                and not isinstance(q_values, (str, bytes))
            ):
                try:
                    probs = [_sigmoid(float(value)) for value in q_values]
                except (TypeError, ValueError):
                    probs = None
            if probs is not None and len(probs) == len(legal):
                for kind, count, prefix, owned in (
                    ("joker", len(owned_jokers), "sell_joker", owned_jokers),
                    (
                        "consumable",
                        len(owned_consumables),
                        "sell_consumable",
                        owned_consumables,
                    ),
                ):
                    stats = _shop_q_stats(
                        legal, probs, chosen, greedy, prefix=prefix
                    )
                    if stats is None:
                        continue
                    bucket = (stage, count)
                    entry = occupancy[kind].setdefault(
                        bucket,
                        {
                            "stage": stage,
                            "count": count,
                            "decisions": 0,
                            "selected": 0,
                            "greedy": 0,
                            "explore": 0,
                            "candidates": 0,
                            "chosen_margins": [],
                            "best_margins": [],
                        },
                    )
                    entry["decisions"] += 1
                    entry["candidates"] += stats["candidates"]
                    if stats["selected_sale"]:
                        entry["selected"] += 1
                        if stats["chosen_margin"] is not None:
                            entry["chosen_margins"].append(
                                stats["chosen_margin"]
                            )
                            margin = stats["chosen_margin"]
                            if margin < -0.02:
                                bin_name = "<-2"
                            elif margin < 0.0:
                                bin_name = "-2..0"
                            elif margin < 0.01:
                                bin_name = "0..1"
                            elif margin < 0.02:
                                bin_name = "1..2"
                            else:
                                bin_name = ">=2"
                            if observation.get("exploration"):
                                q_bins[kind][bin_name]["explore"] += 1
                            else:
                                q_bins[kind][bin_name]["greedy"] += 1
                    if stats["greedy_sale"]:
                        entry["greedy"] += 1
                    if stats["selected_sale"] and observation.get("exploration"):
                        entry["explore"] += 1
                    entry["best_margins"].append(stats["best_margin"])

            for event in items_by_decision.get(decision_id, []):
                action = event["action"]
                kind = event["kind"] or "unknown"
                key = event["key"] or ""
                name = event["name"] or key
                slot = event["slot"]
                price = event["price"]
                entry = item_entry(kind, key, name)
                if action in ("buy", "pick"):
                    if action == "buy":
                        entry["bought"] += 1
                        if current_visit is not None:
                            current_visit["buys"] += 1
                            current_visit["saw_buy"] = True
                            if current_visit["saw_sell"]:
                                current_visit["sell_then_buy"] = True
                    else:
                        entry["picked"] += 1
                    if kind in ("joker", "consumable"):
                        instances_by_episode[episode].append(
                            {
                                "kind": kind,
                                "key": key,
                                "name": name,
                                "slot": slot,
                                "price": price,
                                "decision_id": decision_id,
                                "visit_id": current_visit["id"] if current_visit else None,
                                "counter": shop_counter,
                                "sold": False,
                                "source": (observation.get("chosen_item") or {}).get(
                                    "source", action
                                ),
                            }
                        )
                elif action == "use":
                    entry["used"] += 1
                    instance, _ = match_instance(episode, kind, key, slot)
                    if instance is not None:
                        instance["sold"] = True
                elif action == "sell":
                    entry["sold"] += 1
                    if current_visit is not None:
                        current_visit["sells"] += 1
                        current_visit["saw_sell"] = True
                        if current_visit["saw_buy"]:
                            current_visit["buy_then_sell"] = True
                    instance, unambiguous = match_instance(
                        episode, kind, key, slot
                    )
                    if instance is None:
                        entry["unmatched_sales"] += 1
                    else:
                        instance["sold"] = True
                        entry["matched_sales"] += 1
                        same_shop = (
                            current_visit is not None
                            and instance["visit_id"] == current_visit["id"]
                        )
                        if same_shop:
                            entry["same_shop_sales"] += 1
                        hold = shop_counter - instance["counter"]
                        entry["hold"].append(hold)
                        net = None
                        if price is not None and instance["price"] is not None:
                            net = float(price) - float(instance["price"])
                            entry["known_net"] += net
                            entry["known_net_count"] += 1
                        lifecycle.append(
                            {
                                "episode": episode,
                                "kind": kind,
                                "key": key,
                                "name": name,
                                "slot": slot,
                                "source": instance["source"],
                                "bought_decision": instance["decision_id"],
                                "sold_decision": decision_id,
                                "held": hold,
                                "same_shop": same_shop,
                                "ambiguous": not unambiguous,
                                "buy_price": instance["price"],
                                "sell_price": price,
                                "net": net,
                            }
                        )
            if chosen_key == "leave_shop":
                close_visit()
        close_visit()

        items = []
        for entry in item_stats.values():
            hold = entry.pop("hold")
            items.append(
                {
                    **entry,
                    "hold_median": statistics.median(hold) if hold else None,
                    "hold_p90": (
                        sorted(hold)[max(0, math.ceil(0.9 * len(hold)) - 1)]
                        if hold
                        else None
                    ),
                }
            )
        items.sort(key=lambda item: (-item["sold"], -item["bought"], item["name"]))

        occupancy_rows: dict[str, list[dict[str, Any]]] = {}
        for kind, buckets in occupancy.items():
            rows = []
            for entry in buckets.values():
                chosen = entry.pop("chosen_margins")
                best = entry.pop("best_margins")
                rows.append(
                    {
                        **entry,
                        "selected_rate": (
                            entry["selected"] / entry["decisions"]
                            if entry["decisions"]
                            else None
                        ),
                        "greedy_rate": (
                            entry["greedy"] / entry["decisions"]
                            if entry["decisions"]
                            else None
                        ),
                        "chosen_margin_mean": (
                            statistics.fmean(chosen) if chosen else None
                        ),
                        "chosen_margin_median": (
                            statistics.median(chosen) if chosen else None
                        ),
                        "chosen_margin_p90": (
                            sorted(chosen)[
                                max(0, math.ceil(0.9 * len(chosen)) - 1)
                            ]
                            if chosen
                            else None
                        ),
                        "best_margin_mean": statistics.fmean(best) if best else None,
                    }
                )
            rows.sort(key=lambda item: (item["stage"], item["count"]))
            occupancy_rows[kind] = rows

        visit_rows = []
        for visit in visits:
            visit_rows.append(
                {
                    "episode": visit["episode"],
                    "first_count": visit["first_count"],
                    "last_count": visit["last_count"],
                    "buys": visit["buys"],
                    "sells": visit["sells"],
                    "buy_then_sell": visit["buy_then_sell"],
                    "sell_then_buy": visit["sell_then_buy"],
                }
            )
        visits_below_full = sum(
            1 for visit in visit_rows if visit["last_count"] < 5
        )
        result = {
            "available": True,
            "window": window_episodes,
            "start_episode": start_episode,
            "blind_telemetry": False,
            "items": items,
            "occupancy": occupancy_rows,
            "q_bins": {
                kind: [
                    {"bin": name, **counts} for name, counts in bins.items()
                ]
                for kind, bins in q_bins.items()
            },
            "lifecycle": lifecycle[-300:],
            "visits": visit_rows,
            "totals": {
                "visits": len(visits),
                "visits_below_five": visits_below_full,
                "buy_only": sum(
                    1
                    for visit in visit_rows
                    if visit["buys"] and not visit["sells"]
                ),
                "sell_only": sum(
                    1
                    for visit in visit_rows
                    if visit["sells"] and not visit["buys"]
                ),
                "both": sum(
                    1
                    for visit in visit_rows
                    if visit["buys"] and visit["sells"]
                ),
                "buy_then_sell": sum(
                    1 for visit in visit_rows if visit["buy_then_sell"]
                ),
                "sell_then_buy": sum(
                    1 for visit in visit_rows if visit["sell_then_buy"]
                ),
            },
            "notes": [
                "Shop/pack decisions only; blind-stage decisions are not "
                "recorded in this telemetry version.",
                "Capacity is not stored; inventory buckets use owned Joker "
                "count.",
                "Pack-acquired items have unknown purchase cost.",
                "Q margins are only available for win-head decisions.",
            ],
        }
        if len(_SHOP_CACHE) > 6:
            _SHOP_CACHE.clear()
        _SHOP_CACHE[cache_key] = result
        return result
    finally:
        conn.close()


_RUN_DETAIL_CACHE: dict[
    tuple[str, int, int, int, int, tuple[Any, ...]], dict[str, Any]
] = {}
_RUN_DETAIL_CACHE_LIMIT = 6


def _detail_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _detail_int(value: Any) -> int | None:
    number = _detail_number(value)
    return int(number) if number is not None else None


def _detail_action_kind(key: Any) -> str:
    if not isinstance(key, str) or not key:
        return "unknown"
    return key.split(":", 1)[0]


def _detail_blind_key(ante: Any, blind: Any) -> tuple[int, str] | None:
    value = _detail_int(ante)
    if value is None or not isinstance(blind, str) or not blind:
        return None
    return value, blind


def _detail_public_jokers(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray)
    ):
        return []
    output = []
    for entry in value:
        if not isinstance(entry, Mapping):
            continue
        hidden = bool(entry.get("hidden"))
        output.append(
            {
                "slot": _detail_int(entry.get("slot")),
                "key": "hidden" if hidden else entry.get("key"),
                "name": "hidden" if hidden else entry.get("name"),
                "hidden": hidden,
                "rarity": None if hidden else entry.get("rarity"),
                "negative": bool(entry.get("negative")),
                "price": _detail_number(entry.get("price")),
            }
        )
    return output


def _detail_public_consumables(value: Any) -> list[dict[str, Any]]:
    return _detail_public_jokers(value)


def _detail_deck(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    output: dict[str, Any] = {
        "total": _detail_int(value.get("total")) or 0,
        "by_rank": {},
        "by_suit": {},
        "by_enhancement": {},
        "by_edition": {},
        "by_seal": {},
    }
    for key in (
        "by_rank",
        "by_suit",
        "by_enhancement",
        "by_edition",
        "by_seal",
    ):
        counts = value.get(key)
        if not isinstance(counts, Mapping):
            continue
        output[key] = {
            str(name): int(count)
            for name, count in counts.items()
            if isinstance(name, str)
            and isinstance(count, int)
            and not isinstance(count, bool)
            and count > 0
        }
    return output


def _detail_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    extra = summary.get("extra")
    extra = extra if isinstance(extra, Mapping) else {}
    return {
        "seed": _detail_int(summary.get("seed")),
        "win": summary.get("win"),
        "final_ante": _detail_int(summary.get("final_ante")),
        "end_reason": summary.get("end_reason"),
        "steps": _detail_int(summary.get("steps")),
        "final_money": _detail_number(summary.get("final_money")),
        "money_spent": _detail_number(summary.get("money_spent")),
        "joker_buys": _detail_int(summary.get("joker_buys")),
        "joker_sells": _detail_int(summary.get("joker_sells")),
        "same_shop_joker_roundtrips": _detail_int(
            summary.get("same_shop_joker_roundtrips")
        ),
        "epsilon": _detail_number(summary.get("epsilon")),
        "training_steps": _detail_int(summary.get("training_steps")),
        "duration_s": _detail_number(summary.get("duration_s")),
        "reward_sum": _detail_number(summary.get("reward_sum")),
        "reach_8_count": _detail_int(summary.get("reach_8_count")),
        "deck": extra.get("deck"),
        "stake": extra.get("stake"),
        "final_blind": summary.get("final_blind"),
        "final_blind_ante": _detail_int(summary.get("final_blind_ante")),
        "final_blind_cleared": summary.get("final_blind_cleared"),
        "final_blind_score": _detail_number(
            summary.get("final_blind_score")
        ),
        "final_blind_target": _detail_number(
            summary.get("final_blind_target")
        ),
    }


def build_run_detail(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    episode: int,
) -> dict[str, Any]:
    """Detailed, compact telemetry for one run (episode)."""

    run_dir = Path(run_dir)
    target = (
        Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    )
    if not target.is_file():
        return {
            "available": False,
            "episode": int(episode),
            "notes": ["no telemetry database"],
        }
    conn = run_db.connect_readonly(target)
    try:
        episode = int(episode)
        max_decision = int(
            conn.execute(
                "SELECT COALESCE(MAX(id), 0) FROM decisions WHERE episode = ?",
                (episode,),
            ).fetchone()[0]
        )
        max_item = int(
            conn.execute(
                "SELECT COALESCE(MAX(id), 0) FROM item_events WHERE episode = ?",
                (episode,),
            ).fetchone()[0]
        )
        max_blind = int(
            conn.execute(
                "SELECT COALESCE(MAX(id), 0) FROM blinds WHERE episode = ?",
                (episode,),
            ).fetchone()[0]
        )
        episode_row = conn.execute(
            "SELECT json FROM episodes WHERE episode = ?", (episode,)
        ).fetchone()
        summary: Mapping[str, Any] = {}
        if episode_row is not None:
            try:
                loaded = json.loads(episode_row["json"])
                if isinstance(loaded, Mapping):
                    summary = loaded
            except (TypeError, json.JSONDecodeError):
                summary = {}
        cache_key = (
            str(target),
            episode,
            max_decision,
            max_item,
            max_blind,
            (
                len(episode_row["json"]) if episode_row is not None else 0,
                summary.get("win"),
                summary.get("final_ante"),
                summary.get("steps"),
            ),
        )
        cached = _RUN_DETAIL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        decision_rows = conn.execute(
            """
            SELECT id, ts, step, stage, ante, blind, money, chosen,
                   q_head, json
            FROM decisions WHERE episode = ? ORDER BY id LIMIT 1001
            """,
            (episode,),
        ).fetchall()
        truncated = len(decision_rows) > 1000
        if truncated:
            decision_rows = decision_rows[:1000]

        timeline: list[dict[str, Any]] = []
        lineups: list[dict[str, Any]] = []
        deck_points: list[dict[str, Any]] = []
        by_decision: dict[int, dict[str, Any]] = {}
        action_counts: Counter[str] = Counter()
        stage_counts: Counter[str] = Counter()
        explored_counts: Counter[str] = Counter()
        latencies: list[float] = []
        blind_actual: dict[tuple[int, str], dict[str, Any]] = {}
        last_lineup: tuple[Any, ...] | None = None
        last_deck: str | None = None

        for row in decision_rows:
            try:
                observation = json.loads(row["json"])
            except (TypeError, json.JSONDecodeError):
                observation = {}
            observation = (
                observation if isinstance(observation, Mapping) else {}
            )
            stage_value = observation.get("stage") or row["stage"] or "unknown"
            stage = stage_value if isinstance(stage_value, str) else "unknown"
            ante = _detail_int(observation.get("ante"))
            if ante is None:
                ante = _detail_int(row["ante"]) or 0
            blind = observation.get("blind")
            if not isinstance(blind, str) or not blind:
                blind = row["blind"]
            action = observation.get("chosen_key")
            if not isinstance(action, str) and isinstance(row["chosen"], str):
                action = row["chosen"]
            money = _detail_number(observation.get("money"))
            if money is None:
                money = _detail_number(row["money"])
            step = _detail_int(observation.get("step"))
            if step is None:
                step = _detail_int(row["step"])
            last_blind = None
            micro = observation.get("micro_context")
            if isinstance(micro, Mapping) and isinstance(
                micro.get("last_blind"), Mapping
            ):
                last_blind = dict(micro["last_blind"])
            entry = {
                "id": int(row["id"]),
                "ts": _detail_number(row["ts"]),
                "step": step,
                "stage": stage,
                "ante": ante,
                "blind": blind,
                "next_blind": observation.get("next_blind"),
                "money": money,
                "action": action,
                "kind": _detail_action_kind(action),
                "q_head": row["q_head"] or observation.get("q_head"),
                "exploration": bool(observation.get("exploration")),
                "exploration_branch": observation.get("exploration_branch"),
                "epsilon": _detail_number(observation.get("epsilon")),
                "latency_ms": _detail_number(
                    observation.get("latency_ms")
                ),
                "score": _detail_number(observation.get("score")),
                "target": _detail_number(observation.get("target")),
                "score_ratio": _detail_number(
                    observation.get("score_ratio")
                ),
                "hands_left": _detail_int(observation.get("hands_left")),
                "discards_left": _detail_int(
                    observation.get("discards_left")
                ),
                "joker_count": _detail_int(
                    observation.get("joker_count")
                ),
                "consumable_count": _detail_int(
                    observation.get("consumable_count")
                ),
                "last_blind": last_blind,
            }
            timeline.append(entry)
            by_decision[int(row["id"])] = entry
            action_counts[f"{stage}/{entry['kind']}"] += 1
            stage_counts[stage] += 1
            if entry["exploration"]:
                explored_counts[stage] += 1
            if entry["latency_ms"] is not None:
                latencies.append(entry["latency_ms"])

            jokers = _detail_public_jokers(
                observation.get("owned_jokers")
            )
            consumables = _detail_public_consumables(
                observation.get("owned_consumables")
            )
            if entry["joker_count"] is None:
                entry["joker_count"] = len(jokers)
            if entry["consumable_count"] is None:
                entry["consumable_count"] = len(consumables)
            signature = tuple(
                (item["slot"], item["key"], item["name"], item["hidden"])
                for item in jokers
            ) + tuple(
                ("c", item["slot"], item["key"], item["name"])
                for item in consumables
            )
            if signature != last_lineup:
                lineups.append(
                    {
                        "step": step,
                        "ts": entry["ts"],
                        "ante": ante,
                        "blind": blind,
                        "stage": stage,
                        "jokers": jokers,
                        "consumables": consumables,
                        "joker_count": len(jokers),
                        "consumable_count": len(consumables),
                    }
                )
                last_lineup = signature

            deck = _detail_deck(observation.get("deck"))
            if deck is not None:
                deck_signature = json.dumps(deck, sort_keys=True)
                if deck_signature != last_deck:
                    deck_points.append(
                        {
                            "step": step,
                            "ts": entry["ts"],
                            "ante": ante,
                            "blind": blind,
                            "deck": deck,
                        }
                    )
                    last_deck = deck_signature

            if last_blind is not None:
                key = _detail_blind_key(
                    last_blind.get("ante"), last_blind.get("blind")
                )
                score = _detail_number(
                    observation.get("last_blind_score")
                )
                target_value = _detail_number(
                    observation.get("last_blind_target")
                )
                if key is not None and (
                    score is not None or target_value is not None
                ):
                    blind_actual[key] = {
                        "score": score,
                        "target": target_value,
                    }

        final_key = _detail_blind_key(
            summary.get("final_blind_ante"), summary.get("final_blind")
        )
        final_score = _detail_number(summary.get("final_blind_score"))
        final_target = _detail_number(summary.get("final_blind_target"))
        if final_key is not None and (
            final_score is not None or final_target is not None
        ):
            blind_actual.setdefault(
                final_key, {"score": final_score, "target": final_target}
            )

        blind_cash: dict[tuple[int, str], dict[str, float | None]] = {}
        for index, entry in enumerate(timeline):
            if entry["stage"] != "post_blind":
                continue
            last_blind = entry.get("last_blind")
            if not isinstance(last_blind, Mapping):
                continue
            key = _detail_blind_key(
                last_blind.get("ante"), last_blind.get("blind")
            )
            if key is None or entry["money"] is None:
                continue
            after = None
            for following in timeline[index + 1 :]:
                if following["stage"] in ("shop", "pack_open"):
                    after = following["money"]
                    break
                if following["stage"] == "pre_blind":
                    break
            if after is not None:
                blind_cash[key] = {
                    "before": entry["money"],
                    "after": after,
                    "cash": after - entry["money"],
                }

        blinds: list[dict[str, Any]] = []
        for row in conn.execute(
            """
            SELECT ante, blind, cleared, p_clear, expected_cash, margin
            FROM blinds WHERE episode = ? ORDER BY id
            """,
            (episode,),
        ):
            key = _detail_blind_key(row["ante"], row["blind"])
            actual = blind_actual.get(key, {}) if key else {}
            cash = blind_cash.get(key, {}) if key else {}
            blinds.append(
                {
                    "ante": _detail_int(row["ante"]),
                    "blind": row["blind"],
                    "cleared": bool(row["cleared"]),
                    "p_clear": _detail_number(row["p_clear"]),
                    "expected_cash": _detail_number(row["expected_cash"]),
                    "predicted_margin": _detail_number(row["margin"]),
                    "score": actual.get("score"),
                    "target": actual.get("target"),
                    "cash": cash.get("cash"),
                    "money_before": cash.get("before"),
                    "money_after": cash.get("after"),
                }
            )

        if final_key is not None and not any(
            _detail_blind_key(blind["ante"], blind["blind"]) == final_key
            for blind in blinds
        ):
            blinds.append(
                {
                    "ante": final_key[0],
                    "blind": final_key[1],
                    "cleared": bool(summary.get("final_blind_cleared")),
                    "p_clear": None,
                    "expected_cash": None,
                    "predicted_margin": None,
                    "score": blind_actual.get(final_key, {}).get("score"),
                    "target": blind_actual.get(final_key, {}).get("target"),
                    "cash": None,
                    "money_before": None,
                    "money_after": None,
                }
            )

        items: list[dict[str, Any]] = []
        for row in conn.execute(
            """
            SELECT decision_id, ts, ante, action, kind, slot, key, name,
                   price, hidden, hold
            FROM item_events WHERE episode = ? ORDER BY id
            """,
            (episode,),
        ):
            decision = by_decision.get(int(row["decision_id"]), {})
            hidden = bool(row["hidden"])
            items.append(
                {
                    "decision_id": int(row["decision_id"]),
                    "step": decision.get("step"),
                    "ts": _detail_number(row["ts"]),
                    "ante": _detail_int(row["ante"]),
                    "action": row["action"],
                    "kind": row["kind"],
                    "slot": _detail_int(row["slot"]),
                    "key": "hidden" if hidden else row["key"],
                    "name": "hidden" if hidden else row["name"],
                    "price": _detail_number(row["price"]),
                    "hidden": hidden,
                    "hold": _detail_int(row["hold"]),
                }
            )

        money_values = [
            entry["money"]
            for entry in timeline
            if entry["money"] is not None
        ]
        money_spent = 0.0
        money_gained = 0.0
        for previous, following in zip(money_values, money_values[1:]):
            delta = following - previous
            if delta < 0:
                money_spent += -delta
            else:
                money_gained += delta

        final_lineup = lineups[-1] if lineups else None
        joker_buys = sum(
            1
            for item in items
            if item["kind"] == "joker" and item["action"] == "buy"
        )
        joker_sells = sum(
            1
            for item in items
            if item["kind"] == "joker" and item["action"] == "sell"
        )
        joker_buys = max(
            joker_buys, _detail_int(summary.get("joker_buys")) or 0
        )
        joker_sells = max(
            joker_sells, _detail_int(summary.get("joker_sells")) or 0
        )
        same_shop_roundtrips = (
            _detail_int(summary.get("same_shop_joker_roundtrips")) or 0
        )
        consumable_uses: Counter[str] = Counter()
        consumable_buys: Counter[str] = Counter()
        consumable_sells: Counter[str] = Counter()
        for item in items:
            name = item["name"] or item["key"] or "?"
            if item["kind"] not in ("consumable", "pack_card"):
                continue
            if item["action"] == "use":
                consumable_uses[str(name)] += 1
            elif item["action"] == "buy":
                consumable_buys[str(name)] += 1
            elif item["action"] == "sell":
                consumable_sells[str(name)] += 1

        rarity: Counter[str] = Counter()
        negative = 0
        if final_lineup is not None:
            for joker in final_lineup["jokers"]:
                if isinstance(joker.get("rarity"), str):
                    rarity[str(joker["rarity"])] += 1
                if joker.get("negative"):
                    negative += 1

        blind_total = len(blinds)
        blind_cleared = sum(1 for blind in blinds if blind["cleared"])
        blind_rates = [
            blind["p_clear"]
            for blind in blinds
            if blind["p_clear"] is not None
        ]
        blind_cash_values = [
            blind["cash"]
            for blind in blinds
            if blind["cash"] is not None
        ]
        actual_scores = [
            blind["score"]
            for blind in blinds
            if blind["score"] is not None
        ]
        deck_final = deck_points[-1]["deck"] if deck_points else None
        deck_initial = deck_points[0]["deck"] if deck_points else None
        latency_median = (
            statistics.median(latencies) if latencies else None
        )
        latency_mean = (
            statistics.fmean(latencies) if latencies else None
        )

        notes: list[str] = []
        if not timeline:
            notes.append("No decision telemetry was recorded for this run.")
        if not actual_scores:
            notes.append(
                "Actual blind score is not recorded in this run; blind rows "
                "show Micro planner estimates and collected cash."
            )
        if deck_final is None:
            notes.append(
                "Deck composition is not recorded in this run."
            )
        if truncated:
            notes.append("Only the first 1,000 decisions are shown.")
        if any(blind["predicted_margin"] is not None for blind in blinds):
            notes.append(
                "Blind score and target are actual when recorded; Micro "
                "margins are planner estimates."
            )

        stats = {
            "money": {
                "start": money_values[0] if money_values else None,
                "end": money_values[-1] if money_values else None,
                "min": min(money_values) if money_values else None,
                "max": max(money_values) if money_values else None,
                "spent": money_spent,
                "gained": money_gained,
            },
            "blinds": {
                "total": blind_total,
                "cleared": blind_cleared,
                "clear_rate": (
                    blind_cleared / blind_total if blind_total else None
                ),
                "mean_p_clear": (
                    statistics.fmean(blind_rates) if blind_rates else None
                ),
                "mean_cash": (
                    statistics.fmean(blind_cash_values)
                    if blind_cash_values
                    else None
                ),
                "actual_scores": len(actual_scores),
            },
            "lineup": {
                "joker_buys": joker_buys,
                "joker_sells": joker_sells,
                "same_shop_roundtrips": same_shop_roundtrips,
                "max_jokers": max(
                    (entry["joker_count"] for entry in timeline
                     if entry["joker_count"] is not None),
                    default=None,
                ),
                "final_jokers": (
                    final_lineup["joker_count"] if final_lineup else None
                ),
                "final_consumables": (
                    final_lineup["consumable_count"] if final_lineup else None
                ),
                "rarity": dict(sorted(rarity.items())),
                "negative_jokers": negative,
            },
            "consumables": {
                "buy": dict(sorted(consumable_buys.items())),
                "sell": dict(sorted(consumable_sells.items())),
                "use": dict(sorted(consumable_uses.items())),
                "used_total": sum(consumable_uses.values()),
            },
            "decisions": {
                "total": len(timeline),
                "by_stage": dict(sorted(stage_counts.items())),
                "actions": dict(sorted(action_counts.items())),
                "explored": dict(sorted(explored_counts.items())),
                "exploration_rate": (
                    sum(explored_counts.values()) / len(timeline)
                    if timeline
                    else None
                ),
                "latency_mean_ms": latency_mean,
                "latency_median_ms": latency_median,
            },
            "deck": {
                "available": deck_final is not None,
                "initial_total": (
                    deck_initial["total"] if deck_initial else None
                ),
                "final_total": deck_final["total"] if deck_final else None,
                "points": len(deck_points),
            },
        }

        result = {
            "available": True,
            "episode": episode,
            "live": not bool(summary),
            "summary": _detail_summary(summary),
            "timeline": timeline,
            "blinds": blinds,
            "lineups": lineups,
            "items": items,
            "deck": {
                "available": deck_final is not None,
                "points": deck_points,
                "initial": deck_initial,
                "final": deck_final,
            },
            "stats": stats,
            "notes": notes,
        }
        if len(_RUN_DETAIL_CACHE) > _RUN_DETAIL_CACHE_LIMIT:
            _RUN_DETAIL_CACHE.clear()
        _RUN_DETAIL_CACHE[cache_key] = result
        return result
    finally:
        conn.close()


def build_throughput(
    run_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    window: int = 20,
    points: int = 500,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    target = Path(db_path) if db_path is not None else run_dir / run_db.DB_FILENAME
    if not target.is_file():
        return {"points": [], "total": 0, "window": window}
    conn = run_db.connect_readonly(target)
    try:
        return run_db.throughput_series(
            conn,
            window=max(2, int(window)),
            points=max(1, min(5000, int(points))),
        )
    finally:
        conn.close()


def ensure_db(
    run_dir: str | Path,
    *,
    retention: int = run_db.DEFAULT_RETENTION,
) -> Path | None:
    """Ensure the run has a database, importing JSONL on first open."""

    try:
        path = run_db.ensure_store(run_dir, retention=retention)
    except Exception as error:  # noqa: BLE001 - surfaced in the HTTP payload
        print(f"dashboard: store import failed: {error}", file=sys.stderr)
        return None
    return path if path.is_file() else None


def _query_limit(
    query: Mapping[str, Sequence[str]],
    key: str,
    default: int,
    maximum: int,
) -> int:
    values = query.get(key)
    if not values:
        return default
    try:
        value = int(values[0])
    except (TypeError, ValueError):
        return default
    return max(1, min(maximum, value))


def create_server(
    run_dir: str | Path,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    refresh: float = DEFAULT_REFRESH,
    stale_after: float = DEFAULT_STALE_AFTER,
    metrics_limit: int = DEFAULT_METRICS_LIMIT,
    events_limit: int = DEFAULT_EVENTS_LIMIT,
    decision_retention: int = run_db.DEFAULT_RETENTION,
) -> DashboardServer:
    """Create (but do not start) a dashboard server."""

    server = DashboardServer((host, port), DashboardHandler)
    server.run_dir = Path(run_dir)
    server.db_path = ensure_db(
        server.run_dir, retention=max(0, int(decision_retention))
    )
    server.refresh_seconds = max(0.2, float(refresh))
    server.stale_after = max(0.0, float(stale_after))
    server.metrics_limit = max(1, int(metrics_limit))
    server.events_limit = max(1, int(events_limit))
    return server


# --- embedded UI ------------------------------------------------------------

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jimbo RL dashboard</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="/static/uplot.css">
<style>
:root {
  --bg: #f4f5f7;
  --panel: #ffffff;
  --text: #1d2329;
  --muted: #687079;
  --border: #d9dee4;
  --border-strong: #c4ccd4;
  --accent: #2f64d6;
  --accent-soft: #eaf0fc;
  --green: #1e7a4b;
  --green-soft: #e7f4ec;
  --red: #a93832;
  --red-soft: #fbeceb;
  --amber: #8a6200;
  --amber-soft: #fbf3dd;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); }
body {
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial,
    "Noto Sans", sans-serif;
  font-size: 14px;
  line-height: 1.45;
}
h1, h2, h3 { margin: 0; font-weight: 650; letter-spacing: -0.01em; }
h1 { font-size: 20px; }
h2 { font-size: 14px; }
h3 { font-size: 13px; }
a { color: var(--accent); }
.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 12px 20px;
  padding: 16px 22px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
}
.title { min-width: 240px; }
.run-dir {
  margin-top: 4px;
  color: var(--muted);
  font-family: var(--mono);
  font-size: 12px;
  overflow-wrap: anywhere;
}
.status-cluster {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px 14px;
  font-size: 12px;
}
.pill {
  display: inline-block;
  padding: 2px 9px;
  border: 1px solid var(--border-strong);
  border-radius: 999px;
  color: var(--muted);
  background: #f7f8f9;
  font-size: 11px;
  font-weight: 650;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.pill.running { color: var(--green); background: var(--green-soft); border-color: #b7dcc5; }
.pill.stale { color: var(--amber); background: var(--amber-soft); border-color: #e6d5a5; }
.pill.stopped { color: var(--muted); background: #f0f2f4; }
.muted { color: var(--muted); font-size: 12px; }
.toggle { display: inline-flex; align-items: center; gap: 5px; color: var(--muted); }
.toggle input { margin: 0; }
main { padding: 18px 22px 28px; max-width: 1560px; margin: 0 auto; }
.kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(148px, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.kpi {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 10px 12px;
  min-width: 0;
}
.kpi .label {
  color: var(--muted);
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.045em;
}
.kpi .value {
  margin-top: 3px;
  font-size: 20px;
  font-weight: 650;
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}
.kpi .sub { color: var(--muted); font-size: 11px; min-height: 15px; }
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 12px;
  margin-bottom: 12px;
}
.grid.two { grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); }
.grid.charts { grid-template-columns: repeat(2, minmax(0, 1fr)); }
@media (max-width: 920px) {
  .grid.two { grid-template-columns: minmax(0, 1fr); }
  .grid.charts { grid-template-columns: minmax(0, 1fr); }
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 12px 14px;
  min-width: 0;
}
.card.wide { grid-column: 1 / -1; }
.card-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px 12px;
  margin-bottom: 8px;
}
.chart { width: 100%; min-height: 120px; }
.chart svg { display: block; width: 100%; }
.empty { color: var(--muted); font-size: 12px; padding: 20px 0; text-align: center; }
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 14px;
  margin-top: 4px;
  color: var(--muted);
  font-size: 11px;
}
.legend .swatch {
  display: inline-block;
  width: 12px;
  height: 3px;
  border-radius: 1px;
  margin-right: 5px;
  vertical-align: middle;
}
.tabs {
  display: flex;
  gap: 2px;
  padding: 0 22px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
}
.tabs button {
  border: 0;
  border-bottom: 2px solid transparent;
  border-radius: 0;
  background: transparent;
  color: var(--muted);
  padding: 9px 14px;
  font-size: 13px;
  font-weight: 600;
}
.tabs button:hover { color: var(--text); border-bottom-color: var(--border); }
.tabs button.active { color: var(--accent); border-bottom-color: var(--accent); }
.panel[hidden] { display: none; }
.toolbar input[type="search"],
.toolbar input[type="number"] {
  font: inherit;
  font-size: 12px;
  color: var(--text);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 3px 7px;
  background: #fff;
}
.toolbar input[type="search"] { width: 160px; }
.toolbar input[type="number"] { width: 64px; }
.item-bars { display: flex; flex-direction: column; gap: 7px; }
.item-bar-row {
  display: grid;
  grid-template-columns: minmax(100px, 1.4fr) minmax(120px, 3fr) 74px;
  gap: 8px;
  align-items: center;
}
.item-bar-label {
  color: var(--muted);
  font-size: 11px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.item-bar-track { position: relative; height: 12px; background: #eef0f2; border-radius: 2px; overflow: hidden; }
.item-bar-track .offered { position: absolute; left: 0; top: 0; height: 100%; background: #d7dee7; }
.item-bar-track .bought { position: absolute; left: 0; top: 0; height: 100%; background: var(--accent); }
.item-bar-values { color: var(--muted); font-size: 11px; text-align: right; font-variant-numeric: tabular-nums; }
.lift-row {
  display: grid;
  grid-template-columns: minmax(100px, 1.4fr) minmax(120px, 3fr) 58px;
  gap: 8px;
  align-items: center;
}
.lift-track { position: relative; height: 12px; background: #eef0f2; border-radius: 2px; }
.lift-zero { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: var(--border-strong); }
.lift-fill { position: absolute; top: 0; bottom: 0; }
.lift-fill.positive { background: var(--green); }
.lift-fill.negative { background: var(--red); }
.lift-value { font-size: 11px; text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); }
.scatter-dot { cursor: default; }
.scatter-dot:hover { fill-opacity: 1; }
.item-table td.name { font-weight: 600; }
.item-table tr.selected td { background: var(--accent-soft); }
.item-table td.num, .item-table th.num { white-space: nowrap; }
.picker { display: inline-flex; gap: 6px; align-items: center; }
select, button {
  font: inherit;
  font-size: 12px;
  color: var(--text);
  background: #fff;
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 3px 7px;
}
button { cursor: pointer; }
button:hover { border-color: var(--accent); }
.chips { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 6px; }
.chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 1px 4px 1px 8px;
  background: #f8f9fa;
  font-size: 11px;
  color: var(--muted);
}
.chip button {
  border: 0;
  padding: 0 4px;
  background: transparent;
  color: var(--muted);
  line-height: 1.4;
}
.chip button:hover { color: var(--red); }
.chip .swatch {
  display: inline-block;
  width: 9px;
  height: 3px;
  border-radius: 1px;
}
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td {
  text-align: left;
  padding: 5px 7px;
  border-bottom: 1px solid #eef0f2;
  white-space: nowrap;
}
th {
  color: var(--muted);
  font-size: 10px;
  font-weight: 650;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  border-bottom-color: var(--border);
  background: #fafbfc;
}
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
tr:last-child td { border-bottom: 0; }
tr.chosen td { background: var(--accent-soft); font-weight: 650; }
.badge {
  display: inline-block;
  padding: 0 6px;
  border-radius: 3px;
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  white-space: nowrap;
}
.badge.win { color: var(--green); background: var(--green-soft); }
.badge.loss { color: var(--red); background: var(--red-soft); }
.badge.explore { color: var(--amber); background: var(--amber-soft); }
.decision-body { display: flex; flex-direction: column; gap: 10px; }
.facts {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 8px 14px;
}
.fact .k { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: 0.04em; }
.fact .v { font-size: 13px; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.score-line { display: flex; align-items: center; gap: 9px; }
.score-line .bar { flex: 1; height: 8px; background: #eceff2; border-radius: 3px; overflow: hidden; }
.score-line .bar > span { display: block; height: 100%; background: var(--accent); }
.score-line .numbers { font-family: var(--mono); font-size: 11px; color: var(--muted); white-space: nowrap; }
.micro-line { color: var(--muted); font-size: 12px; }
.legal-table td.key { font-family: var(--mono); font-size: 11px; }
.legal-table td.q { font-variant-numeric: tabular-nums; }
.feed-wrap { max-height: 390px; overflow-y: auto; }
.feed-wrap td { white-space: nowrap; }
.feed-wrap td.detail { max-width: 260px; white-space: normal; overflow-wrap: anywhere; }
.bars { display: flex; flex-direction: column; gap: 5px; }
.bar-row { display: grid; grid-template-columns: minmax(90px, 1.2fr) 2fr minmax(44px, auto); align-items: center; gap: 8px; }
.bar-row .bar-label { color: var(--muted); font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar-row .bar-track { height: 9px; background: #eceff2; border-radius: 2px; overflow: hidden; }
.bar-row .bar-fill { height: 100%; background: var(--accent); }
.bar-row .bar-value { text-align: right; font-size: 11px; font-variant-numeric: tabular-nums; color: var(--muted); }
.chart { position: relative; }
.chart-tools { display: inline-flex; gap: 4px; }
.chart-tools button { padding: 1px 6px; font-size: 11px; color: var(--muted); }
.chart-tip {
  position: absolute;
  z-index: 5;
  pointer-events: none;
  background: rgba(255, 255, 255, 0.97);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 5px 7px;
  font-size: 11px;
  box-shadow: 0 2px 6px rgba(20, 30, 40, 0.08);
  min-width: 128px;
}
.chart-tip .tip-x { color: var(--muted); margin-bottom: 2px; }
.chart-tip .tip-row { display: flex; align-items: center; gap: 6px; white-space: nowrap; }
.chart-tip .tip-row b { margin-left: auto; font-variant-numeric: tabular-nums; }
.chart-tip .swatch { width: 9px; height: 3px; border-radius: 1px; display: inline-block; }
tr.selected td { background: var(--accent-soft); }
.badge.live { color: var(--green); background: var(--green-soft); }
.badge.done { color: var(--muted); background: #f0f2f4; }
.badge.skip { color: var(--amber); background: var(--amber-soft); }
.toolbar { display: flex; align-items: center; gap: 8px; }
.uplot-host { width: 100%; }
.trail h3 {
  margin: 0 0 6px;
  color: var(--muted);
  font-size: 11px;
  font-weight: 650;
  text-transform: uppercase;
  letter-spacing: 0.045em;
}
.footer { color: var(--muted); font-size: 11px; padding: 12px 22px 22px; max-width: 1560px; margin: 0 auto; }
.footer code { font-family: var(--mono); }
.inspector {
  position: fixed;
  inset: 0;
  z-index: 100;
  display: flex;
  justify-content: center;
  align-items: flex-start;
  padding: 18px;
  background: rgba(20, 26, 32, 0.44);
}
.inspector[hidden] { display: none; }
.inspector-sheet {
  width: min(1400px, 100%);
  max-height: calc(100vh - 36px);
  overflow: auto;
  background: var(--panel);
  border: 1px solid var(--border-strong);
  border-radius: 12px;
  box-shadow: 0 18px 48px rgba(20, 26, 32, 0.2);
}
.inspector-head {
  position: sticky;
  top: 0;
  z-index: 3;
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  padding: 14px 20px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
}
.inspector-heading { min-width: 0; }
.inspector-heading h2 { font-size: 20px; }
.inspector-eyebrow {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--muted);
}
.inspector-notes {
  padding: 8px 20px;
  border-bottom: 1px solid var(--border);
  background: var(--bg);
}
.inspector-body {
  display: grid;
  gap: 14px;
  padding: 16px 20px 28px;
}
.inspector-body .grid { gap: 14px; }
.inspector .kpis { margin: 14px 20px 0; }
.inspector .card { margin: 0; }
.inspector .chart { min-height: 160px; }
.inspector .empty { padding: 18px 0; }
.inspector-sub { overflow-wrap: anywhere; }
body.inspector-open { overflow: hidden; }
@media (max-width: 900px) {
  .inspector { padding: 0; }
  .inspector-sheet { max-height: 100vh; border-radius: 0; }
  .inspector-body { padding: 12px; }
  .inspector .kpis { margin: 12px 12px 0; }
}
</style>
</head>
<body>
<header class="topbar">
  <div class="title">
    <h1>Jimbo RL dashboard</h1>
    <div id="run-dir" class="run-dir">loading…</div>
  </div>
  <div class="status-cluster">
    <span id="run-status" class="pill">loading</span>
    <span id="last-update" class="muted">no data</span>
    <span id="fetch-status" class="muted"></span>
    <label class="toggle"><input type="checkbox" id="auto-refresh"> auto-refresh</label>
  </div>
</header>
<nav class="tabs" id="tabs" aria-label="Dashboard sections">
  <button type="button" data-tab="general" class="active">General</button>
  <button type="button" data-tab="shop">Shop</button>
  <button type="button" data-tab="items">Items</button>
  <button type="button" data-tab="synergy">Synergy</button>
  <button type="button" data-tab="blinds">Blinds</button>
</nav>
<main>
  <div id="panel-general" class="panel">
  <section id="kpis" class="kpis" aria-label="Key metrics"></section>

  <section class="grid charts">
    <article class="card">
      <div class="card-head"><h2>Rolling win rate</h2><span class="muted">20 / 50 episodes</span></div>
      <div id="chart-win" class="chart"></div>
    </article>
    <article class="card">
      <div class="card-head"><h2>Rolling mean final ante</h2><span class="muted">20 / 50 episodes</span></div>
      <div id="chart-ante" class="chart"></div>
    </article>
    <article class="card">
      <div class="card-head"><h2>Reward</h2><span class="muted">episode sum + rolling mean</span></div>
      <div id="chart-reward" class="chart"></div>
    </article>
    <article class="card">
      <div class="card-head"><h2>Epsilon</h2><span class="muted">exploration rate</span></div>
      <div id="chart-epsilon" class="chart"></div>
    </article>
  </section>

  <section class="card wide">
    <div class="card-head"><h2>Throughput</h2><span class="muted">rolling 20 episodes</span></div>
    <div id="chart-throughput" class="chart"></div>
  </section>

  <section class="grid">
    <article class="card">
      <div class="card-head"><h2>Action mix</h2><span class="muted">cumulative · stage / kind</span></div>
      <div id="chart-actions"></div>
    </article>
    <article class="card">
      <div class="card-head"><h2>Final ante</h2><span class="muted">histogram</span></div>
      <div id="chart-histogram" class="chart"></div>
    </article>
    <article class="card">
      <div class="card-head">
        <h2>Blind clear rate</h2><span class="muted">recorded blinds</span>
      </div>
      <div id="blind-table" class="table-wrap"></div>
    </article>
  </section>

  <section class="card wide">
    <div class="card-head">
      <h2>Training metrics</h2>
      <div class="picker">
        <select id="metric-select" aria-label="Metric to add"></select>
        <button id="metric-add" type="button">Add</button>
      </div>
    </div>
    <div id="metric-chips" class="chips"></div>
    <div id="chart-metrics" class="chart"></div>
  </section>

  <section class="card wide">
    <div class="card-head"><h2>Runs</h2><span id="runs-meta" class="muted"></span></div>
    <div class="table-wrap">
      <table class="runs-table">
        <thead><tr>
          <th class="num">seed</th><th class="num">ep</th><th>status</th><th>stage</th>
          <th class="num">ante</th><th>blind</th><th class="num">decisions</th>
          <th>last action</th><th class="num">money</th><th class="num">updated</th>
        </tr></thead>
        <tbody id="run-rows"></tbody>
      </table>
    </div>
  </section>

  <section class="grid two">
    <article class="card">
      <div class="card-head"><h2>Selected run</h2><span id="decision-meta" class="muted"></span></div>
      <div id="decision-body" class="decision-body muted">Select a run.</div>
      <div id="run-trail" class="trail"></div>
    </article>
    <article class="card">
      <div class="card-head">
        <h2>Live events</h2>
        <span class="toolbar">
          <label class="toggle"><input type="checkbox" id="event-selected-only"> selected run</label>
          <span id="event-count" class="muted"></span>
        </span>
      </div>
      <div class="table-wrap feed-wrap">
        <table>
          <thead><tr><th>time</th><th>event</th><th>ep</th><th>stage</th><th>detail</th><th class="num">margin</th></tr></thead>
          <tbody id="event-rows"></tbody>
        </table>
      </div>
    </article>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Episodes</h2>
      <span class="toolbar">
        <select id="ep-filter" aria-label="Episode filter">
          <option value="all">all episodes</option>
          <option value="win">wins only</option>
          <option value="loss">non-wins</option>
          <option value="fixture">fixtures only</option>
        </select>
        <span id="ep-range" class="muted"></span>
        <button id="ep-prev" type="button">prev</button>
        <button id="ep-next" type="button">next</button>
      </span>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th class="num">ep</th><th class="num">seed</th><th>result</th>
          <th class="num">ante</th><th class="num">steps</th><th class="num">reward</th>
          <th class="num">train</th>
          <th class="num">loss</th><th class="num">q_return</th><th class="num">q_win</th>
          <th class="num">epsilon</th><th>fixture</th>
        </tr></thead>
        <tbody id="episode-rows"></tbody>
      </table>
    </div>
  </section>
  </div>

  <div id="panel-shop" class="panel" hidden>
    <section id="shop-kpis" class="kpis"></section>

    <section class="card">
      <div class="card-head">
        <h2>Shop activity</h2>
        <div class="toolbar">
          <select id="shop-window" aria-label="Shop window">
            <option value="100" selected>last 100 episodes</option>
            <option value="500">last 500 episodes</option>
            <option value="0">all episodes</option>
          </select>
          <select id="shop-kind" aria-label="Shop item kind">
            <option value="">all items</option>
            <option value="joker">jokers</option>
            <option value="consumable">consumables</option>
            <option value="pack">packs</option>
          </select>
          <button id="shop-refresh" type="button">refresh</button>
        </div>
      </div>
      <div id="shop-note" class="muted"></div>
      <div id="shop-items" class="table-wrap"></div>
    </section>

    <section class="grid">
      <article class="card">
        <div class="card-head">
          <h2>Inventory bias</h2>
          <select id="shop-stage" aria-label="Shop stage">
            <option value="">all stages</option>
            <option value="shop">shop</option>
            <option value="pack_open">pack open</option>
          </select>
        </div>
        <div id="shop-occupancy" class="table-wrap"></div>
      </article>
      <article class="card">
        <div class="card-head"><h2>Sale Q margin</h2><span class="muted">chosen sale minus best non-sale</span></div>
        <div id="shop-qhist"></div>
      </article>
    </section>

    <section class="card">
      <div class="card-head"><h2>Recent purchase → sale</h2><span class="muted">last 300 matched</span></div>
      <div id="shop-lifecycle" class="table-wrap"></div>
    </section>
  </div>

  <div id="panel-items" class="panel" hidden>
    <section id="items-kpis" class="kpis"></section>

    <section class="card">
      <div class="card-head">
        <h2>Item preferences</h2>
        <div class="toolbar">
          <select id="item-kind" aria-label="Item kind">
            <option value="">all kinds</option>
            <option value="joker">jokers</option>
            <option value="consumable">consumables</option>
            <option value="voucher">vouchers</option>
            <option value="pack">packs</option>
            <option value="pack_card">pack cards</option>
            <option value="playing_card">playing cards</option>
          </select>
          <input id="item-search" type="search" placeholder="filter item">
          <select id="item-sort" aria-label="Sort items">
            <option value="bought">most bought</option>
            <option value="buy_rate">highest buy rate</option>
            <option value="win_rate_bought">best win rate when bought</option>
            <option value="win_rate_owned">best win rate when owned</option>
            <option value="win_lift">highest ownership lift</option>
            <option value="sold">most sold</option>
            <option value="offered">most offered</option>
            <option value="name">name</option>
          </select>
          <label class="toggle">min offers
            <input id="item-min" type="number" min="0" value="0">
          </label>
        </div>
      </div>
      <div id="item-table" class="table-wrap"></div>
    </section>

    <section class="grid">
      <article class="card">
        <div class="card-head"><h2>Offers vs buys</h2><span class="muted">top items</span></div>
        <div id="chart-item-offers"></div>
      </article>
      <article class="card">
        <div class="card-head"><h2>Buy rate vs win rate</h2><span class="muted">buy rate → · win rate ↑</span></div>
        <div id="chart-item-scatter" class="chart"></div>
      </article>
      <article class="card">
        <div class="card-head"><h2>Ownership win lift</h2><span class="muted">owned minus baseline</span></div>
        <div id="chart-item-lift"></div>
      </article>
    </section>

    <section class="grid two">
      <article class="card">
        <div class="card-head"><h2>Item detail</h2><span id="item-detail-meta" class="muted"></span></div>
        <div id="item-detail" class="decision-body muted">Select an item.</div>
      </article>
      <article class="card">
        <div class="card-head"><h2>Current items</h2><span id="current-items-meta" class="muted"></span></div>
        <div id="current-items"></div>
      </article>
    </section>
  </div>

  <div id="panel-synergy" class="panel" hidden>
    <section id="synergy-kpis" class="kpis"></section>

    <section class="card">
      <div class="card-head">
        <h2>Picks after an item</h2>
        <div class="toolbar">
          <select id="synergy-source" aria-label="Source item"></select>
          <select id="synergy-target-kind" aria-label="Target kind">
            <option value="joker">targets: jokers</option>
            <option value="consumable">targets: consumables</option>
            <option value="">targets: all</option>
          </select>
          <select id="synergy-sort" aria-label="Sort synergy">
            <option value="episode_lift">episode lift</option>
            <option value="offer_lift">offer lift</option>
            <option value="episodes_after">picked after</option>
            <option value="offers_after">offered after</option>
            <option value="bought_after">bought after</option>
          </select>
          <label class="toggle">min picks
            <input id="synergy-min" type="number" min="0" value="2">
          </label>
        </div>
      </div>
      <div id="synergy-note" class="muted"></div>
      <div id="synergy-table" class="table-wrap"></div>
    </section>

    <section class="grid">
      <article class="card">
        <div class="card-head"><h2>Top lifts</h2><span id="synergy-chart-meta" class="muted"></span></div>
        <div id="chart-synergy"></div>
      </article>
      <article class="card">
        <div class="card-head"><h2>Source detail</h2><span class="muted">episode and offer rates</span></div>
        <div id="synergy-source-info"></div>
      </article>
    </section>
  </div>

  <div id="panel-blinds" class="panel" hidden>
    <section id="blinds-kpis" class="kpis"></section>

    <section class="card">
      <div class="card-head"><h2>Ante × blind</h2><span id="blinds-note" class="muted"></span></div>
      <div id="blinds-grid" class="table-wrap"></div>
    </section>

    <section class="grid">
      <article class="card">
        <div class="card-head"><h2>Death leaders</h2><span class="muted">lost blinds</span></div>
        <div id="blinds-death-leaders" class="table-wrap"></div>
      </article>
      <article class="card">
        <div class="card-head"><h2>Clear leaders</h2><span class="muted">most clears</span></div>
        <div id="blinds-clear-leaders" class="table-wrap"></div>
      </article>
      <article class="card">
        <div class="card-head"><h2>Deaths by blind</h2><span class="muted">top ante/blind</span></div>
        <div id="chart-blinds"></div>
      </article>
    </section>
  </div>
</main>

<div id="run-inspector" class="inspector" hidden>
  <section class="inspector-sheet" role="dialog" aria-modal="true" aria-labelledby="inspector-title">
    <header class="inspector-head">
      <div class="inspector-heading">
        <div class="inspector-eyebrow">run inspector</div>
        <h2 id="inspector-title">Run</h2>
        <div id="inspector-sub" class="muted inspector-sub"></div>
      </div>
      <div class="toolbar">
        <button id="inspector-refresh" type="button">refresh</button>
        <button id="inspector-close" type="button" aria-label="Close run inspector">close</button>
      </div>
    </header>
    <div id="inspector-notes" class="inspector-notes muted"></div>
    <section id="inspector-kpis" class="kpis"></section>
    <div class="inspector-body">
      <section class="card">
        <div class="card-head">
          <h2>Blind score</h2>
          <span class="muted">final score and target by blind</span>
        </div>
        <div id="inspector-blind-chart" class="chart"></div>
      </section>

      <section class="grid two">
        <article class="card">
          <div class="card-head"><h2>Money</h2><span class="muted">cash by decision</span></div>
          <div id="inspector-money-chart" class="chart"></div>
        </article>
        <article class="card">
          <div class="card-head"><h2>Blind cash</h2><span class="muted">cash collected per blind</span></div>
          <div id="inspector-cash-chart" class="chart"></div>
        </article>
      </section>

      <section class="grid two">
        <article class="card">
          <div class="card-head"><h2>Lineup</h2><span class="muted">Jokers and consumables</span></div>
          <div id="inspector-lineup-chart" class="chart"></div>
        </article>
        <article class="card">
          <div class="card-head"><h2>Final lineup</h2><span class="muted">last observed slots</span></div>
          <div id="inspector-final-lineup"></div>
        </article>
      </section>

      <section class="card">
        <div class="card-head"><h2>Lineup changes</h2><span class="muted">purchases, sales, picks, uses</span></div>
        <div id="inspector-items" class="table-wrap"></div>
      </section>

      <section class="grid two">
        <article class="card">
          <div class="card-head"><h2>Consumables</h2><span class="muted">usage by name</span></div>
          <div id="inspector-consumables" class="table-wrap"></div>
        </article>
        <article class="card">
          <div class="card-head"><h2>Blind table</h2><span class="muted">outcomes and estimates</span></div>
          <div id="inspector-blind-table-small" class="table-wrap"></div>
        </article>
      </section>

      <section class="card">
        <div class="card-head">
          <h2>Deck</h2>
          <span class="muted">public known composition</span>
        </div>
        <div id="inspector-deck-note" class="muted"></div>
        <div id="inspector-deck-chart" class="chart"></div>
        <div class="grid three">
          <div id="inspector-deck-suits"></div>
          <div id="inspector-deck-ranks"></div>
          <div id="inspector-deck-extra"></div>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <h2>Decisions</h2>
          <div class="toolbar">
            <select id="inspector-stage" aria-label="Decision stage">
              <option value="">all stages</option>
            </select>
            <span id="inspector-decision-count" class="muted"></span>
          </div>
        </div>
        <div id="inspector-decisions" class="table-wrap"></div>
      </section>
    </div>
  </section>
</div>

<footer class="footer">
  Reads <code>telemetry.sqlite3</code> (imported from <code>metrics.jsonl</code>
  and <code>events.jsonl</code> when missing), plus <code>summary.json</code>.
  Public telemetry only; no hidden card or Joker identities.
</footer>

<script src="/static/uplot.js"></script>
<script>
"use strict";
const REFRESH_SECONDS = __REFRESH_SECONDS__;
const PALETTE = ["#2f64d6", "#1e7a4b", "#a93832", "#8a6200", "#5b5bd6", "#007c89"];
const DEFAULT_METRICS = [
  ["train_loss", "loss"],
  ["train_q_return_loss", "q_return_loss"],
  ["train_q_win_loss", "q_win_loss"],
  ["train_q_win_prob", "q_win_prob"]
];
const ui = {
  auto: localStorage.getItem("jimbo.auto-refresh") !== "0",
  timer: null,
  metrics: [],
  last: null,
  selectedRun: null,
  eventSelectedOnly: false,
  dragging: false,
  loaded: false,
  loading: false,
  series: {},
  seriesDirty: false,
  episodes: [],
  episodeTotal: 0,
  episodeOffset: 0,
  episodeLimit: 100,
  episodeFilter: "all",
  decisions: [],
  events: [],
  runs: [],
  blindSummary: [],
  catalog: [],
  summary: {},
  counts: {},
  status: {},
  maxIds: {episode: -1, decision: 0, event: 0},
  latestRow: null,
  runDecisions: [],
  runDecisionsLoading: false,
  runDir: "",
  runId: null,
  tab: "general",
  itemsLoaded: false,
  itemsLoading: false,
  itemsDirty: false,
  itemRows: [],
  itemSummary: null,
  itemKind: "",
  itemSort: "bought",
  itemMin: 0,
  itemSearch: "",
  itemSelection: null,
  itemDetail: null,
  synergySourcesLoaded: false,
  synergySource: null,
  synergyTargetKind: "joker",
  synergySort: "episode_lift",
  synergyMin: 2,
  synergyData: null,
  relatedPicks: [],
  blindsData: null,
  blindsLoaded: false,
  shopLoaded: false,
  shopLoading: false,
  shopData: null,
  shopKind: "",
  shopWindow: 100,
  shopStage: "",
  inspectorOpen: false,
  inspectorEpisode: null,
  inspectorData: null,
  inspectorLoading: false,
  inspectorError: null,
  inspectorStage: ""
};
const EPISODE_LIMIT = 100;
const CHART_SPECS = [
  {tag: "win-20", key: "win", rolling: 20},
  {tag: "win-50", key: "win", rolling: 50},
  {tag: "ante-20", key: "final_ante", rolling: 20},
  {tag: "ante-50", key: "final_ante", rolling: 50},
  {tag: "reward", key: "reward_sum", rolling: 1},
  {tag: "reward-20", key: "reward_sum", rolling: 20},
  {tag: "epsilon", key: "epsilon", rolling: 1}
];
const charts = new Map();

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}
function byId(id) { return document.getElementById(id); }
function num(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}
function fmt(value, digits) {
  const number = num(value);
  if (number === null) return "–";
  const places = digits === undefined ? 2 : digits;
  if (Math.abs(number) >= 1000) return number.toFixed(0);
  return number.toFixed(places);
}
function fmtInt(value) {
  const number = num(value);
  return number === null ? "–" : Math.round(number).toLocaleString();
}
function pct(value, digits) {
  const number = num(value);
  if (number === null) return "–";
  return (number * 100).toFixed(digits === undefined ? 1 : digits) + "%";
}
function ageText(seconds) {
  const value = num(seconds);
  if (value === null) return "–";
  if (value < 90) return Math.round(value) + "s";
  if (value < 5400) return Math.round(value / 60) + "m";
  return Math.round(value / 3600) + "h";
}
function relativeAge(ts) {
  const value = num(ts);
  if (value === null) return "–";
  return ageText(Math.max(0, Date.now() / 1000 - value));
}
function hashState() {
  return new URLSearchParams(window.location.hash.slice(1));
}
function setHash(values) {
  const params = hashState();
  Object.entries(values).forEach(([key, value]) => {
    if (value === null || value === undefined) params.delete(key);
    else params.set(key, String(value));
  });
  history.replaceState(null, "", "#" + params.toString());
}
function resolvePath(row, key) {
  if (!row || typeof key !== "string") return undefined;
  if (Object.prototype.hasOwnProperty.call(row, key)) return row[key];
  let current = row;
  for (const part of key.split(".")) {
    if (current === null || current === undefined || typeof current !== "object") {
      return undefined;
    }
    current = current[part];
  }
  return current;
}
function clock(ts) {
  const value = num(ts);
  if (value === null) return "–";
  return new Date(value * 1000).toLocaleTimeString();
}
function episodeNumber(row, fallback) {
  const value = num(row.episode);
  return value === null ? fallback : value;
}
function latestEvent(events, name) {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    if (events[index] && events[index].event === name) return events[index];
  }
  return null;
}

/* --- uPlot line charts --------------------------------------------------- */
const SVG_NS = "http://www.w3.org/2000/svg";
function svgNode(name, attrs) {
  const node = document.createElementNS(SVG_NS, name);
  Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, String(value)));
  return node;
}
function chartColumns(series) {
  const xs = [];
  const seen = new Set();
  series.forEach((item) => item.points.forEach((point) => {
    if (!seen.has(point.x)) { seen.add(point.x); xs.push(point.x); }
  }));
  xs.sort((left, right) => left - right);
  const position = new Map();
  xs.forEach((x, index) => position.set(x, index));
  const columns = series.map((item) => {
    const column = new Array(xs.length).fill(null);
    item.points.forEach((point) => {
      const index = position.get(point.x);
      if (index !== undefined && Number.isFinite(point.y)) column[index] = point.y;
    });
    return column;
  });
  return [xs, ...columns];
}
function chartTooltip(host, tip, series, options) {
  return (u) => {
    const idx = u.cursor.idx;
    if (idx === null || idx === undefined || u.cursor.left < 0 || u.cursor.top < 0) {
      tip.style.display = "none";
      return;
    }
    const head = el("div", "tip-x", options && options.xLabel
      ? options.xLabel(u.data[0][idx], idx)
      : "episode " + fmtInt(u.data[0][idx]));
    const rows = [head];
    series.forEach((item, index) => {
      const value = u.data[index + 1][idx];
      if (value === null || value === undefined || !Number.isFinite(value)) return;
      const row = el("div", "tip-row");
      const swatch = el("span", "swatch");
      swatch.style.background = item.color || PALETTE[index % PALETTE.length];
      row.append(
        swatch,
        el("span", "tip-label", item.label),
        el("b", null, options.percent ? pct(value, 1) : fmt(value, options.digits))
      );
      rows.push(row);
    });
    tip.replaceChildren(...rows);
    tip.style.display = "block";
    const x = u.cursor.left + u.bbox.left;
    const y = u.cursor.top + u.bbox.top;
    let left = x + 14;
    if (left + tip.offsetWidth > host.clientWidth) left = x - tip.offsetWidth - 14;
    tip.style.left = Math.max(0, left) + "px";
    tip.style.top = Math.max(0, y + 10) + "px";
  };
}
function chartTools(host, u, xs) {
  const card = host.closest(".card");
  if (!card || !xs.length) return;
  let tools = card.querySelector('.chart-tools[data-chart="' + host.id + '"]');
  if (!tools) {
    const head = card.querySelector(".card-head");
    if (!head) return;
    tools = el("div", "chart-tools");
    tools.dataset.chart = host.id;
    head.append(tools);
  }
  tools.replaceChildren();
  const add = (label, handler) => {
    const button = el("button", null, label);
    button.type = "button";
    button.addEventListener("click", handler);
    tools.append(button);
  };
  add("reset", () => {
    const entry = charts.get(host.id);
    if (entry) entry.range = null;
    u.setScale("x", {min: xs[0], max: xs[xs.length - 1]});
  });
  [50, 200].forEach((count) => {
    if (xs.length <= count) return;
    add("last " + count + " pts", () => {
      const entry = charts.get(host.id);
      if (entry) entry.range = {min: xs[xs.length - count], max: xs[xs.length - 1]};
      u.setScale("x", {min: xs[xs.length - count], max: xs[xs.length - 1]});
    });
  });
}
function renderLineChart(host, series, opts) {
  const options = opts || {};
  const usable = series.filter((item) => item.points && item.points.length);
  let entry = charts.get(host.id);
  if (!usable.length) {
    if (entry) {
      entry.u.destroy();
      charts.delete(host.id);
      const card = host.closest(".card");
      const stale = card && card.querySelector('.chart-tools[data-chart="' + host.id + '"]');
      if (stale) stale.remove();
    }
    host.replaceChildren(el("div", "empty", "No data yet."));
    return;
  }
  const data = chartColumns(usable);
  const signature = JSON.stringify(usable.map((item) => [item.label, item.color]));
  if (entry && entry.signature === signature) {
    entry.u.setData(data);
    if (entry.range) entry.u.setScale("x", entry.range);
    chartTools(host, entry.u, data[0]);
    return;
  }
  if (entry) entry.u.destroy();
  host.replaceChildren();
  const height = options.height || 180;
  const width = Math.max(host.clientWidth || 520, 280);
  const yScale = {};
  if (options.yMin !== undefined || options.yMax !== undefined) {
    yScale.range = [
      options.yMin === undefined ? null : options.yMin,
      options.yMax === undefined ? null : options.yMax
    ];
  }
  const xScale = {time: false};
  if (data[0].length === 1) {
    xScale.range = [data[0][0] - 0.5, data[0][0] + 0.5];
  }
  const tip = el("div", "chart-tip");
  tip.style.display = "none";
  const wrap = el("div", "uplot-host");
  host.append(tip, wrap);
  const u = new uPlot({
    width,
    height,
    scales: {x: xScale, y: yScale},
    legend: {show: false},
    cursor: {
      drag: {x: true, y: false, setScale: true, dist: 0, uni: null},
      focus: {prox: 24}
    },
    series: [
      {},
      ...usable.map((item, index) => ({
        label: item.label,
        stroke: item.color || PALETTE[index % PALETTE.length],
        width: 1.8,
        spanGaps: false,
        points: {show: data[0].length <= 2, size: 5}
      }))
    ],
    axes: [
      {
        stroke: "#687079", font: "10px system-ui", size: 24,
        incrs: [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
        grid: {stroke: "#e7eaee", width: 1}, ticks: {stroke: "#dfe3e8", width: 1}
      },
      {
        stroke: "#687079", font: "10px system-ui", size: 46,
        grid: {stroke: "#e7eaee", width: 1}, ticks: {stroke: "#dfe3e8", width: 1}
      }
    ],
    hooks: {setCursor: [chartTooltip(host, tip, usable, options)]}
  }, data, wrap);
  u.over.addEventListener("mousedown", () => { ui.dragging = true; });
  u.over.addEventListener("mouseup", () => {
    setTimeout(() => {
      const current = charts.get(host.id);
      if (!current) return;
      const min = u.scales.x.min;
      const max = u.scales.x.max;
      if (Number.isFinite(min) && Number.isFinite(max)) {
        current.range = {min, max};
      }
    }, 0);
  });
  u.over.addEventListener("wheel", (event) => {
    event.preventDefault();
    const scale = u.scales.x;
    if (!scale || scale.min === undefined || scale.max === undefined) return;
    const span = scale.max - scale.min;
    if (!Number.isFinite(span) || span <= 0) return;
    const rect = u.over.getBoundingClientRect();
    const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / Math.max(1, rect.width)));
    const anchor = scale.min + span * fraction;
    const factor = event.deltaY > 0 ? 1.25 : 0.8;
    let next = span * factor;
    let min = anchor - next * fraction;
    let max = min + next;
    const dataMin = data[0][0];
    const dataMax = data[0][data[0].length - 1];
    if (min < dataMin) { min = dataMin; max = Math.min(dataMax, min + next); }
    if (max > dataMax) { max = dataMax; min = Math.max(dataMin, max - next); }
    if (max - min <= 0) return;
    const entry = charts.get(host.id);
    if (entry) entry.range = {min, max};
    u.setScale("x", {min, max});
  }, {passive: false});
  charts.set(host.id, {u, signature, height});
  chartTools(host, u, data[0]);
  const legend = el("div", "legend");
  usable.forEach((item, index) => {
    const line = el("span");
    const swatch = el("span", "swatch");
    swatch.style.background = item.color || PALETTE[index % PALETTE.length];
    line.append(swatch, document.createTextNode(item.label));
    legend.append(line);
  });
  host.append(legend);
}
function resizeCharts() {
  charts.forEach((entry, id) => {
    const host = byId(id);
    if (!host) return;
    const width = Math.max(host.clientWidth || 520, 280);
    if (entry.u.width !== width) entry.u.setSize({width, height: entry.height});
  });
}

/* --- SVG column chart ---------------------------------------------------- */
function renderColumns(host, items, opts) {
  const options = opts || {};
  host.replaceChildren();
  if (!items.length) {
    host.append(el("div", "empty", "No data yet."));
    return;
  }
  const width = Math.max(host.clientWidth || 520, 280);
  const height = options.height || 170;
  const pad = {left: 34, right: 8, top: 10, bottom: 28};
  const maxValue = Math.max(1, ...items.map((item) => Number(item.value) || 0));
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const slot = plotWidth / items.length;
  const barWidth = Math.min(80, Math.max(4, slot * 0.62));
  const svg = svgNode("svg", {
    viewBox: "0 0 " + width + " " + height,
    role: "img",
    "aria-label": options.label || "bar chart"
  });
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = (maxValue * tick) / 4;
    const y = pad.top + plotHeight - (value / maxValue) * plotHeight;
    svg.append(svgNode("line", {
      x1: pad.left, x2: width - pad.right, y1: y, y2: y,
      stroke: "#e7eaee", "stroke-width": 1
    }));
    const label = svgNode("text", {
      x: pad.left - 5, y: y + 3, "text-anchor": "end",
      "font-size": 10, fill: "#687079"
    });
    label.textContent = fmtInt(value);
    svg.append(label);
  }
  items.forEach((item, index) => {
    const value = Number(item.value) || 0;
    const x = pad.left + slot * index + (slot - barWidth) / 2;
    const barHeight = maxValue ? (value / maxValue) * plotHeight : 0;
    const rect = svgNode("rect", {
      x: x, y: pad.top + plotHeight - barHeight,
      width: barWidth, height: Math.max(0, barHeight),
      fill: options.color || "#2f64d6"
    });
    const title = svgNode("title", {});
    title.textContent = item.label + ": " + fmtInt(value);
    rect.append(title);
    svg.append(rect);
    const label = svgNode("text", {
      x: x + barWidth / 2, y: height - 8,
      "text-anchor": "middle", "font-size": 10, fill: "#687079"
    });
    label.textContent = item.label;
    svg.append(label);
    if (barHeight > 18) {
      const valueLabel = svgNode("text", {
        x: x + barWidth / 2, y: pad.top + plotHeight - barHeight - 4,
        "text-anchor": "middle", "font-size": 10, fill: "#1d2329"
      });
      valueLabel.textContent = fmtInt(value);
      svg.append(valueLabel);
    }
  });
  host.append(svg);
}

function renderBars(host, items) {
  host.replaceChildren();
  if (!items.length) {
    host.append(el("div", "empty", "No data yet."));
    return;
  }
  const maxValue = Math.max(1, ...items.map((item) => Number(item.value) || 0));
  const list = el("div", "bars");
  items.forEach((item) => {
    const row = el("div", "bar-row");
    row.title = item.label + ": " + fmtInt(item.value);
    const label = el("span", "bar-label", item.label);
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill");
    fill.style.width = ((Number(item.value) || 0) / maxValue * 100).toFixed(1) + "%";
    track.append(fill);
    const value = el("span", "bar-value", fmtInt(item.value));
    row.append(label, track, value);
    list.append(row);
  });
  host.append(list);
}

/* --- page sections ------------------------------------------------------- */
function kpi(label, value, sub) {
  const node = el("div", "kpi");
  const middle = el("div", "value");
  if (value instanceof Node) middle.append(value);
  else middle.textContent = value === null || value === undefined ? "–" : String(value);
  node.append(el("div", "label", label), middle, el("div", "sub", sub || ""));
  return node;
}

function renderKpis(data) {
  const host = byId("kpis");
  host.replaceChildren();
  const summary = data.summary || {};
  const totals = data.counts || {};
  const latest = ui.latestRow || {};
  const lastEval = (summary.eval_history && summary.eval_history.length)
    ? summary.eval_history[summary.eval_history.length - 1]
    : latestEvent(ui.events, "eval");
  const fresh = summary.fresh || {};
  const episodes = num(totals.episodes) !== null ? totals.episodes : summary.episodes_run;
  const wins = num(totals.wins) !== null ? totals.wins : summary.wins;
  const winRate = (num(wins) !== null && num(episodes)) ? Number(wins) / Number(episodes) : null;
  const freshRate = num(fresh.episodes) ? Number(fresh.wins || 0) / Number(fresh.episodes) : null;
  const epsilon = num(latest.epsilon) !== null ? latest.epsilon : summary.epsilon;
  const replay = num(latest.replay) !== null ? latest.replay : summary.replay_size;
  const steps = num(latest.training_steps) !== null ? latest.training_steps : summary.training_steps;
  const throughput = num(totals.episodes_per_hour_20) !== null
    ? totals.episodes_per_hour_20
    : totals.episodes_per_hour;
  host.append(
    kpi("Episodes", fmtInt(episodes), "failures " + fmtInt(summary.failures)),
    kpi(
      "Episodes / hour",
      fmt(throughput, 1),
      "overall " + fmt(totals.episodes_per_hour, 1)
        + " · 15m " + fmt(totals.episodes_per_hour_15m, 1)
    ),
    kpi("Wins", fmtInt(wins), "win rate " + pct(winRate)),
    kpi("Mean final ante", fmt(totals.mean_final_ante), "cumulative"),
    kpi("Fresh win rate", pct(freshRate), fmtInt(fresh.wins) + " / " + fmtInt(fresh.episodes)),
    kpi("Epsilon", fmt(epsilon, 3), "exploration"),
    kpi("Replay", fmtInt(replay), "transitions"),
    kpi("Training steps", fmtInt(steps), "gradient updates"),
    kpi(
      "Last eval",
      lastEval ? fmtInt(lastEval.wins) + "/" + fmtInt(lastEval.episodes) : "–",
      lastEval ? (lastEval.trigger || lastEval.kind || "eval") + " · mean ante " + fmt(lastEval.mean_final_ante) : "not run yet"
    )
  );
}

function renderHeader(data) {
  byId("run-dir").textContent = data.run_dir || "–";
  const status = data.status || {};
  const pill = byId("run-status");
  pill.textContent = status.state || "unknown";
  pill.className = "pill " + (status.state || "");
  let updated = "no data";
  if (status.updated_at) {
    const moment = new Date(status.updated_at);
    updated = "updated " + moment.toLocaleString();
    if (num(status.age_s) !== null) updated += " · " + ageText(status.age_s) + " ago";
  }
  byId("last-update").textContent = updated;
}

function winValue(row) {
  if (row.win === true) return 1;
  if (row.win === false) return 0;
  return NaN;
}
function metricValue(row, key) {
  const number = num(resolvePath(row, key));
  return number === null ? NaN : number;
}
function seriesFor(rows, getter) {
  const points = [];
  rows.forEach((row, index) => {
    const value = getter(row, index);
    if (Number.isFinite(value)) {
      points.push({x: episodeNumber(row, index), y: value});
    }
  });
  return points;
}
function rollingFor(rows, getter, window) {
  const values = [];
  const points = [];
  rows.forEach((row, index) => {
    const value = getter(row, index);
    if (!Number.isFinite(value)) return;
    values.push(value);
    if (values.length > window) values.shift();
    const sum = values.reduce((total, item) => total + item, 0);
    points.push({x: episodeNumber(row, index), y: sum / values.length});
  });
  return points;
}

function pointsOf(tag) {
  const entry = ui.series[tag];
  if (!entry || !Array.isArray(entry.points)) return [];
  return entry.points.map((pair) => ({x: pair[0], y: pair[1]}));
}
function renderCharts(data) {
  renderLineChart(byId("chart-win"), [
    {label: "last 20", color: PALETTE[0], points: pointsOf("win-20")},
    {label: "last 50", color: PALETTE[1], points: pointsOf("win-50")}
  ], {percent: true, yMin: 0, yMax: 1, height: 170, label: "rolling win rate"});

  renderLineChart(byId("chart-ante"), [
    {label: "last 20", color: PALETTE[0], points: pointsOf("ante-20")},
    {label: "last 50", color: PALETTE[1], points: pointsOf("ante-50")}
  ], {yMin: 0, height: 170, label: "rolling mean final ante"});

  renderLineChart(byId("chart-reward"), [
    {label: "episode reward", color: PALETTE[0], points: pointsOf("reward")},
    {label: "rolling 20", color: PALETTE[2], points: pointsOf("reward-20")}
  ], {height: 170, label: "reward"});

  renderLineChart(byId("chart-epsilon"), [
    {label: "epsilon", color: PALETTE[0], points: pointsOf("epsilon")}
  ], {yMin: 0, yMax: 1, height: 170, label: "epsilon"});

  renderLineChart(byId("chart-throughput"), [
    {label: "episodes / hour", color: PALETTE[0], points: pointsOf("throughput")}
  ], {yMin: 0, height: 170, label: "episodes per hour", digits: 1});

  const latest = ui.latestRow || {};
  const counts = latest.action_counts && typeof latest.action_counts === "object"
    ? latest.action_counts : null;
  const actionItems = counts ? Object.entries(counts)
    .map(([key, value]) => ({label: key, value: Number(value) || 0}))
    .sort((left, right) => right.value - left.value)
    .slice(0, 14) : [];
  renderBars(byId("chart-actions"), actionItems);

  const histogram = latest.ante_histogram && typeof latest.ante_histogram === "object"
    ? latest.ante_histogram : {};
  const anteItems = Object.entries(histogram)
    .map(([key, value]) => ({label: key, value: Number(value) || 0}))
    .sort((left, right) => Number(left.label) - Number(right.label));
  renderColumns(byId("chart-histogram"), anteItems, {label: "final ante histogram"});

  renderMetricChart();
}

function labelForMetric(catalog, key) {
  const entry = catalog.find((item) => item.key === key);
  return entry ? entry.label : key;
}
function ensureSelectedMetrics(catalog) {
  const available = new Set(catalog.map((entry) => entry.key));
  ui.metrics = ui.metrics.filter((key) => available.has(key));
  if (ui.metrics.length) return;
  DEFAULT_METRICS.forEach((family) => {
    if (ui.metrics.length >= 4) return;
    const key = family.find(
      (candidate) => available.has(candidate) && !ui.metrics.includes(candidate)
    );
    if (key) ui.metrics.push(key);
  });
}
function metricFamily(key) {
  const dot = key.indexOf(".");
  if (dot === -1) return "other";
  return key.slice(0, dot);
}
function rebuildMetricPicker(catalog) {
  const select = byId("metric-select");
  const previous = select.value;
  select.replaceChildren();
  const groups = new Map();
  catalog.forEach((entry) => {
    const family = metricFamily(entry.key);
    if (!groups.has(family)) groups.set(family, []);
    groups.get(family).push(entry);
  });
  [...groups.keys()].sort().forEach((family) => {
    const group = document.createElement("optgroup");
    group.label = family;
    groups.get(family).sort((left, right) => left.key.localeCompare(right.key)).forEach((entry) => {
      const option = el("option", null, entry.label);
      option.value = entry.key;
      option.title = entry.key;
      group.append(option);
    });
    select.append(group);
  });
  if (previous && catalog.some((entry) => entry.key === previous)) select.value = previous;
}
function renderMetricChips(catalog) {
  const host = byId("metric-chips");
  host.replaceChildren();
  ui.metrics.forEach((key, index) => {
    const chip = el("span", "chip");
    const swatch = el("span", "swatch");
    swatch.style.background = PALETTE[index % PALETTE.length];
    const label = el("span", null, labelForMetric(catalog, key));
    const remove = el("button", null, "×");
    remove.type = "button";
    remove.title = "Remove " + key;
    remove.addEventListener("click", () => {
      ui.metrics = ui.metrics.filter((item) => item !== key);
      renderMetricChips(ui.catalog);
      renderMetricChart();
    });
    chip.append(swatch, label, remove);
    host.append(chip);
  });
}
function renderMetricChart() {
  const catalog = ui.catalog || [];
  ensureSelectedMetrics(catalog);
  const host = byId("chart-metrics");
  if (!ui.metrics.length) {
    const entry = charts.get("chart-metrics");
    if (entry) { entry.u.destroy(); charts.delete("chart-metrics"); }
    const card = host.closest(".card");
    const tools = card && card.querySelector('.chart-tools[data-chart="chart-metrics"]');
    if (tools) tools.remove();
    host.replaceChildren(el("div", "empty", "No training metrics yet — waiting for the first gradient step."));
    return;
  }
  const series = ui.metrics.map((key, index) => ({
    label: labelForMetric(catalog, key),
    color: PALETTE[index % PALETTE.length],
    points: pointsOf("metric:" + key)
  })).filter((item) => item.points.length);
  if (!series.length) {
    host.replaceChildren(el("div", "empty", "Loading metric series…"));
    return;
  }
  renderLineChart(host, series, {height: 220, label: "training metrics"});
}

function eventRunKey(event) {
  const seed = num(event.seed);
  const episode = num(event.episode);
  return (seed === null ? "-" : String(seed)) + ":" + (episode === null ? "-" : String(episode));
}
function decisionMargin(event) {
  const micro = event.micro_context;
  if (!micro || !micro.last_blind) return null;
  return num(micro.last_blind.margin);
}
function statusBadge(run) {
  if (run.status === "live") return el("span", "badge live", "live");
  if (run.win === true) return el("span", "badge win", "win");
  if (run.end_reason === "step_cap" || run.end_reason === "skip") {
    return el("span", "badge skip", run.end_reason === "skip" ? "skip" : "cap");
  }
  const badge = el("span", "badge loss", "end");
  if (run.final_ante !== null && run.final_ante !== undefined) {
    badge.textContent = "end · " + run.final_ante;
    badge.title = "final ante " + run.final_ante;
  }
  return badge;
}
function renderRuns() {
  const runs = ui.runs || [];
  const body = byId("run-rows");
  body.replaceChildren();
  byId("runs-meta").textContent = runs.length
    ? runs.length + " recent · double-click to inspect"
    : "no run events yet";
  if (!runs.length) {
    const row = el("tr");
    const cell = el("td", "muted", "No decision or episode events yet.");
    cell.colSpan = 10;
    row.append(cell);
    body.append(row);
    return;
  }
  if (!ui.selectedRun || !runs.some((run) => run.key === ui.selectedRun)) {
    ui.selectedRun = runs[0].key;
  }
  runs.forEach((run) => {
    const row = el("tr", run.key === ui.selectedRun ? "selected" : null);
    row.addEventListener("click", () => {
      ui.selectedRun = run.key;
      ui.runDecisions = [];
      setHash({run: run.key});
      body.querySelectorAll("tr").forEach((candidate) => {
        candidate.classList.toggle("selected", candidate === row);
      });
      renderSelectedRun();
      renderEvents();
      if (run.episode !== null && run.episode !== undefined) {
        loadRunDecisions(run.episode);
      }
    });
    if (run.episode !== null && run.episode !== undefined) {
      row.dataset.episode = String(run.episode);
    }
    row.append(el("td", "num", run.seed === null ? "–" : run.seed));
    row.append(el("td", "num", run.episode === null ? "–" : run.episode));
    const status = el("td");
    status.append(statusBadge(run));
    row.append(status);
    row.append(el("td", null, run.stage || "–"));
    row.append(el("td", "num", run.ante === null ? "–" : run.ante));
    row.append(el("td", null, run.blind || run.next_blind || "–"));
    row.append(el("td", "num", fmtInt(run.decisions)));
    row.append(el("td", null, run.last_action || "–"));
    row.append(el("td", "num", fmt(run.money, 0)));
    row.append(el("td", "num", relativeAge(run.updated_at)));
    body.append(row);
  });
}
function renderDecisionBody(host, decision) {
  host.className = "decision-body";
  host.replaceChildren();
  const facts = el("div", "facts");
  const addFact = (key, value) => {
    const node = el("div", "fact");
    node.append(el("div", "k", key), el("div", "v", value));
    facts.append(node);
  };
  addFact("stage", String(decision.stage || "–"));
  addFact("ante", String(decision.ante === undefined ? "–" : decision.ante));
  addFact("blind", decision.blind || "–");
  addFact("next blind", decision.next_blind || "–");
  addFact("money", fmt(decision.money, 0));
  addFact("hands / discards", fmt(decision.hands_left, 0) + " / " + fmt(decision.discards_left, 0));
  addFact("q head", String(decision.q_head || "–"));
  addFact("exploration", decision.exploration ? (decision.exploration_branch || "yes") : "greedy");
  host.append(facts);

  const micro = decision.micro_context || {};
  const last = micro.last_blind;
  if (last) {
    const line = el("div", "micro-line");
    const badge = last.cleared === true
      ? el("span", "badge win", "cleared")
      : el("span", "badge loss", "failed");
    line.append(
      badge,
      document.createTextNode(
        " last blind " + (last.blind || "?") + " @ ante " + (last.ante === undefined ? "?" : last.ante)
        + " · p_clear " + pct(last.p_clear)
        + " · expected cash " + fmt(last.expected_cash, 1)
        + " · est. margin " + fmt(last.margin, 0)
        + " over target " + fmt(decision.target, 0)
      )
    );
    host.append(line);
  } else {
    host.append(el("div", "micro-line muted",
      "No blind completed yet in this run. Macro decisions only fire outside a blind, so live score is not visible here."));
  }

  const keys = Array.isArray(decision.legal_actions) ? decision.legal_actions : [];
  const values = Array.isArray(decision.q_values) ? decision.q_values : [];
  const table = el("table", "legal-table");
  const thead = el("thead");
  const headRow = el("tr");
  ["#", "legal action", decision.q_head === "win" ? "p(win)" : "Q value", ""].forEach(
    (label) => headRow.append(el("th", null, label))
  );
  thead.append(headRow);
  const tbody = el("tbody");
  keys.forEach((key, index) => {
    const row = el("tr", index === decision.chosen ? "chosen" : null);
    row.append(el("td", "num", index));
    row.append(el("td", "key", key === null ? "–" : key));
    const value = num(values[index]);
    let text = "–";
    if (value !== null) {
      text = decision.q_head === "win"
        ? pct(1 / (1 + Math.exp(-value)), 1)
        : fmt(value, 4);
    }
    row.append(el("td", "num q", text));
    const cell = el("td");
    if (index === decision.chosen) cell.append(el("span", "badge explore", "chosen"));
    row.append(cell);
    tbody.append(row);
  });
  table.append(thead, tbody);
  if (keys.length) {
    host.append(table);
  } else {
    host.append(el("div", "muted", "No legal action list in this event."));
  }
}
function renderSelectedRun() {
  const body = byId("decision-body");
  const meta = byId("decision-meta");
  const trailHost = byId("run-trail");
  trailHost.replaceChildren();
  const key = ui.selectedRun;
  const run = (ui.runs || []).find((item) => item.key === key);
  if (!key || !run) {
    body.className = "decision-body muted";
    body.textContent = "Select a run.";
    meta.textContent = "";
    return;
  }
  meta.textContent = "seed " + (run.seed === null ? "–" : run.seed)
    + " · episode " + (run.episode === null ? "–" : run.episode)
    + " · " + run.decisions + " decisions";
  const decisions = ui.runDecisions || [];
  const latest = decisions.length ? decisions[decisions.length - 1] : null;
  if (!latest) {
    body.className = "decision-body muted";
    body.textContent = ui.runDecisionsLoading
      ? "Loading decisions…"
      : "No decisions loaded for this run yet.";
  } else {
    renderDecisionBody(body, latest);
  }
  const trail = decisions.slice(-10).reverse();
  if (!trail.length) return;
  const table = el("table");
  const head = el("tr");
  ["time", "stage", "action"].forEach((label) => head.append(el("th", null, label)));
  const thead = el("thead");
  thead.append(head);
  const tbody = el("tbody");
  trail.forEach((event) => {
    const row = el("tr");
    row.append(el("td", "muted", clock(event.ts)));
    row.append(el("td", null, event.stage || "–"));
    row.append(el("td", "key", event.chosen_key || "–"));
    tbody.append(row);
  });
  table.append(thead, tbody);
  trailHost.append(el("h3", null, "Recent decisions"), table);
}

function eventDetail(event) {
  if (event.event === "decision") {
    const parts = [];
    if (event.chosen_key) parts.push(event.chosen_key);
    const margin = decisionMargin(event);
    if (margin !== null) parts.push("last margin " + fmt(margin, 0));
    if (event.target !== undefined) parts.push("target " + fmt(event.target, 0));
    if (event.money !== undefined) parts.push("$" + fmt(event.money, 0));
    if (event.exploration) parts.push(event.exploration_branch || "explore");
    return parts.join(" · ");
  }
  if (event.event === "episode") {
    if (event.failed) return event.error || "failed";
    return "ante " + fmt(event.final_ante, 0) + " · reward " + fmt(event.reward_sum)
      + " · " + (event.win ? "win" : "loss");
  }
  if (event.event === "train_step") {
    return "loss " + fmt(event.loss, 4) + " · replay " + fmtInt(event.replay);
  }
  if (event.event === "eval") {
    return fmtInt(event.wins) + "/" + fmtInt(event.episodes) + " wins · ante " + fmt(event.mean_final_ante);
  }
  if (event.event === "error") return event.error || "error";
  if (event.event === "run_start") return event.fresh ? "fresh run" : "resumed run";
  return "";
}

function renderEvents() {
  let events = [...(ui.decisions || []), ...(ui.events || [])]
    .sort((left, right) => (num(left.ts) || 0) - (num(right.ts) || 0));
  if (ui.eventSelectedOnly && ui.selectedRun) {
    events = events.filter((event) => eventRunKey(event) === ui.selectedRun);
  }
  events = events.slice(-80).reverse();
  const body = byId("event-rows");
  body.replaceChildren();
  byId("event-count").textContent = events.length + " shown";
  events.forEach((event) => {
    const row = el("tr");
    row.append(el("td", "muted", clock(event.ts)));
    row.append(el("td", null, String(event.event || "–")));
    row.append(el("td", "num", event.episode === undefined || event.episode === null ? "–" : event.episode));
    row.append(el("td", null, event.stage || "–"));
    row.append(el("td", "detail", eventDetail(event)));
    const margin = decisionMargin(event);
    row.append(el("td", "num", margin === null ? "–" : fmt(margin, 0)));
    body.append(row);
  });
}

function trainCell(value, digits, step) {
  const cell = el("td", "num", value === null ? "–" : fmt(value, digits));
  if (value !== null && step !== null) {
    cell.title = "latest training values as of gradient step " + fmtInt(step);
  }
  return cell;
}
function renderEpisodes() {
  const source = (ui.episodes || []).filter((row) => row.failed !== true);
  const carry = {loss: null, qret: null, qwin: null, step: null};
  const decorated = [...source].reverse().map((row) => {
    const step = num(row.training_steps);
    let loss = metricValue(row, "train_loss");
    if (!Number.isFinite(loss)) loss = metricValue(row, "loss");
    let qret = metricValue(row, "train_q_return_loss");
    if (!Number.isFinite(qret)) qret = metricValue(row, "q_return_loss");
    let qwin = metricValue(row, "train_q_win_prob");
    if (!Number.isFinite(qwin)) qwin = metricValue(row, "q_win_prob");
    if (Number.isFinite(loss)) carry.loss = loss;
    if (Number.isFinite(qret)) carry.qret = qret;
    if (Number.isFinite(qwin)) carry.qwin = qwin;
    if (step !== null) carry.step = step;
    const trained = step !== null && step > 0;
    return {
      row,
      step,
      trained,
      loss: Number.isFinite(loss) ? loss : (trained ? carry.loss : null),
      qret: Number.isFinite(qret) ? qret : (trained ? carry.qret : null),
      qwin: Number.isFinite(qwin) ? qwin : (trained ? carry.qwin : null),
      asOf: carry.step
    };
  });
  const rows = decorated.slice().reverse();
  const body = byId("episode-rows");
  body.replaceChildren();
  const total = num(ui.episodeTotal) || 0;
  const offset = num(ui.episodeOffset) || 0;
  byId("ep-range").textContent = total
    ? (offset + 1) + "–" + Math.min(offset + rows.length, total) + " of " + total
    : "0 episodes";
  byId("ep-prev").disabled = offset <= 0;
  byId("ep-next").disabled = offset + ui.episodeLimit >= total;
  rows.forEach((item) => {
    const row = item.row;
    const line = el("tr");
    if (row.episode !== undefined && row.episode !== null) {
      line.dataset.episode = String(row.episode);
    }
    line.append(el("td", "num", row.episode === undefined ? "–" : row.episode));
    line.append(el("td", "num", row.seed === undefined || row.seed === null ? "–" : row.seed));
    const resultCell = el("td");
    const endReason = resolvePath(row, "extra.end_reason");
    if (row.win === true) {
      resultCell.append(el("span", "badge win", "win"));
    } else if (endReason === "step_cap" || endReason === "skip") {
      resultCell.append(el("span", "badge skip", endReason === "skip" ? "skip" : "cap"));
    } else {
      resultCell.append(el("span", "badge loss", "end"));
    }
    line.append(resultCell);
    line.append(el("td", "num", fmtInt(row.final_ante)));
    line.append(el("td", "num", fmtInt(row.steps)));
    line.append(el("td", "num", fmt(row.reward_sum)));
    line.append(el("td", "num", item.step === null ? "–" : (item.step === 0 ? "warmup" : fmtInt(item.step))));
    if (!item.trained) {
      const cell = el("td", "muted", "warmup · no gradient steps yet");
      cell.colSpan = 3;
      line.append(cell);
    } else {
      line.append(trainCell(item.loss, 4, item.asOf));
      line.append(trainCell(item.qret, 4, item.asOf));
      line.append(trainCell(item.qwin, 3, item.asOf));
    }
    line.append(el("td", "num", fmt(row.epsilon, 3)));
    line.append(el("td", null, row.fixture ? "yes" : ""));
    body.append(line);
  });
  if (!rows.length) {
    const row = el("tr");
    const cell = el("td", "muted", "No episodes yet.");
    cell.colSpan = 12;
    row.append(cell);
    body.append(row);
  }
}

function renderBlindResults() {
  const host = byId("blind-table");
  const rows = ui.blindSummary || [];
  if (!rows.length) {
    host.replaceChildren(el("div", "empty", "No blind outcomes yet."));
    return;
  }
  const table = el("table");
  const thead = el("thead");
  const head = el("tr");
  ["ante", "cleared", "rate", "p_clear", "cash"].forEach(
    (label, index) => head.append(el("th", index ? "num" : null, label))
  );
  thead.append(head);
  const tbody = el("tbody");
  rows.forEach((item) => {
    const total = num(item.total) || 0;
    const cleared = num(item.cleared) || 0;
    const row = el("tr");
    row.append(el("td", "num", item.ante === null ? "?" : item.ante));
    row.append(el("td", "num", cleared + "/" + total));
    row.append(el("td", "num", pct(total ? cleared / total : null, 0)));
    row.append(el("td", "num", pct(item.p_clear, 0)));
    row.append(el("td", "num", fmt(item.cash, 1)));
    tbody.append(row);
  });
  table.append(thead, tbody);
  host.replaceChildren(table);
}

/* --- items tab ----------------------------------------------------------- */
function titleCase(text) {
  return String(text || "").replace(/\b\w/g, (letter) => letter.toUpperCase());
}
function packLabel(key) {
  const parts = String(key || "").split("_").filter(Boolean);
  if (parts[0] === "p") parts.shift();
  const size = parts.length > 1 ? parts.pop() : "normal";
  const kind = titleCase(parts.join(" "));
  const suffix = size && size !== "normal" ? " · " + size : "";
  return kind + " Pack" + suffix;
}
function itemLabel(item) {
  if (!item) return "?";
  if (item.kind === "pack" && item.key) return packLabel(item.key);
  return item.name || item.key || "?";
}
function renderItemKpis() {
  const host = byId("items-kpis");
  host.replaceChildren();
  const summary = ui.itemSummary || {};
  const spend = num(summary.spend) || 0;
  const recovered = num(summary.recovered) || 0;
  host.append(
    kpi("Offers", fmtInt(summary.offers), "seen in shops and packs"),
    kpi("Bought", fmtInt(summary.bought), "conversion " + pct(summary.conversion, 0)),
    kpi("Gold spent", fmt(spend, 1), "purchases"),
    kpi("Gold recovered", fmt(recovered, 1), "sales"),
    kpi("Net spend", fmt(spend - recovered, 1), "spent minus recovered"),
    kpi("Sold", fmtInt(summary.sold), "items sold"),
    kpi("Used", fmtInt(summary.used), "consumables played"),
    kpi("Picked", fmtInt(summary.picked), "pack cards")
  );
}
function renderItemTable() {
  const host = byId("item-table");
  const search = (ui.itemSearch || "").trim().toLowerCase();
  const rows = (ui.itemRows || []).filter((item) => {
    if (!search) return true;
    return (
      itemLabel(item).toLowerCase().includes(search) ||
      String(item.key || "").toLowerCase().includes(search)
    );
  });
  if (!rows.length) {
    host.replaceChildren(el("div", "empty", "No item data yet."));
    return;
  }
  const table = el("table", "item-table");
  const thead = el("thead");
  const head = el("tr");
  [
    "item", "kind", "offered", "bought", "buy %", "sold", "sold/bought",
    "used", "picked", "hold", "owned ep", "win % bought", "win % owned",
    "lift", "mean ante", "price"
  ].forEach((label, index) => {
    head.append(el("th", index > 1 ? "num" : null, label));
  });
  thead.append(head);
  const tbody = el("tbody");
  rows.slice(0, 300).forEach((item) => {
    const row = el(
      "tr",
      ui.itemSelection &&
        ui.itemSelection.kind === item.kind &&
        ui.itemSelection.key === item.key
        ? "selected"
        : null
    );
    row.addEventListener("click", () => loadItemDetail(item.kind, item.key));
    const nameCell = el("td", "name", itemLabel(item));
    nameCell.title = item.key || item.name;
    row.append(nameCell);
    row.append(el("td", null, item.kind || "–"));
    row.append(el("td", "num", fmtInt(item.offered)));
    row.append(el("td", "num", fmtInt(item.bought)));
    row.append(el("td", "num", pct(item.buy_rate, 0)));
    row.append(el("td", "num", fmtInt(item.sold)));
    row.append(el("td", "num", pct(item.sold_after_buy, 0)));
    row.append(el("td", "num", fmtInt(item.used)));
    row.append(el("td", "num", fmtInt(item.picked)));
    row.append(el("td", "num", fmt(item.median_hold, 0)));
    row.append(el("td", "num", pct(item.owned_share, 0)));
    row.append(el("td", "num", pct(item.win_rate_bought, 1)));
    row.append(el("td", "num", pct(item.win_rate_owned, 1)));
    row.append(el("td", "num", item.win_lift === null ? "–" : (item.win_lift >= 0 ? "+" : "") + pct(item.win_lift, 1)));
    row.append(el("td", "num", fmt(item.mean_ante_owned, 2)));
    row.append(el("td", "num", fmt(item.mean_price, 1)));
    tbody.append(row);
  });
  table.append(thead, tbody);
  host.replaceChildren(table);
}
function renderItemOfferBars() {
  const host = byId("chart-item-offers");
  host.replaceChildren();
  const rows = (ui.itemRows || [])
    .filter((item) => item.offered > 0)
    .slice()
    .sort((left, right) => right.offered - left.offered)
    .slice(0, 12);
  if (!rows.length) {
    host.append(el("div", "empty", "No offers yet."));
    return;
  }
  const max = Math.max(1, ...rows.map((item) => item.offered));
  const list = el("div", "item-bars");
  rows.forEach((item) => {
    const line = el("div", "item-bar-row");
    const label = el("span", "item-bar-label", itemLabel(item));
    label.title = item.key || item.name;
    const track = el("div", "item-bar-track");
    const offered = el("span", "offered");
    offered.style.width = (item.offered / max) * 100 + "%";
    const bought = el("span", "bought");
    bought.style.width = (item.bought / max) * 100 + "%";
    track.append(offered, bought);
    line.append(label, track, el("span", "item-bar-values", item.bought + "/" + item.offered));
    list.append(line);
  });
  host.append(list);
}
function renderItemScatter() {
  const host = byId("chart-item-scatter");
  host.replaceChildren();
  const rows = (ui.itemRows || []).filter(
    (item) =>
      item.bought >= 2 &&
      item.buy_rate !== null &&
      item.buy_rate !== undefined &&
      item.win_rate_bought !== null &&
      item.win_rate_bought !== undefined
  );
  if (!rows.length) {
    host.append(el("div", "empty", "Not enough samples yet."));
    return;
  }
  const width = Math.max(host.clientWidth || 460, 300);
  const height = 260;
  const pad = {left: 46, right: 12, top: 12, bottom: 34};
  const sx = (value) => pad.left + Math.max(0, Math.min(1, value)) * (width - pad.left - pad.right);
  const sy = (value) => height - pad.bottom - Math.max(0, Math.min(1, value)) * (height - pad.top - pad.bottom);
  const svg = svgNode("svg", {viewBox: "0 0 " + width + " " + height, role: "img", "aria-label": "buy rate vs win rate"});
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = tick / 4;
    const y = sy(value);
    const x = sx(value);
    svg.append(svgNode("line", {x1: pad.left, x2: width - pad.right, y1: y, y2: y, stroke: "#e7eaee"}));
    svg.append(svgNode("line", {x1: x, x2: x, y1: pad.top, y2: height - pad.bottom, stroke: "#f1f3f5"}));
    const yLabel = svgNode("text", {x: pad.left - 6, y: y + 3, "text-anchor": "end", "font-size": 10, fill: "#687079"});
    yLabel.textContent = Math.round(value * 100) + "%";
    svg.append(yLabel);
    const xLabel = svgNode("text", {x: x, y: height - 12, "text-anchor": "middle", "font-size": 10, fill: "#687079"});
    xLabel.textContent = Math.round(value * 100) + "%";
    svg.append(xLabel);
  }
  const xTitle = svgNode("text", {x: width - pad.right, y: height - 2, "text-anchor": "end", "font-size": 10, fill: "#687079"});
  xTitle.textContent = "buy rate";
  svg.append(xTitle);
  const yTitle = svgNode("text", {x: 10, y: pad.top + 8, "font-size": 10, fill: "#687079"});
  yTitle.textContent = "win rate";
  svg.append(yTitle);
  rows.forEach((item) => {
    const dot = svgNode("circle", {
      cx: sx(item.buy_rate), cy: sy(item.win_rate_bought), r: 4.2,
      fill: "#2f64d6", "fill-opacity": 0.65, class: "scatter-dot"
    });
    const title = svgNode("title", {});
    title.textContent = itemLabel(item) + " · buy " + pct(item.buy_rate, 0) + " · win " + pct(item.win_rate_bought, 1) + " · bought " + item.bought;
    dot.append(title);
    svg.append(dot);
  });
  host.append(svg);
}
function renderItemLift() {
  const host = byId("chart-item-lift");
  host.replaceChildren();
  const rows = (ui.itemRows || [])
    .filter((item) => item.win_lift !== null && item.win_lift !== undefined && item.owned_episodes >= 3)
    .slice()
    .sort((left, right) => Math.abs(right.win_lift) - Math.abs(left.win_lift))
    .slice(0, 12);
  if (!rows.length) {
    host.append(el("div", "empty", "Not enough ownership samples yet."));
    return;
  }
  const max = Math.max(0.01, ...rows.map((item) => Math.abs(item.win_lift)));
  const list = el("div", "item-bars");
  rows.forEach((item) => {
    const line = el("div", "lift-row");
    const label = el("span", "item-bar-label", itemLabel(item));
    label.title = item.key || item.name;
    const track = el("div", "lift-track");
    const zero = el("span", "lift-zero");
    const fill = el("span", "lift-fill " + (item.win_lift >= 0 ? "positive" : "negative"));
    const width = (Math.abs(item.win_lift) / max) * 50;
    if (item.win_lift >= 0) {
      fill.style.left = "50%";
      fill.style.width = width + "%";
    } else {
      fill.style.left = (50 - width) + "%";
      fill.style.width = width + "%";
    }
    track.append(fill, zero);
    line.append(label, track, el("span", "lift-value", (item.win_lift >= 0 ? "+" : "") + pct(item.win_lift, 1)));
    list.append(line);
  });
  host.append(list);
}
function renderItemCharts() {
  renderItemOfferBars();
  renderItemScatter();
  renderItemLift();
}
function renderItems() {
  renderItemKpis();
  renderItemTable();
  renderItemCharts();
  renderCurrentItems();
}
async function loadItems() {
  if (ui.itemsLoading) {
    ui.itemsDirty = true;
    return;
  }
  ui.itemsLoading = true;
  const params = new URLSearchParams({sort: ui.itemSort});
  if (ui.itemKind) params.set("kind", ui.itemKind);
  if (ui.itemMin > 0) params.set("min_offered", String(ui.itemMin));
  try {
    const [summary, table] = await Promise.all([
      fetch("/api/items/summary", {cache: "no-store"}).then((response) => {
        if (!response.ok) throw new Error("HTTP " + response.status);
        return response.json();
      }),
      fetch("/api/items?" + params, {cache: "no-store"}).then((response) => {
        if (!response.ok) throw new Error("HTTP " + response.status);
        return response.json();
      })
    ]);
    ui.itemSummary = summary;
    ui.itemRows = table.items || [];
    ui.itemsLoaded = true;
    ui.itemsDirty = false;
    renderItems();
    if (ui.itemSelection) {
      loadItemDetail(ui.itemSelection.kind, ui.itemSelection.key);
    }
  } catch (error) {
    byId("items-kpis").replaceChildren(el("div", "empty", "Item stats failed: " + error.message));
  } finally {
    ui.itemsLoading = false;
    if (ui.itemsDirty) loadItems();
  }
}
async function loadItemDetail(kind, key) {
  ui.itemSelection = {kind, key};
  ui.relatedPicks = [];
  renderItemTable();
  try {
    const response = await fetch(
      "/api/items/detail?kind=" + encodeURIComponent(kind) + "&key=" + encodeURIComponent(key),
      {cache: "no-store"}
    );
    if (!response.ok) throw new Error("HTTP " + response.status);
    ui.itemDetail = await response.json();
  } catch (error) {
    ui.itemDetail = null;
  }
  renderItemDetail();
  if (ui.itemDetail) loadRelatedPicks(kind, key);
}
function renderItemDetail() {
  const host = byId("item-detail");
  const meta = byId("item-detail-meta");
  const data = ui.itemDetail;
  if (!data) {
    host.className = "decision-body muted";
    host.textContent = "Select an item.";
    meta.textContent = "";
    return;
  }
  host.className = "decision-body";
  host.replaceChildren();
  const label = itemLabel({kind: data.kind, key: data.key, name: data.name});
  meta.textContent = data.kind + " · " + (data.key || data.name || "");
  const episodes = data.episodes || [];
  const bought = episodes.filter((item) => item.bought > 0).length;
  const wins = episodes.filter((item) => item.bought > 0 && item.win === true).length;
  const facts = el("div", "facts");
  const addFact = (label, value) => {
    const node = el("div", "fact");
    node.append(el("div", "k", label), el("div", "v", value));
    facts.append(node);
  };
  addFact("item", label);
  addFact("bought episodes", fmtInt(bought));
  addFact("win rate when bought", pct(bought ? wins / bought : null, 1));
  addFact("episodes seen", fmtInt(episodes.length));
  host.append(facts);
  if (!episodes.length) {
    host.append(el("div", "muted", "No episode history for this item."));
    return;
  }
  const table = el("table");
  const thead = el("thead");
  const head = el("tr");
  ["episode", "result", "ante", "bought", "sold", "spend", "recovered"].forEach((label, index) => {
    head.append(el("th", index ? "num" : null, label));
  });
  thead.append(head);
  const tbody = el("tbody");
  episodes.slice(-25).reverse().forEach((item) => {
    const row = el("tr");
    row.append(el("td", "num", item.episode));
    row.append(el("td", null, item.win === true ? "win" : (item.win === false ? "end" : "–")));
    row.append(el("td", "num", fmtInt(item.final_ante)));
    row.append(el("td", "num", fmtInt(item.bought)));
    row.append(el("td", "num", fmtInt(item.sold)));
    row.append(el("td", "num", fmt(item.spend, 1)));
    row.append(el("td", "num", fmt(item.recovered, 1)));
    tbody.append(row);
  });
  table.append(thead, tbody);
  host.append(table);

  const related = el("div");
  related.append(el("h3", null, "Related picks"));
  const picks = (ui.relatedPicks || [])
    .filter((item) => item.episode_lift !== null && item.episode_lift !== undefined)
    .slice(0, 5);
  if (picks.length) {
    const relTable = el("table", "item-table");
    const relHead = el("tr");
    ["target", "picked after", "rate", "baseline", "lift"].forEach(
      (label, index) => relHead.append(el("th", index ? "num" : null, label))
    );
    const relThead = el("thead");
    relThead.append(relHead);
    const relBody = el("tbody");
    picks.forEach((item) => {
      const row = el("tr");
      row.addEventListener("click", () => {
        ui.synergySource = {kind: item.kind, key: item.key};
        const select = byId("synergy-source");
        const value = item.kind + "|" + item.key;
        if ([...select.options].some((option) => option.value === value)) {
          select.value = value;
        }
        showTab("synergy");
      });
      row.append(el("td", "name", itemLabel(item)));
      row.append(el("td", "num", fmtInt(item.episodes_after)));
      row.append(el("td", "num", pct(item.episode_rate, 1)));
      row.append(el("td", "num", pct(item.baseline_episode_rate, 1)));
      row.append(el("td", "num", item.episode_lift === null ? "–" : "×" + fmt(item.episode_lift, 2)));
      relBody.append(row);
    });
    relTable.append(relThead, relBody);
    related.append(relTable);
  } else {
    related.append(el("div", "muted", "Not enough related picks yet."));
  }
  const openButton = el("button", null, "Open in Synergy");
  openButton.type = "button";
  openButton.addEventListener("click", () => {
    ui.synergySource = {kind: data.kind, key: data.key};
    const select = byId("synergy-source");
    const value = data.kind + "|" + data.key;
    if ([...select.options].some((option) => option.value === value)) {
      select.value = value;
    }
    showTab("synergy");
  });
  related.append(openButton);
  host.append(related);
}
function renderCurrentItems() {
  const host = byId("current-items");
  const meta = byId("current-items-meta");
  host.replaceChildren();
  const decisions = ui.runDecisions || [];
  const withItems = (decision) =>
    (decision.owned_jokers || []).length +
      (decision.owned_consumables || []).length +
      (decision.shop_jokers || []).length +
      (decision.shop_consumables || []).length +
      (decision.shop_vouchers || []).length +
      (decision.shop_packs || []).length +
      (decision.shop_playing_cards || []).length +
      (decision.pack_items || []).length >
    0;
  const decision = [...decisions].reverse().find(withItems) ||
    (decisions.length ? decisions[decisions.length - 1] : null);
  if (!decision) {
    meta.textContent = "";
    host.append(el("div", "muted", "Select a run on the General tab."));
    return;
  }
  meta.textContent = "seed " + (decision.seed ?? "–") + " · episode " + (decision.episode ?? "–");
  const chosen = decision.chosen_item || {};
  const sections = [
    ["owned jokers", decision.owned_jokers || [], ["sell_"]],
    ["owned consumables", decision.owned_consumables || [], ["sell_", "use_"]],
    [
      "shop",
      [
        ...(decision.shop_jokers || []),
        ...(decision.shop_consumables || []),
        ...(decision.shop_vouchers || []),
        ...(decision.shop_packs || []),
        ...(decision.shop_playing_cards || [])
      ],
      ["buy_"]
    ],
    ["open pack", decision.pack_items || [], ["pick_"]]
  ];
  const table = el("table");
  const thead = el("thead");
  const head = el("tr");
  ["item", "kind", "cost"].forEach((label, index) => head.append(el("th", index === 2 ? "num" : null, label)));
  thead.append(head);
  const tbody = el("tbody");
  sections.forEach(([title, items, prefixes]) => {
    if (!items.length) return;
    const header = el("tr");
    const cell = el("td", "muted", title);
    cell.colSpan = 3;
    header.append(cell);
    tbody.append(header);
    items.forEach((item) => {
      const source = chosen.source || "";
      const isChosen =
        chosen.slot === item.slot &&
        chosen.kind === item.kind &&
        prefixes.some((prefix) => source.startsWith(prefix));
      const row = el("tr", isChosen ? "chosen" : null);
      const name = el("td", null, item.hidden ? "hidden joker" : itemLabel(item));
      name.title = item.key || "";
      row.append(name);
      row.append(el("td", null, item.kind || "–"));
      row.append(el("td", "num", item.price === null || item.price === undefined ? "–" : fmt(item.price, 0)));
      tbody.append(row);
    });
  });
  if (!tbody.children.length) {
    host.append(el("div", "muted", "This decision has no item snapshot."));
    return;
  }
  table.append(thead, tbody);
  host.append(table);
}
/* --- synergy tab --------------------------------------------------------- */
function synergyValue(item) {
  return item.kind + "|" + item.key;
}
function synergySourceLabel(item) {
  return itemLabel(item) + " (" + item.kind + ")";
}
async function loadSynergySources() {
  try {
    const response = await fetch("/api/items?limit=1000", {cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    const payload = await response.json();
    const rows = (payload.items || []).filter(
      (item) =>
        (num(item.bought) || 0) > 0 ||
        (num(item.picked) || 0) > 0 ||
        (num(item.sold) || 0) > 0
    );
    ui.synergySourcesLoaded = true;
    const select = byId("synergy-source");
    const previous = ui.synergySource ? synergyValue(ui.synergySource) : "";
    select.replaceChildren();
    const groups = new Map();
    rows.forEach((item) => {
      const groupKey = item.kind || "other";
      if (!groups.has(groupKey)) groups.set(groupKey, []);
      groups.get(groupKey).push(item);
    });
    [...groups.keys()].sort().forEach((kind) => {
      const group = document.createElement("optgroup");
      group.label = kind;
      groups.get(kind)
        .sort((left, right) => (num(right.bought) || 0) - (num(left.bought) || 0) || itemLabel(left).localeCompare(itemLabel(right)))
        .forEach((item) => {
          const option = el("option", null, synergySourceLabel(item));
          option.value = synergyValue(item);
          group.append(option);
        });
      select.append(group);
    });
    let selected = previous;
    if (!selected || !rows.some((item) => synergyValue(item) === selected)) {
      const preferred = rows.find((item) => item.kind === "joker") || rows[0];
      selected = preferred ? synergyValue(preferred) : "";
    }
    if (selected) {
      select.value = selected;
      const [kind, ...rest] = selected.split("|");
      ui.synergySource = {kind, key: rest.join("|")};
    } else {
      ui.synergySource = null;
    }
  } catch (error) {
    ui.synergySourcesLoaded = false;
  }
}
async function loadSynergy() {
  if (!ui.synergySource) {
    byId("synergy-table").replaceChildren(el("div", "empty", "No acquired items yet."));
    return;
  }
  const params = new URLSearchParams({
    source_kind: ui.synergySource.kind,
    source_key: ui.synergySource.key,
    target_kind: ui.synergyTargetKind || "",
    min_targets: String(ui.synergyMin || 0),
    sort: ui.synergySort || "episode_lift"
  });
  try {
    const response = await fetch("/api/synergy?" + params, {cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    ui.synergyData = await response.json();
  } catch (error) {
    ui.synergyData = null;
  }
  renderSynergy();
}
function renderSynergyKpis() {
  const host = byId("synergy-kpis");
  host.replaceChildren();
  const data = ui.synergyData || {};
  const source = data.source || {};
  host.append(
    kpi("Source", source.name || source.key || "–", source.kind || ""),
    kpi("Source episodes", fmtInt(source.episodes), "with at least one acquisition"),
    kpi("Acquisitions", fmtInt(source.acquisitions), "buys and picks"),
    kpi("Win rate with source", pct(source.win_rate, 1), "baseline " + pct(source.baseline_win_rate, 1)),
    kpi("Targets", fmtInt((data.targets || []).length), "after sample filter"),
    kpi("Total episodes", fmtInt(data.total_episodes), "run history"),
    kpi("Offer data", data.sightings_available ? "on" : "collecting", data.sightings_available ? "offer-conditioned columns" : "new runs only")
  );
}
function renderSynergyTable() {
  const host = byId("synergy-table");
  const data = ui.synergyData || {};
  const rows = data.targets || [];
  byId("synergy-note").textContent = data.sightings_available
    ? "Episode rates use acquisitions after the source; offer rates use shop/pack sightings after the source."
    : "Offer-conditioned columns appear after a new run records sightings.";
  if (!rows.length) {
    host.replaceChildren(el("div", "empty", "Not enough picks after this item yet."));
    return;
  }
  const table = el("table", "item-table");
  const thead = el("thead");
  const head1 = el("tr");
  ["target", "picked after", "episode rate", "baseline", "episode lift",
   "offered after", "bought after", "offer rate", "baseline", "offer lift"].forEach(
    (label, index) => head1.append(el("th", index ? "num" : null, label))
  );
  thead.append(head1);
  const tbody = el("tbody");
  rows.forEach((item) => {
    const row = el("tr");
    row.addEventListener("click", () => {
      ui.synergySource = {kind: item.kind, key: item.key};
      const select = byId("synergy-source");
      const value = item.kind + "|" + item.key;
      if ([...select.options].some((option) => option.value === value)) {
        select.value = value;
      }
      loadSynergy();
    });
    const name = el("td", "name", itemLabel(item));
    name.title = item.key || item.name;
    row.append(name);
    row.append(el("td", "num", fmtInt(item.episodes_after)));
    row.append(el("td", "num", pct(item.episode_rate, 1)));
    row.append(el("td", "num", pct(item.baseline_episode_rate, 1)));
    row.append(el("td", "num", item.episode_lift === null ? "–" : "×" + fmt(item.episode_lift, 2)));
    row.append(el("td", "num", fmtInt(item.offers_after)));
    row.append(el("td", "num", fmtInt(item.bought_after)));
    row.append(el("td", "num", pct(item.offer_rate, 1)));
    row.append(el("td", "num", pct(item.baseline_offer_rate, 1)));
    row.append(el("td", "num", item.offer_lift === null ? "–" : "×" + fmt(item.offer_lift, 2)));
    tbody.append(row);
  });
  table.append(thead, tbody);
  host.replaceChildren(table);
}
function renderSynergyChart() {
  const host = byId("chart-synergy");
  host.replaceChildren();
  const data = ui.synergyData || {};
  const rows = (data.targets || []).slice();
  const metric = ui.synergySort === "offer_lift" ? "offer_lift" : "episode_lift";
  byId("synergy-chart-meta").textContent = metric === "offer_lift" ? "offer lift" : "episode lift";
  const usable = rows
    .filter((item) => item[metric] !== null && item[metric] !== undefined)
    .sort((left, right) => right[metric] - left[metric])
    .slice(0, 12);
  if (!usable.length) {
    host.append(el("div", "empty", "No lift samples yet."));
    return;
  }
  const max = Math.max(1, ...usable.map((item) => item[metric]));
  const list = el("div", "item-bars");
  usable.forEach((item) => {
    const line = el("div", "item-bar-row");
    const label = el("span", "item-bar-label", itemLabel(item));
    label.title = item.key || item.name;
    const track = el("div", "item-bar-track");
    const fill = el("span", "bought");
    fill.style.width = Math.min(100, (item[metric] / max) * 100) + "%";
    track.append(fill);
    line.append(label, track, el("span", "item-bar-values", "×" + fmt(item[metric], 2)));
    list.append(line);
  });
  host.append(list);
}
function renderSynergySourceInfo() {
  const host = byId("synergy-source-info");
  const data = ui.synergyData || {};
  const source = data.source || {};
  const targets = data.targets || [];
  const best = targets
    .filter((item) => item.episode_lift !== null && item.episode_lift !== undefined)
    .sort((left, right) => right.episode_lift - left.episode_lift)
    .slice(0, 5);
  if (!source.episodes) {
    host.replaceChildren(el("div", "muted", "This item has not been acquired in the run yet."));
    return;
  }
  const facts = el("div", "facts");
  const addFact = (label, value) => {
    const node = el("div", "fact");
    node.append(el("div", "k", label), el("div", "v", value));
    facts.append(node);
  };
  addFact("source", source.name || source.key || "–");
  addFact("source episodes", fmtInt(source.episodes));
  addFact("acquisitions", fmtInt(source.acquisitions));
  addFact("win rate", pct(source.win_rate, 1));
  addFact("baseline", pct(source.baseline_win_rate, 1));
  if (best.length) {
    addFact("top related", best.map((item) => itemLabel(item) + " ×" + fmt(item.episode_lift, 2)).join(" · "));
  }
  host.replaceChildren(facts);
}
function renderSynergy() {
  renderSynergyKpis();
  renderSynergyTable();
  renderSynergyChart();
  renderSynergySourceInfo();
}
async function loadRelatedPicks(kind, key) {
  try {
    const params = new URLSearchParams({
      source_kind: kind,
      source_key: key,
      target_kind: "joker",
      min_targets: "1",
      sort: "episode_lift",
      limit: "8"
    });
    const response = await fetch("/api/synergy?" + params, {cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    ui.relatedPicks = (await response.json()).targets || [];
  } catch (error) {
    ui.relatedPicks = [];
  }
  renderItemDetail();
}

/* --- shop tab ------------------------------------------------------------ */
async function loadShop() {
  if (ui.shopLoading) return;
  ui.shopLoading = true;
  try {
    const response = await fetch(
      "/api/shop?window=" + encodeURIComponent(ui.shopWindow),
      {cache: "no-store"}
    );
    if (!response.ok) throw new Error("HTTP " + response.status);
    ui.shopData = await response.json();
    ui.shopLoaded = true;
  } catch (error) {
    ui.shopData = null;
  } finally {
    ui.shopLoading = false;
  }
  renderShop();
}
function renderShopKpis() {
  const host = byId("shop-kpis");
  host.replaceChildren();
  const data = ui.shopData || {};
  const items = data.items || [];
  const totals = data.totals || {};
  const kind = ui.shopKind;
  const selected = kind ? items.filter((item) => item.kind === kind) : items;
  const sum = (key) => selected.reduce((total, item) => total + (item[key] || 0), 0);
  const net = selected.reduce(
    (total, item) => total + (item.known_net || 0),
    0
  );
  const netCount = sum("known_net_count");
  const sales = sum("sold");
  const buys = sum("bought");
  const sameShop = sum("same_shop_sales");
  host.append(
    kpi("Purchases", fmtInt(buys), "confirmed item buys"),
    kpi("Sales", fmtInt(sales), "confirmed item sales"),
    kpi("Same-shop churn", fmtInt(sameShop), pct(sales ? sameShop / sales : null, 1) + " of sales"),
    kpi("Known net cash", fmt(net, 1), fmtInt(netCount) + " matched transactions"),
    kpi("Shop visits", fmtInt(totals.visits), fmtInt(totals.visits_below_five) + " end below 5 Jokers"),
    kpi("Buy → sell", fmtInt(totals.buy_then_sell), "visits with a purchase then sale"),
    kpi("Sell → buy", fmtInt(totals.sell_then_buy), "visits with a sale then purchase"),
    kpi(
      "Matched sales",
      fmtInt(sum("matched_sales")),
      fmtInt(sum("unmatched_sales")) + " unmatched"
    )
  );
}
function renderShopItems() {
  const host = byId("shop-items");
  const data = ui.shopData || {};
  const kind = ui.shopKind;
  const rows = (data.items || []).filter(
    (item) => !kind || item.kind === kind
  );
  if (!rows.length) {
    host.replaceChildren(el("div", "empty", "No shop items in this window."));
    return;
  }
  const table = el("table", "item-table");
  const thead = el("thead");
  const head = el("tr");
  ["item", "kind", "bought", "sold", "same shop", "matched", "unmatched", "hold", "known net"].forEach(
    (label, index) => head.append(el("th", index > 1 ? "num" : null, label))
  );
  thead.append(head);
  const tbody = el("tbody");
  rows.slice(0, 200).forEach((item) => {
    const row = el("tr");
    const name = el("td", "name", itemLabel({kind: item.kind, key: item.key, name: item.name}));
    name.title = item.key || item.name;
    row.append(name);
    row.append(el("td", null, item.kind || "–"));
    row.append(el("td", "num", fmtInt(item.bought)));
    row.append(el("td", "num", fmtInt(item.sold)));
    row.append(el("td", "num", fmtInt(item.same_shop_sales)));
    row.append(el("td", "num", fmtInt(item.matched_sales)));
    row.append(el("td", "num", fmtInt(item.unmatched_sales)));
    row.append(el("td", "num", fmt(item.hold_median, 0)));
    row.append(el("td", "num", fmt(item.known_net, 1)));
    tbody.append(row);
  });
  table.append(thead, tbody);
  host.replaceChildren(table);
}
function renderShopOccupancy() {
  const host = byId("shop-occupancy");
  const data = ui.shopData || {};
  const kind = ui.shopKind === "consumable" ? "consumable" : "joker";
  const rows = ((data.occupancy || {})[kind] || []).filter(
    (item) => !ui.shopStage || item.stage === ui.shopStage
  );
  if (!rows.length) {
    host.replaceChildren(el("div", "empty", "No sale-candidate decisions in this window."));
    return;
  }
  const table = el("table", "item-table");
  const thead = el("thead");
  const head = el("tr");
  ["stage", "owned", "dec", "sells", "sell %", "greedy %", "expl", "cand", "med", "mean"].forEach(
    (label, index) => head.append(el("th", index ? "num" : null, label))
  );
  thead.append(head);
  const tbody = el("tbody");
  rows.forEach((item) => {
    const row = el("tr");
    row.append(el("td", null, item.stage || "–"));
    row.append(el("td", "num", item.count));
    row.append(el("td", "num", fmtInt(item.decisions)));
    row.append(el("td", "num", fmtInt(item.selected)));
    row.append(el("td", "num", pct(item.selected_rate, 1)));
    row.append(el("td", "num", pct(item.greedy_rate, 1)));
    row.append(el("td", "num", fmtInt(item.explore)));
    row.append(el("td", "num", fmtInt(item.candidates)));
    row.append(el("td", "num", item.chosen_margin_median === null ? "–" : (item.chosen_margin_median >= 0 ? "+" : "") + pct(item.chosen_margin_median, 1)));
    row.append(el("td", "num", item.chosen_margin_mean === null ? "–" : (item.chosen_margin_mean >= 0 ? "+" : "") + pct(item.chosen_margin_mean, 1)));
    tbody.append(row);
  });
  table.append(thead, tbody);
  host.replaceChildren(table);
}
function renderShopQHist() {
  const host = byId("shop-qhist");
  host.replaceChildren();
  const kind = ui.shopKind === "consumable" ? "consumable" : "joker";
  const bins = ((ui.shopData || {}).q_bins || {})[kind] || [];
  if (!bins.length) {
    host.append(el("div", "empty", "No scored selected sales."));
    return;
  }
  const max = Math.max(1, ...bins.map((item) => item.greedy + item.explore));
  const list = el("div", "item-bars");
  bins.forEach((item) => {
    const total = item.greedy + item.explore;
    const line = el("div", "item-bar-row");
    const label = el("span", "item-bar-label", item.bin + " pts");
    const track = el("div", "item-bar-track");
    const greedy = el("span", "bought");
    greedy.style.width = (item.greedy / max) * 100 + "%";
    const explore = el("span", "offered");
    explore.style.left = (item.greedy / max) * 100 + "%";
    explore.style.width = (item.explore / max) * 100 + "%";
    track.append(greedy, explore);
    line.append(label, track, el("span", "item-bar-values", fmtInt(total)));
    list.append(line);
  });
  host.append(list);
  host.append(el("div", "muted", "blue: greedy · gray: exploratory"));
}
function renderShopLifecycle() {
  const host = byId("shop-lifecycle");
  const kind = ui.shopKind;
  const rows = ((ui.shopData || {}).lifecycle || []).filter(
    (item) => !kind || item.kind === kind
  );
  if (!rows.length) {
    host.replaceChildren(el("div", "empty", "No matched purchase → sale pairs."));
    return;
  }
  const table = el("table", "item-table");
  const thead = el("thead");
  const head = el("tr");
  ["item", "kind", "episode", "bought", "sold", "held", "same shop", "buy", "sell", "net", "match"].forEach(
    (label, index) => head.append(el("th", index > 2 ? "num" : null, label))
  );
  thead.append(head);
  const tbody = el("tbody");
  rows.slice().reverse().slice(0, 300).forEach((item) => {
    const row = el("tr");
    row.append(el("td", "name", itemLabel({kind: item.kind, key: item.key, name: item.name})));
    row.append(el("td", null, item.kind || "–"));
    row.append(el("td", "num", item.episode));
    row.append(el("td", "num", item.bought_decision));
    row.append(el("td", "num", item.sold_decision));
    row.append(el("td", "num", fmtInt(item.held)));
    row.append(el("td", null, item.same_shop ? "yes" : ""));
    row.append(el("td", "num", item.buy_price === null ? "–" : fmt(item.buy_price, 0)));
    row.append(el("td", "num", item.sell_price === null ? "–" : fmt(item.sell_price, 0)));
    row.append(el("td", "num", item.net === null ? "–" : fmt(item.net, 1)));
    row.append(el("td", null, item.ambiguous ? "ambiguous" : "matched"));
    tbody.append(row);
  });
  table.append(thead, tbody);
  host.replaceChildren(table);
}
function renderShop() {
  const data = ui.shopData;
  const note = byId("shop-note");
  if (!data || data.available === false) {
    note.textContent = "No shop telemetry available.";
    byId("shop-kpis").replaceChildren();
    byId("shop-items").replaceChildren(el("div", "empty", "No data."));
    byId("shop-occupancy").replaceChildren();
    byId("shop-qhist").replaceChildren();
    byId("shop-lifecycle").replaceChildren();
    return;
  }
  note.textContent = (data.notes || []).join(" · ");
  renderShopKpis();
  renderShopItems();
  renderShopOccupancy();
  renderShopQHist();
  renderShopLifecycle();
}

/* --- run inspector ------------------------------------------------------- */
function inspectorEmpty(id, text) {
  const host = byId(id);
  if (!host) return;
  host.replaceChildren(el("div", "empty", text || "No data."));
}
function inspectorTable(host, headers, rows, empty) {
  host.replaceChildren();
  if (!rows.length) {
    host.append(el("div", "empty", empty || "No data."));
    return;
  }
  const table = el("table");
  const thead = el("thead");
  const head = el("tr");
  headers.forEach((label, index) => {
    head.append(el("th", index ? "num" : null, label));
  });
  thead.append(head);
  const tbody = el("tbody");
  rows.forEach((cells) => {
    const row = el("tr");
    cells.forEach((cell, index) => {
      if (cell && cell.nodeType) row.append(cell);
      else row.append(el("td", index ? "num" : null, cell === null || cell === undefined ? "–" : String(cell)));
    });
    tbody.append(row);
  });
  table.append(thead, tbody);
  host.append(table);
}
function inspectorBadge(text, kind) {
  return el("span", "badge " + (kind || "loss"), text);
}
function inspectorStepLabel(step) {
  return step === null || step === undefined ? "–" : ("step " + fmtInt(step));
}
function openRunInspector(episode) {
  const value = num(episode);
  if (value === null) return;
  ui.inspectorOpen = true;
  ui.inspectorEpisode = value;
  ui.inspectorData = null;
  ui.inspectorError = null;
  ui.inspectorStage = "";
  byId("run-inspector").hidden = false;
  document.body.classList.add("inspector-open");
  setHash({inspect: value});
  byId("inspector-title").textContent = "Run " + fmtInt(value);
  byId("inspector-sub").textContent = "loading…";
  byId("inspector-notes").textContent = "";
  byId("inspector-kpis").replaceChildren();
  [
    "inspector-blind-chart",
    "inspector-money-chart", "inspector-cash-chart",
    "inspector-lineup-chart", "inspector-final-lineup",
    "inspector-items", "inspector-consumables",
    "inspector-blind-table-small", "inspector-deck-chart",
    "inspector-deck-suits", "inspector-deck-ranks",
    "inspector-deck-extra", "inspector-decisions"
  ].forEach((id) => inspectorEmpty(id, "Loading…"));
  byId("inspector-deck-note").textContent = "";
  loadRunInspector(value);
  byId("inspector-close").focus();
}
function closeRunInspector() {
  if (!ui.inspectorOpen) return;
  ui.inspectorOpen = false;
  ui.inspectorEpisode = null;
  ui.inspectorData = null;
  byId("run-inspector").hidden = true;
  document.body.classList.remove("inspector-open");
  destroyInspectorCharts();
  setHash({inspect: null});
}
function destroyInspectorCharts() {
  for (const id of [...charts.keys()]) {
    if (!id.startsWith("inspector-")) continue;
    charts.get(id).u.destroy();
    charts.delete(id);
  }
}
async function loadRunInspector(episode) {
  ui.inspectorLoading = true;
  ui.inspectorError = null;
  try {
    const response = await fetch(
      "/api/run?episode=" + encodeURIComponent(episode),
      {cache: "no-store"}
    );
    if (!response.ok) throw new Error("HTTP " + response.status);
    ui.inspectorData = await response.json();
  } catch (error) {
    ui.inspectorData = null;
    ui.inspectorError = String(error);
  } finally {
    ui.inspectorLoading = false;
  }
  if (ui.inspectorOpen && ui.inspectorEpisode === episode) renderRunInspector();
}
function renderRunInspector() {
  const data = ui.inspectorData;
  if (!ui.inspectorOpen) return;
  if (!data || data.available === false) {
    byId("inspector-notes").textContent = ui.inspectorError
      || (data && (data.notes || []).join(" · "))
      || "No run telemetry available.";
    return;
  }
  const summary = data.summary || {};
  const stats = data.stats || {};
  const parts = [];
  parts.push("episode " + fmtInt(data.episode));
  if (summary.seed !== null && summary.seed !== undefined) parts.push("seed " + fmtInt(summary.seed));
  if (summary.deck) parts.push("deck " + summary.deck);
  if (summary.stake) parts.push("stake " + summary.stake);
  if (stats.decisions && stats.decisions.total !== null) parts.push(fmtInt(stats.decisions.total) + " decisions");
  byId("inspector-title").textContent = "Run " + fmtInt(data.episode);
  byId("inspector-sub").textContent = parts.join(" · ");
  byId("inspector-notes").textContent = (data.notes || []).join(" · ");

  const result = summary.win === true
    ? inspectorBadge("win", "win")
    : inspectorBadge(summary.end_reason || "end", "loss");
  const kpis = byId("inspector-kpis");
  kpis.replaceChildren(
    kpi("Result", result, summary.end_reason || ""),
    kpi("Final ante", summary.final_ante === null ? "–" : fmtInt(summary.final_ante), summary.end_reason || ""),
    kpi("Final money", fmt(summary.final_money, 0), "spent " + fmt(summary.money_spent, 0)),
    kpi("Blinds", fmtInt(stats.blinds ? stats.blinds.cleared : null) + " / " + fmtInt(stats.blinds ? stats.blinds.total : null), "cleared / total"),
    kpi("Joker buys", fmtInt(stats.lineup ? stats.lineup.joker_buys : null), "sold " + fmtInt(stats.lineup ? stats.lineup.joker_sells : null)),
    kpi("Consumables", fmtInt(stats.consumables ? stats.consumables.used_total : null), "used"),
    kpi("Exploration", pct(stats.decisions ? stats.decisions.exploration_rate : null, 1), "of recorded decisions"),
    kpi("Steps", fmtInt(summary.steps), summary.duration_s === null ? "" : fmt(summary.duration_s, 0) + "s")
  );

  renderInspectorBlinds(data);
  renderInspectorMoney(data);
  renderInspectorLineup(data);
  renderInspectorItems(data);
  renderInspectorConsumables(data);
  renderInspectorDeck(data);
  renderInspectorDecisions(data);
}
function renderInspectorBlinds(data) {
  const blinds = data.blinds || [];
  const labels = blinds.map((blind) => "A" + (blind.ante === null ? "?" : blind.ante) + " " + (blind.blind || "?"));
  const scorePoints = [];
  const targetPoints = [];
  blinds.forEach((blind, index) => {
    if (Number.isFinite(blind.score)) scorePoints.push({x: index + 1, y: blind.score});
    if (Number.isFinite(blind.target)) targetPoints.push({x: index + 1, y: blind.target});
  });
  const chart = byId("inspector-blind-chart");
  if (scorePoints.length || targetPoints.length) {
    const series = [];
    if (scorePoints.length) series.push({label: "score", color: PALETTE[0], points: scorePoints});
    if (targetPoints.length) series.push({label: "target", color: PALETTE[1], points: targetPoints});
    renderLineChart(chart, series, {
      height: 230,
      xLabel: (x) => labels[Math.round(x) - 1] || ("blind " + x)
    });
  } else {
    chart.replaceChildren(el("div", "empty", "Actual blind score is not recorded in this run."));
  }
  const cashItems = blinds.map((blind, index) => ({
    label: labels[index] || String(blind.blind || "?"),
    value: Number.isFinite(blind.cash) ? blind.cash : 0
  }));
  renderColumns(byId("inspector-cash-chart"), cashItems);
  const rows = blinds.map((blind) => {
    const cleared = blind.cleared
      ? inspectorBadge("clear", "win")
      : inspectorBadge("fail", "loss");
    return [
      "A" + (blind.ante === null ? "?" : blind.ante) + " " + (blind.blind || "?"),
      cleared,
      pct(blind.p_clear, 0),
      blind.score === null || blind.score === undefined ? "–" : fmtInt(blind.score),
      blind.target === null || blind.target === undefined ? "–" : fmtInt(blind.target),
      blind.cash === null || blind.cash === undefined ? "–" : fmt(blind.cash, 0),
      blind.predicted_margin === null || blind.predicted_margin === undefined ? "–" : fmt(blind.predicted_margin, 0)
    ];
  });
  inspectorTable(byId("inspector-blind-table-small"), ["blind", "result", "p_clear", "score", "target", "cash", "est. margin"], rows, "No blind rows.");
}
function renderInspectorMoney(data) {
  const timeline = data.timeline || [];
  const moneyPoints = [];
  timeline.forEach((decision, index) => {
    if (!Number.isFinite(decision.money)) return;
    moneyPoints.push({x: decision.step === null ? index + 1 : decision.step, y: decision.money});
  });
  renderLineChart(byId("inspector-money-chart"), [
    {label: "money", color: PALETTE[1], points: moneyPoints}
  ], {height: 210, xLabel: (x) => inspectorStepLabel(x)});
}
function renderInspectorLineup(data) {
  const timeline = data.timeline || [];
  const jokerPoints = [];
  const consumablePoints = [];
  timeline.forEach((decision, index) => {
    const x = decision.step === null ? index + 1 : decision.step;
    if (Number.isFinite(decision.joker_count)) jokerPoints.push({x, y: decision.joker_count});
    if (Number.isFinite(decision.consumable_count)) consumablePoints.push({x, y: decision.consumable_count});
  });
  renderLineChart(byId("inspector-lineup-chart"), [
    {label: "jokers", color: PALETTE[0], points: jokerPoints},
    {label: "consumables", color: PALETTE[4], points: consumablePoints}
  ], {height: 210, xLabel: (x) => inspectorStepLabel(x)});
  const lineups = data.lineups || [];
  const final = lineups[lineups.length - 1];
  const host = byId("inspector-final-lineup");
  if (!final) {
    host.replaceChildren(el("div", "empty", "No lineup snapshots."));
    return;
  }
  const rows = (final.jokers || [])
    .slice()
    .sort((left, right) => (left.slot === null ? 99 : left.slot) - (right.slot === null ? 99 : right.slot))
    .map((joker) => [
      joker.slot === null || joker.slot === undefined ? "–" : joker.slot,
      itemLabel(joker),
      joker.rarity || "–",
      joker.negative ? "yes" : "",
      fmtInt(joker.price)
    ]);
  const consumableRows = (final.consumables || []).map((item) => [
    item.slot === null || item.slot === undefined ? "–" : item.slot,
    itemLabel(item),
    "consumable",
    "",
    fmtInt(item.price)
  ]);
  inspectorTable(host, ["slot", "item", "rarity", "negative", "value"], rows.concat(consumableRows), "Empty lineup.");
}
function renderInspectorItems(data) {
  const items = (data.items || []).slice().reverse().slice(0, 300);
  const rows = items.map((item) => [
    item.step === null || item.step === undefined ? "–" : fmtInt(item.step),
    item.ante === null || item.ante === undefined ? "–" : item.ante,
    item.action || "–",
    item.kind || "–",
    itemLabel(item),
    item.price === null || item.price === undefined ? "–" : fmt(item.price, 0)
  ]);
  inspectorTable(byId("inspector-items"), ["step", "ante", "action", "kind", "item", "price"], rows, "No item events.");
}
function renderInspectorConsumables(data) {
  const consumables = (data.stats || {}).consumables || {};
  const names = new Set([
    ...Object.keys(consumables.use || {}),
    ...Object.keys(consumables.buy || {}),
    ...Object.keys(consumables.sell || {})
  ]);
  const rows = [...names].sort().map((name) => [
    name,
    fmtInt((consumables.use || {})[name]),
    fmtInt((consumables.buy || {})[name]),
    fmtInt((consumables.sell || {})[name])
  ]);
  inspectorTable(byId("inspector-consumables"), ["item", "used", "bought", "sold"], rows, "No consumable usage.");
}
function renderInspectorDeck(data) {
  const deck = data.deck || {};
  const note = byId("inspector-deck-note");
  if (!deck.available || !deck.final) {
    note.textContent = "Deck composition is not recorded in this run.";
    inspectorEmpty("inspector-deck-chart", "No deck telemetry.");
    inspectorEmpty("inspector-deck-suits", "");
    inspectorEmpty("inspector-deck-ranks", "");
    inspectorEmpty("inspector-deck-extra", "");
    return;
  }
  note.textContent = "Initial " + fmtInt(deck.initial && deck.initial.total)
    + " cards · final " + fmtInt(deck.final.total)
    + " cards · " + fmtInt((deck.points || []).length) + " snapshots";
  const points = (deck.points || []).map((point, index) => ({
    x: index + 1,
    y: point.deck && Number.isFinite(point.deck.total) ? point.deck.total : null,
    label: "A" + (point.ante === null ? "?" : point.ante) + " " + (point.blind || "?")
  }));
  const labels = points.map((point) => point.label);
  renderLineChart(byId("inspector-deck-chart"), [
    {label: "deck size", color: PALETTE[2], points: points.filter((point) => point.y !== null)}
  ], {height: 190, xLabel: (x) => labels[Math.round(x) - 1] || ("deck " + x)});
  const columns = (mapping) => Object.entries(mapping || {})
    .sort((left, right) => right[1] - left[1])
    .map(([label, value]) => ({label: titleCase(label), value}));
  renderColumns(byId("inspector-deck-suits"), columns(deck.final.by_suit));
  renderColumns(byId("inspector-deck-ranks"), columns(deck.final.by_rank));
  const extra = [];
  Object.entries(deck.final.by_enhancement || {}).forEach(([name, value]) => {
    if (name !== "none") extra.push({label: titleCase(name), value});
  });
  Object.entries(deck.final.by_edition || {}).forEach(([name, value]) => {
    if (name !== "base") extra.push({label: titleCase(name) + " ed.", value});
  });
  Object.entries(deck.final.by_seal || {}).forEach(([name, value]) => {
    if (name !== "none") extra.push({label: titleCase(name) + " seal", value});
  });
  renderColumns(byId("inspector-deck-extra"), extra);
}
function renderInspectorDecisions(data) {
  const timeline = (data.timeline || []).slice().reverse();
  const stages = (data.stats && data.stats.decisions && data.stats.decisions.by_stage) || {};
  const select = byId("inspector-stage");
  const previous = ui.inspectorStage || "";
  select.replaceChildren(el("option", null, "all stages"));
  select.firstChild.value = "";
  Object.keys(stages).sort().forEach((stage) => {
    const option = el("option", null, stage);
    option.value = stage;
    select.append(option);
  });
  select.value = previous;
  const filtered = previous ? timeline.filter((decision) => decision.stage === previous) : timeline;
  byId("inspector-decision-count").textContent = filtered.length + " shown";
  const rows = filtered.slice(0, 300).map((decision) => [
    decision.step === null || decision.step === undefined ? "–" : fmtInt(decision.step),
    decision.stage || "–",
    decision.ante === null || decision.ante === undefined ? "–" : decision.ante,
    decision.blind || decision.next_blind || "–",
    decision.action || "–",
    decision.money === null || decision.money === undefined ? "–" : fmt(decision.money, 0),
    decision.exploration ? "explore" : "greedy",
    decision.latency_ms === null || decision.latency_ms === undefined ? "–" : fmt(decision.latency_ms, 1)
  ]);
  inspectorTable(byId("inspector-decisions"), ["step", "stage", "ante", "blind", "action", "money", "mode", "ms"], rows, "No decisions.");
}


async function loadBlinds() {
  try {
    const response = await fetch("/api/blinds", {cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    ui.blindsData = await response.json();
    ui.blindsLoaded = true;
  } catch (error) {
    ui.blindsData = null;
  }
  renderBlinds();
}
function blindCell(item) {
  if (!item || !item.attempts) return el("td", "num muted", "–");
  const cell = el("td", "num");
  cell.append(document.createTextNode(item.clears + "/" + item.attempts + " · " + pct(item.clear_rate, 0)));
  if (item.deaths > 0) {
    cell.title = item.deaths + " death" + (item.deaths === 1 ? "" : "s");
    cell.append(el("span", "muted", " · " + item.deaths + "d"));
  }
  return cell;
}
function renderBlindsKpis() {
  const host = byId("blinds-kpis");
  host.replaceChildren();
  const data = ui.blindsData || {};
  const death = data.most_common_death || {};
  const cleared = data.most_cleared || {};
  host.append(
    kpi("Blinds played", fmtInt(data.attempts), "recorded outcomes"),
    kpi("Clear rate", pct(data.clear_rate, 1), fmtInt(data.clears) + " clears"),
    kpi("Deaths", fmtInt(data.deaths), data.has_losses ? "lost blinds" : "losses not recorded"),
    kpi(
      "Most common death",
      death.blind ? "A" + death.ante + " · " + death.blind : "–",
      death.deaths ? fmtInt(death.deaths) + " deaths" : "no losses yet"
    ),
    kpi(
      "Most cleared",
      cleared.blind ? "A" + cleared.ante + " · " + cleared.blind : "–",
      cleared.clears ? fmtInt(cleared.clears) + " clears" : "no clears yet"
    ),
    kpi("Avg p_clear", pct(data.avg_p_clear, 1), "on clears with feedback")
  );
}
function renderBlindsGrid() {
  const host = byId("blinds-grid");
  const data = ui.blindsData || {};
  byId("blinds-note").textContent = data.has_losses
    ? "Final-blind wins and losses included."
    : "Lost-blinds are not recorded for this run yet; showing clears only.";
  const grid = data.grid || [];
  if (!grid.length) {
    host.replaceChildren(el("div", "empty", "No blind outcomes recorded yet."));
    return;
  }
  const byAnte = new Map();
  grid.forEach((item) => {
    const ante = item.ante === null || item.ante === undefined ? "?" : item.ante;
    if (!byAnte.has(ante)) byAnte.set(ante, {});
    byAnte.get(ante)[item.blind] = item;
  });
  const table = el("table");
  const thead = el("thead");
  const head = el("tr");
  ["ante", "small", "big", "boss"].forEach((label, index) =>
    head.append(el("th", index ? "num" : null, label))
  );
  thead.append(head);
  const tbody = el("tbody");
  [...byAnte.entries()]
    .sort((left, right) => Number(left[0]) - Number(right[0]))
    .forEach(([ante, cells]) => {
      const row = el("tr");
      row.append(el("td", "num", ante));
      ["small", "big", "boss"].forEach((blind) => row.append(blindCell(cells[blind])));
      tbody.append(row);
    });
  table.append(thead, tbody);
  host.replaceChildren(table);
}
function renderBlindsLeaders(hostId, rows, mode) {
  const host = byId(hostId);
  const items = (rows || []).slice(0, 12);
  if (!items.length) {
    host.replaceChildren(el("div", "empty", mode === "death" ? "No recorded losses yet." : "No clears yet."));
    return;
  }
  const table = el("table");
  const thead = el("thead");
  const head = el("tr");
  const labels = ["ante", "blind", mode === "death" ? "deaths" : "clears", "attempts", "rate"];
  if (mode === "death") labels.push("share");
  labels.forEach((label, index) =>
    head.append(el("th", index > 1 ? "num" : null, label))
  );
  thead.append(head);
  const tbody = el("tbody");
  items.forEach((item) => {
    const row = el("tr");
    row.append(el("td", "num", item.ante === null ? "?" : item.ante));
    row.append(el("td", null, item.blind || "?"));
    row.append(el("td", "num", fmtInt(mode === "death" ? item.deaths : item.clears)));
    row.append(el("td", "num", fmtInt(item.attempts)));
    row.append(el("td", "num", pct(item.clear_rate, 0)));
    if (mode === "death") {
      row.append(el("td", "num", item.death_share === null || item.death_share === undefined ? "–" : pct(item.death_share, 0)));
    }
    tbody.append(row);
  });
  table.append(thead, tbody);
  host.replaceChildren(table);
}
function renderBlindsChart() {
  const host = byId("chart-blinds");
  host.replaceChildren();
  const data = ui.blindsData || {};
  const deaths = (data.death_leaders || []).slice(0, 12);
  if (!deaths.length) {
    host.append(el("div", "empty", "No recorded losses yet."));
    return;
  }
  const max = Math.max(1, ...deaths.map((item) => item.deaths));
  const list = el("div", "item-bars");
  deaths.forEach((item) => {
    const line = el("div", "item-bar-row");
    const label = el("span", "item-bar-label", "A" + item.ante + " " + item.blind);
    const track = el("div", "item-bar-track");
    const fill = el("span", "bought");
    fill.style.background = "var(--red)";
    fill.style.width = (item.deaths / max) * 100 + "%";
    track.append(fill);
    line.append(label, track, el("span", "item-bar-values", fmtInt(item.deaths) + " deaths"));
    list.append(line);
  });
  host.append(list);
}
function renderBlinds() {
  renderBlindsKpis();
  renderBlindsGrid();
  renderBlindsLeaders("blinds-death-leaders", (ui.blindsData || {}).death_leaders, "death");
  renderBlindsLeaders("blinds-clear-leaders", (ui.blindsData || {}).clear_leaders, "clear");
  renderBlindsChart();
}

function applyTab() {
  document.querySelectorAll("#tabs button").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === ui.tab);
  });
  byId("panel-general").hidden = ui.tab !== "general";
  byId("panel-shop").hidden = ui.tab !== "shop";
  byId("panel-items").hidden = ui.tab !== "items";
  byId("panel-synergy").hidden = ui.tab !== "synergy";
  byId("panel-blinds").hidden = ui.tab !== "blinds";
}
function showTab(name, options) {
  ui.tab =
    name === "shop" || name === "items" || name === "synergy" || name === "blinds"
      ? name
      : "general";
  applyTab();
  if (!options || options.hash !== false) setHash({tab: ui.tab});
  if (ui.tab === "shop") {
    if (!ui.shopLoaded) loadShop();
    else renderShop();
  } else if (ui.tab === "items") {
    renderCurrentItems();
    if (!ui.itemsLoaded || ui.itemsDirty) loadItems();
  } else if (ui.tab === "synergy") {
    if (!ui.synergySourcesLoaded) {
      loadSynergySources().then(loadSynergy);
    } else {
      loadSynergy();
    }
  } else if (ui.tab === "blinds") {
    loadBlinds();
  } else {
    resizeCharts();
  }
}

function render() {
  const data = {
    run_dir: ui.runDir,
    summary: ui.summary || {},
    status: ui.status || {},
    counts: ui.counts || {},
    metric_catalog: ui.catalog || []
  };
  ensureSelectedMetrics(data.metric_catalog);
  renderHeader(data);
  renderKpis(data);
  rebuildMetricPicker(data.metric_catalog);
  renderMetricChips(data.metric_catalog);
  renderCharts(data);
  renderBlindResults();
  renderRuns();
  renderSelectedRun();
  renderEvents();
  renderEpisodes();
  if (ui.tab === "items") {
    renderCurrentItems();
    if (ui.itemsLoaded) renderItemCharts();
  } else if (ui.tab === "shop" && ui.shopLoaded) {
    renderShop();
  } else if (ui.tab === "synergy" && ui.synergyData) {
    renderSynergy();
  } else if (ui.tab === "blinds" && ui.blindsLoaded) {
    renderBlinds();
  }
}

function mergeRows(existing, incoming, cap) {
  const seen = new Set(existing.map((row) => row._id));
  const merged = existing.slice();
  incoming.forEach((row) => {
    if (!seen.has(row._id)) merged.push(row);
  });
  merged.sort((left, right) => (num(left._id) || 0) - (num(right._id) || 0));
  return merged.slice(-cap);
}
function ensureSelectedRun() {
  const wanted = new URLSearchParams(window.location.hash.slice(1)).get("run");
  if (wanted && ui.runs.some((run) => run.key === wanted)) ui.selectedRun = wanted;
  if (!ui.selectedRun || !ui.runs.some((run) => run.key === ui.selectedRun)) {
    ui.selectedRun = ui.runs.length ? ui.runs[0].key : null;
  }
}
async function fetchSeries(spec) {
  const params = new URLSearchParams({
    key: spec.key,
    rolling: String(spec.rolling || 1),
    points: "2000"
  });
  const response = await fetch("/api/series?" + params, {cache: "no-store"});
  if (!response.ok) throw new Error("series HTTP " + response.status);
  return response.json();
}
async function loadSeries() {
  const specs = CHART_SPECS.slice();
  ui.metrics.forEach((key) => {
    specs.push({tag: "metric:" + key, key, rolling: 1});
  });
  const throughput = fetch("/api/throughput?window=20&points=500", {
    cache: "no-store"
  })
    .then((response) => (response.ok ? response.json() : null))
    .catch(() => null);
  const results = await Promise.all([
    ...specs.map(async (spec) => {
      try {
        return [spec.tag, await fetchSeries(spec)];
      } catch (error) {
        return [spec.tag, {key: spec.key, rolling: spec.rolling, points: [], total: 0, bucket: 1}];
      }
    }),
    throughput.then((payload) => [
      "throughput",
      payload || {points: [], total: 0, window: 20}
    ])
  ]);
  const next = Object.assign({}, ui.series);
  results.forEach(([tag, payload]) => { next[tag] = payload; });
  ui.series = next;
}
async function loadMetricSeries(key) {
  try {
    ui.series["metric:" + key] = await fetchSeries({key, rolling: 1});
    renderMetricChart();
  } catch (error) {
    /* the chart keeps its empty state */
  }
}
async function loadRunDecisions(episode) {
  if (episode === null || episode === undefined) return;
  ui.runDecisionsLoading = true;
  renderSelectedRun();
  try {
    const response = await fetch(
      "/api/decisions?episode=" + encodeURIComponent(episode) + "&limit=100",
      {cache: "no-store"}
    );
    if (!response.ok) throw new Error("HTTP " + response.status);
    ui.runDecisions = await response.json();
  } catch (error) {
    ui.runDecisions = [];
  } finally {
    ui.runDecisionsLoading = false;
    renderSelectedRun();
    renderEvents();
  }
}
async function loadBootstrap() {
  const response = await fetch("/api/bootstrap", {cache: "no-store"});
  if (!response.ok) throw new Error("HTTP " + response.status);
  const data = await response.json();
  ui.runDir = data.run_dir;
  ui.runId = data.run_id;
  ui.summary = data.summary || {};
  ui.status = data.status || {};
  ui.counts = data.counts || {};
  ui.catalog = data.metric_catalog || [];
  ui.runs = data.runs || [];
  ui.blindSummary = data.blind_summary || [];
  ui.episodes = (data.episodes && data.episodes.episodes) || [];
  ui.episodeTotal = (data.episodes && data.episodes.total) || 0;
  ui.episodeOffset = 0;
  ui.episodeLimit = (data.episodes && data.episodes.limit) || EPISODE_LIMIT;
  ui.decisions = data.decisions || [];
  ui.events = data.events || [];
  ui.maxIds = data.max_ids || {episode: -1, decision: 0, event: 0};
  ui.latestRow = ui.episodes.length ? ui.episodes[0] : null;
  ui.runDecisions = [];
  ui.loaded = true;
  ensureSelectedMetrics(ui.catalog);
  ensureSelectedRun();
  await loadSeries();
  if (ui.selectedRun) {
    const run = ui.runs.find((item) => item.key === ui.selectedRun);
    if (run && run.episode !== null) await loadRunDecisions(run.episode);
  }
  if (ui.tab === "items") {
    applyTab();
    loadItems();
  } else if (ui.tab === "shop") {
    applyTab();
    loadShop();
  } else if (ui.tab === "synergy") {
    applyTab();
    loadSynergySources().then(loadSynergy);
  } else if (ui.tab === "blinds") {
    applyTab();
    loadBlinds();
  }
}
async function loadUpdate() {
  const params = new URLSearchParams({
    after_episode: String(ui.maxIds.episode),
    after_decision: String(ui.maxIds.decision),
    after_event: String(ui.maxIds.event)
  });
  const response = await fetch("/api/update?" + params, {cache: "no-store"});
  if (!response.ok) throw new Error("HTTP " + response.status);
  const data = await response.json();
  ui.status = data.status || ui.status;
  ui.counts = data.counts || ui.counts;
  ui.runs = data.runs || ui.runs;
  ui.blindSummary = data.blind_summary || ui.blindSummary;
  if (data.catalog) ui.catalog = data.catalog;
  const fresh = data.episodes || [];
  if (fresh.length) {
    ui.episodeTotal = (data.counts && data.counts.episodes) || ui.episodeTotal;
    ui.latestRow = fresh[fresh.length - 1];
    if (ui.episodeOffset === 0) {
      const known = new Set(ui.episodes.map((row) => row.episode));
      const added = fresh.filter((row) => !known.has(row.episode)).reverse();
      ui.episodes = added.concat(ui.episodes).slice(0, ui.episodeLimit);
      ui.latestRow = ui.episodes.length ? ui.episodes[0] : ui.latestRow;
    }
    ensureSelectedMetrics(ui.catalog);
    await loadSeries();
    if (ui.tab === "items") {
      ui.itemsDirty = true;
      loadItems();
    } else if (ui.tab === "synergy") {
      loadSynergy();
    } else if (ui.tab === "blinds") {
      loadBlinds();
    }
  }
  ui.decisions = mergeRows(ui.decisions, data.decisions || [], 200);
  ui.events = mergeRows(ui.events, data.events || [], 200);
  ui.maxIds = data.max_ids || ui.maxIds;
  if (ui.selectedRun) {
    const mine = (data.decisions || []).filter(
      (event) => eventRunKey(event) === ui.selectedRun
    );
    if (mine.length) ui.runDecisions = mergeRows(ui.runDecisions, mine, 200);
  }
}
async function fetchEpisodePage(offset) {
  const params = new URLSearchParams({
    offset: String(Math.max(0, offset)),
    limit: String(ui.episodeLimit)
  });
  if (ui.episodeFilter === "win") params.set("win", "1");
  else if (ui.episodeFilter === "loss") params.set("win", "0");
  else if (ui.episodeFilter === "fixture") params.set("fixture", "1");
  try {
    const response = await fetch("/api/episodes?" + params, {cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    ui.episodes = data.episodes || [];
    ui.episodeTotal = data.total || 0;
    ui.episodeOffset = data.offset || 0;
    if (ui.episodeOffset === 0 && ui.episodes.length) ui.latestRow = ui.episodes[0];
    renderEpisodes();
  } catch (error) {
    byId("fetch-status").textContent = "episode page failed";
  }
}

async function refresh() {
  if (ui.dragging || ui.loading) return;
  ui.loading = true;
  try {
    if (!ui.loaded) await loadBootstrap();
    else await loadUpdate();
    render();
    byId("fetch-status").textContent = "polled " + new Date().toLocaleTimeString();
  } catch (error) {
    byId("fetch-status").textContent = "update failed: " + error.message;
  } finally {
    ui.loading = false;
  }
}

function schedule() {
  byId("auto-refresh").checked = ui.auto;
  if (ui.timer) clearInterval(ui.timer);
  ui.timer = null;
  if (ui.auto) {
    ui.timer = setInterval(() => {
      if (!document.hidden) refresh();
    }, Math.max(200, REFRESH_SECONDS * 1000));
  }
}

byId("auto-refresh").addEventListener("change", (event) => {
  ui.auto = Boolean(event.target.checked);
  localStorage.setItem("jimbo.auto-refresh", ui.auto ? "1" : "0");
  schedule();
});
byId("metric-add").addEventListener("click", () => {
  const select = byId("metric-select");
  const key = select.value;
  if (!key || ui.metrics.includes(key) || ui.metrics.length >= 6) return;
  ui.metrics.push(key);
  renderMetricChips(ui.catalog);
  loadMetricSeries(key);
});
byId("event-selected-only").addEventListener("change", (event) => {
  ui.eventSelectedOnly = Boolean(event.target.checked);
  renderEvents();
});
byId("ep-prev").addEventListener("click", () => {
  fetchEpisodePage(Math.max(0, ui.episodeOffset - ui.episodeLimit));
});
byId("ep-next").addEventListener("click", () => {
  fetchEpisodePage(ui.episodeOffset + ui.episodeLimit);
});
byId("ep-filter").addEventListener("change", (event) => {
  ui.episodeFilter = event.target.value;
  fetchEpisodePage(0);
});
document.querySelectorAll("#tabs button").forEach((button) => {
  button.addEventListener("click", () => showTab(button.dataset.tab));
});
byId("item-kind").addEventListener("change", (event) => {
  ui.itemKind = event.target.value;
  loadItems();
});
byId("item-sort").addEventListener("change", (event) => {
  ui.itemSort = event.target.value;
  loadItems();
});
byId("item-min").addEventListener("change", (event) => {
  ui.itemMin = Math.max(0, Number(event.target.value) || 0);
  loadItems();
});
byId("item-search").addEventListener("input", (event) => {
  ui.itemSearch = event.target.value;
  renderItemTable();
});
byId("shop-window").addEventListener("change", (event) => {
  ui.shopWindow = Number(event.target.value) || 0;
  ui.shopLoaded = false;
  loadShop();
});
byId("shop-refresh").addEventListener("click", () => {
  ui.shopLoaded = false;
  loadShop();
});
byId("shop-kind").addEventListener("change", (event) => {
  ui.shopKind = event.target.value;
  renderShop();
});
byId("shop-stage").addEventListener("change", (event) => {
  ui.shopStage = event.target.value;
  renderShopOccupancy();
});
byId("inspector-close").addEventListener("click", closeRunInspector);
byId("inspector-refresh").addEventListener("click", () => {
  if (ui.inspectorEpisode !== null) loadRunInspector(ui.inspectorEpisode);
});
byId("inspector-stage").addEventListener("change", (event) => {
  ui.inspectorStage = event.target.value;
  if (ui.inspectorData) renderInspectorDecisions(ui.inspectorData);
});
byId("run-inspector").addEventListener("click", (event) => {
  if (event.target.id === "run-inspector") closeRunInspector();
});
byId("run-rows").addEventListener("dblclick", (event) => {
  const row = event.target.closest("tr");
  const episode = row ? num(row.dataset.episode) : null;
  if (episode !== null) {
    event.preventDefault();
    openRunInspector(episode);
  }
});
byId("episode-rows").addEventListener("dblclick", (event) => {
  const row = event.target.closest("tr");
  const episode = row ? num(row.dataset.episode) : null;
  if (episode !== null) {
    event.preventDefault();
    openRunInspector(episode);
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && ui.inspectorOpen) closeRunInspector();
});
byId("synergy-source").addEventListener("change", (event) => {
  const [kind, ...rest] = event.target.value.split("|");
  ui.synergySource = {kind, key: rest.join("|")};
  loadSynergy();
});
byId("synergy-target-kind").addEventListener("change", (event) => {
  ui.synergyTargetKind = event.target.value;
  loadSynergy();
});
byId("synergy-sort").addEventListener("change", (event) => {
  ui.synergySort = event.target.value;
  loadSynergy();
});
byId("synergy-min").addEventListener("change", (event) => {
  ui.synergyMin = Math.max(0, Number(event.target.value) || 0);
  loadSynergy();
});
window.addEventListener("resize", () => {
  resizeCharts();
  if (ui.tab === "items" && ui.itemsLoaded) renderItemCharts();
});
window.addEventListener("mouseup", () => { ui.dragging = false; });

const initialTab = hashState().get("tab");
ui.tab =
  initialTab === "shop" ||
  initialTab === "items" ||
  initialTab === "synergy" ||
  initialTab === "blinds"
    ? initialTab
    : "general";
applyTab();
const initialInspect = num(hashState().get("inspect"));
if (initialInspect !== null) openRunInspector(initialInspect);

schedule();
refresh();
</script>
</body>
</html>
"""


def render_index(refresh_seconds: float = DEFAULT_REFRESH) -> str:
    return HTML_PAGE.replace(
        "__REFRESH_SECONDS__", json.dumps(max(0.2, float(refresh_seconds)))
    )


# --- CLI --------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Serve a local dashboard for one online_q run directory. "
            "Reads telemetry.sqlite3 (imported from JSONL when missing) "
            "and summary.json."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="run directory, for example datasets/runs/online_q_example",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--refresh",
        type=float,
        default=DEFAULT_REFRESH,
        help="browser polling interval in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--stale-after",
        type=float,
        default=DEFAULT_STALE_AFTER,
        help="seconds without a file update before a run is stale (default: 60)",
    )
    parser.add_argument(
        "--metrics-limit",
        type=int,
        default=DEFAULT_METRICS_LIMIT,
        help="recent metrics rows returned by /api/state (default: 1200)",
    )
    parser.add_argument(
        "--events-limit",
        type=int,
        default=DEFAULT_EVENTS_LIMIT,
        help="recent events returned by /api/state (default: 400)",
    )
    parser.add_argument(
        "--decision-retention",
        type=int,
        default=run_db.DEFAULT_RETENTION,
        help=(
            "episodes of decision history kept in SQLite; 0 keeps everything "
            f"(default: {run_db.DEFAULT_RETENTION})"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_dir():
        print(
            f"dashboard error: run directory not found: {run_dir}",
            file=sys.stderr,
        )
        return 2
    try:
        server = create_server(
            run_dir,
            host=args.host,
            port=args.port,
            refresh=args.refresh,
            stale_after=args.stale_after,
            metrics_limit=args.metrics_limit,
            events_limit=args.events_limit,
            decision_retention=args.decision_retention,
        )
    except OSError as error:
        print(f"dashboard error: {error}", file=sys.stderr)
        return 2
    host, port = server.server_address[:2]
    print(
        f"Jimbo dashboard: http://{host}:{port}  (run dir: {run_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_EVENTS_LIMIT",
    "DEFAULT_METRICS_LIMIT",
    "DEFAULT_REFRESH",
    "DEFAULT_STALE_AFTER",
    "DashboardHandler",
    "DashboardServer",
    "build_state",
    "create_server",
    "main",
    "metric_catalog",
    "read_jsonl",
    "read_summary",
    "render_index",
    "rolling_series",
    "run_status",
]
