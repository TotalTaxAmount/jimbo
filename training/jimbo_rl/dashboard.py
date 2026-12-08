"""Local, standard-library-only training dashboard for ``online_q`` runs.

Run from ``training/``::

    python -m jimbo_rl.dashboard --run-dir ../datasets/runs/online_q_example

The server reads ``metrics.jsonl``, ``summary.json`` and ``events.jsonl`` from
the run directory. It never imports PyTorch and never writes to the run. A
missing file is fine, malformed or partially written JSONL lines are skipped,
and the page polls ``/api/state`` at the configured refresh interval.

Design notes:

* one bounded state payload for the whole page;
* embedded HTML/CSS/JS with a tiny SVG chart implementation;
* no external scripts, fonts, frameworks, animations, or glow effects;
* the metric catalog is discovered from the rows, so new numeric fields appear
  in the training-metric picker without a dashboard change;
* only public telemetry is displayed. The dashboard never reconstructs hidden
  card or Joker identities from observations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_REFRESH = 1.0
DEFAULT_METRICS_LIMIT = 1200
DEFAULT_EVENTS_LIMIT = 400
DEFAULT_STALE_AFTER = 60.0

METRICS_FILENAME = "metrics.jsonl"
SUMMARY_FILENAME = "summary.json"
EVENTS_FILENAME = "events.jsonl"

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
    for name in (METRICS_FILENAME, SUMMARY_FILENAME, EVENTS_FILENAME):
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
        if parsed.path == "/api/state":
            query = parse_qs(parsed.query)
            metrics_limit = _query_limit(
                query, "metrics_limit", self.server.metrics_limit, 5000
            )
            events_limit = _query_limit(
                query, "events_limit", self.server.events_limit, 2000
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
) -> DashboardServer:
    """Create (but do not start) a dashboard server."""

    server = DashboardServer((host, port), DashboardHandler)
    server.run_dir = Path(run_dir)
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
@media (max-width: 920px) {
  .grid.two { grid-template-columns: minmax(0, 1fr); }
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
.feed-wrap td.detail { max-width: 240px; overflow: hidden; text-overflow: ellipsis; }
.bars { display: flex; flex-direction: column; gap: 5px; }
.bar-row { display: grid; grid-template-columns: minmax(90px, 1.2fr) 2fr minmax(44px, auto); align-items: center; gap: 8px; }
.bar-row .bar-label { color: var(--muted); font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar-row .bar-track { height: 9px; background: #eceff2; border-radius: 2px; overflow: hidden; }
.bar-row .bar-fill { height: 100%; background: var(--accent); }
.bar-row .bar-value { text-align: right; font-size: 11px; font-variant-numeric: tabular-nums; color: var(--muted); }
.footer { color: var(--muted); font-size: 11px; padding: 12px 22px 22px; max-width: 1560px; margin: 0 auto; }
.footer code { font-family: var(--mono); }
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
<main>
  <section id="kpis" class="kpis" aria-label="Key metrics"></section>

  <section class="grid">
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
    <article class="card">
      <div class="card-head"><h2>Action mix</h2><span class="muted">cumulative counts</span></div>
      <div id="chart-actions"></div>
    </article>
    <article class="card">
      <div class="card-head"><h2>Final ante</h2><span class="muted">histogram</span></div>
      <div id="chart-histogram" class="chart"></div>
    </article>
    <article class="card wide">
      <div class="card-head">
        <h2>Training metrics</h2>
        <div class="picker">
          <select id="metric-select" aria-label="Metric to add"></select>
          <button id="metric-add" type="button">Add</button>
        </div>
      </div>
      <div id="metric-chips" class="chips"></div>
      <div id="chart-metrics" class="chart"></div>
    </article>
  </section>

  <section class="grid two">
    <article class="card">
      <div class="card-head"><h2>Current decision</h2><span id="decision-meta" class="muted"></span></div>
      <div id="decision-body" class="decision-body muted">No decision events yet.</div>
    </article>
    <article class="card">
      <div class="card-head"><h2>Live events</h2><span id="event-count" class="muted"></span></div>
      <div class="table-wrap feed-wrap">
        <table>
          <thead><tr><th>time</th><th>event</th><th>ep</th><th>stage</th><th>ante</th><th>action</th><th class="num">score</th><th class="num">money</th><th>detail</th></tr></thead>
          <tbody id="event-rows"></tbody>
        </table>
      </div>
    </article>
  </section>

  <section class="card">
    <div class="card-head"><h2>Episodes</h2><span class="muted">last 100</span></div>
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th class="num">ep</th><th class="num">seed</th><th>result</th>
          <th class="num">ante</th><th class="num">steps</th><th class="num">reward</th>
          <th class="num">loss</th><th class="num">q_return</th><th class="num">q_win</th>
          <th class="num">epsilon</th><th>fixture</th>
        </tr></thead>
        <tbody id="episode-rows"></tbody>
      </table>
    </div>
  </section>
</main>
<footer class="footer">
  Reads <code>metrics.jsonl</code>, <code>summary.json</code> and
  <code>events.jsonl</code> from the run directory. Public telemetry only; no
  hidden card or Joker identities.
</footer>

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
  last: null
};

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

/* --- SVG line chart ------------------------------------------------------ */
const SVG_NS = "http://www.w3.org/2000/svg";
function svgNode(name, attrs) {
  const node = document.createElementNS(SVG_NS, name);
  Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, String(value)));
  return node;
}
function renderLineChart(host, series, opts) {
  const options = opts || {};
  host.replaceChildren();
  const usable = series.filter((item) => item.points && item.points.length);
  if (!usable.length) {
    host.append(el("div", "empty", "No data yet."));
    return;
  }
  const width = Math.max(host.clientWidth || 520, 280);
  const height = options.height || 190;
  const pad = {left: 46, right: 12, top: 10, bottom: 24};
  const points = usable.flatMap((item) => item.points);
  let xMin = Math.min(...points.map((p) => p.x));
  let xMax = Math.max(...points.map((p) => p.x));
  if (xMin === xMax) { xMin -= 0.5; xMax += 0.5; }
  let values = points.map((p) => p.y);
  let yMin = options.yMin !== undefined ? options.yMin : Math.min(...values);
  let yMax = options.yMax !== undefined ? options.yMax : Math.max(...values);
  if (options.yMin === undefined && yMin > 0) yMin = 0;
  if (options.yMax === undefined && yMax < 0) yMax = 0;
  if (yMin === yMax) { yMin -= 1; yMax += 1; }
  if (options.yMin === undefined && options.yMax === undefined) {
    const span = yMax - yMin;
    yMin -= span * 0.04;
    yMax += span * 0.04;
  }
  const sx = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * (width - pad.left - pad.right);
  const sy = (y) => height - pad.bottom - ((y - yMin) / (yMax - yMin)) * (height - pad.top - pad.bottom);
  const svg = svgNode("svg", {
    viewBox: "0 0 " + width + " " + height,
    role: "img",
    "aria-label": options.label || "line chart"
  });
  const yTicks = 4;
  for (let tick = 0; tick <= yTicks; tick += 1) {
    const value = yMin + ((yMax - yMin) * tick) / yTicks;
    const y = sy(value);
    svg.append(svgNode("line", {
      x1: pad.left, x2: width - pad.right, y1: y, y2: y,
      stroke: "#e7eaee", "stroke-width": 1
    }));
    const label = svgNode("text", {
      x: pad.left - 6, y: y + 3, "text-anchor": "end",
      "font-size": 10, fill: "#687079"
    });
    label.textContent = options.percent ? Math.round(value * 100) + "%" : fmt(value, 1);
    svg.append(label);
  }
  const xTicks = [xMin, (xMin + xMax) / 2, xMax];
  xTicks.forEach((value, index) => {
    const x = sx(value);
    const label = svgNode("text", {
      x: x, y: height - 6,
      "text-anchor": index === 0 ? "start" : index === xTicks.length - 1 ? "end" : "middle",
      "font-size": 10, fill: "#687079"
    });
    label.textContent = fmtInt(value);
    svg.append(label);
  });
  usable.forEach((item, seriesIndex) => {
    const color = item.color || PALETTE[seriesIndex % PALETTE.length];
    let path = "";
    let drawing = false;
    item.points.forEach((point) => {
      if (!Number.isFinite(point.y)) { drawing = false; return; }
      const command = drawing ? "L" : "M";
      path += command + sx(point.x).toFixed(2) + " " + sy(point.y).toFixed(2) + " ";
      drawing = true;
    });
    if (path) {
      svg.append(svgNode("path", {
        d: path.trim(), fill: "none", stroke: color,
        "stroke-width": 1.8, "stroke-linejoin": "round", "stroke-linecap": "round"
      }));
    }
    const last = item.points[item.points.length - 1];
    if (last && Number.isFinite(last.y)) {
      svg.append(svgNode("circle", {
        cx: sx(last.x), cy: sy(last.y), r: 2.3, fill: color
      }));
    }
  });
  host.append(svg);
  const legend = el("div", "legend");
  usable.forEach((item, index) => {
    const entry = el("span");
    const swatch = el("span", "swatch");
    swatch.style.background = item.color || PALETTE[index % PALETTE.length];
    entry.append(swatch, document.createTextNode(item.label));
    legend.append(entry);
  });
  host.append(legend);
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
  const barWidth = Math.max(4, slot * 0.62);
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
    svg.append(svgNode("rect", {
      x: x, y: pad.top + plotHeight - barHeight,
      width: barWidth, height: Math.max(0, barHeight),
      fill: options.color || "#2f64d6"
    }));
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
  node.append(el("div", "label", label), el("div", "value", value), el("div", "sub", sub || ""));
  return node;
}

function renderKpis(data) {
  const host = byId("kpis");
  host.replaceChildren();
  const summary = data.summary || {};
  const rows = data.metrics || [];
  const events = data.events || [];
  const latest = rows.length ? rows[rows.length - 1] : {};
  const lastEval = (summary.eval_history && summary.eval_history.length)
    ? summary.eval_history[summary.eval_history.length - 1]
    : latestEvent(events, "eval");
  const fresh = summary.fresh || {};
  const episodes = num(summary.episodes_run) !== null ? summary.episodes_run
    : (num(latest.episodes_run) !== null ? latest.episodes_run : null);
  const wins = num(summary.wins) !== null ? summary.wins
    : (num(latest.cumulative_wins) !== null ? latest.cumulative_wins : null);
  const winRate = (num(wins) !== null && num(episodes)) ? Number(wins) / Number(episodes) : null;
  const freshRate = num(fresh.episodes) ? Number(fresh.wins || 0) / Number(fresh.episodes) : null;
  const epsilon = num(latest.epsilon) !== null ? latest.epsilon : summary.epsilon;
  const replay = num(latest.replay) !== null ? latest.replay : summary.replay_size;
  const steps = num(latest.training_steps) !== null ? latest.training_steps : summary.training_steps;
  host.append(
    kpi("Episodes", fmtInt(episodes), "failures " + fmtInt(summary.failures)),
    kpi("Wins", fmtInt(wins), "win rate " + pct(winRate)),
    kpi("Mean final ante", fmt(summary.mean_final_ante), "cumulative"),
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
  const number = num(row[key]);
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

function renderCharts(data) {
  const rows = data.metrics || [];
  renderLineChart(byId("chart-win"), [
    {label: "last 20", color: PALETTE[0], points: rollingFor(rows, winValue, 20)},
    {label: "last 50", color: PALETTE[1], points: rollingFor(rows, winValue, 50)}
  ], {percent: true, yMin: 0, yMax: 1, height: 170, label: "rolling win rate"});

  renderLineChart(byId("chart-ante"), [
    {label: "last 20", color: PALETTE[0], points: rollingFor(rows, (row) => metricValue(row, "final_ante"), 20)},
    {label: "last 50", color: PALETTE[1], points: rollingFor(rows, (row) => metricValue(row, "final_ante"), 50)}
  ], {yMin: 0, height: 170, label: "rolling mean final ante"});

  renderLineChart(byId("chart-reward"), [
    {label: "episode reward", color: PALETTE[0], points: seriesFor(rows, (row) => metricValue(row, "reward_sum"))},
    {label: "rolling 20", color: PALETTE[2], points: rollingFor(rows, (row) => metricValue(row, "reward_sum"), 20)}
  ], {height: 170, label: "reward"});

  renderLineChart(byId("chart-epsilon"), [
    {label: "epsilon", color: PALETTE[0], points: seriesFor(rows, (row) => metricValue(row, "epsilon"))}
  ], {yMin: 0, yMax: 1, height: 170, label: "epsilon"});

  let counts = null;
  for (let index = rows.length - 1; index >= 0; index -= 1) {
    if (rows[index].action_counts && typeof rows[index].action_counts === "object") {
      counts = rows[index].action_counts;
      break;
    }
  }
  const actionItems = counts ? Object.entries(counts)
    .map(([key, value]) => ({label: key, value: Number(value) || 0}))
    .sort((left, right) => right.value - left.value)
    .slice(0, 14) : [];
  renderBars(byId("chart-actions"), actionItems);

  let histogram = null;
  for (let index = rows.length - 1; index >= 0; index -= 1) {
    if (rows[index].ante_histogram && typeof rows[index].ante_histogram === "object") {
      histogram = rows[index].ante_histogram;
      break;
    }
  }
  if (!histogram) {
    histogram = {};
    rows.forEach((row) => {
      if (row.win === undefined) return;
      const ante = Number(row.final_ante);
      if (Number.isFinite(ante)) histogram[ante] = (histogram[ante] || 0) + 1;
    });
  }
  const anteItems = Object.entries(histogram)
    .map(([key, value]) => ({label: key, value: Number(value) || 0}))
    .sort((left, right) => Number(left.label) - Number(right.label));
  renderColumns(byId("chart-histogram"), anteItems, {label: "final ante histogram"});

  renderMetricChart(rows, data.metric_catalog || []);
}

function labelForMetric(catalog, key) {
  const entry = catalog.find((item) => item.key === key);
  return entry ? entry.label : key;
}
function ensureSelectedMetrics(catalog) {
  const available = new Set(catalog.map((entry) => entry.key));
  ui.metrics = ui.metrics.filter((key) => available.has(key));
  if (!ui.metrics.length) {
    DEFAULT_METRICS.forEach((family) => {
      if (ui.metrics.length >= 4) return;
      const key = family.find(
        (candidate) => available.has(candidate) && !ui.metrics.includes(candidate)
      );
      if (key) ui.metrics.push(key);
    });
    if (!ui.metrics.length && catalog.length) ui.metrics.push(catalog[0].key);
  }
}
function rebuildMetricPicker(catalog) {
  const select = byId("metric-select");
  const previous = select.value;
  select.replaceChildren();
  catalog.forEach((entry) => {
    const option = el("option", null, entry.label + "  (" + entry.key + ")");
    option.value = entry.key;
    select.append(option);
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
      if (ui.last) {
        renderMetricChips(ui.last.metric_catalog || []);
        renderMetricChart(ui.last.metrics || [], ui.last.metric_catalog || []);
      }
    });
    chip.append(swatch, label, remove);
    host.append(chip);
  });
}
function renderMetricChart(rows, catalog) {
  ensureSelectedMetrics(catalog);
  const series = ui.metrics.map((key, index) => ({
    label: labelForMetric(catalog, key),
    color: PALETTE[index % PALETTE.length],
    points: seriesFor(rows, (row) => metricValue(row, key))
  }));
  renderLineChart(byId("chart-metrics"), series, {height: 220, label: "training metrics"});
}

function renderDecision(data) {
  const body = byId("decision-body");
  const meta = byId("decision-meta");
  const events = data.events || [];
  const decision = latestEvent(events, "decision");
  if (!decision) {
    body.className = "decision-body muted";
    body.textContent = "No decision events yet.";
    meta.textContent = "";
    return;
  }
  body.className = "decision-body";
  body.replaceChildren();
  meta.textContent = "episode " + (decision.episode === null || decision.episode === undefined ? "–" : decision.episode)
    + " · seed " + (decision.seed === null || decision.seed === undefined ? "–" : decision.seed)
    + " · step " + (decision.step === null || decision.step === undefined ? "–" : decision.step);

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
  body.append(facts);

  const target = Number(decision.target);
  const score = Number(decision.score);
  const ratio = Number(decision.score_ratio);
  const fraction = Number.isFinite(ratio) ? Math.max(0, Math.min(1, ratio))
    : (Number.isFinite(target) && target > 0 && Number.isFinite(score) ? Math.max(0, Math.min(1, score / target)) : 0);
  const scoreLine = el("div", "score-line");
  const bar = el("div", "bar");
  const fill = el("span");
  fill.style.width = (fraction * 100).toFixed(1) + "%";
  bar.append(fill);
  scoreLine.append(
    bar,
    el("span", "numbers", "score " + fmt(score, 0) + " / " + fmt(target, 0)
      + " · " + pct(fraction, 0))
  );
  body.append(scoreLine);

  const micro = decision.micro_context || {};
  const source = micro.current_blind || micro.last_blind;
  const microParts = [];
  if (source) {
    if (num(source.p_clear) !== null) microParts.push("p_clear " + pct(source.p_clear));
    if (num(source.expected_cash) !== null) microParts.push("expected_cash " + fmt(source.expected_cash, 1));
  }
  if (micro.last_blind && typeof micro.last_blind.cleared === "boolean") {
    microParts.push(micro.last_blind.cleared ? "last blind cleared" : "last blind failed");
  }
  body.append(el("div", "micro-line", "micro_context: " + (microParts.length ? microParts.join(" · ") : "–")));

  const keys = Array.isArray(decision.legal_actions) ? decision.legal_actions : [];
  const values = Array.isArray(decision.q_values) ? decision.q_values : [];
  const table = el("table", "legal-table");
  const thead = el("thead");
  const headRow = el("tr");
  ["#", "legal action", "Q value", ""].forEach((label) => headRow.append(el("th", null, label)));
  thead.append(headRow);
  const tbody = el("tbody");
  keys.forEach((key, index) => {
    const row = el("tr", index === decision.chosen ? "chosen" : null);
    row.append(el("td", "num", index));
    row.append(el("td", "key", key === null ? "–" : key));
    row.append(el("td", "num q", num(values[index]) === null ? "–" : fmt(values[index], 4)));
    const marker = index === decision.chosen ? el("span", "badge explore", "chosen") : el("td");
    if (index === decision.chosen) {
      const cell = el("td");
      cell.append(marker);
      row.append(cell);
    } else {
      row.append(el("td"));
    }
    tbody.append(row);
  });
  table.append(thead, tbody);
  if (keys.length) {
    body.append(table);
  } else {
    body.append(el("div", "muted", "No legal action list in this event."));
  }
}

function eventDetail(event) {
  if (event.event === "decision") {
    const parts = [];
    if (event.score !== undefined) parts.push("score " + fmt(event.score, 0));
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

function renderEvents(data) {
  const events = (data.events || []).slice(-80).reverse();
  const body = byId("event-rows");
  body.replaceChildren();
  byId("event-count").textContent = events.length + " shown";
  events.forEach((event) => {
    const row = el("tr");
    row.append(el("td", "muted", clock(event.ts)));
    row.append(el("td", null, String(event.event || "–")));
    row.append(el("td", "num", event.episode === undefined || event.episode === null ? "–" : event.episode));
    row.append(el("td", null, event.stage || "–"));
    row.append(el("td", "num", event.ante === undefined || event.ante === null ? "–" : event.ante));
    let action = "–";
    if (event.event === "decision") action = event.chosen_key || "–";
    else if (event.event === "episode") action = event.failed ? "failed" : (event.win ? "win" : "loss");
    row.append(el("td", null, action));
    row.append(el("td", "num", event.score === undefined || event.score === null ? "–" : fmt(event.score, 0)));
    row.append(el("td", "num", event.money === undefined || event.money === null ? "–" : fmt(event.money, 0)));
    row.append(el("td", "detail", eventDetail(event)));
    body.append(row);
  });
}

function renderEpisodes(data) {
  const rows = (data.metrics || []).filter((row) => row.failed !== true).slice(-100).reverse();
  const body = byId("episode-rows");
  body.replaceChildren();
  rows.forEach((row) => {
    const line = el("tr");
    line.append(el("td", "num", row.episode === undefined ? "–" : row.episode));
    line.append(el("td", "num", row.seed === undefined || row.seed === null ? "–" : row.seed));
    const resultCell = el("td");
    resultCell.append(el("span", "badge " + (row.win ? "win" : "loss"), row.win ? "win" : "loss"));
    line.append(resultCell);
    line.append(el("td", "num", fmtInt(row.final_ante)));
    line.append(el("td", "num", fmtInt(row.steps)));
    line.append(el("td", "num", fmt(row.reward_sum)));
    line.append(el("td", "num", fmt(row.train_loss !== undefined ? row.train_loss : row.loss, 4)));
    line.append(el("td", "num", fmt(row.train_q_return_loss !== undefined ? row.train_q_return_loss : row.q_return_loss, 4)));
    line.append(el("td", "num", fmt(row.train_q_win_prob !== undefined ? row.train_q_win_prob : row.q_win_prob, 3)));
    line.append(el("td", "num", fmt(row.epsilon, 3)));
    line.append(el("td", null, row.fixture ? "yes" : ""));
    body.append(line);
  });
  if (!rows.length) {
    const row = el("tr");
    const cell = el("td", "muted", "No episodes yet.");
    cell.colSpan = 11;
    row.append(cell);
    body.append(row);
  }
}

function render(data) {
  ui.last = data;
  renderHeader(data);
  renderKpis(data);
  ensureSelectedMetrics(data.metric_catalog || []);
  rebuildMetricPicker(data.metric_catalog || []);
  renderMetricChips(data.metric_catalog || []);
  renderCharts(data);
  renderDecision(data);
  renderEvents(data);
  renderEpisodes(data);
}

async function refresh() {
  try {
    const response = await fetch("/api/state", {cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    render(data);
    byId("fetch-status").textContent = "polled " + new Date().toLocaleTimeString();
  } catch (error) {
    byId("fetch-status").textContent = "update failed";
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
  if (ui.last) {
    renderMetricChips(ui.last.metric_catalog || []);
    renderMetricChart(ui.last.metrics || [], ui.last.metric_catalog || []);
  }
});
window.addEventListener("resize", () => {
  if (ui.last) renderCharts(ui.last);
});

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
            "Reads metrics.jsonl, summary.json and events.jsonl."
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
