#!/usr/bin/env python3
"""Print aggregate progress for the T5 Q-search campaign.

This is read-only. It queries Nomad for allocation counts and scans the search
output directories on both workers. It does not touch running allocations.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_HOSTS = (
    ("dell", "compute@10.1.10.111", "/data/jimbo/t5_5k/search"),
    (
        "desktop",
        "totaltaxamount@10.1.10.20",
        "/home/compute/jimbo_data/jimbo/t5_5k/search",
    ),
)
RUN_RE = re.compile(r"^run_(\d+)\.jsonl(?:\.tmp\..*)?$")


@dataclass
class FileInfo:
    host: str
    name: str
    seed: int
    lines: int
    qstates: int
    last: dict[str, Any] | None
    in_progress: bool


@dataclass
class Aggregate:
    completed: dict[int, FileInfo] = field(default_factory=dict)
    running: dict[int, FileInfo] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def completed_records(self) -> int:
        return sum(info.lines for info in self.completed.values())

    def completed_qstates(self) -> int:
        return sum(info.qstates for info in self.completed.values())

    def live_records(self) -> int:
        return sum(info.lines for info in self.running.values())

    def live_qstates(self) -> int:
        return sum(info.qstates for info in self.running.values())

    def wins(self) -> int:
        return sum(
            1
            for info in self.completed.values()
            if info.last and info.last.get("won_game") is True
        )

    def losses(self) -> int:
        return sum(
            1
            for info in self.completed.values()
            if info.last and info.last.get("won_game") is False
        )

    def mean_ante(self) -> float | None:
        antes = [
            info.last.get("final_ante")
            for info in self.completed.values()
            if info.last and isinstance(info.last.get("final_ante"), (int, float))
        ]
        return sum(antes) / len(antes) if antes else None


def _nomad_counts(address: str, token: str, job: str) -> dict[str, int] | None:
    request = urllib.request.Request(
        address.rstrip("/") + f"/v1/job/{job}/allocations",
        headers={"X-Nomad-Token": token},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            allocations = json.load(response)
    except Exception as error:  # progress must not fail because Nomad is busy
        print(f"nomad warning: {error}", file=sys.stderr)
        return None

    counts: dict[str, int] = {}
    for allocation in allocations:
        status = allocation.get("ClientStatus", "unknown")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _remote_files(host: str, path: str) -> list[str]:
    command = f"""
cd {shlex.quote(path)} 2>/dev/null || exit 0
for f in run_*.jsonl run_*.jsonl.tmp.*; do
  [ -f "$f" ] || continue
  lines=$(/run/current-system/sw/bin/wc -l < "$f")
  qstates=$(/run/current-system/sw/bin/grep -c '"stats"' "$f" 2>/dev/null || true)
  last=$(/run/current-system/sw/bin/tail -n 1 "$f")
  printf '%s\\t%s\\t%s\\t%s\\n' "$f" "$lines" "$qstates" "$last"
done
"""
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, "/run/current-system/sw/bin/bash", "-s"],
        input=command,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{host}: {result.stderr.strip() or 'ssh failed'}")
    return [line for line in result.stdout.splitlines() if line]


def _collect(hosts: Iterable[tuple[str, str, str]]) -> Aggregate:
    aggregate = Aggregate()
    for label, ssh_host, path in hosts:
        try:
            lines = _remote_files(ssh_host, path)
        except Exception as error:
            aggregate.errors.append(str(error))
            continue

        for line in lines:
            parts = line.split("\t", 3)
            if len(parts) != 4:
                aggregate.errors.append(f"{label}: malformed remote line")
                continue
            name, count, qcount, raw_last = parts
            match = RUN_RE.match(name)
            if match is None:
                continue
            seed = int(match.group(1))
            in_progress = ".tmp." in name
            try:
                last = json.loads(raw_last)
            except json.JSONDecodeError:
                last = None
            info = FileInfo(
                host=label,
                name=name,
                seed=seed,
                lines=int(count),
                qstates=int(qcount or 0),
                last=last,
                in_progress=in_progress,
            )
            target = aggregate.running if in_progress else aggregate.completed
            existing = target.get(seed)
            if existing is None or info.lines > existing.lines:
                target[seed] = info

    # Completed files win over stale in-progress temp files.
    for seed in aggregate.completed:
        aggregate.running.pop(seed, None)
    return aggregate


def _line(total: int, counts: dict[str, int] | None, aggregate: Aggregate) -> str:
    done = len(aggregate.completed)
    live = len(aggregate.running)
    mean_ante = aggregate.mean_ante()
    counts_text = ""
    if counts is not None:
        counts_text = (
            f" | alloc running={counts.get('running', 0)} "
            f"pending={counts.get('pending', 0)} failed={counts.get('failed', 0)}"
        )
    errors_text = f" | scan_errors={len(aggregate.errors)}" if aggregate.errors else ""
    return (
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} "
        f"search {done}/{total} done | live={live}"
        f" | records={aggregate.completed_records()} "
        f"(live {aggregate.live_records()})"
        f" | qstates={aggregate.completed_qstates()} "
        f"(live {aggregate.live_qstates()})"
        f" | wins={aggregate.wins()} losses={aggregate.losses()} "
        f"mean_ante={mean_ante:.2f}" if mean_ante is not None else
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} "
        f"search {done}/{total} done | live={live} | records=0 | qstates=0"
    ) + counts_text + errors_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", default="t5-search-300c")
    parser.add_argument("--total", type=int, default=300)
    parser.add_argument(
        "--address",
        default=os.environ.get("NOMAD_ADDR", "http://10.1.10.219:4646"),
    )
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=60.0)
    args = parser.parse_args(argv)

    token = os.environ.get("NOMAD_TOKEN")
    while True:
        counts = (
            _nomad_counts(args.address, token, args.job) if token else None
        )
        aggregate = _collect(DEFAULT_HOSTS)
        print(_line(args.total, counts, aggregate), flush=True)
        for error in aggregate.errors:
            print(f"warning: {error}", file=sys.stderr, flush=True)
        if not args.watch:
            return 0
        time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
