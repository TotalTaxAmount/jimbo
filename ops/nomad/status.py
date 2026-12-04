#!/usr/bin/env python3
"""Small read-only Nomad status helper for the T5 data jobs."""

from __future__ import annotations

import argparse
import collections
import json
import os
import urllib.error
import urllib.request


def _get(address: str, token: str, path: str) -> object:
    request = urllib.request.Request(
        address.rstrip("/") + path,
        headers={"X-Nomad-Token": token},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Nomad API {error.code} for {path}: {detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?")
    parser.add_argument(
        "--address",
        default=os.environ.get("NOMAD_ADDR", "http://10.1.10.219:4646"),
    )
    args = parser.parse_args(argv)
    token = os.environ.get("NOMAD_TOKEN")
    if not token:
        raise SystemExit("NOMAD_TOKEN is required")

    if args.job is None:
        jobs = _get(args.address, token, "/v1/jobs")
        rows = sorted(
            (
                (
                    job.get("ID", ""),
                    job.get("Status", ""),
                    job.get("Type", ""),
                    job.get("SubmitTime", ""),
                )
                for job in jobs
            ),
            key=lambda row: row[0],
        )
        for job_id, status, job_type, submitted in rows:
            print(f"{job_id:32s} {status:10s} {job_type:8s} {submitted}")
        return 0

    job = _get(args.address, token, f"/v1/job/{args.job}")
    allocations = _get(args.address, token, f"/v1/job/{args.job}/allocations")
    counts = collections.Counter(
        allocation.get("ClientStatus", "unknown") for allocation in allocations
    )
    desired = sum(
        1
        for allocation in allocations
        if allocation.get("DesiredStatus") == "run"
    )
    print(f"job: {job.get('ID')}  status: {job.get('Status')}")
    print(f"desired running: {desired}")
    for status in ("pending", "running", "complete", "failed", "lost"):
        print(f"  {status:8s} {counts.get(status, 0)}")
    failed = [
        allocation["ID"]
        for allocation in allocations
        if allocation.get("ClientStatus") in ("failed", "lost")
    ]
    if failed:
        print("failed allocations:")
        for allocation_id in failed[:20]:
            print(f"  {allocation_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
