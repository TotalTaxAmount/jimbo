#!/usr/bin/env python3
"""Submit a Nomad HCL job through the HTTP API.

This avoids requiring a matching Nomad CLI version on the control machine.
The token is read from NOMAD_TOKEN and is never written to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def _request(
    address: str,
    token: str,
    method: str,
    path: str,
    payload: object | None = None,
) -> object:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        address.rstrip("/") + path,
        data=data,
        headers={
            "X-Nomad-Token": token,
            "Content-Type": "application/json",
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Nomad API {error.code} for {method} {path}: {detail}")
    if not body:
        return None
    return json.loads(body)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_hcl", type=Path)
    parser.add_argument(
        "--address",
        default=os.environ.get("NOMAD_ADDR", "http://10.1.10.219:4646"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="parse and print the job without submitting it",
    )
    args = parser.parse_args(argv)

    token = os.environ.get("NOMAD_TOKEN")
    if not token:
        raise SystemExit("NOMAD_TOKEN is required")

    hcl = args.job_hcl.read_text(encoding="utf-8")
    parsed = _request(
        args.address,
        token,
        "POST",
        "/v1/jobs/parse",
        {"JobHCL": hcl, "Canonicalize": True},
    )
    if not isinstance(parsed, dict):
        raise SystemExit("Nomad returned an unexpected parse response")
    job_id = parsed.get("ID", "<unknown>")
    print(f"parsed job: {job_id}")

    if args.dry_run:
        print(json.dumps(parsed, indent=2, sort_keys=True)[:4000])
        return 0

    result = _request(
        args.address,
        token,
        "POST",
        "/v1/jobs",
        {"Job": parsed},
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"submitted: {args.address.rstrip('/')}/ui/jobs/{job_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
