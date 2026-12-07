#!/usr/bin/env python3
"""Generate deep-start RunFixtures from existing winning seeds.

The 5k value corpus already contains winning seeds. Replaying a winning seed
with the frozen T5.3 bench and saving the first blind at ante 4, 5, or 6 gives
a diverse deep-start curriculum without a new data campaign.

The output directory is suitable for:
    python -m jimbo_rl.value_rl --fixture-dir <output> --fixture-ratio 0.15
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _winning_seeds(manifest_path: Path) -> list[int]:
    payload = json.loads(manifest_path.read_text())
    runs = payload.get("runs")
    if not isinstance(runs, list):
        raise SystemExit(f"manifest has no runs list: {manifest_path}")
    seeds = [
        int(run["seed"])
        for run in runs
        if isinstance(run, dict) and run.get("win_label") == 1
    ]
    if not seeds:
        raise SystemExit(f"manifest has no winning runs: {manifest_path}")
    return seeds


def _resolve(path: Path) -> Path:
    candidate = path.expanduser()
    if candidate.is_absolute():
        return candidate
    return (Path.cwd() / candidate).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/m3/t5_5k_corpus/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/m3/deepstart_fixtures"),
    )
    parser.add_argument(
        "--bench",
        type=Path,
        default=Path("datasets/m3/bench_t5_fast"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("datasets/m3/bench.yaml"),
    )
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--env-threads", type=int, default=2)
    parser.add_argument(
        "--antes",
        type=int,
        nargs="+",
        default=[4, 5, 6],
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--timeout", type=float, default=1200.0)
    args = parser.parse_args()

    if args.count < 1 or args.workers < 1 or args.env_threads < 1:
        raise SystemExit("count/workers/env-threads must be positive")
    if not args.antes or any(ante < 1 for ante in args.antes):
        raise SystemExit("antes must be positive")
    manifest = _resolve(args.manifest)
    bench = _resolve(args.bench)
    config = _resolve(args.config)
    output = _resolve(args.output)
    for path in (manifest, bench, config):
        if not path.is_file():
            raise SystemExit(f"missing input: {path}")
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)

    seeds = _winning_seeds(manifest)
    rng = random.Random(args.seed)
    rng.shuffle(seeds)
    selected = seeds[: args.count]
    if len(selected) < args.count:
        raise SystemExit(
            f"requested {args.count} fixtures but only {len(selected)} wins"
        )

    jobs = [
        (seed, int(args.antes[index % len(args.antes)]))
        for index, seed in enumerate(selected)
    ]
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(args.env_threads)
    started = time.perf_counter()

    def generate(job: tuple[int, int]) -> dict[str, object]:
        seed, ante = job
        path = output / f"seed_{seed}_ante{ante}.json"
        log_path = logs / f"seed_{seed}_ante{ante}.log"
        command = [
            str(bench),
            "--mode",
            "run",
            "--run-seed",
            str(seed),
            "--ante-cap",
            "8",
            "--config",
            str(config),
            "--save-fixture",
            str(path),
            "--save-fixture-ante",
            str(ante),
        ]
        try:
            with log_path.open("w") as log:
                result = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=args.timeout,
                )
        except subprocess.TimeoutExpired:
            return {
                "seed": seed,
                "ante": ante,
                "path": str(path),
                "ok": False,
                "error": "timeout",
            }
        if result.returncode != 0:
            return {
                "seed": seed,
                "ante": ante,
                "path": str(path),
                "ok": False,
                "error": f"bench exit {result.returncode}",
            }
        if not path.is_file():
            return {
                "seed": seed,
                "ante": ante,
                "path": str(path),
                "ok": False,
                "error": "fixture not written",
            }
        return {
            "seed": seed,
            "ante": ante,
            "path": str(path),
            "ok": True,
            "bytes": path.stat().st_size,
        }

    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futures = [pool.submit(generate, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"{'ok' if result['ok'] else 'FAIL'} seed={result['seed']} "
                f"ante={result['ante']}",
                file=sys.stderr,
                flush=True,
            )

    results.sort(key=lambda item: (int(item["ante"]), int(item["seed"])))
    failures = [item for item in results if not item["ok"]]
    summary = {
        "fixtures": results,
        "count": len(results),
        "failures": len(failures),
        "antes": sorted(set(args.antes)),
        "workers": args.workers,
        "env_threads": args.env_threads,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({k: summary[k] for k in ("count", "failures", "antes")}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
