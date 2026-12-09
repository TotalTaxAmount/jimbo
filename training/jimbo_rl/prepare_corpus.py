"""Build a manifest, train-only vocab, and compact shards for fast training.

Example::

    python -m jimbo_rl.prepare_corpus \
        --data '../datasets/m3/t5_sweep/raw/*.jsonl' \
        --output ../datasets/m3/t5_corpus_1k \
        --seed 7 --workers 8 --progress

Then train directly from the corpus directory::

    python -m jimbo_rl.train_entity --data ../datasets/m3/t5_corpus_1k ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .corpus import prepare_corpus


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        nargs="+",
        required=True,
        help="transition JSONL paths or glob patterns",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="directory for manifest.json, vocab.json, and shards/",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument(
        "--shard-samples",
        type=int,
        default=4096,
        help="target samples per shard",
    )
    parser.add_argument(
        "--max-runs-per-shard",
        type=int,
        default=50,
        help="maximum runs grouped into one shard",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="parallel scan/shard writers; 0=auto (up to 8), 1=serial",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=sys.stderr.isatty(),
        help="show scan and shard progress on stderr",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="rebuild an existing corpus output directory",
    )
    parser.add_argument(
        "--include-step-cap",
        action="store_true",
        help="keep step-cap runs with masked labels",
    )
    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help="keep runs without a terminal record",
    )
    parser.add_argument(
        "--limit-runs",
        type=int,
        default=None,
        help="use at most this many runs from each split",
    )
    parser.add_argument(
        "--require-deck-context",
        action="store_true",
        help=(
            "fail unless every selected run has schema-4 per-card deck data; "
            "without this flag a deck-less source produces a version-0 corpus"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.shard_samples <= 0:
        raise SystemExit("--shard-samples must be positive")
    if args.max_runs_per_shard <= 0:
        raise SystemExit("--max-runs-per-shard must be positive")
    if args.workers < 0:
        raise SystemExit("--workers must be non-negative")
    if args.limit_runs is not None and args.limit_runs <= 0:
        raise SystemExit("--limit-runs must be positive")
    if args.val_fraction < 0.0 or args.val_fraction >= 1.0:
        raise SystemExit("--val-fraction must be in [0, 1)")
    if args.test_fraction < 0.0 or args.test_fraction >= 1.0:
        raise SystemExit("--test-fraction must be in [0, 1)")
    if args.val_fraction + args.test_fraction >= 1.0:
        raise SystemExit("--val-fraction + --test-fraction must be < 1")

    manifest = prepare_corpus(
        args.data,
        args.output,
        seed=args.seed,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        shard_samples=args.shard_samples,
        max_runs_per_shard=args.max_runs_per_shard,
        workers=args.workers,
        progress=args.progress,
        overwrite=args.overwrite,
        include_step_cap=args.include_step_cap,
        include_incomplete=args.include_incomplete,
        limit_runs=args.limit_runs,
        require_deck_context=args.require_deck_context,
    )
    print(
        json.dumps(
            {
                "output": str(manifest.root),
                "vocab_sizes": list(manifest.vocab.category_sizes),
                "summary": manifest.summary,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
