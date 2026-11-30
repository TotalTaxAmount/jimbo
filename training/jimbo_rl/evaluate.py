"""Evaluate a saved ValueNet checkpoint on transition JSONL.

Run-level splitting is preserved: by default the evaluation uses the exact
train/val/test ``run_id`` partition stored in the checkpoint, so re-evaluating
cannot silently move a run between splits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .dataset import DatasetSplit, RunGroup, load_runs, split_run_groups
from .features import FEATURE_DIM, FEATURE_VERSION
from .model import ValueNet, ValueNetConfig
from .train import (
    _jsonable,
    _loader,
    encode_runs,
    load_checkpoint,
    load_model_weights,
    resolve_device,
    run_loader,
    set_seed,
)


def _partition_from_checkpoint(
    runs: Sequence[RunGroup], split_payload: Mapping[str, Any]
) -> DatasetSplit:
    by_id = {run.run_id: run for run in runs}
    train_ids = [str(value) for value in split_payload.get("train", [])]
    val_ids = [str(value) for value in split_payload.get("val", [])]
    test_ids = [str(value) for value in split_payload.get("test", [])]
    known = set(train_ids) | set(val_ids) | set(test_ids)
    missing = known.difference(by_id)
    if missing:
        raise SystemExit(
            "checkpoint split references run_ids absent from the data: "
            + ", ".join(sorted(missing)[:10])
        )
    extra = set(by_id).difference(known)
    if extra:
        print(
            f"warning: {len(extra)} runs are not in the checkpoint split and are ignored",
            file=sys.stderr,
        )
    return DatasetSplit(
        train=tuple(by_id[run_id] for run_id in train_ids if run_id in by_id),
        val=tuple(by_id[run_id] for run_id in val_ids if run_id in by_id),
        test=tuple(by_id[run_id] for run_id in test_ids if run_id in by_id),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="test",
        help="which run-level partition to evaluate",
    )
    parser.add_argument("--seed", type=int, default=None, help="override checkpoint seed")
    parser.add_argument("--val-fraction", type=float, default=None)
    parser.add_argument("--test-fraction", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--include-step-cap", action="store_true")
    parser.add_argument("--include-incomplete", action="store_true")
    parser.add_argument("--include-next-observation", action="store_true")
    parser.add_argument("--json", type=Path, default=None, help="write metrics JSON here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device=device)
    model_config = ValueNetConfig.from_dict(checkpoint["model_config"])
    if model_config.input_dim != FEATURE_DIM:
        raise SystemExit(
            f"checkpoint input_dim {model_config.input_dim} != FEATURE_DIM {FEATURE_DIM}"
        )
    model = ValueNet(model_config).to(device)
    missing = load_model_weights(model, checkpoint["model_state"])
    if missing:
        # Checkpoints written before the pointer-policy head lack only the
        # action/policy weights. Load the value trunk and leave the policy head
        # at its random initialization, so value metrics stay meaningful.
        print(
            "warning: checkpoint has no policy-head weights; policy metrics are "
            "random-initialized",
            file=sys.stderr,
        )
    model.eval()

    train_config = dict(checkpoint.get("train_config", {}))
    seed = args.seed if args.seed is not None else int(train_config.get("seed", 0))
    val_fraction = (
        args.val_fraction
        if args.val_fraction is not None
        else float(train_config.get("val_fraction", 0.1))
    )
    test_fraction = (
        args.test_fraction
        if args.test_fraction is not None
        else float(train_config.get("test_fraction", 0.1))
    )
    include_step_cap = bool(args.include_step_cap or train_config.get("include_step_cap", False))
    include_incomplete = bool(
        args.include_incomplete or train_config.get("include_incomplete", False)
    )
    include_next = bool(
        args.include_next_observation or train_config.get("include_next_observation", False)
    )

    build = load_runs(
        args.data,
        include_step_cap=include_step_cap,
        include_incomplete=include_incomplete,
    )
    if not build.runs:
        raise SystemExit("no runs found after filtering")

    split_payload = checkpoint.get("split")
    if isinstance(split_payload, Mapping) and any(split_payload.values()):
        split = _partition_from_checkpoint(build.runs, split_payload)
    else:
        split = split_run_groups(
            build.runs,
            seed=seed,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
        )

    if args.split == "all":
        runs = split.all_runs()
    else:
        runs = getattr(split, args.split)
    if not runs:
        raise SystemExit(f"{args.split} split is empty (check the checkpoint/data run_ids)")

    set_seed(seed)
    data = encode_runs(
        runs,
        include_exploratory=True,
        include_next_observation=include_next,
        exploratory_weight=float(train_config.get("exploratory_weight", 1.0)),
        include_policy=True,
        policy_temperature=float(train_config.get("policy_temperature", 0.7)),
        policy_win_weight=float(train_config.get("policy_win_weight", 2.0)),
        policy_min_signal=float(train_config.get("policy_min_signal", 1.0)),
        policy_min_trials=int(train_config.get("policy_min_trials", 2)),
    )
    if len(data) == 0:
        raise SystemExit("selected split produced no samples")
    loader = _loader(
        data,
        batch_size=args.batch_size,
        shuffle=False,
        exploratory_weight=1.0,
        seed=seed,
        num_workers=args.num_workers,
    )
    pos_weight = torch.tensor(
        [float(train_config.get("positive_class_weight", 1.0))],
        dtype=torch.float32,
        device=device,
    )
    metrics, loss = run_loader(
        model,
        loader,
        device=device,
        pos_weight=pos_weight,
        depth_loss_weight=float(train_config.get("depth_loss_weight", 1.0)),
        # Old checkpoints have no policy training config and no policy weights.
        policy_weight=float(train_config.get("policy_weight", 0.0)),
    )

    result = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "runs": len(runs),
        "samples": len(data),
        "feature_version": FEATURE_VERSION,
        "loss": loss,
        "metrics": metrics,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(_jsonable(result), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    win = metrics.get("win", {})
    depth = metrics.get("depth", {})
    print(f"checkpoint: {args.checkpoint}")
    print(f"split: {args.split}  runs={len(runs)}  samples={len(data)}")
    print(f"loss: {loss.get('loss')}")
    print("win:")
    print(f"  count={win.get('count')} positives={win.get('positives')}")
    print(
        "  accuracy={0} auroc={1} brier={2} ece={3}".format(
            win.get("accuracy"), win.get("auroc"), win.get("brier"), win.get("ece")
        )
    )
    print("depth:")
    print(
        "  count={0} expected_mae={1} nll={2} accuracy={3}".format(
            depth.get("count"),
            depth.get("expected_mae"),
            depth.get("nll"),
            depth.get("accuracy"),
        )
    )
    print("policy:")
    policy = metrics.get("policy", {})
    print(
        "  count={0} top1_search={1} top1_best={2} ndcg@1={3} regret={4}".format(
            policy.get("count"),
            policy.get("top1_search"),
            policy.get("top1_best"),
            policy.get("ndcg_at_1"),
            policy.get("mean_regret"),
        )
    )
    per_ante = metrics.get("per_ante", [])
    if per_ante:
        print("per-ante:")
        print(f"{'ante':>4} {'count':>6} {'mae':>8} {'acc':>8} {'p_true':>8}")
        for row in per_ante:
            print(
                f"{row['ante']:>4} {row['count']:>6} {row['mae']:>8.3f} "
                f"{row['accuracy']:>8.3f} {row['mean_true_probability']:>8.3f}"
            )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
