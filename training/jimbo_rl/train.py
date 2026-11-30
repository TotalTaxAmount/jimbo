"""Supervised training CLI for the win/depth value model.

This script is written for a proper PyTorch environment. It is not executed by
the Batch 3.1 scaffolding task; see ``training/README.md`` for commands.

Training is run-level: all steps from one run share its terminal win/depth
labels, and the train/val/test split is by ``run_id``. Step-capped or
incomplete runs are excluded by default; when included their labels are masked
out of both losses.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .dataset import (
    DatasetSplit,
    RunGroup,
    Sample,
    dataset_summary,
    iter_samples,
    load_runs,
    sample_weight,
    split_run_groups,
)
from .features import FEATURE_DIM, FEATURE_MANIFEST, FEATURE_VERSION, encode_observation
from .model import (
    ValueNet,
    ValueNetConfig,
    ante_to_index,
)
from .schema import DEPTH_BINS, DEPTH_INDEX_OFFSET, DEPTH_MAX_ANTE, DEPTH_MIN_ANTE

LABEL_MAPPING: dict[str, Any] = {
    "win": {"lose": 0, "win": 1},
    "depth": {
        "min_ante": DEPTH_MIN_ANTE,
        "max_ante": DEPTH_MAX_ANTE,
        "bins": DEPTH_BINS,
        "index_offset": DEPTH_INDEX_OFFSET,
        "clamping": (
            "clamp terminal final_ante into [min_ante, max_ante]; "
            "class index = ante - index_offset"
        ),
    },
    "excluded_by_default": ["step_cap", "incomplete"],
}


# --- encoded data -----------------------------------------------------------


@dataclass(frozen=True)
class EncodedData:
    features: Tensor
    win_targets: Tensor
    depth_targets: Tensor
    win_mask: Tensor
    depth_mask: Tensor
    weights: Tensor
    samples: tuple[Sample, ...]

    def __len__(self) -> int:
        return int(self.features.shape[0])


def encode_runs(
    runs: Sequence[RunGroup],
    *,
    include_exploratory: bool = True,
    include_next_observation: bool = False,
    exploratory_weight: float = 1.0,
) -> EncodedData:
    """Encode run samples into tensors once, before the training loop."""

    samples = list(
        iter_samples(
            runs,
            include_exploratory=include_exploratory,
            include_next_observation=include_next_observation,
        )
    )
    if not samples:
        return EncodedData(
            features=torch.empty((0, FEATURE_DIM), dtype=torch.float32),
            win_targets=torch.empty((0,), dtype=torch.float32),
            depth_targets=torch.empty((0,), dtype=torch.long),
            win_mask=torch.empty((0,), dtype=torch.bool),
            depth_mask=torch.empty((0,), dtype=torch.bool),
            weights=torch.empty((0,), dtype=torch.float32),
            samples=(),
        )

    features = torch.tensor(
        [encode_observation(sample.observation) for sample in samples],
        dtype=torch.float32,
    )
    win_targets = torch.tensor(
        [0.0 if sample.win_label is None else float(sample.win_label) for sample in samples],
        dtype=torch.float32,
    )
    depth_targets = torch.tensor(
        [
            ante_to_index(sample.depth_label) if sample.depth_label is not None else 0
            for sample in samples
        ],
        dtype=torch.long,
    )
    win_mask = torch.tensor([sample.win_mask for sample in samples], dtype=torch.bool)
    depth_mask = torch.tensor([sample.depth_mask for sample in samples], dtype=torch.bool)
    weights = torch.tensor(
        [
            sample_weight(
                sample,
                exploratory_weight=exploratory_weight,
                positive_class_weight=1.0,
            )
            for sample in samples
        ],
        dtype=torch.float32,
    )
    return EncodedData(
        features=features,
        win_targets=win_targets,
        depth_targets=depth_targets,
        win_mask=win_mask,
        depth_mask=depth_mask,
        weights=weights,
        samples=tuple(samples),
    )


class TransitionDataset(Dataset):
    def __init__(self, data: EncodedData) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        data = self.data
        return (
            data.features[index],
            data.win_targets[index],
            data.depth_targets[index],
            data.win_mask[index],
            data.depth_mask[index],
            data.weights[index],
        )


# --- metrics ----------------------------------------------------------------


def _as_list(value: Tensor | Sequence[float] | Sequence[int]) -> list[float]:
    if isinstance(value, Tensor):
        return [float(item) for item in value.detach().cpu().reshape(-1).tolist()]
    return [float(item) for item in value]


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _softmax(row: Sequence[float]) -> list[float]:
    if not row:
        return []
    maximum = max(row)
    exponents = [math.exp(value - maximum) for value in row]
    total = sum(exponents)
    if total <= 0.0 or not math.isfinite(total):
        return [1.0 / len(row)] * len(row)
    return [value / total for value in exponents]


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    rank_sum = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _calibration_error(
    probabilities: Sequence[float],
    labels: Sequence[int],
    bins: int = 10,
) -> float:
    if not probabilities:
        return 0.0
    totals = [0] * bins
    correct = [0.0] * bins
    confidence = [0.0] * bins
    for probability, label in zip(probabilities, labels):
        index = min(bins - 1, max(0, int(probability * bins)))
        totals[index] += 1
        correct[index] += float(label)
        confidence[index] += probability
    error = 0.0
    count = len(probabilities)
    for index in range(bins):
        if totals[index] == 0:
            continue
        accuracy = correct[index] / totals[index]
        mean_confidence = confidence[index] / totals[index]
        error += totals[index] / count * abs(accuracy - mean_confidence)
    return error


def compute_metrics(
    win_logits: Tensor | Sequence[float],
    win_targets: Tensor | Sequence[float],
    win_mask: Tensor | Sequence[bool],
    depth_logits: Tensor | Sequence[Sequence[float]],
    depth_targets: Tensor | Sequence[int],
    depth_mask: Tensor | Sequence[bool],
    *,
    depth_min: int = DEPTH_MIN_ANTE,
) -> dict[str, Any]:
    """Compute win/depth metrics from raw logits and masks."""

    win_logits_list = _as_list(win_logits)
    win_targets_list = [int(value) for value in _as_list(win_targets)]
    win_mask_list = [bool(value) for value in _as_list(win_mask)]
    if isinstance(depth_logits, Tensor):
        depth_rows = [
            [float(value) for value in row]
            for row in depth_logits.detach().cpu().tolist()
        ]
    else:
        depth_rows = [[float(value) for value in row] for row in depth_logits]
    depth_targets_list = [int(value) for value in _as_list(depth_targets)]
    depth_mask_list = [bool(value) for value in _as_list(depth_mask)]

    win_scores: list[float] = []
    win_labels: list[int] = []
    for logit, label, mask in zip(win_logits_list, win_targets_list, win_mask_list):
        if mask:
            win_scores.append(_sigmoid(logit))
            win_labels.append(label)

    win_metrics: dict[str, Any]
    if win_scores:
        predictions = [1 if score >= 0.5 else 0 for score in win_scores]
        accuracy = sum(1 for p, y in zip(predictions, win_labels) if p == y) / len(win_labels)
        win_metrics = {
            "count": len(win_labels),
            "positives": sum(win_labels),
            "accuracy": accuracy,
            "auroc": _auroc(win_scores, win_labels),
            "brier": sum((score - label) ** 2 for score, label in zip(win_scores, win_labels))
            / len(win_labels),
            "ece": _calibration_error(win_scores, win_labels),
            "mean_probability": sum(win_scores) / len(win_scores),
            "positive_rate": sum(win_labels) / len(win_labels),
        }
    else:
        win_metrics = {"count": 0, "accuracy": None, "auroc": None}

    depth_rows_selected = [
        row for row, mask in zip(depth_rows, depth_mask_list) if mask
    ]
    depth_targets_selected = [
        target for target, mask in zip(depth_targets_list, depth_mask_list) if mask
    ]
    depth_metrics: dict[str, Any]
    per_ante: list[dict[str, Any]] = []
    if depth_rows_selected:
        probabilities = [_softmax(row) for row in depth_rows_selected]
        expected = [
            sum(probability * (depth_min + index) for index, probability in enumerate(row))
            for row in probabilities
        ]
        absolute_errors = [
            abs(prediction - (depth_min + target))
            for prediction, target in zip(expected, depth_targets_selected)
        ]
        nll_terms = []
        correct = 0
        for row, target in zip(probabilities, depth_targets_selected):
            nll_terms.append(-math.log(max(1.0e-12, row[target])))
            if max(range(len(row)), key=lambda index: row[index]) == target:
                correct += 1
        depth_metrics = {
            "count": len(depth_targets_selected),
            "expected_mae": sum(absolute_errors) / len(absolute_errors),
            "nll": sum(nll_terms) / len(nll_terms),
            "accuracy": correct / len(depth_targets_selected),
        }

        buckets: dict[int, dict[str, list[float]]] = {}
        for row, target, predicted, error in zip(
            probabilities,
            depth_targets_selected,
            expected,
            absolute_errors,
        ):
            ante = depth_min + target
            bucket = buckets.setdefault(
                ante, {"errors": [], "probabilities": [], "correct": []}
            )
            bucket["errors"].append(error)
            bucket["probabilities"].append(row[target])
            bucket["correct"].append(
                1.0 if max(range(len(row)), key=lambda index: row[index]) == target else 0.0
            )
        for ante in sorted(buckets):
            bucket = buckets[ante]
            per_ante.append(
                {
                    "ante": ante,
                    "count": len(bucket["errors"]),
                    "mae": sum(bucket["errors"]) / len(bucket["errors"]),
                    "accuracy": sum(bucket["correct"]) / len(bucket["correct"]),
                    "mean_true_probability": sum(bucket["probabilities"])
                    / len(bucket["probabilities"]),
                }
            )
    else:
        depth_metrics = {"count": 0, "expected_mae": None, "nll": None, "accuracy": None}

    return {
        "win": win_metrics,
        "depth": depth_metrics,
        "per_ante": per_ante,
    }


def metrics_to_float(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Flatten the primary metrics for history files."""

    win = metrics.get("win", {})
    depth = metrics.get("depth", {})
    output: dict[str, float] = {}
    for key in ("accuracy", "auroc", "brier", "ece", "mean_probability"):
        value = win.get(key) if isinstance(win, Mapping) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            output[f"win_{key}"] = float(value)
    for key in ("expected_mae", "nll", "accuracy"):
        value = depth.get(key) if isinstance(depth, Mapping) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            output[f"depth_{key}"] = float(value)
    return output


# --- loss / passes ----------------------------------------------------------


def batch_loss(
    model: ValueNet,
    batch: Sequence[Tensor],
    *,
    pos_weight: Tensor,
    depth_loss_weight: float,
) -> tuple[Tensor, dict[str, float]]:
    features, win_targets, depth_targets, win_mask, depth_mask, _weights = batch
    win_logits, depth_logits = model(features)
    bce = F.binary_cross_entropy_with_logits(
        win_logits,
        win_targets,
        reduction="none",
        pos_weight=pos_weight,
    )
    win_denominator = win_mask.sum().clamp(min=1)
    win_loss = (bce * win_mask.to(bce.dtype)).sum() / win_denominator
    ce = F.cross_entropy(depth_logits, depth_targets, reduction="none")
    depth_denominator = depth_mask.sum().clamp(min=1)
    depth_loss = (ce * depth_mask.to(ce.dtype)).sum() / depth_denominator
    loss = win_loss + depth_loss_weight * depth_loss
    return loss, {"loss": float(loss.detach()), "win_loss": float(win_loss.detach()), "depth_loss": float(depth_loss.detach())}


def run_loader(
    model: ValueNet,
    loader: DataLoader,
    *,
    device: torch.device,
    pos_weight: Tensor,
    depth_loss_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip: float | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    win_logits_all: list[Tensor] = []
    win_targets_all: list[Tensor] = []
    win_mask_all: list[Tensor] = []
    depth_logits_all: list[Tensor] = []
    depth_targets_all: list[Tensor] = []
    depth_mask_all: list[Tensor] = []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            features, win_targets, depth_targets, win_mask, depth_mask, _weights = [
                tensor.to(device, non_blocking=True) for tensor in batch
            ]
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss, components = batch_loss(
                model,
                (features, win_targets, depth_targets, win_mask, depth_mask, _weights),
                pos_weight=pos_weight,
                depth_loss_weight=depth_loss_weight,
            )
            if training:
                loss.backward()
                if gradient_clip is not None and gradient_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            losses.append(components["loss"])
            with torch.no_grad():
                win_logits, depth_logits = model(features)
            win_logits_all.append(win_logits.detach().cpu())
            win_targets_all.append(win_targets.detach().cpu())
            win_mask_all.append(win_mask.detach().cpu())
            depth_logits_all.append(depth_logits.detach().cpu())
            depth_targets_all.append(depth_targets.detach().cpu())
            depth_mask_all.append(depth_mask.detach().cpu())

    if win_logits_all:
        win_logits_tensor = torch.cat(win_logits_all)
        depth_logits_tensor = torch.cat(depth_logits_all)
    else:
        win_logits_tensor = torch.empty((0,))
        depth_logits_tensor = torch.empty((0, DEPTH_BINS))
    metrics = compute_metrics(
        win_logits_tensor,
        torch.cat(win_targets_all) if win_targets_all else torch.empty((0,)),
        torch.cat(win_mask_all) if win_mask_all else torch.empty((0,), dtype=torch.bool),
        depth_logits_tensor,
        torch.cat(depth_targets_all) if depth_targets_all else torch.empty((0,), dtype=torch.long),
        torch.cat(depth_mask_all) if depth_mask_all else torch.empty((0,), dtype=torch.bool),
        depth_min=model.depth_min,
    )
    components = {"loss": sum(losses) / len(losses)} if losses else {"loss": 0.0}
    return metrics, components


# --- checkpointing ----------------------------------------------------------


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_checkpoint(
    path: Path,
    *,
    model: ValueNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_config: Mapping[str, Any],
    split: DatasetSplit,
    metrics: Mapping[str, Any],
) -> None:
    _atomic_torch_save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "model_config": model.config.to_dict(),
            "train_config": dict(train_config),
            "feature_version": FEATURE_VERSION,
            "feature_dim": FEATURE_DIM,
            "feature_manifest": FEATURE_MANIFEST,
            "label_mapping": LABEL_MAPPING,
            "split": {
                "train": [run.run_id for run in split.train],
                "val": [run.run_id for run in split.val],
                "test": [run.run_id for run in split.test],
            },
            "metrics": _jsonable(metrics),
        },
        path,
    )


def load_checkpoint(path: str | Path, *, device: torch.device | str = "cpu") -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint is not a mapping")
    feature_version = int(checkpoint.get("feature_version", -1))
    if feature_version != FEATURE_VERSION:
        raise ValueError(
            f"checkpoint feature version {feature_version} does not match {FEATURE_VERSION}"
        )
    if int(checkpoint.get("feature_dim", -1)) != FEATURE_DIM:
        raise ValueError("checkpoint feature dimension does not match the encoder")
    return dict(checkpoint)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# --- CLI --------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        nargs="+",
        required=True,
        help="transition JSONL paths or glob patterns",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-sizes", nargs="+", type=int, default=[256, 256])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--depth-loss-weight", type=float, default=1.0, help="weight on depth cross-entropy"
    )
    parser.add_argument(
        "--positive-class-weight",
        type=float,
        default=1.0,
        help="BCE pos_weight for the rare win class",
    )
    parser.add_argument(
        "--exploratory-weight",
        type=float,
        default=1.0,
        help="sampling weight for exploratory records (1.0 disables weighted sampling)",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output-dir", type=Path, default=Path("training/runs/value_batch31"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument(
        "--include-step-cap",
        action="store_true",
        help="include step_cap runs with masked win/depth labels",
    )
    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help="include runs without a terminal record with masked labels",
    )
    parser.add_argument(
        "--include-next-observation",
        action="store_true",
        help="also use post-action observations as samples (off by default)",
    )
    parser.add_argument(
        "--drop-exploratory",
        action="store_true",
        help="exclude exploratory records instead of weighting them",
    )
    parser.add_argument("--deterministic", action="store_true")
    return parser


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _loader(
    data: EncodedData,
    *,
    batch_size: int,
    shuffle: bool,
    exploratory_weight: float,
    seed: int,
    num_workers: int,
) -> DataLoader:
    dataset = TransitionDataset(data)
    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = None
    if shuffle and exploratory_weight != 1.0:
        sampler = WeightedRandomSampler(
            weights=data.weights.double(),
            num_samples=len(data),
            replacement=True,
            generator=generator,
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        generator=generator,
        drop_last=False,
    )


def _prepare_split(
    args: argparse.Namespace,
) -> tuple[DatasetSplit, tuple[RunGroup, ...]]:
    build = load_runs(
        args.data,
        include_step_cap=args.include_step_cap,
        include_incomplete=args.include_incomplete,
    )
    if not build.runs:
        raise SystemExit("no labeled runs found after filtering")
    split = split_run_groups(
        build.runs,
        seed=args.seed,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
    )
    return split, build.runs


def train(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    set_seed(args.seed, deterministic=args.deterministic)

    split, all_runs = _prepare_split(args)
    if not split.train:
        raise SystemExit("train split is empty; provide more runs or reduce fractions")

    val_runs = split.val or split.test or split.train
    if not split.val:
        print("warning: validation split is empty; evaluating on another split", file=sys.stderr)

    print(json.dumps({"all": dataset_summary(all_runs), "split": {
        "train": dataset_summary(split.train),
        "val": dataset_summary(val_runs),
        "test": dataset_summary(split.test),
    }}, indent=2, sort_keys=True))

    train_data = encode_runs(
        split.train,
        include_exploratory=not args.drop_exploratory,
        include_next_observation=args.include_next_observation,
        exploratory_weight=args.exploratory_weight,
    )
    val_data = encode_runs(
        val_runs,
        include_exploratory=not args.drop_exploratory,
        include_next_observation=args.include_next_observation,
        exploratory_weight=args.exploratory_weight,
    )
    test_data = encode_runs(
        split.test,
        include_exploratory=not args.drop_exploratory,
        include_next_observation=args.include_next_observation,
        exploratory_weight=args.exploratory_weight,
    )
    if len(train_data) == 0:
        raise SystemExit("train split produced no samples")

    config = ValueNetConfig(
        input_dim=FEATURE_DIM,
        hidden_sizes=tuple(args.hidden_sizes),
        dropout=args.dropout,
        depth_min=DEPTH_MIN_ANTE,
        depth_max=DEPTH_MAX_ANTE,
    )
    model = ValueNet(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    start_epoch = 0
    if args.resume is not None:
        checkpoint = load_checkpoint(args.resume, device=device)
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(
            _jsonable(
                {
                    "args": vars(args),
                    "feature_version": FEATURE_VERSION,
                    "feature_dim": FEATURE_DIM,
                }
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "label_mapping.json").write_text(
        json.dumps(LABEL_MAPPING, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "feature_manifest.json").write_text(
        json.dumps(FEATURE_MANIFEST, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    train_loader = _loader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        exploratory_weight=args.exploratory_weight,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    val_loader = _loader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        exploratory_weight=1.0,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    pos_weight = torch.tensor([args.positive_class_weight], dtype=torch.float32, device=device)
    history: list[dict[str, Any]] = []
    best_val_loss = math.inf

    for epoch in range(start_epoch, args.epochs):
        train_metrics, train_loss = run_loader(
            model,
            train_loader,
            device=device,
            pos_weight=pos_weight,
            depth_loss_weight=args.depth_loss_weight,
            optimizer=optimizer,
            gradient_clip=args.gradient_clip,
        )
        val_metrics, val_loss = run_loader(
            model,
            val_loader,
            device=device,
            pos_weight=pos_weight,
            depth_loss_weight=args.depth_loss_weight,
        )
        entry = {
            "epoch": epoch,
            "train_loss": train_loss["loss"],
            "val_loss": val_loss["loss"],
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(entry)
        if epoch % max(1, args.log_every) == 0:
            print(
                f"epoch {epoch:3d} train_loss={train_loss['loss']:.4f} "
                f"val_loss={val_loss['loss']:.4f} "
                f"win_auroc={val_metrics['win'].get('auroc')} "
                f"win_acc={val_metrics['win'].get('accuracy')} "
                f"depth_mae={val_metrics['depth'].get('expected_mae')} "
                f"depth_nll={val_metrics['depth'].get('nll')}",
                flush=True,
            )
        if epoch % max(1, args.log_every) == 0 or epoch == args.epochs - 1:
            (args.output_dir / "metrics_history.json").write_text(
                json.dumps(_jsonable(history), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        if val_loss["loss"] < best_val_loss:
            best_val_loss = val_loss["loss"]
            save_checkpoint(
                args.output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_config=vars(args),
                split=split,
                metrics=entry,
            )

    final_metrics, final_loss = run_loader(
        model,
        val_loader,
        device=device,
        pos_weight=pos_weight,
        depth_loss_weight=args.depth_loss_weight,
    )
    save_checkpoint(
        args.output_dir / "checkpoint.pt",
        model=model,
        optimizer=optimizer,
        epoch=args.epochs - 1,
        train_config=vars(args),
        split=split,
        metrics={"val": final_metrics, "val_loss": final_loss},
    )

    test_result: dict[str, Any] | None = None
    if len(test_data) > 0:
        best_path = args.output_dir / "best.pt"
        if best_path.is_file():
            checkpoint = load_checkpoint(best_path, device=device)
            model.load_state_dict(checkpoint["model_state"])
        test_loader = _loader(
            test_data,
            batch_size=args.batch_size,
            shuffle=False,
            exploratory_weight=1.0,
            seed=args.seed,
            num_workers=args.num_workers,
        )
        test_metrics, test_loss = run_loader(
            model,
            test_loader,
            device=device,
            pos_weight=pos_weight,
            depth_loss_weight=args.depth_loss_weight,
        )
        test_result = {"loss": test_loss, "metrics": test_metrics}
        print(json.dumps(_jsonable(test_result), indent=2, sort_keys=True))

    (args.output_dir / "metrics_history.json").write_text(
        json.dumps(_jsonable(history), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(args.output_dir),
        "best_val_loss": best_val_loss,
        "val": final_metrics,
        "test": test_result,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    result = train(args)
    print(json.dumps(_jsonable({"done": True, **result}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
