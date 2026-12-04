"""Win/depth/Q metrics shared by the entity-transformer training path.

These helpers are model-independent: they operate on logits, targets, and
masks, so they work with the entity transformer without importing training or
checkpoint code. ``LABEL_MAPPING`` documents the run-level labels used by
``dataset.py``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from torch import Tensor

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
        accuracy = sum(
            1 for p, y in zip(predictions, win_labels) if p == y
        ) / len(win_labels)
        win_metrics = {
            "count": len(win_labels),
            "positives": sum(win_labels),
            "accuracy": accuracy,
            "auroc": _auroc(win_scores, win_labels),
            "brier": sum(
                (score - label) ** 2
                for score, label in zip(win_scores, win_labels)
            )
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
            sum(
                probability * (depth_min + index)
                for index, probability in enumerate(row)
            )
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
                1.0
                if max(range(len(row)), key=lambda index: row[index]) == target
                else 0.0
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
        depth_metrics = {
            "count": 0,
            "expected_mae": None,
            "nll": None,
            "accuracy": None,
        }

    return {
        "win": win_metrics,
        "depth": depth_metrics,
        "per_ante": per_ante,
    }


def metrics_to_float(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Flatten the primary value/Q metrics for history files."""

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
    q = metrics.get("q", {})
    for key in ("top1", "mean_regret", "count"):
        value = q.get(key) if isinstance(q, Mapping) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            output[f"q_{key}"] = float(value)
    return output


def _rows(value: Tensor | Sequence[Sequence[float]]) -> list[list[float]]:
    if isinstance(value, Tensor):
        return [[float(item) for item in row] for row in value.detach().cpu().tolist()]
    return [[float(item) for item in row] for row in value]


def _flags(value: Tensor | Sequence[Sequence[bool]]) -> list[list[bool]]:
    if isinstance(value, Tensor):
        return [
            [bool(item) for item in row] for row in value.detach().cpu().tolist()
        ]
    return [[bool(item) for item in row] for row in value]


def _cube(
    value: Tensor | Sequence[Sequence[Sequence[float]]],
) -> list[list[list[float]]]:
    """Convert a ``[N, A, D]`` tensor or nested sequence to nested lists."""

    if isinstance(value, Tensor):
        return [
            [[float(item) for item in action] for action in row]
            for row in value.detach().cpu().tolist()
        ]
    return [[[float(item) for item in action] for action in row] for row in value]


def compute_q_metrics(
    q_win_logits: Tensor | Sequence[Sequence[float]],
    q_depth_logits: Tensor | Sequence[Sequence[Sequence[float]]],
    q_win_targets: Tensor | Sequence[Sequence[float]],
    q_depth_targets: Tensor | Sequence[Sequence[Sequence[float]]],
    q_loss_mask: Tensor | Sequence[Sequence[bool]],
    *,
    depth_min: int = DEPTH_MIN_ANTE,
) -> dict[str, Any]:
    """Q ranking metrics over valid per-action rows.

    The target best action maximizes ``q_win`` first and expected target depth
    second. The predicted action maximizes the Q win logit first and expected
    predicted depth second. ``mean_regret`` is in win-rate units: the target
    win rate of the best action minus the target win rate of the prediction.
    """

    win_logit_rows = _rows(q_win_logits)
    win_target_rows = _rows(q_win_targets)
    depth_logit_rows = _cube(q_depth_logits)
    depth_target_rows = _cube(q_depth_targets)
    mask_rows = _flags(q_loss_mask)

    count = 0
    hits = 0
    regrets: list[float] = []

    for row in range(len(mask_rows)):
        if (
            row >= len(win_logit_rows)
            or row >= len(win_target_rows)
            or row >= len(depth_logit_rows)
            or row >= len(depth_target_rows)
        ):
            continue
        logits_row = win_logit_rows[row]
        targets_row = win_target_rows[row]
        depth_logits_row = depth_logit_rows[row]
        depth_targets_row = depth_target_rows[row]
        mask = mask_rows[row]
        valid = [
            index
            for index, is_valid in enumerate(mask)
            if is_valid
            and index < len(logits_row)
            and index < len(targets_row)
            and index < len(depth_logits_row)
            and index < len(depth_targets_row)
        ]
        if not valid:
            continue

        target_expected = [
            sum(
                probability * (depth_min + bin_index)
                for bin_index, probability in enumerate(depth_targets_row[index])
            )
            for index in valid
        ]
        predicted_expected = [
            sum(
                probability * (depth_min + bin_index)
                for bin_index, probability in enumerate(
                    _softmax(depth_logits_row[index])
                )
            )
            for index in valid
        ]

        local_target_best = max(
            range(len(valid)),
            key=lambda position: (
                targets_row[valid[position]],
                target_expected[position],
            ),
        )
        local_predicted = max(
            range(len(valid)),
            key=lambda position: (
                logits_row[valid[position]],
                predicted_expected[position],
            ),
        )

        count += 1
        if local_predicted == local_target_best:
            hits += 1
        target_best_index = valid[local_target_best]
        predicted_index = valid[local_predicted]
        regrets.append(
            targets_row[target_best_index] - targets_row[predicted_index]
        )

    return {
        "count": count,
        "top1": hits / count if count else None,
        "mean_regret": sum(regrets) / len(regrets) if regrets else None,
    }


__all__ = [
    "LABEL_MAPPING",
    "compute_metrics",
    "compute_q_metrics",
    "metrics_to_float",
]
