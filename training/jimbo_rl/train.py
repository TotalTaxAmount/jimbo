"""Supervised training CLI for the win/depth value model.

This script is written for a proper PyTorch environment. It is not executed by
the Batch 3.1 scaffolding task; see ``training/README.md`` for commands.

Training is run-level: all steps from one run share its terminal win/depth
labels, and the train/val/test split is by ``run_id``. Step-capped or
incomplete runs are excluded by default; when included their labels are masked
out of both losses.

The Q path is independent of policy targets: per-action search stats produce a
game-relative win target and a 38-bin terminal-ante distribution, and only
actions search actually evaluated contribute to the Q loss. Policy loss and
policy-target semantics are unchanged.
"""

from __future__ import annotations

import argparse
import json
import logging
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
from .policy import ACTION_FEATURE_DIM, ACTION_FEATURE_VERSION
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

POLICY_ARG_KEYS: tuple[str, ...] = (
    "policy_weight",
    "policy_temperature",
    "policy_win_weight",
    "policy_min_signal",
    "policy_min_trials",
)

Q_ARG_KEYS: tuple[str, ...] = ("q_loss_weight",)

LOGGER = logging.getLogger(__name__)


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
    action_features: Tensor
    action_mask: Tensor
    policy_targets: Tensor
    policy_utilities: Tensor
    policy_loss_mask: Tensor
    policy_chosen: Tensor
    policy_best: Tensor
    q_action_features: Tensor
    q_action_mask: Tensor
    q_win_targets: Tensor
    q_depth_targets: Tensor
    q_loss_mask: Tensor

    @property
    def action_count(self) -> int:
        return int(self.action_features.shape[1])

    @property
    def q_action_count(self) -> int:
        return int(self.q_action_features.shape[1])

    def __len__(self) -> int:
        return int(self.features.shape[0])


def _empty_encoded(samples: tuple[Sample, ...] = ()) -> EncodedData:
    return EncodedData(
        features=torch.empty((0, FEATURE_DIM), dtype=torch.float32),
        win_targets=torch.empty((0,), dtype=torch.float32),
        depth_targets=torch.empty((0,), dtype=torch.long),
        win_mask=torch.empty((0,), dtype=torch.bool),
        depth_mask=torch.empty((0,), dtype=torch.bool),
        weights=torch.empty((0,), dtype=torch.float32),
        samples=samples,
        action_features=torch.empty((0, 0, ACTION_FEATURE_DIM), dtype=torch.float32),
        action_mask=torch.empty((0, 0), dtype=torch.bool),
        policy_targets=torch.empty((0, 0), dtype=torch.float32),
        policy_utilities=torch.empty((0, 0), dtype=torch.float32),
        policy_loss_mask=torch.empty((0,), dtype=torch.bool),
        policy_chosen=torch.empty((0,), dtype=torch.long),
        policy_best=torch.empty((0,), dtype=torch.long),
        q_action_features=torch.empty(
            (0, 0, ACTION_FEATURE_DIM), dtype=torch.float32
        ),
        q_action_mask=torch.empty((0, 0), dtype=torch.bool),
        q_win_targets=torch.empty((0, 0), dtype=torch.float32),
        q_depth_targets=torch.empty((0, 0, DEPTH_BINS), dtype=torch.float32),
        q_loss_mask=torch.empty((0, 0), dtype=torch.bool),
    )


def encode_runs(
    runs: Sequence[RunGroup],
    *,
    include_exploratory: bool = True,
    include_next_observation: bool = False,
    exploratory_weight: float = 1.0,
    include_policy: bool = True,
    policy_temperature: float = 0.7,
    policy_win_weight: float = 2.0,
    policy_min_signal: float = 1.0,
    policy_min_trials: int = 2,
) -> EncodedData:
    """Encode run samples into tensors once, before the training loop.

    Policy tensors are padded to the dataset-wide maximum evaluated-action
    count. Samples without a policy target keep ``policy_loss_mask == False``.
    Q tensors use their own dataset-wide action padding and come from
    ``sample.q`` only: behavior-only samples keep every Q mask ``False``.
    """

    samples = list(
        iter_samples(
            runs,
            include_exploratory=include_exploratory,
            include_next_observation=include_next_observation,
            include_policy=include_policy,
            policy_temperature=policy_temperature,
            policy_win_weight=policy_win_weight,
            policy_min_signal=policy_min_signal,
            policy_min_trials=policy_min_trials,
        )
    )
    if not samples:
        return _empty_encoded()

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

    action_count = max(
        (
            len(sample.policy.action_features)
            for sample in samples
            if sample.policy is not None
        ),
        default=0,
    )
    action_features = torch.zeros(
        (len(samples), action_count, ACTION_FEATURE_DIM), dtype=torch.float32
    )
    action_mask = torch.zeros((len(samples), action_count), dtype=torch.bool)
    policy_targets = torch.zeros((len(samples), action_count), dtype=torch.float32)
    policy_utilities = torch.zeros((len(samples), action_count), dtype=torch.float32)
    policy_loss_mask = torch.zeros((len(samples),), dtype=torch.bool)
    policy_chosen = torch.full((len(samples),), -1, dtype=torch.long)
    policy_best = torch.full((len(samples),), -1, dtype=torch.long)

    for row, sample in enumerate(samples):
        policy = sample.policy
        if policy is None:
            continue
        policy_loss_mask[row] = True
        count = min(
            len(policy.action_features),
            len(policy.action_mask),
            len(policy.target_probs),
            len(policy.utilities),
        )
        if count == 0:
            continue
        action_features[row, :count] = torch.tensor(
            policy.action_features[:count], dtype=torch.float32
        )
        action_mask[row, :count] = torch.tensor(
            policy.action_mask[:count], dtype=torch.bool
        )
        policy_targets[row, :count] = torch.tensor(
            policy.target_probs[:count], dtype=torch.float32
        )
        policy_utilities[row, :count] = torch.tensor(
            policy.utilities[:count], dtype=torch.float32
        )
        if policy.chosen_index is not None and 0 <= policy.chosen_index < count:
            policy_chosen[row] = policy.chosen_index
        if policy.best_index is not None and 0 <= policy.best_index < count:
            policy_best[row] = policy.best_index

    q_action_count = max(
        (
            len(sample.q.action_features)
            for sample in samples
            if sample.q is not None
        ),
        default=0,
    )
    q_action_features = torch.zeros(
        (len(samples), q_action_count, ACTION_FEATURE_DIM), dtype=torch.float32
    )
    q_action_mask = torch.zeros((len(samples), q_action_count), dtype=torch.bool)
    q_win_targets = torch.zeros((len(samples), q_action_count), dtype=torch.float32)
    q_depth_targets = torch.zeros(
        (len(samples), q_action_count, DEPTH_BINS), dtype=torch.float32
    )
    q_loss_mask = torch.zeros((len(samples), q_action_count), dtype=torch.bool)

    for row, sample in enumerate(samples):
        q = sample.q
        if q is None:
            continue
        count = min(
            len(q.action_features),
            len(q.action_mask),
            len(q.q_win),
            len(q.q_depth),
        )
        if count == 0:
            continue
        q_action_features[row, :count] = torch.tensor(
            q.action_features[:count], dtype=torch.float32
        )
        q_action_mask[row, :count] = torch.tensor(
            q.action_mask[:count], dtype=torch.bool
        )
        q_win_targets[row, :count] = torch.tensor(q.q_win[:count], dtype=torch.float32)
        q_depth_targets[row, :count] = torch.tensor(
            q.q_depth[:count], dtype=torch.float32
        )
        q_loss_mask[row, :count] = torch.tensor(
            q.action_mask[:count], dtype=torch.bool
        )

    return EncodedData(
        features=features,
        win_targets=win_targets,
        depth_targets=depth_targets,
        win_mask=win_mask,
        depth_mask=depth_mask,
        weights=weights,
        samples=tuple(samples),
        action_features=action_features,
        action_mask=action_mask,
        policy_targets=policy_targets,
        policy_utilities=policy_utilities,
        policy_loss_mask=policy_loss_mask,
        policy_chosen=policy_chosen,
        policy_best=policy_best,
        q_action_features=q_action_features,
        q_action_mask=q_action_mask,
        q_win_targets=q_win_targets,
        q_depth_targets=q_depth_targets,
        q_loss_mask=q_loss_mask,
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
            data.action_features[index],
            data.action_mask[index],
            data.policy_targets[index],
            data.policy_utilities[index],
            data.policy_loss_mask[index],
            data.policy_chosen[index],
            data.policy_best[index],
            data.q_action_features[index],
            data.q_action_mask[index],
            data.q_win_targets[index],
            data.q_depth_targets[index],
            data.q_loss_mask[index],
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
    policy = metrics.get("policy", {})
    for key in ("top1_search", "top1_best", "ndcg_at_1", "mean_regret", "count"):
        value = policy.get(key) if isinstance(policy, Mapping) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            output[f"policy_{key}"] = float(value)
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
        return [[bool(item) for item in row] for row in value.detach().cpu().tolist()]
    return [[bool(item) for item in row] for row in value]


def compute_policy_metrics(
    action_logits: Tensor | Sequence[Sequence[float]],
    action_mask: Tensor | Sequence[Sequence[bool]],
    policy_loss_mask: Tensor | Sequence[bool],
    policy_utilities: Tensor | Sequence[Sequence[float]],
    policy_chosen: Tensor | Sequence[int],
    policy_best: Tensor | Sequence[int],
) -> dict[str, Any]:
    """Ranking metrics over rows that carry a policy target."""

    logit_rows = _rows(action_logits)
    mask_rows = _flags(action_mask)
    utility_rows = _rows(policy_utilities)
    loss_mask = [bool(value) for value in _as_list(policy_loss_mask)]
    chosen_values = [int(value) for value in _as_list(policy_chosen)]
    best_values = [int(value) for value in _as_list(policy_best)]

    count = 0
    search_hits = 0
    search_total = 0
    best_hits = 0
    best_total = 0
    regrets: list[float] = []

    for row in range(len(loss_mask)):
        if not loss_mask[row]:
            continue
        logits = logit_rows[row] if row < len(logit_rows) else []
        mask = mask_rows[row] if row < len(mask_rows) else []
        utilities = utility_rows[row] if row < len(utility_rows) else []
        valid = [
            index
            for index, is_valid in enumerate(mask)
            if is_valid and index < len(logits) and index < len(utilities)
        ]
        if not valid:
            continue
        predicted = max(valid, key=lambda index: logits[index])
        count += 1

        chosen = chosen_values[row] if row < len(chosen_values) else -1
        if chosen >= 0:
            search_total += 1
            if predicted == chosen:
                search_hits += 1

        best = best_values[row] if row < len(best_values) else -1
        if best >= 0:
            best_total += 1
            if predicted == best:
                best_hits += 1

        regrets.append(max(utilities[index] for index in valid) - utilities[predicted])

    top1_best = best_hits / best_total if best_total else None
    return {
        "count": count,
        "top1_search": search_hits / search_total if search_total else None,
        "top1_best": top1_best,
        # NDCG@1 with a single relevant action is exactly top-1 accuracy.
        "ndcg_at_1": top1_best,
        "mean_regret": sum(regrets) / len(regrets) if regrets else None,
    }


def _cube(
    value: Tensor | Sequence[Sequence[Sequence[float]]],
) -> list[list[list[float]]]:
    """Convert a ``[N, A, D]`` tensor or nested sequence to nested lists."""

    if isinstance(value, Tensor):
        return [
            [[float(item) for item in action] for action in row]
            for row in value.detach().cpu().tolist()
        ]
    return [
        [[float(item) for item in action] for action in row] for row in value
    ]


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


# --- loss / passes ----------------------------------------------------------


def batch_loss(
    model: ValueNet,
    batch: Sequence[Tensor],
    *,
    pos_weight: Tensor,
    depth_loss_weight: float,
    policy_weight: float = 0.0,
    q_loss_weight: float = 0.5,
) -> tuple[Tensor, dict[str, float]]:
    (
        features,
        win_targets,
        depth_targets,
        win_mask,
        depth_mask,
        _weights,
        action_features,
        action_mask,
        policy_targets,
        _policy_utilities,
        policy_loss_mask,
        _policy_chosen,
        _policy_best,
        q_action_features,
        _q_action_mask,
        q_win_targets,
        q_depth_targets,
        q_loss_mask,
    ) = batch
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

    policy_count = int(policy_loss_mask.sum()) if policy_loss_mask.numel() else 0
    q_count = int(q_loss_mask.sum()) if q_loss_mask.numel() else 0
    needs_actions = (policy_weight > 0.0 and policy_count > 0) or (
        q_loss_weight > 0.0 and q_count > 0
    )
    hidden = model.encode(features) if needs_actions else None

    policy_loss = features.new_zeros(())
    if policy_weight > 0.0 and policy_count > 0 and hidden is not None:
        action_logits = model.score_actions(hidden, action_features, action_mask)
        valid_logits = action_logits[policy_loss_mask]
        valid_mask = action_mask[policy_loss_mask]
        valid_targets = policy_targets[policy_loss_mask]
        if valid_logits.numel() > 0:
            masked_logits = valid_logits.masked_fill(
                ~valid_mask, torch.finfo(valid_logits.dtype).min
            )
            log_probs = F.log_softmax(masked_logits, dim=1)
            policy_loss = -(valid_targets * log_probs).sum(dim=1).mean()
            loss = loss + policy_weight * policy_loss

    q_loss = features.new_zeros(())
    q_win_loss = features.new_zeros(())
    q_depth_loss = features.new_zeros(())
    if q_loss_weight > 0.0 and q_count > 0 and hidden is not None:
        q_win_logits, q_depth_logits = model.score_q(hidden, q_action_features)
        valid_win_logits = q_win_logits[q_loss_mask]
        valid_depth_logits = q_depth_logits[q_loss_mask]
        valid_win_targets = q_win_targets[q_loss_mask]
        valid_depth_targets = q_depth_targets[q_loss_mask]
        if valid_win_logits.numel() > 0:
            q_win_loss = F.binary_cross_entropy_with_logits(
                valid_win_logits, valid_win_targets
            )
            depth_log_probs = F.log_softmax(valid_depth_logits, dim=-1)
            q_depth_loss = -(
                valid_depth_targets * depth_log_probs
            ).sum(dim=-1).mean()
            q_loss = q_win_loss + q_depth_loss
            loss = loss + q_loss_weight * q_loss

    return loss, {
        "loss": float(loss.detach()),
        "win_loss": float(win_loss.detach()),
        "depth_loss": float(depth_loss.detach()),
        "policy_loss": float(policy_loss.detach()),
        "policy_count": float(policy_count),
        "q_loss": float(q_loss.detach()),
        "q_win_loss": float(q_win_loss.detach()),
        "q_depth_loss": float(q_depth_loss.detach()),
        "q_count": float(q_count),
    }


def run_loader(
    model: ValueNet,
    loader: DataLoader,
    *,
    device: torch.device,
    pos_weight: Tensor,
    depth_loss_weight: float,
    policy_weight: float = 0.0,
    q_loss_weight: float = 0.5,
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
    action_logits_all: list[Tensor] = []
    action_mask_all: list[Tensor] = []
    policy_utilities_all: list[Tensor] = []
    policy_loss_mask_all: list[Tensor] = []
    policy_chosen_all: list[Tensor] = []
    policy_best_all: list[Tensor] = []
    q_win_logits_all: list[Tensor] = []
    q_depth_logits_all: list[Tensor] = []
    q_win_targets_all: list[Tensor] = []
    q_depth_targets_all: list[Tensor] = []
    q_loss_mask_all: list[Tensor] = []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            tensors = [tensor.to(device, non_blocking=True) for tensor in batch]
            (
                features,
                win_targets,
                depth_targets,
                win_mask,
                depth_mask,
                _weights,
                action_features,
                action_mask,
                policy_targets,
                policy_utilities,
                policy_loss_mask,
                policy_chosen,
                policy_best,
                q_action_features,
                q_action_mask,
                q_win_targets,
                q_depth_targets,
                q_loss_mask,
            ) = tensors
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss, components = batch_loss(
                model,
                tensors,
                pos_weight=pos_weight,
                depth_loss_weight=depth_loss_weight,
                policy_weight=policy_weight,
                q_loss_weight=q_loss_weight,
            )
            if training:
                loss.backward()
                if gradient_clip is not None and gradient_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            losses.append(components["loss"])
            with torch.no_grad():
                hidden = model.encode(features)
                win_logits, depth_logits = model.value_heads(hidden)
                action_logits = model.score_actions(hidden, action_features, action_mask)
                q_win_logits, q_depth_logits = model.score_q(hidden, q_action_features)
            win_logits_all.append(win_logits.detach().cpu())
            win_targets_all.append(win_targets.detach().cpu())
            win_mask_all.append(win_mask.detach().cpu())
            depth_logits_all.append(depth_logits.detach().cpu())
            depth_targets_all.append(depth_targets.detach().cpu())
            depth_mask_all.append(depth_mask.detach().cpu())
            action_logits_all.append(action_logits.detach().cpu())
            action_mask_all.append(action_mask.detach().cpu())
            policy_utilities_all.append(policy_utilities.detach().cpu())
            policy_loss_mask_all.append(policy_loss_mask.detach().cpu())
            policy_chosen_all.append(policy_chosen.detach().cpu())
            policy_best_all.append(policy_best.detach().cpu())
            q_win_logits_all.append(q_win_logits.detach().cpu())
            q_depth_logits_all.append(q_depth_logits.detach().cpu())
            q_win_targets_all.append(q_win_targets.detach().cpu())
            q_depth_targets_all.append(q_depth_targets.detach().cpu())
            q_loss_mask_all.append(q_loss_mask.detach().cpu())

    if win_logits_all:
        win_logits_tensor = torch.cat(win_logits_all)
        depth_logits_tensor = torch.cat(depth_logits_all)
        action_logits_tensor = torch.cat(action_logits_all)
        action_mask_tensor = torch.cat(action_mask_all)
        policy_utilities_tensor = torch.cat(policy_utilities_all)
        policy_loss_mask_tensor = torch.cat(policy_loss_mask_all)
        policy_chosen_tensor = torch.cat(policy_chosen_all)
        policy_best_tensor = torch.cat(policy_best_all)
        q_win_logits_tensor = torch.cat(q_win_logits_all)
        q_depth_logits_tensor = torch.cat(q_depth_logits_all)
        q_win_targets_tensor = torch.cat(q_win_targets_all)
        q_depth_targets_tensor = torch.cat(q_depth_targets_all)
        q_loss_mask_tensor = torch.cat(q_loss_mask_all)
    else:
        win_logits_tensor = torch.empty((0,))
        depth_logits_tensor = torch.empty((0, DEPTH_BINS))
        action_logits_tensor = torch.empty((0, 0))
        action_mask_tensor = torch.empty((0, 0), dtype=torch.bool)
        policy_utilities_tensor = torch.empty((0, 0))
        policy_loss_mask_tensor = torch.empty((0,), dtype=torch.bool)
        policy_chosen_tensor = torch.empty((0,), dtype=torch.long)
        policy_best_tensor = torch.empty((0,), dtype=torch.long)
        q_win_logits_tensor = torch.empty((0, 0))
        q_depth_logits_tensor = torch.empty((0, 0, DEPTH_BINS))
        q_win_targets_tensor = torch.empty((0, 0))
        q_depth_targets_tensor = torch.empty((0, 0, DEPTH_BINS))
        q_loss_mask_tensor = torch.empty((0, 0), dtype=torch.bool)
    metrics = compute_metrics(
        win_logits_tensor,
        torch.cat(win_targets_all) if win_targets_all else torch.empty((0,)),
        torch.cat(win_mask_all) if win_mask_all else torch.empty((0,), dtype=torch.bool),
        depth_logits_tensor,
        torch.cat(depth_targets_all) if depth_targets_all else torch.empty((0,), dtype=torch.long),
        torch.cat(depth_mask_all) if depth_mask_all else torch.empty((0,), dtype=torch.bool),
        depth_min=model.depth_min,
    )
    metrics["policy"] = compute_policy_metrics(
        action_logits_tensor,
        action_mask_tensor,
        policy_loss_mask_tensor,
        policy_utilities_tensor,
        policy_chosen_tensor,
        policy_best_tensor,
    )
    metrics["q"] = compute_q_metrics(
        q_win_logits_tensor,
        q_depth_logits_tensor,
        q_win_targets_tensor,
        q_depth_targets_tensor,
        q_loss_mask_tensor,
        depth_min=model.depth_min,
    )
    components = {"loss": sum(losses) / len(losses)} if losses else {"loss": 0.0}
    return metrics, components


# --- checkpointing ----------------------------------------------------------


def policy_checkpoint_score(
    metrics: Mapping[str, Any] | None,
) -> tuple[float, float] | None:
    """Return a comparable policy score for checkpoint selection.

    ``metrics`` may be either the policy sub-metrics (``metrics["policy"]``) or
    a full metrics mapping containing a ``"policy"`` key. Epochs with no
    policy-scored rows or a non-finite ``top1_search`` are ineligible and
    return ``None``.

    The score is ``(top1_search, -mean_regret)`` so a plain ``>`` comparison
    prefers a higher search top-1, then a lower mean regret. A missing or
    non-finite ``mean_regret`` is ignored for the tie-break and treated as the
    worst possible regret. Callers iterating epochs in order and replacing only
    on a strict improvement keep the earliest epoch on a full tie.
    """

    if not isinstance(metrics, Mapping):
        return None
    policy = metrics.get("policy", metrics)
    if not isinstance(policy, Mapping):
        return None

    count = policy.get("count")
    if not isinstance(count, (int, float)) or isinstance(count, bool):
        return None
    if not math.isfinite(float(count)) or float(count) <= 0.0:
        return None

    top1 = policy.get("top1_search")
    if not isinstance(top1, (int, float)) or isinstance(top1, bool):
        return None
    top1_value = float(top1)
    if not math.isfinite(top1_value):
        return None

    regret = policy.get("mean_regret")
    if isinstance(regret, (int, float)) and not isinstance(regret, bool):
        regret_value = float(regret)
        if not math.isfinite(regret_value):
            regret_value = math.inf
    else:
        regret_value = math.inf

    return top1_value, -regret_value


def q_checkpoint_score(
    metrics: Mapping[str, Any] | None,
) -> tuple[float, float] | None:
    """Return a comparable Q score for checkpoint selection.

    ``metrics`` may be either the Q sub-metrics (``metrics["q"]``) or a full
    metrics mapping containing a ``"q"`` key. Epochs with no Q-scored rows or
    a non-finite ``top1`` are ineligible and return ``None``.

    The score is ``(top1, -mean_regret)`` so a plain ``>`` comparison prefers a
    higher Q top-1, then a lower mean regret. A missing or non-finite
    ``mean_regret`` is treated as the worst possible regret. Callers iterating
    epochs in order and replacing only on a strict improvement keep the
    earliest epoch on a full tie.
    """

    if not isinstance(metrics, Mapping):
        return None
    q = metrics.get("q", metrics)
    if not isinstance(q, Mapping):
        return None

    count = q.get("count")
    if not isinstance(count, (int, float)) or isinstance(count, bool):
        return None
    if not math.isfinite(float(count)) or float(count) <= 0.0:
        return None

    top1 = q.get("top1")
    if not isinstance(top1, (int, float)) or isinstance(top1, bool):
        return None
    top1_value = float(top1)
    if not math.isfinite(top1_value):
        return None

    regret = q.get("mean_regret")
    if isinstance(regret, (int, float)) and not isinstance(regret, bool):
        regret_value = float(regret)
        if not math.isfinite(regret_value):
            regret_value = math.inf
    else:
        regret_value = math.inf

    return top1_value, -regret_value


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
            "action_feature_version": ACTION_FEATURE_VERSION,
            "action_feature_dim": ACTION_FEATURE_DIM,
            "policy_args": {
                key: train_config.get(key) for key in POLICY_ARG_KEYS
            },
            "q_args": {
                key: train_config.get(key) for key in Q_ARG_KEYS
            },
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


POLICY_STATE_PREFIXES: tuple[str, ...] = ("action_encoder.", "policy_head.")
Q_STATE_PREFIXES: tuple[str, ...] = ("q_encoder.", "q_win_head.", "q_depth_head.")


def missing_q_weights(
    model: ValueNet, state: Mapping[str, Tensor]
) -> tuple[str, ...]:
    """Return Q-head state keys absent from ``state``."""

    return tuple(
        sorted(
            key
            for key in model.state_dict()
            if key.startswith(Q_STATE_PREFIXES) and key not in state
        )
    )


def load_model_weights(
    model: ValueNet,
    state: Mapping[str, Tensor],
    *,
    require_q: bool = False,
) -> tuple[str, ...]:
    """Load a checkpoint state, tolerating missing policy and Q weights.

    Returns the names of missing policy-head tensors (empty for a full match).
    Checkpoints written before the pointer head lack only the action/policy
    weights, and checkpoints written before the Q heads lack the ``q_*``
    weights; anything else mismatched is an error. Value/policy callers keep
    their existing behavior. Q inference callers pass ``require_q=True`` so a
    checkpoint without Q heads is rejected instead of silently scoring random
    weights (``missing_q_weights`` exposes the same check separately).
    """

    expected = set(model.state_dict())
    actual = set(state)
    missing = expected - actual
    unexpected = actual - expected
    missing_policy = [key for key in missing if key.startswith(POLICY_STATE_PREFIXES)]
    missing_q = [key for key in missing if key.startswith(Q_STATE_PREFIXES)]
    non_head_missing = [
        key
        for key in missing
        if not key.startswith(POLICY_STATE_PREFIXES)
        and not key.startswith(Q_STATE_PREFIXES)
    ]
    if unexpected or non_head_missing:
        raise ValueError(
            "checkpoint state does not match the model "
            f"(unexpected: {sorted(unexpected)[:5]}, "
            f"missing: {sorted(non_head_missing)[:5]})"
        )
    if require_q and missing_q:
        raise ValueError(
            "checkpoint has no Q-head weights; Q inference would be random "
            f"(missing: {sorted(missing_q)[:5]})"
        )
    model.load_state_dict(state, strict=not missing)
    return tuple(sorted(missing_policy))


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
    parser.add_argument(
        "--policy-weight",
        type=float,
        default=0.5,
        help="weight on the pointer-policy cross-entropy (0 disables the head)",
    )
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=0.7,
        help="softmax temperature for search-derived policy targets",
    )
    parser.add_argument(
        "--policy-win-weight",
        type=float,
        default=2.0,
        help="game-win weight in the action utility mean_final_ante + w * win_rate",
    )
    parser.add_argument(
        "--policy-min-signal",
        type=float,
        default=1.0,
        help="minimum utility spread required to keep a policy target",
    )
    parser.add_argument(
        "--policy-min-trials",
        type=int,
        default=2,
        help="minimum search trials per action required for a policy target",
    )
    parser.add_argument(
        "--q-loss-weight",
        type=float,
        default=0.5,
        help="weight on the per-action Q win+depth losses (0 disables Q training)",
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

    policy_kwargs: dict[str, Any] = {
        "include_policy": True,
        "policy_temperature": args.policy_temperature,
        "policy_win_weight": args.policy_win_weight,
        "policy_min_signal": args.policy_min_signal,
        "policy_min_trials": args.policy_min_trials,
    }
    train_data = encode_runs(
        split.train,
        include_exploratory=not args.drop_exploratory,
        include_next_observation=args.include_next_observation,
        exploratory_weight=args.exploratory_weight,
        **policy_kwargs,
    )
    val_data = encode_runs(
        val_runs,
        include_exploratory=not args.drop_exploratory,
        include_next_observation=args.include_next_observation,
        exploratory_weight=args.exploratory_weight,
        **policy_kwargs,
    )
    test_data = encode_runs(
        split.test,
        include_exploratory=not args.drop_exploratory,
        include_next_observation=args.include_next_observation,
        exploratory_weight=args.exploratory_weight,
        **policy_kwargs,
    )
    if len(train_data) == 0:
        raise SystemExit("train split produced no samples")

    config = ValueNetConfig(
        input_dim=FEATURE_DIM,
        hidden_sizes=tuple(args.hidden_sizes),
        dropout=args.dropout,
        depth_min=DEPTH_MIN_ANTE,
        depth_max=DEPTH_MAX_ANTE,
        action_feature_dim=ACTION_FEATURE_DIM,
    )
    model = ValueNet(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    start_epoch = 0
    if args.resume is not None:
        checkpoint = load_checkpoint(args.resume, device=device)
        missing = load_model_weights(model, checkpoint["model_state"])
        if missing:
            print(
                "warning: resumed checkpoint has no policy-head weights; the "
                "policy head starts from random initialization",
                file=sys.stderr,
            )
        elif "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_payload: dict[str, Any] = {
        "args": vars(args),
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "action_feature_version": ACTION_FEATURE_VERSION,
        "action_feature_dim": ACTION_FEATURE_DIM,
        "model_config": config.to_dict(),
        "policy_args": {
            key: getattr(args, key) for key in POLICY_ARG_KEYS
        },
        "q_args": {
            key: getattr(args, key) for key in Q_ARG_KEYS
        },
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(_jsonable(config_payload), indent=2, sort_keys=True) + "\n",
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
    best_policy_score: tuple[float, float] | None = None
    best_policy_epoch: int | None = None
    best_policy_metrics: dict[str, Any] | None = None
    best_q_score: tuple[float, float] | None = None
    best_q_epoch: int | None = None
    best_q_metrics: dict[str, Any] | None = None

    for epoch in range(start_epoch, args.epochs):
        train_metrics, train_loss = run_loader(
            model,
            train_loader,
            device=device,
            pos_weight=pos_weight,
            depth_loss_weight=args.depth_loss_weight,
            policy_weight=args.policy_weight,
            q_loss_weight=args.q_loss_weight,
            optimizer=optimizer,
            gradient_clip=args.gradient_clip,
        )
        val_metrics, val_loss = run_loader(
            model,
            val_loader,
            device=device,
            pos_weight=pos_weight,
            depth_loss_weight=args.depth_loss_weight,
            policy_weight=args.policy_weight,
            q_loss_weight=args.q_loss_weight,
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
            policy_metrics = val_metrics.get("policy", {})
            q_metrics = val_metrics.get("q", {})
            print(
                f"epoch {epoch:3d} train_loss={train_loss['loss']:.4f} "
                f"val_loss={val_loss['loss']:.4f} "
                f"win_auroc={val_metrics['win'].get('auroc')} "
                f"win_acc={val_metrics['win'].get('accuracy')} "
                f"depth_mae={val_metrics['depth'].get('expected_mae')} "
                f"depth_nll={val_metrics['depth'].get('nll')} "
                f"policy_count={policy_metrics.get('count')} "
                f"policy_top1_best={policy_metrics.get('top1_best')} "
                f"policy_regret={policy_metrics.get('mean_regret')} "
                f"q_count={q_metrics.get('count')} "
                f"q_top1={q_metrics.get('top1')} "
                f"q_regret={q_metrics.get('mean_regret')}",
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
        epoch_policy_metrics = val_metrics.get("policy", {})
        epoch_policy_score = policy_checkpoint_score(epoch_policy_metrics)
        if epoch_policy_score is not None:
            if best_policy_score is None or epoch_policy_score > best_policy_score:
                best_policy_score = epoch_policy_score
                best_policy_epoch = epoch
                best_policy_metrics = dict(epoch_policy_metrics)
                LOGGER.info(
                    "policy checkpoint: epoch %d selected "
                    "(top1_search=%.4f mean_regret=%s count=%s)",
                    epoch,
                    epoch_policy_score[0],
                    epoch_policy_metrics.get("mean_regret"),
                    epoch_policy_metrics.get("count"),
                )
                save_checkpoint(
                    args.output_dir / "best_policy.pt",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    train_config=vars(args),
                    split=split,
                    metrics=entry,
                )
            else:
                LOGGER.debug(
                    "policy checkpoint: epoch %d score=%s did not improve on %s",
                    epoch,
                    epoch_policy_score,
                    best_policy_score,
                )
        else:
            LOGGER.debug(
                "policy checkpoint: epoch %d has no eligible policy metrics", epoch
            )

        epoch_q_metrics = val_metrics.get("q", {})
        epoch_q_score = q_checkpoint_score(epoch_q_metrics)
        if epoch_q_score is not None:
            if best_q_score is None or epoch_q_score > best_q_score:
                best_q_score = epoch_q_score
                best_q_epoch = epoch
                best_q_metrics = dict(epoch_q_metrics)
                LOGGER.info(
                    "q checkpoint: epoch %d selected "
                    "(top1=%.4f mean_regret=%s count=%s)",
                    epoch,
                    epoch_q_score[0],
                    epoch_q_metrics.get("mean_regret"),
                    epoch_q_metrics.get("count"),
                )
                save_checkpoint(
                    args.output_dir / "best_q.pt",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    train_config=vars(args),
                    split=split,
                    metrics=entry,
                )
            else:
                LOGGER.debug(
                    "q checkpoint: epoch %d score=%s did not improve on %s",
                    epoch,
                    epoch_q_score,
                    best_q_score,
                )
        else:
            LOGGER.debug("q checkpoint: epoch %d has no eligible Q metrics", epoch)

    final_metrics, final_loss = run_loader(
        model,
        val_loader,
        device=device,
        pos_weight=pos_weight,
        depth_loss_weight=args.depth_loss_weight,
        policy_weight=args.policy_weight,
        q_loss_weight=args.q_loss_weight,
    )

    best_policy_meta: dict[str, Any] | None = None
    if best_policy_epoch is not None and best_policy_metrics is not None:
        best_policy_meta = {
            "epoch": best_policy_epoch,
            "count": best_policy_metrics.get("count"),
            "top1_search": best_policy_metrics.get("top1_search"),
            "top1_best": best_policy_metrics.get("top1_best"),
            "ndcg_at_1": best_policy_metrics.get("ndcg_at_1"),
            "mean_regret": best_policy_metrics.get("mean_regret"),
        }
    else:
        LOGGER.info(
            "policy checkpoint: no epoch had eligible validation policy metrics"
        )

    best_q_meta: dict[str, Any] | None = None
    if best_q_epoch is not None and best_q_metrics is not None:
        best_q_meta = {
            "epoch": best_q_epoch,
            "count": best_q_metrics.get("count"),
            "top1": best_q_metrics.get("top1"),
            "mean_regret": best_q_metrics.get("mean_regret"),
        }
    else:
        LOGGER.info("q checkpoint: no epoch had eligible validation Q metrics")

    save_checkpoint(
        args.output_dir / "checkpoint.pt",
        model=model,
        optimizer=optimizer,
        epoch=args.epochs - 1,
        train_config=vars(args),
        split=split,
        metrics={
            "val": final_metrics,
            "val_loss": final_loss,
            "best_policy": best_policy_meta,
            "best_q": best_q_meta,
        },
    )

    if history:
        history[-1]["best_policy"] = best_policy_meta
        history[-1]["best_q"] = best_q_meta
    config_payload["best_policy"] = best_policy_meta
    config_payload["best_q"] = best_q_meta
    (args.output_dir / "config.json").write_text(
        json.dumps(_jsonable(config_payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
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
            policy_weight=args.policy_weight,
            q_loss_weight=args.q_loss_weight,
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
        "best_policy": best_policy_meta,
        "val": final_metrics,
        "test": test_result,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
        )
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.policy_weight < 0.0:
        raise SystemExit("--policy-weight must be >= 0")
    if args.q_loss_weight < 0.0:
        raise SystemExit("--q-loss-weight must be >= 0")
    if args.policy_temperature <= 0.0:
        raise SystemExit("--policy-temperature must be positive")
    if args.policy_min_trials < 1:
        raise SystemExit("--policy-min-trials must be >= 1")
    result = train(args)
    print(json.dumps(_jsonable({"done": True, **result}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
