"""Entity-transformer training for value + per-action Q heads.

This path is intentionally **not** behavior cloning. It never reads
``chosen_action`` or ``chosen_action_index``. The only action-side supervision
is the counterfactual per-action Q target built from ``record.search.stats``
(``sample.q``), and it is masked per action. The action
tokens come from ``jimbo_rl.policy.encode_action`` so the same interface can be
used by later online RL with legal actions instead of search-stat actions.

Trained:
* value win BCE and 38-bin depth cross-entropy from run labels;
* Q win BCE and Q depth cross-entropy on evaluated search actions only.

Not trained:
* any policy / behavior-cloning / chosen-action loss (there is no such head).

The split is by run (``split_run_groups``), never by record. The vocabulary is
built from the train split only. Use ``--smoke`` for one forward/backward step
without writing a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import random
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .corpus import (
    ShardBatchSampler,
    ShardDataset,
    load_corpus,
    observation_has_deck_cards,
    resolve_corpus_path,
)
from .dataset import (
    DatasetSplit,
    RunGroup,
    Sample,
    dataset_summary,
    iter_samples,
    load_runs,
    split_run_groups,
)
from .entities import (
    EntityBatch,
    EntityTokens,
    EntityVocab,
    collate_entity_tokens,
    tokenize_observation,
    tokenize_observations,
)
from .entity_transformer import (
    EntityTensorBatch,
    EntityTransformer,
    EntityTransformerConfig,
    EntityTransformerOutput,
    entity_batch_to_tensors,
    save_checkpoint,
)
from .features import FEATURE_DIM, FEATURE_VERSION
from .policy import ACTION_FEATURE_DIM, ACTION_FEATURE_VERSION
from .schema import (
    DEPTH_BINS,
    DEPTH_INDEX_OFFSET,
    DEPTH_MAX_ANTE,
    DEPTH_MIN_ANTE,
)
from .metrics import LABEL_MAPPING, compute_metrics, compute_q_metrics
from .metrics import metrics_to_float as _base_metrics_to_float

# --- encoded data -----------------------------------------------------------


@dataclass(frozen=True)
class EntityEncodedData:
    """Labels and per-sample Q action tensors.

    Observations stay as samples and are tokenized when a batch is built. That
    avoids storing the 2,554-float global vector per sample in memory.
    """

    samples: tuple[Sample, ...]
    win_targets: Tensor
    depth_targets: Tensor
    win_mask: Tensor
    depth_mask: Tensor
    action_features: Tensor
    action_mask: Tensor
    q_win_targets: Tensor
    q_depth_targets: Tensor
    q_loss_mask: Tensor
    tokens: tuple[EntityTokens, ...] = ()

    def __len__(self) -> int:
        return int(self.win_targets.shape[0])

    @property
    def action_count(self) -> int:
        return int(self.action_features.shape[1])

    @property
    def q_sample_count(self) -> int:
        return int(self.q_loss_mask.any(dim=1).sum())


@dataclass(frozen=True)
class TrainingBatch:
    """One collated batch. ``action_mask``/``q_loss_mask`` identify valid Q rows."""

    entity: EntityBatch | EntityTensorBatch
    win_targets: Tensor
    depth_targets: Tensor
    win_mask: Tensor
    depth_mask: Tensor
    action_features: Tensor
    action_mask: Tensor
    q_win_targets: Tensor
    q_depth_targets: Tensor
    q_loss_mask: Tensor

    def __len__(self) -> int:
        return len(self.win_targets)


def _depth_index(label: int) -> int:
    index = int(label) - DEPTH_INDEX_OFFSET
    if not 0 <= index < DEPTH_BINS:
        raise ValueError(
            f"depth label {label} is outside "
            f"[{DEPTH_MIN_ANTE}, {DEPTH_MAX_ANTE}]"
        )
    return index


def encode_samples(samples: Sequence[Sample]) -> EntityEncodedData:
    """Encode run labels and Q targets. Chosen actions/policies are ignored."""

    samples = tuple(samples)
    if not samples:
        raise ValueError("cannot encode an empty sample set")

    win_targets = torch.tensor(
        [0.0 if sample.win_label is None else float(sample.win_label) for sample in samples],
        dtype=torch.float32,
    )
    depth_targets = torch.tensor(
        [
            _depth_index(sample.depth_label) if sample.depth_label is not None else 0
            for sample in samples
        ],
        dtype=torch.long,
    )
    win_mask = torch.tensor([sample.win_mask for sample in samples], dtype=torch.bool)
    depth_mask = torch.tensor(
        [sample.depth_mask for sample in samples], dtype=torch.bool
    )

    action_count = max(
        (
            len(sample.q.action_features)
            for sample in samples
            if sample.q is not None
        ),
        default=0,
    )
    count = len(samples)
    action_features = torch.zeros(
        (count, action_count, ACTION_FEATURE_DIM), dtype=torch.float32
    )
    action_mask = torch.zeros((count, action_count), dtype=torch.bool)
    q_win_targets = torch.zeros((count, action_count), dtype=torch.float32)
    q_depth_targets = torch.zeros(
        (count, action_count, DEPTH_BINS), dtype=torch.float32
    )
    q_loss_mask = torch.zeros((count, action_count), dtype=torch.bool)

    for row, sample in enumerate(samples):
        q = sample.q
        if q is None:
            continue
        usable = min(
            len(q.action_features),
            len(q.action_mask),
            len(q.q_win),
            len(q.q_depth),
        )
        if usable <= 0:
            continue
        action_features[row, :usable] = torch.tensor(
            q.action_features[:usable], dtype=torch.float32
        )
        mask = torch.tensor(q.action_mask[:usable], dtype=torch.bool)
        action_mask[row, :usable] = mask
        q_loss_mask[row, :usable] = mask
        q_win_targets[row, :usable] = torch.tensor(
            q.q_win[:usable], dtype=torch.float32
        )
        q_depth_targets[row, :usable] = torch.tensor(
            q.q_depth[:usable], dtype=torch.float32
        )

    return EntityEncodedData(
        samples=samples,
        win_targets=win_targets,
        depth_targets=depth_targets,
        win_mask=win_mask,
        depth_mask=depth_mask,
        action_features=action_features,
        action_mask=action_mask,
        q_win_targets=q_win_targets,
        q_depth_targets=q_depth_targets,
        q_loss_mask=q_loss_mask,
    )


# Fork-shared worker state for parallel pre-tokenization. The pool is created
# before the model or CUDA context, so forking is safe. The observations and
# vocab are inherited copy-on-write; only the resulting tokens are pickled back.
_TOKENIZE_WORKER_VOCAB: EntityVocab | None = None
_TOKENIZE_WORKER_OBSERVATIONS: tuple[Any, ...] = ()


def _tokenize_chunk(bounds: tuple[int, int]) -> tuple[EntityTokens, ...]:
    """Worker entry point; fork inherits the vocab and observation tuple."""

    vocab = _TOKENIZE_WORKER_VOCAB
    if vocab is None:  # pragma: no cover - only possible on a broken pool
        raise RuntimeError("tokenize worker started without a vocab")
    start, end = bounds
    return tokenize_observations(
        _TOKENIZE_WORKER_OBSERVATIONS[start:end], vocab
    )


def _resolve_tokenize_workers(requested: int) -> int:
    if requested < 0:
        raise ValueError("tokenize workers must be non-negative")
    if requested == 0:
        return max(1, min(8, os.cpu_count() or 1))
    return requested


def _report_pre_tokenize(
    label: str,
    done: int,
    total: int,
    started: float,
    *,
    progress: bool,
    final: bool = False,
) -> None:
    if not progress:
        return
    elapsed = max(time.perf_counter() - started, 1e-9)
    percent = 100.0 * done / total if total else 100.0
    rate = done / elapsed
    if sys.stderr.isatty():
        suffix = " done" if final else ""
        print(
            f"\r{label}: {done}/{total} ({percent:5.1f}%) "
            f"{rate:,.0f}/s elapsed {elapsed:.1f}s{suffix}",
            end="\n" if final else "",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(
            f"{label}: {done}/{total} ({percent:5.1f}%) "
            f"{rate:,.0f}/s elapsed {elapsed:.1f}s",
            file=sys.stderr,
            flush=True,
        )


def pre_tokenize(
    data: EntityEncodedData,
    vocab: EntityVocab,
    *,
    workers: int = 0,
    label: str = "pre-tokenize",
    progress: bool = False,
) -> EntityEncodedData:
    """Tokenize every observation once and cache the entity tokens.

    With ``workers`` > 1, chunked fork workers tokenize in parallel. The pool is
    created before the model/CUDA initialization, and results are merged in
    input order. ``workers=0`` selects an automatic count up to eight;
    ``workers=1`` is the serial fallback.
    """

    if data.tokens:
        return data
    observations = tuple(sample.observation for sample in data.samples)
    worker_count = _resolve_tokenize_workers(workers)
    chunk_size = 256
    chunks = [
        (start, min(start + chunk_size, len(observations)))
        for start in range(0, len(observations), chunk_size)
    ]
    started = time.perf_counter()
    _report_pre_tokenize(
        label, 0, len(observations), started, progress=progress
    )
    collected: list[EntityTokens] = []
    if worker_count <= 1 or len(observations) < max(2, worker_count * 2):
        try:
            for start, end in chunks:
                collected.extend(
                    tokenize_observations(observations[start:end], vocab)
                )
                _report_pre_tokenize(
                    label, len(collected), len(observations), started,
                    progress=progress,
                )
        finally:
            _report_pre_tokenize(
                label, len(collected), len(observations), started,
                progress=progress, final=True,
            )
    else:
        global _TOKENIZE_WORKER_VOCAB, _TOKENIZE_WORKER_OBSERVATIONS
        _TOKENIZE_WORKER_VOCAB = vocab
        _TOKENIZE_WORKER_OBSERVATIONS = observations
        try:
            context = multiprocessing.get_context("fork")
            with context.Pool(processes=worker_count) as pool:
                for chunk in pool.imap(_tokenize_chunk, chunks, chunksize=1):
                    collected.extend(chunk)
                    _report_pre_tokenize(
                        label, len(collected), len(observations), started,
                        progress=progress,
                    )
        except (OSError, ValueError):  # pragma: no cover - platform fallback
            collected = list(tokenize_observations(observations, vocab))
        finally:
            _TOKENIZE_WORKER_VOCAB = None
            _TOKENIZE_WORKER_OBSERVATIONS = ()
            _report_pre_tokenize(
                label, len(collected), len(observations), started,
                progress=progress, final=True,
            )
    return replace(data, samples=(), tokens=tuple(collected))


def collect_samples(
    runs: Sequence[RunGroup],
    *,
    limit: int | None = None,
) -> tuple[Sample, ...]:
    """Yield value/Q samples with run-level labels."""

    samples = list(iter_samples(runs))
    if limit is not None:
        if limit < 0:
            raise ValueError("sample limit must be non-negative")
        samples = samples[:limit]
    return tuple(samples)


def make_batch(
    data: EntityEncodedData | ShardDataset,
    indices: Sequence[int],
    vocab: EntityVocab,
) -> TrainingBatch:
    """Tokenize the selected observations and stack their labels/Q targets."""

    if isinstance(data, ShardDataset):
        return data.make_training_batch(indices)

    index_tuple = tuple(int(index) for index in indices)
    if not index_tuple:
        raise ValueError("cannot build an empty training batch")
    index_tensor = torch.tensor(index_tuple, dtype=torch.long)

    if data.tokens:
        entities = collate_entity_tokens([data.tokens[index] for index in index_tuple])
    else:
        entities = collate_entity_tokens(
            [
                tokenize_observation(data.samples[index].observation, vocab)
                for index in index_tuple
            ]
        )
    return TrainingBatch(
        entity=entities,
        win_targets=data.win_targets[index_tensor],
        depth_targets=data.depth_targets[index_tensor],
        win_mask=data.win_mask[index_tensor],
        depth_mask=data.depth_mask[index_tensor],
        action_features=data.action_features[index_tensor],
        action_mask=data.action_mask[index_tensor],
        q_win_targets=data.q_win_targets[index_tensor],
        q_depth_targets=data.q_depth_targets[index_tensor],
        q_loss_mask=data.q_loss_mask[index_tensor],
    )


class _IndexDataset(Dataset[int]):
    """Dataset of sample indices; collation builds one entity batch."""

    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> int:
        return index


class _BatchCollator:
    """Picklable collate_fn for DataLoader workers."""

    def __init__(
        self,
        data: EntityEncodedData | ShardDataset,
        vocab: EntityVocab,
    ) -> None:
        self.data = data
        self.vocab = vocab

    def __call__(self, indices: Sequence[int]) -> TrainingBatch:
        return make_batch(self.data, indices, self.vocab)


def make_loader(
    data: EntityEncodedData | ShardDataset,
    vocab: EntityVocab,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader[TrainingBatch]:
    """Build a DataLoader over pre-tokenized entity samples."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    if isinstance(data, ShardDataset):
        return DataLoader(
            _IndexDataset(len(data)),
            batch_sampler=ShardBatchSampler(
                data,
                batch_size=batch_size,
                shuffle=shuffle,
                seed=seed,
            ),
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=_BatchCollator(data, vocab),
            persistent_workers=num_workers > 0,
        )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        _IndexDataset(len(data)),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_BatchCollator(data, vocab),
        persistent_workers=num_workers > 0,
    )


# --- loss / forward ---------------------------------------------------------


def _forward_batch(
    model: EntityTransformer,
    batch: TrainingBatch,
) -> tuple[EntityTransformerOutput, dict[str, Tensor]]:
    device = model.device
    tensors = entity_batch_to_tensors(batch.entity, device=device)
    output = model(
        **tensors,
        action_features=batch.action_features.to(device),
        action_mask=batch.action_mask.to(device),
    )
    targets = {
        "win_targets": batch.win_targets.to(device),
        "depth_targets": batch.depth_targets.to(device),
        "win_mask": batch.win_mask.to(device),
        "depth_mask": batch.depth_mask.to(device),
        "q_win_targets": batch.q_win_targets.to(device),
        "q_depth_targets": batch.q_depth_targets.to(device),
        "q_loss_mask": batch.q_loss_mask.to(device),
    }
    return output, targets


def compute_loss(
    output: EntityTransformerOutput,
    targets: Mapping[str, Tensor],
    *,
    pos_weight: float | Tensor = 1.0,
    depth_loss_weight: float = 1.0,
    q_loss_weight: float = 0.5,
) -> tuple[Tensor, dict[str, float]]:
    """Value + Q loss. There is no policy/chosen-action term by design."""

    if depth_loss_weight < 0.0 or q_loss_weight < 0.0:
        raise ValueError("loss weights must be non-negative")

    win_targets = targets["win_targets"]
    depth_targets = targets["depth_targets"]
    win_mask = targets["win_mask"].bool()
    depth_mask = targets["depth_mask"].bool()
    device = output.win_logits.device
    dtype = output.win_logits.dtype

    if torch.is_tensor(pos_weight):
        weight = pos_weight.to(device=device, dtype=dtype).reshape(1)
    else:
        weight = torch.tensor([float(pos_weight)], device=device, dtype=dtype)

    bce = F.binary_cross_entropy_with_logits(
        output.win_logits, win_targets, reduction="none", pos_weight=weight
    )
    win_denominator = win_mask.sum().clamp(min=1)
    win_loss = (bce * win_mask.to(bce.dtype)).sum() / win_denominator

    ce = F.cross_entropy(output.depth_logits, depth_targets, reduction="none")
    depth_denominator = depth_mask.sum().clamp(min=1)
    depth_loss = (ce * depth_mask.to(ce.dtype)).sum() / depth_denominator

    q_mask = targets["q_loss_mask"].bool()
    q_count = int(q_mask.sum()) if q_mask.numel() else 0
    q_loss = output.win_logits.new_zeros(())
    q_win_loss = output.win_logits.new_zeros(())
    q_depth_loss = output.win_logits.new_zeros(())
    if q_loss_weight > 0.0 and q_count > 0:
        valid_win_logits = output.q_win_logits[q_mask]
        valid_win_targets = targets["q_win_targets"][q_mask]
        q_win_loss = F.binary_cross_entropy_with_logits(
            valid_win_logits, valid_win_targets
        )
        valid_depth_logits = output.q_depth_logits[q_mask]
        valid_depth_targets = targets["q_depth_targets"][q_mask]
        q_depth_loss = -(
            valid_depth_targets * F.log_softmax(valid_depth_logits, dim=-1)
        ).sum(dim=-1).mean()
        q_loss = q_win_loss + q_depth_loss

    loss = (
        win_loss
        + depth_loss_weight * depth_loss
        + q_loss_weight * q_loss
    )
    return loss, {
        "loss": float(loss.detach()),
        "win_loss": float(win_loss.detach()),
        "depth_loss": float(depth_loss.detach()),
        "q_loss": float(q_loss.detach()),
        "q_win_loss": float(q_win_loss.detach()),
        "q_depth_loss": float(q_depth_loss.detach()),
        "q_count": float(q_count),
        "win_count": float(win_mask.sum().detach()),
        "depth_count": float(depth_mask.sum().detach()),
    }


def batch_loss(
    model: EntityTransformer,
    batch: TrainingBatch,
    *,
    pos_weight: float | Tensor = 1.0,
    depth_loss_weight: float = 1.0,
    q_loss_weight: float = 0.5,
) -> tuple[Tensor, dict[str, float]]:
    output, targets = _forward_batch(model, batch)
    return compute_loss(
        output,
        targets,
        pos_weight=pos_weight,
        depth_loss_weight=depth_loss_weight,
        q_loss_weight=q_loss_weight,
    )


# --- metrics ----------------------------------------------------------------


def compute_q_calibration(
    q_win_logits: Tensor,
    q_win_targets: Tensor,
    q_loss_mask: Tensor,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Soft-label Brier/ECE over valid per-action Q win predictions."""

    if bins <= 0:
        raise ValueError("calibration bins must be positive")
    mask = q_loss_mask.bool().reshape(-1)
    count = int(mask.sum())
    if count == 0 or q_win_logits.numel() == 0:
        return {"calibration_count": 0, "win_brier": None, "win_ece": None}

    probabilities = torch.sigmoid(q_win_logits.reshape(-1))[mask].detach().cpu()
    labels = q_win_targets.reshape(-1)[mask].detach().cpu().to(probabilities.dtype)
    brier = float(((probabilities - labels) ** 2).mean())

    totals = [0] * bins
    label_sums = [0.0] * bins
    probability_sums = [0.0] * bins
    for probability, label in zip(
        probabilities.tolist(), labels.tolist()
    ):
        index = min(bins - 1, max(0, int(probability * bins)))
        totals[index] += 1
        label_sums[index] += float(label)
        probability_sums[index] += float(probability)
    ece = 0.0
    for index in range(bins):
        if totals[index] == 0:
            continue
        accuracy = label_sums[index] / totals[index]
        confidence = probability_sums[index] / totals[index]
        ece += totals[index] / count * abs(accuracy - confidence)

    return {
        "calibration_count": count,
        "win_brier": brier,
        "win_ece": ece,
    }


def compute_q_depth_nll(
    q_depth_logits: Tensor,
    q_depth_targets: Tensor,
    q_loss_mask: Tensor,
) -> float | None:
    """Mean soft-target negative log-likelihood over valid Q actions."""

    mask = q_loss_mask.bool().reshape(-1)
    if int(mask.sum()) == 0 or q_depth_logits.numel() == 0:
        return None
    logits = q_depth_logits.reshape(-1, q_depth_logits.shape[-1])[mask]
    targets = q_depth_targets.reshape(-1, q_depth_targets.shape[-1])[mask]
    return float(
        -(
            targets.to(logits.dtype)
            * F.log_softmax(logits, dim=-1)
        ).sum(dim=-1).mean()
    )


def metrics_to_float(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Flatten value/Q metrics, including Q calibration terms."""

    output = _base_metrics_to_float(metrics)
    q = metrics.get("q", {})
    if isinstance(q, Mapping):
        for key in ("win_brier", "win_ece", "depth_nll", "calibration_count"):
            value = q.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                output[f"q_{key}"] = float(value)
    return output


def _concat_padded_actions(tensors: Sequence[Tensor]) -> Tensor:
    """Concatenate Q tensors whose action dimension differs by batch.

    Prepared-corpus batches size the action axis from the widest sample in
    that batch, so a batch with no Q actions has width zero. Pad shorter
    batches with masked-out zeros before concatenating on the batch axis.
    """

    if not tensors:
        return torch.empty((0, 0))
    width = max(int(tensor.shape[1]) for tensor in tensors)
    padded: list[Tensor] = []
    for tensor in tensors:
        missing = width - int(tensor.shape[1])
        if missing:
            pad_shape = list(tensor.shape)
            pad_shape[1] = missing
            tensor = torch.cat(
                (
                    tensor,
                    torch.zeros(
                        pad_shape,
                        dtype=tensor.dtype,
                        device=tensor.device,
                    ),
                ),
                dim=1,
            )
        padded.append(tensor)
    return torch.cat(padded, dim=0)


def _empty_metric_tensors() -> tuple[Tensor, ...]:
    return (
        torch.empty((0,)),
        torch.empty((0,)),
        torch.empty((0,), dtype=torch.bool),
        torch.empty((0, DEPTH_BINS)),
        torch.empty((0,), dtype=torch.long),
        torch.empty((0,), dtype=torch.bool),
        torch.empty((0, 0)),
        torch.empty((0, 0, DEPTH_BINS)),
        torch.empty((0, 0)),
        torch.empty((0, 0, DEPTH_BINS)),
        torch.empty((0, 0), dtype=torch.bool),
    )


def evaluate(
    model: EntityTransformer,
    data: EntityEncodedData | ShardDataset,
    vocab: EntityVocab,
    *,
    batch_size: int,
    pos_weight: float | Tensor = 1.0,
    depth_loss_weight: float = 1.0,
    q_loss_weight: float = 0.5,
    num_workers: int = 0,
    pin_memory: bool = False,
    amp: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Evaluate value and Q metrics over one split."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    model.eval()
    win_logits: list[Tensor] = []
    win_targets: list[Tensor] = []
    win_masks: list[Tensor] = []
    depth_logits: list[Tensor] = []
    depth_targets: list[Tensor] = []
    depth_masks: list[Tensor] = []
    q_win_logits: list[Tensor] = []
    q_depth_logits: list[Tensor] = []
    q_win_targets: list[Tensor] = []
    q_depth_targets: list[Tensor] = []
    q_masks: list[Tensor] = []
    losses: list[float] = []

    with torch.no_grad():
        loader = make_loader(
            data,
            vocab,
            batch_size=batch_size,
            shuffle=False,
            seed=0,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        for batch in loader:
            with torch.autocast(
                device_type=model.device.type,
                dtype=torch.float16,
                enabled=amp and model.device.type == "cuda",
            ):
                output, targets = _forward_batch(model, batch)
                _, components = compute_loss(
                    output,
                    targets,
                    pos_weight=pos_weight,
                    depth_loss_weight=depth_loss_weight,
                    q_loss_weight=q_loss_weight,
                )
            losses.append(components["loss"])
            win_logits.append(output.win_logits.detach().cpu())
            win_targets.append(targets["win_targets"].detach().cpu())
            win_masks.append(targets["win_mask"].detach().cpu())
            depth_logits.append(output.depth_logits.detach().cpu())
            depth_targets.append(targets["depth_targets"].detach().cpu())
            depth_masks.append(targets["depth_mask"].detach().cpu())
            q_win_logits.append(output.q_win_logits.detach().cpu())
            q_depth_logits.append(output.q_depth_logits.detach().cpu())
            q_win_targets.append(targets["q_win_targets"].detach().cpu())
            q_depth_targets.append(targets["q_depth_targets"].detach().cpu())
            q_masks.append(targets["q_loss_mask"].detach().cpu())

    if win_logits:
        win_tensor = torch.cat(win_logits)
        win_target_tensor = torch.cat(win_targets)
        win_mask_tensor = torch.cat(win_masks)
        depth_tensor = torch.cat(depth_logits)
        depth_target_tensor = torch.cat(depth_targets)
        depth_mask_tensor = torch.cat(depth_masks)
        q_win_tensor = _concat_padded_actions(q_win_logits)
        q_depth_tensor = _concat_padded_actions(q_depth_logits)
        q_win_target_tensor = _concat_padded_actions(q_win_targets)
        q_depth_target_tensor = _concat_padded_actions(q_depth_targets)
        q_mask_tensor = _concat_padded_actions(q_masks)
    else:  # pragma: no cover - evaluate is never called with an empty split
        (
            win_tensor,
            win_target_tensor,
            win_mask_tensor,
            depth_tensor,
            depth_target_tensor,
            depth_mask_tensor,
            q_win_tensor,
            q_depth_tensor,
            q_win_target_tensor,
            q_depth_target_tensor,
            q_mask_tensor,
        ) = _empty_metric_tensors()

    metrics = compute_metrics(
        win_tensor,
        win_target_tensor,
        win_mask_tensor,
        depth_tensor,
        depth_target_tensor,
        depth_mask_tensor,
        depth_min=model.config.depth_min,
    )
    q_metrics = compute_q_metrics(
        q_win_tensor,
        q_depth_tensor,
        q_win_target_tensor,
        q_depth_target_tensor,
        q_mask_tensor,
        depth_min=model.config.depth_min,
    )
    q_metrics.update(
        compute_q_calibration(
            q_win_tensor, q_win_target_tensor, q_mask_tensor
        )
    )
    q_metrics["depth_nll"] = compute_q_depth_nll(
        q_depth_tensor, q_depth_target_tensor, q_mask_tensor
    )
    metrics["q"] = q_metrics

    components = {"loss": sum(losses) / len(losses) if losses else 0.0}
    return metrics, components


# --- training loop ----------------------------------------------------------


def train_epoch(
    model: EntityTransformer,
    data: EntityEncodedData | ShardDataset,
    vocab: EntityVocab,
    *,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    pos_weight: float | Tensor,
    depth_loss_weight: float,
    q_loss_weight: float,
    gradient_clip: float | None,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
    amp: bool = False,
) -> dict[str, float]:
    """One shuffled pass over the training split."""

    model.train()
    loader = make_loader(
        data,
        vocab,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    amp_enabled = amp and model.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    components_total: dict[str, float] = {}
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=model.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            loss, components = batch_loss(
                model,
                batch,
                pos_weight=pos_weight,
                depth_loss_weight=depth_loss_weight,
                q_loss_weight=q_loss_weight,
            )
        if amp_enabled:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if gradient_clip is not None and gradient_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if gradient_clip is not None and gradient_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()

        for key, value in components.items():
            components_total[key] = components_total.get(key, 0.0) + value

    batches = max(1, len(loader))
    result = {key: value / batches for key, value in components_total.items()}
    result["batches"] = float(batches)
    return result


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _limited_split(split: DatasetSplit, limit_runs: int | None) -> DatasetSplit:
    if limit_runs is None:
        return split

    def take(runs: Sequence[RunGroup]) -> tuple[RunGroup, ...]:
        return tuple(runs[:limit_runs])

    return DatasetSplit(
        train=take(split.train), val=take(split.val), test=take(split.test)
    )


# --- CLI --------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        nargs="+",
        required=True,
        help=(
            "transition JSONL paths/glob patterns, or one prepared corpus "
            "directory containing manifest.json"
        ),
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="JSONL validation fraction; ignored for prepared corpora",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.1,
        help="JSONL test fraction; ignored for prepared corpora",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader workers for pre-tokenized entity batches",
    )
    parser.add_argument(
        "--tokenize-workers",
        type=int,
        default=0,
        help=(
            "JSONL-only processes for parallel pre-tokenization; 0=auto "
            "(up to 8), 1=serial. Ignored for prepared corpora."
        ),
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=sys.stderr.isatty(),
        help="show pre-tokenization and epoch progress on stderr",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="use CUDA fp16 autocast + GradScaler",
    )
    parser.add_argument(
        "--no-cache-tokens",
        action="store_true",
        help=(
            "JSONL-only: tokenize on demand instead of caching all entity "
            "tokens; prepared corpora are always pre-tokenized"
        ),
    )
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--depth-loss-weight", type=float, default=1.0)
    parser.add_argument("--q-loss-weight", type=float, default=0.5)
    parser.add_argument("--positive-class-weight", type=float, default=1.0)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument(
        "--max-positions",
        type=int,
        default=1024,
        help="positional embedding table size; must be >= --max-tokens",
    )
    parser.add_argument(
        "--deck-context-mode",
        choices=("none", "set_v1"),
        default="none",
        help=(
            "enable the per-card deck set encoder; set_v1 requires a corpus "
            "or JSONL observations carrying schema-4 deck_cards"
        ),
    )
    parser.add_argument(
        "--deck-summary-tokens",
        type=int,
        default=32,
        help="number of learned deck summary tokens for set_v1",
    )
    parser.add_argument(
        "--deck-encoder-layers",
        type=int,
        default=2,
        help="cross-attention layers in the deck set encoder",
    )
    parser.add_argument(
        "--deck-encoder-heads",
        type=int,
        default=4,
        help="attention heads in the deck set encoder",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training/runs/entity_transformer"),
    )
    parser.add_argument(
        "--limit-runs",
        type=int,
        default=None,
        help="use at most this many runs from each split",
    )
    parser.add_argument(
        "--limit-samples",
        type=int,
        default=None,
        help="use at most this many samples from each split",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run one tiny forward/backward step and write no checkpoint",
    )
    parser.add_argument("--log-every", type=int, default=1)
    return parser


def _report_loading(
    done: int,
    total: int,
    path: Path | None,
    *,
    progress: bool,
) -> None:
    if not progress:
        return
    if path is None:
        print(f"loading runs: {total} files", file=sys.stderr, flush=True)
        return
    step = max(1, total // 20)
    if done != total and done != 1 and done % step != 0:
        return
    percent = 100.0 * done / total if total else 100.0
    line = f"loading runs: {done}/{total} files ({percent:5.1f}%)"
    if sys.stderr.isatty():
        print(f"\r{line}", end="\n" if done == total else "", file=sys.stderr, flush=True)
    else:
        print(line, file=sys.stderr, flush=True)


@dataclass(frozen=True)
class _PreparedTrainingData:
    kind: str
    vocab: EntityVocab
    train: EntityEncodedData | ShardDataset
    val: EntityEncodedData | ShardDataset
    all_summary: Mapping[str, Any]
    split_summary: Mapping[str, Mapping[str, Any]]
    split_ids: Mapping[str, Sequence[str]]
    timing: dict[str, float]
    deck_context_version: int = 0


def _prepare_training_data(
    args: argparse.Namespace,
    *,
    progress: bool = False,
) -> _PreparedTrainingData:
    corpus_path = resolve_corpus_path(args.data)
    if corpus_path is not None:
        corpus_start = time.perf_counter()
        if progress:
            print(
                f"opening corpus: {corpus_path}",
                file=sys.stderr,
                flush=True,
            )
        corpus = load_corpus(corpus_path)
        train_data = ShardDataset(
            corpus,
            "train",
            limit_runs=args.limit_runs,
            limit_samples=args.limit_samples,
        )
        if len(train_data) == 0:
            raise SystemExit("corpus train split produced no samples")
        eval_split = next(
            split
            for split in ("val", "test", "train")
            if corpus.has_split(split)
        )
        val_data = ShardDataset(
            corpus,
            eval_split,
            limit_runs=args.limit_runs,
            limit_samples=args.limit_samples,
        )
        if len(val_data) == 0:
            raise SystemExit("corpus evaluation split produced no samples")
        timing = {"corpus_load_seconds": time.perf_counter() - corpus_start}
        split_summary = {
            "train": corpus.split_summary("train"),
            "val": corpus.split_summary(eval_split),
            "test": corpus.split_summary("test"),
        }
        split_ids = {
            "train": corpus.run_ids_for_split("train"),
            "val": corpus.run_ids_for_split(eval_split),
            "test": corpus.run_ids_for_split("test"),
        }
        if progress:
            print(
                f"corpus: train={len(train_data)} "
                f"(q={train_data.q_sample_count}) "
                f"eval[{eval_split}]={len(val_data)} "
                f"(q={val_data.q_sample_count}) "
                f"shards={train_data.shard_count} "
                f"load={timing['corpus_load_seconds']:.2f}s",
                file=sys.stderr,
                flush=True,
            )
        return _PreparedTrainingData(
            kind="corpus",
            vocab=corpus.vocab,
            train=train_data,
            val=val_data,
            all_summary=corpus.dataset_summary(),
            split_summary=split_summary,
            split_ids=split_ids,
            timing=timing,
            deck_context_version=corpus.deck_context_version,
        )

    build = load_runs(
        args.data,
        progress=(
            lambda done, total, path: _report_loading(
                done, total, path, progress=progress
            )
        ),
    )
    if not build.runs:
        raise SystemExit("no labeled runs found after filtering")
    if progress:
        records = sum(len(run.records) for run in build.runs)
        skipped = len(build.skipped)
        print(
            f"loaded runs: {len(build.runs)} ({records} transitions, "
            f"{skipped} skipped)",
            file=sys.stderr,
            flush=True,
        )
    split = split_run_groups(
        build.runs,
        seed=args.seed,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
    )
    split = _limited_split(split, args.limit_runs)
    if progress:
        print(
            f"split: train={len(split.train)} val={len(split.val)} "
            f"test={len(split.test)}",
            file=sys.stderr,
            flush=True,
        )
    if not split.train:
        raise SystemExit("train split is empty; provide more runs or reduce fractions")

    # Train-only vocabulary. Validation/test observations are never inspected.
    vocab = EntityVocab.from_runs(split.train)

    train_samples = collect_samples(split.train, limit=args.limit_samples)
    if not train_samples:
        raise SystemExit("train split produced no samples")
    eval_runs = split.val or split.test or split.train
    val_samples = collect_samples(eval_runs, limit=args.limit_samples)
    if not val_samples:
        raise SystemExit("evaluation split produced no samples")

    timing: dict[str, float] = {}
    pre_start = time.perf_counter()
    if progress:
        print(
            f"encoding train samples: {len(train_samples)}",
            file=sys.stderr,
            flush=True,
        )
    train_data = encode_samples(train_samples)
    if progress:
        print(
            f"encoding val samples: {len(val_samples)}",
            file=sys.stderr,
            flush=True,
        )
    val_data = encode_samples(val_samples)
    if not args.no_cache_tokens:
        train_data = pre_tokenize(
            train_data,
            vocab,
            workers=args.tokenize_workers,
            label="pre-tokenize train",
            progress=progress,
        )
        val_data = pre_tokenize(
            val_data,
            vocab,
            workers=args.tokenize_workers,
            label="pre-tokenize val",
            progress=progress,
        )
    timing["pre_tokenize_seconds"] = time.perf_counter() - pre_start
    deck_context_version = (
        1
        if all(
            observation_has_deck_cards(record.observation)
            for run in build.runs
            for record in run.records
        )
        else 0
    )
    return _PreparedTrainingData(
        kind="jsonl",
        vocab=vocab,
        train=train_data,
        val=val_data,
        all_summary=dataset_summary(build.runs),
        split_summary={
            "train": dataset_summary(split.train),
            "val": dataset_summary(eval_runs),
            "test": dataset_summary(split.test),
        },
        split_ids={
            "train": [run.run_id for run in split.train],
            "val": [run.run_id for run in eval_runs],
            "test": [run.run_id for run in split.test],
        },
        timing=timing,
        deck_context_version=deck_context_version,
    )


def _model_config(args: argparse.Namespace, vocab: EntityVocab) -> EntityTransformerConfig:
    deck_mode = getattr(args, "deck_context_mode", "none")
    overrides = {
        "d_model": args.d_model,
        "nhead": args.nhead,
        "layers": args.layers,
        "ff": args.ff,
        "dropout": args.dropout,
        "max_tokens": args.max_tokens,
        "max_positions": args.max_positions,
        "deck_context_mode": deck_mode,
    }
    if deck_mode == "set_v1":
        overrides.update(
            {
                "deck_summary_tokens": args.deck_summary_tokens,
                "deck_encoder_layers": args.deck_encoder_layers,
                "deck_encoder_heads": args.deck_encoder_heads,
                "deck_signature_version": 1,
            }
        )
    return EntityTransformerConfig.from_vocab(vocab, **overrides)


def _smoke_step(
    model: EntityTransformer,
    data: EntityEncodedData | ShardDataset,
    vocab: EntityVocab,
    args: argparse.Namespace,
) -> dict[str, Any]:
    indices = list(range(min(max(1, args.batch_size), len(data))))
    batch = make_batch(data, indices, vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, components = batch_loss(
        model,
        batch,
        pos_weight=args.positive_class_weight,
        depth_loss_weight=args.depth_loss_weight,
        q_loss_weight=args.q_loss_weight,
    )
    loss.backward()
    optimizer.step()
    return {
        "smoke": True,
        "checkpoint_written": False,
        "samples": len(data),
        "batch_size": len(indices),
        "tokens": batch.entity.max_tokens,
        "loss": float(loss.detach()),
        "components": components,
        "loss_finite": math.isfinite(float(loss.detach())),
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    set_seed(args.seed)

    prepared = _prepare_training_data(args, progress=args.progress)
    vocab = prepared.vocab
    train_data = prepared.train
    val_data = prepared.val
    timing = prepared.timing
    pin_memory = device.type == "cuda"

    if (
        getattr(args, "deck_context_mode", "none") == "set_v1"
        and prepared.deck_context_version != 1
    ):
        raise SystemExit(
            "deck_context_mode 'set_v1' requires schema-4 observations with "
            "public deck_cards; this data source has no deck context "
            "(regenerate it with a current jimbo-env)"
        )

    config = _model_config(args, vocab)
    model = EntityTransformer(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    print(
        json.dumps(
            {
                "data_kind": prepared.kind,
                "all": prepared.all_summary,
                "split": prepared.split_summary,
                "vocab_sizes": list(vocab.category_sizes),
                "train_samples": len(train_data),
                "val_samples": len(val_data),
                "train_q_samples": train_data.q_sample_count,
                "val_q_samples": val_data.q_sample_count,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )

    if args.smoke:
        result = _smoke_step(model, train_data, vocab, args)
        print(json.dumps(_jsonable(result), indent=2, sort_keys=True), flush=True)
        return result

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_payload: dict[str, Any] = {
        "args": _jsonable(vars(args)),
        "data_kind": prepared.kind,
        "model_config": config.to_dict(),
        "entity_vocab_sizes": list(vocab.category_sizes),
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "action_feature_version": ACTION_FEATURE_VERSION,
        "action_feature_dim": ACTION_FEATURE_DIM,
        "split": {
            key: list(value) for key, value in prepared.split_ids.items()
        },
        "timing": timing,
        "label_mapping": LABEL_MAPPING,
        "loss_scope": {
            "trained": ["value_win", "value_depth", "q_win", "q_depth"],
            "not_trained": [
                "policy",
                "behavior_cloning",
                "chosen_action",
                "chosen_action_index",
            ],
        },
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(_jsonable(config_payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "vocab.json").write_text(
        json.dumps(vocab.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    history: list[dict[str, Any]] = []
    best_val_loss = math.inf
    best_epoch: int | None = None
    best_metrics: dict[str, Any] | None = None

    for epoch in range(args.epochs):
        if args.progress:
            print(
                f"training epoch {epoch + 1}/{args.epochs}",
                file=sys.stderr,
                flush=True,
            )
        train_start = time.perf_counter()
        train_components = train_epoch(
            model,
            train_data,
            vocab,
            batch_size=args.batch_size,
            optimizer=optimizer,
            pos_weight=args.positive_class_weight,
            depth_loss_weight=args.depth_loss_weight,
            q_loss_weight=args.q_loss_weight,
            gradient_clip=args.gradient_clip,
            seed=args.seed + epoch,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            amp=args.amp,
        )
        train_seconds = time.perf_counter() - train_start
        val_start = time.perf_counter()
        val_metrics, val_components = evaluate(
            model,
            val_data,
            vocab,
            batch_size=args.batch_size,
            pos_weight=args.positive_class_weight,
            depth_loss_weight=args.depth_loss_weight,
            q_loss_weight=args.q_loss_weight,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            amp=args.amp,
        )
        val_seconds = time.perf_counter() - val_start
        entry = {
            "epoch": epoch,
            "train": train_components,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "val_loss": val_components["loss"],
            "val": val_metrics,
            "val_flat": metrics_to_float(val_metrics),
        }
        history.append(entry)
        if epoch % max(1, args.log_every) == 0 or epoch == args.epochs - 1:
            win = val_metrics.get("win", {})
            depth = val_metrics.get("depth", {})
            q = val_metrics.get("q", {})
            print(
                f"epoch {epoch:3d} train_loss={train_components['loss']:.4f} "
                f"val_loss={val_components['loss']:.4f} "
                f"win_auroc={win.get('auroc')} win_acc={win.get('accuracy')} "
                f"win_ece={win.get('ece')} "
                f"depth_mae={depth.get('expected_mae')} "
                f"depth_nll={depth.get('nll')} "
                f"q_count={q.get('count')} q_top1={q.get('top1')} "
                f"q_regret={q.get('mean_regret')} "
                f"q_brier={q.get('win_brier')} q_ece={q.get('win_ece')}",
                flush=True,
            )
            (args.output_dir / "metrics_history.json").write_text(
                json.dumps(_jsonable(history), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        if val_components["loss"] < best_val_loss:
            best_val_loss = val_components["loss"]
            best_epoch = epoch
            best_metrics = val_metrics
            save_checkpoint(
                args.output_dir / "best.pt",
                model=model,
                vocab=vocab,
                optimizer=optimizer,
                epoch=epoch,
                extra={
                    "train_args": _jsonable(vars(args)),
                    "split": config_payload["split"],
                    "metrics": _jsonable(entry),
                    "loss_scope": config_payload["loss_scope"],
                },
            )

    final_metrics, final_components = evaluate(
        model,
        val_data,
        vocab,
        batch_size=args.batch_size,
        pos_weight=args.positive_class_weight,
        depth_loss_weight=args.depth_loss_weight,
        q_loss_weight=args.q_loss_weight,
    )
    save_checkpoint(
        args.output_dir / "checkpoint.pt",
        model=model,
        vocab=vocab,
        optimizer=optimizer,
        epoch=args.epochs - 1,
        extra={
            "train_args": _jsonable(vars(args)),
            "split": config_payload["split"],
            "history": _jsonable(history),
            "metrics": _jsonable({"val": final_metrics, "val_loss": final_components}),
            "loss_scope": config_payload["loss_scope"],
        },
    )
    (args.output_dir / "metrics_history.json").write_text(
        json.dumps(_jsonable(history), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    result = {
        "output_dir": str(args.output_dir),
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "val": final_metrics,
        "val_flat": metrics_to_float(final_metrics),
        "q_samples": val_data.q_sample_count,
        "checkpoint_written": True,
    }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.epochs <= 0 and not args.smoke:
        raise SystemExit("--epochs must be positive")
    if args.limit_runs is not None and args.limit_runs <= 0:
        raise SystemExit("--limit-runs must be positive")
    if args.limit_samples is not None and args.limit_samples <= 0:
        raise SystemExit("--limit-samples must be positive")
    if args.q_loss_weight < 0.0 or args.depth_loss_weight < 0.0:
        raise SystemExit("loss weights must be non-negative")
    if args.tokenize_workers < 0:
        raise SystemExit("--tokenize-workers must be non-negative")
    if args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be positive")
    if args.max_positions < args.max_tokens:
        raise SystemExit("--max-positions must be at least --max-tokens")
    result = train(args)
    print(
        json.dumps(_jsonable({"done": True, **result}), indent=2, sort_keys=True),
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
