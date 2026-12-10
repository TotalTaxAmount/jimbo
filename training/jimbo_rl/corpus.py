"""Prepared-corpus manifest, compact shards, and lazy batch loading.

A corpus is built once with :func:`prepare_corpus` and then opened by
:class:`ShardDataset`. Preparation is deliberately separated into three
phases so peak memory stays near one run:

1. scan every transition file, build run-level labels, and collect the
   train-only vocabulary keys;
2. split runs by ``run_id`` (never by record);
3. re-read files and write compact numeric shards in parallel.

A shard stores tokens, global features, labels, and variable-length Q action
targets as typed arrays. Training indexes a shard lazily and pads only the
current batch, so a 5,000-run corpus never becomes 100 GB of Python objects.

The JSONL eager path remains available in :mod:`jimbo_rl.train_entity` for
small fixtures and unit tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import random
import shutil
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .dataset import RunGroup, build_runs, expand_paths, iter_samples, load_jsonl
from .dataset import split_run_ids
from .deck_context import (
    DECK_CONTEXT_VERSION,
    DECK_SIGNATURE_FIELDS,
    MAX_DECK_SIGNATURES,
)
from .entities import (
    CATEGORY_NAMES,
    ENTITY_SCHEMA_VERSION,
    MAX_ENTITY_TOKENS,
    NUM_CATEGORIES,
    TOKEN_FEATURE_DIM,
    EntityTokens,
    EntityVocab,
    tokenize_observation,
)
from .features import FEATURE_DIM, FEATURE_VERSION
from .policy import (
    ACTION_FEATURE_DIM,
    ACTION_FEATURE_V3_DIM,
    ACTION_FEATURE_V3_TO_V4_INSERT_INDEX,
    ACTION_FEATURE_V3_VERSION,
    ACTION_FEATURE_VERSION,
)
from .schema import DEPTH_BINS, DEPTH_INDEX_OFFSET, DEPTH_MAX_ANTE, DEPTH_MIN_ANTE

CORPUS_FORMAT_VERSION = 1
SHARD_FORMAT_VERSION = 1
# The deck side channel is optional for backwards compatibility: shards written
# before deck context existed are still loadable and read as all-empty deck
# arrays. ``SHARD_KEYS`` lists every array a current shard may carry, while
# ``DECK_SHARD_KEYS`` marks the ones a legacy shard can omit.
DECK_SHARD_KEYS: tuple[str, ...] = (
    "deck_entry_offsets",
    "deck_signatures",
    "deck_counts",
)
SHARD_KEYS: tuple[str, ...] = (
    "format_version",
    "token_offsets",
    "type_ids",
    "category_ids",
    "token_features",
    "global_features",
    "win_targets",
    "depth_targets",
    "win_mask",
    "depth_mask",
    "run_indices",
    "action_offsets",
    "action_features",
    "action_mask",
    "q_win_targets",
    "q_depth_targets",
    "q_loss_mask",
) + DECK_SHARD_KEYS
_REQUIRED_SHARD_KEYS: tuple[str, ...] = tuple(
    key for key in SHARD_KEYS if key not in DECK_SHARD_KEYS
)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


def observation_has_deck_cards(observation: Any) -> bool:
    """Return whether an observation carries a v4 ``deck_cards`` field.

    A validated schema v4 observation always carries the field, even when the
    public deck happens to be empty. Legacy v2/v3 observations only expose the
    aggregate ``deck_composition`` and therefore report ``False``.
    """

    if isinstance(observation, Mapping):
        return "deck_cards" in observation

    raw = getattr(observation, "raw", None)
    if isinstance(raw, Mapping):
        return "deck_cards" in raw
    return getattr(observation, "deck_cards", None) is not None


# --- progress ---------------------------------------------------------------


def _report(
    label: str,
    done: int,
    total: int,
    started: float,
    *,
    progress: bool,
    final: bool = False,
    unit: str = "items",
) -> None:
    if not progress:
        return
    elapsed = max(time.perf_counter() - started, 1e-9)
    percent = 100.0 * done / total if total else 100.0
    rate = done / elapsed
    line = (
        f"{label}: {done}/{total} {unit} ({percent:5.1f}%) "
        f"{rate:,.0f}/s elapsed {elapsed:.1f}s"
    )
    if sys.stderr.isatty():
        suffix = " done" if final else ""
        print(
            f"\r{line}{suffix}",
            end="\n" if final else "",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(line, file=sys.stderr, flush=True)


def _resolve_workers(requested: int) -> int:
    if requested < 0:
        raise ValueError("workers must be non-negative")
    if requested == 0:
        return max(1, min(8, os.cpu_count() or 1))
    return requested


# --- scan phase -------------------------------------------------------------


@dataclass
class _ScannedRun:
    run_id: str
    seed: int
    records: int
    win_label: int | None
    depth_label: int | None
    end_reason: str | None
    vocab_keys: dict[str, set[str]]
    has_deck_cards: bool = False


@dataclass
class _ScannedFile:
    path: str
    records: int
    runs: list[_ScannedRun]
    skipped: list[tuple[str, int, str]]


_SCAN_PATHS: tuple[str, ...] = ()
_SCAN_INCLUDE_STEP_CAP = False
_SCAN_INCLUDE_INCOMPLETE = False


def _scan_chunk(bounds: tuple[int, int]) -> list[_ScannedFile]:
    start, end = bounds
    files: list[_ScannedFile] = []
    for path in _SCAN_PATHS[start:end]:
        records = load_jsonl(Path(path))
        build = build_runs(
            records,
            include_step_cap=_SCAN_INCLUDE_STEP_CAP,
            include_incomplete=_SCAN_INCLUDE_INCOMPLETE,
        )
        scanned: list[_ScannedRun] = []
        for run in build.runs:
            keys = EntityVocab.collect_categories(
                record.observation for record in run.records
            )
            scanned.append(
                _ScannedRun(
                    run_id=run.run_id,
                    seed=run.seed,
                    records=len(run.records),
                    win_label=run.win_label,
                    depth_label=run.depth_label,
                    end_reason=run.end_reason,
                    vocab_keys=keys,
                    has_deck_cards=all(
                        observation_has_deck_cards(record.observation)
                        for record in run.records
                    ),
                )
            )
        files.append(
            _ScannedFile(
                path=path,
                records=len(records),
                runs=scanned,
                skipped=[
                    (skipped.run_id, skipped.record_count, skipped.reason)
                    for skipped in build.skipped
                ],
            )
        )
    return files


def _scan_files(
    paths: Sequence[Path],
    *,
    include_step_cap: bool,
    include_incomplete: bool,
    workers: int,
    progress: bool,
) -> list[_ScannedFile]:
    global _SCAN_PATHS, _SCAN_INCLUDE_STEP_CAP, _SCAN_INCLUDE_INCOMPLETE
    _SCAN_PATHS = tuple(str(path) for path in paths)
    _SCAN_INCLUDE_STEP_CAP = include_step_cap
    _SCAN_INCLUDE_INCOMPLETE = include_incomplete

    chunk_size = 32
    chunks = [
        (start, min(start + chunk_size, len(_SCAN_PATHS)))
        for start in range(0, len(_SCAN_PATHS), chunk_size)
    ]
    started = time.perf_counter()
    _report(
        "scanning corpus", 0, len(_SCAN_PATHS), started,
        progress=progress, unit="files",
    )

    collected: list[_ScannedFile] = []
    worker_count = _resolve_workers(workers)
    try:
        if worker_count <= 1 or len(_SCAN_PATHS) < max(2, worker_count * 2):
            for chunk in chunks:
                collected.extend(_scan_chunk(chunk))
                _report(
                    "scanning corpus", len(collected), len(_SCAN_PATHS),
                    started, progress=progress, unit="files",
                )
        else:
            context = multiprocessing.get_context("fork")
            with context.Pool(processes=worker_count) as pool:
                for files in pool.imap(_scan_chunk, chunks, chunksize=1):
                    collected.extend(files)
                    _report(
                        "scanning corpus", len(collected), len(_SCAN_PATHS),
                        started, progress=progress, unit="files",
                    )
    finally:
        _report(
            "scanning corpus", len(collected), len(_SCAN_PATHS), started,
            progress=progress, final=True, unit="files",
        )
    return collected


# --- shard phase ------------------------------------------------------------


@dataclass(frozen=True)
class _SourceRun:
    run_id: str
    run_index: int
    records: int


@dataclass(frozen=True)
class _ShardSource:
    path: str
    runs: tuple[_SourceRun, ...]

    @property
    def records(self) -> int:
        return sum(run.records for run in self.runs)


@dataclass(frozen=True)
class _ShardJob:
    index: int
    split: str
    split_index: int
    output: str
    sources: tuple[_ShardSource, ...]


@dataclass
class _ShardResult:
    index: int
    split: str
    path: str
    samples: int
    q_samples: int
    actions: int
    tokens: int
    bytes: int
    deck_samples: int
    deck_entries: int
    has_deck: bool
    run_stats: dict[int, tuple[int, int, int]]


_PREPARE_VOCAB: EntityVocab | None = None
_PREPARE_INCLUDE_STEP_CAP = False
_PREPARE_INCLUDE_INCOMPLETE = False


def _depth_index(label: int) -> int:
    index = int(label) - DEPTH_INDEX_OFFSET
    if not 0 <= index < DEPTH_BINS:
        raise ValueError(
            f"depth label {label} is outside "
            f"[{DEPTH_MIN_ANTE}, {DEPTH_MAX_ANTE}]"
        )
    return index


def _append_tokens(
    tokens: EntityTokens,
    *,
    type_chunks: list[np.ndarray],
    category_chunks: list[np.ndarray],
    feature_chunks: list[np.ndarray],
    lengths: list[int],
) -> None:
    type_chunks.append(
        np.fromiter(
            (token.type_id for token in tokens.tokens),
            dtype=np.uint8,
            count=len(tokens.tokens),
        )
    )
    category_chunks.append(
        np.asarray([token.category_ids for token in tokens.tokens], dtype=np.uint16)
    )
    feature_chunks.append(
        np.asarray([token.features for token in tokens.tokens], dtype=np.float32)
    )
    lengths.append(len(tokens.tokens))


def _prepare_shard(job: _ShardJob) -> _ShardResult:
    vocab = _PREPARE_VOCAB
    if vocab is None:  # pragma: no cover - only possible on a broken pool
        raise RuntimeError("shard worker started without a vocab")

    type_chunks: list[np.ndarray] = []
    category_chunks: list[np.ndarray] = []
    feature_chunks: list[np.ndarray] = []
    token_lengths: list[int] = []

    globals_list: list[np.ndarray] = []
    win_targets: list[float] = []
    depth_targets: list[int] = []
    win_masks: list[bool] = []
    depth_masks: list[bool] = []
    run_indices: list[int] = []

    action_features: list[np.ndarray] = []
    action_masks: list[bool] = []
    q_win_targets: list[float] = []
    q_depth_targets: list[np.ndarray] = []
    q_loss_masks: list[bool] = []
    action_offsets: list[int] = [0]
    deck_entry_offsets: list[int] = [0]
    deck_signature_chunks: list[np.ndarray] = []
    deck_count_chunks: list[np.ndarray] = []
    deck_samples = 0
    all_samples_have_deck = True
    run_stats: dict[int, list[int]] = {}

    for source in job.sources:
        records = load_jsonl(Path(source.path))
        build = build_runs(
            records,
            include_step_cap=_PREPARE_INCLUDE_STEP_CAP,
            include_incomplete=_PREPARE_INCLUDE_INCOMPLETE,
        )
        by_id: dict[str, RunGroup] = {run.run_id: run for run in build.runs}
        for source_run in source.runs:
            run = by_id.get(source_run.run_id)
            if run is None:
                raise RuntimeError(
                    f"run {source_run.run_id!r} disappeared from {source.path!r}"
                )
            stats = run_stats.setdefault(source_run.run_index, [0, 0, 0])
            seen = 0
            for sample in iter_samples((run,)):
                seen += 1
                stats[0] += 1
                tokens = tokenize_observation(sample.observation, vocab)
                _append_tokens(
                    tokens,
                    type_chunks=type_chunks,
                    category_chunks=category_chunks,
                    feature_chunks=feature_chunks,
                    lengths=token_lengths,
                )
                if observation_has_deck_cards(sample.observation):
                    deck_samples += 1
                else:
                    all_samples_have_deck = False
                deck_entries = tokens.deck_context.entries
                if deck_entries:
                    deck_signature_chunks.append(
                        np.asarray(
                            [entry.signature for entry in deck_entries],
                            dtype=np.uint16,
                        )
                    )
                    deck_count_chunks.append(
                        np.asarray(
                            [entry.count for entry in deck_entries],
                            dtype=np.uint32,
                        )
                    )
                deck_entry_offsets.append(
                    deck_entry_offsets[-1] + len(deck_entries)
                )
                globals_list.append(
                    np.asarray(tokens.global_features, dtype=np.float32)
                )
                win_targets.append(
                    0.0 if sample.win_label is None else float(sample.win_label)
                )
                depth_targets.append(
                    _depth_index(sample.depth_label)
                    if sample.depth_label is not None
                    else 0
                )
                win_masks.append(sample.win_mask)
                depth_masks.append(sample.depth_mask)
                run_indices.append(source_run.run_index)

                q = sample.q
                usable = 0
                if q is not None:
                    usable = min(
                        len(q.action_features),
                        len(q.action_mask),
                        len(q.q_win),
                        len(q.q_depth),
                    )
                if usable <= 0:
                    action_offsets.append(action_offsets[-1])
                    continue
                stats[1] += 1
                stats[2] += usable
                action_features.append(
                    np.asarray(q.action_features[:usable], dtype=np.float32)
                )
                action_masks.extend(bool(value) for value in q.action_mask[:usable])
                q_win_targets.extend(float(value) for value in q.q_win[:usable])
                q_depth_targets.append(
                    np.asarray(q.q_depth[:usable], dtype=np.float32)
                )
                q_loss_masks.extend(bool(value) for value in q.action_mask[:usable])
                action_offsets.append(action_offsets[-1] + usable)
            if seen != len(run.records):
                raise RuntimeError(
                    f"run {run.run_id!r} produced {seen} samples for "
                    f"{len(run.records)} records"
                )

    sample_count = len(globals_list)
    if sample_count == 0:
        raise RuntimeError(f"shard {job.output!r} would be empty")

    token_offsets = np.zeros((sample_count + 1,), dtype=np.int32)
    np.cumsum(np.asarray(token_lengths, dtype=np.int32), out=token_offsets[1:])
    type_ids = (
        np.concatenate(type_chunks)
        if type_chunks
        else np.zeros((0,), dtype=np.uint8)
    )
    category_ids = (
        np.concatenate(category_chunks)
        if category_chunks
        else np.zeros((0, NUM_CATEGORIES), dtype=np.uint16)
    )
    token_features = (
        np.concatenate(feature_chunks)
        if feature_chunks
        else np.zeros((0, TOKEN_FEATURE_DIM), dtype=np.float32)
    )
    global_features = np.stack(globals_list).astype(np.float32, copy=False)
    action_count = int(action_offsets[-1])
    if action_count:
        flat_action_features = np.concatenate(action_features).astype(
            np.float32, copy=False
        )
        flat_q_depth = np.concatenate(q_depth_targets).astype(
            np.float32, copy=False
        )
    else:
        flat_action_features = np.zeros(
            (0, ACTION_FEATURE_DIM), dtype=np.float32
        )
        flat_q_depth = np.zeros((0, DEPTH_BINS), dtype=np.float32)

    deck_signatures = (
        np.concatenate(deck_signature_chunks)
        if deck_signature_chunks
        else np.zeros((0, len(DECK_SIGNATURE_FIELDS)), dtype=np.uint16)
    )
    deck_counts = (
        np.concatenate(deck_count_chunks)
        if deck_count_chunks
        else np.zeros((0,), dtype=np.uint32)
    )

    output = Path(job.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp.npz")
    try:
        np.savez(
            temporary,
            format_version=np.asarray(SHARD_FORMAT_VERSION, dtype=np.int32),
            token_offsets=token_offsets,
            type_ids=type_ids,
            category_ids=category_ids,
            token_features=token_features,
            global_features=global_features,
            win_targets=np.asarray(win_targets, dtype=np.float32),
            depth_targets=np.asarray(depth_targets, dtype=np.int64),
            win_mask=np.asarray(win_masks, dtype=np.bool_),
            depth_mask=np.asarray(depth_masks, dtype=np.bool_),
            run_indices=np.asarray(run_indices, dtype=np.int32),
            action_offsets=np.asarray(action_offsets, dtype=np.int32),
            action_features=flat_action_features,
            action_mask=np.asarray(action_masks, dtype=np.bool_),
            q_win_targets=np.asarray(q_win_targets, dtype=np.float32),
            q_depth_targets=flat_q_depth,
            q_loss_mask=np.asarray(q_loss_masks, dtype=np.bool_),
            deck_entry_offsets=np.asarray(
                deck_entry_offsets, dtype=np.int32
            ),
            deck_signatures=deck_signatures,
            deck_counts=deck_counts,
        )
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()

    return _ShardResult(
        index=job.index,
        split=job.split,
        path=str(output),
        samples=sample_count,
        q_samples=sum(stats[1] for stats in run_stats.values()),
        actions=action_count,
        tokens=int(token_offsets[-1]),
        bytes=output.stat().st_size,
        deck_samples=deck_samples,
        deck_entries=int(deck_entry_offsets[-1]),
        has_deck=all_samples_have_deck and sample_count > 0,
        run_stats={key: tuple(value) for key, value in run_stats.items()},
    )


def _write_shards(
    jobs: Sequence[_ShardJob],
    *,
    vocab: EntityVocab,
    include_step_cap: bool,
    include_incomplete: bool,
    workers: int,
    progress: bool,
) -> list[_ShardResult]:
    global _PREPARE_VOCAB, _PREPARE_INCLUDE_STEP_CAP, _PREPARE_INCLUDE_INCOMPLETE
    _PREPARE_VOCAB = vocab
    _PREPARE_INCLUDE_STEP_CAP = include_step_cap
    _PREPARE_INCLUDE_INCOMPLETE = include_incomplete

    started = time.perf_counter()
    _report(
        "writing shards", 0, len(jobs), started,
        progress=progress, unit="shards",
    )
    results: list[_ShardResult] = []
    worker_count = _resolve_workers(workers)
    try:
        if worker_count <= 1 or len(jobs) < max(2, worker_count * 2):
            for job in jobs:
                results.append(_prepare_shard(job))
                _report(
                    "writing shards", len(results), len(jobs), started,
                    progress=progress, unit="shards",
                )
        else:
            context = multiprocessing.get_context("fork")
            with context.Pool(processes=worker_count) as pool:
                for result in pool.imap(_prepare_shard, jobs, chunksize=1):
                    results.append(result)
                    _report(
                        "writing shards", len(results), len(jobs), started,
                        progress=progress, unit="shards",
                    )
    finally:
        _report(
            "writing shards", len(results), len(jobs), started,
            progress=progress, final=True, unit="shards",
        )
    return results


# --- manifest ---------------------------------------------------------------


@dataclass(frozen=True)
class CorpusRun:
    index: int
    run_id: str
    seed: int
    source: str
    split: str
    records: int
    win_label: int | None
    depth_label: int | None
    end_reason: str | None
    shard: int
    samples: int = 0
    q_samples: int = 0
    actions: int = 0


@dataclass(frozen=True)
class CorpusShard:
    index: int
    split: str
    path: str
    runs: int
    samples: int
    q_samples: int
    actions: int
    tokens: int
    bytes: int


@dataclass(frozen=True)
class CorpusManifest:
    root: Path
    seed: int
    val_fraction: float
    test_fraction: float
    runs: tuple[CorpusRun, ...]
    shards: tuple[CorpusShard, ...]
    split_ids: Mapping[str, tuple[str, ...]]
    vocab: EntityVocab
    vocab_sha256: str
    summary: Mapping[str, Any]
    raw: Mapping[str, Any] = field(repr=False)

    def shards_for_split(self, split: str) -> tuple[CorpusShard, ...]:
        return tuple(shard for shard in self.shards if shard.split == split)

    def runs_for_split(self, split: str) -> tuple[CorpusRun, ...]:
        ids = set(self.split_ids.get(split, ()))
        return tuple(run for run in self.runs if run.run_id in ids)

    def run_ids_for_split(self, split: str) -> list[str]:
        return list(self.split_ids.get(split, ()))

    def split_summary(self, split: str) -> dict[str, Any]:
        runs = self.runs_for_split(split)
        shards = self.shards_for_split(split)
        return {
            "runs": len(runs),
            "records": sum(run.records for run in runs),
            "samples": sum(shard.samples for shard in shards),
            "q_samples": sum(shard.q_samples for shard in shards),
            "q_actions": sum(shard.actions for shard in shards),
            "wins": sum(1 for run in runs if run.win_label == 1),
            "losses": sum(1 for run in runs if run.win_label == 0),
            "masked_runs": sum(1 for run in runs if run.win_label is None),
            "shards": len(shards),
        }

    def dataset_summary(self) -> dict[str, Any]:
        return {
            "runs": len(self.runs),
            "records": sum(run.records for run in self.runs),
            "samples": sum(shard.samples for shard in self.shards),
            "q_samples": sum(shard.q_samples for shard in self.shards),
            "q_actions": sum(shard.actions for shard in self.shards),
            "wins": sum(1 for run in self.runs if run.win_label == 1),
            "losses": sum(1 for run in self.runs if run.win_label == 0),
            "masked_runs": sum(1 for run in self.runs if run.win_label is None),
            "shards": len(self.shards),
        }

    def has_split(self, split: str) -> bool:
        return bool(self.shards_for_split(split))

    @property
    def vocab_path(self) -> Path:
        return self.root / str(self.raw["vocab_file"])

    @property
    def deck_context_version(self) -> int:
        return int(self.raw.get("deck_context_version", 0))

    @property
    def action_feature_version(self) -> int:
        schema = self.raw.get("schema", {})
        if not isinstance(schema, Mapping):
            return -1
        return int(schema.get("action_feature_version", -1))

    @property
    def action_feature_dim(self) -> int:
        schema = self.raw.get("schema", {})
        if not isinstance(schema, Mapping):
            return -1
        return int(schema.get("action_feature_dim", -1))


def _schema_payload() -> dict[str, Any]:
    return {
        "corpus_format_version": CORPUS_FORMAT_VERSION,
        "shard_format_version": SHARD_FORMAT_VERSION,
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "action_feature_version": ACTION_FEATURE_VERSION,
        "action_feature_dim": ACTION_FEATURE_DIM,
        "entity_schema_version": ENTITY_SCHEMA_VERSION,
        "category_count": NUM_CATEGORIES,
        "token_feature_dim": TOKEN_FEATURE_DIM,
        "max_entity_tokens": MAX_ENTITY_TOKENS,
        "depth_bins": DEPTH_BINS,
        "depth_index_offset": DEPTH_INDEX_OFFSET,
    }


def load_corpus(path: str | Path | CorpusManifest) -> CorpusManifest:
    """Load and validate a prepared-corpus manifest without reading shards."""

    if isinstance(path, CorpusManifest):
        return path
    raw_path = Path(path)
    if raw_path.is_dir():
        manifest_path = raw_path / "manifest.json"
    else:
        manifest_path = raw_path
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no corpus manifest at {manifest_path}")
    root = manifest_path.parent.resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("corpus manifest must be a JSON object")
    deck_context_version = payload.get("deck_context_version", 0)
    if deck_context_version not in (0, 1):
        raise ValueError(
            f"unsupported corpus deck context version {deck_context_version!r}"
        )
    if deck_context_version == 1:
        fields = tuple(payload.get("deck_signature_fields", ()))
        if fields != DECK_SIGNATURE_FIELDS:
            raise ValueError(
                "corpus deck signature fields do not match this tokenizer"
            )

    expected = _schema_payload()
    schema = payload.get("schema")
    if not isinstance(schema, Mapping):
        raise ValueError("corpus manifest is missing its schema block")
    current_action_pair = (ACTION_FEATURE_VERSION, ACTION_FEATURE_DIM)
    legacy_action_pair = (ACTION_FEATURE_V3_VERSION, ACTION_FEATURE_V3_DIM)
    try:
        manifest_action_version = int(schema.get("action_feature_version", -1))
        manifest_action_dim = int(schema.get("action_feature_dim", -1))
    except (TypeError, ValueError):
        manifest_action_version = -1
        manifest_action_dim = -1
    if (manifest_action_version, manifest_action_dim) not in (
        current_action_pair,
        legacy_action_pair,
    ):
        raise ValueError(
            "corpus action feature schema mismatch: "
            f"manifest={manifest_action_version}/{manifest_action_dim}, "
            f"expected={current_action_pair[0]}/{current_action_pair[1]} "
            f"or legacy {legacy_action_pair[0]}/{legacy_action_pair[1]}"
        )
    expected.pop("action_feature_version")
    expected.pop("action_feature_dim")
    for key, value in expected.items():
        try:
            actual = int(schema.get(key, -1))
        except (TypeError, ValueError):
            actual = -1
        if actual != value:
            raise ValueError(
                f"corpus schema mismatch for {key!r}: "
                f"manifest={schema.get(key)!r}, expected={value!r}"
            )

    vocab_file = payload.get("vocab_file")
    if not isinstance(vocab_file, str):
        raise ValueError("corpus manifest is missing vocab_file")
    vocab_bytes = (root / vocab_file).read_bytes()
    digest = hashlib.sha256(vocab_bytes).hexdigest()
    if digest != payload.get("vocab_sha256"):
        raise ValueError("corpus vocab hash does not match the manifest")
    vocab = EntityVocab.from_dict(json.loads(vocab_bytes))
    if tuple(vocab.category_sizes) != tuple(payload.get("vocab_sizes", ())):
        raise ValueError("corpus vocab sizes do not match the manifest")
    if max(vocab.category_sizes) > np.iinfo(np.uint16).max:
        raise ValueError("corpus vocab exceeds the shard uint16 category range")

    shard_entries = payload.get("shards")
    run_entries = payload.get("runs")
    split_payload = payload.get("split_ids")
    if not isinstance(shard_entries, list) or not isinstance(run_entries, list):
        raise ValueError("corpus manifest is missing shards or runs")
    if not isinstance(split_payload, Mapping):
        raise ValueError("corpus manifest is missing split_ids")

    shards = tuple(
        CorpusShard(
            index=int(entry["index"]),
            split=str(entry["split"]),
            path=str(entry["path"]),
            runs=int(entry["runs"]),
            samples=int(entry["samples"]),
            q_samples=int(entry["q_samples"]),
            actions=int(entry["actions"]),
            tokens=int(entry["tokens"]),
            bytes=int(entry["bytes"]),
        )
        for entry in shard_entries
    )
    runs = tuple(
        CorpusRun(
            index=int(entry["index"]),
            run_id=str(entry["run_id"]),
            seed=int(entry["seed"]),
            source=str(entry.get("source", "")),
            split=str(entry["split"]),
            records=int(entry["records"]),
            win_label=entry.get("win_label"),
            depth_label=entry.get("depth_label"),
            end_reason=entry.get("end_reason"),
            shard=int(entry["shard"]),
            samples=int(entry.get("samples", 0)),
            q_samples=int(entry.get("q_samples", 0)),
            actions=int(entry.get("actions", 0)),
        )
        for entry in run_entries
    )
    split_ids = {
        str(split): tuple(str(run_id) for run_id in ids)
        for split, ids in split_payload.items()
    }
    for split in SPLIT_NAMES:
        split_ids.setdefault(split, ())
    split_sets = {split: set(ids) for split, ids in split_ids.items()}
    for run in runs:
        if run.split not in SPLIT_NAMES:
            raise ValueError(f"run {run.run_id!r} has unknown split {run.split!r}")
        if run.run_id not in split_sets[run.split]:
            raise ValueError(
                f"run {run.run_id!r} is missing from split_ids[{run.split!r}]"
            )
    by_index = {shard.index: shard for shard in shards}
    if len(by_index) != len(shards):
        raise ValueError("corpus manifest has duplicate shard indices")
    for shard in shards:
        if shard.split not in SPLIT_NAMES:
            raise ValueError(f"shard {shard.path!r} has unknown split")
        if not (root / shard.path).is_file():
            raise FileNotFoundError(f"corpus shard is missing: {root / shard.path}")
    for run in runs:
        shard = by_index.get(run.shard)
        if shard is None:
            raise ValueError(f"run {run.run_id!r} references a missing shard")
        if shard.split != run.split:
            raise ValueError(f"run {run.run_id!r} and its shard disagree on split")

    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError("corpus manifest is missing its summary")
    return CorpusManifest(
        root=root,
        seed=int(payload.get("seed", 0)),
        val_fraction=float(payload.get("val_fraction", 0.0)),
        test_fraction=float(payload.get("test_fraction", 0.0)),
        runs=runs,
        shards=shards,
        split_ids=split_ids,
        vocab=vocab,
        vocab_sha256=digest,
        summary=summary,
        raw=payload,
    )


# --- preparation ------------------------------------------------------------


def _group_shards(
    sources: Sequence[_ShardSource],
    *,
    shard_samples: int,
    max_runs_per_shard: int,
) -> list[tuple[_ShardSource, ...]]:
    groups: list[tuple[_ShardSource, ...]] = []
    current: list[_ShardSource] = []
    current_records = 0
    current_runs = 0
    for source in sources:
        source_runs = len(source.runs)
        if current and (
            current_records + source.records > shard_samples
            or current_runs + source_runs > max_runs_per_shard
        ):
            groups.append(tuple(current))
            current = []
            current_records = 0
            current_runs = 0
        current.append(source)
        current_records += source.records
        current_runs += source_runs
    if current:
        groups.append(tuple(current))
    return groups


def prepare_corpus(
    patterns: Iterable[str | Path],
    output_dir: str | Path,
    *,
    seed: int = 0,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    shard_samples: int = 4096,
    max_runs_per_shard: int = 50,
    workers: int = 0,
    progress: bool = False,
    overwrite: bool = False,
    include_step_cap: bool = False,
    include_incomplete: bool = False,
    limit_runs: int | None = None,
    require_deck_context: bool = False,
) -> CorpusManifest:
    """Build a manifest, train-only vocab, and compact shards.

    The source corpus is read twice: once for run labels and vocabulary keys,
    and once to tokenize and write shards. Neither pass holds more than one
    source file or one shard group in memory.
    """

    patterns = [str(pattern) for pattern in patterns]
    if shard_samples <= 0:
        raise ValueError("shard_samples must be positive")
    if max_runs_per_shard <= 0:
        raise ValueError("max_runs_per_shard must be positive")
    if limit_runs is not None and limit_runs <= 0:
        raise ValueError("limit_runs must be positive")
    if not 0.0 <= val_fraction < 1.0 or not 0.0 <= test_fraction < 1.0:
        raise ValueError("split fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1")

    output_dir = Path(output_dir).resolve()
    manifest_path = output_dir / "manifest.json"
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"corpus output is not empty: {output_dir} "
                "(pass overwrite=True to rebuild)"
            )
        shards_dir = output_dir / "shards"
        if shards_dir.exists():
            shutil.rmtree(shards_dir)
        for name in ("manifest.json", "manifest.json.tmp", "vocab.json"):
            path = output_dir / name
            if path.exists():
                path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    paths = expand_paths(patterns)
    if not paths:
        raise FileNotFoundError("no transition files matched the corpus patterns")

    scanned = _scan_files(
        paths,
        include_step_cap=include_step_cap,
        include_incomplete=include_incomplete,
        workers=workers,
        progress=progress,
    )

    run_order: list[str] = []
    runs_by_id: dict[str, _ScannedRun] = {}
    run_source: dict[str, str] = {}
    skipped: list[tuple[str, int, str]] = []
    for file in scanned:
        skipped.extend(file.skipped)
        for run in file.runs:
            if run.run_id in runs_by_id:
                raise ValueError(f"duplicate run_id across source files: {run.run_id!r}")
            runs_by_id[run.run_id] = run
            run_source[run.run_id] = file.path
            run_order.append(run.run_id)

    train_ids, val_ids, test_ids = split_run_ids(
        run_order,
        seed=seed,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
    )
    if limit_runs is not None:
        train_ids = train_ids[:limit_runs]
        val_ids = val_ids[:limit_runs]
        test_ids = test_ids[:limit_runs]
    split_ids = {"train": train_ids, "val": val_ids, "test": test_ids}
    selected = set(train_ids) | set(val_ids) | set(test_ids)
    if not selected:
        raise ValueError("no labeled runs found after filtering")
    if require_deck_context:
        missing = sorted(
            run_id
            for run_id in selected
            if not runs_by_id[run_id].has_deck_cards
        )
        if missing:
            preview = ", ".join(missing[:3])
            raise ValueError(
                f"{len(missing)} selected run(s) have no schema-4 "
                f"deck_cards (for example {preview}); regenerate observations "
                "with a current jimbo-env before preparing a deck corpus"
            )
    run_split = {
        run_id: split for split in SPLIT_NAMES for run_id in split_ids[split]
    }

    collected: dict[str, set[str]] = {
        name: set() for name in CATEGORY_NAMES
    }
    for run_id in train_ids:
        for name, keys in runs_by_id[run_id].vocab_keys.items():
            collected.setdefault(name, set()).update(keys)
    vocab = EntityVocab.from_collected(collected)
    if max(vocab.category_sizes) > np.iinfo(np.uint16).max:
        raise ValueError("vocab is too large for the shard uint16 category range")

    vocab_payload = json.dumps(vocab.to_dict(), indent=2, sort_keys=True) + "\n"
    vocab_bytes = vocab_payload.encode("utf-8")
    vocab_sha256 = hashlib.sha256(vocab_bytes).hexdigest()
    (output_dir / "vocab.json").write_bytes(vocab_bytes)

    # Assign stable run indices in scan order, then group whole source files
    # into shards per split. A file with runs in more than one split is read
    # once for each split, which is rare and keeps the split leak-free.
    run_index = {run_id: index for index, run_id in enumerate(run_order)}
    sources_by_split: dict[str, list[_ShardSource]] = {
        split: [] for split in SPLIT_NAMES
    }
    for file in scanned:
        by_split: dict[str, list[_SourceRun]] = {split: [] for split in SPLIT_NAMES}
        for run in file.runs:
            if run.run_id not in selected:
                continue
            by_split[run_split[run.run_id]].append(
                _SourceRun(
                    run_id=run.run_id,
                    run_index=run_index[run.run_id],
                    records=run.records,
                )
            )
        for split in SPLIT_NAMES:
            if by_split[split]:
                sources_by_split[split].append(
                    _ShardSource(path=file.path, runs=tuple(by_split[split]))
                )

    jobs: list[_ShardJob] = []
    run_shard: dict[int, int] = {}
    for split in SPLIT_NAMES:
        groups = _group_shards(
            sources_by_split[split],
            shard_samples=shard_samples,
            max_runs_per_shard=max_runs_per_shard,
        )
        for split_index, group in enumerate(groups):
            index = len(jobs)
            path = output_dir / "shards" / f"{split}-{split_index:05d}.npz"
            job = _ShardJob(
                index=index,
                split=split,
                split_index=split_index,
                output=str(path),
                sources=group,
            )
            jobs.append(job)
            for source in group:
                for source_run in source.runs:
                    run_shard[source_run.run_index] = index

    if progress:
        print(
            f"corpus: {len(selected)} runs, {len(jobs)} shards, "
            f"vocab={vocab.category_sizes}",
            file=sys.stderr,
            flush=True,
        )

    results = _write_shards(
        jobs,
        vocab=vocab,
        include_step_cap=include_step_cap,
        include_incomplete=include_incomplete,
        workers=workers,
        progress=progress,
    )
    results_by_index = {result.index: result for result in results}
    if len(results_by_index) != len(jobs):
        raise RuntimeError("shard writer returned an incomplete result set")

    run_stats: dict[int, tuple[int, int, int]] = {}
    for result in results:
        run_stats.update(result.run_stats)

    shard_entries: list[dict[str, Any]] = []
    runs: list[CorpusRun] = []
    for job in jobs:
        result = results_by_index[job.index]
        relative = os.path.relpath(Path(result.path), output_dir)
        shard_entries.append(
            {
                "index": result.index,
                "split": result.split,
                "path": relative,
                "runs": sum(len(source.runs) for source in job.sources),
                "samples": result.samples,
                "q_samples": result.q_samples,
                "actions": result.actions,
                "tokens": result.tokens,
                "bytes": result.bytes,
                "deck_samples": result.deck_samples,
                "deck_entries": result.deck_entries,
            }
        )
    for run_id in run_order:
        if run_id not in selected:
            continue
        scanned_run = runs_by_id[run_id]
        index = run_index[run_id]
        samples, q_samples, actions = run_stats.get(index, (0, 0, 0))
        runs.append(
            CorpusRun(
                index=index,
                run_id=run_id,
                seed=scanned_run.seed,
                source=run_source[run_id],
                split=run_split[run_id],
                records=scanned_run.records,
                win_label=scanned_run.win_label,
                depth_label=scanned_run.depth_label,
                end_reason=scanned_run.end_reason,
                shard=run_shard[index],
                samples=samples,
                q_samples=q_samples,
                actions=actions,
            )
        )

    split_summaries = {
        split: {
            "runs": len(split_ids[split]),
            "samples": sum(
                entry["samples"]
                for entry in shard_entries
                if entry["split"] == split
            ),
            "q_samples": sum(
                entry["q_samples"]
                for entry in shard_entries
                if entry["split"] == split
            ),
            "q_actions": sum(
                entry["actions"]
                for entry in shard_entries
                if entry["split"] == split
            ),
            "wins": sum(
                1
                for run in runs
                if run.split == split and run.win_label == 1
            ),
            "losses": sum(
                1
                for run in runs
                if run.split == split and run.win_label == 0
            ),
            "masked_runs": sum(
                1
                for run in runs
                if run.split == split and run.win_label is None
            ),
            "shards": sum(
                1 for entry in shard_entries if entry["split"] == split
            ),
        }
        for split in SPLIT_NAMES
    }
    summary = {
        "files": len(paths),
        "source_records": sum(file.records for file in scanned),
        "records": sum(run.records for run in runs),
        "runs": len(selected),
        "skipped_runs": len(skipped),
        "splits": split_summaries,
    }
    manifest_payload = {
        "corpus_format_version": CORPUS_FORMAT_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deck_context_version": (
            DECK_CONTEXT_VERSION
            if results and all(result.has_deck for result in results)
            else 0
        ),
        "deck_signature_fields": list(DECK_SIGNATURE_FIELDS),
        "deck_max_signatures": MAX_DECK_SIGNATURES,
        "schema": _schema_payload(),
        "source": {
            "patterns": [str(pattern) for pattern in patterns],
            "files": len(paths),
            "include_step_cap": include_step_cap,
            "include_incomplete": include_incomplete,
        },
        "seed": seed,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "limit_runs": limit_runs,
        "split_ids": {
            split: list(split_ids[split]) for split in SPLIT_NAMES
        },
        "vocab_file": "vocab.json",
        "vocab_sha256": vocab_sha256,
        "vocab_sizes": list(vocab.category_sizes),
        "summary": summary,
        "shards": shard_entries,
        "runs": [
            {
                "index": run.index,
                "run_id": run.run_id,
                "seed": run.seed,
                "source": run.source,
                "split": run.split,
                "records": run.records,
                "win_label": run.win_label,
                "depth_label": run.depth_label,
                "end_reason": run.end_reason,
                "shard": run.shard,
                "samples": run.samples,
                "q_samples": run.q_samples,
                "actions": run.actions,
            }
            for run in runs
        ],
    }
    temporary = manifest_path.with_name("manifest.json.tmp")
    temporary.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, manifest_path)
    elapsed = time.perf_counter() - started
    if progress:
        print(
            f"corpus ready in {elapsed:.1f}s: {summary['runs']} runs, "
            f"{sum(entry['samples'] for entry in shard_entries)} samples, "
            f"{len(shard_entries)} shards",
            file=sys.stderr,
            flush=True,
        )
    return load_corpus(output_dir)


# --- lazy loading -----------------------------------------------------------


@dataclass(frozen=True)
class _ShardArrays:
    token_offsets: np.ndarray
    type_ids: np.ndarray
    category_ids: np.ndarray
    token_features: np.ndarray
    global_features: np.ndarray
    win_targets: np.ndarray
    depth_targets: np.ndarray
    win_mask: np.ndarray
    depth_mask: np.ndarray
    run_indices: np.ndarray
    action_offsets: np.ndarray
    action_features: np.ndarray
    action_mask: np.ndarray
    q_win_targets: np.ndarray
    q_depth_targets: np.ndarray
    q_loss_mask: np.ndarray
    deck_entry_offsets: np.ndarray
    deck_signatures: np.ndarray
    deck_counts: np.ndarray


def _pad_legacy_action_features(
    features: np.ndarray, *, source_dim: int
) -> np.ndarray:
    """Upgrade v3 action feature rows to the current v4 layout.

    The new ``BuyAndUseConsumable`` one-hot is a zero column at index 17; old
    columns 0..16 are unchanged and old columns 17..50 move to 18..51.
    """

    if source_dim == ACTION_FEATURE_DIM:
        return features
    if source_dim != ACTION_FEATURE_V3_DIM:
        raise ValueError(
            f"unsupported action feature dimension {source_dim}"
        )
    insert_index = ACTION_FEATURE_V3_TO_V4_INSERT_INDEX
    padded = np.zeros(
        (features.shape[0], ACTION_FEATURE_DIM), dtype=np.float32
    )
    padded[:, :insert_index] = features[:, :insert_index]
    padded[:, insert_index + 1 :] = features[:, insert_index:]
    return padded


def _load_shard_arrays(
    path: Path, *, action_feature_dim: int | None = None
) -> _ShardArrays:
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in _REQUIRED_SHARD_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"shard {path} is missing arrays: {missing}")
        if int(data["format_version"]) != SHARD_FORMAT_VERSION:
            raise ValueError(f"shard {path} has an unsupported format version")
        sample_count = int(np.asarray(data["win_targets"]).shape[0])
        if "deck_entry_offsets" in data.files:
            deck_entry_offsets = np.asarray(
                data["deck_entry_offsets"], dtype=np.int32
            )
            deck_signatures = np.asarray(
                data["deck_signatures"], dtype=np.uint16
            )
            deck_counts = np.asarray(data["deck_counts"], dtype=np.uint32)
        else:
            deck_entry_offsets = np.zeros(
                (sample_count + 1,), dtype=np.int32
            )
            deck_signatures = np.zeros(
                (0, len(DECK_SIGNATURE_FIELDS)), dtype=np.uint16
            )
            deck_counts = np.zeros((0,), dtype=np.uint32)
        arrays = _ShardArrays(
            token_offsets=np.asarray(data["token_offsets"], dtype=np.int32),
            type_ids=np.asarray(data["type_ids"], dtype=np.uint8),
            category_ids=np.asarray(data["category_ids"], dtype=np.uint16),
            token_features=np.asarray(data["token_features"], dtype=np.float32),
            global_features=np.asarray(data["global_features"], dtype=np.float32),
            win_targets=np.asarray(data["win_targets"], dtype=np.float32),
            depth_targets=np.asarray(data["depth_targets"], dtype=np.int64),
            win_mask=np.asarray(data["win_mask"], dtype=np.bool_),
            depth_mask=np.asarray(data["depth_mask"], dtype=np.bool_),
            run_indices=np.asarray(data["run_indices"], dtype=np.int32),
            action_offsets=np.asarray(data["action_offsets"], dtype=np.int32),
            action_features=np.asarray(data["action_features"], dtype=np.float32),
            action_mask=np.asarray(data["action_mask"], dtype=np.bool_),
            q_win_targets=np.asarray(data["q_win_targets"], dtype=np.float32),
            q_depth_targets=np.asarray(data["q_depth_targets"], dtype=np.float32),
            q_loss_mask=np.asarray(data["q_loss_mask"], dtype=np.bool_),
            deck_entry_offsets=deck_entry_offsets,
            deck_signatures=deck_signatures,
            deck_counts=deck_counts,
        )
    sample_count = int(arrays.win_targets.shape[0])
    if arrays.token_offsets.shape != (sample_count + 1,):
        raise ValueError(f"shard {path} has inconsistent token offsets")
    if int(arrays.token_offsets[0]) != 0 or int(arrays.token_offsets[-1]) != len(
        arrays.type_ids
    ):
        raise ValueError(f"shard {path} has inconsistent token offsets")
    if arrays.category_ids.shape != (len(arrays.type_ids), NUM_CATEGORIES):
        raise ValueError(f"shard {path} has inconsistent category ids")
    if arrays.token_features.shape != (len(arrays.type_ids), TOKEN_FEATURE_DIM):
        raise ValueError(f"shard {path} has inconsistent token features")
    if arrays.global_features.shape != (sample_count, FEATURE_DIM):
        raise ValueError(f"shard {path} has inconsistent global features")
    if arrays.action_offsets.shape != (sample_count + 1,):
        raise ValueError(f"shard {path} has inconsistent action offsets")
    action_count = int(arrays.action_offsets[-1])
    if action_feature_dim is None:
        if arrays.action_features.ndim != 2:
            raise ValueError(
                f"shard {path} has malformed action features"
            )
        action_feature_dim = int(arrays.action_features.shape[1])
    if arrays.action_features.shape != (action_count, action_feature_dim):
        raise ValueError(
            f"shard {path} has inconsistent action features for the "
            f"source dimension {action_feature_dim}"
        )
    if action_feature_dim != ACTION_FEATURE_DIM:
        arrays = replace(
            arrays,
            action_features=_pad_legacy_action_features(
                arrays.action_features, source_dim=action_feature_dim
            ),
        )
    if arrays.q_depth_targets.shape != (action_count, DEPTH_BINS):
        raise ValueError(f"shard {path} has inconsistent Q depth targets")
    for name in (
        "win_targets",
        "depth_targets",
        "win_mask",
        "depth_mask",
        "run_indices",
    ):
        if getattr(arrays, name).shape != (sample_count,):
            raise ValueError(f"shard {path} has inconsistent {name}")
    for name in (
        "action_mask",
        "q_win_targets",
        "q_loss_mask",
    ):
        if getattr(arrays, name).shape != (action_count,):
            raise ValueError(f"shard {path} has inconsistent {name}")
    if arrays.deck_entry_offsets.shape != (sample_count + 1,):
        raise ValueError(f"shard {path} has inconsistent deck entry offsets")
    deck_entry_count = int(arrays.deck_entry_offsets[-1])
    if arrays.deck_signatures.shape != (
        deck_entry_count,
        len(DECK_SIGNATURE_FIELDS),
    ):
        raise ValueError(f"shard {path} has inconsistent deck signatures")
    if arrays.deck_counts.shape != (deck_entry_count,):
        raise ValueError(f"shard {path} has inconsistent deck counts")
    return arrays


class ShardDataset:
    """Lazy sample index over one prepared-corpus split.

    Shard arrays are loaded on demand and kept in a small LRU cache. The batch
    sampler yields whole shards in a shuffled shard order, so random training
    does not thrash the cache or seek across every shard for every batch.
    """

    def __init__(
        self,
        corpus: CorpusManifest | str | Path,
        split: str = "train",
        *,
        limit_runs: int | None = None,
        limit_samples: int | None = None,
        cache_shards: int = 2,
    ) -> None:
        if split not in SPLIT_NAMES:
            raise ValueError(f"unknown split {split!r}")
        if limit_runs is not None and limit_runs <= 0:
            raise ValueError("limit_runs must be positive")
        if limit_samples is not None and limit_samples <= 0:
            raise ValueError("limit_samples must be positive")
        if cache_shards <= 0:
            raise ValueError("cache_shards must be positive")

        self.corpus = load_corpus(corpus)
        self.split = split
        self.shards = self.corpus.shards_for_split(split)
        if not self.shards:
            raise ValueError(f"corpus split {split!r} has no shards")
        self._cache: OrderedDict[int, _ShardArrays] = OrderedDict()
        self._cache_limit = cache_shards
        self._shard_by_index = {shard.index: shard for shard in self.shards}

        allowed_runs: set[int] | None = None
        if limit_runs is not None:
            allowed_ids = set(
                self.corpus.run_ids_for_split(split)[:limit_runs]
            )
            allowed_runs = {
                run.index
                for run in self.corpus.runs_for_split(split)
                if run.run_id in allowed_ids
            }

        shard_locals: list[np.ndarray] = []
        for shard in self.shards:
            if allowed_runs is None:
                local = np.arange(shard.samples, dtype=np.int64)
            else:
                arrays = self._load_shard(shard.index)
                mask = np.isin(arrays.run_indices, list(allowed_runs))
                local = np.nonzero(mask)[0].astype(np.int64, copy=False)
            shard_locals.append(local)

        if limit_samples is not None:
            remaining = limit_samples
            limited: list[np.ndarray] = []
            for local in shard_locals:
                if remaining <= 0:
                    limited.append(local[:0])
                    continue
                take = local[:remaining]
                limited.append(take)
                remaining -= len(take)
            shard_locals = limited

        self._shard_locals = shard_locals
        self._shard_starts = np.zeros((len(shard_locals) + 1,), dtype=np.int64)
        np.cumsum(
            np.asarray([len(local) for local in shard_locals], dtype=np.int64),
            out=self._shard_starts[1:],
        )
        self._length = int(self._shard_starts[-1])
        self._q_sample_count: int | None = None
        if allowed_runs is None and limit_samples is None:
            self._q_sample_count = sum(shard.q_samples for shard in self.shards)

    def __len__(self) -> int:
        return self._length

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_cache"] = OrderedDict()
        return state

    @property
    def q_sample_count(self) -> int:
        if self._q_sample_count is None:
            total = 0
            for shard, local in zip(self.shards, self._shard_locals):
                if len(local) == 0:
                    continue
                arrays = self._load_shard(shard.index)
                starts = arrays.action_offsets[:-1][local]
                ends = arrays.action_offsets[1:][local]
                cumulative = np.concatenate(
                    (
                        np.zeros((1,), dtype=np.int64),
                        np.cumsum(
                            arrays.q_loss_mask.astype(np.int64), dtype=np.int64
                        ),
                    )
                )
                total += int(
                    np.count_nonzero(cumulative[ends] - cumulative[starts] > 0)
                )
            self._q_sample_count = total
        return self._q_sample_count

    @property
    def shard_count(self) -> int:
        return len(self.shards)

    def _load_shard(self, index: int) -> _ShardArrays:
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached
        shard = self._shard_by_index.get(index)
        if shard is None:
            raise KeyError(f"shard {index} is not part of split {self.split!r}")
        arrays = _load_shard_arrays(
            self.corpus.root / shard.path,
            action_feature_dim=self.corpus.action_feature_dim,
        )
        self._cache[index] = arrays
        if len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)
        return arrays

    def _batch_for_indices(self, indices: Sequence[int]):
        import torch

        from .entity_transformer import EntityTensorBatch
        from .train_entity import TrainingBatch

        index_array = np.asarray([int(index) for index in indices], dtype=np.int64)
        if index_array.size == 0:
            raise ValueError("cannot build an empty shard batch")
        if int(index_array.min()) < 0 or int(index_array.max()) >= self._length:
            raise IndexError("shard sample index is out of range")

        shard_ids = np.searchsorted(
            self._shard_starts[1:], index_array, side="right"
        )
        shard_ids = np.minimum(shard_ids, len(self.shards) - 1)
        shard_arrays = {
            int(shard_id): self._load_shard(self.shards[int(shard_id)].index)
            for shard_id in np.unique(shard_ids)
        }

        samples = index_array.shape[0]
        local_samples = np.empty((samples,), dtype=np.int64)
        token_lengths = np.empty((samples,), dtype=np.int64)
        action_lengths = np.empty((samples,), dtype=np.int64)
        deck_lengths = np.empty((samples,), dtype=np.int64)
        for row, (index, shard_id) in enumerate(zip(index_array, shard_ids)):
            start = int(self._shard_starts[int(shard_id)])
            local_samples[row] = self._shard_locals[int(shard_id)][
                int(index) - start
            ]
            arrays = shard_arrays[int(shard_id)]
            local = int(local_samples[row])
            token_lengths[row] = (
                int(arrays.token_offsets[local + 1])
                - int(arrays.token_offsets[local])
            )
            action_lengths[row] = (
                int(arrays.action_offsets[local + 1])
                - int(arrays.action_offsets[local])
            )
            deck_lengths[row] = (
                int(arrays.deck_entry_offsets[local + 1])
                - int(arrays.deck_entry_offsets[local])
            )

        max_tokens = int(token_lengths.max()) if samples else 0
        max_actions = int(action_lengths.max()) if samples else 0
        max_deck_entries = int(deck_lengths.max()) if samples else 0
        type_ids = np.zeros((samples, max_tokens), dtype=np.int64)
        category_ids = np.zeros(
            (samples, max_tokens, NUM_CATEGORIES), dtype=np.int64
        )
        token_features = np.zeros(
            (samples, max_tokens, TOKEN_FEATURE_DIM), dtype=np.float32
        )
        positions = np.zeros((samples, max_tokens), dtype=np.int64)
        valid_mask = np.arange(max_tokens)[None, :] < token_lengths[:, None]
        global_features = np.empty((samples, FEATURE_DIM), dtype=np.float32)
        win_targets = np.empty((samples,), dtype=np.float32)
        depth_targets = np.empty((samples,), dtype=np.int64)
        win_mask = np.empty((samples,), dtype=np.bool_)
        depth_mask = np.empty((samples,), dtype=np.bool_)

        action_features = np.zeros(
            (samples, max_actions, ACTION_FEATURE_DIM), dtype=np.float32
        )
        action_mask = np.zeros((samples, max_actions), dtype=np.bool_)
        q_win_targets = np.zeros((samples, max_actions), dtype=np.float32)
        q_depth_targets = np.zeros(
            (samples, max_actions, DEPTH_BINS), dtype=np.float32
        )
        q_loss_mask = np.zeros((samples, max_actions), dtype=np.bool_)
        deck_signatures = np.zeros(
            (samples, max_deck_entries, len(DECK_SIGNATURE_FIELDS)),
            dtype=np.int64,
        )
        deck_counts = np.zeros(
            (samples, max_deck_entries), dtype=np.int64
        )
        deck_mask = np.zeros(
            (samples, max_deck_entries), dtype=np.bool_
        )

        for row, shard_id in enumerate(shard_ids):
            arrays = shard_arrays[int(shard_id)]
            local = int(local_samples[row])
            token_start = int(arrays.token_offsets[local])
            token_end = int(arrays.token_offsets[local + 1])
            length = token_end - token_start
            type_ids[row, :length] = arrays.type_ids[token_start:token_end]
            category_ids[row, :length] = arrays.category_ids[
                token_start:token_end
            ]
            token_features[row, :length] = arrays.token_features[
                token_start:token_end
            ]
            positions[row, :length] = np.arange(1, length + 1)
            global_features[row] = arrays.global_features[local]
            win_targets[row] = arrays.win_targets[local]
            depth_targets[row] = arrays.depth_targets[local]
            win_mask[row] = arrays.win_mask[local]
            depth_mask[row] = arrays.depth_mask[local]

            action_start = int(arrays.action_offsets[local])
            action_end = int(arrays.action_offsets[local + 1])
            count = action_end - action_start
            if count:
                action_features[row, :count] = arrays.action_features[
                    action_start:action_end
                ]
                action_mask[row, :count] = arrays.action_mask[
                    action_start:action_end
                ]
                q_win_targets[row, :count] = arrays.q_win_targets[
                    action_start:action_end
                ]
                q_depth_targets[row, :count] = arrays.q_depth_targets[
                    action_start:action_end
                ]
                q_loss_mask[row, :count] = arrays.q_loss_mask[
                    action_start:action_end
                ]

            deck_start = int(arrays.deck_entry_offsets[local])
            deck_end = int(arrays.deck_entry_offsets[local + 1])
            deck_count = deck_end - deck_start
            if deck_count:
                deck_signatures[row, :deck_count] = arrays.deck_signatures[
                    deck_start:deck_end
                ]
                deck_counts[row, :deck_count] = arrays.deck_counts[
                    deck_start:deck_end
                ]
                deck_mask[row, :deck_count] = True

        entity = EntityTensorBatch(
            type_ids=torch.from_numpy(type_ids),
            category_ids=torch.from_numpy(category_ids),
            features=torch.from_numpy(token_features),
            positions=torch.from_numpy(positions),
            valid_mask=torch.from_numpy(valid_mask),
            global_features=torch.from_numpy(global_features),
            token_counts=torch.from_numpy(token_lengths),
            deck_signatures=torch.from_numpy(deck_signatures),
            deck_counts=torch.from_numpy(deck_counts),
            deck_mask=torch.from_numpy(deck_mask),
        )
        return TrainingBatch(
            entity=entity,
            win_targets=torch.from_numpy(win_targets),
            depth_targets=torch.from_numpy(depth_targets),
            action_features=torch.from_numpy(action_features),
            action_mask=torch.from_numpy(action_mask),
            q_win_targets=torch.from_numpy(q_win_targets),
            q_depth_targets=torch.from_numpy(q_depth_targets),
            q_loss_mask=torch.from_numpy(q_loss_mask),
            win_mask=torch.from_numpy(win_mask),
            depth_mask=torch.from_numpy(depth_mask),
        )

    def make_training_batch(self, indices: Sequence[int]):
        return self._batch_for_indices(indices)


class ShardBatchSampler:
    """Yield shuffled batches grouped by shard for a :class:`ShardDataset`."""

    def __init__(
        self,
        dataset: ShardDataset,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed

    def __len__(self) -> int:
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed)
        shard_order = list(range(len(self.dataset._shard_locals)))
        if self.shuffle:
            rng.shuffle(shard_order)
        ordered: list[int] = []
        for shard_id in shard_order:
            start = int(self.dataset._shard_starts[shard_id])
            count = len(self.dataset._shard_locals[shard_id])
            positions = list(range(count))
            if self.shuffle:
                rng.shuffle(positions)
            ordered.extend(start + position for position in positions)
        for offset in range(0, len(ordered), self.batch_size):
            yield ordered[offset : offset + self.batch_size]


def resolve_corpus_path(
    patterns: Sequence[str | Path],
) -> Path | None:
    """Return a corpus directory when ``patterns`` names one, else ``None``."""

    if len(patterns) != 1:
        return None
    path = Path(patterns[0])
    if path.is_dir():
        manifest = path / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"{path} is a directory but has no corpus manifest; "
                "build one with `python -m jimbo_rl.prepare_corpus`"
            )
        return path
    if path.is_file() and path.name == "manifest.json":
        corpus = load_corpus(path)
        return corpus.root
    return None


__all__ = [
    "CORPUS_FORMAT_VERSION",
    "CorpusManifest",
    "CorpusRun",
    "CorpusShard",
    "SHARD_FORMAT_VERSION",
    "ShardBatchSampler",
    "ShardDataset",
    "load_corpus",
    "prepare_corpus",
    "resolve_corpus_path",
]
