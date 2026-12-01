"""Load runs from transition JSONL, attach labels, and split by ``run_id``.

Supervision is run-level: every step in a run receives the same terminal
outcome labels. That is why splitting is by ``run_id`` and never by record; a
record-level split would leak a run's outcome into validation.

Labeling rules
--------------
* ``win``: for v5 records, 1/0 from ``won_game`` when present. ``won_game`` is
  game-relative: a loss at ante 9 still counts as a win because the ante-8 win
  already happened, while a v5 record with ``won_game is None`` (including
  ``ante_cap < 8``) has a masked win label. Version 3/4 records have no
  ``won_game`` and fall back to the old cap-relative ``win`` flag.
* ``depth``: terminal ``final_ante`` clamped into ``[DEPTH_MIN_ANTE,
  DEPTH_MAX_ANTE]`` (1..38). ``depth_label_exact`` says whether the raw value
  was already inside that range, so every real ante 1..38 is exact. The model
  uses the clamped label. A non-step-cap terminal that masks only its win label
  keeps this depth label.
* ``step_cap`` terminal runs are excluded by default. ``include_step_cap=True``
  keeps their observations with masked labels.
* Runs without a terminal record are excluded by default.
  ``include_incomplete=True`` keeps them with masked labels.

Nothing here imports NumPy or PyTorch.
"""

from __future__ import annotations

import glob
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .policy import PolicyTarget, QTarget, build_policy_target, build_q_target
from .schema import (
    DEPTH_MAX_ANTE,
    DEPTH_MIN_ANTE,
    END_REASON_LOSE,
    END_REASON_STEP_CAP,
    END_REASON_WIN,
    TRANSITION_SCHEMA_VERSION,
    Observation,
    SchemaError,
    TransitionRecord,
    load_jsonl,
)


def clamp_depth(final_ante: int) -> int:
    """Clamp a terminal ante into the V_depth label range."""

    return max(DEPTH_MIN_ANTE, min(DEPTH_MAX_ANTE, int(final_ante)))


@dataclass(frozen=True)
class SkippedRun:
    run_id: str
    record_count: int
    reason: str


@dataclass(frozen=True)
class RunGroup:
    """All records for one run plus its supervised labels."""

    run_id: str
    seed: int
    records: tuple[TransitionRecord, ...]
    terminal: TransitionRecord | None
    win_label: int | None
    depth_label: int | None
    depth_label_raw: int | None
    depth_label_exact: bool
    end_reason: str | None
    labeled: bool
    exclusion_reason: str | None

    @property
    def win_mask(self) -> bool:
        return self.win_label is not None

    @property
    def depth_mask(self) -> bool:
        return self.depth_label is not None


@dataclass(frozen=True)
class DatasetBuild:
    runs: tuple[RunGroup, ...]
    skipped: tuple[SkippedRun, ...]

    @property
    def labeled_runs(self) -> tuple[RunGroup, ...]:
        return tuple(run for run in self.runs if run.labeled)


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[RunGroup, ...]
    val: tuple[RunGroup, ...]
    test: tuple[RunGroup, ...]

    def all_runs(self) -> tuple[RunGroup, ...]:
        return self.train + self.val + self.test


@dataclass(frozen=True)
class Sample:
    """One observation-to-run-outcome training sample."""

    run_id: str
    seed: int
    step: int
    stage: str
    observation: Observation
    exploratory: bool
    win_label: int | None
    depth_label: int | None
    depth_label_raw: int | None
    depth_label_exact: bool
    end_reason: str | None
    is_next_observation: bool = False
    policy: PolicyTarget | None = None
    q: QTarget | None = None

    @property
    def win_mask(self) -> bool:
        return self.win_label is not None

    @property
    def depth_mask(self) -> bool:
        return self.depth_label is not None

    @property
    def labeled(self) -> bool:
        return self.win_mask and self.depth_mask


def _terminal_reason(terminal: TransitionRecord | None) -> str | None:
    if terminal is None:
        return None
    return terminal.end_reason


def _run_labels(
    terminal: TransitionRecord | None,
) -> tuple[int | None, int | None, int | None, bool, str | None]:
    """Return ``(win, depth, depth_raw, depth_exact, exclusion_reason)``."""

    if terminal is None:
        return None, None, None, False, "incomplete"

    reason = terminal.end_reason
    if reason == END_REASON_STEP_CAP:
        win_label: int | None = None
    elif terminal.won_game is not None:
        # v5 game-relative label: independent of the configured ante cap.
        win_label = 1 if terminal.won_game else 0
    elif terminal.schema_version >= TRANSITION_SCHEMA_VERSION:
        # v5 masks the win target when the cap is below the real win ante.
        win_label = None
    else:
        # v3/v4 records have no `won_game`; keep the old cap-relative behavior.
        win_label = None if terminal.win is None else int(terminal.win)

    raw = terminal.final_ante
    if raw is None:
        depth_label = None
        depth_exact = False
    else:
        depth_label = clamp_depth(raw)
        depth_exact = depth_label == raw

    if reason == END_REASON_STEP_CAP:
        exclusion_reason = "step_cap"
    elif reason in (END_REASON_WIN, END_REASON_LOSE) and depth_label is not None:
        exclusion_reason = None if win_label is not None else "masked_win"
    else:
        exclusion_reason = "unknown_terminal"
    return win_label, depth_label, raw, depth_exact, exclusion_reason


def build_runs(
    records: Sequence[TransitionRecord],
    *,
    include_step_cap: bool = False,
    include_incomplete: bool = False,
) -> DatasetBuild:
    """Group records by run, verify terminals, and attach labels."""

    grouped: dict[str, list[tuple[int, TransitionRecord]]] = {}
    seen_order: list[str] = []
    for index, record in enumerate(records):
        if record.run_id not in grouped:
            grouped[record.run_id] = []
            seen_order.append(record.run_id)
        grouped[record.run_id].append((index, record))

    runs: list[RunGroup] = []
    skipped: list[SkippedRun] = []

    for run_id in seen_order:
        indexed = grouped[run_id]
        ordered = sorted(indexed, key=lambda pair: (pair[1].step, pair[0]))
        steps = [record.step for _, record in ordered]
        if len(steps) != len(set(steps)):
            raise SchemaError(f"run {run_id!r}: duplicate step numbers")

        seeds = {record.seed for _, record in ordered}
        if len(seeds) != 1:
            raise SchemaError(f"run {run_id!r}: records disagree on seed")
        seed = next(iter(seeds))

        terminal_records = [(index, record) for index, record in ordered if record.done]
        if len(terminal_records) > 1:
            raise SchemaError(f"run {run_id!r}: more than one terminal record")
        terminal = terminal_records[0][1] if terminal_records else None
        if terminal is not None and terminal is not ordered[-1][1]:
            raise SchemaError(f"run {run_id!r}: records exist after the terminal record")

        win_label, depth_label, depth_raw, depth_exact, exclusion = _run_labels(terminal)

        if terminal is None:
            if not include_incomplete:
                skipped.append(SkippedRun(run_id, len(ordered), "incomplete"))
                continue
        elif terminal.end_reason == END_REASON_STEP_CAP:
            if not include_step_cap:
                skipped.append(SkippedRun(run_id, len(ordered), "step_cap"))
                continue
        elif (
            terminal.end_reason in (END_REASON_WIN, END_REASON_LOSE)
            and depth_label is not None
        ):
            # A v5 run below the real win ante (cap < 8) keeps its depth label
            # and only masks the win target; do not drop its observations.
            pass
        elif win_label is None or depth_label is None:
            if not include_incomplete:
                skipped.append(SkippedRun(run_id, len(ordered), "unlabeled_terminal"))
                continue

        labeled = win_label is not None and depth_label is not None
        runs.append(
            RunGroup(
                run_id=run_id,
                seed=seed,
                records=tuple(record for _, record in ordered),
                terminal=terminal,
                win_label=win_label,
                depth_label=depth_label,
                depth_label_raw=depth_raw,
                depth_label_exact=depth_exact,
                end_reason=_terminal_reason(terminal),
                labeled=labeled,
                exclusion_reason=None if labeled else exclusion,
            )
        )

    return DatasetBuild(runs=tuple(runs), skipped=tuple(skipped))


# --- path handling ----------------------------------------------------------


def expand_paths(patterns: Iterable[str | Path]) -> list[Path]:
    """Expand file paths and glob patterns into a stable ordered list."""

    paths: list[Path] = []
    seen: set[Path] = set()
    for raw in patterns:
        text = str(raw)
        if any(character in text for character in "*?["):
            matches = sorted(Path(match) for match in glob.glob(text, recursive=True))
            if not matches:
                raise FileNotFoundError(f"no files match pattern {text!r}")
        else:
            path = Path(text)
            if not path.is_file():
                raise FileNotFoundError(f"no such transition file: {text}")
            matches = [path]
        for path in matches:
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                paths.append(path)
    return paths


def load_runs(
    patterns: Iterable[str | Path],
    *,
    include_step_cap: bool = False,
    include_incomplete: bool = False,
) -> DatasetBuild:
    """Load one or more JSONL files and build run-level labels."""

    records: list[TransitionRecord] = []
    for path in expand_paths(patterns):
        records.extend(load_jsonl(path))
    return build_runs(
        records,
        include_step_cap=include_step_cap,
        include_incomplete=include_incomplete,
    )


# --- splitting --------------------------------------------------------------


def split_run_groups(
    runs: Sequence[RunGroup],
    *,
    seed: int = 0,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> DatasetSplit:
    """Deterministically split runs (not records) into train/val/test."""

    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    if not 0.0 <= test_fraction < 1.0:
        raise ValueError("test_fraction must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1")

    ordered = sorted(runs, key=lambda run: run.run_id)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    count = len(ordered)

    if count == 0:
        return DatasetSplit((), (), ())

    n_test = int(count * test_fraction + 0.5)
    n_val = int(count * val_fraction + 0.5)
    if count >= 3:
        if test_fraction > 0.0:
            n_test = max(1, n_test)
        if val_fraction > 0.0:
            n_val = max(1, n_val)
    n_test = min(n_test, count - 1)
    n_val = min(n_val, count - 1 - n_test)

    test = tuple(ordered[:n_test])
    val = tuple(ordered[n_test : n_test + n_val])
    train = tuple(ordered[n_test + n_val :])
    return DatasetSplit(train=train, val=val, test=test)


# --- sample iteration -------------------------------------------------------


def iter_samples(
    runs: Sequence[RunGroup],
    *,
    include_exploratory: bool = True,
    include_next_observation: bool = False,
    include_policy: bool = True,
    policy_temperature: float = 0.7,
    policy_win_weight: float = 2.0,
    policy_min_signal: float = 1.0,
    policy_min_trials: int = 2,
) -> Iterator[Sample]:
    """Yield training samples with run-level labels.

    ``next_observation`` is only expanded into a second sample when the caller
    explicitly asks for it. The default is one sample per transition, using the
    pre-action observation the chosen action was conditioned on.

    ``policy`` is attached to the pre-action sample from evaluated search
    stats, or from a one-hot behavior-cloning target when the sample is not
    exploratory and the record logged a chosen action. Blind records without
    search stats prefer a logged Micro intent, then a chosen blind
    ``UseConsumable`` action. The post-action ``next_observation`` sample is a
    different state and never inherits the pre-action record's policy target.

    ``q`` is attached only when the same record carries ``search.stats``; the
    Q-path is independent of the policy target, so behavior-only records never
    get Q targets even when policy cloning is enabled.
    """

    for run in runs:
        for record in run.records:
            if record.exploratory and not include_exploratory:
                continue
            policy = None
            if include_policy:
                policy = build_policy_target(
                    record,
                    temperature=policy_temperature,
                    win_weight=policy_win_weight,
                    min_signal=policy_min_signal,
                    min_trials=policy_min_trials,
                )
            q = build_q_target(record)
            yield Sample(
                run_id=run.run_id,
                seed=run.seed,
                step=record.step,
                stage=record.observation.stage,
                observation=record.observation,
                exploratory=record.exploratory,
                win_label=run.win_label,
                depth_label=run.depth_label,
                depth_label_raw=run.depth_label_raw,
                depth_label_exact=run.depth_label_exact,
                end_reason=run.end_reason,
                is_next_observation=False,
                policy=policy,
                q=q,
            )
            if include_next_observation and record.next_observation is not None:
                yield Sample(
                    run_id=run.run_id,
                    seed=run.seed,
                    step=record.step,
                    stage=record.next_observation.stage,
                    observation=record.next_observation,
                    exploratory=record.exploratory,
                    win_label=run.win_label,
                    depth_label=run.depth_label,
                    depth_label_raw=run.depth_label_raw,
                    depth_label_exact=run.depth_label_exact,
                    end_reason=run.end_reason,
                    is_next_observation=True,
                    policy=None,
                    q=None,
                )


def sample_weight(
    sample: Sample,
    *,
    exploratory_weight: float = 1.0,
    positive_class_weight: float = 1.0,
) -> float:
    """Sampling weight for a single sample.

    ``exploratory_weight`` down/up-weights off-policy records. The positive
    class factor is applied to the BCE ``pos_weight`` in the trainer, not to
    the sampler, to avoid double-counting wins.
    """

    if positive_class_weight <= 0.0 or exploratory_weight <= 0.0:
        raise ValueError("sample weights must be positive")
    weight = exploratory_weight if sample.exploratory else 1.0
    if sample.win_label == 1:
        weight *= positive_class_weight
    return weight


def dataset_summary(runs: Sequence[RunGroup]) -> dict[str, object]:
    """Counts for logging and tests."""

    return {
        "runs": len(runs),
        "records": sum(len(run.records) for run in runs),
        "labeled_runs": sum(1 for run in runs if run.labeled),
        "wins": sum(1 for run in runs if run.win_label == 1),
        "losses": sum(1 for run in runs if run.win_label == 0),
        "masked_runs": sum(1 for run in runs if not run.labeled),
        "exploratory_records": sum(
            1 for run in runs for record in run.records if record.exploratory
        ),
    }


__all__ = [
    "DatasetBuild",
    "DatasetSplit",
    "PolicyTarget",
    "QTarget",
    "RunGroup",
    "Sample",
    "SkippedRun",
    "build_runs",
    "clamp_depth",
    "dataset_summary",
    "expand_paths",
    "iter_samples",
    "load_runs",
    "sample_weight",
    "split_run_groups",
]
