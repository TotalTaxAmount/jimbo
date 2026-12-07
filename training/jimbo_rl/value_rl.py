"""Value-based online RL pilot for the entity transformer.

This is the value-head counterpart to :mod:`jimbo_rl.online_rl`. It collects
episodes with one-step **value lookahead** (the same selector used by
``closed_loop --policy value``), then fits the value win/depth heads to the
episode's Monte-Carlo outcome.

Why value-based
---------------
The Q-only pilot had no positive terminal rewards, so ``q_win`` collapsed. The
value depth head still receives a target from every episode (the final ante),
and the value win head is a lower-variance interface than a per-action Q head.
The policy is the existing value lookahead: probe every legal action, score the
resulting state with ``V_win``/``V_depth``, and choose the highest win
probability within ``--risk-epsilon``, trading a little win probability for
expected ante.

Quick stability fixes included here
-----------------------------------
* ``--train-scope heads`` (default) freezes the transformer and trains only the
  two value heads, preserving the offline representation.
* Monte-Carlo targets are attached to every visited macro state, not just the
  terminal transition.
* The depth head is trained online with the terminal-ante distribution; every
  episode contributes a dense target.
* Evaluation uses the same value-lookahead selector as serving, not a
  q_win-only proxy.
* ``best.pt`` is selected lexicographically by wins then mean final ante on
  held-out seeds.

The replay buffer stores tokenized observations only; raw JSONL transitions are
not written. The replay buffer is not persisted across resumes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .corpus import ShardDataset
from .closed_loop import (
    DEFAULT_DECK,
    DEFAULT_ENV_BIN,
    DEFAULT_STAKE,
    ClosedLoopError,
    EpisodeFailure,
    _legal_actions,
    _legal_positions,
    _make_value_selector,
    _resolve_input_path,
    aggregate_episodes,
    percentile,
    run_episode,
)
from .entities import (
    EntityTokens,
    EntityVocab,
    collate_entity_tokens,
    tokenize_observation,
)
from .entity_transformer import (
    EntityTransformer,
    EntityTransformerConfig,
    entity_batch_to_tensors,
    load_checkpoint,
    save_checkpoint,
)
from .schema import DEPTH_BINS, DEPTH_INDEX_OFFSET
from .train_entity import TrainingBatch, resolve_device, set_seed

DEFAULT_CONFIG = Path("datasets/m3/bench.yaml")
DEFAULT_OUTPUT_DIR = Path("datasets/runs/value_rl")
DEFAULT_REPLAY_CAPACITY = 20_000
DEFAULT_RISK_EPSILON = 0.05


class ValueRLError(RuntimeError):
    """A configuration or checkpoint error detected before training."""


@dataclass(frozen=True)
class ValueSample:
    """One state and its episode-level Monte-Carlo value targets."""

    observation: EntityTokens
    win_target: float
    win_mask: bool
    depth_target: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.win_target) or not 0.0 <= self.win_target <= 1.0:
            raise ValueError(f"invalid win target {self.win_target!r}")
        if not isinstance(self.win_mask, bool):
            raise ValueError("win_mask must be a bool")
        if (
            isinstance(self.depth_target, bool)
            or not isinstance(self.depth_target, int)
            or not 0 <= self.depth_target < DEPTH_BINS
        ):
            raise ValueError(f"invalid depth target {self.depth_target!r}")


class ValueReplay:
    """Fixed-capacity FIFO replay of value samples."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise ValueError("replay capacity must be an integer")
        if capacity <= 0:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self._items: deque[ValueSample] = deque(maxlen=capacity)

    def add_many(self, samples: Sequence[ValueSample]) -> None:
        self._items.extend(samples)

    def sample(
        self,
        batch_size: int,
        *,
        rng: random.Random | None = None,
    ) -> list[ValueSample]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        if not self._items:
            raise ValueError("cannot sample from an empty replay buffer")
        source = rng if rng is not None else random
        return source.choices(list(self._items), k=batch_size)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)


class OfflineValueReplay:
    """Shard-backed value replay with optional win/high-ante curriculum.

    Each batch comes from one shard, so the lazy shard cache stays useful.
    Curriculum mode weights shards by how many winning and deep-ante runs they
    contain; no new data collection is required.
    """

    def __init__(
        self,
        corpus_path: Path,
        *,
        batch_size: int,
        curriculum: bool = True,
        win_weight: float = 4.0,
        depth_weight: float = 1.0,
        seed: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("offline batch size must be positive")
        if win_weight < 0.0 or depth_weight < 0.0:
            raise ValueError("curriculum weights must be non-negative")
        self.dataset = ShardDataset(corpus_path, "train")
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.positions = {
            shard.index: index
            for index, shard in enumerate(self.dataset.shards)
        }
        runs_by_shard: dict[int, list[Any]] = {}
        for run in self.dataset.corpus.runs_for_split("train"):
            runs_by_shard.setdefault(run.shard, []).append(run)
        self.shard_weights: list[float] = []
        for shard in self.dataset.shards:
            runs = runs_by_shard.get(shard.index, [])
            wins = sum(1 for run in runs if run.win_label == 1)
            deep = sum(
                1
                for run in runs
                if run.depth_label is not None and run.depth_label >= 4
            )
            weight = 1.0
            if curriculum:
                weight += win_weight * wins + depth_weight * deep
            self.shard_weights.append(weight)

    def sample(self) -> TrainingBatch:
        """Sample one value-only batch from a weighted shard."""

        shard = self.rng.choices(
            self.dataset.shards,
            weights=self.shard_weights,
            k=1,
        )[0]
        position = self.positions[shard.index]
        start = int(self.dataset._shard_starts[position])
        count = len(self.dataset._shard_locals[position])
        if count <= 0:
            raise ValueError(f"offline shard {shard.index} has no samples")
        indices = [
            start + self.rng.randrange(count)
            for _ in range(self.batch_size)
        ]
        return self.dataset.make_training_batch(indices)


@dataclass(frozen=True)
class EpisodeCollection:
    """One value-lookahead episode and the states visited."""

    result: Mapping[str, Any]
    states: tuple[EntityTokens, ...]


def _depth_index(final_ante: int) -> int:
    """Map a terminal ante to the 38-bin class index, clamping at the ends."""

    if isinstance(final_ante, bool) or not isinstance(final_ante, int):
        raise ValueError(f"final_ante must be an integer, got {final_ante!r}")
    clamped = min(max(final_ante, 1), DEPTH_BINS + DEPTH_INDEX_OFFSET - 1)
    return clamped - DEPTH_INDEX_OFFSET


def value_samples_for_episode(
    states: Sequence[EntityTokens],
    result: Mapping[str, Any],
) -> tuple[ValueSample, ...]:
    """Attach one Monte-Carlo outcome to every macro state in the episode."""

    win = result.get("win")
    final_ante = result.get("final_ante")
    end_reason = result.get("end_reason")
    if not isinstance(win, bool):
        raise ValueError("episode result has no boolean win")
    if isinstance(final_ante, bool) or not isinstance(final_ante, int):
        raise ValueError("episode result has no integer final_ante")
    if not isinstance(end_reason, str):
        raise ValueError("episode result has no end_reason")

    # A harness step cap has no game outcome; keep its depth target but mask
    # the win target.
    win_mask = end_reason != "step_cap"
    win_target = 1.0 if win else 0.0
    depth_target = _depth_index(final_ante)
    return tuple(
        ValueSample(
            observation=tokens,
            win_target=win_target,
            win_mask=win_mask,
            depth_target=depth_target,
        )
        for tokens in states
    )


def _episode_from_result(
    result: Mapping[str, Any],
    *,
    seed: int | None,
    states: Sequence[EntityTokens],
) -> Mapping[str, Any]:
    return {
        "seed": seed,
        "win": bool(result["win"]),
        "final_ante": int(result["final_ante"]),
        "end_reason": str(result.get("end_reason", "unknown")),
        "steps": int(result.get("steps", 0)),
        "states": len(states),
    }


def collect_value_episode(
    *,
    model: EntityTransformer,
    vocab: EntityVocab,
    device: torch.device,
    env_bin: Path,
    config: Path,
    seed: int | None,
    ante_cap: int,
    max_steps: int | None,
    deck: str,
    stake: str,
    risk_epsilon: float,
    explore_epsilon: float,
    rng: random.Random,
    episode_timeout: float | None = None,
    fixture: Path | None = None,
) -> EpisodeCollection:
    """Run one value-lookahead episode and capture every visited macro state.

    A fixture starts from a saved deep state and ignores ``seed``/setup; a
    normal episode starts from ``seed`` at ante 1.
    """

    selector = _make_value_selector(
        model,
        device,
        risk_epsilon=risk_epsilon,
        vocab=vocab,
    )
    states: list[EntityTokens] = []

    def choose(decision: Mapping[str, Any], probe) -> int:
        observation = decision.get("observation")
        if not isinstance(observation, Mapping):
            raise EpisodeFailure("decision observation is not an object")
        states.append(tokenize_observation(observation, vocab))
        legal = _legal_actions(decision)
        positions = _legal_positions(decision, len(legal))
        if explore_epsilon > 0.0 and rng.random() < explore_epsilon:
            return rng.choice(positions)
        return selector(decision, probe)

    model.eval()
    result = run_episode(
        env_bin=env_bin,
        config=config,
        seed=seed,
        ante_cap=ante_cap,
        max_steps=max_steps,
        fixture=fixture,
        deck=deck,
        stake=stake,
        select_action=choose,
        supports_probes=True,
        episode_timeout=episode_timeout,
    )
    return EpisodeCollection(result=result, states=tuple(states))


EpisodeCollector = Callable[..., EpisodeCollection]


def collect_value_batch(
    *,
    model: EntityTransformer,
    vocab: EntityVocab,
    device: torch.device,
    env_bin: Path,
    config: Path,
    start_episode: int,
    count: int,
    seed_base: int,
    ante_cap: int,
    max_steps: int | None,
    deck: str,
    stake: str,
    risk_epsilon: float,
    explore_epsilon: float,
    workers: int,
    episode_timeout: float | None = None,
    fixtures: Sequence[Path] | None = None,
    fixture_ratio: float = 0.0,
    collector: EpisodeCollector = collect_value_episode,
) -> list[tuple[int, int, EpisodeCollection | None, Exception | None]]:
    """Collect ``count`` independent episodes, optionally in parallel.

    Each episode gets its own environment process, seed, and exploration RNG.
    The model is shared in eval mode; collection must not overlap training.
    Results are returned in episode-index order so logging and metrics remain
    deterministic.
    """

    if count < 1:
        raise ValueError("episode batch count must be positive")
    if workers < 1:
        raise ValueError("episode workers must be positive")
    if not 0.0 <= fixture_ratio <= 1.0:
        raise ValueError("fixture ratio must be in [0, 1]")
    fixture_list = tuple(fixtures) if fixtures else ()

    def collect_one(
        index: int,
    ) -> tuple[int, int, EpisodeCollection | None, Exception | None]:
        seed: int | None = seed_base + index
        rng = random.Random(seed)
        fixture: Path | None = None
        if fixture_list and fixture_ratio > 0.0 and rng.random() < fixture_ratio:
            fixture = rng.choice(fixture_list)
            seed = None
        try:
            collection = collector(
                model=model,
                vocab=vocab,
                device=device,
                env_bin=env_bin,
                config=config,
                seed=seed,
                ante_cap=ante_cap,
                max_steps=max_steps,
                deck=deck,
                stake=stake,
                risk_epsilon=risk_epsilon,
                explore_epsilon=explore_epsilon,
                rng=rng,
                episode_timeout=episode_timeout,
                fixture=fixture,
            )
            recorded_seed = int(
                collection.result.get(
                    "seed",
                    seed if seed is not None else index,
                )
            )
            return index, recorded_seed, collection, None
        except Exception as error:  # noqa: BLE001 - per-episode failure
            return index, seed if seed is not None else index, None, error

    indices = list(range(start_episode, start_episode + count))
    if workers == 1 or count == 1:
        return [collect_one(index) for index in indices]

    with ThreadPoolExecutor(max_workers=min(workers, count)) as pool:
        futures = [pool.submit(collect_one, index) for index in indices]
        return [future.result() for future in futures]


def set_train_scope(model: EntityTransformer, scope: str) -> None:
    """Freeze everything except the value heads, or unfreeze all parameters."""

    if scope not in ("heads", "all"):
        raise ValueError("train scope must be 'heads' or 'all'")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if scope == "all":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        return
    for head in (model.value_win_head, model.value_depth_head):
        for parameter in head.parameters():
            parameter.requires_grad_(True)


def _value_head_parameters(model: EntityTransformer) -> list[torch.nn.Parameter]:
    return [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]


class ValueLearner:
    """Value-head trainer with masked win BCE and terminal-ante CE."""

    def __init__(
        self,
        model: EntityTransformer,
        optimizer: torch.optim.Optimizer,
        *,
        device: torch.device,
        depth_loss_weight: float,
        positive_class_weight: float,
        gradient_clip: float,
        train_scope: str,
    ) -> None:
        if depth_loss_weight < 0.0:
            raise ValueError("depth_loss_weight must be non-negative")
        if positive_class_weight <= 0.0 or not math.isfinite(positive_class_weight):
            raise ValueError("positive_class_weight must be positive and finite")
        if gradient_clip < 0.0 or not math.isfinite(gradient_clip):
            raise ValueError("gradient_clip must be non-negative and finite")
        set_train_scope(model, train_scope)
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.depth_loss_weight = depth_loss_weight
        self.positive_class_weight = positive_class_weight
        self.gradient_clip = gradient_clip
        self.train_scope = train_scope

    def _prepare_mode(self) -> None:
        if self.train_scope == "all":
            self.model.train()
        else:
            # Keep dropout and any frozen normalization behavior in eval mode;
            # the two value heads have no dropout of their own.
            self.model.eval()

    def _value_loss(
        self,
        output: Any,
        win_targets: Tensor,
        win_mask: Tensor,
        depth_targets: Tensor,
        depth_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bce = F.binary_cross_entropy_with_logits(
            output.win_logits,
            win_targets,
            reduction="none",
            pos_weight=torch.tensor(
                [self.positive_class_weight],
                dtype=torch.float32,
                device=self.device,
            ),
        )
        win_loss = (bce * win_mask.to(bce.dtype)).sum() / win_mask.sum().clamp(
            min=1
        )
        ce = F.cross_entropy(
            output.depth_logits,
            depth_targets,
            reduction="none",
        )
        depth_loss = (ce * depth_mask.to(ce.dtype)).sum() / depth_mask.sum().clamp(
            min=1
        )
        loss = win_loss + self.depth_loss_weight * depth_loss
        return loss, win_loss, depth_loss, win_mask.sum()

    def _backward_and_step(self, loss: Tensor) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(
                _value_head_parameters(self.model), self.gradient_clip
            )
        self.optimizer.step()

    def train_step(self, samples: Sequence[ValueSample]) -> dict[str, float]:
        if not samples:
            raise ValueError("cannot train on an empty value batch")
        self._prepare_mode()

        tokens = collate_entity_tokens(
            [sample.observation for sample in samples]
        )
        tensors = entity_batch_to_tensors(tokens, device=self.device)
        output = self.model(**tensors)

        win_targets = torch.tensor(
            [sample.win_target for sample in samples],
            dtype=torch.float32,
            device=self.device,
        )
        win_mask = torch.tensor(
            [sample.win_mask for sample in samples],
            dtype=torch.bool,
            device=self.device,
        )
        depth_targets = torch.tensor(
            [sample.depth_target for sample in samples],
            dtype=torch.long,
            device=self.device,
        )
        depth_mask = torch.ones_like(depth_targets, dtype=torch.bool)

        loss, win_loss, depth_loss, win_count = self._value_loss(
            output,
            win_targets,
            win_mask,
            depth_targets,
            depth_mask,
        )
        self._backward_and_step(loss)
        return {
            "loss": float(loss.detach()),
            "win_loss": float(win_loss.detach()),
            "depth_loss": float(depth_loss.detach()),
            "win_count": float(win_count.detach()),
            "batch": float(len(samples)),
        }

    def train_offline_batch(self, batch: TrainingBatch) -> dict[str, float]:
        """Train one pre-tokenized value batch from the offline corpus."""

        if len(batch) == 0:
            raise ValueError("cannot train on an empty offline batch")
        self._prepare_mode()
        tensors = entity_batch_to_tensors(batch.entity, device=self.device)
        output = self.model(**tensors)
        win_targets = batch.win_targets.to(self.device, dtype=torch.float32)
        win_mask = batch.win_mask.to(self.device, dtype=torch.bool)
        depth_targets = batch.depth_targets.to(self.device, dtype=torch.long)
        depth_mask = batch.depth_mask.to(self.device, dtype=torch.bool)
        loss, win_loss, depth_loss, win_count = self._value_loss(
            output,
            win_targets,
            win_mask,
            depth_targets,
            depth_mask,
        )
        self._backward_and_step(loss)
        return {
            "loss": float(loss.detach()),
            "win_loss": float(win_loss.detach()),
            "depth_loss": float(depth_loss.detach()),
            "win_count": float(win_count.detach()),
            "batch": float(len(batch)),
        }


def improves_on_best(
    candidate: Mapping[str, Any] | None,
    best: Mapping[str, Any] | None,
) -> bool:
    """Lexicographic ``(wins, mean_final_ante)`` improvement; ties keep best."""

    if not isinstance(candidate, Mapping) or not candidate.get("valid"):
        return False
    wins = candidate.get("wins")
    mean_ante = candidate.get("mean_final_ante")
    if (
        isinstance(wins, bool)
        or not isinstance(wins, int)
        or mean_ante is None
        or isinstance(mean_ante, bool)
        or not isinstance(mean_ante, (int, float))
        or not math.isfinite(float(mean_ante))
    ):
        return False
    key = (wins, float(mean_ante))
    if best is None:
        return True
    best_wins = best.get("wins")
    best_mean = best.get("mean_final_ante")
    if (
        isinstance(best_wins, bool)
        or not isinstance(best_wins, int)
        or best_mean is None
        or isinstance(best_mean, bool)
        or not isinstance(best_mean, (int, float))
        or not math.isfinite(float(best_mean))
    ):
        return True
    return key > (best_wins, float(best_mean))


def evaluate_value_policy(
    *,
    model: EntityTransformer,
    vocab: EntityVocab,
    device: torch.device,
    env_bin: Path,
    config: Path,
    seeds: Sequence[int],
    ante_cap: int,
    max_steps: int | None,
    deck: str,
    stake: str,
    risk_epsilon: float,
    completed_episodes: int,
    trigger: str,
    workers: int = 1,
    log_every: int = 0,
    episode_timeout: float | None = None,
) -> dict[str, Any]:
    """Run greedy value-lookahead evaluation and aggregate terminal metrics."""

    if workers < 1:
        raise ValueError("evaluation workers must be positive")
    if log_every < 0:
        raise ValueError("evaluation log interval must be non-negative")
    selector = _make_value_selector(
        model,
        device,
        risk_epsilon=risk_epsilon,
        vocab=vocab,
    )
    was_training = model.training
    model.eval()
    episodes: list[Mapping[str, Any]] = []
    failures: list[dict[str, Any]] = []

    def evaluate_seed(
        seed: int,
    ) -> tuple[int, Mapping[str, Any] | None, str | None]:
        try:
            result = run_episode(
                env_bin=env_bin,
                config=config,
                seed=seed,
                ante_cap=ante_cap,
                max_steps=max_steps,
                fixture=None,
                deck=deck,
                stake=stake,
                select_action=selector,
                supports_probes=True,
                episode_timeout=episode_timeout,
            )
        except (EpisodeFailure, ClosedLoopError) as error:
            return seed, None, str(error)[:500]
        return (
            seed,
            {
                "seed": seed,
                "win": bool(result["win"]),
                "final_ante": int(result["final_ante"]),
                "end_reason": str(result.get("end_reason", "unknown")),
                "steps": int(result.get("steps", 0)),
            },
            None,
        )

    total = len(seeds)
    completed = 0

    def record(
        seed: int,
        episode: Mapping[str, Any] | None,
        error: str | None,
    ) -> None:
        nonlocal completed
        completed += 1
        if error is not None:
            failures.append({"seed": seed, "error": error})
        elif episode is not None:
            episodes.append(episode)

        if log_every > 0 and (
            completed % log_every == 0 or completed == total
        ):
            if error is not None:
                print(
                    f"eval progress {completed}/{total} seed={seed} "
                    f"failed={error}",
                    file=sys.stderr,
                    flush=True,
                )
            elif episode is not None:
                print(
                    f"eval progress {completed}/{total} seed={seed} "
                    f"win={episode['win']} ante={episode['final_ante']} "
                    f"steps={episode['steps']} failures={len(failures)}",
                    file=sys.stderr,
                    flush=True,
                )

    try:
        if workers == 1 or total == 1:
            for seed in seeds:
                record(*evaluate_seed(seed))
        else:
            with ThreadPoolExecutor(max_workers=min(workers, total)) as pool:
                futures = [pool.submit(evaluate_seed, seed) for seed in seeds]
                for future in as_completed(futures):
                    record(*future.result())
    finally:
        model.train(was_training)

    summary = aggregate_episodes(episodes)
    wins = int(summary["wins"])
    attempts = len(seeds)
    completed_antes = [
        int(episode["final_ante"]) for episode in episodes
    ]
    # A timeout is a failed episode. Count it as an ante-1 loss for selection
    # rather than invalidating the entire evaluation.
    ante_values = completed_antes + [1] * len(failures)
    mean_ante = (
        sum(ante_values) / len(ante_values) if ante_values else None
    )
    end_reasons = dict(summary["end_reasons"])
    if failures:
        end_reasons["timeout"] = len(failures)
    entry = {
        "episode": completed_episodes,
        "trigger": trigger,
        "seeds": [int(seed) for seed in seeds],
        "episodes": attempts,
        "completed": int(summary["episodes"]),
        "wins": wins,
        "losses": attempts - wins,
        "win_rate": wins / attempts if attempts else None,
        "mean_final_ante": mean_ante,
        "median_final_ante": (
            float(statistics.median(ante_values)) if ante_values else None
        ),
        "p90_final_ante": (
            percentile([float(value) for value in ante_values], 90.0)
            if ante_values
            else None
        ),
        "max_final_ante": max(ante_values) if ante_values else None,
        "mean_steps": summary["mean_steps"],
        "end_reasons": end_reasons,
        "failures": len(failures),
        "failure_examples": failures,
        "valid": bool(episodes),
    }
    return entry


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n"
    )
    os.replace(temporary, path)


def _append_metrics(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(_jsonable(payload), sort_keys=True) + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-bin",
        type=Path,
        default=DEFAULT_ENV_BIN,
        help="jimbo-env binary (default: target/release/jimbo-env)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="environment config (default: datasets/m3/bench.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="initial entity-transformer value checkpoint",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="resume a value-RL checkpoint (model, optimizer, counters, eval history)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="checkpoint directory (default: datasets/runs/value_rl)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=200,
        help="number of training episodes this invocation",
    )
    parser.add_argument(
        "--episode-workers",
        type=int,
        default=1,
        help=(
            "collect this many independent episodes concurrently "
            "(default: 1; a batch trains after all workers join)"
        ),
    )
    parser.add_argument(
        "--env-threads",
        type=int,
        default=0,
        help=(
            "RAYON_NUM_THREADS for each jimbo-env process; 0 leaves it "
            "untouched when serial and uses cores/workers when parallel"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20_000,
        help="first environment seed; episode i uses seed + i",
    )
    parser.add_argument("--ante-cap", type=int, default=8)
    parser.add_argument("--deck", default=DEFAULT_DECK)
    parser.add_argument("--stake", default=DEFAULT_STAKE)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="optional macro-step cap forwarded to jimbo-env",
    )
    parser.add_argument(
        "--episode-timeout",
        type=float,
        default=600.0,
        help=(
            "wall-clock seconds per environment episode before it is killed "
            "and counted as a failure; 0 disables (default: 600)"
        ),
    )
    parser.add_argument(
        "--fixture-dir",
        type=Path,
        default=None,
        help=(
            "directory of saved RunFixture JSON files for deep-start episodes "
            "(for example tests/fixtures)"
        ),
    )
    parser.add_argument(
        "--fixture-ratio",
        type=float,
        default=0.0,
        help=(
            "probability that an episode starts from a random fixture instead "
            "of a seed (default: 0.0)"
        ),
    )
    parser.add_argument(
        "--risk-epsilon",
        type=float,
        default=DEFAULT_RISK_EPSILON,
        help="value-lookahead risk tolerance (default: 0.05)",
    )
    parser.add_argument(
        "--explore-epsilon",
        type=float,
        default=0.0,
        help="uniform legal-action exploration probability (default: 0.0)",
    )
    parser.add_argument(
        "--eval-seed-start",
        type=int,
        default=None,
        help="first held-out eval seed (default: --seed + 1000000)",
    )
    parser.add_argument(
        "--eval-seed-count",
        type=int,
        default=20,
        help="number of held-out eval seeds (0 disables evaluation)",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
        help="evaluate every N training episodes (default: 50)",
    )
    parser.add_argument(
        "--eval-log-every",
        type=int,
        default=10,
        help=(
            "print eval progress every N completed seeds; 0 disables "
            "(default: 10)"
        ),
    )
    parser.add_argument(
        "--eval-max-steps",
        type=int,
        default=None,
        help="macro-step cap for evaluation (default: same as --max-steps)",
    )
    parser.add_argument(
        "--replay-capacity",
        type=int,
        default=DEFAULT_REPLAY_CAPACITY,
        help=f"value replay size (default: {DEFAULT_REPLAY_CAPACITY})",
    )
    parser.add_argument(
        "--offline-corpus",
        type=Path,
        default=None,
        help=(
            "prepared value corpus used as an offline value replay; "
            "train split only (for example datasets/m3/t5_5k_mixed_corpus)"
        ),
    )
    parser.add_argument(
        "--offline-ratio",
        type=float,
        default=0.5,
        help=(
            "fraction of gradient updates drawn from the offline corpus "
            "(default: 0.5; requires --offline-corpus)"
        ),
    )
    parser.add_argument(
        "--offline-curriculum",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "weight offline shards by winning and high-ante run counts "
            "(default: enabled)"
        ),
    )
    parser.add_argument(
        "--offline-win-weight",
        type=float,
        default=4.0,
        help="additional shard weight per winning run (default: 4.0)",
    )
    parser.add_argument(
        "--offline-depth-weight",
        type=float,
        default=1.0,
        help="additional shard weight per run reaching ante 4+ (default: 1.0)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--depth-loss-weight",
        type=float,
        default=1.0,
        help="terminal-ante CE weight (default: 1.0)",
    )
    parser.add_argument(
        "--positive-class-weight",
        type=float,
        default=2.0,
        help="positive class weight for value win BCE (default: 2.0)",
    )
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument(
        "--warmup",
        type=int,
        default=256,
        help="minimum replay samples before the first update",
    )
    parser.add_argument(
        "--train-every",
        type=int,
        default=1,
        help="attempt updates every N training episodes",
    )
    parser.add_argument(
        "--gradient-steps",
        type=int,
        default=4,
        help="gradient steps per update",
    )
    parser.add_argument(
        "--train-scope",
        choices=("heads", "all"),
        default="heads",
        help="train only value heads (default) or all parameters",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=1)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.checkpoint is None and args.resume is None:
        raise ValueRLError("one of --checkpoint or --resume is required")
    if args.checkpoint is not None and args.resume is not None:
        raise ValueRLError("--checkpoint and --resume are mutually exclusive")
    if args.episodes < 0:
        raise ValueRLError("--episodes must be non-negative")
    if args.episode_workers < 1:
        raise ValueRLError("--episode-workers must be at least 1")
    if args.env_threads < 0:
        raise ValueRLError("--env-threads must be non-negative")
    if not math.isfinite(args.episode_timeout) or args.episode_timeout < 0.0:
        raise ValueRLError("--episode-timeout must be non-negative and finite")
    if not 0.0 <= args.fixture_ratio <= 1.0:
        raise ValueRLError("--fixture-ratio must be in [0, 1]")
    if args.fixture_dir is not None and args.fixture_ratio <= 0.0:
        raise ValueRLError("--fixture-dir requires --fixture-ratio > 0")
    if args.eval_seed_count < 0:
        raise ValueRLError("--eval-seed-count must be non-negative")
    if args.eval_every < 1:
        raise ValueRLError("--eval-every must be at least 1")
    if args.eval_log_every < 0:
        raise ValueRLError("--eval-log-every must be non-negative")
    if args.replay_capacity < 1:
        raise ValueRLError("--replay-capacity must be at least 1")
    if not 0.0 <= args.offline_ratio <= 1.0:
        raise ValueRLError("--offline-ratio must be in [0, 1]")
    if args.offline_win_weight < 0.0 or not math.isfinite(
        args.offline_win_weight
    ):
        raise ValueRLError("--offline-win-weight must be non-negative and finite")
    if args.offline_depth_weight < 0.0 or not math.isfinite(
        args.offline_depth_weight
    ):
        raise ValueRLError(
            "--offline-depth-weight must be non-negative and finite"
        )
    if args.batch_size < 1:
        raise ValueRLError("--batch-size must be at least 1")
    if args.warmup < 0:
        raise ValueRLError("--warmup must be non-negative")
    if args.train_every < 1:
        raise ValueRLError("--train-every must be at least 1")
    if args.gradient_steps < 1:
        raise ValueRLError("--gradient-steps must be at least 1")
    if args.lr <= 0.0 or not math.isfinite(args.lr):
        raise ValueRLError("--lr must be positive and finite")
    if args.weight_decay < 0.0 or not math.isfinite(args.weight_decay):
        raise ValueRLError("--weight-decay must be non-negative and finite")
    if args.depth_loss_weight < 0.0 or not math.isfinite(args.depth_loss_weight):
        raise ValueRLError("--depth-loss-weight must be non-negative and finite")
    if (
        args.positive_class_weight <= 0.0
        or not math.isfinite(args.positive_class_weight)
    ):
        raise ValueRLError(
            "--positive-class-weight must be positive and finite"
        )
    if args.gradient_clip < 0.0 or not math.isfinite(args.gradient_clip):
        raise ValueRLError("--gradient-clip must be non-negative and finite")
    if not 0.0 <= args.risk_epsilon < 1.0:
        raise ValueRLError("--risk-epsilon must be in [0, 1)")
    if not 0.0 <= args.explore_epsilon <= 1.0:
        raise ValueRLError("--explore-epsilon must be in [0, 1]")
    if args.torch_threads is not None and args.torch_threads < 1:
        raise ValueRLError("--torch-threads must be at least 1")


def _load_value_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[EntityTransformer, EntityVocab, Mapping[str, Any]]:
    try:
        loaded = load_checkpoint(path, device=device)
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ValueRLError(f"load checkpoint {path}: {error}") from error
    model = loaded.get("model")
    vocab = loaded.get("vocab")
    if not isinstance(model, EntityTransformer) or not isinstance(vocab, EntityVocab):
        raise ValueRLError(f"checkpoint {path} has no entity model/vocab")
    model.entity_vocab = vocab
    return model, vocab, loaded


def _save_value_checkpoint(
    path: Path,
    model: EntityTransformer,
    vocab: EntityVocab,
    *,
    optimizer: torch.optim.Optimizer | None,
    episode: int,
    extra: Mapping[str, Any],
) -> None:
    save_checkpoint(
        path,
        model=model,
        vocab=vocab,
        config=model.config,
        optimizer=optimizer,
        epoch=episode,
        extra=extra,
    )


def _summary_payload(
    *,
    args: argparse.Namespace,
    start_episode: int,
    episodes_run: int,
    states_collected: int,
    training_steps: int,
    replay_size: int,
    failures: int,
    wins: int,
    final_antes: Sequence[int],
    eval_history: Sequence[Mapping[str, Any]],
    best_eval: Mapping[str, Any] | None,
    paths: Mapping[str, Path],
    elapsed: float,
) -> dict[str, Any]:
    mean_ante = (
        sum(final_antes) / len(final_antes) if final_antes else None
    )
    return {
        "episodes_run": episodes_run,
        "next_episode": start_episode,
        "total_episodes": start_episode,
        "states_collected": states_collected,
        "training_steps": training_steps,
        "replay_size": replay_size,
        "failures": failures,
        "wins": wins,
        "mean_final_ante": mean_ante,
        "wall_seconds": elapsed,
        "config": vars(args),
        "eval_history": list(eval_history),
        "best_eval": None if best_eval is None else dict(best_eval),
        "paths": {key: str(value) for key, value in paths.items()},
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    started = time.perf_counter()
    set_seed(args.seed)
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)

    device = resolve_device(args.device)
    env_bin = _resolve_input_path(args.env_bin)
    config = _resolve_input_path(args.config)
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    env_threads = args.env_threads
    if env_threads == 0 and args.episode_workers > 1:
        env_threads = max(
            1,
            min(8, (os.cpu_count() or 1) // args.episode_workers),
        )
    if env_threads > 0:
        os.environ["RAYON_NUM_THREADS"] = str(env_threads)
    args.env_threads = env_threads
    episode_timeout = args.episode_timeout if args.episode_timeout > 0 else None
    fixtures: list[Path] = []
    if args.fixture_dir is not None:
        fixture_dir = _resolve_input_path(args.fixture_dir)
        if not fixture_dir.is_dir():
            raise ValueRLError(f"fixture directory not found: {fixture_dir}")
        fixtures = sorted(fixture_dir.glob("*.json"))
        fixtures = [path for path in fixtures if path.name != "summary.json"]
        if not fixtures:
            raise ValueRLError(f"no *.json fixtures in {fixture_dir}")
    checkpoint_path = output_dir / "checkpoint.pt"
    best_path = output_dir / "best.pt"
    metrics_path = output_dir / "metrics.jsonl"
    summary_path = output_dir / "summary.json"

    resume_extra: Mapping[str, Any] = {}
    if args.resume is not None:
        resume_path = _resolve_input_path(args.resume)
        if not resume_path.is_file():
            raise ValueRLError(f"resume checkpoint not found: {resume_path}")
        model, vocab, loaded = _load_value_checkpoint(resume_path, device)
        resume_extra = loaded.get("extra") or {}
        start_episode = int(resume_extra.get("episode", 0))
    else:
        checkpoint_path_input = _resolve_input_path(args.checkpoint)
        if not checkpoint_path_input.is_file():
            raise ValueRLError(f"checkpoint not found: {checkpoint_path_input}")
        model, vocab, loaded = _load_value_checkpoint(checkpoint_path_input, device)
        start_episode = 0

    set_train_scope(model, args.train_scope)
    optimizer = torch.optim.AdamW(
        _value_head_parameters(model),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if args.resume is not None and loaded.get("optimizer_state"):
        optimizer.load_state_dict(loaded["optimizer_state"])
    learner = ValueLearner(
        model,
        optimizer,
        device=device,
        depth_loss_weight=args.depth_loss_weight,
        positive_class_weight=args.positive_class_weight,
        gradient_clip=args.gradient_clip,
        train_scope=args.train_scope,
    )
    replay = ValueReplay(args.replay_capacity)
    offline_replay: OfflineValueReplay | None = None
    if args.offline_corpus is not None and args.offline_ratio > 0.0:
        offline_path = _resolve_input_path(args.offline_corpus)
        if not offline_path.is_dir() and offline_path.name != "manifest.json":
            raise ValueRLError(f"offline corpus not found: {offline_path}")
        offline_replay = OfflineValueReplay(
            offline_path,
            batch_size=args.batch_size,
            curriculum=args.offline_curriculum,
            win_weight=args.offline_win_weight,
            depth_weight=args.offline_depth_weight,
            seed=args.seed,
        )

    eval_seeds: list[int] = []
    if args.eval_seed_count > 0:
        first_eval = (
            args.eval_seed_start
            if args.eval_seed_start is not None
            else args.seed + 1_000_000
        )
        eval_seeds = [first_eval + index for index in range(args.eval_seed_count)]

    eval_history: list[Mapping[str, Any]] = list(
        resume_extra.get("eval_history") or []
    )
    best_eval: Mapping[str, Any] | None = resume_extra.get("best_eval")
    states_collected = int(resume_extra.get("states_collected", 0))
    training_steps = int(resume_extra.get("training_steps", 0))
    failures = int(resume_extra.get("failures", 0))
    wins = int(resume_extra.get("wins", 0))
    final_antes: list[int] = list(resume_extra.get("final_antes") or [])

    def save_current(path: Path, *, with_optimizer: bool) -> None:
        extra = {
            "episode": start_episode,
            "states_collected": states_collected,
            "training_steps": training_steps,
            "failures": failures,
            "wins": wins,
            "final_antes": list(final_antes),
            "eval_history": list(eval_history),
            "best_eval": None if best_eval is None else dict(best_eval),
            "value_rl": {
                "objective": "monte_carlo_value_win_depth",
                "policy": "one_step_value_lookahead",
                "train_scope": args.train_scope,
                "risk_epsilon": args.risk_epsilon,
            },
        }
        _save_value_checkpoint(
            path,
            model,
            vocab,
            optimizer=optimizer if with_optimizer else None,
            episode=start_episode,
            extra=extra,
        )

    def run_eval(trigger: str) -> bool:
        nonlocal best_eval
        entry = evaluate_value_policy(
            model=model,
            vocab=vocab,
            device=device,
            env_bin=env_bin,
            config=config,
            seeds=eval_seeds,
            ante_cap=args.ante_cap,
            max_steps=args.eval_max_steps,
            deck=args.deck,
            stake=args.stake,
            risk_epsilon=args.risk_epsilon,
            completed_episodes=start_episode,
            trigger=trigger,
            workers=args.episode_workers,
            log_every=args.eval_log_every,
            episode_timeout=episode_timeout,
        )
        eval_history.append(entry)
        improved = improves_on_best(entry, best_eval)
        if improved:
            best_eval = entry
        print(
            f"eval {trigger} episode={start_episode} "
            f"wins={entry['wins']}/{entry['episodes']} "
            f"mean_ante={entry['mean_final_ante']} "
            f"failures={entry['failures']} improved={improved}",
            file=sys.stderr,
        )
        return improved

    if eval_seeds:
        improved = run_eval("initial")
        if improved:
            save_current(best_path, with_optimizer=False)

    rng = random.Random(args.seed)
    processed = 0
    while processed < args.episodes:
        batch_count = min(args.episode_workers, args.episodes - processed)
        previous_eval_bucket = start_episode // args.eval_every
        model.eval()
        results = collect_value_batch(
            model=model,
            vocab=vocab,
            device=device,
            env_bin=env_bin,
            config=config,
            start_episode=start_episode,
            count=batch_count,
            seed_base=args.seed,
            ante_cap=args.ante_cap,
            max_steps=args.max_steps,
            deck=args.deck,
            stake=args.stake,
            risk_epsilon=args.risk_epsilon,
            explore_epsilon=args.explore_epsilon,
            workers=args.episode_workers,
            episode_timeout=episode_timeout,
            fixtures=fixtures,
            fixture_ratio=args.fixture_ratio,
        )

        pending_rows: list[
            tuple[int, int, EpisodeCollection, tuple[ValueSample, ...]] | None
        ] = []
        batch_successes = 0
        for episode, seed, collection, error in results:
            if error is not None:
                failures += 1
                _append_metrics(
                    metrics_path,
                    {
                        "episode": episode,
                        "seed": seed,
                        "failure": str(error)[:500],
                    },
                )
                print(
                    f"episode {episode} seed {seed} FAILED: {error}",
                    file=sys.stderr,
                )
                pending_rows.append(None)
                continue
            assert collection is not None
            samples = value_samples_for_episode(
                collection.states, collection.result
            )
            replay.add_many(samples)
            states_collected += len(samples)
            batch_successes += 1
            if collection.result["win"]:
                wins += 1
            final_antes.append(int(collection.result["final_ante"]))
            pending_rows.append((episode, seed, collection, samples))

        loss: float | None = None
        updates = args.gradient_steps * batch_successes
        if updates == 0 and offline_replay is not None:
            updates = args.gradient_steps
        if updates > 0 and (
            len(replay) >= args.warmup or offline_replay is not None
        ):
            losses: list[float] = []
            for _ in range(updates):
                use_offline = offline_replay is not None and (
                    len(replay) < args.warmup
                    or rng.random() < args.offline_ratio
                )
                if use_offline:
                    assert offline_replay is not None
                    metrics = learner.train_offline_batch(
                        offline_replay.sample()
                    )
                else:
                    if len(replay) < args.warmup:
                        continue
                    metrics = learner.train_step(
                        replay.sample(args.batch_size, rng=rng)
                    )
                training_steps += 1
                losses.append(metrics["loss"])
            if losses:
                loss = sum(losses) / len(losses)

        for row in pending_rows:
            if row is None:
                continue
            episode, seed, collection, samples = row
            _append_metrics(
                metrics_path,
                {
                    **_episode_from_result(
                        collection.result,
                        seed=seed,
                        states=collection.states,
                    ),
                    "episode": episode,
                    "replay": len(replay),
                    "training_steps": training_steps,
                    "loss": loss,
                },
            )
            if args.log_every and (
                (episode + 1) % args.log_every == 0
                or processed + batch_count >= args.episodes
            ):
                print(
                    f"episode {episode} seed {seed} "
                    f"win={collection.result['win']} "
                    f"final_ante={collection.result['final_ante']} "
                    f"states={len(samples)} replay={len(replay)} "
                    f"training_steps={training_steps} "
                    f"loss={'none' if loss is None else f'{loss:.6f}'}",
                    file=sys.stderr,
                )

        start_episode += batch_count
        processed += batch_count
        save_current(checkpoint_path, with_optimizer=True)
        current_eval_bucket = start_episode // args.eval_every
        if eval_seeds and current_eval_bucket > previous_eval_bucket:
            if run_eval("periodic"):
                save_current(best_path, with_optimizer=False)
        _write_json_atomic(
            summary_path,
            _summary_payload(
                args=args,
                start_episode=start_episode,
                episodes_run=processed,
                states_collected=states_collected,
                training_steps=training_steps,
                replay_size=len(replay),
                failures=failures,
                wins=wins,
                final_antes=final_antes,
                eval_history=eval_history,
                best_eval=best_eval,
                paths={
                    "checkpoint": checkpoint_path,
                    "best": best_path,
                    "metrics": metrics_path,
                    "summary": summary_path,
                },
                elapsed=time.perf_counter() - started,
            ),
        )

    summary = _summary_payload(
        args=args,
        start_episode=start_episode,
        episodes_run=args.episodes,
        states_collected=states_collected,
        training_steps=training_steps,
        replay_size=len(replay),
        failures=failures,
        wins=wins,
        final_antes=final_antes,
        eval_history=eval_history,
        best_eval=best_eval,
        paths={
            "checkpoint": checkpoint_path,
            "best": best_path,
            "metrics": metrics_path,
            "summary": summary_path,
        },
        elapsed=time.perf_counter() - started,
    )
    _write_json_atomic(summary_path, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        summary = train(args)
    except (ValueRLError, ClosedLoopError) as error:
        print(f"value_rl: {error}", file=sys.stderr)
        return 2
    print(json.dumps(_jsonable(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CONFIG",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_REPLAY_CAPACITY",
    "DEFAULT_RISK_EPSILON",
    "EpisodeCollection",
    "ValueLearner",
    "ValueRLError",
    "ValueReplay",
    "ValueSample",
    "build_arg_parser",
    "collect_value_episode",
    "evaluate_value_policy",
    "improves_on_best",
    "main",
    "set_train_scope",
    "train",
    "value_samples_for_episode",
]
