"""Online RL for the entity transformer's scalar per-action Q-return head.

This trainer is a pure-RL loop:

* one legal macro action per decision, chosen by epsilon-greedy Q-return
  maximisation with targeted shop/skip exploration;
* a discounted scalar return reward built from ante progress, blind clears,
  positive cash-out money, new best single-hand scores, and a win bonus;
* Double-DQN targets for ``q_return`` with ``q_win``/``q_depth`` auxiliary
  losses;
* optional offline pretraining on the existing prepared-corpus Q samples;
* parallel environment collection, per-episode timeouts, held-out evaluation,
  and a 100-seed final gate.

No teacher action labels and no chosen-action policy loss are used.
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import queue
import random
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .closed_loop import (
    DEFAULT_CONFIG,
    DEFAULT_DECK,
    DEFAULT_ENV_BIN,
    DEFAULT_STAKE,
    EpisodeFailure,
    _legal_actions,
    _legal_positions,
    _resolve_input_path,
    percentile,
    run_episode,
)
from .action_refs import (
    ActionEntityRefs,
    encode_action_with_refs,
    resolve_action_refs,
)
from .corpus import ShardDataset
from .deck_context import DECK_CONTEXT_VERSION
from .entities import (
    EntityTokens,
    EntityVocab,
    tokenize_observation,
)
from .entity_transformer import (
    DEFAULT_STATE_TENSOR_CACHE_CAPACITY,
    EntityTransformer,
    configure_entity_tensor_cache,
    entity_batch_to_tensors,
    entity_states_to_tensors,
    entity_tensor_cache,
    load_checkpoint,
    pad_action_references,
    save_checkpoint,
)
from .hints import HINT_COUNT, HINT_NAMES, hint_payload
from .online_rl import epsilon_greedy_action, improves_on_best
from .policy import ACTION_FEATURE_DIM, encode_action
from .schema import DEPTH_BINS, DEPTH_INDEX_OFFSET
from .run_store import DEFAULT_RETENTION, DB_FILENAME, RunStore
from .survival import (
    DEFAULT_LOSS_WEIGHTS,
    DEFAULT_POLICY_WEIGHTS,
    SURVIVAL_HORIZONS,
    SURVIVAL_MODES,
    cleared_through,
    normalized_policy_weights,
    parse_survival_weights,
    weighted_survival_score,
)
from .telemetry import EventWriter
from .train_entity import TrainingBatch, resolve_device, set_seed

DEFAULT_OUTPUT_DIR = Path("datasets/runs/online_q_return")
DEFAULT_REPLAY_CAPACITY = 200_000
DEFAULT_GAMMA = 0.99

# How an episode ended, stored separately from the configured ante cap.
OUTCOME_KINDS = ("none", "win", "loss", "truncated")


class OnlineQError(RuntimeError):
    """A configuration or checkpoint error detected before online training."""


# --- rewards and transitions -------------------------------------------------


@dataclass(frozen=True)
class RewardConfig:
    """Shaped macro reward weights for the Q-return objective."""

    ante: float = 2.0
    blind: float = 0.25
    money: float = 0.02
    score: float = 0.5
    win: float = 10.0

    def __post_init__(self) -> None:
        for name in ("ante", "blind", "money", "score", "win"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"reward weight {name} must be finite and non-negative")

    def to_dict(self) -> dict[str, float]:
        return {
            "ante": self.ante,
            "blind": self.blind,
            "money": self.money,
            "score": self.score,
            "win": self.win,
        }


@dataclass(frozen=True)
class StepMetrics:
    """Raw observation fields needed by the shaped reward."""

    ante: int
    money: float
    score: float
    stage: str


class _EpisodeReward:
    """Compute one episode's shaped rewards and track its best hand score."""

    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self.max_hand_score = 0.0

    def compute(
        self,
        previous: StepMetrics,
        following: StepMetrics | None,
        *,
        done: bool,
        win: bool,
        final_ante: int | None,
    ) -> float:
        if done:
            reward = self.config.win if win else 0.0
            if win and final_ante is not None and final_ante > previous.ante:
                reward += self.config.ante * (final_ante - previous.ante)
            return float(reward)
        if following is None:
            raise ValueError("a non-terminal transition needs a following state")

        reward = 0.0
        if following.ante > previous.ante:
            reward += self.config.ante * (following.ante - previous.ante)

        # A blind ends when the observation switches from blind to post_blind.
        if previous.stage == "blind" and following.stage == "post_blind":
            reward += self.config.blind

        # Cash out is the post_blind -> shop transition; shop purchases are
        # negative money and deliberately do not subtract from the reward.
        if previous.stage == "post_blind" and following.stage == "shop":
            gained = following.money - previous.money
            if gained > 0.0:
                reward += self.config.money * gained

        hand_score = max(0.0, following.score - previous.score)
        if hand_score > 0.0:
            new_max = max(self.max_hand_score, hand_score)
            if new_max > self.max_hand_score:
                reward += self.config.score * (
                    math.log1p(new_max) - math.log1p(self.max_hand_score)
                )
                self.max_hand_score = new_max

        return float(reward)


@dataclass(frozen=True)
class Transition:
    """One macro decision, its successor, and the shaped reward."""

    observation: EntityTokens
    action_features: tuple[tuple[float, ...], ...]
    action_mask: tuple[bool, ...]
    action_index: int
    reward: float
    next_observation: EntityTokens | None
    next_action_features: tuple[tuple[float, ...], ...]
    next_action_mask: tuple[bool, ...]
    done: bool
    truncated: bool = False
    step: int | None = None
    stage: str | None = None
    action_kind: str | None = None
    seed: int | None = None
    money: float | None = None
    win_target: bool | None = None
    win_mask: bool = True
    final_ante: int | None = None
    cleared_through_before: int = 0
    cleared_through_after: int = 0
    outcome_kind: str = "none"
    q_win_targets: tuple[float, ...] | None = None
    q_win_target_mask: tuple[bool, ...] | None = None
    episode_id: int | None = None
    episode_position: int | None = None
    action_refs: tuple[ActionEntityRefs, ...] | None = None
    next_action_refs: tuple[ActionEntityRefs, ...] | None = None

    def __post_init__(self) -> None:
        if not self.action_features:
            raise ValueError("transition has no action feature rows")
        if len(self.action_features) != len(self.action_mask):
            raise ValueError("action feature rows and mask disagree")
        if (
            isinstance(self.action_index, bool)
            or not isinstance(self.action_index, int)
            or not 0 <= self.action_index < len(self.action_features)
        ):
            raise ValueError(f"invalid chosen action index {self.action_index!r}")
        if not self.action_mask[self.action_index]:
            raise ValueError("the chosen action is masked illegal")
        if not math.isfinite(self.reward):
            raise ValueError("transition reward must be finite")
        if self.money is not None and not math.isfinite(self.money):
            raise ValueError("transition money must be finite")
        if self.truncated and not self.done:
            raise ValueError("a truncated transition must be done")
        if self.truncated and self.win_mask:
            raise ValueError("a truncated transition must not carry a win label")
        if self.action_kind is not None and (
            not isinstance(self.action_kind, str) or not self.action_kind
        ):
            raise ValueError("action_kind must be a non-empty string or None")
        if len(self.next_action_features) != len(self.next_action_mask):
            raise ValueError("next action feature rows and mask disagree")
        if self.done:
            if self.next_observation is not None:
                raise ValueError("terminal transition must not have a next state")
            if self.next_action_features:
                raise ValueError("terminal transition must not have next actions")
        else:
            if self.next_observation is None:
                raise ValueError("non-terminal transition needs a next state")
            if not self.next_action_features:
                raise ValueError("non-terminal transition needs next actions")
            if not any(self.next_action_mask):
                raise ValueError("non-terminal transition has no legal next action")
        if self.final_ante is not None:
            if (
                isinstance(self.final_ante, bool)
                or not isinstance(self.final_ante, int)
                or self.final_ante < 0
            ):
                raise ValueError(f"invalid final ante {self.final_ante!r}")
        for field_name, cleared in (
            ("cleared_through_before", self.cleared_through_before),
            ("cleared_through_after", self.cleared_through_after),
        ):
            if (
                isinstance(cleared, bool)
                or not isinstance(cleared, int)
                or not 0 <= cleared <= SURVIVAL_HORIZONS
            ):
                raise ValueError(f"invalid {field_name} {cleared!r}")
        if self.cleared_through_after < self.cleared_through_before:
            raise ValueError(
                "cleared_through_after must not decrease below "
                "cleared_through_before"
            )
        if self.outcome_kind not in OUTCOME_KINDS:
            raise ValueError(
                f"invalid outcome kind {self.outcome_kind!r}; expected one of "
                f"{OUTCOME_KINDS}"
            )
        if (self.episode_id is None) != (self.episode_position is None):
            raise ValueError(
                "episode_id and episode_position must be set together"
            )
        if self.episode_id is not None:
            if (
                isinstance(self.episode_id, bool)
                or not isinstance(self.episode_id, int)
            ):
                raise ValueError(
                    f"invalid episode id {self.episode_id!r}"
                )
            if (
                isinstance(self.episode_position, bool)
                or not isinstance(self.episode_position, int)
                or self.episode_position < 0
            ):
                raise ValueError(
                    f"invalid episode position {self.episode_position!r}"
                )
        if self.action_refs is not None:
            if len(self.action_refs) != len(self.action_features):
                raise ValueError(
                    "action references and action rows disagree"
                )
            for reference in self.action_refs:
                if not isinstance(reference, ActionEntityRefs):
                    raise ValueError(
                        "action references must be ActionEntityRefs"
                    )
        if self.next_action_refs is not None:
            if self.done:
                if self.next_action_refs:
                    raise ValueError(
                        "terminal transition must not have next references"
                    )
            elif len(self.next_action_refs) != len(
                self.next_action_features
            ):
                raise ValueError(
                    "next action references and next action rows disagree"
                )
            for reference in self.next_action_refs:
                if not isinstance(reference, ActionEntityRefs):
                    raise ValueError(
                        "next action references must be ActionEntityRefs"
                    )
        if (self.q_win_targets is None) != (self.q_win_target_mask is None):
            raise ValueError(
                "q_win_targets and q_win_target_mask must be set together"
            )
        if self.q_win_targets is not None:
            if len(self.q_win_targets) != len(self.action_features):
                raise ValueError("q_win targets and action rows disagree")
            if len(self.q_win_target_mask) != len(self.action_features):
                raise ValueError("q_win target mask and action rows disagree")
            for index, (target, valid) in enumerate(
                zip(self.q_win_targets, self.q_win_target_mask)
            ):
                if not isinstance(valid, bool):
                    raise ValueError(
                        f"q_win target mask entry {index} is not a bool"
                    )
                if valid and not self.action_mask[index]:
                    raise ValueError(
                        f"q_win target entry {index} marks an illegal action"
                    )
                if not math.isfinite(target) or not 0.0 <= target <= 1.0:
                    raise ValueError(
                        f"q_win target entry {index} must be in [0, 1], "
                        f"got {target!r}"
                    )


@dataclass(frozen=True)
class _PendingTransition:
    observation: EntityTokens
    metrics: StepMetrics
    action_features: tuple[tuple[float, ...], ...]
    action_mask: tuple[bool, ...]
    action_index: int
    step: int | None
    stage: str | None
    seed: int | None
    action_kind: str | None = None
    action_refs: tuple[ActionEntityRefs, ...] | None = None
    q_win_targets: tuple[float, ...] | None = None
    q_win_target_mask: tuple[bool, ...] | None = None
    cleared_through_before: int = 0

    def finalize(
        self,
        *,
        reward: float,
        next_observation: EntityTokens | None,
        next_action_features: tuple[tuple[float, ...], ...],
        next_action_mask: tuple[bool, ...],
        next_action_refs: tuple[ActionEntityRefs, ...] | None = None,
        done: bool,
        truncated: bool = False,
        cleared_through_after: int | None = None,
        outcome_kind: str = "none",
    ) -> Transition:
        if cleared_through_after is None:
            cleared_through_after = self.cleared_through_before
        return Transition(
            observation=self.observation,
            action_features=self.action_features,
            action_mask=self.action_mask,
            action_index=self.action_index,
            reward=reward,
            next_observation=next_observation,
            next_action_features=next_action_features,
            next_action_mask=next_action_mask,
            done=done,
            truncated=truncated,
            win_mask=not truncated,
            step=self.step,
            stage=self.stage,
            action_kind=self.action_kind,
            seed=self.seed,
            money=self.metrics.money,
            action_refs=self.action_refs,
            next_action_refs=next_action_refs,
            q_win_targets=self.q_win_targets,
            q_win_target_mask=self.q_win_target_mask,
            cleared_through_before=self.cleared_through_before,
            cleared_through_after=cleared_through_after,
            outcome_kind=outcome_kind,
        )


@dataclass(frozen=True)
class CollectedEpisode:
    result: Mapping[str, Any]
    transitions: tuple[Transition, ...]
    hint_samples: tuple["HintSample", ...] = ()
    fixture: Path | None = None
    start_ante: int | None = None
    action_counts: Mapping[str, int] = field(default_factory=dict)
    action_refs_total: int = 0
    action_refs_unresolved: int = 0
    secondary_refs_total: int = 0
    secondary_refs_unresolved: int = 0
    final_money: float | None = None
    money_spent: float = 0.0
    joker_buys: int = 0
    joker_sells: int = 0
    same_shop_joker_roundtrips: int = 0
    final_blind_ante: int | None = None
    final_blind: str | None = None
    final_blind_cleared: bool | None = None


@dataclass(frozen=True)
class HintChoice:
    index: int
    observation: EntityTokens
    ante: int = 1
    blind: str | None = None


@dataclass(frozen=True)
class HintSample:
    observation: EntityTokens
    hint_index: int
    blind_clear: bool | None = None
    blind_ante: int = 1
    blind_name: str | None = None
    win_target: bool | None = None
    win_mask: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.hint_index, bool) or not isinstance(self.hint_index, int):
            raise ValueError(f"invalid hint index {self.hint_index!r}")
        if not 0 <= self.hint_index < HINT_COUNT:
            raise ValueError(f"hint index {self.hint_index} out of range")
        if self.blind_clear is not None and not isinstance(self.blind_clear, bool):
            raise ValueError("blind_clear must be a bool or None")
        if not isinstance(self.win_mask, bool):
            raise ValueError("win_mask must be a bool")


def _as_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _as_float(value: Any, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    result = float(value)
    return result if math.isfinite(result) else default


def _step_metrics(observation: Mapping[str, Any]) -> StepMetrics:
    stage = observation.get("stage")
    return StepMetrics(
        ante=_as_int(observation.get("ante"), 1),
        money=_as_float(observation.get("money"), 0.0),
        score=_as_float(observation.get("score"), 0.0),
        stage=stage if isinstance(stage, str) else "unknown",
    )


def _fixture_start_ante(path: Path | None) -> int | None:
    if path is None:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    ante = payload.get("ante")
    if isinstance(ante, bool) or not isinstance(ante, int) or ante < 1:
        return None
    return ante


def _legal_mask(count: int, positions: Sequence[int]) -> tuple[bool, ...]:
    mask = [False] * count
    for position in positions:
        if 0 <= position < count:
            mask[position] = True
    return tuple(mask)


def _scoring_reference_tensors(
    model: EntityTransformer,
    references: Sequence[ActionEntityRefs] | None,
    *,
    device: torch.device,
) -> tuple[Tensor | None, Tensor | None]:
    if getattr(model.config, "action_link_mode", "none") == "none":
        return None, None
    if references is None:
        raise OnlineQError(
            "entity-linked model needs action references for scoring"
        )
    return pad_action_references(
        [references],
        secondary_slots=model.config.action_secondary_slots,
        device=device,
    )


def _scoring_action_mask(
    count: int,
    positions: Sequence[int] | None,
    *,
    device: torch.device,
) -> Tensor:
    if positions is None:
        return torch.ones((1, count), dtype=torch.bool, device=device)
    mask = torch.zeros((1, count), dtype=torch.bool, device=device)
    for position in positions:
        if 0 <= position < count:
            mask[0, position] = True
    if not bool(mask.any()):
        raise ValueError("no effective legal action to score")
    return mask


def filter_effective_positions(
    *,
    stage: str | None,
    ante: int,
    legal: Sequence[Mapping[str, Any]],
    positions: Sequence[int],
    skip_min_ante: int = 0,
) -> list[int]:
    """Apply the trainer's effective-action policy to full-row positions.

    The environment lists every simulator-legal action. The trainer may forbid
    ``skip_blind`` below ``skip_min_ante``; that restriction must be used by
    behavior, evaluation, replay masks, and probes alike. Action rows keep
    their original indices, so filtering never reindexes features.
    """

    active = [
        position
        for position in positions
        if 0 <= position < len(legal)
    ]
    if (
        skip_min_ante <= 0
        or stage != "pre_blind"
        or ante >= skip_min_ante
    ):
        return active
    filtered = [
        position
        for position in active
        if _action_kind(legal[position].get("key")) != "skip_blind"
    ]
    return filtered if filtered else active


def effective_legal_positions(
    decision: Mapping[str, Any],
    count: int,
    *,
    skip_min_ante: int = 0,
) -> tuple[int, ...]:
    """Effective full-row positions for one decision or probe successor."""

    legal = _legal_actions(decision)
    if len(legal) != count:
        raise EpisodeFailure(
            f"decision has {len(legal)} legal actions, expected {count}"
        )
    positions = _legal_positions(decision, count)
    stage = decision.get("stage")
    return tuple(
        filter_effective_positions(
            stage=stage if isinstance(stage, str) else "unknown",
            ante=_as_int(decision.get("ante"), 1),
            legal=legal,
            positions=positions,
            skip_min_ante=skip_min_ante,
        )
    )


ProbeWinScorer = Callable[
    [Sequence[Mapping[str, Any]]],
    tuple[tuple[float, ...], tuple[bool, ...]],
]


def _probe_legal_rows(
    probe: Mapping[str, Any],
    *,
    skip_min_ante: int = 0,
) -> tuple[tuple[tuple[float, ...], ...], tuple[bool, ...]]:
    legal = probe.get("legal_actions")
    if (
        not isinstance(legal, Sequence)
        or isinstance(legal, (str, bytes, bytearray))
        or not legal
    ):
        raise OnlineQError("probe-q needs a non-empty next legal_actions list")
    for entry in legal:
        if not isinstance(entry, Mapping):
            raise OnlineQError("probe legal action is not an object")
    mask = probe.get("legal_mask")
    if mask is None:
        positions = tuple(range(len(legal)))
    else:
        if (
            not isinstance(mask, Sequence)
            or isinstance(mask, (str, bytes, bytearray))
            or len(mask) != len(legal)
        ):
            raise OnlineQError("probe legal_mask does not match legal_actions")
        positions = tuple(
            index for index, value in enumerate(mask) if bool(value)
        )
        if not positions:
            raise OnlineQError("probe marks every next action illegal")
    stage = probe.get("stage")
    positions = tuple(
        filter_effective_positions(
            stage=stage if isinstance(stage, str) else "unknown",
            ante=_as_int(probe.get("ante"), 1),
            legal=legal,
            positions=positions,
            skip_min_ante=skip_min_ante,
        )
    )
    rows = tuple(encode_action(entry) for entry in legal)
    action_mask = _legal_mask(len(rows), positions)
    return rows, action_mask


def score_probe_win_targets(
    model: EntityTransformer,
    probes: Sequence[Mapping[str, Any]],
    *,
    vocab: EntityVocab,
    device: torch.device,
    mode: str = "v",
    skip_min_ante: int = 0,
) -> tuple[tuple[float, ...], tuple[bool, ...]]:
    """Turn one-step probes into per-action q_win targets.

    A terminal win/loss scores ``1``/``0``. A probe that only hit the harness
    step cap is masked out instead of being mislabeled as a loss.

    ``mode="v"`` scores a non-terminal probe with the state win head
    ``V_win(s')``. ``mode="q"`` scores it with ``max_a q_win_target(s', a)``
    over the probe's next legal actions, which keeps the target on the same
    cap-relative scale as q_win.
    """

    if mode not in ("v", "q"):
        raise ValueError(f"unsupported probe target mode {mode!r}")
    count = len(probes)
    if count == 0:
        return (), ()
    targets = [0.0] * count
    valid = [False] * count
    live_positions: list[int] = []
    live_observations: list[EntityTokens] = []
    live_rows: list[tuple[tuple[float, ...], ...]] = []
    live_masks: list[tuple[bool, ...]] = []

    for position, probe in enumerate(probes):
        done = probe.get("done")
        if not isinstance(done, bool):
            raise OnlineQError("probe entry has no boolean done field")
        if done:
            if probe.get("end_reason") == "step_cap":
                continue
            win = probe.get("win")
            if not isinstance(win, bool):
                raise OnlineQError("terminal probe has no boolean win field")
            targets[position] = 1.0 if win else 0.0
            valid[position] = True
            continue

        observation = probe.get("observation")
        if not isinstance(observation, Mapping):
            raise OnlineQError("non-terminal probe has no observation object")
        live_positions.append(position)
        live_observations.append(tokenize_observation(observation, vocab))
        if mode == "q":
            rows, action_mask = _probe_legal_rows(
                probe, skip_min_ante=skip_min_ante
            )
            live_rows.append(rows)
            live_masks.append(action_mask)

    if live_observations:
        tensors = entity_states_to_tensors(
            live_observations, device=device
        )
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                if mode == "v":
                    output = model(**tensors)
                    values = model.win_probability(output.win_logits)
                else:
                    actions, action_mask = _pad_action_features(
                        live_rows, live_masks, device=device
                    )
                    output = model(
                        **tensors,
                        action_features=actions,
                        action_mask=action_mask,
                    )
                    probabilities = torch.sigmoid(output.q_win_logits)
                    values = probabilities.masked_fill(
                        ~action_mask, -1.0
                    ).max(dim=1).values
            values = values.reshape(-1).detach().cpu().tolist()
        finally:
            model.train(was_training)
        if len(values) != len(live_observations):
            raise OnlineQError("value head returned an unexpected probe shape")
        for position, value in zip(live_positions, values):
            number = float(value)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise OnlineQError(
                    f"probe value target must be in [0, 1], got {number!r}"
                )
            targets[position] = number
            valid[position] = True

    return tuple(targets), tuple(valid)


def make_probe_win_scorer(
    model: EntityTransformer,
    vocab: EntityVocab,
    device: torch.device,
    *,
    mode: str = "v",
    skip_min_ante: int = 0,
) -> ProbeWinScorer:
    """Build a thread-safe probe target scorer over one frozen model."""

    lock = threading.Lock()

    def score(
        probes: Sequence[Mapping[str, Any]],
    ) -> tuple[tuple[float, ...], tuple[bool, ...]]:
        with lock:
            return score_probe_win_targets(
                model,
                probes,
                vocab=vocab,
                device=device,
                mode=mode,
                skip_min_ante=skip_min_ante,
            )

    return score


SelectAction = Callable[
    [Mapping[str, Any], EntityTokens, tuple[tuple[float, ...], ...], tuple[int, ...]],
    int,
]
SelectBuilder = Callable[[int | None, random.Random], SelectAction]


def collect_episode(
    *,
    vocab: EntityVocab,
    env_bin: Path,
    config: Path,
    seed: int | None,
    ante_cap: int,
    max_steps: int | None,
    deck: str,
    stake: str,
    reward_config: RewardConfig,
    select_action: SelectAction,
    hint_selector: Callable[[Mapping[str, Any]], HintChoice | None]
    | None = None,
    episode_timeout: float | None = None,
    fixture: Path | None = None,
    q_win_target_mode: str = "mc",
    probe_win_scorer: ProbeWinScorer | None = None,
    skip_min_ante: int = 0,
    deck_context_mode: str = "none",
) -> CollectedEpisode:
    """Run one shaped-reward episode and capture every visited decision."""

    if q_win_target_mode not in (
        "mc",
        "win-td",
        "win-td-event",
        "probe-v",
        "probe-q",
    ):
        raise ValueError(f"unsupported q_win target mode {q_win_target_mode!r}")
    if q_win_target_mode in ("probe-v", "probe-q") and probe_win_scorer is None:
        raise ValueError("probe q_win targets need a probe win scorer")

    pending: _PendingTransition | None = None
    transitions: list[Transition] = []
    hint_samples: list[HintSample] = []
    active_hint_index: int | None = None
    action_counter: Counter[str] = Counter()
    action_refs_total = 0
    action_refs_unresolved = 0
    secondary_refs_total = 0
    secondary_refs_unresolved = 0
    shop_active = False
    bought_jokers: Counter[str] = Counter()
    joker_buys = 0
    joker_sells = 0
    same_shop_joker_roundtrips = 0
    last_pre_blind: tuple[int, str] | None = None
    reward_state = _EpisodeReward(reward_config)
    episode_cleared = 0

    def record(transition: Transition) -> None:
        transitions.append(transition)

    def choose_intent(
        decision: Mapping[str, Any],
    ) -> Mapping[str, Any] | str | None:
        nonlocal active_hint_index
        if hint_selector is None:
            return None
        choice = hint_selector(decision)
        if choice is None:
            return None
        hint_samples.append(
            HintSample(
                observation=choice.observation,
                hint_index=choice.index,
                blind_ante=choice.ante,
                blind_name=choice.blind,
            )
        )
        active_hint_index = len(hint_samples) - 1
        return hint_payload(choice.index)

    def choose(
        decision: Mapping[str, Any],
        probe: Callable[[Sequence[int]], Sequence[Mapping[str, Any]]] | None = None,
    ) -> int:
        nonlocal pending, active_hint_index
        nonlocal action_refs_total, action_refs_unresolved
        nonlocal secondary_refs_total, secondary_refs_unresolved
        nonlocal shop_active, joker_buys, joker_sells
        nonlocal same_shop_joker_roundtrips, last_pre_blind
        nonlocal episode_cleared

        legal = _legal_actions(decision)
        positions = effective_legal_positions(
            decision, len(legal), skip_min_ante=skip_min_ante
        )
        observation = decision.get("observation")
        if not isinstance(observation, Mapping):
            raise EpisodeFailure("decision observation is not an object")
        cleared = cleared_through(observation, previous=episode_cleared)
        episode_cleared = cleared
        if deck_context_mode == "set_v1":
            version = observation.get("schema_version")
            if (
                isinstance(version, bool)
                or not isinstance(version, int)
                or version < 4
                or "deck_cards" not in observation
            ):
                raise EpisodeFailure(
                    "deck_context_mode 'set_v1' requires a jimbo-env that "
                    "emits observation schema 4 with deck_cards"
                )
        metrics = _step_metrics(observation)
        if metrics.stage == "pre_blind":
            next_blind = observation.get("next_blind")
            if isinstance(next_blind, str) and next_blind:
                last_pre_blind = (metrics.ante, next_blind)
        tokens = tokenize_observation(observation, vocab)
        encoded_actions = tuple(
            encode_action_with_refs(entry, observation, vocab)
            for entry in legal
        )
        rows = tuple(features for features, _refs in encoded_actions)
        action_refs = tuple(refs for _features, refs in encoded_actions)
        action_refs_total += len(action_refs)
        action_refs_unresolved += sum(
            1 for refs in action_refs if refs.unresolved > 0
        )
        secondary_refs_total += sum(
            len(refs.secondary) for refs in action_refs
        )
        secondary_refs_unresolved += sum(
            1
            for refs in action_refs
            for target in refs.secondary
            if target < 0
        )
        mask = _legal_mask(len(legal), positions)

        if active_hint_index is not None:
            sample = hint_samples[active_hint_index]
            current_blind = observation.get("blind")
            same_blind = (
                metrics.stage == "blind"
                and metrics.ante == sample.blind_ante
                and (sample.blind_name is None or current_blind == sample.blind_name)
            )
            if not same_blind:
                hint_samples[active_hint_index] = replace(
                    sample, blind_clear=True
                )
                active_hint_index = None

        q_win_targets: tuple[float, ...] | None = None
        q_win_target_mask: tuple[bool, ...] | None = None
        if q_win_target_mode in ("probe-v", "probe-q"):
            if probe is None:
                raise EpisodeFailure(
                    f"{q_win_target_mode} q_win targets need env probe support"
                )
            probes = probe(positions)
            if len(probes) != len(positions):
                raise EpisodeFailure(
                    f"probe response has {len(probes)} entries for "
                    f"{len(positions)} legal action(s)"
                )
            values, valid = probe_win_scorer(probes)
            if len(values) != len(positions) or len(valid) != len(positions):
                raise EpisodeFailure(  # pragma: no cover - scorer invariant
                    "probe win scorer returned the wrong number of targets"
                )
            full_targets = [0.0] * len(rows)
            full_mask = [False] * len(rows)
            for slot, position in enumerate(positions):
                entry = probes[slot]
                declared = entry.get("action_index")
                if declared != position:
                    raise EpisodeFailure(
                        f"probe {slot} declares action_index {declared!r}; "
                        f"expected {position}"
                    )
                full_targets[position] = float(values[slot])
                full_mask[position] = bool(valid[slot])
            q_win_targets = tuple(full_targets)
            q_win_target_mask = tuple(full_mask)

        chosen = select_action(
            {**decision, "cleared_through": cleared}, tokens, rows, positions
        )
        if (
            isinstance(chosen, bool)
            or not isinstance(chosen, int)
            or chosen not in positions
        ):
            raise EpisodeFailure(
                f"policy returned illegal action index {chosen!r}"
            )
        action_key = legal[chosen].get("key")
        kind = _action_kind(action_key)
        action_counter[f"{metrics.stage}/{kind}"] += 1

        if metrics.stage == "shop":
            if not shop_active:
                shop_active = True
                bought_jokers.clear()
        elif metrics.stage != "pack_open":
            # Opening a pack is part of the same shop visit; returning to the
            # shop must not reset the buy/sell round-trip tracker.
            shop_active = False
        if kind in ("buy_joker", "sell_joker"):
            def _slot_index(key: Any) -> int | None:
                if not isinstance(key, str):
                    return None
                parts = key.split(":")
                if len(parts) < 2:
                    return None
                try:
                    return int(parts[1])
                except ValueError:
                    return None

            slot = _slot_index(action_key)
            if kind == "buy_joker":
                joker_buys += 1
                shop = observation.get("shop")
                offers = (
                    shop.get("jokers")
                    if isinstance(shop, Mapping)
                    else None
                )
                if (
                    slot is not None
                    and isinstance(offers, Sequence)
                    and not isinstance(offers, (str, bytes, bytearray))
                    and 0 <= slot < len(offers)
                    and isinstance(offers[slot], Mapping)
                ):
                    offer_key = offers[slot].get("key")
                    if isinstance(offer_key, str) and offer_key:
                        bought_jokers[offer_key] += 1
            else:
                joker_sells += 1
                owned = observation.get("jokers")
                if (
                    slot is not None
                    and isinstance(owned, Sequence)
                    and not isinstance(owned, (str, bytes, bytearray))
                    and 0 <= slot < len(owned)
                    and isinstance(owned[slot], Mapping)
                ):
                    owned_joker = owned[slot]
                    owned_key = owned_joker.get("key")
                    hidden = bool(owned_joker.get("hidden", False))
                    if (
                        not hidden
                        and isinstance(owned_key, str)
                        and bought_jokers[owned_key] > 0
                    ):
                        bought_jokers[owned_key] -= 1
                        same_shop_joker_roundtrips += 1

        if pending is not None:
            reward = reward_state.compute(
                pending.metrics,
                metrics,
                done=False,
                win=False,
                final_ante=None,
            )
            record(
                pending.finalize(
                    reward=reward,
                    next_observation=tokens,
                    next_action_features=rows,
                    next_action_mask=mask,
                    next_action_refs=action_refs,
                    done=False,
                    cleared_through_after=cleared,
                    outcome_kind="none",
                )
            )

        step = decision.get("step")
        stage = decision.get("stage")
        pending = _PendingTransition(
            observation=tokens,
            metrics=metrics,
            action_features=rows,
            action_mask=mask,
            action_index=chosen,
            step=step if isinstance(step, int) and not isinstance(step, bool) else None,
            stage=stage if isinstance(stage, str) else metrics.stage,
            action_kind=kind,
            seed=seed,
            action_refs=action_refs,
            q_win_targets=q_win_targets,
            q_win_target_mask=q_win_target_mask,
            cleared_through_before=cleared,
        )
        return chosen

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
        supports_probes=q_win_target_mode in ("probe-v", "probe-q"),
        select_intent=choose_intent,
        episode_timeout=episode_timeout,
    )

    win = bool(result["win"])
    final_ante = int(result["final_ante"])
    truncated = result.get("end_reason") == "step_cap"
    win_mask = not truncated
    if active_hint_index is not None:
        sample = hint_samples[active_hint_index]
        hint_samples[active_hint_index] = replace(
            sample,
            blind_clear=None if truncated else bool(win),
        )
        active_hint_index = None
    if pending is not None:
        reward = reward_state.compute(
            pending.metrics,
            None,
            done=True,
            win=win,
            final_ante=final_ante,
        )
        if win:
            cleared_after = min(
                SURVIVAL_HORIZONS, max(episode_cleared, final_ante)
            )
            outcome_kind = "win"
        elif truncated:
            cleared_after = episode_cleared
            outcome_kind = "truncated"
        else:
            cleared_after = episode_cleared
            outcome_kind = "loss"
        record(
            pending.finalize(
                reward=reward,
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                next_action_refs=(),
                done=True,
                truncated=truncated,
                cleared_through_after=cleared_after,
                outcome_kind=outcome_kind,
            )
        )

    completed = tuple(
        replace(
            transition,
            win_target=None if truncated else win,
            win_mask=win_mask,
            final_ante=None if truncated else final_ante,
        )
        for transition in transitions
    )
    completed_hints = tuple(
        replace(
            sample,
            win_target=None if truncated else win,
            win_mask=win_mask,
        )
        for sample in hint_samples
    )
    final_money = (
        completed[-1].money
        if completed and completed[-1].money is not None
        else None
    )
    money_spent = sum(
        max(0.0, previous.money - following.money)
        for previous, following in zip(completed, completed[1:])
        if previous.stage == "shop"
        and previous.money is not None
        and following.money is not None
    )
    end_reason = result.get("end_reason")
    final_blind_ante: int | None = None
    final_blind: str | None = None
    final_blind_cleared: bool | None = None
    if last_pre_blind is not None and end_reason in ("win", "lose"):
        final_blind_ante, final_blind = last_pre_blind
        final_blind_cleared = end_reason == "win"
    return CollectedEpisode(
        result=result,
        transitions=completed,
        hint_samples=completed_hints,
        fixture=fixture,
        start_ante=_fixture_start_ante(fixture),
        action_counts=dict(sorted(action_counter.items())),
        action_refs_total=action_refs_total,
        action_refs_unresolved=action_refs_unresolved,
        secondary_refs_total=secondary_refs_total,
        secondary_refs_unresolved=secondary_refs_unresolved,
        final_money=final_money,
        money_spent=float(money_spent),
        joker_buys=joker_buys,
        joker_sells=joker_sells,
        same_shop_joker_roundtrips=same_shop_joker_roundtrips,
        final_blind_ante=final_blind_ante,
        final_blind=final_blind,
        final_blind_cleared=final_blind_cleared,
    )


def collect_batch(
    *,
    vocab: EntityVocab,
    env_bin: Path,
    config: Path,
    start_episode: int,
    count: int,
    seed_base: int,
    ante_cap: int,
    max_steps: int | None,
    deck: str,
    stake: str,
    reward_config: RewardConfig,
    select_builder: SelectBuilder,
    workers: int,
    episode_timeout: float | None,
    fixtures: Sequence[Path] | None = None,
    fixture_ratio: float = 0.0,
    hint_builder: Callable[
        [int | None, random.Random],
        Callable[[Mapping[str, Any]], HintChoice | None],
    ]
    | None = None,
    q_win_target_mode: str = "mc",
    probe_win_scorer: ProbeWinScorer | None = None,
    skip_min_ante: int = 0,
    deck_context_mode: str = "none",
) -> list[tuple[int, int, CollectedEpisode | None, Exception | None]]:
    """Collect independent episodes, optionally in parallel."""

    if count < 1 or workers < 1:
        raise ValueError("count and workers must be positive")
    if not 0.0 <= fixture_ratio <= 1.0:
        raise ValueError("fixture_ratio must be in [0, 1]")
    fixture_list = tuple(fixtures) if fixtures else ()

    def collect_one(
        index: int,
    ) -> tuple[int, int, CollectedEpisode | None, Exception | None]:
        seed = seed_base + index
        rng = random.Random(seed)
        fixture: Path | None = None
        if fixture_list and fixture_ratio > 0.0:
            if fixture_ratio >= 1.0:
                fixture = fixture_list[index % len(fixture_list)]
            elif rng.random() < fixture_ratio:
                fixture = rng.choice(fixture_list)
            if fixture is not None:
                seed = None
        try:
            select_action = select_builder(seed, rng)
            select_hint = (
                hint_builder(seed, rng) if hint_builder is not None else None
            )
            episode = collect_episode(
                vocab=vocab,
                env_bin=env_bin,
                config=config,
                seed=seed,
                ante_cap=ante_cap,
                max_steps=max_steps,
                deck=deck,
                stake=stake,
                reward_config=reward_config,
                select_action=select_action,
                hint_selector=select_hint,
                episode_timeout=episode_timeout,
                fixture=fixture,
                q_win_target_mode=q_win_target_mode,
                probe_win_scorer=probe_win_scorer,
                skip_min_ante=skip_min_ante,
                deck_context_mode=deck_context_mode,
            )
            recorded_seed = int(
                episode.result.get(
                    "seed",
                    seed if seed is not None else index,
                )
            )
            return index, recorded_seed, episode, None
        except Exception as error:  # noqa: BLE001 - per-episode failure
            return index, seed if seed is not None else index, None, error

    indices = list(range(start_episode, start_episode + count))
    if workers == 1 or count == 1:
        return [collect_one(index) for index in indices]

    with ThreadPoolExecutor(max_workers=min(workers, count)) as pool:
        futures = [pool.submit(collect_one, index) for index in indices]
        return [future.result() for future in futures]


# --- Q-return inference ------------------------------------------------------


def q_return_values(
    model: EntityTransformer,
    observation: EntityTokens,
    action_features: Sequence[Sequence[float]],
    *,
    device: torch.device,
    positions: Sequence[int] | None = None,
    references: Sequence[ActionEntityRefs] | None = None,
    amp_enabled: bool = False,
) -> list[float]:
    """Score action rows, masking rows outside the effective action set."""

    rows = tuple(tuple(row) for row in action_features)
    if not rows:
        raise ValueError("at least one action feature row is required")
    for row in rows:
        if len(row) != ACTION_FEATURE_DIM:
            raise ValueError(
                f"action feature dim {len(row)} != {ACTION_FEATURE_DIM}"
            )

    tensors = entity_states_to_tensors([observation], device=device)
    actions = torch.tensor([rows], dtype=torch.float32, device=device)
    action_mask = _scoring_action_mask(
        len(rows), positions, device=device
    )
    primary_refs, secondary_refs = _scoring_reference_tensors(
        model, references, device=device
    )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), _autocast(device, amp_enabled):
            output = model(
                **tensors,
                action_features=actions,
                action_mask=action_mask,
                action_primary_refs=primary_refs,
                action_secondary_refs=secondary_refs,
            )
    finally:
        model.train(was_training)
    values = output.q_return[0].float().detach().cpu().tolist()
    if not isinstance(values, list) or len(values) != len(rows):
        raise OnlineQError("q_return head returned an unexpected shape")
    return [float(value) for value in values]


def q_win_values(
    model: EntityTransformer,
    observation: EntityTokens,
    action_features: Sequence[Sequence[float]],
    *,
    device: torch.device,
    positions: Sequence[int] | None = None,
    references: Sequence[ActionEntityRefs] | None = None,
    amp_enabled: bool = False,
) -> list[float]:
    """Score action rows with q_win logits under the effective action mask."""

    rows = tuple(tuple(row) for row in action_features)
    if not rows:
        raise ValueError("at least one action feature row is required")
    for row in rows:
        if len(row) != ACTION_FEATURE_DIM:
            raise ValueError(
                f"action feature dim {len(row)} != {ACTION_FEATURE_DIM}"
            )

    tensors = entity_states_to_tensors([observation], device=device)
    actions = torch.tensor([rows], dtype=torch.float32, device=device)
    action_mask = _scoring_action_mask(
        len(rows), positions, device=device
    )
    primary_refs, secondary_refs = _scoring_reference_tensors(
        model, references, device=device
    )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), _autocast(device, amp_enabled):
            output = model(
                **tensors,
                action_features=actions,
                action_mask=action_mask,
                action_primary_refs=primary_refs,
                action_secondary_refs=secondary_refs,
            )
    finally:
        model.train(was_training)
    values = output.q_win_logits[0].float().detach().cpu().tolist()
    if not isinstance(values, list) or len(values) != len(rows):
        raise OnlineQError("q_win head returned an unexpected shape")
    return [float(value) for value in values]


def q_survival_values(
    model: EntityTransformer,
    observation: EntityTokens,
    action_features: Sequence[Sequence[float]],
    *,
    cleared: int,
    policy_weights: Sequence[float],
    device: torch.device,
    positions: Sequence[int] | None = None,
    references: Sequence[ActionEntityRefs] | None = None,
    amp_enabled: bool = False,
) -> list[float]:
    """Score action rows with the weighted multi-horizon survival head.

    Each row's score is ``sum_k sigmoid(logit_k) * w_k`` where ``w`` is the
    policy weight vector with already-cleared horizons zeroed and the rest
    renormalized. This is the single authoritative survival ranking primitive
    shared by collection, evaluation and live selection.
    """

    rows = tuple(tuple(row) for row in action_features)
    if not rows:
        raise ValueError("at least one action feature row is required")
    for row in rows:
        if len(row) != ACTION_FEATURE_DIM:
            raise ValueError(
                f"action feature dim {len(row)} != {ACTION_FEATURE_DIM}"
            )
    if getattr(model, "q_survival_head", None) is None:
        raise OnlineQError(
            "model has no q_survival_logits head; survival scoring requires "
            "a survival_v1 checkpoint"
        )
    weights = normalized_policy_weights(cleared, policy_weights)

    tensors = entity_states_to_tensors([observation], device=device)
    actions = torch.tensor([rows], dtype=torch.float32, device=device)
    action_mask = _scoring_action_mask(
        len(rows), positions, device=device
    )
    primary_refs, secondary_refs = _scoring_reference_tensors(
        model, references, device=device
    )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), _autocast(device, amp_enabled):
            output = model(
                **tensors,
                action_features=actions,
                action_mask=action_mask,
                action_primary_refs=primary_refs,
                action_secondary_refs=secondary_refs,
            )
            logits = getattr(output, "q_survival_logits", None)
            if logits is None:
                raise OnlineQError(
                    "model did not return q_survival_logits"
                )
            if (
                logits.dim() != 3
                or logits.shape[0] != 1
                or logits.shape[1] != len(rows)
                or logits.shape[2] != SURVIVAL_HORIZONS
            ):
                raise OnlineQError(
                    "q_survival head returned an unexpected shape "
                    f"{tuple(logits.shape)}"
                )
            probabilities = torch.sigmoid(logits[0].float())
            weight_tensor = torch.tensor(
                weights, dtype=torch.float32, device=probabilities.device
            )
            scores = (probabilities * weight_tensor).sum(dim=-1)
    finally:
        model.train(was_training)
    values = scores.detach().cpu().tolist()
    if not isinstance(values, list) or len(values) != len(rows):
        raise OnlineQError("q_survival head returned an unexpected shape")
    floats = [float(value) for value in values]
    if any(not math.isfinite(value) for value in floats):
        raise OnlineQError("q_survival head produced a non-finite score")
    return floats


@dataclass
class _InferenceRequest:
    tokens: EntityTokens
    action_features: tuple[tuple[float, ...], ...]
    positions: tuple[int, ...]
    references: tuple[ActionEntityRefs, ...] | None
    cleared: int
    q_head: str
    event: threading.Event = field(default_factory=threading.Event)
    values: list[float] | None = None
    error: BaseException | None = None


_INFERENCE_STOP = object()


class BatchedEntityScorer:
    """Batch macro-decision scoring across episode workers.

    Worker threads enqueue one decision request and block until a single
    inference thread has run a batched model forward. Requests are accumulated
    up to ``max_batch`` or ``wait_ms`` milliseconds, then scored together. The
    returned values are identical to the per-decision ``q_*_values`` paths for
    the same model and inputs, subject only to normal batched floating-point
    variation.
    """

    def __init__(
        self,
        model: EntityTransformer,
        device: torch.device,
        *,
        policy_weights: Sequence[float] = DEFAULT_POLICY_WEIGHTS,
        amp_enabled: bool = False,
        max_batch: int = 64,
        wait_ms: float = 2.0,
    ) -> None:
        if isinstance(max_batch, bool) or not isinstance(max_batch, int):
            raise TypeError("inference batch size must be an integer")
        if max_batch < 1:
            raise ValueError("inference batch size must be positive")
        if not math.isfinite(wait_ms) or wait_ms < 0.0:
            raise ValueError("inference batch wait must be finite and non-negative")
        self.model = model
        self.device = device
        self.policy_weights = tuple(float(value) for value in policy_weights)
        self.amp_enabled = bool(amp_enabled and device.type == "cuda")
        self.max_batch = max_batch
        self.wait_s = wait_ms / 1000.0
        self._queue: queue.Queue[Any] = queue.Queue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._requests = 0
        self._batches = 0
        self._max_observed_batch = 0
        self._thread = threading.Thread(
            target=self._loop,
            name="jimbo-batched-inference",
            daemon=True,
        )
        self._thread.start()

    def score(
        self,
        *,
        tokens: EntityTokens,
        action_features: Sequence[Sequence[float]],
        positions: Sequence[int],
        references: Sequence[ActionEntityRefs] | None,
        cleared: int,
        q_head: str,
    ) -> list[float]:
        """Score one decision through the shared batched forward."""

        if q_head not in ("return", "win", "survival"):
            raise ValueError(
                f"q_head must be 'return', 'win' or 'survival', got {q_head!r}"
            )
        rows = tuple(tuple(row) for row in action_features)
        active = tuple(int(position) for position in positions)
        request = _InferenceRequest(
            tokens=tokens,
            action_features=rows,
            positions=active,
            references=(
                tuple(references) if references is not None else None
            ),
            cleared=int(cleared),
            q_head=q_head,
        )
        with self._lock:
            if self._closed:
                raise OnlineQError("batched inference scorer is closed")
            self._requests += 1
        self._queue.put(request)
        if not request.event.wait(timeout=300.0):
            raise OnlineQError("batched inference request timed out")
        if request.error is not None:
            raise OnlineQError(
                f"batched inference failed: {request.error}"
            ) from request.error
        if request.values is None:  # pragma: no cover - inference invariant
            raise OnlineQError("batched inference returned no values")
        return request.values

    def _loop(self) -> None:
        while True:
            try:
                first = self._queue.get(timeout=0.5)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            if first is _INFERENCE_STOP:
                return
            batch = [first]
            if self.max_batch > 1 and self.wait_s > 0.0:
                deadline = time.monotonic() + self.wait_s
                while len(batch) < self.max_batch:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    try:
                        item = self._queue.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if item is _INFERENCE_STOP:
                        self._stop.set()
                        break
                    batch.append(item)
            else:
                while len(batch) < self.max_batch:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is _INFERENCE_STOP:
                        self._stop.set()
                        break
                    batch.append(item)
            self._run_batch(batch)

    def _run_batch(self, batch: Sequence[_InferenceRequest]) -> None:
        if not batch:
            return
        was_training = self.model.training
        try:
            self.model.eval()
            observations = [request.tokens for request in batch]
            masks = []
            for request in batch:
                active = set(request.positions)
                masks.append(
                    tuple(
                        index in active
                        for index in range(len(request.action_features))
                    )
                )
            state_tensors = entity_states_to_tensors(
                observations, device=self.device
            )
            actions, action_mask = _pad_action_features(
                [request.action_features for request in batch],
                masks,
                device=self.device,
            )
            primary_refs, secondary_refs = None, None
            if getattr(self.model.config, "action_link_mode", "none") != "none":
                references = []
                for request in batch:
                    if request.references is None:
                        raise OnlineQError(
                            "linked model needs action references for "
                            "batched inference"
                        )
                    references.append(request.references)
                primary_refs, secondary_refs = pad_action_references(
                    references,
                    secondary_slots=self.model.config.action_secondary_slots,
                    device=self.device,
                )
            with torch.no_grad(), _autocast(
                self.device, self.amp_enabled
            ):
                output = self.model(
                    **state_tensors,
                    action_features=actions,
                    action_mask=action_mask,
                    action_primary_refs=primary_refs,
                    action_secondary_refs=secondary_refs,
                )
            for index, request in enumerate(batch):
                count = len(request.action_features)
                if request.q_head == "survival":
                    logits = getattr(output, "q_survival_logits", None)
                    if logits is None:
                        raise OnlineQError(
                            "model did not return q_survival_logits"
                        )
                    probabilities = torch.sigmoid(
                        logits[index, :count].float()
                    )
                    weights = torch.tensor(
                        normalized_policy_weights(
                            request.cleared, self.policy_weights
                        ),
                        dtype=torch.float32,
                        device=probabilities.device,
                    )
                    scores = (probabilities * weights).sum(dim=-1)
                    request.values = [
                        float(value) for value in scores.detach().cpu().tolist()
                    ]
                elif request.q_head == "win":
                    rows_out = output.q_win_logits[index, :count]
                    request.values = [
                        float(value)
                        for value in rows_out.float().detach().cpu().tolist()
                    ]
                else:
                    rows_out = output.q_return[index, :count]
                    request.values = [
                        float(value)
                        for value in rows_out.float().detach().cpu().tolist()
                    ]
                if len(request.values) != count:
                    raise OnlineQError(
                        "batched inference returned an unexpected row count"
                    )
                if any(
                    not math.isfinite(value) for value in request.values
                ):
                    raise OnlineQError(
                        "batched inference returned a non-finite score"
                    )
        except BaseException as error:
            for request in batch:
                request.error = error
        finally:
            with self._lock:
                self._batches += 1
                self._max_observed_batch = max(
                    self._max_observed_batch, len(batch)
                )
            self.model.train(was_training)
            for request in batch:
                request.event.set()

    def stats(self) -> dict[str, float | int | bool]:
        with self._lock:
            mean_batch = (
                float(self._requests) / self._batches
                if self._batches
                else 0.0
            )
            return {
                "enabled": True,
                "requests": self._requests,
                "batches": self._batches,
                "mean_batch": mean_batch,
                "max_batch": self._max_observed_batch,
                "batch_limit": self.max_batch,
                "wait_ms": self.wait_s * 1000.0,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        self._queue.put(_INFERENCE_STOP)
        self._thread.join(timeout=2.0)
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is _INFERENCE_STOP:
                continue
            item.error = OnlineQError("batched inference scorer closed")
            item.event.set()

    def __enter__(self) -> "BatchedEntityScorer":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def hint_choice_scores(
    model: EntityTransformer,
    observation: EntityTokens,
    *,
    device: torch.device,
    clear_weight: float,
) -> list[float]:
    """Return win probability plus a low-weight blind-clear auxiliary."""

    if not math.isfinite(clear_weight) or clear_weight < 0.0:
        raise ValueError("clear_weight must be finite and non-negative")
    tensors = entity_states_to_tensors([observation], device=device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(**tensors)
            win = torch.sigmoid(output.hint_win_logits[0])
            clear = torch.sigmoid(output.hint_clear_logits[0])
            combined = win + clear_weight * clear
    finally:
        model.train(was_training)
    values = combined.detach().cpu().tolist()
    if not isinstance(values, list) or len(values) != HINT_COUNT:
        raise OnlineQError("hint heads returned an unexpected shape")
    return [float(value) for value in values]


def _action_kind(key: Any) -> str:
    if not isinstance(key, str) or not key:
        return "unknown"
    return key.split(":", 1)[0].lower()


class ActionCounts:
    """Thread-safe stage/action-type counts for the training exploration bonus."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[tuple[str, str], int] = {}

    def bonus(self, stage: str, kind: str) -> int:
        with self._lock:
            return self._counts.get((stage, kind), 0)

    def add(self, stage: str, kind: str) -> None:
        with self._lock:
            key = (stage, kind)
            self._counts[key] = self._counts.get(key, 0) + 1

    def load(self, snapshot: Mapping[str, Any]) -> None:
        with self._lock:
            self._counts.clear()
            for key, count in snapshot.items():
                if not isinstance(key, str) or "/" not in key:
                    continue
                stage, kind = key.split("/", 1)
                if isinstance(count, bool) or not isinstance(count, int):
                    continue
                self._counts[(stage, kind)] = count

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                f"{stage}/{kind}": count
                for (stage, kind), count in sorted(self._counts.items())
            }


def _public_micro_context(decision: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the public Micro planner estimates attached to a decision.

    Only belief-aware planner values are copied. No hand, deck, Joker, or
    future-draw identity is exposed by this helper.
    """

    raw = decision.get("micro_context")
    if not isinstance(raw, Mapping):
        observation = decision.get("observation")
        raw = (
            observation.get("micro_context")
            if isinstance(observation, Mapping)
            else None
        )
    if not isinstance(raw, Mapping):
        return None

    cleaned: dict[str, Any] = {}
    for section in ("current_blind", "last_blind"):
        value = raw.get(section)
        if not isinstance(value, Mapping):
            continue
        entry: dict[str, Any] = {}
        for key in ("p_clear", "expected_cash", "margin"):
            number = value.get(key)
            if (
                isinstance(number, (int, float))
                and not isinstance(number, bool)
                and math.isfinite(float(number))
            ):
                entry[key] = float(number)
        if section == "last_blind":
            cleared = value.get("cleared")
            if isinstance(cleared, bool):
                entry["cleared"] = cleared
            ante = value.get("ante")
            if isinstance(ante, int) and not isinstance(ante, bool):
                entry["ante"] = ante
            blind = value.get("blind")
            if isinstance(blind, str):
                entry["blind"] = blind
        if entry:
            cleaned[section] = entry
    return cleaned or None


def _item_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _item_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _owned_item(entry: Mapping[str, Any], kind: str) -> dict[str, Any] | None:
    hidden = bool(entry.get("hidden"))
    slot = _item_int(entry.get("order" if kind == "joker" else "index"))
    if slot is None:
        return None
    return {
        "slot": slot,
        "kind": kind,
        "key": "hidden" if hidden else entry.get("key"),
        "name": "hidden" if hidden else entry.get("name"),
        "hidden": hidden,
        "price": _item_float(entry.get("sell_value")),
        "rarity": None if hidden else entry.get("rarity"),
        "negative": bool(entry.get("negative")),
    }


def _offer_item(entry: Mapping[str, Any], kind: str) -> dict[str, Any] | None:
    slot = _item_int(entry.get("index"))
    if slot is None:
        return None
    return {
        "slot": slot,
        "kind": kind,
        "key": entry.get("key"),
        "name": entry.get("name"),
        "hidden": False,
        "price": _item_float(entry.get("effective_cost")),
    }


def _pack_item_kind(entry: Mapping[str, Any]) -> str:
    kind = entry.get("kind")
    if not isinstance(kind, str):
        return "pack_card"
    if kind in ("tarot", "planet", "spectral"):
        return "consumable"
    if kind in ("joker", "consumable", "playing_card", "voucher", "pack"):
        return kind
    return "pack_card"


def _public_items(
    observation: Mapping[str, Any],
    stage: str,
) -> dict[str, Any]:
    """Compact public item snapshot for one macro decision.

    Hidden owned Jokers are already anonymised by the observation layer.
    Shop and pack contents are face-up, so their names stay visible.
    """

    owned_jokers = [
        item
        for entry in observation.get("jokers") or []
        if isinstance(entry, Mapping)
        for item in [_owned_item(entry, "joker")]
        if item is not None
    ][:8]
    consumables = list(observation.get("consumables") or [])
    consumables.extend(observation.get("negative_consumables") or [])
    owned_consumables = [
        item
        for entry in consumables
        if isinstance(entry, Mapping)
        for item in [_owned_item(entry, "consumable")]
        if item is not None
    ][:8]

    shop = observation.get("shop")
    shop_map = shop if isinstance(shop, Mapping) else {}
    shop_items: dict[str, list[dict[str, Any]]] = {
        "shop_jokers": [],
        "shop_consumables": [],
        "shop_vouchers": [],
        "shop_packs": [],
        "shop_playing_cards": [],
    }
    if stage == "shop":
        for field, kind, target in (
            ("jokers", "joker", "shop_jokers"),
            ("consumables", "consumable", "shop_consumables"),
            ("vouchers", "voucher", "shop_vouchers"),
            ("packs", "pack", "shop_packs"),
            ("playing_cards", "playing_card", "shop_playing_cards"),
        ):
            shop_items[target] = [
                item
                for entry in shop_map.get(field) or []
                if isinstance(entry, Mapping)
                for item in [_offer_item(entry, kind)]
                if item is not None
            ][:8]

    pack_items: list[dict[str, Any]] = []
    pack = observation.get("open_pack")
    if isinstance(pack, Mapping):
        pack_items = [
            item
            for entry in pack.get("contents") or []
            if isinstance(entry, Mapping)
            for item in [_offer_item(entry, _pack_item_kind(entry))]
            if item is not None
        ][:8]

    return {
        "owned_jokers": owned_jokers,
        "owned_consumables": owned_consumables,
        **shop_items,
        "pack_items": pack_items,
    }


def _resolve_chosen_item(
    chosen_key: str | None,
    items: Mapping[str, Any],
) -> dict[str, Any] | None:
    if not isinstance(chosen_key, str) or ":" not in chosen_key:
        return None
    action, _, rest = chosen_key.partition(":")
    try:
        slot = int(rest.split(":", 1)[0])
    except (TypeError, ValueError):
        return None
    sources = {
        "buy_joker": ("buy", "joker", "shop_jokers"),
        "buy_consumable": ("buy", "consumable", "shop_consumables"),
        "buy_voucher": ("buy", "voucher", "shop_vouchers"),
        "buy_pack": ("buy", "pack", "shop_packs"),
        "buy_playing_card": ("buy", "playing_card", "shop_playing_cards"),
        "sell_joker": ("sell", "joker", "owned_jokers"),
        "sell_consumable": ("sell", "consumable", "owned_consumables"),
        "use_consumable": ("use", "consumable", "owned_consumables"),
        "pick_pack_card": ("pick", "pack_card", "pack_items"),
    }
    source = sources.get(action)
    if source is None:
        return None
    normalized, kind, field = source
    entries = items.get(field) or []
    match = next(
        (
            entry
            for entry in entries
            if isinstance(entry, Mapping) and entry.get("slot") == slot
        ),
        None,
    )
    if match is None:
        return {
            "action": normalized,
            "source": action,
            "kind": kind,
            "slot": slot,
            "key": None,
            "name": None,
            "price": None,
            "hidden": False,
        }
    matched_kind = match.get("kind")
    return {
        "action": normalized,
        "source": action,
        "kind": (
            matched_kind
            if action == "pick_pack_card" and isinstance(matched_kind, str)
            else kind
        ),
        "slot": slot,
        "key": match.get("key"),
        "name": match.get("name"),
        "price": match.get("price"),
        "hidden": bool(match.get("hidden")),
    }


def _public_deck_composition(
    composition: Mapping[str, Any],
) -> dict[str, Any]:
    """Compact public deck composition for one macro decision."""

    def counts(key: str) -> dict[str, int]:
        value = composition.get(key)
        if not isinstance(value, Mapping):
            return {}
        output: dict[str, int] = {}
        for name, count in value.items():
            if (
                isinstance(name, str)
                and isinstance(count, int)
                and not isinstance(count, bool)
                and count > 0
            ):
                output[name] = count
        return output

    total = composition.get("total")
    return {
        "total": (
            int(total)
            if isinstance(total, int) and not isinstance(total, bool)
            else 0
        ),
        "by_rank": counts("by_rank"),
        "by_suit": counts("by_suit"),
        "by_enhancement": counts("by_enhancement"),
        "by_edition": counts("by_edition"),
        "by_seal": counts("by_seal"),
    }


def _public_run_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    """Compact public run counters for one macro decision."""

    output: dict[str, Any] = {}
    for key in (
        "total_hands_played",
        "hands_played_this_round",
        "unused_discards",
        "rerolls_this_shop",
        "packs_skipped",
        "cards_sold",
        "jokers_sold",
        "cards_added",
        "cards_destroyed",
        "bosses_defeated",
        "tarots_used",
    ):
        value = stats.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            output[key] = value
    planets = stats.get("planets_used")
    if isinstance(planets, Sequence) and not isinstance(
        planets, (str, bytes, bytearray)
    ):
        output["planets_used"] = [
            str(name) for name in planets if isinstance(name, str)
        ][:20]
    return output


def _decision_event_payload(
    *,
    decision: Mapping[str, Any],
    legal: Sequence[Mapping[str, Any]],
    stage_key: str,
    ante: int,
    q_head: str,
    q_values: Sequence[float] | None,
    q_values_effective: Sequence[float] | None,
    chosen: int,
    greedy_index: int | None,
    exploration: bool,
    exploration_branch: str,
    epsilon: float,
    active_count: int,
    latency_ms: float,
) -> dict[str, Any]:
    """Build one public, additive decision event payload."""

    observation = decision.get("observation")
    obs: Mapping[str, Any] = observation if isinstance(observation, Mapping) else {}

    def number(key: str) -> float | int | None:
        value = obs.get(key)
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return value
        return None

    def text(key: str) -> str | None:
        value = obs.get(key)
        return value if isinstance(value, str) else None

    keys = [
        entry.get("key") if isinstance(entry.get("key"), str) else None
        for entry in legal
    ]
    chosen_key = keys[chosen] if 0 <= chosen < len(keys) else None
    step = decision.get("step")
    payload: dict[str, Any] = {
        "event": "decision",
        "step": step if isinstance(step, int) and not isinstance(step, bool) else None,
        "stage": stage_key,
        "ante": ante,
        "blind": text("blind"),
        "next_blind": text("next_blind"),
        "boss": (
            obs.get("boss")
            if isinstance(obs.get("boss"), (bool, str))
            else None
        ),
        "target": number("blind_target"),
        "score": number("score"),
        "score_ratio": number("score_ratio"),
        "money": number("money"),
        "hands_left": number("hands_left"),
        "discards_left": number("discards_left"),
        "legal_actions": keys,
        "legal_action_keys": keys,
        "legal_count": len(keys),
        "active_count": active_count,
        "q_head": q_head,
        "q_values": (
            [float(value) for value in q_values]
            if q_values is not None
            else None
        ),
        "q_values_effective": (
            [float(value) for value in q_values_effective]
            if q_values_effective is not None
            else None
        ),
        "chosen": chosen,
        "chosen_index": chosen,
        "chosen_key": chosen_key,
        "greedy_index": greedy_index,
        "exploration": bool(exploration),
        "exploration_branch": exploration_branch,
        "epsilon": float(epsilon),
        "latency_ms": float(latency_ms),
        "micro_context": _public_micro_context(decision),
    }
    last_score = number("last_score")
    if last_score is not None:
        payload["last_blind_score"] = last_score
    last_target = number("last_clear_target")
    if last_target is not None:
        payload["last_blind_target"] = last_target
    composition = obs.get("deck_composition")
    if stage_key == "pre_blind" and isinstance(composition, Mapping):
        payload["deck"] = _public_deck_composition(composition)
    run_stats = obs.get("run_stats")
    if stage_key == "pre_blind" and isinstance(run_stats, Mapping):
        payload["run_stats"] = _public_run_stats(run_stats)
    items = _public_items(obs, stage_key)
    payload.update(items)
    payload["chosen_item"] = _resolve_chosen_item(chosen_key, items)
    joker_count = len(items.get("owned_jokers") or [])
    consumable_count = len(items.get("owned_consumables") or [])
    joker_capacity = _as_int(obs.get("joker_slots"), 0)
    consumable_capacity = _as_int(obs.get("consumable_slots"), 0)
    payload["joker_count"] = joker_count
    payload["joker_capacity"] = joker_capacity
    payload["joker_free_slots"] = max(0, joker_capacity - joker_count)
    payload["consumable_count"] = consumable_count
    payload["consumable_capacity"] = consumable_capacity
    payload["consumable_free_slots"] = max(
        0, consumable_capacity - consumable_count
    )
    payload["hands_per_round"] = _as_int(obs.get("hands_per_round"), 0)
    payload["discards_per_round"] = _as_int(obs.get("discards_per_round"), 0)
    payload["selection_reason"] = (
        "forced"
        if active_count == 1
        else ("greedy" if chosen == greedy_index else "exploration")
    )
    payload["selected_is_greedy"] = chosen == greedy_index
    payload["sell_joker_candidates"] = sum(
        1
        for key in keys
        if isinstance(key, str) and key.startswith("sell_joker")
    )
    payload["sell_consumable_candidates"] = sum(
        1
        for key in keys
        if isinstance(key, str) and key.startswith("sell_consumable")
    )
    if q_values is not None and q_head == "win":
        probabilities = [
            1.0 / (1.0 + math.exp(-float(value)))
            for value in q_values
        ]
        if 0 <= chosen < len(probabilities):
            payload["chosen_probability"] = probabilities[chosen]
        sell_indices = [
            int(entry["index"])
            for entry in legal
            if isinstance(entry.get("index"), int)
            and _action_kind(entry.get("key")).startswith("sell_")
        ]
        non_sell_indices = [
            int(entry["index"])
            for entry in legal
            if isinstance(entry.get("index"), int)
            and not _action_kind(entry.get("key")).startswith("sell_")
        ]
        payload["has_non_sell"] = bool(non_sell_indices)
        if sell_indices:
            payload["best_sell_probability"] = max(
                probabilities[index]
                for index in sell_indices
                if 0 <= index < len(probabilities)
            )
        if non_sell_indices:
            payload["best_non_sell_probability"] = max(
                probabilities[index]
                for index in non_sell_indices
                if 0 <= index < len(probabilities)
            )
        if sell_indices and non_sell_indices:
            payload["sell_probability_gap"] = (
                payload["best_sell_probability"]
                - payload["best_non_sell_probability"]
            )
    return payload


def make_select_action(
    *,
    model: EntityTransformer,
    device: torch.device,
    epsilon: float,
    rng: random.Random,
    counts: ActionCounts,
    shop_explore: float,
    blind_explore: float,
    count_bonus: float,
    stage_epsilons: Mapping[str, float] | None = None,
    amp_enabled: bool = False,
    skip_min_ante: int = 0,
    q_head: str = "return",
    policy_weights: Sequence[float] = DEFAULT_POLICY_WEIGHTS,
    scorer: "BatchedEntityScorer | None" = None,
    on_select: Callable[[Mapping[str, Any]], None] | None = None,
) -> SelectAction:
    """Build one episode's exploration-aware macro-Q selector.

    ``on_select`` receives one additive telemetry payload per non-blind macro
    decision. Targeted shop/blind exploration omits Q values and reports
    ``exploration=True``. Callback failures never change action selection.
    """

    if q_head not in ("return", "win", "survival"):
        raise ValueError(
            f"q_head must be 'return', 'win' or 'survival', got {q_head!r}"
        )

    def select(
        decision: Mapping[str, Any],
        tokens: EntityTokens,
        rows: tuple[tuple[float, ...], ...],
        positions: tuple[int, ...],
    ) -> int:
        started = time.perf_counter()
        legal = _legal_actions(decision)
        if len(legal) != len(rows):
            raise EpisodeFailure("legal actions and encoded rows disagree")
        stage = decision.get("stage")
        stage_key = stage if isinstance(stage, str) else "unknown"
        decision_epsilon = (
            stage_epsilons.get(stage_key, epsilon)
            if stage_epsilons is not None
            else epsilon
        )
        kinds = [_action_kind(entry.get("key")) for entry in legal]

        ante = _as_int(decision.get("ante"), 1)
        active_positions = filter_effective_positions(
            stage=stage_key,
            ante=ante,
            legal=legal,
            positions=positions,
            skip_min_ante=skip_min_ante,
        )

        def report(
            *,
            q_values: Sequence[float] | None,
            q_values_effective: Sequence[float] | None,
            chosen: int,
            greedy_index: int | None,
            exploration: bool,
            branch: str,
        ) -> None:
            if on_select is None or stage_key == "blind":
                return
            try:
                payload = _decision_event_payload(
                    decision=decision,
                    legal=legal,
                    stage_key=stage_key,
                    ante=ante,
                    q_head=q_head,
                    q_values=q_values,
                    q_values_effective=q_values_effective,
                    chosen=chosen,
                    greedy_index=greedy_index,
                    exploration=exploration,
                    exploration_branch=branch,
                    epsilon=decision_epsilon,
                    active_count=len(active_positions),
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                )
                on_select(payload)
            except Exception:  # noqa: BLE001 - telemetry must not stop training
                pass

        if shop_explore > 0.0 and stage_key == "shop" and rng.random() < shop_explore:
            candidates = [
                position
                for position in active_positions
                if kinds[position] in ("sell_joker", "sell_consumable", "use_consumable")
            ]
            if candidates:
                chosen = rng.choice(candidates)
                counts.add(stage_key, kinds[chosen])
                report(
                    q_values=None,
                    q_values_effective=None,
                    chosen=chosen,
                    greedy_index=None,
                    exploration=True,
                    branch="shop_targeted",
                )
                return chosen

        if blind_explore > 0.0 and stage_key == "pre_blind" and rng.random() < blind_explore:
            candidates = [
                position
                for position in active_positions
                if kinds[position] == "skip_blind"
            ]
            if candidates:
                chosen = rng.choice(candidates)
                counts.add(stage_key, kinds[chosen])
                report(
                    q_values=None,
                    q_values_effective=None,
                    chosen=chosen,
                    greedy_index=None,
                    exploration=True,
                    branch="blind_targeted",
                )
                return chosen

        observation = decision.get("observation")
        observation_map = (
            observation if isinstance(observation, Mapping) else {}
        )
        declared_cleared = decision.get("cleared_through")
        if (
            isinstance(declared_cleared, int)
            and not isinstance(declared_cleared, bool)
            and 0 <= declared_cleared <= SURVIVAL_HORIZONS
        ):
            cleared = declared_cleared
        else:
            # Direct/test callers have no collection-supplied progression.
            cleared = cleared_through(observation_map)
        references = None
        if (
            getattr(model.config, "action_link_mode", "none")
            != "none"
        ):
            model_vocab = getattr(model, "entity_vocab", None)
            if not isinstance(model_vocab, EntityVocab):
                raise EpisodeFailure(
                    "linked model is missing its entity vocabulary"
                )
            references = tuple(
                resolve_action_refs(
                    entry, observation_map, model_vocab
                )
                for entry in legal
            )
        if scorer is not None:
            values = scorer.score(
                tokens=tokens,
                action_features=rows,
                positions=active_positions,
                references=references,
                cleared=cleared,
                q_head=q_head,
            )
        else:
            values = (
                q_survival_values(
                    model,
                    tokens,
                    rows,
                    cleared=cleared,
                    policy_weights=policy_weights,
                    device=device,
                    positions=active_positions,
                    references=references,
                    amp_enabled=amp_enabled,
                )
                if q_head == "survival"
                else q_win_values(
                    model,
                    tokens,
                    rows,
                    device=device,
                    positions=active_positions,
                    references=references,
                    amp_enabled=amp_enabled,
                )
                if q_head == "win"
                else q_return_values(
                    model,
                    tokens,
                    rows,
                    device=device,
                    positions=active_positions,
                    references=references,
                    amp_enabled=amp_enabled,
                )
            )
        model_values = [float(value) for value in values]
        if count_bonus > 0.0:
            values = list(values)
            for position in active_positions:
                bonus = count_bonus / math.sqrt(1.0 + counts.bonus(stage_key, kinds[position]))
                values[position] += bonus

        if len(active_positions) == 1:
            chosen = active_positions[0]
        else:
            chosen = epsilon_greedy_action(
                values,
                active_positions,
                epsilon=decision_epsilon,
                rng=rng,
            )
        if 0 <= chosen < len(kinds):
            counts.add(stage_key, kinds[chosen])
        greedy_index = max(active_positions, key=lambda item: values[item])
        report(
            q_values=model_values,
            q_values_effective=[float(value) for value in values],
            chosen=chosen,
            greedy_index=greedy_index,
            exploration=chosen != greedy_index,
            branch="epsilon" if chosen != greedy_index else "greedy",
        )
        return chosen

    return select


def make_hint_selector(
    *,
    model: EntityTransformer,
    device: torch.device,
    epsilon: float,
    clear_weight: float,
    rng: random.Random,
    force_random: bool = False,
) -> Callable[[Mapping[str, Any]], HintChoice | None]:
    """Build one episode's q_hint selector (blind decisions only)."""

    def select(decision: Mapping[str, Any]) -> HintChoice | None:
        stage = decision.get("stage")
        if stage != "blind":
            return None
        observation = decision.get("observation")
        if not isinstance(observation, Mapping):
            raise EpisodeFailure("blind decision observation is not an object")
        tokens = tokenize_observation(observation, model.entity_vocab)
        scores = hint_choice_scores(
            model, tokens, device=device, clear_weight=clear_weight
        )
        if force_random or (epsilon > 0.0 and rng.random() < epsilon):
            index = rng.randrange(HINT_COUNT)
        else:
            index = max(range(HINT_COUNT), key=lambda item: scores[item])
        blind = observation.get("blind")
        return HintChoice(
            index=index,
            observation=tokens,
            ante=_as_int(observation.get("ante"), 1),
            blind=blind if isinstance(blind, str) else None,
        )

    return select


# --- replay -----------------------------------------------------------------


class _Ring:
    """Fixed-size FIFO ring with O(1) append and sample access."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("ring capacity must be positive")
        self.capacity = capacity
        self._items: list[Transition | None] = [None] * capacity
        self._next = 0
        self.size = 0

    def add(self, item: Transition) -> None:
        self._items[self._next] = item
        self._next = (self._next + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count: int, rng: random.Random) -> list[Transition]:
        if count <= 0 or self.size == 0:
            return []
        indices = rng.choices(range(self.size), k=count)
        return [self._items[index] for index in indices if self._items[index] is not None]


class QReplay:
    """Replay with a stage-stratified share of shop transitions."""
    def __init__(self, capacity: int, *, shop_fraction: float = 0.35) -> None:
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        if not 0.0 <= shop_fraction <= 1.0:
            raise ValueError("shop fraction must be in [0, 1]")
        shop_capacity = max(1, int(capacity * shop_fraction))
        self.shop = _Ring(shop_capacity)
        self.other = _Ring(capacity - shop_capacity)
        self.shop_fraction = shop_fraction

    def add_many(self, transitions: Sequence[Transition]) -> None:
        for transition in transitions:
            if transition.stage == "shop":
                self.shop.add(transition)
            else:
                self.other.add(transition)

    def sample(self, batch_size: int, rng: random.Random) -> list[Transition]:
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        total = self.shop.size + self.other.size
        if total == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        if self.shop.size == 0:
            return self.other.sample(batch_size, rng)
        if self.other.size == 0:
            return self.shop.sample(batch_size, rng)

        shop_count = min(
            self.shop.size,
            max(1, int(batch_size * self.shop_fraction)),
        )
        other_count = batch_size - shop_count
        items = self.shop.sample(shop_count, rng) + self.other.sample(other_count, rng)
        if len(items) < batch_size:
            items += self.shop.sample(batch_size - len(items), rng)
        if len(items) < batch_size:
            items += self.other.sample(batch_size - len(items), rng)
        return items

    def __len__(self) -> int:
        return self.shop.size + self.other.size


def _largest_remainder(
    total: int,
    fractions: Mapping[str, float],
    order: Sequence[str],
) -> dict[str, int]:
    """Allocate ``total`` integer slots by stable largest-remainder rounding."""

    if total < 0:
        raise ValueError("total must be non-negative")
    raw = {name: float(total) * float(fractions[name]) for name in order}
    counts = {name: int(math.floor(raw[name])) for name in order}
    remainder = total - sum(counts.values())
    ranking = sorted(
        (name for name in order if raw[name] - counts[name] > 0.0),
        key=lambda name: (-(raw[name] - counts[name]), order.index(name)),
    )
    for name in ranking[:remainder]:
        counts[name] += 1
    return counts


class _IndexedReplayBucket:
    """Bounded FIFO bucket with O(1) indexed removal by row id."""

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("bucket capacity must be non-negative")
        self.capacity = capacity
        self._items: dict[int, Transition] = {}
        self._keys: list[int] = []
        self._key_positions: dict[int, int] = {}
        self._order: deque[int] = deque()

    def __len__(self) -> int:
        return len(self._items)

    def add(self, row_id: int, transition: Transition) -> list[int]:
        evicted: list[int] = []
        if self.capacity <= 0:
            return evicted
        self._items[row_id] = transition
        self._keys.append(row_id)
        self._key_positions[row_id] = len(self._keys) - 1
        self._order.append(row_id)
        while len(self._items) > self.capacity:
            old = self._order.popleft()
            if old in self._items:
                self.remove(old)
                evicted.append(old)
        return evicted

    def remove(self, row_id: int) -> Transition | None:
        transition = self._items.pop(row_id, None)
        if transition is None:
            return None
        position = self._key_positions.pop(row_id, None)
        if position is not None:
            last = self._keys[-1]
            if position != len(self._keys) - 1:
                self._keys[position] = last
                self._key_positions[last] = position
            self._keys.pop()
        return transition

    def compact_order(self) -> None:
        if len(self._order) > max(2 * len(self._items), 2 * self.capacity):
            self._order = deque(
                row_id
                for row_id in self._order
                if row_id in self._items
            )

    def sample(self, count: int, rng: random.Random) -> list[Transition]:
        if count <= 0 or not self._keys:
            return []
        if count <= len(self._keys):
            ids = rng.sample(self._keys, count)
        else:
            ids = rng.choices(self._keys, k=count)
        return [self._items[row_id] for row_id in ids]


class StratifiedReplay:
    """Per-hand replay with coherent episode-scoped eviction.

    Buckets: shop/pack, blind interventions, blind continues, and other. Every
    sampled row is tied to an episode id; ``remove_episode`` removes all live
    rows for an evicted episode without scanning the whole buffer.
    """

    BUCKET_ORDER: tuple[str, ...] = (
        "shop_pack",
        "blind_intervention",
        "blind_continue",
        "other",
    )

    def __init__(
        self,
        capacity: int,
        *,
        shop_fraction: float = 0.35,
        blind_intervention_fraction: float = 0.20,
        continue_fraction: float = 0.20,
    ) -> None:
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        fractions = {
            "shop_pack": float(shop_fraction),
            "blind_intervention": float(blind_intervention_fraction),
            "blind_continue": float(continue_fraction),
        }
        fractions["other"] = max(0.0, 1.0 - sum(fractions.values()))
        for name in self.BUCKET_ORDER:
            value = fractions[name]
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"replay fraction {name} must be non-negative")
        if sum(fractions.values()) > 1.0 + 1e-9:
            raise ValueError("replay fractions must sum to at most 1")
        enabled = [name for name in self.BUCKET_ORDER if fractions[name] > 0.0]
        if len(enabled) > capacity:
            raise ValueError(
                "replay capacity is too small for the enabled strata"
            )
        capacities = _largest_remainder(
            capacity, fractions, self.BUCKET_ORDER
        )
        self.fractions = fractions
        self._buckets = {
            name: _IndexedReplayBucket(capacities[name])
            for name in self.BUCKET_ORDER
        }
        self._by_episode: dict[int, set[int]] = {}
        self._row_bucket: dict[int, str] = {}
        self._row_episode: dict[int, int] = {}
        self._next_row_id = 0

    def _bucket_for(self, transition: Transition) -> str:
        stage = transition.stage
        if stage in ("shop", "pack_open"):
            return "shop_pack"
        if stage == "blind":
            kind = transition.action_kind
            if not isinstance(kind, str) or not kind or kind == "unknown":
                raise ValueError(
                    "per_hand replay requires a known blind action kind"
                )
            if kind == "continue_blind":
                return "blind_continue"
            return "blind_intervention"
        return "other"

    def add_many(self, transitions: Sequence[Transition]) -> None:
        for transition in transitions:
            bucket_name = self._bucket_for(transition)
            bucket = self._buckets[bucket_name]
            if bucket.capacity <= 0:
                continue
            row_id = self._next_row_id
            self._next_row_id += 1
            self._row_bucket[row_id] = bucket_name
            episode_id = transition.episode_id
            if episode_id is not None:
                self._by_episode.setdefault(episode_id, set()).add(row_id)
                self._row_episode[row_id] = episode_id
            evicted = bucket.add(row_id, transition)
            for old_row in evicted:
                self._forget_row(old_row)

    def _forget_row(self, row_id: int) -> None:
        self._row_bucket.pop(row_id, None)
        episode_id = self._row_episode.pop(row_id, None)
        if episode_id is None:
            return
        rows = self._by_episode.get(episode_id)
        if rows is None:
            return
        rows.discard(row_id)
        if not rows:
            self._by_episode.pop(episode_id, None)

    def remove_episode(self, episode_id: int) -> None:
        for row_id in tuple(self._by_episode.pop(episode_id, ())):
            self._row_episode.pop(row_id, None)
            bucket_name = self._row_bucket.pop(row_id, None)
            if bucket_name is not None:
                self._buckets[bucket_name].remove(row_id)
        for bucket in self._buckets.values():
            bucket.compact_order()

    def live_counts(self) -> dict[str, int]:
        return {
            name: len(bucket) for name, bucket in self._buckets.items()
        }

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._buckets.values())

    def sample(self, batch_size: int, rng: random.Random) -> list[Transition]:
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        total_live = len(self)
        if total_live == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        desired = _largest_remainder(
            batch_size, self.fractions, self.BUCKET_ORDER
        )
        counts = {
            name: min(desired[name], len(self._buckets[name]))
            for name in self.BUCKET_ORDER
        }
        remaining = batch_size - sum(counts.values())
        while remaining > 0:
            progressed = False
            for name in self.BUCKET_ORDER:
                if remaining <= 0:
                    break
                if counts[name] < len(self._buckets[name]):
                    counts[name] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
        items: list[Transition] = []
        for name in self.BUCKET_ORDER:
            if counts[name] > 0:
                items.extend(self._buckets[name].sample(counts[name], rng))
        if len(items) < batch_size:
            all_items = [
                transition
                for bucket in self._buckets.values()
                for transition in bucket._items.values()
            ]
            if all_items:
                items.extend(
                    rng.choices(all_items, k=batch_size - len(items))
                )
        return items


class EpisodeReplay:
    """Bounded episode-reference cache for n-step win-TD targets.

    Episodes hold references to the same ``Transition`` objects stored in the
    single-step replay. Eviction keeps both the episode count and the total
    referenced transition count bounded.
    """

    def __init__(
        self,
        *,
        max_episodes: int,
        max_transitions: int,
    ) -> None:
        if max_episodes < 1 or max_transitions < 1:
            raise ValueError("episode replay capacities must be positive")
        self.max_episodes = max_episodes
        self.max_transitions = max_transitions
        self._episodes: deque[tuple[int, tuple[Transition, ...]]] = deque()
        self._by_id: dict[int, tuple[Transition, ...]] = {}
        self._transitions = 0

    def add(
        self,
        episode_id: int,
        transitions: Sequence[Transition],
    ) -> tuple[int, ...]:
        if not transitions:
            return ()
        evicted: list[int] = []
        episode = tuple(transitions)
        existing = self._by_id.pop(episode_id, None)
        if existing is not None:
            evicted.append(episode_id)
            self._transitions -= len(existing)
            self._episodes = deque(
                item for item in self._episodes if item[0] != episode_id
            )
        self._episodes.append((episode_id, episode))
        self._by_id[episode_id] = episode
        self._transitions += len(episode)
        while self._episodes and (
            self._transitions > self.max_transitions
            or len(self._episodes) > self.max_episodes
        ):
            old_id, old_episode = self._episodes.popleft()
            if self._by_id.get(old_id) is old_episode:
                self._by_id.pop(old_id, None)
                evicted.append(old_id)
            self._transitions -= len(old_episode)
        return tuple(dict.fromkeys(evicted))

    def episode(self, episode_id: int) -> tuple[Transition, ...] | None:
        return self._by_id.get(episode_id)

    def __len__(self) -> int:
        return self._transitions

    @property
    def episode_count(self) -> int:
        return len(self._episodes)


class HintReplay:
    """FIFO replay of (state, hint, win) samples."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("hint replay capacity must be positive")
        self.capacity = capacity
        self._items: deque[HintSample] = deque(maxlen=capacity)

    def add_many(self, samples: Sequence[HintSample]) -> None:
        self._items.extend(samples)

    def sample(
        self, batch_size: int, rng: random.Random
    ) -> list[HintSample]:
        if batch_size < 1:
            raise ValueError("hint batch size must be positive")
        if not self._items:
            raise ValueError("cannot sample from an empty hint replay")
        return rng.choices(list(self._items), k=batch_size)

    def __len__(self) -> int:
        return len(self._items)


# --- learning ---------------------------------------------------------------


def _pad_action_features(
    rows: Sequence[tuple[tuple[float, ...], ...]],
    masks: Sequence[tuple[bool, ...]],
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    if len(rows) != len(masks):
        raise ValueError("action row and mask batches disagree")
    count = len(rows)
    max_actions = max((len(item) for item in rows), default=0)
    features = torch.zeros(
        (count, max_actions, ACTION_FEATURE_DIM), dtype=torch.float32
    )
    action_mask = torch.zeros((count, max_actions), dtype=torch.bool)
    for index, (item, mask) in enumerate(zip(rows, masks)):
        if len(item) != len(mask):
            raise ValueError(f"action rows/mask disagree for batch item {index}")
        if item:
            features[index, : len(item)] = torch.tensor(
                item, dtype=torch.float32
            )
            action_mask[index, : len(mask)] = torch.tensor(
                mask, dtype=torch.bool
            )
    return features.to(device), action_mask.to(device)


def _average_ranks(values: Sequence[float]) -> list[float]:
    """One-based ranks with ties receiving their average rank."""

    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def _spearman_rank_correlation(
    predicted: Sequence[float],
    targets: Sequence[float],
) -> float | None:
    """Per-state Spearman rho; constants make the correlation undefined."""

    if len(predicted) != len(targets) or len(predicted) < 2:
        return None
    predicted_ranks = _average_ranks(predicted)
    target_ranks = _average_ranks(targets)
    count = len(predicted_ranks)
    predicted_mean = sum(predicted_ranks) / count
    target_mean = sum(target_ranks) / count
    predicted_var = sum(
        (rank - predicted_mean) ** 2 for rank in predicted_ranks
    )
    target_var = sum((rank - target_mean) ** 2 for rank in target_ranks)
    if predicted_var <= 1e-12 or target_var <= 1e-12:
        return None
    covariance = sum(
        (predicted_rank - predicted_mean) * (target_rank - target_mean)
        for predicted_rank, target_rank in zip(
            predicted_ranks, target_ranks
        )
    )
    return max(
        -1.0,
        min(1.0, covariance / math.sqrt(predicted_var * target_var)),
    )


def q_win_ranking_metrics(
    predicted_rows: Sequence[Sequence[float]],
    target_rows: Sequence[Sequence[float]],
    mask_rows: Sequence[Sequence[bool]],
) -> dict[str, float]:
    """Summarise per-state q_win action ranking against probe targets.

    Only states with at least two target-labelled legal actions contribute.
    Predicted margins and spreads use q_win probabilities; the target margins
    and spread use probe target probabilities. Top-1 is tie-aware, and the
    rank correlation uses average ranks, skipping constant rows.
    """

    if not (
        len(predicted_rows) == len(target_rows) == len(mask_rows)
    ):
        raise ValueError("predicted, target, and mask rows disagree")

    state_count = 0
    predicted_margin_total = 0.0
    target_margin_total = 0.0
    target_spread_total = 0.0
    top1_total = 0.0
    regret_total = 0.0
    rank_corr_total = 0.0
    rank_corr_count = 0

    for predicted, targets, mask in zip(
        predicted_rows, target_rows, mask_rows
    ):
        if not (
            len(predicted) == len(targets) == len(mask)
        ):
            raise ValueError("predicted, target, and mask entries disagree")
        valid = [
            index
            for index, keep in enumerate(mask)
            if keep
        ]
        if len(valid) < 2:
            continue
        predicted_values = [float(predicted[index]) for index in valid]
        target_values = [float(targets[index]) for index in valid]

        predicted_sorted = sorted(predicted_values, reverse=True)
        target_sorted = sorted(target_values, reverse=True)
        predicted_margin_total += (
            predicted_sorted[0] - predicted_sorted[1]
        )
        target_margin_total += target_sorted[0] - target_sorted[1]
        target_spread_total += target_sorted[0] - target_sorted[-1]

        predicted_best = max(
            range(len(predicted_values)),
            key=lambda index: predicted_values[index],
        )
        target_best = max(target_values)
        top1_total += (
            1.0 if target_values[predicted_best] >= target_best - 1e-6 else 0.0
        )
        regret_total += max(
            0.0, target_best - target_values[predicted_best]
        )

        correlation = _spearman_rank_correlation(
            predicted_values, target_values
        )
        if correlation is not None:
            rank_corr_total += correlation
            rank_corr_count += 1
        state_count += 1

    if state_count == 0:
        return {}
    result = {
        "q_win_predicted_best_minus_second": (
            predicted_margin_total / state_count
        ),
        "q_win_target_best_minus_second": (
            target_margin_total / state_count
        ),
        "q_win_target_spread": target_spread_total / state_count,
        "q_win_top1_accuracy": top1_total / state_count,
        "q_win_action_regret": regret_total / state_count,
        "q_win_rank_states": float(state_count),
    }
    if rank_corr_count:
        result["q_win_action_rank_correlation"] = (
            rank_corr_total / rank_corr_count
        )
        result["q_win_rank_corr_states"] = float(rank_corr_count)
    return result


def q_win_ranking_diagnostics(
    model: EntityTransformer,
    transitions: Sequence[Transition],
    *,
    device: torch.device,
) -> dict[str, float]:
    """Score one collected episode's probe states for q_win ranking metrics."""

    rows = [
        transition
        for transition in transitions
        if transition.q_win_targets is not None
        and transition.q_win_target_mask is not None
    ]
    if not rows:
        return {}

    state_tensors = entity_states_to_tensors(
        [transition.observation for transition in rows], device=device
    )
    actions, action_mask = _pad_action_features(
        [transition.action_features for transition in rows],
        [transition.action_mask for transition in rows],
        device=device,
    )
    primary_refs, secondary_refs = _action_reference_tensors(
        model,
        rows,
        attribute="action_refs",
        device=device,
    )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(
                **state_tensors,
                action_features=actions,
                action_mask=action_mask,
                action_primary_refs=primary_refs,
                action_secondary_refs=secondary_refs,
            )
            probabilities = torch.sigmoid(output.q_win_logits)
        probability_rows = probabilities.detach().cpu().tolist()
    finally:
        model.train(was_training)

    predicted_rows: list[Sequence[float]] = []
    target_rows: list[Sequence[float]] = []
    mask_rows: list[Sequence[bool]] = []
    for row, transition in zip(probability_rows, rows):
        targets = transition.q_win_targets
        target_mask = transition.q_win_target_mask
        if targets is None or target_mask is None:  # pragma: no cover
            continue
        count = len(targets)
        predicted_rows.append(row[:count])
        target_rows.append(targets)
        mask_rows.append(
            tuple(
                bool(target_mask[index]) and bool(transition.action_mask[index])
                for index in range(count)
            )
        )
    return q_win_ranking_metrics(predicted_rows, target_rows, mask_rows)


def _autocast(device: torch.device, enabled: bool) -> Any:
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=enabled,
    )


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _q_win_rows(
    model: EntityTransformer,
    transitions: Sequence[Transition],
    *,
    use_next: bool,
    device: torch.device,
    chunk_size: int = 256,
    amp_enabled: bool = False,
) -> list[list[float] | None]:
    """Score a list of transition states with q_win, in bounded chunks."""

    if not transitions:
        return []
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    result: list[list[float] | None] = [None] * len(transitions)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(transitions), chunk_size):
                chunk = transitions[start : start + chunk_size]
                observations: list[EntityTokens] = []
                action_rows: list[tuple[tuple[float, ...], ...]] = []
                action_masks: list[tuple[bool, ...]] = []
                valid_transitions: list[Transition] = []
                valid_locals: list[int] = []
                for local, transition in enumerate(chunk):
                    if use_next:
                        observation = transition.next_observation
                        rows = transition.next_action_features
                        mask = transition.next_action_mask
                    else:
                        observation = transition.observation
                        rows = transition.action_features
                        mask = transition.action_mask
                    if observation is None or not rows:
                        continue
                    observations.append(observation)
                    action_rows.append(rows)
                    action_masks.append(mask)
                    valid_transitions.append(transition)
                    valid_locals.append(local)
                if not observations:
                    continue
                state_tensors = entity_states_to_tensors(
                    observations, device=device
                )
                actions, action_mask = _pad_action_features(
                    action_rows, action_masks, device=device
                )
                primary_refs, secondary_refs = _action_reference_tensors(
                    model,
                    valid_transitions,
                    attribute=(
                        "next_action_refs" if use_next else "action_refs"
                    ),
                    device=device,
                )
                with _autocast(device, amp_enabled):
                    output = model(
                        **state_tensors,
                        action_features=actions,
                        action_mask=action_mask,
                        action_primary_refs=primary_refs,
                        action_secondary_refs=secondary_refs,
                    )
                rows_output = (
                    output.q_win_logits.float().detach().cpu().tolist()
                )
                for local, rows in zip(valid_locals, rows_output):
                    result[start + local] = [float(value) for value in rows]
    finally:
        model.train(was_training)
    return result


def _q_survival_rows(
    model: EntityTransformer,
    transitions: Sequence[Transition],
    *,
    use_next: bool,
    device: torch.device,
    chunk_size: int = 256,
    amp_enabled: bool = False,
) -> list[list[list[float]] | None]:
    """Score transition states with the multi-horizon survival head.

    Mirrors :func:`_q_win_rows`: bounded chunks, immutable state tensor caching
    through ``entity_states_to_tensors``, no-grad eval inference, and the
    original train/eval mode restored afterwards. Each non-missing entry is an
    ``[A][8]`` list of raw survival logits.
    """

    if not transitions:
        return []
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    result: list[list[list[float]] | None] = [None] * len(transitions)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(transitions), chunk_size):
                chunk = transitions[start : start + chunk_size]
                observations: list[EntityTokens] = []
                action_rows: list[tuple[tuple[float, ...], ...]] = []
                action_masks: list[tuple[bool, ...]] = []
                valid_transitions: list[Transition] = []
                valid_locals: list[int] = []
                for local, transition in enumerate(chunk):
                    if use_next:
                        observation = transition.next_observation
                        rows = transition.next_action_features
                        mask = transition.next_action_mask
                    else:
                        observation = transition.observation
                        rows = transition.action_features
                        mask = transition.action_mask
                    if observation is None or not rows:
                        continue
                    observations.append(observation)
                    action_rows.append(rows)
                    action_masks.append(mask)
                    valid_transitions.append(transition)
                    valid_locals.append(local)
                if not observations:
                    continue
                state_tensors = entity_states_to_tensors(
                    observations, device=device
                )
                actions, action_mask = _pad_action_features(
                    action_rows, action_masks, device=device
                )
                primary_refs, secondary_refs = _action_reference_tensors(
                    model,
                    valid_transitions,
                    attribute=(
                        "next_action_refs" if use_next else "action_refs"
                    ),
                    device=device,
                )
                with _autocast(device, amp_enabled):
                    output = model(
                        **state_tensors,
                        action_features=actions,
                        action_mask=action_mask,
                        action_primary_refs=primary_refs,
                        action_secondary_refs=secondary_refs,
                    )
                logits = getattr(output, "q_survival_logits", None)
                if logits is None:
                    raise OnlineQError(
                        "model did not return q_survival_logits"
                    )
                if (
                    logits.dim() != 3
                    or logits.shape[0] != len(observations)
                    or logits.shape[1] != int(action_mask.shape[1])
                    or logits.shape[2] != SURVIVAL_HORIZONS
                ):
                    raise OnlineQError(
                        "q_survival head returned an unexpected shape "
                        f"{tuple(logits.shape)}"
                    )
                rows_output = logits.float().detach().cpu().tolist()
                for local, rows in zip(valid_locals, rows_output):
                    if not rows or any(
                        len(row) != SURVIVAL_HORIZONS for row in rows
                    ):
                        raise OnlineQError(
                            "q_survival head returned an unexpected shape"
                        )
                    result[start + local] = [
                        [float(value) for value in row] for row in rows
                    ]
    finally:
        model.train(was_training)
    return result


def _win_bootstrap_probabilities(
    model: EntityTransformer,
    target_model: EntityTransformer,
    transitions: Sequence[Transition],
    *,
    use_next: bool,
    device: torch.device,
    amp_enabled: bool = False,
) -> list[float | None]:
    """Bootstrap win probabilities from the selected successor states."""

    online_rows = _q_win_rows(
        model,
        transitions,
        use_next=use_next,
        device=device,
        amp_enabled=amp_enabled,
    )
    target_rows = _q_win_rows(
        target_model,
        transitions,
        use_next=use_next,
        device=device,
        amp_enabled=amp_enabled,
    )
    probabilities: list[float | None] = []
    for transition, online, target in zip(
        transitions, online_rows, target_rows
    ):
        if online is None or target is None:
            probabilities.append(None)
            continue
        mask = (
            transition.next_action_mask
            if use_next
            else transition.action_mask
        )
        positions = [index for index, valid in enumerate(mask) if valid]
        if not positions or len(online) < len(mask) or len(target) < len(mask):
            probabilities.append(None)
            continue
        best = max(positions, key=lambda position: online[position])
        value = target[best]
        if not math.isfinite(value):
            probabilities.append(None)
        else:
            probabilities.append(_sigmoid(value))
    return probabilities


def _blind_event_boundary(
    stage: str | None,
    next_stage: str | None,
    kind: str,
) -> bool:
    """Whether a transition crosses a blind boundary of the requested kind."""

    if kind not in ("boundary", "exit"):
        raise ValueError(f"unknown win-td event kind {kind!r}")
    if stage == "blind" and next_stage != "blind":
        return True
    if kind == "boundary" and stage == "pre_blind" and next_stage == "blind":
        return True
    return False


def _event_state_key(
    transition: Transition,
    *,
    use_next: bool,
) -> tuple[Any, ...] | None:
    """Stable identity for a current or successor decision state."""

    episode_id = transition.episode_id
    position = transition.episode_position
    if episode_id is not None and position is not None:
        # The successor of transition p is the current state of transition p+1.
        return (
            "episode",
            episode_id,
            position + (1 if use_next else 0),
        )
    observation = (
        transition.next_observation
        if use_next
        else transition.observation
    )
    if observation is None:
        return None
    rows = (
        transition.next_action_features
        if use_next
        else transition.action_features
    )
    return ("object", id(observation), id(rows), bool(use_next))


def _watkins_cut_needed(
    candidate: Transition,
    rows: list[float] | None,
    tolerance: float,
) -> bool:
    """Whether the behavior action at this candidate is non-greedy."""

    if rows is None or not candidate.action_mask:
        return False
    positions = [
        position
        for position, enabled in enumerate(candidate.action_mask)
        if enabled
    ]
    action_index = candidate.action_index
    if (
        not positions
        or not 0 <= action_index < len(rows)
        or action_index not in positions
    ):
        return False
    try:
        actual = float(rows[action_index])
        best = max(float(rows[position]) for position in positions)
    except (IndexError, TypeError, ValueError):
        return False
    return (
        math.isfinite(actual)
        and math.isfinite(best)
        and actual < best - tolerance
    )


@dataclass(frozen=True)
class _WinEventPlan:
    index: int
    start: int
    status: str
    terminal_target: float | None = None
    boundary_position: int | None = None
    steps: int = 0
    events: int = 0
    cut_position: int | None = None


def compute_win_event_targets(
    model: EntityTransformer,
    target_model: EntityTransformer,
    batch: Sequence[Transition],
    episodes: EpisodeReplay,
    *,
    event_count: int = 1,
    max_steps: int = 64,
    event_kind: str = "boundary",
    cut_nongreedy: str = "watkins",
    cut_tolerance: float = 1e-6,
    amp_enabled: bool = False,
    device: torch.device,
) -> tuple[tuple[float, ...], tuple[bool, ...], int, dict[str, float]]:
    """Compute bounded blind-event win-TD targets.

    A target crosses ``event_count`` public blind boundaries (entry, exit, or
    both, per ``event_kind``), bounded by ``max_steps`` actual transitions.
    Genuine terminals contribute 1/0; truncation, missing references, and
    horizon overflow mask the sample. With ``cut_nongreedy="watkins"``, the
    first intervening behavior action that is non-greedy under the current
    online network is cut before consumption and the target bootstraps from its
    decision state. The sampled starting action itself is never cut.
    """

    if event_count < 1:
        raise ValueError("event_count must be at least 1")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if cut_nongreedy not in ("off", "watkins"):
        raise ValueError(
            f"unknown nongreedy cut mode {cut_nongreedy!r}"
        )
    if not math.isfinite(cut_tolerance) or cut_tolerance < 0.0:
        raise ValueError("cut_tolerance must be finite and non-negative")

    count = len(batch)
    targets = [0.0] * count
    valid = [False] * count
    missing_episodes = 0
    plans: list[_WinEventPlan] = []
    terminal_plans = 0
    boundary_plans = 0
    cut_plans = 0
    cap_plans = 0
    end_plans = 0
    step_values: list[float] = []
    event_values: list[float] = []
    candidate_keys_by_plan: dict[int, list[tuple[Any, ...]]] = {}
    candidate_by_key: dict[tuple[Any, ...], Transition] = {}
    candidate_scanned = 0
    singleton_candidates_skipped = 0

    for index, transition in enumerate(batch):
        if (
            transition.episode_id is None
            or transition.episode_position is None
        ):
            missing_episodes += 1
            continue
        episode = episodes.episode(transition.episode_id)
        if episode is None:
            missing_episodes += 1
            continue
        position = transition.episode_position
        if position < 0 or position >= len(episode):
            missing_episodes += 1
            continue

        limit = min(position + max_steps, len(episode))
        status = "cap" if limit < len(episode) else "end"
        boundary_position: int | None = None
        terminal_target: float | None = None
        steps = 0
        events = 0
        for window_position in range(position, limit):
            candidate = episode[window_position]
            steps = window_position - position + 1
            if candidate.truncated:
                status = "truncated"
                break
            if candidate.done:
                if candidate.win_target is None:
                    status = "masked_terminal"
                else:
                    terminal_target = 1.0 if candidate.win_target else 0.0
                    status = "terminal"
                break
            next_stage = (
                episode[window_position + 1].stage
                if window_position + 1 < len(episode)
                else None
            )
            if _blind_event_boundary(
                candidate.stage, next_stage, event_kind
            ):
                events += 1
                if events >= event_count:
                    boundary_position = window_position
                    status = "boundary"
                    break
        plan = _WinEventPlan(
            index=index,
            start=position,
            status=status,
            terminal_target=terminal_target,
            boundary_position=boundary_position,
            steps=steps,
            events=events,
        )
        plans.append(plan)
        step_values.append(float(steps))
        event_values.append(float(events))
        if status == "terminal":
            terminal_plans += 1
            assert terminal_target is not None
            targets[index] = terminal_target
            valid[index] = True
        elif status == "boundary":
            boundary_plans += 1
            if cut_nongreedy == "watkins" and boundary_position is not None:
                seen_keys: set[tuple[Any, ...]] = set()
                for candidate_position in range(
                    position + 1, boundary_position + 1
                ):
                    candidate_scanned += 1
                    candidate = episode[candidate_position]
                    effective_count = sum(
                        1 for enabled in candidate.action_mask if enabled
                    )
                    if effective_count <= 1:
                        # No alternative action exists, so this state can
                        # never trigger a non-greedy Watkins cut.
                        singleton_candidates_skipped += 1
                        continue
                    key = _event_state_key(candidate, use_next=False)
                    if key is None or key in seen_keys:
                        continue
                    seen_keys.add(key)
                    candidate_by_key.setdefault(key, candidate)
                    candidate_keys_by_plan.setdefault(
                        plan.index, []
                    ).append(key)
        elif status == "cap":
            cap_plans += 1
        elif status in ("truncated", "masked_terminal", "end"):
            end_plans += 1

    candidate_online: dict[tuple[Any, ...], list[float] | None] = {}
    if candidate_by_key:
        candidate_keys = list(candidate_by_key)
        candidate_rows = _q_win_rows(
            model,
            [candidate_by_key[key] for key in candidate_keys],
            use_next=False,
            device=device,
            amp_enabled=amp_enabled,
        )
        candidate_online = {
            key: rows for key, rows in zip(candidate_keys, candidate_rows)
        }

    first_cut: dict[int, tuple[Any, ...]] = {}
    for plan in plans:
        for key in candidate_keys_by_plan.get(plan.index, ()):
            if _watkins_cut_needed(
                candidate_by_key[key],
                candidate_online.get(key),
                cut_tolerance,
            ):
                first_cut[plan.index] = key
                break

    updated: list[_WinEventPlan] = []
    for plan in plans:
        key = first_cut.get(plan.index)
        if key is None:
            updated.append(plan)
        else:
            cut_plans += 1
            updated.append(
                replace(
                    plan,
                    cut_position=candidate_by_key[key].episode_position,
                )
            )
    plans = updated

    endpoint_specs: dict[
        tuple[Any, ...], tuple[Transition, bool]
    ] = {}
    endpoint_for_plan: dict[int, tuple[Any, ...]] = {}
    for plan in plans:
        if plan.status != "boundary":
            continue
        episode = episodes.episode(batch[plan.index].episode_id)  # type: ignore[arg-type]
        if episode is None:
            continue
        cut_key = first_cut.get(plan.index)
        if cut_key is not None:
            candidate = candidate_by_key[cut_key]
            if candidate.observation is not None and candidate.action_features:
                endpoint_specs.setdefault(cut_key, (candidate, False))
                endpoint_for_plan[plan.index] = cut_key
                continue
            # A malformed cut state must not consume the boundary fallback.
        assert plan.boundary_position is not None
        candidate = episode[plan.boundary_position]
        if (
            candidate.next_observation is not None
            and candidate.next_action_features
        ):
            key = _event_state_key(candidate, use_next=True)
            if key is not None:
                endpoint_specs.setdefault(key, (candidate, True))
                endpoint_for_plan[plan.index] = key

    endpoint_online: dict[tuple[Any, ...], list[float] | None] = {}
    endpoint_reused_online = 0
    missing_by_source: dict[bool, list[tuple[Any, ...]]] = {
        False: [],
        True: [],
    }
    for key, (transition, use_next) in endpoint_specs.items():
        if key in candidate_online:
            endpoint_online[key] = candidate_online[key]
            endpoint_reused_online += 1
        else:
            missing_by_source[use_next].append(key)
    for use_next, keys in missing_by_source.items():
        if not keys:
            continue
        rows = _q_win_rows(
            model,
            [endpoint_specs[key][0] for key in keys],
            use_next=use_next,
            device=device,
            amp_enabled=amp_enabled,
        )
        for key, row in zip(keys, rows):
            endpoint_online[key] = row

    endpoint_target: dict[tuple[Any, ...], list[float] | None] = {}
    for use_next in (False, True):
        keys = [
            key
            for key, (_transition, source) in endpoint_specs.items()
            if source == use_next
        ]
        if not keys:
            continue
        rows = _q_win_rows(
            target_model,
            [endpoint_specs[key][0] for key in keys],
            use_next=use_next,
            device=device,
            amp_enabled=amp_enabled,
        )
        for key, row in zip(keys, rows):
            endpoint_target[key] = row

    bootstrap_count = 0
    for plan in plans:
        key = endpoint_for_plan.get(plan.index)
        if key is None:
            continue
        transition, use_next = endpoint_specs[key]
        online = endpoint_online.get(key)
        target = endpoint_target.get(key)
        if online is None or target is None:
            continue
        mask = (
            transition.next_action_mask
            if use_next
            else transition.action_mask
        )
        positions = [
            position
            for position, enabled in enumerate(mask)
            if enabled
        ]
        if (
            not positions
            or len(online) < len(mask)
            or len(target) < len(mask)
        ):
            continue
        best = max(positions, key=lambda position: online[position])
        value = target[best]
        if not math.isfinite(value):
            continue
        number = _sigmoid(float(value))
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise OnlineQError(
                "win-event bootstrap target must be in [0, 1]"
            )
        targets[plan.index] = number
        valid[plan.index] = True
        bootstrap_count += 1

    n = len(batch)
    metrics = {
        "q_win_event_missing_episode": float(missing_episodes),
        "q_win_event_terminal": float(terminal_plans),
        "q_win_event_boundary": float(boundary_plans),
        "q_win_event_cut": float(cut_plans),
        "q_win_event_cap": float(cap_plans),
        "q_win_event_end": float(end_plans),
        "q_win_event_bootstrap": float(bootstrap_count),
        "q_win_event_valid_fraction": (
            float(sum(valid)) / n if n else 0.0
        ),
        "q_win_event_steps_mean": (
            sum(step_values) / len(step_values) if step_values else 0.0
        ),
        "q_win_event_count_mean": (
            sum(event_values) / len(event_values) if event_values else 0.0
        ),
        "q_win_event_candidate_states": float(len(candidate_by_key)),
        "q_win_event_candidate_scanned": float(candidate_scanned),
        "q_win_event_candidate_duplicates": float(
            max(
                0,
                candidate_scanned
                - singleton_candidates_skipped
                - len(candidate_by_key),
            )
        ),
        "q_win_event_singleton_candidates_skipped": float(
            singleton_candidates_skipped
        ),
        "q_win_event_endpoint_states": float(len(endpoint_specs)),
        "q_win_event_endpoint_reused_online": float(
            endpoint_reused_online
        ),
        "q_win_event_target_states": float(len(endpoint_target)),
    }
    return tuple(targets), tuple(valid), missing_episodes, metrics


@dataclass(frozen=True)
class _SurvivalPlan:
    index: int
    start: int
    status: str
    stop: int
    boundary_position: int | None = None
    final_ante: int | None = None
    steps: int = 0
    events: int = 0
    cut_key: tuple[Any, ...] | None = None


def _survival_probabilities(row: Sequence[float]) -> tuple[float, ...]:
    """Sigmoid probabilities for one action's eight survival logits."""

    if len(row) != SURVIVAL_HORIZONS:
        raise ValueError(
            f"survival logit row must have {SURVIVAL_HORIZONS} entries"
        )
    probabilities = tuple(_sigmoid(float(value)) for value in row)
    if any(not math.isfinite(value) for value in probabilities):
        raise ValueError("survival probabilities must be finite")
    return probabilities


def _survival_legal_scores(
    rows: Sequence[Sequence[float]] | None,
    mask: Sequence[bool],
    *,
    cleared: int,
    weights: Sequence[float],
) -> dict[int, float] | None:
    """Weighted online scores for the effective legal actions of one state."""

    if rows is None:
        return None
    positions = [
        position for position, enabled in enumerate(mask) if enabled
    ]
    if not positions or len(rows) < len(mask):
        return None
    scores: dict[int, float] = {}
    try:
        for position in positions:
            probabilities = _survival_probabilities(rows[position])
            scores[position] = weighted_survival_score(
                probabilities, cleared=cleared, weights=weights
            )
    except (IndexError, TypeError, ValueError):
        return None
    if any(not math.isfinite(value) for value in scores.values()):
        return None
    return scores


def _survival_cut_needed(
    candidate: Transition,
    rows: Sequence[Sequence[float]] | None,
    *,
    weights: Sequence[float],
    tolerance: float,
) -> bool:
    """Whether the recorded action at this candidate is non-greedy."""

    scores = _survival_legal_scores(
        rows,
        candidate.action_mask,
        cleared=candidate.cleared_through_before,
        weights=weights,
    )
    if scores is None:
        return False
    action_index = candidate.action_index
    if action_index not in scores:
        return False
    actual = scores[action_index]
    best = max(scores.values())
    return actual < best - tolerance


def _survival_endpoint_action(
    rows: Sequence[Sequence[float]] | None,
    mask: Sequence[bool],
    *,
    cleared: int,
    weights: Sequence[float],
) -> int | None:
    """Combined-policy argmax action at one bootstrap endpoint.

    ``positions`` is scanned in ascending order and ``max`` keeps the first
    maximal entry, so ties resolve to the lower legal position.
    """

    scores = _survival_legal_scores(
        rows, mask, cleared=cleared, weights=weights
    )
    if not scores:
        return None
    return max(scores, key=lambda position: scores[position])


def compute_survival_targets(
    model: EntityTransformer,
    target_model: EntityTransformer,
    batch: Sequence[Transition],
    episodes: EpisodeReplay,
    *,
    policy_weights: Sequence[float],
    ante_cap: int,
    event_count: int = 1,
    max_steps: int = 64,
    event_kind: str = "boundary",
    cut_nongreedy: str = "watkins",
    cut_tolerance: float = 1e-6,
    amp_enabled: bool = False,
    device: torch.device,
) -> tuple[
    tuple[tuple[float, ...], ...],
    tuple[tuple[bool, ...], ...],
    int,
    dict[str, float],
]:
    """Compute per-horizon ante-clear event-TD targets for a batch.

    One trajectory scan per sampled row shares the boundary, terminal, Watkins
    and bootstrap decisions across all eight horizons. Horizon targets are hard
    ``1`` for verified clears and terminal wins, hard ``0`` for genuine losses,
    and a soft target-network probability at one shared bootstrap action
    otherwise. Truncation, masked terminals, end-of-cache and max-step bounds
    leave unresolved horizons masked. A short ``ante_cap`` censors horizons
    above the cap on a terminal win.
    """

    if event_count < 1:
        raise ValueError("event_count must be at least 1")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if cut_nongreedy not in ("off", "watkins"):
        raise ValueError(
            f"unknown nongreedy cut mode {cut_nongreedy!r}"
        )
    if not math.isfinite(cut_tolerance) or cut_tolerance < 0.0:
        raise ValueError("cut_tolerance must be finite and non-negative")
    if (
        isinstance(ante_cap, bool)
        or not isinstance(ante_cap, int)
        or not 1 <= ante_cap <= SURVIVAL_HORIZONS
    ):
        raise ValueError(
            f"ante_cap must be an int in [1, {SURVIVAL_HORIZONS}], "
            f"got {ante_cap!r}"
        )
    weights = parse_survival_weights(policy_weights, name="policy_weights")

    count = len(batch)
    targets = [[0.0] * SURVIVAL_HORIZONS for _ in range(count)]
    masks = [[False] * SURVIVAL_HORIZONS for _ in range(count)]
    missing_episodes = 0
    plans: list[_SurvivalPlan] = []
    terminal_win_plans = 0
    terminal_loss_plans = 0
    truncated_plans = 0
    masked_terminal_plans = 0
    boundary_plans = 0
    cap_plans = 0
    end_plans = 0
    cut_plans = 0
    step_values: list[float] = []
    event_values: list[float] = []
    success_counts = [0] * SURVIVAL_HORIZONS
    loss_counts = [0] * SURVIVAL_HORIZONS
    bootstrap_counts = [0] * SURVIVAL_HORIZONS
    censored_counts = [0] * SURVIVAL_HORIZONS
    already_cleared_counts = [0] * SURVIVAL_HORIZONS

    candidate_keys_by_plan: dict[int, list[tuple[Any, ...]]] = {}
    candidate_by_key: dict[tuple[Any, ...], Transition] = {}
    candidate_scanned = 0
    singleton_candidates_skipped = 0
    active_by_plan: dict[int, list[int]] = {}

    for index, transition in enumerate(batch):
        if (
            transition.episode_id is None
            or transition.episode_position is None
        ):
            missing_episodes += 1
            continue
        episode = episodes.episode(transition.episode_id)
        if episode is None:
            missing_episodes += 1
            continue
        position = transition.episode_position
        if position < 0 or position >= len(episode):
            missing_episodes += 1
            continue

        start_cleared = transition.cleared_through_before
        active = [
            horizon
            for horizon in range(1, SURVIVAL_HORIZONS + 1)
            if horizon > start_cleared
        ]
        for horizon in range(1, start_cleared + 1):
            already_cleared_counts[horizon - 1] += 1
        if not active:
            continue

        limit = min(position + max_steps, len(episode))
        status = "cap" if limit < len(episode) else "end"
        boundary_position: int | None = None
        final_ante: int | None = None
        steps = 0
        events = 0
        stop = limit
        for window_position in range(position, limit):
            candidate = episode[window_position]
            steps = window_position - position + 1
            if candidate.truncated:
                status = "truncated"
                stop = window_position
                break
            if candidate.done:
                if candidate.win_target is True:
                    status = "terminal_win"
                elif candidate.win_target is False:
                    status = "terminal_loss"
                else:
                    status = "masked_terminal"
                final_ante = candidate.final_ante
                stop = window_position
                break
            next_stage = (
                episode[window_position + 1].stage
                if window_position + 1 < len(episode)
                else None
            )
            if _blind_event_boundary(
                candidate.stage, next_stage, event_kind
            ):
                events += 1
                if events >= event_count:
                    boundary_position = window_position
                    status = "boundary"
                    stop = window_position + 1
                    break

        plan = _SurvivalPlan(
            index=index,
            start=position,
            status=status,
            stop=stop,
            boundary_position=boundary_position,
            final_ante=final_ante,
            steps=steps,
            events=events,
        )
        plans.append(plan)
        active_by_plan[index] = active
        step_values.append(float(steps))
        event_values.append(float(events))
        if status == "terminal_win":
            terminal_win_plans += 1
        elif status == "terminal_loss":
            terminal_loss_plans += 1
        elif status == "truncated":
            truncated_plans += 1
        elif status == "masked_terminal":
            masked_terminal_plans += 1
        elif status == "boundary":
            boundary_plans += 1
            if cut_nongreedy == "watkins" and boundary_position is not None:
                seen_keys: set[tuple[Any, ...]] = set()
                for candidate_position in range(
                    position + 1, boundary_position + 1
                ):
                    candidate_scanned += 1
                    candidate = episode[candidate_position]
                    effective_count = sum(
                        1 for enabled in candidate.action_mask if enabled
                    )
                    if effective_count <= 1:
                        singleton_candidates_skipped += 1
                        continue
                    key = _event_state_key(candidate, use_next=False)
                    if key is None or key in seen_keys:
                        continue
                    seen_keys.add(key)
                    candidate_by_key.setdefault(key, candidate)
                    candidate_keys_by_plan.setdefault(
                        index, []
                    ).append(key)
        elif status == "cap":
            cap_plans += 1
        else:
            end_plans += 1

    candidate_online: dict[
        tuple[Any, ...], list[list[float]] | None
    ] = {}
    if candidate_by_key:
        candidate_keys = list(candidate_by_key)
        candidate_rows = _q_survival_rows(
            model,
            [candidate_by_key[key] for key in candidate_keys],
            use_next=False,
            device=device,
            amp_enabled=amp_enabled,
        )
        candidate_online = {
            key: rows for key, rows in zip(candidate_keys, candidate_rows)
        }

    first_cut: dict[int, tuple[Any, ...]] = {}
    for plan in plans:
        if plan.status != "boundary":
            continue
        for key in candidate_keys_by_plan.get(plan.index, ()):
            if _survival_cut_needed(
                candidate_by_key[key],
                candidate_online.get(key),
                weights=weights,
                tolerance=cut_tolerance,
            ):
                first_cut[plan.index] = key
                break

    updated: list[_SurvivalPlan] = []
    for plan in plans:
        key = first_cut.get(plan.index)
        if key is None:
            updated.append(plan)
        else:
            cut_plans += 1
            updated.append(replace(plan, cut_key=key))
    plans = updated

    # Hard usable-prefix successes, then terminal outcomes. Verified success
    # labels are absorbing and are never overwritten by a later outcome.
    for plan in plans:
        transition = batch[plan.index]
        episode = episodes.episode(transition.episode_id)  # type: ignore[arg-type]
        if episode is None:  # pragma: no cover - eviction during one call
            continue
        if plan.cut_key is not None:
            consumed_end = candidate_by_key[
                plan.cut_key
            ].episode_position
            assert consumed_end is not None
        elif plan.status == "boundary":
            assert plan.boundary_position is not None
            consumed_end = plan.boundary_position + 1
        else:
            consumed_end = plan.stop

        row_targets = targets[plan.index]
        row_masks = masks[plan.index]
        active = active_by_plan[plan.index]
        for step_position in range(plan.start, consumed_end):
            step = episode[step_position]
            if step.cleared_through_after <= step.cleared_through_before:
                continue
            for horizon in active:
                if horizon > step.cleared_through_after:
                    continue
                if not row_masks[horizon - 1]:
                    row_targets[horizon - 1] = 1.0
                    row_masks[horizon - 1] = True
                    success_counts[horizon - 1] += 1

        if plan.status == "terminal_win":
            cap_limit = min(
                ante_cap,
                plan.final_ante if plan.final_ante is not None else ante_cap,
            )
            for horizon in active:
                if row_masks[horizon - 1]:
                    continue
                if horizon <= cap_limit:
                    row_targets[horizon - 1] = 1.0
                    row_masks[horizon - 1] = True
                    success_counts[horizon - 1] += 1
                else:
                    censored_counts[horizon - 1] += 1
        elif plan.status == "terminal_loss":
            for horizon in active:
                if row_masks[horizon - 1]:
                    continue
                row_targets[horizon - 1] = 0.0
                row_masks[horizon - 1] = True
                loss_counts[horizon - 1] += 1

    endpoint_specs: dict[
        tuple[Any, ...], tuple[Transition, bool, int]
    ] = {}
    endpoint_for_plan: dict[int, tuple[Any, ...]] = {}
    for plan in plans:
        if plan.status != "boundary":
            continue
        episode = episodes.episode(batch[plan.index].episode_id)  # type: ignore[arg-type]
        if episode is None:
            continue
        if plan.cut_key is not None:
            candidate = candidate_by_key[plan.cut_key]
            if candidate.observation is not None and candidate.action_features:
                endpoint_specs.setdefault(
                    plan.cut_key,
                    (
                        candidate,
                        False,
                        candidate.cleared_through_before,
                    ),
                )
                endpoint_for_plan[plan.index] = plan.cut_key
                continue
            # A malformed cut state must not consume the boundary fallback.
        if plan.boundary_position is None:
            continue
        candidate = episode[plan.boundary_position]
        if (
            candidate.next_observation is not None
            and candidate.next_action_features
        ):
            key = _event_state_key(candidate, use_next=True)
            if key is not None:
                endpoint_specs.setdefault(
                    key,
                    (
                        candidate,
                        True,
                        candidate.cleared_through_after,
                    ),
                )
                endpoint_for_plan[plan.index] = key

    endpoint_online: dict[
        tuple[Any, ...], list[list[float]] | None
    ] = {}
    endpoint_reused_online = 0
    missing_by_source: dict[bool, list[tuple[Any, ...]]] = {
        False: [],
        True: [],
    }
    for key, (_transition, use_next, _cleared) in endpoint_specs.items():
        if key in candidate_online:
            endpoint_online[key] = candidate_online[key]
            endpoint_reused_online += 1
        else:
            missing_by_source[use_next].append(key)
    for use_next, keys in missing_by_source.items():
        if not keys:
            continue
        rows = _q_survival_rows(
            model,
            [endpoint_specs[key][0] for key in keys],
            use_next=use_next,
            device=device,
            amp_enabled=amp_enabled,
        )
        for key, row in zip(keys, rows):
            endpoint_online[key] = row

    endpoint_actions: dict[tuple[Any, ...], int] = {}
    for key, (transition, use_next, cleared) in endpoint_specs.items():
        mask = (
            transition.next_action_mask
            if use_next
            else transition.action_mask
        )
        action = _survival_endpoint_action(
            endpoint_online.get(key),
            mask,
            cleared=cleared,
            weights=weights,
        )
        if action is not None:
            endpoint_actions[key] = action

    endpoint_target: dict[
        tuple[Any, ...], list[list[float]] | None
    ] = {}
    target_keys_by_source: dict[bool, list[tuple[Any, ...]]] = {
        False: [],
        True: [],
    }
    for key in endpoint_actions:
        target_keys_by_source[endpoint_specs[key][1]].append(key)
    for use_next, keys in target_keys_by_source.items():
        if not keys:
            continue
        rows = _q_survival_rows(
            target_model,
            [endpoint_specs[key][0] for key in keys],
            use_next=use_next,
            device=device,
            amp_enabled=amp_enabled,
        )
        for key, row in zip(keys, rows):
            endpoint_target[key] = row

    bootstrap_plans = 0
    for plan in plans:
        key = endpoint_for_plan.get(plan.index)
        if key is None:
            continue
        action = endpoint_actions.get(key)
        target_rows = endpoint_target.get(key)
        if action is None or target_rows is None:
            continue
        if action < 0 or action >= len(target_rows):
            continue
        try:
            probabilities = _survival_probabilities(target_rows[action])
        except (TypeError, ValueError):
            continue
        cleared = endpoint_specs[key][2]
        row_targets = targets[plan.index]
        row_masks = masks[plan.index]
        applied = False
        for horizon in active_by_plan[plan.index]:
            if row_masks[horizon - 1]:
                continue
            if horizon <= cleared:
                row_targets[horizon - 1] = 1.0
                success_counts[horizon - 1] += 1
            else:
                row_targets[horizon - 1] = probabilities[horizon - 1]
                bootstrap_counts[horizon - 1] += 1
            row_masks[horizon - 1] = True
            applied = True
        if applied:
            bootstrap_plans += 1

    valid_counts = [0] * SURVIVAL_HORIZONS
    target_sums = [0.0] * SURVIVAL_HORIZONS
    rows_with_targets = 0
    for index in range(count):
        row_masks = masks[index]
        row_targets = targets[index]
        if any(row_masks):
            rows_with_targets += 1
        for horizon_index in range(SURVIVAL_HORIZONS):
            if not row_masks[horizon_index]:
                continue
            value = float(row_targets[horizon_index])
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise OnlineQError(
                    "survival target must be in [0, 1], "
                    f"got {value!r} for horizon {horizon_index + 1}"
                )
            valid_counts[horizon_index] += 1
            target_sums[horizon_index] += value

    metrics: dict[str, float] = {
        "q_survival_missing_episode": float(missing_episodes),
        "q_survival_terminal_win": float(terminal_win_plans),
        "q_survival_terminal_loss": float(terminal_loss_plans),
        "q_survival_truncated": float(truncated_plans),
        "q_survival_masked_terminal": float(masked_terminal_plans),
        "q_survival_boundary": float(boundary_plans),
        "q_survival_cut": float(cut_plans),
        "q_survival_cap": float(cap_plans),
        "q_survival_end": float(end_plans),
        "q_survival_bootstrap": float(bootstrap_plans),
        "q_survival_valid_fraction": (
            float(rows_with_targets) / count if count else 0.0
        ),
        "q_survival_steps_mean": (
            sum(step_values) / len(step_values) if step_values else 0.0
        ),
        "q_survival_event_count_mean": (
            sum(event_values) / len(event_values) if event_values else 0.0
        ),
        "q_survival_candidate_states": float(len(candidate_by_key)),
        "q_survival_candidate_scanned": float(candidate_scanned),
        "q_survival_candidate_duplicates": float(
            max(
                0,
                candidate_scanned
                - singleton_candidates_skipped
                - len(candidate_by_key),
            )
        ),
        "q_survival_singleton_candidates_skipped": float(
            singleton_candidates_skipped
        ),
        "q_survival_endpoint_states": float(len(endpoint_specs)),
        "q_survival_endpoint_reused_online": float(
            endpoint_reused_online
        ),
        "q_survival_target_states": float(len(endpoint_target)),
    }
    for horizon_index in range(SURVIVAL_HORIZONS):
        suffix = f"_ante_{horizon_index + 1}"
        metrics["q_survival_valid_count" + suffix] = float(
            valid_counts[horizon_index]
        )
        metrics["q_survival_success_count" + suffix] = float(
            success_counts[horizon_index]
        )
        metrics["q_survival_loss_count" + suffix] = float(
            loss_counts[horizon_index]
        )
        metrics["q_survival_bootstrap_count" + suffix] = float(
            bootstrap_counts[horizon_index]
        )
        metrics["q_survival_already_cleared_count" + suffix] = float(
            already_cleared_counts[horizon_index]
        )
        metrics["q_survival_censored_count" + suffix] = float(
            censored_counts[horizon_index]
        )
        metrics["q_survival_target_mean" + suffix] = (
            target_sums[horizon_index] / valid_counts[horizon_index]
            if valid_counts[horizon_index]
            else 0.0
        )
    return (
        tuple(tuple(row) for row in targets),
        tuple(tuple(row) for row in masks),
        missing_episodes,
        metrics,
    )


def compute_survival_mc_targets(
    batch: Sequence[Transition],
    episodes: EpisodeReplay,
    *,
    ante_cap: int,
) -> tuple[
    tuple[tuple[float, ...], ...],
    tuple[tuple[bool, ...], ...],
    int,
    dict[str, float],
]:
    """Compute observed-outcome Monte Carlo targets for a survival batch.

    Each sampled row shares the outcome recorded on its episode's last
    validated transition. This is deliberately independent of the event-TD
    scanner: it performs no model forward, no Watkins correction, and no
    bootstrap. The final transition's ``cleared_through_after`` and
    ``outcome_kind`` are authoritative because ``final_ante`` is unavailable
    for truncation and can lag a boss clear.

    Horizons already cleared at the sampled action's starting state are masked.
    Genuine windows are labelled ``1``. A genuine loss labels unresolved
    horizons below the configured ante cap as ``0``. Truncated, unfinished and
    malformed episodes retain verified successes and mask everything else; no
    negative labels are fabricated. A successful episode whose cap is below the
    configured horizon count censors horizons above the cap.

    ``missing_episodes`` counts rows without a usable episode reference. The
    returned metrics describe label construction only; the learner reports
    chosen-action losses separately.
    """

    if (
        isinstance(ante_cap, bool)
        or not isinstance(ante_cap, int)
        or not 1 <= ante_cap <= SURVIVAL_HORIZONS
    ):
        raise ValueError(
            f"ante_cap must be an int in [1, {SURVIVAL_HORIZONS}], "
            f"got {ante_cap!r}"
        )

    started = time.perf_counter()
    count = len(batch)
    targets = [[0.0] * SURVIVAL_HORIZONS for _ in range(count)]
    masks = [[False] * SURVIVAL_HORIZONS for _ in range(count)]
    missing_episodes = 0
    malformed_cleared = 0
    malformed_outcome = 0
    eligible_pairs: set[tuple[int, int]] = set()
    valid_pairs: set[tuple[int, int]] = set()
    rows_with_valid = 0
    valid_counts = [0] * SURVIVAL_HORIZONS
    positive_counts = [0] * SURVIVAL_HORIZONS
    negative_counts = [0] * SURVIVAL_HORIZONS
    target_sums = [0.0] * SURVIVAL_HORIZONS

    for index, transition in enumerate(batch):
        episode_id = transition.episode_id
        episode_position = transition.episode_position
        if episode_id is None or episode_position is None:
            missing_episodes += 1
            continue
        episode = episodes.episode(episode_id)
        if episode is None:
            missing_episodes += 1
            continue
        if episode_position < 0 or episode_position >= len(episode):
            missing_episodes += 1
            continue

        start_cleared = transition.cleared_through_before
        # Eligibility is a property of the sampled row, independent of whether
        # the episode metadata later turns out to be usable.
        for horizon in range(start_cleared + 1, SURVIVAL_HORIZONS + 1):
            eligible_pairs.add((episode_id, horizon))

        final = episode[-1]
        final_cleared = getattr(final, "cleared_through_after", None)
        if (
            isinstance(final_cleared, bool)
            or not isinstance(final_cleared, int)
            or not 0 <= final_cleared <= SURVIVAL_HORIZONS
            or final_cleared < start_cleared
        ):
            malformed_cleared += 1
            continue

        outcome = getattr(final, "outcome_kind", "none")
        if outcome in (None, "none"):
            final_truncated = bool(getattr(final, "truncated", False))
            final_win = getattr(final, "win_target", None)
            final_done = bool(getattr(final, "done", False))
            if final_truncated:
                outcome = "truncated"
            elif final_win is True:
                outcome = "win"
            elif final_win is False and final_done:
                outcome = "loss"
            else:
                # Unfinished or unlabelled metadata is unknown, not a loss.
                outcome = "truncated"
        elif outcome not in ("win", "loss", "truncated"):
            malformed_outcome += 1
            continue

        row_targets = targets[index]
        row_masks = masks[index]
        row_has_valid = False
        for horizon in range(start_cleared + 1, SURVIVAL_HORIZONS + 1):
            label: float | None = None
            if outcome == "win":
                if horizon <= min(ante_cap, final_cleared):
                    label = 1.0
            elif outcome == "loss":
                if horizon <= final_cleared:
                    label = 1.0
                elif horizon <= ante_cap:
                    label = 0.0
            else:  # truncated / unfinished: keep only verified successes
                if horizon <= final_cleared:
                    label = 1.0
            if label is None:
                continue
            row_targets[horizon - 1] = label
            row_masks[horizon - 1] = True
            row_has_valid = True
            valid_pairs.add((episode_id, horizon))
            valid_counts[horizon - 1] += 1
            target_sums[horizon - 1] += label
            if label >= 0.5:
                positive_counts[horizon - 1] += 1
            else:
                negative_counts[horizon - 1] += 1
        if row_has_valid:
            rows_with_valid += 1

    build_ms = (time.perf_counter() - started) * 1000.0
    malformed = malformed_cleared + malformed_outcome
    metrics: dict[str, float] = {
        "q_survival_mc_missing_episode": float(missing_episodes),
        "q_survival_mc_malformed": float(malformed),
        "q_survival_mc_malformed_cleared": float(malformed_cleared),
        "q_survival_mc_malformed_outcome": float(malformed_outcome),
        "q_survival_mc_episode_horizons": float(len(valid_pairs)),
        "q_survival_mc_eligible_horizons": float(len(eligible_pairs)),
        "q_survival_mc_episode_rows": float(rows_with_valid),
        "q_survival_mc_valid_fraction": (
            float(len(valid_pairs)) / len(eligible_pairs)
            if eligible_pairs
            else 0.0
        ),
        "q_survival_mc_build_ms": build_ms,
    }
    for horizon_index in range(SURVIVAL_HORIZONS):
        suffix = f"_ante_{horizon_index + 1}"
        metrics["q_survival_mc_valid_count" + suffix] = float(
            valid_counts[horizon_index]
        )
        metrics["q_survival_mc_positive_count" + suffix] = float(
            positive_counts[horizon_index]
        )
        metrics["q_survival_mc_negative_count" + suffix] = float(
            negative_counts[horizon_index]
        )
        metrics["q_survival_mc_target_mean" + suffix] = (
            target_sums[horizon_index] / valid_counts[horizon_index]
            if valid_counts[horizon_index]
            else 0.0
        )
    return (
        tuple(tuple(row) for row in targets),
        tuple(tuple(row) for row in masks),
        missing_episodes,
        metrics,
    )


def compute_win_td_targets(
    model: EntityTransformer,
    target_model: EntityTransformer,
    batch: Sequence[Transition],
    episodes: EpisodeReplay,
    *,
    steps: int,
    device: torch.device,
) -> tuple[tuple[float, ...], tuple[bool, ...], int]:
    """Compute n-step win-TD targets for sampled transitions.

    A genuine terminal within the window contributes ``1``/``0``. A truncated
    transition anywhere in the window masks the sample. Otherwise the target
    bootstraps from the state after the window, with online action selection
    and target-network evaluation. Missing episode references are masked.
    """

    if steps < 1:
        raise ValueError("win-TD steps must be at least 1")
    count = len(batch)
    targets = [0.0] * count
    valid = [False] * count
    missing_episodes = 0
    bootstrap_indices: list[int] = []
    bootstrap_observations: list[EntityTokens] = []
    bootstrap_rows: list[tuple[tuple[float, ...], ...]] = []
    bootstrap_masks: list[tuple[bool, ...]] = []
    bootstrap_transitions: list[Transition] = []

    for index, transition in enumerate(batch):
        if (
            transition.episode_id is None
            or transition.episode_position is None
        ):
            missing_episodes += 1
            continue
        episode = episodes.episode(transition.episode_id)
        if episode is None:
            missing_episodes += 1
            continue
        position = transition.episode_position
        if position < 0 or position >= len(episode):
            missing_episodes += 1
            continue

        window_end = min(position + steps, len(episode))
        terminal_seen = False
        for window_position in range(position, window_end):
            candidate = episode[window_position]
            if candidate.truncated:
                terminal_seen = True
                break
            if candidate.done:
                if candidate.win_target is True:
                    targets[index] = 1.0
                    valid[index] = True
                elif candidate.win_target is False:
                    targets[index] = 0.0
                    valid[index] = True
                terminal_seen = True
                break
        if terminal_seen:
            continue

        bootstrap_position = position + steps - 1
        if bootstrap_position >= len(episode):
            continue
        bootstrap_transition = episode[bootstrap_position]
        if (
            bootstrap_transition.done
            or bootstrap_transition.truncated
            or bootstrap_transition.next_observation is None
            or not bootstrap_transition.next_action_features
        ):
            continue
        bootstrap_indices.append(index)
        bootstrap_observations.append(
            bootstrap_transition.next_observation
        )
        bootstrap_rows.append(bootstrap_transition.next_action_features)
        bootstrap_masks.append(bootstrap_transition.next_action_mask)
        bootstrap_transitions.append(bootstrap_transition)

    if bootstrap_indices:
        state_tensors = entity_states_to_tensors(
            bootstrap_observations, device=device
        )
        actions, action_mask = _pad_action_features(
            bootstrap_rows, bootstrap_masks, device=device
        )
        primary_refs, secondary_refs = _action_reference_tensors(
            model,
            bootstrap_transitions,
            attribute="next_action_refs",
            device=device,
        )
        was_training = model.training
        model.eval()
        was_target_training = target_model.training
        target_model.eval()
        try:
            with torch.no_grad():
                online_next = model(
                    **state_tensors,
                    action_features=actions,
                    action_mask=action_mask,
                    action_primary_refs=primary_refs,
                    action_secondary_refs=secondary_refs,
                ).q_win_logits
                target_next = target_model(
                    **state_tensors,
                    action_features=actions,
                    action_mask=action_mask,
                    action_primary_refs=primary_refs,
                    action_secondary_refs=secondary_refs,
                ).q_win_logits
                masked_online = online_next.masked_fill(
                    ~action_mask, torch.finfo(online_next.dtype).min
                )
                best_action = masked_online.argmax(dim=1)
                next_probability = torch.sigmoid(
                    target_next.gather(
                        1, best_action.unsqueeze(1)
                    ).squeeze(1)
                )
            probabilities = next_probability.detach().cpu().tolist()
        finally:
            model.train(was_training)
            target_model.train(was_target_training)
        if len(probabilities) != len(bootstrap_indices):
            raise OnlineQError(
                "win-TD bootstrap returned an unexpected shape"
            )
        for sample_index, probability in zip(
            bootstrap_indices, probabilities
        ):
            number = float(probability)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise OnlineQError(
                    f"win-TD bootstrap target must be in [0, 1], "
                    f"got {number!r}"
                )
            targets[sample_index] = number
            valid[sample_index] = True

    return tuple(targets), tuple(valid), missing_episodes


def q_win_episode_diagnostics(
    model: EntityTransformer,
    target_model: EntityTransformer,
    transitions: Sequence[Transition],
    *,
    device: torch.device,
    amp_enabled: bool = False,
) -> dict[str, float]:
    """Pre-update episode diagnostics for q_win predictions and stability."""

    if not transitions:
        return {}
    state_tensors = entity_states_to_tensors(
        [transition.observation for transition in transitions],
        device=device,
    )
    actions, action_mask = _pad_action_features(
        [transition.action_features for transition in transitions],
        [transition.action_mask for transition in transitions],
        device=device,
    )
    primary_refs, secondary_refs = _action_reference_tensors(
        model,
        transitions,
        attribute="action_refs",
        device=device,
    )
    was_training = model.training
    model.eval()
    was_target_training = target_model.training
    target_model.eval()
    try:
        with torch.no_grad(), _autocast(device, amp_enabled):
            online_logits = model(
                **state_tensors,
                action_features=actions,
                action_mask=action_mask,
                action_primary_refs=primary_refs,
                action_secondary_refs=secondary_refs,
            ).q_win_logits
            target_logits = target_model(
                **state_tensors,
                action_features=actions,
                action_mask=action_mask,
                action_primary_refs=primary_refs,
                action_secondary_refs=secondary_refs,
            ).q_win_logits
        online_probabilities = torch.sigmoid(
            online_logits.float()
        ).detach().cpu().tolist()
        target_probabilities = torch.sigmoid(
            target_logits.float()
        ).detach().cpu().tolist()
    finally:
        model.train(was_training)
        target_model.train(was_target_training)

    metrics: dict[str, float] = {}
    first = transitions[0]
    first_valid = [
        index
        for index in range(len(first.action_features))
        if first.action_mask[index]
    ]
    if first_valid and first.win_mask:
        initial_probability = max(
            float(online_probabilities[0][index])
            for index in first_valid
        )
        actual = 1.0 if first.win_target is True else 0.0
        metrics["q_win_initial_state_mean"] = initial_probability
        metrics["q_win_initial_state_actual"] = actual
        metrics["q_win_initial_state_abs_error"] = abs(
            initial_probability - actual
        )

    for index, transition in enumerate(transitions):
        if not transition.done or transition.truncated:
            continue
        probability = float(
            online_probabilities[index][transition.action_index]
        )
        if transition.win_target is True:
            metrics["q_win_terminal_win_prob"] = probability
        elif transition.win_target is False:
            metrics["q_win_terminal_loss_prob"] = probability

    shop_spreads: list[float] = []
    shop_margins: list[float] = []
    disagreement_matches = 0
    disagreement_states = 0
    probability_mae_total = 0.0
    for index, transition in enumerate(transitions):
        valid = [
            action_index
            for action_index in range(len(transition.action_features))
            if transition.action_mask[action_index]
        ]
        if transition.stage == "shop" and len(valid) >= 2:
            values = [
                float(online_probabilities[index][action_index])
                for action_index in valid
            ]
            ordered = sorted(values, reverse=True)
            shop_spreads.append(ordered[0] - ordered[-1])
            shop_margins.append(ordered[0] - ordered[1])
        if len(valid) >= 2:
            online_best = max(
                valid,
                key=lambda action_index: online_probabilities[index][
                    action_index
                ],
            )
            target_best = max(
                valid,
                key=lambda action_index: target_probabilities[index][
                    action_index
                ],
            )
            disagreement_states += 1
            if online_best != target_best:
                disagreement_matches += 1
            probability_mae_total += sum(
                abs(
                    float(online_probabilities[index][action_index])
                    - float(target_probabilities[index][action_index])
                )
                for action_index in valid
            ) / len(valid)

    if shop_spreads:
        metrics["q_win_shop_prob_spread"] = (
            sum(shop_spreads) / len(shop_spreads)
        )
        metrics["q_win_shop_best_minus_second"] = (
            sum(shop_margins) / len(shop_margins)
        )
        metrics["q_win_shop_states"] = float(len(shop_spreads))
    if disagreement_states:
        metrics["q_win_online_target_disagreement"] = (
            disagreement_matches / disagreement_states
        )
        metrics["q_win_online_target_prob_mae"] = (
            probability_mae_total / disagreement_states
        )
        metrics["q_win_online_target_states"] = float(
            disagreement_states
        )
    return metrics


def _action_reference_tensors(
    model: EntityTransformer,
    transitions: Sequence[Transition],
    *,
    attribute: str,
    device: torch.device,
) -> tuple[Tensor | None, Tensor | None]:
    if getattr(model.config, "action_link_mode", "none") == "none":
        return None, None
    rows: list[Sequence[ActionEntityRefs]] = []
    for transition in transitions:
        refs = getattr(transition, attribute)
        if refs is None:
            raise OnlineQError(
                f"entity-linked model is missing {attribute} on a transition"
            )
        rows.append(refs)
    return pad_action_references(
        rows,
        secondary_slots=model.config.action_secondary_slots,
        device=device,
    )


def _depth_index(final_ante: int) -> int:
    if isinstance(final_ante, bool) or not isinstance(final_ante, int):
        raise ValueError(f"final ante must be an integer, got {final_ante!r}")
    clamped = min(max(final_ante, 1), DEPTH_BINS + DEPTH_INDEX_OFFSET - 1)
    return clamped - DEPTH_INDEX_OFFSET


def _deck_context_mode(model: EntityTransformer) -> str:
    """Deck mode for real or test-double models without a config object."""

    config = getattr(model, "config", None)
    return getattr(config, "deck_context_mode", "none")


def _deck_context_version(model: EntityTransformer) -> int:
    """Persisted deck context version for the model's configured mode."""

    if _deck_context_mode(model) == "none":
        return 0
    return DECK_CONTEXT_VERSION


def _head_parameters(model: EntityTransformer) -> list[torch.nn.Parameter]:
    result: list[torch.nn.Parameter] = []
    modules = [
        model.action_feature_proj,
        model.action_norm,
        model.q_win_head,
    ]
    survival_head = getattr(model, "q_survival_head", None)
    if survival_head is not None:
        modules.append(survival_head)
    modules.extend(
        [
            model.q_depth_head,
            model.q_return_head,
            model.hint_win_head,
            model.hint_clear_head,
        ]
    )
    for name in (
        "action_primary_proj",
        "action_secondary_proj",
    ):
        module = getattr(model, name, None)
        if module is not None:
            modules.append(module)
    for module in modules:
        result.extend(module.parameters())
    return result


def _deck_parameters(model: EntityTransformer) -> list[torch.nn.Parameter]:
    """Parameters of the optional per-card deck encoder."""

    return [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("deck_")
    ]


def _trunk_parameters(model: EntityTransformer) -> list[torch.nn.Parameter]:
    excluded = {
        id(parameter) for parameter in _head_parameters(model)
    } | {
        id(parameter) for parameter in _deck_parameters(model)
    }
    return [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in excluded
    ]


def set_q_train_scope(model: EntityTransformer, scope: str) -> None:
    """Freeze everything except the requested Q-training scope.

    ``deck_heads`` trains the old action/Q heads and the new deck encoder while
    keeping the entity trunk frozen. It is the migration-friendly scope for a
    freshly initialized deck module.
    """

    if scope not in ("heads", "deck_heads", "last_block", "all"):
        raise ValueError(
            "scope must be 'heads', 'deck_heads', 'last_block', or 'all'"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in _head_parameters(model):
        parameter.requires_grad_(True)
    if scope in ("deck_heads", "last_block", "all"):
        for parameter in _deck_parameters(model):
            parameter.requires_grad_(True)
    if scope in ("heads", "deck_heads"):
        return
    if scope in ("last_block", "all"):
        if scope == "last_block":
            modules = [model.encoder.layers[-1], model.final_norm]
        else:
            modules = [model]
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad_(True)


def _validate_survival_target_rows(
    targets: Sequence[Sequence[float]],
    mask: Sequence[Sequence[bool]],
    batch_size: int,
    *,
    label: str,
) -> None:
    """Validate per-row, per-horizon survival targets and boolean masks."""

    if len(targets) != batch_size or len(mask) != batch_size:
        raise ValueError(f"{label} targets/mask must match the batch size")
    for row_index, (row_targets, row_mask) in enumerate(
        zip(targets, mask)
    ):
        if len(row_targets) != SURVIVAL_HORIZONS:
            raise ValueError(
                f"{label} target row {row_index} must have "
                f"{SURVIVAL_HORIZONS} entries, got {len(row_targets)}"
            )
        if len(row_mask) != SURVIVAL_HORIZONS:
            raise ValueError(
                f"{label} mask row {row_index} must have "
                f"{SURVIVAL_HORIZONS} entries, got {len(row_mask)}"
            )
        for horizon_index, (target, valid) in enumerate(
            zip(row_targets, row_mask)
        ):
            if not isinstance(valid, bool):
                raise ValueError(
                    f"{label} mask entry {row_index}."
                    f"{horizon_index} must be a bool"
                )
            if not valid:
                # Masked entries are ignored entirely, so placeholders there
                # are harmless and are sanitized to zero when tensors are made.
                continue
            try:
                value = float(target)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{label} target entry {row_index}."
                    f"{horizon_index} is not a number: {target!r}"
                ) from error
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{label} target entry {row_index}."
                    f"{horizon_index} must be in [0, 1], "
                    f"got {target!r}"
                )


class QLearner:
    """Double-DQN Q-return learner with auxiliary win/ante heads."""

    def __init__(
        self,
        *,
        model: EntityTransformer,
        target_model: EntityTransformer,
        vocab: EntityVocab,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        gamma: float,
        q_return_weight: float,
        q_win_weight: float,
        q_depth_weight: float,
        positive_class_weight: float,
        gradient_clip: float,
        q_win_target_mode: str = "mc",
        amp_enabled: bool = False,
        q_survival_weight: float = 0.0,
        survival_loss_weights: Sequence[float] = DEFAULT_LOSS_WEIGHTS,
        survival_mc_mix: float = 0.0,
    ) -> None:
        if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if (
            isinstance(survival_mc_mix, bool)
            or not isinstance(survival_mc_mix, (int, float))
            or not math.isfinite(float(survival_mc_mix))
            or not 0.0 <= float(survival_mc_mix) <= 1.0
        ):
            raise ValueError(
                "survival_mc_mix must be a finite number in [0, 1]"
            )
        for name, value in (
            ("q_return_weight", q_return_weight),
            ("q_win_weight", q_win_weight),
            ("q_depth_weight", q_depth_weight),
            ("q_survival_weight", q_survival_weight),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        try:
            parsed_survival_loss_weights = parse_survival_weights(
                survival_loss_weights, name="survival_loss_weights"
            )
        except ValueError as error:
            raise ValueError(str(error)) from error
        if not math.isfinite(positive_class_weight) or positive_class_weight <= 0.0:
            raise ValueError("positive_class_weight must be positive")
        if q_win_target_mode not in (
            "mc",
            "win-td",
            "win-td-event",
            "probe-v",
            "probe-q",
        ):
            raise ValueError(
                f"unsupported q_win target mode {q_win_target_mode!r}"
            )
        self.q_win_target_mode = q_win_target_mode
        self.model = model
        self.target_model = target_model
        self.vocab = vocab
        self.optimizer = optimizer
        self.device = device
        self.gamma = gamma
        self.q_return_weight = q_return_weight
        self.q_win_weight = q_win_weight
        self.q_depth_weight = q_depth_weight
        self.q_survival_weight = float(q_survival_weight)
        self.survival_loss_weights = torch.tensor(
            parsed_survival_loss_weights, dtype=torch.float32, device=device
        )
        self.survival_mc_mix = float(survival_mc_mix)
        self.positive_class_weight = positive_class_weight
        self.gradient_clip = gradient_clip
        self.amp_enabled = bool(
            amp_enabled and self.device.type == "cuda"
        )
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if self.amp_enabled
            else None
        )
        self.model.entity_vocab = vocab
        self.target_model.entity_vocab = vocab
        for parameter in self.target_model.parameters():
            parameter.requires_grad_(False)
        self.target_model.eval()

    def sync_target(self) -> None:
        self.target_model.load_state_dict(self.model.state_dict())

    def train_hint_step(
        self,
        samples: Sequence[HintSample],
        *,
        weight: float = 1.0,
        clear_weight: float = 0.25,
    ) -> dict[str, float]:
        if not samples:
            raise ValueError("cannot train on an empty hint batch")
        if not math.isfinite(clear_weight) or clear_weight < 0.0:
            raise ValueError("clear_weight must be finite and non-negative")
        state_tensors = entity_states_to_tensors(
            [sample.observation for sample in samples],
            device=self.device,
        )
        chosen = torch.tensor(
            [sample.hint_index for sample in samples],
            dtype=torch.long,
            device=self.device,
        )
        targets = torch.tensor(
            [bool(sample.win_target) for sample in samples],
            dtype=torch.float32,
            device=self.device,
        )
        win_indices = [
            index
            for index, sample in enumerate(samples)
            if sample.win_mask
        ]
        clear_targets = torch.tensor(
            [
                bool(sample.blind_clear)
                for sample in samples
                if sample.blind_clear is not None
            ],
            dtype=torch.float32,
            device=self.device,
        )
        clear_indices = [
            index
            for index, sample in enumerate(samples)
            if sample.blind_clear is not None
        ]
        self.model.eval()
        output = self.model(**state_tensors)
        logits = output.hint_win_logits.gather(
            1, chosen.unsqueeze(1)
        ).squeeze(1)
        if win_indices:
            win_rows = torch.tensor(
                win_indices, dtype=torch.long, device=self.device
            )
            win_logits = logits[win_rows]
            win_loss = F.binary_cross_entropy_with_logits(
                win_logits,
                targets[win_rows],
                pos_weight=torch.tensor(
                    [self.positive_class_weight],
                    dtype=torch.float32,
                    device=self.device,
                ),
            )
            hint_mean = float(torch.sigmoid(win_logits.detach()).mean())
        else:
            win_loss = logits.sum() * 0.0
            hint_mean = 0.0
        clear_loss = logits.sum() * 0.0
        if clear_indices:
            clear_rows = torch.tensor(
                clear_indices, dtype=torch.long, device=self.device
            )
            clear_logits = output.hint_clear_logits.gather(
                1, chosen[clear_rows].unsqueeze(1)
            ).squeeze(1)
            clear_loss = F.binary_cross_entropy_with_logits(
                clear_logits, clear_targets
            )
        loss = win_loss + clear_weight * clear_loss
        self.optimizer.zero_grad(set_to_none=True)
        (weight * loss).backward()
        if self.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in self.model.parameters() if parameter.requires_grad],
                self.gradient_clip,
            )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return {
            "hint_loss": float(loss.detach()),
            "hint_win_loss": float(win_loss.detach()),
            "hint_clear_loss": float(clear_loss.detach()),
            "hint_mean": hint_mean,
        }

    def train_step(
        self,
        batch: Sequence[Transition],
        *,
        win_td_targets: Sequence[float] | None = None,
        win_td_mask: Sequence[bool] | None = None,
        survival_targets: Sequence[Sequence[float]] | None = None,
        survival_mask: Sequence[Sequence[bool]] | None = None,
        survival_mc_targets: Sequence[Sequence[float]] | None = None,
        survival_mc_mask: Sequence[Sequence[bool]] | None = None,
    ) -> dict[str, float]:
        if not batch:
            raise ValueError("cannot train on an empty batch")
        if (win_td_targets is None) != (win_td_mask is None):
            raise ValueError(
                "win_td_targets and win_td_mask must be set together"
            )
        if win_td_targets is not None:
            if (
                len(win_td_targets) != len(batch)
                or len(win_td_mask) != len(batch)
            ):
                raise ValueError(
                    "win-TD targets/mask must match the batch size"
                )
            for target in win_td_targets:
                if not math.isfinite(target) or not 0.0 <= target <= 1.0:
                    raise ValueError(
                        f"win-TD target must be in [0, 1], got {target!r}"
                    )
            for keep in win_td_mask:
                if not isinstance(keep, bool):
                    raise ValueError("win-TD mask entries must be bool")
        if (survival_targets is None) != (survival_mask is None):
            raise ValueError(
                "survival_targets and survival_mask must be set together"
            )
        mix = self.survival_mc_mix
        if mix > 0.0 and (
            (survival_mc_targets is None) != (survival_mc_mask is None)
        ):
            raise ValueError(
                "survival_mc_targets and survival_mc_mask must be set together"
            )
        if self.q_survival_weight > 0.0:
            if mix < 1.0 and survival_targets is None:
                raise ValueError(
                    "q_survival_weight is positive but no survival targets "
                    "were supplied; pass survival_targets/mask or disable the "
                    "survival loss"
                )
            if mix > 0.0 and survival_mc_targets is None:
                raise ValueError(
                    "q_survival_weight is positive and survival_mc_mix > 0 "
                    "but no survival MC targets were supplied; pass "
                    "survival_mc_targets/mask or set survival_mc_mix to 0"
                )
        if survival_targets is not None:
            _validate_survival_target_rows(
                survival_targets, survival_mask, len(batch), label="survival"
            )
        if survival_mc_targets is not None and mix > 0.0:
            _validate_survival_target_rows(
                survival_mc_targets,
                survival_mc_mask,
                len(batch),
                label="survival MC",
            )

        state_tensors = entity_states_to_tensors(
            [transition.observation for transition in batch],
            device=self.device,
        )
        current_actions, current_mask = _pad_action_features(
            [transition.action_features for transition in batch],
            [transition.action_mask for transition in batch],
            device=self.device,
        )
        chosen = torch.tensor(
            [transition.action_index for transition in batch],
            dtype=torch.long,
            device=self.device,
        )
        rewards = torch.tensor(
            [transition.reward for transition in batch],
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.tensor(
            [transition.done for transition in batch],
            dtype=torch.bool,
            device=self.device,
        )
        truncated = torch.tensor(
            [transition.truncated for transition in batch],
            dtype=torch.bool,
            device=self.device,
        )
        td_mask = ~truncated
        win_targets = torch.tensor(
            [bool(transition.win_target) for transition in batch],
            dtype=torch.float32,
            device=self.device,
        )
        win_mask_tensor = torch.tensor(
            [transition.win_mask for transition in batch],
            dtype=torch.bool,
            device=self.device,
        )
        final_antes = [
            transition.final_ante
            if transition.final_ante is not None
            else 1
            for transition in batch
        ]
        depth_mask = torch.tensor(
            [
                transition.final_ante is not None
                for transition in batch
            ],
            dtype=torch.bool,
            device=self.device,
        )
        depth_targets = torch.tensor(
            [_depth_index(int(ante)) for ante in final_antes],
            dtype=torch.long,
            device=self.device,
        )
        survival_target_tensor: Tensor | None = None
        survival_mask_tensor: Tensor | None = None
        if survival_targets is not None:
            survival_target_tensor = torch.tensor(
                [
                    [
                        float(value) if bool(valid) else 0.0
                        for value, valid in zip(row, mask_row)
                    ]
                    for row, mask_row in zip(
                        survival_targets, survival_mask
                    )
                ],
                dtype=torch.float32,
                device=self.device,
            )
            survival_mask_tensor = torch.tensor(
                [[bool(value) for value in row] for row in survival_mask],
                dtype=torch.bool,
                device=self.device,
            )
        survival_mc_target_tensor: Tensor | None = None
        survival_mc_mask_tensor: Tensor | None = None
        if survival_mc_targets is not None and mix > 0.0:
            survival_mc_target_tensor = torch.tensor(
                [
                    [
                        float(value) if bool(valid) else 0.0
                        for value, valid in zip(row, mask_row)
                    ]
                    for row, mask_row in zip(
                        survival_mc_targets, survival_mc_mask
                    )
                ],
                dtype=torch.float32,
                device=self.device,
            )
            survival_mc_mask_tensor = torch.tensor(
                [
                    [bool(value) for value in row]
                    for row in survival_mc_mask
                ],
                dtype=torch.bool,
                device=self.device,
            )

        current_primary_refs, current_secondary_refs = (
            _action_reference_tensors(
                self.model,
                batch,
                attribute="action_refs",
                device=self.device,
            )
        )
        self.model.eval()
        with _autocast(self.device, self.amp_enabled):
            output = self.model(
                **state_tensors,
                action_features=current_actions,
                action_mask=current_mask,
                action_primary_refs=current_primary_refs,
                action_secondary_refs=current_secondary_refs,
            )
        q_return_chosen = output.q_return.gather(
            1, chosen.unsqueeze(1)
        ).squeeze(1)
        q_win_chosen = output.q_win_logits.gather(
            1, chosen.unsqueeze(1)
        ).squeeze(1)
        q_depth_chosen = output.q_depth_logits.gather(
            1,
            chosen.unsqueeze(1)
            .unsqueeze(2)
            .expand(-1, -1, output.q_depth_logits.shape[-1]),
        ).squeeze(1)
        q_survival_chosen: Tensor | None = None
        needs_survival_logits = (
            mix < 1.0 and survival_target_tensor is not None
        ) or (
            mix > 0.0 and survival_mc_target_tensor is not None
        )
        if needs_survival_logits:
            if output.q_survival_logits is None:
                raise ValueError(
                    "survival targets were supplied but the model has no "
                    "q_survival_logits head; load a survival_v1 checkpoint"
                )
            q_survival_chosen = output.q_survival_logits.gather(
                1,
                chosen.unsqueeze(1)
                .unsqueeze(2)
                .expand(-1, -1, SURVIVAL_HORIZONS),
            ).squeeze(1).float()

        targets = rewards.clone()
        next_indices = [
            index
            for index, transition in enumerate(batch)
            if not transition.done and not transition.truncated
        ]
        needs_next_state = self.q_return_weight > 0.0 or (
            self.q_win_target_mode in ("win-td", "win-td-event")
            and win_td_targets is None
        )
        next_win_probability: Tensor | None = None
        if needs_next_state and next_indices:
            next_tokens = [batch[index].next_observation for index in next_indices]
            if any(tokens is None for tokens in next_tokens):  # pragma: no cover
                raise OnlineQError("non-terminal transition is missing its next state")
            next_state_tensors = entity_states_to_tensors(
                next_tokens, device=self.device
            )
            next_actions, next_mask = _pad_action_features(
                [batch[index].next_action_features for index in next_indices],
                [batch[index].next_action_mask for index in next_indices],
                device=self.device,
            )
            next_primary_refs, next_secondary_refs = (
                _action_reference_tensors(
                    self.model,
                    [batch[index] for index in next_indices],
                    attribute="next_action_refs",
                    device=self.device,
                )
            )
            with torch.no_grad(), _autocast(
                self.device, self.amp_enabled
            ):
                online_next_output = self.model(
                    **next_state_tensors,
                    action_features=next_actions,
                    action_mask=next_mask,
                    action_primary_refs=next_primary_refs,
                    action_secondary_refs=next_secondary_refs,
                )
                target_next_output = self.target_model(
                    **next_state_tensors,
                    action_features=next_actions,
                    action_mask=next_mask,
                    action_primary_refs=next_primary_refs,
                    action_secondary_refs=next_secondary_refs,
                )
                online_next = online_next_output.q_return
                target_next = target_next_output.q_return
                masked_online = online_next.masked_fill(
                    ~next_mask, torch.finfo(online_next.dtype).min
                )
                best_action = masked_online.argmax(dim=1)
                next_value = target_next.gather(
                    1, best_action.unsqueeze(1)
                ).squeeze(1)

                online_next_win = online_next_output.q_win_logits
                target_next_win = target_next_output.q_win_logits
                masked_online_win = online_next_win.masked_fill(
                    ~next_mask, torch.finfo(online_next_win.dtype).min
                )
                best_win_action = masked_online_win.argmax(dim=1)
                next_win_probability = torch.sigmoid(
                    target_next_win.gather(
                        1, best_win_action.unsqueeze(1)
                    ).squeeze(1)
                )
            targets[next_indices] = (
                rewards[next_indices] + self.gamma * next_value
            )

        if self.q_return_weight > 0.0 and td_mask.any():
            q_return_loss = F.smooth_l1_loss(
                q_return_chosen[td_mask], targets[td_mask]
            )
        else:
            q_return_loss = q_return_chosen.sum() * 0.0

        if self.q_win_target_mode in ("win-td", "win-td-event"):
            probe_rows: list[int] = []
            mc_rows: list[int] = []
        else:
            probe_rows = [
                index
                for index, transition in enumerate(batch)
                if transition.q_win_targets is not None
            ]
            mc_rows = [
                index
                for index, transition in enumerate(batch)
                if transition.q_win_targets is None
                and transition.win_mask
            ]
        q_win_loss = q_win_chosen.sum() * 0.0
        q_win_label_count = 0
        q_win_target_total = 0.0
        q_win_positive_total = 0.0
        if probe_rows:
            probe_targets = torch.zeros_like(output.q_win_logits)
            probe_mask = torch.zeros_like(
                output.q_win_logits, dtype=torch.bool
            )
            for index in probe_rows:
                transition = batch[index]
                targets_row = transition.q_win_targets
                mask_row = transition.q_win_target_mask
                if targets_row is None or mask_row is None:  # pragma: no cover
                    raise OnlineQError("probe transition is missing its targets")
                count = len(targets_row)
                probe_targets[index, :count] = torch.tensor(
                    targets_row,
                    dtype=probe_targets.dtype,
                    device=self.device,
                )
                target_mask = torch.tensor(
                    mask_row, dtype=torch.bool, device=self.device
                )
                probe_mask[index, :count] = (
                    target_mask & current_mask[index, :count]
                )
            if probe_mask.any():
                selected_targets = probe_targets[probe_mask]
                selected_logits = output.q_win_logits[probe_mask]
                probe_loss = F.binary_cross_entropy_with_logits(
                    selected_logits, selected_targets
                )
                count = int(probe_mask.sum())
                q_win_label_count += count
                q_win_target_total += float(selected_targets.sum())
                q_win_positive_total += float(
                    (selected_targets >= 0.5).sum()
                )
                q_win_loss = q_win_loss + probe_loss * count
        if mc_rows:
            mc_index = torch.tensor(
                mc_rows, dtype=torch.long, device=self.device
            )
            mc_loss = F.binary_cross_entropy_with_logits(
                q_win_chosen[mc_index],
                win_targets[mc_index],
                pos_weight=torch.tensor(
                    [self.positive_class_weight],
                    dtype=torch.float32,
                    device=self.device,
                ),
            )
            count = len(mc_rows)
            q_win_label_count += count
            q_win_target_total += float(win_targets[mc_index].sum())
            q_win_positive_total += float(
                (win_targets[mc_index] >= 0.5).sum()
            )
            q_win_loss = q_win_loss + mc_loss * count
        q_win_td_error_abs_mean = 0.0
        q_win_td_error_p90 = 0.0
        if self.q_win_target_mode in ("win-td", "win-td-event"):
            if any(
                transition.q_win_targets is not None
                for transition in batch
            ):
                raise OnlineQError(
                    "win-TD batches must not contain probe q_win targets"
                )
            if win_td_targets is not None:
                win_td_target_tensor = torch.tensor(
                    win_td_targets,
                    dtype=torch.float32,
                    device=self.device,
                )
                win_td_valid = (
                    torch.tensor(
                        win_td_mask,
                        dtype=torch.bool,
                        device=self.device,
                    )
                    & td_mask
                )
            else:
                win_td_target_tensor = torch.zeros_like(q_win_chosen)
                terminal_rows = [
                    index
                    for index, transition in enumerate(batch)
                    if transition.done and not transition.truncated
                ]
                if terminal_rows:
                    terminal_index = torch.tensor(
                        terminal_rows,
                        dtype=torch.long,
                        device=self.device,
                    )
                    win_td_target_tensor[terminal_index] = win_targets[
                        terminal_index
                    ]
                if next_indices:
                    if next_win_probability is None:  # pragma: no cover
                        raise OnlineQError(
                            "win-TD next-state probability is missing"
                        )
                    for position, index in enumerate(next_indices):
                        win_td_target_tensor[index] = (
                            next_win_probability[position]
                        )
                win_td_valid = td_mask
            if win_td_valid.any():
                selected_win_targets = win_td_target_tensor[win_td_valid]
                q_win_loss = F.binary_cross_entropy_with_logits(
                    q_win_chosen[win_td_valid],
                    selected_win_targets,
                )
                q_win_label_count = int(win_td_valid.sum())
                q_win_target_total = float(
                    selected_win_targets.sum()
                )
                q_win_positive_total = float(
                    (selected_win_targets >= 0.5).sum()
                )
                errors = (
                    torch.sigmoid(q_win_chosen[win_td_valid])
                    - selected_win_targets
                ).abs()
                q_win_td_error_abs_mean = float(errors.detach().mean())
                q_win_td_error_p90 = float(
                    percentile(
                        errors.detach().cpu().tolist(),
                        90.0,
                    )
                )
            else:
                q_win_loss = q_win_chosen.sum() * 0.0
                q_win_label_count = 0
                q_win_target_total = 0.0
                q_win_positive_total = 0.0
        if (
            q_win_label_count
            and self.q_win_target_mode not in ("win-td", "win-td-event")
        ):
            q_win_loss = q_win_loss / q_win_label_count

        if depth_mask.any():
            depth_losses = F.cross_entropy(
                q_depth_chosen, depth_targets, reduction="none"
            )
            q_depth_loss = depth_losses[depth_mask].mean()
        else:
            q_depth_loss = q_depth_chosen.sum() * 0.0

        td_valid: Tensor | None = None
        td_bce: Tensor | None = None
        q_survival_valid_count = 0
        td_weight_total = 0.0
        td_loss_tensor = q_depth_loss.new_zeros(())
        if (
            q_survival_chosen is not None
            and mix < 1.0
            and survival_target_tensor is not None
        ):
            if survival_mask_tensor is None:  # pragma: no cover
                raise OnlineQError("survival mask tensor is missing")
            # Truncation is defensive suppression only: a survival target is
            # never trustworthy on a truncated sample. The chosen action is
            # always legal, so the chosen row needs no extra mask.
            td_valid = survival_mask_tensor & ~truncated.unsqueeze(1)
            q_survival_valid_count = int(td_valid.sum())
            if q_survival_valid_count:
                td_bce = F.binary_cross_entropy_with_logits(
                    q_survival_chosen,
                    survival_target_tensor,
                    reduction="none",
                ).float()
                survival_weight_grid = self.survival_loss_weights[
                    None, :
                ].expand_as(td_bce)
                selected_weights = survival_weight_grid[td_valid]
                td_weight_total = float(selected_weights.sum())
                if td_weight_total > 0.0:
                    td_loss_tensor = (
                        (td_bce * survival_weight_grid)[td_valid].sum()
                        / selected_weights.sum()
                    )
                else:
                    td_loss_tensor = td_bce.sum() * 0.0
            else:
                td_loss_tensor = q_survival_chosen.sum() * 0.0

        mc_valid: Tensor | None = None
        mc_bce: Tensor | None = None
        q_survival_mc_valid_count = 0
        q_survival_mc_weight_total = 0.0
        q_survival_mc_missing = 0
        mc_loss_tensor = q_depth_loss.new_zeros(())
        if (
            q_survival_chosen is not None
            and mix > 0.0
            and survival_mc_target_tensor is not None
            and survival_mc_mask_tensor is not None
        ):
            raw_mc_valid = survival_mc_mask_tensor & ~truncated.unsqueeze(1)
            episode_indices = [-1] * len(batch)
            episode_index_by_id: dict[int, int] = {}
            for row_index, transition in enumerate(batch):
                episode_id = transition.episode_id
                if episode_id is None:
                    continue
                episode_indices[row_index] = episode_index_by_id.setdefault(
                    episode_id, len(episode_index_by_id)
                )
            episode_index_tensor = torch.tensor(
                episode_indices, dtype=torch.long, device=self.device
            )
            has_episode = episode_index_tensor >= 0
            q_survival_mc_missing = int(
                (raw_mc_valid.any(dim=1) & ~has_episode).sum()
            )
            # A valid MC label without an episode id cannot be episode
            # balanced, so it is masked and counted rather than down-weighted
            # as if it were an independent row.
            mc_valid = raw_mc_valid & has_episode.unsqueeze(1)
            mc_bce = F.binary_cross_entropy_with_logits(
                q_survival_chosen,
                survival_mc_target_tensor,
                reduction="none",
            ).float()
            same_episode = (
                episode_index_tensor.unsqueeze(1)
                == episode_index_tensor.unsqueeze(0)
            ).to(mc_bce.dtype)
            valid_float = mc_valid.to(mc_bce.dtype)
            pair_counts = same_episode @ valid_float
            pair_weights = (
                self.survival_loss_weights.unsqueeze(0)
                / pair_counts.clamp(min=1.0)
            ) * valid_float
            pair_weight_total = pair_weights.sum()
            q_survival_mc_weight_total = float(pair_weight_total)
            if q_survival_mc_weight_total > 0.0:
                mc_loss_tensor = (
                    (mc_bce * pair_weights).sum() / pair_weight_total
                )
            else:
                mc_loss_tensor = mc_bce.sum() * 0.0

        td_requested = mix < 1.0
        mc_requested = mix > 0.0
        td_active = td_requested and td_weight_total > 0.0
        mc_active = mc_requested and q_survival_mc_weight_total > 0.0
        parts: list[tuple[float, Tensor]] = []
        if td_active:
            parts.append((1.0 - mix, td_loss_tensor))
        if mc_active:
            parts.append((mix, mc_loss_tensor))
        q_survival_mc_mix_effective = 0.0
        q_survival_mc_fallback_batches = 0.0
        if parts:
            coefficient_total = sum(weight for weight, _ in parts)
            survival_loss = (
                sum(weight * loss for weight, loss in parts)
                / coefficient_total
            )
            if mc_active:
                q_survival_mc_mix_effective = mix / coefficient_total
        else:
            survival_loss = q_depth_loss.new_zeros(())
        if 0.0 < mix < 1.0 and (not td_active or not mc_active):
            q_survival_mc_fallback_batches = 1.0

        loss = (
            self.q_return_weight * q_return_loss
            + self.q_win_weight * q_win_loss
            + self.q_depth_weight * q_depth_loss
            + self.q_survival_weight * survival_loss
        )

        has_return = self.q_return_weight > 0.0 and bool(td_mask.any())
        has_win = self.q_win_weight > 0.0 and q_win_label_count > 0
        has_depth = self.q_depth_weight > 0.0 and bool(depth_mask.any())
        has_survival = self.q_survival_weight > 0.0 and bool(parts)
        # Survival batches frequently contain only already-cleared horizons.
        # When no configured loss has a single valid label, a backward pass
        # would contribute nothing, so skip the optimizer step entirely.
        skip_update = not (has_return or has_win or has_depth or has_survival)

        link_stats: dict[str, float] = {}
        if not skip_update:
            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if self.gradient_clip > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [
                            parameter
                            for parameter in self.model.parameters()
                            if parameter.requires_grad
                        ],
                        self.gradient_clip,
                    )
            else:
                loss.backward()
                if self.gradient_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        [
                            parameter
                            for parameter in self.model.parameters()
                            if parameter.requires_grad
                        ],
                        self.gradient_clip,
                    )
            if self.model.config.action_link_mode != "none":
                for name in (
                    "action_primary_proj",
                    "action_secondary_proj",
                ):
                    module = getattr(self.model, name, None)
                    if module is None:
                        continue
                    gradient = module.weight.grad
                    link_stats[f"q_win_link_{name}_grad_norm"] = (
                        float(gradient.detach().norm())
                        if gradient is not None
                        else 0.0
                    )
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            if self.model.config.action_link_mode != "none":
                for name in (
                    "action_primary_proj",
                    "action_secondary_proj",
                ):
                    module = getattr(self.model, name, None)
                    if module is None:
                        continue
                    link_stats[f"q_win_link_{name}_weight_norm"] = float(
                        module.weight.detach().norm()
                    )
        with torch.no_grad():
            q_win_probs = torch.sigmoid(output.q_win_logits)
            chosen_q_win_prob = q_win_probs.gather(
                1, chosen.unsqueeze(1)
            ).squeeze(1)
            legal_max = q_win_probs.masked_fill(
                ~current_mask, -1.0
            ).max(dim=1).values
            legal_min = q_win_probs.masked_fill(
                ~current_mask, 2.0
            ).min(dim=1).values
            chosen_rank = (
                (output.q_win_logits > q_win_chosen.unsqueeze(1))
                & current_mask
            ).sum(dim=1) + 1
        q_win_mc_outcome_mean = (
            float(win_targets[win_mask_tensor].mean())
            if win_mask_tensor.any()
            else 0.0
        )
        result = {
            "loss": float(loss.detach()),
            "q_return_loss": float(q_return_loss.detach()),
            "q_win_loss": float(q_win_loss.detach()),
            "q_depth_loss": float(q_depth_loss.detach()),
            "target_mean": (
                float(targets.detach()[td_mask].mean())
                if td_mask.any()
                else 0.0
            ),
            "q_mean": float(q_return_chosen.detach().mean()),
            "q_win_prob": float(chosen_q_win_prob.mean()),
            "q_win_prob_legal_mean": float(q_win_probs[current_mask].mean()),
            "q_win_prob_spread": float((legal_max - legal_min).mean()),
            "q_win_chosen_rank": float(chosen_rank.float().mean()),
            "q_win_labels": float(q_win_label_count),
            "q_win_target_mean": (
                q_win_target_total / q_win_label_count
                if q_win_label_count
                else 0.0
            ),
            "q_win_positive_rate": (
                q_win_positive_total / q_win_label_count
                if q_win_label_count
                else 0.0
            ),
            "q_win_mc_outcome_mean": q_win_mc_outcome_mean,
            "q_survival_loss": float(survival_loss.detach()),
            "q_survival_weight": self.q_survival_weight,
            "q_survival_labels": float(q_survival_valid_count),
            "q_survival_valid_count": float(q_survival_valid_count),
            "q_survival_td_loss": float(td_loss_tensor.detach()),
            "q_survival_mc_loss": float(mc_loss_tensor.detach()),
            "q_survival_mc_mix": mix,
            "q_survival_mc_mix_effective": q_survival_mc_mix_effective,
            "q_survival_mc_valid_count": float(
                q_survival_mc_valid_count
            ),
            "q_survival_mc_weight_sum": q_survival_mc_weight_total,
            "q_survival_mc_fallback_batches": (
                q_survival_mc_fallback_batches
            ),
            "q_survival_mc_missing_episode": float(q_survival_mc_missing),
            "q_survival_td_mc_abs_diff": 0.0,
            "q_survival_skipped_update": 1.0 if skip_update else 0.0,
        }
        if (
            td_valid is not None
            and mc_valid is not None
            and survival_target_tensor is not None
            and survival_mc_target_tensor is not None
        ):
            joint_valid = td_valid & mc_valid
            if joint_valid.any():
                result["q_survival_td_mc_abs_diff"] = float(
                    (
                        survival_target_tensor[joint_valid]
                        - survival_mc_target_tensor[joint_valid]
                    )
                    .abs()
                    .mean()
                )
        survival_probabilities = (
            torch.sigmoid(q_survival_chosen.detach())
            if q_survival_chosen is not None
            else None
        )
        td_bce_detached = (
            td_bce.detach() if td_bce is not None else None
        )
        for horizon_index in range(SURVIVAL_HORIZONS):
            suffix = f"_ante_{horizon_index + 1}"
            valid_horizon = (
                td_valid[:, horizon_index]
                if td_valid is not None
                else None
            )
            count_horizon = (
                int(valid_horizon.sum())
                if valid_horizon is not None
                else 0
            )
            result["q_survival_valid_count" + suffix] = float(
                count_horizon
            )
            if (
                td_bce_detached is not None
                and survival_target_tensor is not None
                and survival_probabilities is not None
                and valid_horizon is not None
                and count_horizon
            ):
                result["q_survival_loss" + suffix] = float(
                    td_bce_detached[:, horizon_index][
                        valid_horizon
                    ].mean()
                )
                result["q_survival_target_mean" + suffix] = float(
                    survival_target_tensor[:, horizon_index][
                        valid_horizon
                    ].mean()
                )
                result["q_survival_prob_mean" + suffix] = float(
                    survival_probabilities[:, horizon_index][
                        valid_horizon
                    ].mean()
                )
            else:
                result["q_survival_loss" + suffix] = 0.0
                result["q_survival_target_mean" + suffix] = 0.0
                result["q_survival_prob_mean" + suffix] = 0.0

        mc_bce_detached = (
            mc_bce.detach() if mc_bce is not None else None
        )
        mc_metric_rows = [[0.0] * SURVIVAL_HORIZONS for _ in range(6)]
        if (
            mc_bce_detached is not None
            and survival_mc_target_tensor is not None
            and survival_probabilities is not None
            and mc_valid is not None
        ):
            valid_float = mc_valid.to(mc_bce_detached.dtype)
            counts = valid_float.sum(dim=0)
            safe_counts = counts.clamp(min=1.0)
            bce_horizon = (
                mc_bce_detached * valid_float
            ).sum(dim=0) / safe_counts
            target_horizon = (
                survival_mc_target_tensor * valid_float
            ).sum(dim=0) / safe_counts
            prob_horizon = (
                survival_probabilities * valid_float
            ).sum(dim=0) / safe_counts
            positive_horizon = (
                (survival_mc_target_tensor >= 0.5).to(valid_float.dtype)
                * valid_float
            ).sum(dim=0)
            negative_horizon = counts - positive_horizon
            # One device-to-host transfer for all per-horizon MC metrics.
            stacked = torch.stack(
                [
                    counts,
                    bce_horizon,
                    target_horizon,
                    prob_horizon,
                    positive_horizon,
                    negative_horizon,
                ],
                dim=0,
            )
            mc_metric_rows = stacked.detach().cpu().tolist()
            q_survival_mc_valid_count = int(sum(mc_metric_rows[0]))
        for horizon_index in range(SURVIVAL_HORIZONS):
            suffix = f"_ante_{horizon_index + 1}"
            result["q_survival_mc_valid_count" + suffix] = float(
                mc_metric_rows[0][horizon_index]
            )
            result["q_survival_mc_loss" + suffix] = float(
                mc_metric_rows[1][horizon_index]
            )
            result["q_survival_mc_target_mean" + suffix] = float(
                mc_metric_rows[2][horizon_index]
            )
            result["q_survival_mc_prob_mean" + suffix] = float(
                mc_metric_rows[3][horizon_index]
            )
            result["q_survival_mc_positive_count" + suffix] = float(
                mc_metric_rows[4][horizon_index]
            )
            result["q_survival_mc_negative_count" + suffix] = float(
                mc_metric_rows[5][horizon_index]
            )
        result["q_survival_mc_valid_count"] = float(
            q_survival_mc_valid_count
        )
        if self.q_win_target_mode in ("win-td", "win-td-event"):
            result["q_win_td_error_abs_mean"] = q_win_td_error_abs_mean
            result["q_win_td_error_p90"] = q_win_td_error_p90
        result.update(link_stats)
        return result


# --- offline Q pretraining --------------------------------------------------


def _q_sample_indices(dataset: ShardDataset) -> list[int]:
    """Collect global sample indices that carry at least one Q target."""

    indices: list[int] = []
    for shard_id, shard in enumerate(dataset.shards):
        if shard.q_samples == 0:
            continue
        arrays = dataset._load_shard(shard.index)
        start = int(dataset._shard_starts[shard_id])
        local_count = len(dataset._shard_locals[shard_id])
        for local in range(local_count):
            action_start = int(arrays.action_offsets[local])
            action_end = int(arrays.action_offsets[local + 1])
            if action_end <= action_start:
                continue
            if bool(arrays.q_loss_mask[action_start:action_end].any()):
                indices.append(start + local)
    return indices


def pretrain_q(
    *,
    model: EntityTransformer,
    dataset: ShardDataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    reward_config: RewardConfig,
    q_win_weight: float,
    q_depth_weight: float,
    gradient_clip: float,
    seed: int,
    scope: str = "last_block",
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Pretrain Q heads on existing prepared-corpus search-Q samples."""

    if model.config.action_link_mode != "none":
        raise OnlineQError(
            "offline Q pretraining does not support entity-linked actions; "
            "regenerate the corpus with reference metadata or use unlinked "
            "mode"
        )
    if _deck_context_mode(model) == "set_v1":
        raw_version = getattr(
            getattr(dataset, "corpus", None),
            "deck_context_version",
            0,
        )
        try:
            corpus_version = int(raw_version)
        except (TypeError, ValueError):
            corpus_version = 0
        if corpus_version != DECK_CONTEXT_VERSION:
            raise OnlineQError(
                "offline Q corpus deck context version "
                f"{corpus_version} does not match {DECK_CONTEXT_VERSION}; "
                "deck_context_mode 'set_v1' requires a corpus prepared from "
                "schema-4 observations with public deck cards"
            )
    if epochs <= 0:
        return {"enabled": False, "epochs": 0, "samples": 0}
    indices = _q_sample_indices(dataset)
    if not indices:
        return {"enabled": False, "epochs": 0, "samples": 0}
    if progress is not None:
        progress(f"offline Q samples: {len(indices)}")

    set_q_train_scope(model, scope)
    model.eval()
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    rng = random.Random(seed)
    metrics: list[dict[str, float]] = []

    for epoch in range(epochs):
        order = list(indices)
        rng.shuffle(order)
        for offset in range(0, len(order), batch_size):
            chunk = order[offset : offset + batch_size]
            batch = dataset.make_training_batch(chunk)
            tensors = entity_batch_to_tensors(batch.entity, device=device)
            actions = batch.action_features.to(device)
            action_mask = batch.action_mask.to(device)
            output = model(
                **tensors,
                action_features=actions,
                action_mask=action_mask,
            )
            q_mask = batch.q_loss_mask.to(device).bool()
            if not bool(q_mask.any()):
                continue
            q_win_targets = batch.q_win_targets.to(device)[q_mask]
            q_depth_targets = batch.q_depth_targets.to(device)[q_mask]
            q_win_logits = output.q_win_logits[q_mask]
            q_depth_logits = output.q_depth_logits[q_mask]
            q_return_values = output.q_return[q_mask]

            win_loss = F.binary_cross_entropy_with_logits(
                q_win_logits, q_win_targets
            )
            depth_loss = -(
                q_depth_targets
                * F.log_softmax(q_depth_logits, dim=-1)
            ).sum(dim=-1).mean()
            ante_values = model.ante_values.to(q_depth_targets.device)
            expected_ante = (q_depth_targets * ante_values).sum(dim=-1)
            pseudo_return = (
                reward_config.win * q_win_targets
                + reward_config.ante * (expected_ante - 1.0)
            ).clamp_min(0.0)
            return_loss = F.smooth_l1_loss(q_return_values, pseudo_return)
            loss = return_loss + q_win_weight * win_loss + q_depth_weight * depth_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if gradient_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(parameters, gradient_clip)
            optimizer.step()
            metrics.append(
                {
                    "loss": float(loss.detach()),
                    "return": float(return_loss.detach()),
                    "win": float(win_loss.detach()),
                    "depth": float(depth_loss.detach()),
                }
            )
        if progress is not None:
            progress(
                f"offline Q epoch {epoch + 1}/{epochs} "
                f"steps={len(metrics)} loss={metrics[-1]['loss']:.4f}"
            )

    return {
        "enabled": True,
        "epochs": epochs,
        "samples": len(indices),
        "steps": len(metrics),
        "scope": scope,
        "final": metrics[-1] if metrics else None,
    }


# --- evaluation -------------------------------------------------------------


def _is_boss_next(observation: Mapping[str, Any]) -> bool:
    if observation.get("boss") is True:
        return True
    next_blind = observation.get("next_blind")
    if isinstance(next_blind, str) and "boss" in next_blind.lower():
        return True
    blind = observation.get("blind")
    return isinstance(blind, str) and "boss" in blind.lower()


def evaluate_policy(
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
    workers: int,
    episode_timeout: float | None,
    completed_episodes: int,
    trigger: str,
    q_head: str = "return",
    policy_weights: Sequence[float] = DEFAULT_POLICY_WEIGHTS,
    fixtures: Sequence[Path] | None = None,
    fixture_ratio: float = 0.0,
    kind: str = "fresh",
    skip_min_ante: int = 0,
    hint_builder: Callable[
        [int | None, random.Random],
        Callable[[Mapping[str, Any]], HintChoice | None],
    ]
    | None = None,
) -> dict[str, Any]:
    """Evaluate greedy Q episodes and measure head agreement/sell preference."""

    if q_head not in ("win", "return", "survival"):
        raise ValueError(
            f"q_head must be 'win', 'return' or 'survival', got {q_head!r}"
        )
    seed_list = tuple(int(seed) for seed in seeds)
    sell_checks = 0
    sell_preferred = 0
    eval_counts: dict[tuple[str, str], int] = {}
    agreement_total = 0
    agreement_matches = 0
    hint_counts: Counter[int] = Counter()
    eval_lock = threading.Lock()

    def select_builder(seed: int | None, rng: random.Random) -> SelectAction:
        del seed, rng
        episode_cleared = 0

        def select(
            decision: Mapping[str, Any],
            tokens: EntityTokens,
            rows: tuple[tuple[float, ...], ...],
            positions: tuple[int, ...],
        ) -> int:
            nonlocal sell_checks, sell_preferred, agreement_total, agreement_matches
            nonlocal episode_cleared
            legal = _legal_actions(decision)
            kinds = [_action_kind(entry.get("key")) for entry in legal]
            stage = decision.get("stage")
            stage_key = stage if isinstance(stage, str) else "unknown"
            ante = _as_int(decision.get("ante"), 1)
            active_positions = filter_effective_positions(
                stage=stage_key,
                ante=ante,
                legal=legal,
                positions=positions,
                skip_min_ante=skip_min_ante,
            )

            observation = decision.get("observation")
            observation_map = (
                observation
                if isinstance(observation, Mapping)
                else {}
            )
            episode_cleared = cleared_through(
                observation_map, previous=episode_cleared
            )
            cleared = episode_cleared
            references = None
            if (
                getattr(model.config, "action_link_mode", "none")
                != "none"
            ):
                model_vocab = getattr(model, "entity_vocab", None)
                if not isinstance(model_vocab, EntityVocab):
                    raise EpisodeFailure(
                        "linked model is missing its entity vocabulary"
                    )
                references = tuple(
                    resolve_action_refs(
                        entry, observation_map, model_vocab
                    )
                    for entry in legal
                )
            return_values = q_return_values(
                model,
                tokens,
                rows,
                device=device,
                positions=active_positions,
                references=references,
            )
            win_values = q_win_values(
                model,
                tokens,
                rows,
                device=device,
                positions=active_positions,
                references=references,
            )
            return_choice = epsilon_greedy_action(
                return_values, active_positions, epsilon=0.0
            )
            win_choice = epsilon_greedy_action(
                win_values, active_positions, epsilon=0.0
            )
            with eval_lock:
                agreement_total += 1
                if return_choice == win_choice:
                    agreement_matches += 1

            observation = decision.get("observation")
            if q_head == "return":
                primary_values: Sequence[float] = return_values
                chosen = return_choice
            elif q_head == "win":
                primary_values = win_values
                chosen = win_choice
            else:
                survival_values = q_survival_values(
                    model,
                    tokens,
                    rows,
                    cleared=cleared,
                    policy_weights=policy_weights,
                    device=device,
                    positions=active_positions,
                    references=references,
                )
                primary_values = survival_values
                chosen = epsilon_greedy_action(
                    survival_values, active_positions, epsilon=0.0
                )
            if 0 <= chosen < len(kinds):
                with eval_lock:
                    key = (stage_key, kinds[chosen])
                    eval_counts[key] = eval_counts.get(key, 0) + 1

            if (
                isinstance(observation, Mapping)
                and stage == "shop"
                and _is_boss_next(observation)
            ):
                sell_positions = [
                    position
                    for position in positions
                    if 0 <= position < len(kinds) and kinds[position] == "sell_joker"
                ]
                keep_positions = [
                    position
                    for position in positions
                    if position not in sell_positions
                ]
                if sell_positions and keep_positions:
                    sell_best = max(
                        primary_values[position] for position in sell_positions
                    )
                    keep_best = max(
                        primary_values[position] for position in keep_positions
                    )
                    with eval_lock:
                        sell_checks += 1
                        if sell_best > keep_best:
                            sell_preferred += 1
            return chosen

        return select

    counted_hint_builder = None
    if hint_builder is not None:
        def counted_hint_builder(
            seed: int | None, rng: random.Random
        ) -> Callable[[Mapping[str, Any]], HintChoice | None]:
            base = hint_builder(seed, rng)

            def select(decision: Mapping[str, Any]) -> HintChoice | None:
                choice = base(decision)
                if choice is not None:
                    with eval_lock:
                        hint_counts[choice.index] += 1
                return choice

            return select

    results = collect_batch(
        vocab=vocab,
        env_bin=env_bin,
        config=config,
        start_episode=0,
        count=len(seed_list),
        seed_base=seed_list[0] if seed_list else 0,
        ante_cap=ante_cap,
        max_steps=max_steps,
        deck=deck,
        stake=stake,
        reward_config=RewardConfig(),
        select_builder=select_builder,
        workers=workers,
        episode_timeout=episode_timeout,
        fixtures=fixtures,
        fixture_ratio=fixture_ratio,
        hint_builder=counted_hint_builder,
        skip_min_ante=skip_min_ante,
        deck_context_mode=_deck_context_mode(model),
    )

    wins = 0
    final_antes: list[int] = []
    final_monies: list[float] = []
    money_spent_values: list[float] = []
    clear_monies: list[float] = []
    death_monies: list[float] = []
    clear_spend: list[float] = []
    death_spend: list[float] = []
    joker_buys_total = 0
    joker_sells_total = 0
    same_shop_joker_roundtrips_total = 0
    steps: list[int] = []
    end_reasons: dict[str, int] = {}
    failures: list[dict[str, Any]] = []
    fixture_episodes = 0
    fixture_antes: list[int] = []
    fixture_gains: list[int] = []
    for index, seed, episode, error in results:
        if error is not None or episode is None:
            failures.append({"seed": seed, "error": str(error)[:500]})
            continue
        result = episode.result
        final_ante = int(result["final_ante"])
        won = result.get("win") is True
        if won:
            wins += 1
        final_antes.append(final_ante)
        steps.append(int(result.get("steps", 0)))
        reason = str(result.get("end_reason", "unknown"))
        end_reasons[reason] = end_reasons.get(reason, 0) + 1
        if episode.final_money is not None:
            final_monies.append(float(episode.final_money))
            if won:
                clear_monies.append(float(episode.final_money))
            elif reason != "step_cap":
                death_monies.append(float(episode.final_money))
        money_spent_values.append(float(episode.money_spent))
        if won:
            clear_spend.append(float(episode.money_spent))
        elif reason != "step_cap":
            death_spend.append(float(episode.money_spent))
        joker_buys_total += episode.joker_buys
        joker_sells_total += episode.joker_sells
        same_shop_joker_roundtrips_total += (
            episode.same_shop_joker_roundtrips
        )
        if episode.fixture is not None:
            fixture_episodes += 1
            fixture_antes.append(final_ante)
            start_ante = episode.start_ante
            if start_ante is not None:
                fixture_gains.append(max(0, final_ante - start_ante))

    valid_count = len(final_antes)
    return {
        "episode": int(completed_episodes),
        "trigger": trigger,
        "kind": kind,
        "seeds": list(seed_list),
        "episodes": len(seed_list),
        "wins": wins,
        "losses": valid_count - wins,
        "win_rate": wins / len(seed_list) if seed_list else 0.0,
        "mean_final_ante": (sum(final_antes) / len(final_antes)) if final_antes else None,
        "mean_final_money": (
            sum(final_monies) / len(final_monies)
            if final_monies
            else None
        ),
        "mean_money_spent": (
            sum(money_spent_values) / len(money_spent_values)
            if money_spent_values
            else None
        ),
        "mean_money_at_clear": (
            sum(clear_monies) / len(clear_monies)
            if clear_monies
            else None
        ),
        "mean_money_at_death": (
            sum(death_monies) / len(death_monies)
            if death_monies
            else None
        ),
        "mean_money_spent_clear": (
            sum(clear_spend) / len(clear_spend)
            if clear_spend
            else None
        ),
        "mean_money_spent_death": (
            sum(death_spend) / len(death_spend)
            if death_spend
            else None
        ),
        "joker_buys": joker_buys_total,
        "joker_sells": joker_sells_total,
        "same_shop_joker_roundtrips": (
            same_shop_joker_roundtrips_total
        ),
        "same_shop_joker_roundtrip_rate": (
            same_shop_joker_roundtrips_total / joker_buys_total
            if joker_buys_total
            else None
        ),
        "median_final_ante": float(statistics.median(final_antes)) if final_antes else None,
        "p90_final_ante": percentile(final_antes, 90.0) if final_antes else None,
        "max_final_ante": max(final_antes) if final_antes else None,
        "mean_steps": (sum(steps) / len(steps)) if steps else None,
        "end_reasons": dict(sorted(end_reasons.items())),
        "failures": len(failures),
        "failure_seeds": [item["seed"] for item in failures],
        "failure_examples": failures[:5],
        "fixture_episodes": fixture_episodes,
        "mean_fixture_ante_gain": (
            sum(fixture_gains) / len(fixture_gains)
            if fixture_gains
            else None
        ),
        "sell_checks": sell_checks,
        "sell_preferred": sell_preferred,
        "sell_preference_rate": (sell_preferred / sell_checks) if sell_checks else None,
        "q_head": q_head,
        "q_return_win_agreement": (
            agreement_matches / agreement_total if agreement_total else None
        ),
        "q_return_win_checks": agreement_total,
        "eval_action_counts": {
            f"{stage}/{kind}": count
            for (stage, kind), count in sorted(eval_counts.items())
        },
        "hint_counts": {
            HINT_NAMES[index]: hint_counts.get(index, 0)
            for index in range(HINT_COUNT)
        },
        "valid": bool(seed_list) and not failures,
    }


# --- CLI and training -------------------------------------------------------


def _eval_improves(
    candidate: Mapping[str, Any] | None,
    best: Mapping[str, Any] | None,
) -> bool:
    """Win-first selection with a small mean-ante threshold on zero-win ties."""

    if not improves_on_best(candidate, best):
        return False
    if best is None or candidate is None:
        return True
    candidate_wins = int(candidate.get("wins") or 0)
    best_wins = int(best.get("wins") or 0)
    if candidate_wins > best_wins:
        return True
    if candidate_wins < best_wins:
        return False
    candidate_mean = float(candidate.get("mean_final_ante") or 0.0)
    best_mean = float(best.get("mean_final_ante") or 0.0)
    if candidate_wins > 0:
        return candidate_mean > best_mean
    return candidate_mean >= best_mean + 0.25


def _restore_int(extra: Mapping[str, Any], key: str, default: int = 0) -> int:
    value = extra.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _restore_int_list(extra: Mapping[str, Any], key: str) -> list[int]:
    value = extra.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    result: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        result.append(item)
    return result


def _restore_float_list(extra: Mapping[str, Any], key: str) -> list[float]:
    value = extra.get(key)
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray)
    ):
        return []
    result: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            continue
        number = float(item)
        if math.isfinite(number):
            result.append(number)
    return result


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _iso_utc(timestamp: float | None = None) -> str:
    """UTC ISO-8601 timestamp with second precision."""

    moment = time.time() if timestamp is None else timestamp
    return datetime.fromtimestamp(moment, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


def _git_metadata() -> dict[str, Any]:
    """Best-effort git revision metadata; never fatal for a training run."""

    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return {}
    metadata: dict[str, Any] = {}
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if commit.returncode == 0:
            text = commit.stdout.strip()
            if text:
                metadata["commit"] = text
        branch = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if branch.returncode == 0:
            text = branch.stdout.strip()
            if text:
                metadata["branch"] = text
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if status.returncode == 0:
            metadata["dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return metadata
    return metadata


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    """Append one JSON object as a single atomic line."""

    data = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(
        path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644
    )
    try:
        os.write(descriptor, data)
    finally:
        os.close(descriptor)


def flatten_numeric_metrics(
    metrics: Mapping[str, Any],
    *,
    prefix: str = "train_",
) -> dict[str, float]:
    """Flatten finite numeric training metrics with an additive prefix."""

    flattened: dict[str, float] = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key:
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            flattened[f"{prefix}{key}"] = float(value)
    return flattened


def reward_statistics(rewards: Sequence[float]) -> dict[str, Any]:
    """Summarise one episode's transition rewards."""

    values = [float(value) for value in rewards]
    if not values:
        return {
            "sum": 0.0,
            "mean": None,
            "min": None,
            "max": None,
            "std": None,
            "positive_count": 0,
            "negative_count": 0,
            "zero_count": 0,
        }
    return {
        "sum": float(sum(values)),
        "mean": float(statistics.fmean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "positive_count": sum(1 for value in values if value > 0.0),
        "negative_count": sum(1 for value in values if value < 0.0),
        "zero_count": sum(1 for value in values if value == 0.0),
    }


def cumulative_episode_stats(
    history: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Cumulative win/ante stats over successful episode history rows."""

    count = len(history)
    wins = sum(1 for row in history if row.get("win") is True)
    antes = [
        int(row["final_ante"])
        for row in history
        if isinstance(row.get("final_ante"), int)
        and not isinstance(row.get("final_ante"), bool)
    ]
    return {
        "episodes": count,
        "wins": wins,
        "win_rate": (wins / count) if count else None,
        "mean_final_ante": (
            sum(antes) / len(antes) if antes else None
        ),
    }


def rolling_episode_stats(
    history: Sequence[Mapping[str, Any]],
    window: int,
) -> dict[str, Any]:
    """Win rate and mean final ante over the last ``window`` episodes."""

    if window < 1:
        raise ValueError("rolling window must be positive")
    tail = list(history[-window:])
    return cumulative_episode_stats(tail)


def ante_histogram(final_antes: Sequence[int]) -> dict[str, int]:
    """Count final antes with string keys so the histogram is JSON-safe."""

    counts = Counter(int(ante) for ante in final_antes)
    return {str(ante): counts[ante] for ante in sorted(counts)}


def action_kind_counts(snapshot: Mapping[str, int]) -> dict[str, int]:
    """Aggregate cumulative ``stage/kind`` counts by action kind."""

    counts: Counter[str] = Counter()
    for key, value in snapshot.items():
        if not isinstance(key, str) or not isinstance(value, int):
            continue
        if isinstance(value, bool):
            continue
        _, separator, kind = key.partition("/")
        counts[kind if separator else key] += value
    return dict(sorted(counts.items()))


def load_metrics_history(path: Path) -> list[dict[str, Any]]:
    """Read per-episode win/ante rows from an existing metrics file.

    Malformed or partial lines are skipped. Only fields needed for rolling
    charts are retained, so a resume never has to load embedded metrics blobs.
    """

    history: list[dict[str, Any]] = []
    if not path.is_file():
        return history
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                try:
                    row = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, Mapping) or row.get("failed") is True:
                    continue
                win = row.get("win")
                final_ante = row.get("final_ante")
                if not isinstance(win, bool):
                    continue
                if (
                    isinstance(final_ante, bool)
                    or not isinstance(final_ante, int)
                ):
                    continue
                episode = row.get("episode")
                reward_sum = row.get("reward_sum")
                history.append(
                    {
                        "episode": (
                            episode
                            if isinstance(episode, int)
                            and not isinstance(episode, bool)
                            else None
                        ),
                        "win": win,
                        "final_ante": final_ante,
                        "fixture": row.get("fixture") is not None,
                        "start_ante": (
                            row.get("start_ante")
                            if isinstance(row.get("start_ante"), int)
                            and not isinstance(row.get("start_ante"), bool)
                            else None
                        ),
                        "reward_sum": (
                            float(reward_sum)
                            if isinstance(reward_sum, (int, float))
                            and not isinstance(reward_sum, bool)
                            else None
                        ),
                    }
                )
    except OSError:
        return history
    return history


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "resume model/counters/eval history from an online_q checkpoint; "
            "the replay buffer is not persisted"
        ),
    )
    parser.add_argument(
        "--action-link-mode",
        choices=("none", "entity_v1"),
        default=None,
        help=(
            "architecture override: entity_v1 explicitly migrates an unlinked "
            "checkpoint with zero-initialized action-entity link projections; "
            "omit to use the checkpoint's mode"
        ),
    )
    parser.add_argument(
        "--token-schema-version",
        choices=(1, 2),
        type=int,
        default=None,
        help=(
            "tokenizer override: 2 upgrades legacy caps and enables per-key "
            "consumable compression; omit to use the checkpoint's schema"
        ),
    )
    parser.add_argument(
        "--deck-context-mode",
        choices=("none", "set_v1"),
        default=None,
        help=(
            "architecture override: set_v1 explicitly migrates a legacy "
            "unlinked checkpoint by instantiating the per-card deck encoder; "
            "omit to use the checkpoint's mode"
        ),
    )
    parser.add_argument(
        "--q-survival-mode",
        choices=SURVIVAL_MODES,
        default=None,
        help=(
            "architecture override: survival_v1 explicitly migrates a legacy "
            "Q-win checkpoint by adding an eight-output survival head copied "
            "from q_win; 'none' explicitly disables survival and is rejected "
            "for a survival checkpoint; omit to use the checkpoint's mode"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--env-bin", type=Path, default=DEFAULT_ENV_BIN)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=50000)
    parser.add_argument("--ante-cap", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--deck", default=DEFAULT_DECK)
    parser.add_argument("--stake", default=DEFAULT_STAKE)
    parser.add_argument("--episode-workers", type=int, default=4)
    parser.add_argument("--episode-timeout", type=float, default=600.0)
    parser.add_argument("--fixture-dir", type=Path, default=None)
    parser.add_argument("--fixture-ratio", type=float, default=0.0)
    parser.add_argument("--offline-q-corpus", type=Path, default=None)
    parser.add_argument("--offline-q-epochs", type=int, default=10)
    parser.add_argument("--offline-q-batch-size", type=int, default=64)
    parser.add_argument("--offline-q-lr", type=float, default=1e-4)
    parser.add_argument(
        "--offline-q-scope",
        choices=("heads", "last_block", "all"),
        default="last_block",
        help="parameter scope for offline Q pretraining (default: last_block)",
    )
    parser.add_argument("--replay-capacity", type=int, default=DEFAULT_REPLAY_CAPACITY)
    parser.add_argument(
        "--replay-stratification",
        choices=("legacy", "per_hand"),
        default="legacy",
        help=(
            "legacy keeps the shop/other rings; per_hand adds separate blind "
            "intervention and continue strata with coherent episode eviction"
        ),
    )
    parser.add_argument("--shop-replay-fraction", type=float, default=0.35)
    parser.add_argument(
        "--blind-intervention-replay-fraction",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--continue-replay-fraction",
        type=float,
        default=0.20,
    )
    parser.add_argument("--hint-replay-capacity", type=int, default=50_000)
    parser.add_argument("--hint-epsilon", type=float, default=0.2)
    parser.add_argument("--hint-clear-weight", type=float, default=0.25)
    parser.add_argument("--hint-loss-weight", type=float, default=0.5)
    parser.add_argument("--hint-warmup", type=int, default=32)
    parser.add_argument("--hint-gradient-steps", type=int, default=2)
    parser.add_argument(
        "--hint-mode",
        choices=("learned", "off"),
        default="learned",
        help="send learned Macro hints or disable hints entirely (default: learned)",
    )
    parser.add_argument(
        "--train-q-head",
        choices=("return", "win", "survival"),
        default="return",
        help="macro action head used during collection (default: return)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr", type=float, default=3e-5)
    parser.add_argument(
        "--deck-lr",
        type=float,
        default=None,
        help=(
            "learning rate for the deck encoder; omit to use --encoder-lr. "
            "Only relevant to checkpoints with deck_context_mode='set_v1'"
        ),
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=256)
    parser.add_argument("--train-every", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--target-update", type=int, default=1000)
    parser.add_argument(
        "--freeze-trunk-episodes",
        type=int,
        default=100,
        help=(
            "episodes to train only heads before unfreezing the encoder; "
            "deck-context checkpoints use deck_heads during this period"
        ),
    )
    parser.add_argument(
        "--train-scope-after",
        choices=("heads", "deck_heads", "last_block", "all"),
        default="last_block",
        help=(
            "scope after the trunk freeze; deck_heads trains the old heads "
            "plus the new deck encoder while keeping the trunk frozen"
        ),
    )
    parser.add_argument("--q-return-weight", type=float, default=1.0)
    parser.add_argument("--q-win-weight", type=float, default=0.25)
    parser.add_argument("--q-depth-weight", type=float, default=0.1)
    parser.add_argument(
        "--survival-init",
        choices=("copy", "copy_bias"),
        default="copy",
        help=(
            "survival head initialization for legacy migration; 'copy' "
            "replicates the source q_win row into all eight horizons. "
            "'copy_bias' is not implemented yet and is rejected"
        ),
    )
    parser.add_argument(
        "--survival-init-source-ante",
        type=int,
        default=None,
        help=(
            "explicit legacy Q-win source cap for survival migration; stored "
            "as metadata for now and not enforced"
        ),
    )
    parser.add_argument(
        "--survival-policy-weights",
        default=None,
        help=(
            "eight comma-separated non-negative action-selection weights in "
            "ante order (A1..A8). These weight the survival ranking used by "
            "collection and evaluation; they are not training loss weights. "
            "Omit to use the checkpoint's stored weights, or the default "
            "vector when the checkpoint has none"
        ),
    )
    parser.add_argument(
        "--survival-loss-weights",
        default=",".join(str(weight) for weight in DEFAULT_LOSS_WEIGHTS),
        help=(
            "eight comma-separated non-negative per-horizon BCE weights in "
            "ante order (A1..A8) for the survival loss; distinct from "
            "--survival-policy-weights, which weight action selection"
        ),
    )
    parser.add_argument(
        "--q-survival-target",
        choices=("event-td",),
        default="event-td",
        help=(
            "per-horizon survival target source; 'event-td' reuses the shared "
            "event scanner (see --win-td-event-kind/count/max-steps/cut-*) "
            "with a single shared bootstrap action"
        ),
    )
    parser.add_argument(
        "--q-survival-weight",
        type=float,
        default=1.0,
        help=(
            "survival loss multiplier; required positive for survival_v1 "
            "checkpoints and ignored (set to 0) for legacy checkpoints"
        ),
    )
    parser.add_argument(
        "--survival-mc-mix",
        type=float,
        default=None,
        help=(
            "hybrid survival loss mix in [0, 1]: 0 keeps pure event-TD, 1 is "
            "pure observed-outcome MC, intermediate values blend both components "
            "(recommended 0.2). Omit to use the checkpoint's stored mix; a "
            "checkpoint without the field means 0.0. Resuming cannot change it"
        ),
    )
    parser.add_argument(
        "--q-win-target",
        choices=(
            "mc",
            "win-td",
            "win-td-event",
            "probe-v",
            "probe-q",
        ),
        default="mc",
        help=(
            "q_win label source: 'mc' copies the episode outcome onto the "
            "chosen action; 'win-td' uses a fixed observed-transition horizon "
            "with online selection and target-network evaluation; "
            "'win-td-event' bootstraps at blind boundaries; 'probe-v' "
            "regresses every legal action on the terminal result or "
            "V_win(next state); 'probe-q' uses max q_win_target(next state, "
            "next legal action)"
        ),
    )
    parser.add_argument(
        "--win-td-steps",
        type=int,
        default=5,
        help="n-step horizon for win-td targets (1 reproduces one-step TD)",
    )
    parser.add_argument(
        "--win-td-event-kind",
        choices=("boundary", "exit"),
        default="boundary",
        help=(
            "blind event for win-td-event and survival event-td: 'boundary' "
            "counts blind entry or exit, 'exit' counts only leaving a blind"
        ),
    )
    parser.add_argument(
        "--win-td-event-count",
        type=int,
        default=1,
        help=(
            "number of blind events to cross before bootstrapping "
            "(also used by survival event-td)"
        ),
    )
    parser.add_argument(
        "--win-td-event-max-steps",
        type=int,
        default=64,
        help=(
            "hard transition bound for one win-td-event (or survival "
            "event-td) target"
        ),
    )
    parser.add_argument(
        "--win-td-event-cut-nongreedy",
        choices=("off", "watkins"),
        default="watkins",
        help=(
            "Watkins-style cut at the first intervening behavior action that "
            "is non-greedy under the current online network; 'off' disables "
            "the correction (also used by survival event-td)"
        ),
    )
    parser.add_argument(
        "--win-td-event-cut-tolerance",
        type=float,
        default=1e-6,
        help="Q-value tolerance for treating an intervening action as greedy",
    )
    parser.add_argument(
        "--win-td-episode-capacity",
        type=int,
        default=4000,
        help="maximum episodes retained for win-TD targets",
    )
    parser.add_argument(
        "--win-td-episode-transition-capacity",
        type=int,
        default=0,
        help=(
            "maximum referenced transitions retained for win-TD targets "
            "(0 uses --replay-capacity)"
        ),
    )
    parser.add_argument(
        "--allow-unsafe-probes",
        action="store_true",
        help=(
            "allow probe q_win targets despite the current hidden-info Micro "
            "probe path; offline diagnostics only"
        ),
    )
    parser.add_argument("--positive-class-weight", type=float, default=4.0)
    parser.add_argument(
        "--win-replay-extra",
        type=int,
        default=0,
        help=(
            "extra copies of winning-episode transitions and hint samples in "
            "replay (0 keeps one copy)"
        ),
    )
    parser.add_argument("--ante-reward", type=float, default=2.0)
    parser.add_argument("--blind-reward", type=float, default=0.25)
    parser.add_argument("--money-reward", type=float, default=0.02)
    parser.add_argument("--score-reward", type=float, default=0.5)
    parser.add_argument("--win-reward", type=float, default=10.0)
    parser.add_argument("--epsilon-start", type=float, default=0.30)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-decisions", type=int, default=20_000)
    parser.add_argument(
        "--epsilon-clock",
        choices=("all", "choice"),
        default="all",
        help=(
            "epsilon decay clock: 'all' counts raw macro decisions; 'choice' "
            "counts multi-choice decisions only"
        ),
    )
    parser.add_argument(
        "--blind-epsilon-start",
        type=float,
        default=None,
        help="in-blind epsilon start override; requires --blind-epsilon-end",
    )
    parser.add_argument(
        "--blind-epsilon-end",
        type=float,
        default=None,
        help="in-blind epsilon end override; requires --blind-epsilon-start",
    )
    parser.add_argument(
        "--pre-blind-epsilon-start",
        type=float,
        default=None,
        help=(
            "blind-selection epsilon start override; requires "
            "--pre-blind-epsilon-end"
        ),
    )
    parser.add_argument(
        "--pre-blind-epsilon-end",
        type=float,
        default=None,
        help=(
            "blind-selection epsilon end override; requires "
            "--pre-blind-epsilon-start"
        ),
    )
    parser.add_argument("--shop-explore", type=float, default=0.15)
    parser.add_argument("--blind-explore", type=float, default=0.10)
    parser.add_argument("--count-bonus", type=float, default=0.1)
    parser.add_argument(
        "--skip-min-ante",
        type=int,
        default=0,
        help=(
            "mask skip_blind at antes below this value (0 allows all skips)"
        ),
    )
    parser.add_argument("--eval-seed-start", type=int, default=None)
    parser.add_argument("--eval-seed-count", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument(
        "--eval-q-head",
        choices=("return", "win", "survival"),
        default="return",
        help="head used for eval action selection (default: return)",
    )
    parser.add_argument(
        "--eval-fixture-dir",
        type=Path,
        default=None,
        help=(
            "optional fixture directory for a separate final eval; fixture "
            "metrics report ante gain and are not used for best selection"
        ),
    )
    parser.add_argument("--eval-max-steps", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--amp",
        action="store_true",
        help=(
            "use CUDA FP16 autocast with GradScaler for training and target "
            "inference; keep model weights in FP32"
        ),
    )
    parser.add_argument(
        "--state-tensor-cache",
        type=int,
        default=DEFAULT_STATE_TENSOR_CACHE_CAPACITY,
        help=(
            "bounded observation-tensor cache capacity; 0 disables reuse "
            f"(default {DEFAULT_STATE_TENSOR_CACHE_CAPACITY})"
        ),
    )
    parser.add_argument(
        "--inference-batch-size",
        type=int,
        default=0,
        help=(
            "maximum macro-decision requests per batched GPU forward; 0 "
            "keeps the legacy per-decision forward path (default: 0)"
        ),
    )
    parser.add_argument(
        "--inference-batch-wait-ms",
        type=float,
        default=2.0,
        help=(
            "extra milliseconds to accumulate concurrent decision requests "
            "before running a batched forward (default: 2.0)"
        ),
    )
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--events-path",
        type=Path,
        default=None,
        help=(
            "optional JSONL event log; SQLite telemetry is the default "
            "dashboard source, so this is off unless a path is given"
        ),
    )
    parser.add_argument(
        "--no-events",
        action="store_true",
        help="disable the optional JSONL event log",
    )
    parser.add_argument(
        "--store-path",
        type=Path,
        default=None,
        help=f"SQLite telemetry path (default: <output-dir>/{DB_FILENAME})",
    )
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="disable SQLite telemetry",
    )
    parser.add_argument(
        "--decision-retention",
        type=int,
        default=DEFAULT_RETENTION,
        help=(
            "episodes of per-decision history kept in SQLite; 0 keeps "
            f"everything (default: {DEFAULT_RETENTION})"
        ),
    )
    parser.add_argument(
        "--event-train-every",
        type=int,
        default=10,
        help=(
            "emit one train_step event per N gradient steps (0 disables; "
            "default: 10)"
        ),
    )
    return parser


def resolve_survival_mc_mix(
    explicit: float | None,
    stored: object,
    *,
    resume: bool,
) -> float:
    """Resolve the survival MC mix from the CLI and checkpoint metadata.

    Explicit ``None`` means use the stored value; absent stored metadata means
    ``0.0``. A resumed objective cannot silently change, so an explicit
    different value is rejected before training starts.
    """

    stored_value = 0.0
    if stored is not None:
        if (
            isinstance(stored, bool)
            or not isinstance(stored, (int, float))
            or not math.isfinite(float(stored))
            or not 0.0 <= float(stored) <= 1.0
        ):
            raise OnlineQError(
                "checkpoint survival_mc_mix must be a finite number in [0, 1]"
            )
        stored_value = float(stored)
    if explicit is None:
        return stored_value
    try:
        value = float(explicit)
    except (TypeError, ValueError) as error:
        raise OnlineQError(
            "--survival-mc-mix must be finite and in [0, 1]"
        ) from error
    if (
        isinstance(explicit, bool)
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise OnlineQError(
            "--survival-mc-mix must be finite and in [0, 1]"
        )
    if resume and abs(value - stored_value) > 1e-12:
        raise OnlineQError(
            "--survival-mc-mix cannot change when resuming a checkpoint "
            f"(stored {stored_value:g}, requested {value:g}); start a new "
            "branch with --checkpoint to change the survival objective"
        )
    return value


def _validate_args(args: argparse.Namespace) -> None:
    if (args.checkpoint is None) == (args.resume is None):
        raise OnlineQError("exactly one of --checkpoint or --resume is required")
    if args.action_link_mode is not None and args.resume is not None:
        raise OnlineQError(
            "--action-link-mode cannot override a resumed checkpoint's "
            "architecture"
        )
    if args.token_schema_version is not None and args.resume is not None:
        raise OnlineQError(
            "--token-schema-version cannot override a resumed checkpoint's "
            "tokenizer"
        )
    if args.deck_context_mode is not None and args.resume is not None:
        raise OnlineQError(
            "--deck-context-mode cannot override a resumed checkpoint's "
            "architecture"
        )
    if args.q_survival_mode is not None and args.resume is not None:
        raise OnlineQError(
            "--q-survival-mode cannot override a resumed checkpoint's "
            "architecture"
        )
    if args.survival_init == "copy_bias":
        raise OnlineQError(
            "--survival-init copy_bias is not implemented for survival_v1 "
            "migration; use --survival-init copy"
        )
    if args.episodes < 0:
        raise OnlineQError("--episodes must be non-negative")
    for name in (
        "episode_workers",
        "batch_size",
        "warmup",
        "train_every",
        "gradient_steps",
        "target_update",
        "eval_workers",
    ):
        if getattr(args, name) < 1:
            raise OnlineQError(f"--{name.replace('_', '-')} must be at least 1")
    if not 0.0 <= args.gamma <= 1.0:
        raise OnlineQError("--gamma must be in [0, 1]")
    if (
        not math.isfinite(args.q_survival_weight)
        or args.q_survival_weight < 0.0
    ):
        raise OnlineQError(
            "--q-survival-weight must be finite and non-negative"
        )
    mc_mix = getattr(args, "survival_mc_mix", None)
    if mc_mix is not None:
        try:
            mc_mix_value = float(mc_mix)
        except (TypeError, ValueError) as error:
            raise OnlineQError(
                "--survival-mc-mix must be finite and in [0, 1]"
            ) from error
        if (
            isinstance(mc_mix, bool)
            or not math.isfinite(mc_mix_value)
            or not 0.0 <= mc_mix_value <= 1.0
        ):
            raise OnlineQError(
                "--survival-mc-mix must be finite and in [0, 1]"
            )
    if args.deck_lr is not None and (
        not math.isfinite(args.deck_lr) or args.deck_lr < 0.0
    ):
        raise OnlineQError("--deck-lr must be finite and non-negative")
    if not 0.0 <= args.epsilon_start <= 1.0:
        raise OnlineQError("--epsilon-start must be in [0, 1]")
    if not 0.0 <= args.epsilon_end <= 1.0:
        raise OnlineQError("--epsilon-end must be in [0, 1]")
    for prefix in ("blind", "pre_blind"):
        start = getattr(args, f"{prefix}_epsilon_start")
        end = getattr(args, f"{prefix}_epsilon_end")
        if (start is None) != (end is None):
            raise OnlineQError(
                f"--{prefix.replace('_', '-')}-epsilon-start and "
                f"--{prefix.replace('_', '-')}-epsilon-end must be set "
                "together"
            )
        for label, value in (("start", start), ("end", end)):
            if value is not None and (
                not math.isfinite(value) or not 0.0 <= value <= 1.0
            ):
                raise OnlineQError(
                    f"--{prefix.replace('_', '-')}-epsilon-{label} "
                    "must be in [0, 1]"
                )
    if args.epsilon_decay_decisions < 1:
        raise OnlineQError("--epsilon-decay-decisions must be positive")
    for name in ("shop_explore", "blind_explore", "count_bonus"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            raise OnlineQError(f"--{name.replace('_', '-')} must be in [0, 1]")
    if args.replay_capacity < 1:
        raise OnlineQError("--replay-capacity must be positive")
    if args.hint_replay_capacity < 1:
        raise OnlineQError("--hint-replay-capacity must be positive")
    if not 0.0 <= args.hint_epsilon <= 1.0:
        raise OnlineQError("--hint-epsilon must be in [0, 1]")
    if not math.isfinite(args.hint_clear_weight) or args.hint_clear_weight < 0.0:
        raise OnlineQError("--hint-clear-weight must be finite and non-negative")
    if args.hint_warmup < 1:
        raise OnlineQError("--hint-warmup must be at least 1")
    if args.hint_gradient_steps < 1:
        raise OnlineQError("--hint-gradient-steps must be at least 1")
    if args.win_replay_extra < 0:
        raise OnlineQError("--win-replay-extra must be non-negative")
    if not math.isfinite(args.hint_loss_weight) or args.hint_loss_weight < 0.0:
        raise OnlineQError("--hint-loss-weight must be finite and non-negative")
    for name in (
        "shop_replay_fraction",
        "blind_intervention_replay_fraction",
        "continue_replay_fraction",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0.0:
            raise OnlineQError(
                f"--{name.replace('_', '-')} must be finite and non-negative"
            )
    if (
        args.shop_replay_fraction
        + args.blind_intervention_replay_fraction
        + args.continue_replay_fraction
        > 1.0 + 1e-9
    ):
        raise OnlineQError("replay stratum fractions must sum to at most 1")
    if (
        args.replay_stratification == "per_hand"
        and args.win_replay_extra > 0
    ):
        raise OnlineQError(
            "--win-replay-extra is not supported with per_hand replay"
        )
    if args.episode_timeout <= 0.0:
        raise OnlineQError("--episode-timeout must be positive")
    if args.fixture_dir is not None and not args.fixture_dir.is_dir():
        raise OnlineQError(f"fixture directory not found: {args.fixture_dir}")
    if not 0.0 <= args.fixture_ratio <= 1.0:
        raise OnlineQError("--fixture-ratio must be in [0, 1]")
    if args.freeze_trunk_episodes < 0:
        raise OnlineQError("--freeze-trunk-episodes must be non-negative")
    if args.skip_min_ante < 0:
        raise OnlineQError("--skip-min-ante must be non-negative")
    if args.win_td_steps < 1:
        raise OnlineQError("--win-td-steps must be at least 1")
    if args.win_td_event_count < 1:
        raise OnlineQError("--win-td-event-count must be at least 1")
    if args.win_td_event_max_steps < 1:
        raise OnlineQError("--win-td-event-max-steps must be at least 1")
    if (
        not math.isfinite(args.win_td_event_cut_tolerance)
        or args.win_td_event_cut_tolerance < 0.0
    ):
        raise OnlineQError(
            "--win-td-event-cut-tolerance must be finite and non-negative"
        )
    if args.win_td_episode_capacity < 1:
        raise OnlineQError("--win-td-episode-capacity must be at least 1")
    if args.win_td_episode_transition_capacity < 0:
        raise OnlineQError(
            "--win-td-episode-transition-capacity must be non-negative"
        )
    if (
        args.q_win_target in ("probe-v", "probe-q")
        and not args.allow_unsafe_probes
    ):
        raise OnlineQError(
            "probe q_win targets currently advance Micro on the true hidden "
            "state; pass --allow-unsafe-probes only for offline diagnostics"
        )
    if args.action_link_mode == "entity_v1" and args.offline_q_corpus is not None:
        raise OnlineQError(
            "offline Q corpora do not carry action references; linked mode "
            "requires a migrated checkpoint with a fresh replay buffer"
        )
    if (
        args.action_link_mode == "entity_v1"
        and args.q_win_target in ("probe-v", "probe-q")
    ):
        raise OnlineQError(
            "linked mode rejects probe targets until a public-belief probe "
            "path exists"
        )
    if args.offline_q_epochs < 0:
        raise OnlineQError("--offline-q-epochs must be non-negative")
    if args.event_train_every < 0:
        raise OnlineQError("--event-train-every must be non-negative")


def _epsilon_fraction(
    args: argparse.Namespace,
    decisions: int,
    choice_decisions: int,
) -> float:
    counter = (
        choice_decisions
        if args.epsilon_clock == "choice"
        else decisions
    )
    return min(
        1.0,
        max(0.0, counter / float(args.epsilon_decay_decisions)),
    )


def _interpolate_epsilon(start: float, end: float, frac: float) -> float:
    return start + (end - start) * frac


def _epsilon_at(
    args: argparse.Namespace,
    decisions: int,
    choice_decisions: int = 0,
) -> float:
    frac = _epsilon_fraction(args, decisions, choice_decisions)
    return _interpolate_epsilon(
        args.epsilon_start, args.epsilon_end, frac
    )


def _stage_epsilon_schedule(
    args: argparse.Namespace,
    decisions: int,
    choice_decisions: int,
) -> dict[str, float]:
    frac = _epsilon_fraction(args, decisions, choice_decisions)
    schedule: dict[str, float] = {}
    for stage, prefix in (
        ("blind", "blind"),
        ("pre_blind", "pre_blind"),
    ):
        start = getattr(args, f"{prefix}_epsilon_start")
        end = getattr(args, f"{prefix}_epsilon_end")
        if start is not None and end is not None:
            schedule[stage] = _interpolate_epsilon(start, end, frac)
    return schedule


def _resolve_fixtures(path: Path | None) -> list[Path]:
    if path is None:
        return []
    resolved = _resolve_input_path(path)
    if not resolved.is_dir():
        raise OnlineQError(f"fixture path is not a directory: {resolved}")
    fixtures = sorted(resolved.glob("*.json"))
    fixtures = [path for path in fixtures if path.name != "summary.json"]
    if not fixtures:
        raise OnlineQError(f"fixture directory has no JSON fixtures: {resolved}")
    return fixtures


def train(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    try:
        survival_policy_weights = (
            parse_survival_weights(
                args.survival_policy_weights,
                name="--survival-policy-weights",
            )
            if args.survival_policy_weights is not None
            else DEFAULT_POLICY_WEIGHTS
        )
        survival_loss_weights = parse_survival_weights(
            args.survival_loss_weights, name="--survival-loss-weights"
        )
    except ValueError as error:
        raise OnlineQError(str(error)) from error
    if args.q_win_target in ("probe-v", "probe-q"):
        print(
            "warning: probe targets use hidden-info Micro rollouts; "
            "offline diagnostics only",
            file=sys.stderr,
            flush=True,
        )
    device = resolve_device(args.device)
    if args.amp and device.type != "cuda":
        raise OnlineQError("--amp requires --device cuda")
    if args.state_tensor_cache < 0:
        raise OnlineQError("--state-tensor-cache must be non-negative")
    if args.inference_batch_size < 0:
        raise OnlineQError("--inference-batch-size must be non-negative")
    if (
        not math.isfinite(args.inference_batch_wait_ms)
        or args.inference_batch_wait_ms < 0.0
    ):
        raise OnlineQError(
            "--inference-batch-wait-ms must be finite and non-negative"
        )
    configure_entity_tensor_cache(args.state_tensor_cache)
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    set_seed(args.seed)

    resume_path = _resolve_input_path(args.resume) if args.resume is not None else None
    checkpoint_path = (
        resume_path
        if resume_path is not None
        else _resolve_input_path(args.checkpoint)
    )
    if checkpoint_path is None or not checkpoint_path.is_file():
        raise OnlineQError(f"checkpoint not found: {checkpoint_path}")
    loaded = load_checkpoint(
        checkpoint_path,
        device=device,
        action_link_mode=args.action_link_mode,
        token_schema_version=args.token_schema_version,
        deck_context_mode=args.deck_context_mode,
        q_survival_mode=args.q_survival_mode,
    )
    loaded_extra = (
        loaded.get("extra")
        if isinstance(loaded.get("extra"), Mapping)
        else {}
    )
    if args.survival_policy_weights is None:
        stored_weights = loaded_extra.get("survival_policy_weights")
        if stored_weights is not None:
            try:
                survival_policy_weights = parse_survival_weights(
                    stored_weights,
                    name="checkpoint survival_policy_weights",
                )
            except ValueError as error:
                raise OnlineQError(str(error)) from error
    survival_init_source_ante = args.survival_init_source_ante
    if survival_init_source_ante is None:
        stored_source = loaded_extra.get("survival_init_source_ante")
        if isinstance(stored_source, int) and not isinstance(
            stored_source, bool
        ):
            survival_init_source_ante = stored_source
    explicit_mc_mix = getattr(args, "survival_mc_mix", None)
    survival_mc_mix = resolve_survival_mc_mix(
        explicit_mc_mix,
        loaded_extra.get("survival_mc_mix"),
        resume=resume_path is not None,
    )
    args.survival_mc_mix = survival_mc_mix
    model = loaded["model"]
    vocab = loaded["vocab"]
    if not isinstance(model, EntityTransformer) or not isinstance(vocab, EntityVocab):
        raise OnlineQError("checkpoint did not rebuild an entity model and vocab")
    if model.config.action_link_mode != "none":
        if args.offline_q_corpus is not None:
            raise OnlineQError(
                "offline Q corpora do not carry action references; linked "
                "mode requires a fresh replay buffer"
            )
        if args.q_win_target in ("probe-v", "probe-q"):
            raise OnlineQError(
                "linked mode rejects probe targets until a public-belief "
                "probe path exists"
            )
    if model.config.hint_count != HINT_COUNT:
        raise OnlineQError(
            f"checkpoint hint_count {model.config.hint_count} does not match "
            f"the {HINT_COUNT} hint presets"
        )
    if survival_init_source_ante is not None and not (
        1 <= survival_init_source_ante <= SURVIVAL_HORIZONS
    ):
        raise OnlineQError(
            "--survival-init-source-ante must be in 1.."
            f"{SURVIVAL_HORIZONS}, got {survival_init_source_ante}"
        )
    if loaded.get("survival_migrated") and (
        survival_init_source_ante is None
    ):
        raise OnlineQError(
            "survival migration needs an explicit source cap; pass "
            "--survival-init-source-ante N"
        )
    survival_mode = getattr(model.config, "q_survival_mode", "none")
    survival_migrated = bool(loaded.get("survival_migrated", False))
    if survival_mc_mix > 0.0:
        if survival_mode != "survival_v1":
            raise OnlineQError(
                "--survival-mc-mix > 0 requires a survival_v1 checkpoint "
                "and the survival event-TD target path"
            )
        if args.q_survival_target != "event-td":
            raise OnlineQError(
                "--survival-mc-mix > 0 requires "
                "--q-survival-target event-td"
            )
    if (
        explicit_mc_mix is not None
        and resume_path is None
        and survival_mode == "survival_v1"
    ):
        print(
            f"survival MC mix set to {survival_mc_mix:g} from the command "
            "line on a fresh branch",
            file=sys.stderr,
            flush=True,
        )
    eval_uses_q_head = (
        args.eval_seed_count > 0 or args.eval_fixture_dir is not None
    )
    # The survival loss is only active for survival checkpoints. Legacy
    # checkpoints parse --q-survival-weight and --survival-loss-weights but
    # keep the old zero-weight behavior.
    q_survival_weight = (
        float(args.q_survival_weight)
        if survival_mode == "survival_v1"
        else 0.0
    )
    if survival_mode == "survival_v1":
        if args.ante_cap != SURVIVAL_HORIZONS:
            raise OnlineQError(
                "survival_v1 checkpoints require --ante-cap "
                f"{SURVIVAL_HORIZONS}, got {args.ante_cap}"
            )
        if args.train_q_head != "survival":
            raise OnlineQError(
                "survival_v1 checkpoints must train the survival head; pass "
                "--train-q-head survival"
            )
        if eval_uses_q_head and args.eval_q_head != "survival":
            raise OnlineQError(
                "survival_v1 checkpoints must evaluate the survival head; "
                "pass --eval-q-head survival"
            )
        if args.q_survival_target != "event-td":
            raise OnlineQError(
                "survival_v1 checkpoints only support "
                "--q-survival-target event-td"
            )
        if not (
            math.isfinite(args.q_survival_weight)
            and args.q_survival_weight > 0.0
        ):
            raise OnlineQError(
                "survival_v1 checkpoints require a positive "
                "--q-survival-weight"
            )
        if (
            args.q_return_weight != 0.0
            or args.q_win_weight != 0.0
            or args.q_depth_weight != 0.0
        ):
            raise OnlineQError(
                "survival_v1 training must not mix legacy losses; pass "
                "--q-return-weight 0 --q-win-weight 0 --q-depth-weight 0"
            )
        if args.q_win_target != "mc":
            raise OnlineQError(
                "survival_v1 checkpoints use their own event-TD target path "
                "and require --q-win-target mc (the legacy q_win head is "
                "inactive); got "
                f"{args.q_win_target!r}"
            )
    else:
        if args.train_q_head == "survival":
            raise OnlineQError(
                "--train-q-head survival requires a survival_v1 checkpoint"
            )
        if eval_uses_q_head and args.eval_q_head == "survival":
            raise OnlineQError(
                "--eval-q-head survival requires a survival_v1 checkpoint"
            )
    model.entity_vocab = vocab
    resume_extra = (
        loaded.get("extra")
        if resume_path is not None and isinstance(loaded.get("extra"), Mapping)
        else {}
    )
    stored_clock = resume_extra.get("epsilon_clock")
    if stored_clock is not None and stored_clock != args.epsilon_clock:
        raise OnlineQError(
            "--epsilon-clock cannot change when resuming a checkpoint"
        )
    if (
        resume_path is not None
        and args.epsilon_clock == "choice"
        and "choice_decisions" not in resume_extra
    ):
        raise OnlineQError(
            "choice epsilon clock cannot resume a checkpoint without a "
            "choice_decisions counter; use a fresh run"
        )

    reward_config = RewardConfig(
        ante=args.ante_reward,
        blind=args.blind_reward,
        money=args.money_reward,
        score=args.score_reward,
        win=args.win_reward,
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    summary_path = output_dir / "summary.json"
    checkpoint_out = output_dir / "checkpoint.pt"
    best_path = output_dir / "best.pt"
    pretrained_path = output_dir / "pretrained.pt"
    if resume_path is None:
        metrics_path.write_text("", encoding="utf-8")
        episode_history: list[dict[str, Any]] = []
    else:
        metrics_path.touch(exist_ok=True)
        episode_history = load_metrics_history(metrics_path)

    events_path: Path | None = None
    event_writer: EventWriter | None = None
    if not args.no_events and args.events_path is not None:
        events_path = Path(args.events_path).expanduser()
        try:
            event_writer = EventWriter(
                events_path,
                run_id=output_dir.resolve().name or "run",
                append=resume_path is not None,
            )
        except OSError as error:
            print(
                f"event logging disabled: {error}",
                file=sys.stderr,
                flush=True,
            )
            events_path = None
    events_broken = False

    store: RunStore | None = None
    store_path: Path | None = None
    if not args.no_store:
        store_path = (
            Path(args.store_path).expanduser()
            if args.store_path is not None
            else output_dir / DB_FILENAME
        )
        try:
            store = RunStore(
                store_path,
                run_id=output_dir.resolve().name or "run",
                retention=args.decision_retention,
            )
            atexit.register(store.close)
        except Exception as error:  # noqa: BLE001 - telemetry is optional
            print(
                f"sqlite telemetry disabled: {error}",
                file=sys.stderr,
                flush=True,
            )
            store = None
            store_path = None

    def emit_event(event: Mapping[str, Any]) -> None:
        nonlocal events_broken
        if store is not None:
            store.emit(event)
        if event_writer is None or events_broken:
            return
        try:
            event_writer.emit(event)
        except (OSError, ValueError, TypeError) as error:
            events_broken = True
            print(
                f"event logging disabled after write error: {error}",
                file=sys.stderr,
                flush=True,
            )

    session_started_at = _iso_utc()

    offline_metrics: dict[str, Any] = {"enabled": False, "epochs": 0, "samples": 0}
    if resume_path is not None:
        restored_offline = resume_extra.get("offline")
        if isinstance(restored_offline, Mapping):
            offline_metrics = dict(restored_offline)
    elif args.offline_q_corpus is not None and args.offline_q_epochs > 0:
        corpus_path = _resolve_input_path(args.offline_q_corpus)
        if not corpus_path.is_dir() and corpus_path.name != "manifest.json":
            raise OnlineQError(f"offline Q corpus not found: {corpus_path}")
        print("loading offline Q corpus...", file=sys.stderr, flush=True)
        dataset = ShardDataset(corpus_path, "train")
        offline_metrics = pretrain_q(
            model=model,
            dataset=dataset,
            device=device,
            epochs=args.offline_q_epochs,
            batch_size=args.offline_q_batch_size,
            lr=args.offline_q_lr,
            weight_decay=args.weight_decay,
            reward_config=reward_config,
            q_win_weight=args.q_win_weight,
            q_depth_weight=args.q_depth_weight,
            gradient_clip=args.gradient_clip,
            seed=args.seed,
            scope=args.offline_q_scope,
            progress=lambda message: print(message, file=sys.stderr, flush=True),
        )
        save_checkpoint(
            pretrained_path,
            model=model,
            vocab=vocab,
            extra={
                "stage": "offline_q_pretrain",
                "offline": offline_metrics,
                "reward": reward_config.to_dict(),
                "deck_context_mode": _deck_context_mode(model),
                "deck_context_version": _deck_context_version(model),
            },
        )

    target_model = EntityTransformer(model.config).to(device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    for parameter in target_model.parameters():
        parameter.requires_grad_(False)
    probe_win_scorer = (
        make_probe_win_scorer(
            target_model,
            vocab,
            device,
            mode="v" if args.q_win_target == "probe-v" else "q",
            skip_min_ante=args.skip_min_ante,
        )
        if args.q_win_target in ("probe-v", "probe-q")
        else None
    )

    head_parameters = _head_parameters(model)
    trunk_parameters = _trunk_parameters(model)
    deck_parameters = _deck_parameters(model)
    optimizer_groups = [
        {"params": head_parameters, "lr": args.lr},
        {"params": trunk_parameters, "lr": args.encoder_lr},
    ]
    if deck_parameters:
        optimizer_groups.append(
            {
                "params": deck_parameters,
                "lr": (
                    args.encoder_lr
                    if args.deck_lr is None
                    else args.deck_lr
                ),
            }
        )
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        weight_decay=args.weight_decay,
    )
    if resume_path is not None and loaded.get("optimizer_state"):
        try:
            optimizer.load_state_dict(loaded["optimizer_state"])
        except (ValueError, KeyError) as error:
            print(
                f"resume: optimizer state not restored: {error}",
                file=sys.stderr,
                flush=True,
            )
    if args.freeze_trunk_episodes > 0:
        set_q_train_scope(
            model,
            (
                "deck_heads"
                if _deck_context_mode(model) != "none"
                else "heads"
            ),
        )
    else:
        set_q_train_scope(model, args.train_scope_after)

    learner = QLearner(
        model=model,
        target_model=target_model,
        vocab=vocab,
        optimizer=optimizer,
        device=device,
        gamma=args.gamma,
        q_return_weight=args.q_return_weight,
        q_win_weight=args.q_win_weight,
        q_depth_weight=args.q_depth_weight,
        positive_class_weight=args.positive_class_weight,
        gradient_clip=args.gradient_clip,
        q_win_target_mode=args.q_win_target,
        amp_enabled=args.amp,
        q_survival_weight=q_survival_weight,
        survival_loss_weights=survival_loss_weights,
        survival_mc_mix=survival_mc_mix,
    )
    replay: QReplay | StratifiedReplay
    if args.replay_stratification == "per_hand":
        replay = StratifiedReplay(
            args.replay_capacity,
            shop_fraction=args.shop_replay_fraction,
            blind_intervention_fraction=(
                args.blind_intervention_replay_fraction
            ),
            continue_fraction=args.continue_replay_fraction,
        )
    else:
        replay = QReplay(
            args.replay_capacity, shop_fraction=args.shop_replay_fraction
        )
    win_td_episodes = EpisodeReplay(
        max_episodes=args.win_td_episode_capacity,
        max_transitions=(
            args.win_td_episode_transition_capacity
            if args.win_td_episode_transition_capacity > 0
            else args.replay_capacity
        ),
    )
    hint_replay = HintReplay(args.hint_replay_capacity)
    hint_counts: Counter[int] = Counter()
    counts = ActionCounts()
    fixtures = _resolve_fixtures(args.fixture_dir)
    eval_fixtures = _resolve_fixtures(args.eval_fixture_dir)

    eval_seeds: list[int] = []
    if args.eval_seed_count > 0:
        first_eval = (
            args.eval_seed_start
            if args.eval_seed_start is not None
            else args.seed + 1_000_000
        )
        eval_seeds = [first_eval + index for index in range(args.eval_seed_count)]

    eval_history: list[dict[str, Any]] = []
    best_eval: dict[str, Any] | None = None
    wins = 0
    failures = 0
    final_antes: list[int] = []
    final_monies: list[float] = []
    money_spent_values: list[float] = []
    clear_monies: list[float] = []
    death_monies: list[float] = []
    clear_spend: list[float] = []
    death_spend: list[float] = []
    joker_buys_total = 0
    joker_sells_total = 0
    same_shop_joker_roundtrips_total = 0
    fresh_wins = 0
    fixture_wins = 0
    fresh_antes: list[int] = []
    fixture_antes: list[int] = []
    fixture_gains: list[int] = []
    episodes_run = 0
    decisions = 0
    choice_decisions = 0
    training_steps = 0
    hint_steps = 0
    if resume_path is not None:
        restored_counts = resume_extra.get("action_counts")
        if isinstance(restored_counts, Mapping):
            counts.load(restored_counts)
        restored_history = resume_extra.get("eval_history")
        if isinstance(restored_history, Sequence) and not isinstance(
            restored_history, (str, bytes, bytearray)
        ):
            eval_history = [
                dict(item) for item in restored_history if isinstance(item, Mapping)
            ]
        restored_best = resume_extra.get("best_eval")
        if isinstance(restored_best, Mapping):
            best_eval = dict(restored_best)
        wins = _restore_int(resume_extra, "wins", 0)
        failures = _restore_int(resume_extra, "failures", 0)
        final_antes = _restore_int_list(resume_extra, "final_antes")
        final_monies = _restore_float_list(resume_extra, "final_monies")
        money_spent_values = _restore_float_list(
            resume_extra, "money_spent_values"
        )
        clear_monies = _restore_float_list(resume_extra, "clear_monies")
        death_monies = _restore_float_list(resume_extra, "death_monies")
        clear_spend = _restore_float_list(resume_extra, "clear_spend")
        death_spend = _restore_float_list(resume_extra, "death_spend")
        joker_buys_total = _restore_int(
            resume_extra, "joker_buys_total", 0
        )
        joker_sells_total = _restore_int(
            resume_extra, "joker_sells_total", 0
        )
        same_shop_joker_roundtrips_total = _restore_int(
            resume_extra, "same_shop_joker_roundtrips_total", 0
        )
        fresh_wins = _restore_int(resume_extra, "fresh_wins", 0)
        fixture_wins = _restore_int(resume_extra, "fixture_wins", 0)
        fresh_antes = _restore_int_list(resume_extra, "fresh_antes")
        fixture_antes = _restore_int_list(resume_extra, "fixture_antes")
        fixture_gains = _restore_int_list(resume_extra, "fixture_gains")
        episodes_run = _restore_int(resume_extra, "episodes_run", 0)
        decisions = _restore_int(resume_extra, "decisions", 0)
        choice_decisions = _restore_int(
            resume_extra, "choice_decisions", 0
        )
        training_steps = _restore_int(resume_extra, "training_steps", 0)
        hint_steps = _restore_int(resume_extra, "hint_steps", 0)
        restored_hint_counts = resume_extra.get("hint_counts")
        if isinstance(restored_hint_counts, Mapping):
            for key, value in restored_hint_counts.items():
                if isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool):
                    try:
                        hint_counts[int(key)] += value
                    except ValueError:
                        continue
    replay_rng = random.Random(args.seed + decisions)
    trunk_unfrozen = args.freeze_trunk_episodes <= 0
    freeze_limit = args.freeze_trunk_episodes
    if (
        resume_path is not None
        and freeze_limit > 0
        and episodes_run >= freeze_limit
    ):
        set_q_train_scope(model, args.train_scope_after)
        trunk_unfrozen = True
    next_eval_at = (
        ((episodes_run // args.eval_every) + 1) * args.eval_every
        if eval_seeds and args.eval_every > 0
        else None
    )
    latest_train_metrics: dict[str, float] = {}
    latest_hint_metrics: dict[str, float] = {}
    session_start = time.perf_counter()

    def save_model(path: Path, *, episode: int, with_optimizer: bool) -> None:
        save_checkpoint(
            path,
            model=model,
            vocab=vocab,
            optimizer=optimizer if with_optimizer else None,
            epoch=episode,
            extra={
                "stage": "online_q_return",
                "episode": episode,
                "episodes_run": episodes_run,
                "decisions": decisions,
                "training_steps": training_steps,
                "hint_steps": hint_steps,
                "hint_counts": {
                    str(index): hint_counts.get(index, 0)
                    for index in range(HINT_COUNT)
                },
                "wins": wins,
                "failures": failures,
                "final_antes": final_antes,
                "final_monies": final_monies,
                "money_spent_values": money_spent_values,
                "clear_monies": clear_monies,
                "death_monies": death_monies,
                "clear_spend": clear_spend,
                "death_spend": death_spend,
                "joker_buys_total": joker_buys_total,
                "joker_sells_total": joker_sells_total,
                "same_shop_joker_roundtrips_total": (
                    same_shop_joker_roundtrips_total
                ),
                "fresh_wins": fresh_wins,
                "fixture_wins": fixture_wins,
                "fresh_antes": fresh_antes,
                "fixture_antes": fixture_antes,
                "fixture_gains": fixture_gains,
                "trunk_unfrozen": trunk_unfrozen,
                "epsilon": _epsilon_at(args, decisions, choice_decisions),
                "epsilon_clock": args.epsilon_clock,
                "choice_decisions": choice_decisions,
                "stage_epsilons": _stage_epsilon_schedule(
                    args, decisions, choice_decisions
                ),
                "replay_size": len(replay),
                "replay_stratification": args.replay_stratification,
                "replay_live": (
                    replay.live_counts()
                    if isinstance(replay, StratifiedReplay)
                    else None
                ),
                "action_counts": counts.snapshot(),
                "reward": reward_config.to_dict(),
                "offline": offline_metrics,
                "deck_context_mode": _deck_context_mode(model),
                "deck_context_version": _deck_context_version(model),
                "survival_mode": getattr(
                    model.config, "q_survival_mode", "none"
                ),
                "survival_horizons": getattr(
                    model.config,
                    "q_survival_horizons",
                    SURVIVAL_HORIZONS,
                ),
                "survival_version": getattr(
                    model.config, "q_survival_version", 1
                ),
                "survival_init_source_ante": survival_init_source_ante,
                "survival_migrated": survival_migrated,
                "survival_policy_weights": list(survival_policy_weights),
                "q_survival_target": args.q_survival_target,
                "q_survival_weight": q_survival_weight,
                "survival_loss_weights": list(survival_loss_weights),
                "survival_mc_mix": survival_mc_mix,
                "eval_history": eval_history,
                "best_eval": best_eval,
                "args": _jsonable(vars(args)),
            },
        )

    if resume_path is None or not best_path.is_file():
        save_model(best_path, episode=episodes_run, with_optimizer=False)
    save_model(checkpoint_out, episode=episodes_run, with_optimizer=True)

    def summary_payload() -> dict[str, Any]:
        elapsed = time.perf_counter() - session_start
        mean_ante = (sum(final_antes) / len(final_antes)) if final_antes else None

        def mean(values: Sequence[float]) -> float | None:
            return sum(values) / len(values) if values else None

        fresh = {
            "episodes": len(fresh_antes),
            "wins": fresh_wins,
            "mean_final_ante": (
                sum(fresh_antes) / len(fresh_antes) if fresh_antes else None
            ),
        }
        fixture = {
            "episodes": len(fixture_antes),
            "wins": fixture_wins,
            "mean_final_ante": (
                sum(fixture_antes) / len(fixture_antes) if fixture_antes else None
            ),
            "mean_ante_gain": (
                sum(fixture_gains) / len(fixture_gains) if fixture_gains else None
            ),
        }
        return {
            "episodes_run": episodes_run,
            "next_episode": args.episodes,
            "decisions": decisions,
            "training_steps": training_steps,
            "hint_steps": hint_steps,
            "hint_counts": {
                HINT_NAMES[index]: hint_counts.get(index, 0)
                for index in range(HINT_COUNT)
            },
            "wins": wins,
            "failures": failures,
            "mean_final_ante": mean_ante,
            "mean_final_money": mean(final_monies),
            "mean_money_spent": mean(money_spent_values),
            "mean_money_at_clear": mean(clear_monies),
            "mean_money_at_death": mean(death_monies),
            "mean_money_spent_clear": mean(clear_spend),
            "mean_money_spent_death": mean(death_spend),
            "joker_buys": joker_buys_total,
            "joker_sells": joker_sells_total,
            "same_shop_joker_roundtrips": (
                same_shop_joker_roundtrips_total
            ),
            "same_shop_joker_roundtrip_rate": (
                same_shop_joker_roundtrips_total / joker_buys_total
                if joker_buys_total
                else None
            ),
            "fresh": fresh,
            "fixture": fixture,
            "replay_size": len(replay),
            "state_tensor_cache": entity_tensor_cache().stats(),
            "batched_inference": (
                batched_scorer.stats()
                if batched_scorer is not None
                else {
                    "enabled": False,
                    "requests": 0,
                    "batches": 0,
                    "mean_batch": 0.0,
                    "max_batch": 0,
                    "batch_limit": 0,
                    "wait_ms": 0.0,
                }
            ),
            "replay_stratification": args.replay_stratification,
            "replay_live": (
                replay.live_counts()
                if isinstance(replay, StratifiedReplay)
                else None
            ),
            "epsilon": _epsilon_at(args, decisions, choice_decisions),
            "epsilon_clock": args.epsilon_clock,
            "choice_decisions": choice_decisions,
            "stage_epsilons": _stage_epsilon_schedule(
                args, decisions, choice_decisions
            ),
            "wall_seconds": elapsed,
            "checkpoint": str(checkpoint_out),
            "best_checkpoint": str(best_path),
            "metrics": str(metrics_path),
            "summary": str(summary_path),
            "events": str(events_path) if events_path is not None else None,
            "store": str(store_path) if store_path is not None else None,
            "reward": reward_config.to_dict(),
            "model_config": _jsonable(model.config.to_dict()),
            "deck_context_mode": _deck_context_mode(model),
            "deck_context_version": _deck_context_version(model),
            "survival_mode": getattr(
                model.config, "q_survival_mode", "none"
            ),
            "survival_horizons": getattr(
                model.config, "q_survival_horizons", SURVIVAL_HORIZONS
            ),
            "survival_version": getattr(
                model.config, "q_survival_version", 1
            ),
            "survival_init_source_ante": survival_init_source_ante,
            "survival_migrated": survival_migrated,
            "survival_policy_weights": list(survival_policy_weights),
            "q_survival_target": args.q_survival_target,
            "q_survival_weight": q_survival_weight,
            "survival_loss_weights": list(survival_loss_weights),
            "survival_mc_mix": survival_mc_mix,
            "token_schema_version": vocab.token_schema_version,
            "token_caps": dict(vocab.token_caps),
            "offline": offline_metrics,
            "action_counts": counts.snapshot(),
            "eval_history": eval_history,
            "best_eval": best_eval,
            "config": _jsonable(vars(args)),
        }

    def evaluate(trigger: str) -> None:
        nonlocal best_eval
        if not eval_seeds:
            return
        eval_started = time.perf_counter()
        eval_started_at = _iso_utc()
        evaluation = evaluate_policy(
            model=model,
            vocab=vocab,
            device=device,
            env_bin=_resolve_input_path(args.env_bin),
            config=_resolve_input_path(args.config),
            seeds=eval_seeds,
            ante_cap=args.ante_cap,
            max_steps=args.eval_max_steps if args.eval_max_steps is not None else args.max_steps,
            deck=args.deck,
            stake=args.stake,
            workers=args.eval_workers,
            episode_timeout=args.episode_timeout,
            completed_episodes=episodes_run,
            trigger=trigger,
            q_head=args.eval_q_head,
            policy_weights=survival_policy_weights,
            skip_min_ante=args.skip_min_ante,
            hint_builder=(
                None
                if args.hint_mode == "off"
                else lambda _seed, rng: make_hint_selector(
                    model=model,
                    device=device,
                    epsilon=0.0,
                    clear_weight=args.hint_clear_weight,
                    rng=rng,
                )
            ),
        )
        eval_history.append(evaluation)
        evaluation["started_at"] = eval_started_at
        evaluation["finished_at"] = _iso_utc()
        evaluation["wall_s"] = time.perf_counter() - eval_started
        agreement = evaluation.get("q_return_win_agreement")
        agreement_text = (
            f"{float(agreement):.3f}" if agreement is not None else "n/a"
        )
        print(
            f"eval {trigger} episode={episodes_run} wins={evaluation['wins']}/"
            f"{evaluation['episodes']} mean_ante={evaluation['mean_final_ante']} "
            f"head={evaluation['q_head']} agree={agreement_text} "
            f"sell_pref={evaluation['sell_preferred']}/{evaluation['sell_checks']} "
            f"failures={evaluation['failures']}",
            file=sys.stderr,
            flush=True,
        )
        emit_event(
            {
                "event": "eval",
                "trigger": trigger,
                "kind": evaluation.get("kind"),
                "episode": episodes_run,
                "wins": evaluation.get("wins"),
                "episodes": evaluation.get("episodes"),
                "win_rate": evaluation.get("win_rate"),
                "mean_final_ante": evaluation.get("mean_final_ante"),
                "median_final_ante": evaluation.get("median_final_ante"),
                "p90_final_ante": evaluation.get("p90_final_ante"),
                "max_final_ante": evaluation.get("max_final_ante"),
                "failures": evaluation.get("failures"),
                "q_head": evaluation.get("q_head"),
                "q_return_win_agreement": evaluation.get(
                    "q_return_win_agreement"
                ),
                "q_return_win_checks": evaluation.get(
                    "q_return_win_checks"
                ),
                "sell_preference_rate": evaluation.get(
                    "sell_preference_rate"
                ),
                "valid": evaluation.get("valid"),
                "wall_s": evaluation["wall_s"],
                "started_at": eval_started_at,
                "finished_at": evaluation["finished_at"],
                "result": evaluation,
            }
        )
        if _eval_improves(evaluation, best_eval):
            best_eval = dict(evaluation)
            save_model(best_path, episode=episodes_run, with_optimizer=False)

    def evaluate_fixture_set() -> None:
        if not eval_fixtures:
            return
        eval_started = time.perf_counter()
        eval_started_at = _iso_utc()
        evaluation = evaluate_policy(
            model=model,
            vocab=vocab,
            device=device,
            env_bin=_resolve_input_path(args.env_bin),
            config=_resolve_input_path(args.config),
            seeds=list(range(len(eval_fixtures))),
            ante_cap=args.ante_cap,
            max_steps=args.eval_max_steps if args.eval_max_steps is not None else args.max_steps,
            deck=args.deck,
            stake=args.stake,
            workers=args.eval_workers,
            episode_timeout=args.episode_timeout,
            completed_episodes=episodes_run,
            trigger="fixture_final",
            q_head=args.eval_q_head,
            policy_weights=survival_policy_weights,
            skip_min_ante=args.skip_min_ante,
            hint_builder=(
                None
                if args.hint_mode == "off"
                else lambda _seed, rng: make_hint_selector(
                    model=model,
                    device=device,
                    epsilon=0.0,
                    clear_weight=args.hint_clear_weight,
                    rng=rng,
                )
            ),
            fixtures=eval_fixtures,
            fixture_ratio=1.0,
            kind="fixture",
        )
        eval_history.append(evaluation)
        evaluation["started_at"] = eval_started_at
        evaluation["finished_at"] = _iso_utc()
        evaluation["wall_s"] = time.perf_counter() - eval_started
        print(
            f"eval fixture_final episodes={evaluation['fixture_episodes']} "
            f"wins={evaluation['wins']} mean_ante={evaluation['mean_final_ante']} "
            f"mean_gain={evaluation['mean_fixture_ante_gain']} "
            f"failures={evaluation['failures']}",
            file=sys.stderr,
            flush=True,
        )
        emit_event(
            {
                "event": "eval",
                "trigger": "fixture_final",
                "kind": "fixture",
                "episode": episodes_run,
                "wins": evaluation.get("wins"),
                "episodes": evaluation.get("episodes"),
                "win_rate": evaluation.get("win_rate"),
                "fixture_episodes": evaluation.get("fixture_episodes"),
                "mean_final_ante": evaluation.get("mean_final_ante"),
                "mean_fixture_ante_gain": evaluation.get(
                    "mean_fixture_ante_gain"
                ),
                "failures": evaluation.get("failures"),
                "q_head": evaluation.get("q_head"),
                "valid": evaluation.get("valid"),
                "wall_s": evaluation["wall_s"],
                "started_at": eval_started_at,
                "finished_at": evaluation["finished_at"],
                "result": evaluation,
            }
        )

    def run_eval_if_due() -> None:
        nonlocal next_eval_at
        while next_eval_at is not None and episodes_run >= next_eval_at:
            evaluate("periodic")
            next_eval_at += args.eval_every

    emit_event(
        {
            "event": "run_start",
            "fresh": resume_path is None,
            "start_episode": episodes_run,
            "episodes": args.episodes,
            "seed": args.seed,
            "episode_workers": args.episode_workers,
            "epsilon": _epsilon_at(args, decisions, choice_decisions),
            "epsilon_clock": args.epsilon_clock,
            "choice_decisions": choice_decisions,
            "stage_epsilons": _stage_epsilon_schedule(
                args, decisions, choice_decisions
            ),
            "config": _jsonable(vars(args)),
            "reward": reward_config.to_dict(),
            "model_config": _jsonable(model.config.to_dict()),
            "deck_context_mode": _deck_context_mode(model),
            "deck_context_version": _deck_context_version(model),
            "survival_mode": getattr(
                model.config, "q_survival_mode", "none"
            ),
            "survival_horizons": getattr(
                model.config, "q_survival_horizons", SURVIVAL_HORIZONS
            ),
            "survival_version": getattr(
                model.config, "q_survival_version", 1
            ),
            "survival_init_source_ante": survival_init_source_ante,
            "survival_migrated": survival_migrated,
            "survival_policy_weights": list(survival_policy_weights),
            "q_survival_target": args.q_survival_target,
            "q_survival_weight": q_survival_weight,
            "survival_loss_weights": list(survival_loss_weights),
            "survival_mc_mix": survival_mc_mix,
            "token_schema_version": vocab.token_schema_version,
            "token_caps": dict(vocab.token_caps),
            "outputs": {
                "output_dir": str(output_dir),
                "metrics": str(metrics_path),
                "summary": str(summary_path),
                "events": str(events_path) if events_path is not None else None,
                "store": str(store_path) if store_path is not None else None,
                "checkpoint": str(checkpoint_out),
                "best": str(best_path),
                "pretrained": str(pretrained_path),
            },
            "checkpoint": {
                "path": str(checkpoint_path),
                "stage": resume_extra.get("stage"),
                "episode": resume_extra.get("episode"),
            },
            "teacher": {
                "env_bin": str(args.env_bin),
                "config": str(args.config),
                "deck": args.deck,
                "stake": args.stake,
            },
            "git": _git_metadata(),
        }
    )

    batched_scorer: BatchedEntityScorer | None = None
    if args.inference_batch_size > 0:
        batched_scorer = BatchedEntityScorer(
            model,
            device,
            policy_weights=survival_policy_weights,
            amp_enabled=args.amp,
            max_batch=args.inference_batch_size,
            wait_ms=args.inference_batch_wait_ms,
        )
        atexit.register(batched_scorer.close)

    start_episode = episodes_run
    while start_episode < args.episodes:
        count = min(args.episode_workers, args.episodes - start_episode)
        epsilon = _epsilon_at(args, decisions, choice_decisions)
        stage_epsilons = _stage_epsilon_schedule(
            args, decisions, choice_decisions
        )

        def select_builder(seed: int | None, rng: random.Random) -> SelectAction:
            def on_select(payload: Mapping[str, Any]) -> None:
                event = dict(payload)
                event["event"] = "decision"
                event["episode"] = (
                    seed - args.seed
                    if isinstance(seed, int) and not isinstance(seed, bool)
                    else None
                )
                event["seed"] = seed
                emit_event(event)

            return make_select_action(
                model=model,
                device=device,
                epsilon=epsilon,
                rng=rng,
                counts=counts,
                shop_explore=args.shop_explore,
                blind_explore=args.blind_explore,
                count_bonus=args.count_bonus,
                stage_epsilons=stage_epsilons,
                amp_enabled=args.amp,
                skip_min_ante=args.skip_min_ante,
                q_head=args.train_q_head,
                policy_weights=survival_policy_weights,
                scorer=batched_scorer,
                on_select=on_select,
            )
        batch_start = time.perf_counter()
        results = collect_batch(
            vocab=vocab,
            env_bin=_resolve_input_path(args.env_bin),
            config=_resolve_input_path(args.config),
            start_episode=start_episode,
            count=count,
            seed_base=args.seed,
            ante_cap=args.ante_cap,
            max_steps=args.max_steps,
            deck=args.deck,
            stake=args.stake,
            reward_config=reward_config,
            select_builder=select_builder,
            workers=count,
            episode_timeout=args.episode_timeout,
            fixtures=fixtures,
            fixture_ratio=args.fixture_ratio,
            hint_builder=(
                None
                if args.hint_mode == "off"
                else lambda _seed, rng: make_hint_selector(
                    model=model,
                    device=device,
                    epsilon=args.hint_epsilon,
                    clear_weight=args.hint_clear_weight,
                    rng=rng,
                    force_random=len(hint_replay) < args.hint_warmup,
                )
            ),
            q_win_target_mode=args.q_win_target,
            probe_win_scorer=probe_win_scorer,
            skip_min_ante=args.skip_min_ante,
            deck_context_mode=_deck_context_mode(model),
        )
        batch_metrics: list[dict[str, float]] = []

        for index, seed, episode, error in results:
            episode_perf = time.perf_counter()
            if error is not None or episode is None:
                failures += 1
                episodes_run += 1
                error_text = str(error)[:500]
                failure_row = {
                    "episode": index,
                    "seed": seed,
                    "failed": True,
                    "error": error_text,
                    "started_at": session_started_at,
                    "finished_at": _iso_utc(),
                    "duration_s": time.perf_counter() - session_start,
                    "episode_duration_s": time.perf_counter() - episode_perf,
                    "episodes_run": episodes_run,
                    "epsilon": epsilon,
                    "replay": len(replay),
                    "training_steps": training_steps,
                    "q_head": args.train_q_head,
                    "extra": {
                        "batch_size": count,
                        "event_logging": events_path is not None,
                    },
                }
                append_jsonl(metrics_path, failure_row)
                emit_event(
                    {
                        "event": "episode",
                        "episode": index,
                        "seed": seed,
                        "failed": True,
                        "error": error_text,
                        "epsilon": epsilon,
                        "episodes_run": episodes_run,
                        "replay": len(replay),
                        "training_steps": training_steps,
                        "q_head": args.train_q_head,
                        "finished_at": failure_row["finished_at"],
                        "duration_s": failure_row["duration_s"],
                    }
                )
                emit_event(
                    {
                        "event": "error",
                        "episode": index,
                        "seed": seed,
                        "error": error_text,
                        "epsilon": epsilon,
                    }
                )
                continue

            transitions = episode.transitions
            # Survival event-TD and win-TD both need episode references.
            target_cached = survival_mode == "survival_v1" or (
                args.q_win_target in (
                    "win-td",
                    "win-td-event",
                )
            )
            if target_cached:
                transitions = tuple(
                    replace(
                        transition,
                        episode_id=index,
                        episode_position=position,
                    )
                    for position, transition in enumerate(transitions)
                )
                evicted_episodes = win_td_episodes.add(index, transitions)
                if isinstance(replay, StratifiedReplay):
                    for episode_id in evicted_episodes:
                        replay.remove_episode(episode_id)
                    if win_td_episodes.episode(index) is None:
                        # The episode was too large to reference; keep its raw
                        # sequence out of the coherent sampleable replay.
                        pass
                    else:
                        replay.add_many(transitions)
                else:
                    replay.add_many(transitions)
            else:
                replay.add_many(transitions)
            if survival_mode == "survival_v1":
                # Survival column 8 is the authoritative head, so the legacy
                # q_win episode diagnostics would be misleading and waste a
                # forward pass.
                episode_q_win_metrics: dict[str, float] = {}
            else:
                episode_q_win_metrics = q_win_episode_diagnostics(
                    model,
                    target_model,
                    transitions,
                    device=device,
                    amp_enabled=args.amp,
                )
            hint_replay.add_many(episode.hint_samples)
            for sample in episode.hint_samples:
                hint_counts[sample.hint_index] += 1
            result = episode.result
            won = bool(result.get("win"))
            final_ante = int(result["final_ante"])
            if won:
                wins += 1
            final_antes.append(final_ante)
            end_reason = str(result.get("end_reason", "unknown"))
            if episode.final_money is not None:
                final_monies.append(float(episode.final_money))
                if won:
                    clear_monies.append(float(episode.final_money))
                elif end_reason != "step_cap":
                    death_monies.append(float(episode.final_money))
            money_spent_values.append(float(episode.money_spent))
            if won:
                clear_spend.append(float(episode.money_spent))
            elif end_reason != "step_cap":
                death_spend.append(float(episode.money_spent))
            joker_buys_total += episode.joker_buys
            joker_sells_total += episode.joker_sells
            same_shop_joker_roundtrips_total += (
                episode.same_shop_joker_roundtrips
            )
            start_ante = episode.start_ante
            if episode.fixture is None:
                fresh_antes.append(final_ante)
                if won:
                    fresh_wins += 1
            else:
                fixture_antes.append(final_ante)
                if won:
                    fixture_wins += 1
                if start_ante is not None:
                    fixture_gains.append(max(0, final_ante - start_ante))
            episodes_run += 1
            choice_decisions += sum(
                1
                for transition in transitions
                if sum(1 for value in transition.action_mask if value) > 1
            )
            if won and args.win_replay_extra > 0:
                replay.add_many(transitions * args.win_replay_extra)
                hint_replay.add_many(
                    episode.hint_samples * args.win_replay_extra
                )

            for transition in transitions:
                decisions += 1
                if len(replay) >= args.warmup and decisions % args.train_every == 0:
                    for _gradient_step in range(args.gradient_steps):
                        sample = replay.sample(args.batch_size, replay_rng)
                        if survival_mode == "survival_v1":
                            survival_targets = None
                            survival_mask = None
                            survival_missing_episodes = 0
                            survival_target_metrics: dict[str, float] = {}
                            if survival_mc_mix < 1.0:
                                (
                                    survival_targets,
                                    survival_mask,
                                    survival_missing_episodes,
                                    survival_target_metrics,
                                ) = compute_survival_targets(
                                    model,
                                    target_model,
                                    sample,
                                    win_td_episodes,
                                    policy_weights=survival_policy_weights,
                                    ante_cap=args.ante_cap,
                                    event_count=args.win_td_event_count,
                                    max_steps=args.win_td_event_max_steps,
                                    event_kind=args.win_td_event_kind,
                                    cut_nongreedy=(
                                        args.win_td_event_cut_nongreedy
                                    ),
                                    cut_tolerance=(
                                        args.win_td_event_cut_tolerance
                                    ),
                                    amp_enabled=args.amp,
                                    device=device,
                                )
                            survival_mc_targets = None
                            survival_mc_mask = None
                            survival_mc_missing_episodes = 0
                            survival_mc_metrics: dict[str, float] = {}
                            if survival_mc_mix > 0.0:
                                (
                                    survival_mc_targets,
                                    survival_mc_mask,
                                    survival_mc_missing_episodes,
                                    survival_mc_metrics,
                                ) = compute_survival_mc_targets(
                                    sample,
                                    win_td_episodes,
                                    ante_cap=args.ante_cap,
                                )
                            step_metrics = learner.train_step(
                                sample,
                                survival_targets=survival_targets,
                                survival_mask=survival_mask,
                                survival_mc_targets=survival_mc_targets,
                                survival_mc_mask=survival_mc_mask,
                            )
                            step_metrics[
                                "q_survival_missing_episode"
                            ] = float(survival_missing_episodes)
                            # Scanner metrics describe target construction,
                            # not the chosen-action loss. Keep them distinct
                            # from the QLearner's per-horizon chosen metrics.
                            step_metrics.update(
                                {
                                    "q_survival_event_"
                                    + key.removeprefix(
                                        "q_survival_"
                                    ): value
                                    for key, value in (
                                        survival_target_metrics.items()
                                    )
                                }
                            )
                            step_metrics.update(survival_mc_metrics)
                            step_metrics[
                                "q_survival_mc_missing_episode"
                            ] = float(survival_mc_missing_episodes)
                        elif args.q_win_target == "win-td":
                            (
                                win_td_targets,
                                win_td_mask,
                                missing_episodes,
                            ) = compute_win_td_targets(
                                model,
                                target_model,
                                sample,
                                win_td_episodes,
                                steps=args.win_td_steps,
                                device=device,
                            )
                            step_metrics = learner.train_step(
                                sample,
                                win_td_targets=win_td_targets,
                                win_td_mask=win_td_mask,
                            )
                            step_metrics[
                                "q_win_td_missing_episode"
                            ] = float(missing_episodes)
                        elif args.q_win_target == "win-td-event":
                            (
                                win_td_targets,
                                win_td_mask,
                                missing_episodes,
                                event_metrics,
                            ) = compute_win_event_targets(
                                model,
                                target_model,
                                sample,
                                win_td_episodes,
                                event_count=args.win_td_event_count,
                                max_steps=args.win_td_event_max_steps,
                                event_kind=args.win_td_event_kind,
                                cut_nongreedy=(
                                    args.win_td_event_cut_nongreedy
                                ),
                                cut_tolerance=(
                                    args.win_td_event_cut_tolerance
                                ),
                                amp_enabled=args.amp,
                                device=device,
                            )
                            step_metrics = learner.train_step(
                                sample,
                                win_td_targets=win_td_targets,
                                win_td_mask=win_td_mask,
                            )
                            step_metrics[
                                "q_win_td_missing_episode"
                            ] = float(missing_episodes)
                            step_metrics.update(event_metrics)
                        else:
                            step_metrics = learner.train_step(sample)
                        batch_metrics.append(step_metrics)
                        latest_train_metrics = dict(step_metrics)
                        training_steps += 1
                        if training_steps % args.target_update == 0:
                            learner.sync_target()
                        if (
                            args.event_train_every > 0
                            and training_steps % args.event_train_every == 0
                        ):
                            emit_event(
                                {
                                    "event": "train_step",
                                    "episode": index,
                                    "step": training_steps,
                                    "replay": len(replay),
                                    "batch_size": args.batch_size,
                                    "epsilon": epsilon,
                                    "q_head": args.train_q_head,
                                    "loss": step_metrics.get("loss"),
                                    "q_return_loss": step_metrics.get(
                                        "q_return_loss"
                                    ),
                                    "q_win_loss": step_metrics.get("q_win_loss"),
                                    "q_depth_loss": step_metrics.get(
                                        "q_depth_loss"
                                    ),
                                    "target_mean": step_metrics.get("target_mean"),
                                    "q_mean": step_metrics.get("q_mean"),
                                    "metrics": step_metrics,
                                }
                            )

            if len(hint_replay) >= args.hint_warmup and episode.hint_samples:
                hint_metrics = None
                for _hint_step in range(args.hint_gradient_steps):
                    hint_metrics = learner.train_hint_step(
                        hint_replay.sample(args.batch_size, replay_rng),
                        weight=args.hint_loss_weight,
                        clear_weight=args.hint_clear_weight,
                    )
                    hint_steps += 1
                    latest_hint_metrics = dict(hint_metrics)
            else:
                hint_metrics = None

            ranking_metrics = q_win_ranking_diagnostics(
                model, transitions, device=device
            )

            reward_values = [
                float(transition.reward) for transition in transitions
            ]
            reward_stats = reward_statistics(reward_values)
            reward_sum = reward_stats["sum"]
            episode_history.append(
                {
                    "episode": index,
                    "win": won,
                    "final_ante": final_ante,
                    "fixture": episode.fixture is not None,
                    "start_ante": start_ante,
                    "reward_sum": reward_sum,
                }
            )
            cumulative_count = len(final_antes)
            cumulative = {
                "episodes": cumulative_count,
                "wins": wins,
                "win_rate": (
                    wins / cumulative_count if cumulative_count else None
                ),
                "mean_final_ante": (
                    sum(final_antes) / cumulative_count
                    if cumulative_count
                    else None
                ),
            }
            rolling_20 = rolling_episode_stats(episode_history, 20)
            rolling_50 = rolling_episode_stats(episode_history, 50)
            fresh_stats = {
                "episodes": len(fresh_antes),
                "wins": fresh_wins,
                "win_rate": (
                    fresh_wins / len(fresh_antes) if fresh_antes else None
                ),
                "mean_final_ante": (
                    sum(fresh_antes) / len(fresh_antes)
                    if fresh_antes
                    else None
                ),
            }
            fixture_stats = {
                "episodes": len(fixture_antes),
                "wins": fixture_wins,
                "win_rate": (
                    fixture_wins / len(fixture_antes)
                    if fixture_antes
                    else None
                ),
                "mean_final_ante": (
                    sum(fixture_antes) / len(fixture_antes)
                    if fixture_antes
                    else None
                ),
                "mean_ante_gain": (
                    sum(fixture_gains) / len(fixture_gains)
                    if fixture_gains
                    else None
                ),
            }
            reach_8_count = sum(1 for ante in final_antes if ante >= 8)
            action_counts_snapshot = counts.snapshot()
            kind_counts = action_kind_counts(action_counts_snapshot)
            cumulative_rewards = [
                float(row["reward_sum"])
                for row in episode_history
                if isinstance(row.get("reward_sum"), (int, float))
                and not isinstance(row.get("reward_sum"), bool)
            ]

            row = {
                "episode": index,
                "seed": seed,
                "win": won,
                "final_ante": final_ante,
                "fixture": str(episode.fixture) if episode.fixture is not None else None,
                "start_ante": start_ante,
                "final_blind_ante": episode.final_blind_ante,
                "final_blind": episode.final_blind,
                "final_blind_cleared": episode.final_blind_cleared,
                "final_blind_score": result.get("final_score"),
                "final_blind_target": result.get("final_target"),
                "ante_gain": (
                    max(0, final_ante - start_ante)
                    if start_ante is not None
                    else None
                ),
                "steps": int(result.get("steps", 0)),
                "transitions": len(transitions),
                "epsilon": epsilon,
                "epsilon_clock": args.epsilon_clock,
                "choice_decisions": choice_decisions,
                "stage_epsilons": stage_epsilons,
                "replay": len(replay),
                "replay_live": (
                    replay.live_counts()
                    if isinstance(replay, StratifiedReplay)
                    else None
                ),
                "training_steps": training_steps,
                "win_replay_extra": args.win_replay_extra,
                "reward_sum": reward_sum,
                "reward_mean": reward_stats["mean"],
                "reward_min": reward_stats["min"],
                "reward_max": reward_stats["max"],
                "reward_std": reward_stats["std"],
                "reward_positive_count": reward_stats["positive_count"],
                "reward_negative_count": reward_stats["negative_count"],
                "reward_zero_count": reward_stats["zero_count"],
                "action_counts": action_counts_snapshot,
                "action_kind_counts": kind_counts,
                "episode_action_counts": dict(episode.action_counts),
                "episode_action_kind_counts": action_kind_counts(
                    episode.action_counts
                ),
                "action_refs_total": episode.action_refs_total,
                "action_refs_unresolved": episode.action_refs_unresolved,
                "secondary_refs_total": episode.secondary_refs_total,
                "secondary_refs_unresolved": (
                    episode.secondary_refs_unresolved
                ),
                "final_money": episode.final_money,
                "money_spent": episode.money_spent,
                "joker_buys": episode.joker_buys,
                "joker_sells": episode.joker_sells,
                "same_shop_joker_roundtrips": (
                    episode.same_shop_joker_roundtrips
                ),
                "same_shop_joker_roundtrip_rate": (
                    episode.same_shop_joker_roundtrips
                    / episode.joker_buys
                    if episode.joker_buys
                    else None
                ),
                "transitions_total": decisions,
                "decisions_total": decisions,
                "hint_samples": len(episode.hint_samples),
                "hint_total": sum(hint_counts.values()),
                "started_at": session_started_at,
                "finished_at": _iso_utc(),
                "duration_s": time.perf_counter() - session_start,
                "episode_duration_s": time.perf_counter() - episode_perf,
                "episodes_run": episodes_run,
                "q_head": args.train_q_head,
                "eval_q_head": args.eval_q_head,
                "ante_cap": args.ante_cap,
                "cumulative_episodes": cumulative["episodes"],
                "cumulative_wins": cumulative["wins"],
                "cumulative_win_rate": cumulative["win_rate"],
                "cumulative_mean_final_ante": cumulative["mean_final_ante"],
                "cumulative_reward_sum": (
                    sum(cumulative_rewards) if cumulative_rewards else None
                ),
                "cumulative_reward_mean": (
                    statistics.fmean(cumulative_rewards)
                    if cumulative_rewards
                    else None
                ),
                "rolling_20_episodes": rolling_20["episodes"],
                "rolling_20_wins": rolling_20["wins"],
                "rolling_20_win_rate": rolling_20["win_rate"],
                "rolling_20_mean_final_ante": rolling_20["mean_final_ante"],
                "rolling_50_episodes": rolling_50["episodes"],
                "rolling_50_wins": rolling_50["wins"],
                "rolling_50_win_rate": rolling_50["win_rate"],
                "rolling_50_mean_final_ante": rolling_50["mean_final_ante"],
                "fresh": fresh_stats,
                "fixture_stats": fixture_stats,
                "fresh_episodes": fresh_stats["episodes"],
                "fresh_wins": fresh_stats["wins"],
                "fresh_win_rate": fresh_stats["win_rate"],
                "fresh_mean_final_ante": fresh_stats["mean_final_ante"],
                "fixture_episodes": fixture_stats["episodes"],
                "fixture_wins": fixture_stats["wins"],
                "fixture_win_rate": fixture_stats["win_rate"],
                "fixture_mean_final_ante": fixture_stats["mean_final_ante"],
                "fixture_mean_ante_gain": fixture_stats["mean_ante_gain"],
                "ante_histogram": ante_histogram(final_antes),
                "reach_8_count": reach_8_count,
                "reach_8_rate": (
                    reach_8_count / len(final_antes) if final_antes else None
                ),
                "train_metrics_count": len(batch_metrics),
                "extra": {
                    "end_reason": str(result.get("end_reason", "unknown")),
                    "deck": result.get("deck"),
                    "stake": result.get("stake"),
                    "batch_size": count,
                    "fixture": episode.fixture is not None,
                    "event_logging": events_path is not None,
                },
            }
            row.update(episode_q_win_metrics)
            row.update(ranking_metrics)
            row.update(flatten_numeric_metrics(latest_train_metrics))
            row.update(
                flatten_numeric_metrics(
                    latest_hint_metrics, prefix="train_hint_"
                )
            )
            if latest_train_metrics:
                for key in (
                    "loss",
                    "q_return_loss",
                    "q_win_loss",
                    "q_win_prob",
                    "q_win_prob_legal_mean",
                    "q_win_prob_spread",
                    "q_win_chosen_rank",
                    "q_win_labels",
                    "q_win_target_mean",
                    "q_win_positive_rate",
                    "q_win_mc_outcome_mean",
                    "q_win_td_error_abs_mean",
                    "q_win_td_error_p90",
                    "q_win_td_missing_episode",
                    "q_win_link_action_primary_proj_grad_norm",
                    "q_win_link_action_primary_proj_weight_norm",
                    "q_win_link_action_secondary_proj_grad_norm",
                    "q_win_link_action_secondary_proj_weight_norm",
                ):
                    if key in latest_train_metrics:
                        row[key] = latest_train_metrics[key]
            if latest_hint_metrics:
                for key in (
                    "hint_loss",
                    "hint_win_loss",
                    "hint_clear_loss",
                    "hint_mean",
                ):
                    if key in latest_hint_metrics:
                        row[key] = latest_hint_metrics[key]
            append_jsonl(metrics_path, row)
            summary_path.write_text(
                json.dumps(summary_payload(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            emit_event(
                {
                    **row,
                    "event": "episode",
                    "episode": index,
                    "seed": seed,
                    "win": won,
                    "final_ante": final_ante,
                    "start_ante": start_ante,
                    "ante_gain": row["ante_gain"],
                    "end_reason": row["extra"]["end_reason"],
                    "steps": row["steps"],
                    "transitions": len(transitions),
                    "reward_sum": reward_sum,
                    "reward_mean": reward_stats["mean"],
                    "epsilon": epsilon,
                    "replay": len(replay),
                    "training_steps": training_steps,
                    "q_head": args.train_q_head,
                    "episodes_run": episodes_run,
                    "win_rate": cumulative["win_rate"],
                    "mean_final_ante": cumulative["mean_final_ante"],
                    "rolling_20_win_rate": rolling_20["win_rate"],
                    "rolling_50_win_rate": rolling_50["win_rate"],
                    "fixture": episode.fixture is not None,
                    "action_counts": action_counts_snapshot,
                    "episode_action_counts": dict(episode.action_counts),
                    "episode_action_kind_counts": action_kind_counts(
                        episode.action_counts
                    ),
                    "action_refs_total": episode.action_refs_total,
                    "action_refs_unresolved": episode.action_refs_unresolved,
                    "secondary_refs_total": episode.secondary_refs_total,
                    "secondary_refs_unresolved": (
                        episode.secondary_refs_unresolved
                    ),
                    "final_money": episode.final_money,
                    "money_spent": episode.money_spent,
                    "joker_buys": episode.joker_buys,
                    "joker_sells": episode.joker_sells,
                    "same_shop_joker_roundtrips": (
                        episode.same_shop_joker_roundtrips
                    ),
                    "train_metrics": dict(latest_train_metrics),
                    "hint_metrics": dict(latest_hint_metrics),
                    "finished_at": row["finished_at"],
                    "duration_s": row["duration_s"],
                }
            )

        if (
            not trunk_unfrozen
            and freeze_limit > 0
            and episodes_run >= freeze_limit
        ):
            if args.train_scope_after != "heads":
                set_q_train_scope(model, args.train_scope_after)
                print(
                    f"unfroze trunk at episode {episodes_run}: "
                    f"{args.train_scope_after}",
                    file=sys.stderr,
                    flush=True,
                )
            trunk_unfrozen = True

        if args.log_every > 0 and episodes_run % args.log_every == 0:
            print(
                f"episode {episodes_run}/{args.episodes} "
                f"batch={time.perf_counter() - batch_start:.1f}s "
                f"decisions={decisions} updates={training_steps} "
                f"replay={len(replay)} epsilon={epsilon:.3f} "
                f"wins={wins} mean_ante="
                f"{(sum(final_antes) / len(final_antes)) if final_antes else None}",
                file=sys.stderr,
                flush=True,
            )
        run_eval_if_due()
        start_episode += count
        save_model(checkpoint_out, episode=episodes_run, with_optimizer=True)

    if eval_seeds:
        evaluate("final")
    evaluate_fixture_set()
    start_episode = args.episodes
    summary = summary_payload()
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    save_model(checkpoint_out, episode=episodes_run, with_optimizer=True)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if store is not None:
        store.close()
    if event_writer is not None:
        event_writer.close()
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        train(args)
    except (OnlineQError, OSError, ValueError) as error:
        print(f"online Q error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
