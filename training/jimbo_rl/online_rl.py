"""Bounded online RL pilot for the macro entity Q win head.

This is the first small online loop for M4, not a full-scale trainer. It spawns
``jimbo-env --policy external``, chooses one legal macro action per decision,
stores the resulting transitions in a bounded replay buffer, and trains the
entity transformer's per-action ``q_win`` head with masked off-policy
Double-DQN-style targets.

Notes
-----
* Decisions are chosen by epsilon-greedy exploration over every legal action.
  Teacher actions are never consulted and are not required to be legal.
* Intermediate transitions get reward ``0``. The terminal transition gets
  reward ``1`` for a win and ``0`` for a loss or a step cap.
* ``q_win_logits`` are logits trained with BCE. The online network picks the
  next action by its logit (monotonic with probability); the target network's
  chosen logit is passed through ``sigmoid`` before bootstrapping so the BCE
  target stays in ``[0, 1]``.
* Only ``q_win`` is trained. The depth head is left untrained in this pilot so
  the first loop has one clear objective.
* Epsilon decays once per collected decision by ``--epsilon-decay`` and is
  clamped at ``--epsilon-end``.
* ``checkpoint.pt`` is always the latest checkpoint. ``best.pt`` is written
  only when a held-out evaluation improves on the best evaluation so far. The
  comparison is lexicographic: wins first, then mean final ante. Evaluations
  with any environment failure are recorded but never selected as best.
  With no evaluation configured (the default), ``best.pt`` is never touched.
* Held-out evaluation is opt-in. It uses the same env/config/deck/stake/ante
  cap, epsilon ``0``, no replay inserts, and no gradient updates. Recommended
  invocation for real runs::

      --eval-seed-start 4000 --eval-seed-count 20 --eval-every 50

* ``metrics.jsonl`` gets one JSON row per training episode (successful or
  failed). ``summary.json`` is refreshed after every episode with the run
  config, eval history, best eval, and cumulative train stats. A JSON summary
  is also printed to stdout at the end.
* ``--resume CHECKPOINT`` restores the online model, target network, optimiser
  state, episode/decision/training-step counters, epsilon, eval history, and
  prior episode results. The replay buffer is **not** persisted: a resumed run
  starts with an empty buffer and must refill it to ``--warmup`` before
  training resumes. Metrics are appended to the existing ``metrics.jsonl``.
* The replay buffer keeps tokenized observations in memory. Raw JSON
  transitions are not written by this module.

Run from ``training/``::

    python -m jimbo_rl.online_rl \
        --checkpoint datasets/runs/stage3_q/best.pt \
        --output-dir datasets/runs/online_rl_pilot \
        --episodes 10 --warmup 256 --train-every 1

    # Resume and evaluate every 50 episodes.
    python -m jimbo_rl.online_rl \
        --resume datasets/runs/online_rl_pilot/checkpoint.pt \
        --output-dir datasets/runs/online_rl_pilot \
        --episodes 100 --eval-seed-start 4000 --eval-seed-count 20 \
        --eval-every 50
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .closed_loop import (
    DEFAULT_CONFIG,
    DEFAULT_DECK,
    DEFAULT_ENV_BIN,
    DEFAULT_STAKE,
    ClosedLoopError,
    EpisodeFailure,
    _legal_actions,
    _legal_positions,
    _resolve_input_path,
    load_entity_model,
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
    entity_batch_to_tensors,
    load_checkpoint as load_entity_checkpoint,
    save_checkpoint,
)
from .features import FEATURE_DIM, FEATURE_VERSION
from .policy import ACTION_FEATURE_DIM, ACTION_FEATURE_VERSION, encode_action
from .train_entity import resolve_device, set_seed

DEFAULT_OUTPUT_DIR = Path("datasets/runs/online_rl")
DEFAULT_REPLAY_CAPACITY = 20_000

ActionRows = tuple[tuple[float, ...], ...]
ActionMask = tuple[bool, ...]
ActionFeatures = Sequence[Sequence[float]]


class OnlineRLError(RuntimeError):
    """A configuration or checkpoint error detected before online training."""


# --- resume state -----------------------------------------------------------


@dataclass(frozen=True)
class ResumeState:
    """Counters and history restored from an online-RL checkpoint.

    ``start_episode`` is the next global episode index. The replay buffer is
    deliberately absent: it is not persisted by this pilot.
    """

    start_episode: int
    decisions: int
    training_steps: int
    epsilon: float
    failures: int
    episode_results: tuple[Mapping[str, Any], ...]
    eval_history: tuple[Mapping[str, Any], ...]
    best_eval: Mapping[str, Any] | None


# --- transitions and replay -------------------------------------------------


@dataclass(frozen=True)
class Transition:
    """One non-blind macro decision and its successor.

    ``action_index`` is positional in the decision's ``legal_actions`` list,
    exactly the value sent back to ``jimbo-env``. ``action_mask`` marks the
    legal rows; the collector only selects a legal position. ``reward`` is the
    macro reward (``0`` until the terminal transition).
    """

    observation: EntityTokens
    action_features: ActionRows
    action_mask: ActionMask
    action_index: int
    reward: float
    next_observation: EntityTokens | None
    next_action_features: ActionRows
    next_action_mask: ActionMask
    done: bool
    terminal_ante: int | None
    seed: int | None = None
    step: int | None = None
    stage: str | None = None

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
            raise ValueError(
                f"invalid chosen action index {self.action_index!r}"
            )
        if not self.action_mask[self.action_index]:
            raise ValueError("the chosen action is masked illegal")
        if not math.isfinite(self.reward):
            raise ValueError("transition reward must be finite")
        if len(self.next_action_features) != len(self.next_action_mask):
            raise ValueError("next action feature rows and mask disagree")
        if self.done:
            if self.next_observation is not None:
                raise ValueError("terminal transition must not have a next state")
            if self.next_action_features:
                raise ValueError(
                    "terminal transition must not have next action rows"
                )
        else:
            if self.next_observation is None:
                raise ValueError("non-terminal transition needs a next state")
            if not self.next_action_features:
                raise ValueError(
                    "non-terminal transition needs next action rows"
                )
            if not any(self.next_action_mask):
                raise ValueError(
                    "non-terminal transition has no legal next action"
                )
        if self.terminal_ante is not None:
            if (
                isinstance(self.terminal_ante, bool)
                or not isinstance(self.terminal_ante, int)
                or self.terminal_ante < 0
            ):
                raise ValueError(
                    f"invalid terminal ante {self.terminal_ante!r}"
                )


@dataclass(frozen=True)
class _PendingTransition:
    """A decision waiting for its successor state or terminal result."""

    observation: EntityTokens
    action_features: ActionRows
    action_mask: ActionMask
    action_index: int
    seed: int | None
    step: int | None
    stage: str | None

    def finalize(
        self,
        *,
        reward: float,
        next_observation: EntityTokens | None,
        next_action_features: ActionRows,
        next_action_mask: ActionMask,
        done: bool,
        terminal_ante: int | None,
    ) -> Transition:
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
            terminal_ante=terminal_ante,
            seed=self.seed,
            step=self.step,
            stage=self.stage,
        )


class ReplayBuffer:
    """Fixed-capacity FIFO replay with uniform sampling."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise ValueError("replay capacity must be an integer")
        if capacity <= 0:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self._items: deque[Transition] = deque(maxlen=capacity)

    def add(self, transition: Transition) -> None:
        self._items.append(transition)

    def sample(
        self,
        batch_size: int,
        *,
        rng: random.Random | None = None,
    ) -> list[Transition]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        if not self._items:
            raise ValueError("cannot sample from an empty replay buffer")
        source = rng if rng is not None else random
        population = list(self._items)
        return source.choices(population, k=batch_size)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterable[Transition]:
        return iter(self._items)


# --- action selection -------------------------------------------------------


def epsilon_greedy_action(
    q_values: Sequence[float],
    legal_positions: Sequence[int],
    *,
    epsilon: float,
    rng: random.Random | None = None,
) -> int:
    """Choose a positional legal action by epsilon-greedy q maximisation.

    Ties in greedy mode resolve to the lowest legal position. The caller passes
    q values for every legal-list row; ``legal_positions`` restricts the choice
    to unmasked rows.
    """

    if not math.isfinite(epsilon) or not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    positions = sorted(int(position) for position in legal_positions)
    if not positions:
        raise ValueError("at least one legal action is required")
    if len(set(positions)) != len(positions):
        raise ValueError("legal positions must be unique")
    if positions[0] < 0 or positions[-1] >= len(q_values):
        raise ValueError("legal action position is outside the q-value list")

    values: list[float] = []
    for position in positions:
        value = q_values[position]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"q value {position} is not a real number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"q value {position} is not finite")
        values.append(number)

    source = rng if rng is not None else random
    if epsilon > 0.0 and source.random() < epsilon:
        return source.choice(positions)

    best_local = 0
    for local_index in range(1, len(positions)):
        if values[local_index] > values[best_local]:
            best_local = local_index
    return positions[best_local]


def q_win_values(
    model: EntityTransformer,
    observation: EntityTokens,
    action_features: ActionFeatures,
    *,
    device: torch.device,
) -> list[float]:
    """Score every legal action of one tokenized observation."""

    rows = tuple(tuple(row) for row in action_features)
    if not rows:
        raise ValueError("at least one action feature row is required")
    for row in rows:
        if len(row) != ACTION_FEATURE_DIM:
            raise ValueError(
                f"action feature dim {len(row)} != {ACTION_FEATURE_DIM}"
            )

    tensors = entity_batch_to_tensors(
        collate_entity_tokens([observation]), device=device
    )
    actions = torch.tensor([rows], dtype=torch.float32, device=device)
    action_mask = torch.ones(
        (1, len(rows)), dtype=torch.bool, device=device
    )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(
                **tensors,
                action_features=actions,
                action_mask=action_mask,
            )
    finally:
        model.train(was_training)
    values = output.q_win_logits[0].detach().cpu().tolist()
    if not isinstance(values, list) or len(values) != len(rows):
        raise OnlineRLError("q_win head returned an unexpected shape")
    return [float(value) for value in values]


# --- collector --------------------------------------------------------------


@dataclass(frozen=True)
class CollectedEpisode:
    """One completed environment episode and its transitions."""

    result: Mapping[str, Any]
    transitions: tuple[Transition, ...]


SelectAction = Callable[
    [Mapping[str, Any], EntityTokens, ActionRows, tuple[int, ...]], int
]


def _legal_mask(legal_count: int, positions: Sequence[int]) -> ActionMask:
    legal = set(int(position) for position in positions)
    return tuple(position in legal for position in range(legal_count))


def collect_episode(
    *,
    env_bin: Path,
    config: Path,
    seed: int | None,
    ante_cap: int,
    max_steps: int | None,
    deck: str,
    stake: str,
    vocab: EntityVocab,
    select_action: SelectAction,
    on_transition: Callable[[Transition], None] | None = None,
) -> CollectedEpisode:
    """Run one external-policy episode and return its macro transitions.

    ``select_action`` receives the decision, its tokenized observation, every
    legal action's feature row, and the legal positional indices. It must return
    one of those indices; the collector stores it exactly as sent to the env.
    """

    pending: _PendingTransition | None = None
    transitions: list[Transition] = []

    def record(transition: Transition) -> None:
        transitions.append(transition)
        if on_transition is not None:
            on_transition(transition)

    def choose(decision: Mapping[str, Any]) -> int:
        nonlocal pending

        legal = _legal_actions(decision)
        positions = tuple(_legal_positions(decision, len(legal)))
        observation = decision.get("observation")
        if not isinstance(observation, Mapping):
            raise EpisodeFailure("decision observation is not an object")
        tokens = tokenize_observation(observation, vocab)
        rows = tuple(encode_action(entry) for entry in legal)
        mask = _legal_mask(len(legal), positions)

        chosen = select_action(decision, tokens, rows, positions)
        if (
            isinstance(chosen, bool)
            or not isinstance(chosen, int)
            or chosen not in positions
        ):
            raise EpisodeFailure(
                f"policy returned illegal action index {chosen!r}"
            )

        if pending is not None:
            record(
                pending.finalize(
                    reward=0.0,
                    next_observation=tokens,
                    next_action_features=rows,
                    next_action_mask=mask,
                    done=False,
                    terminal_ante=None,
                )
            )

        step = decision.get("step")
        stage = decision.get("stage")
        pending = _PendingTransition(
            observation=tokens,
            action_features=rows,
            action_mask=mask,
            action_index=chosen,
            seed=seed,
            step=step if isinstance(step, int) and not isinstance(step, bool) else None,
            stage=stage if isinstance(stage, str) else None,
        )
        return chosen

    result = run_episode(
        env_bin=env_bin,
        config=config,
        seed=seed,
        ante_cap=ante_cap,
        max_steps=max_steps,
        fixture=None,
        deck=deck,
        stake=stake,
        select_action=choose,
        supports_probes=False,
    )

    if pending is not None:
        win = bool(result["win"])
        final_ante = result["final_ante"]
        record(
            pending.finalize(
                reward=1.0 if win else 0.0,
                next_observation=None,
                next_action_features=(),
                next_action_mask=(),
                done=True,
                terminal_ante=int(final_ante),
            )
        )

    return CollectedEpisode(result=result, transitions=tuple(transitions))


# --- learning ---------------------------------------------------------------


def _pad_action_features(
    rows: Sequence[ActionRows],
    masks: Sequence[ActionMask],
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Right-pad variable-length action rows into a batch tensor."""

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
        if not item:
            continue
        features[index, : len(item)] = torch.tensor(item, dtype=torch.float32)
        action_mask[index, : len(mask)] = torch.tensor(mask, dtype=torch.bool)
    return features.to(device), action_mask.to(device)


def double_dqn_targets(
    *,
    rewards: Tensor,
    dones: Tensor,
    online_q_next_logits: Tensor,
    target_q_next_logits: Tensor,
    next_action_mask: Tensor,
    gamma: float,
) -> Tensor:
    """Masked Double-DQN bootstrap targets for the Q win probability head.

    The online logits choose the next action only among legal rows. The target
    network's chosen logit is converted with ``sigmoid`` because the head is
    trained by BCE against win probabilities. Terminal rows return the reward
    unchanged.
    """

    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if rewards.dim() != 1 or dones.dim() != 1:
        raise ValueError("rewards and dones must be 1-D")
    if rewards.shape != dones.shape:
        raise ValueError("rewards and dones disagree")
    if (
        online_q_next_logits.dim() != 2
        or target_q_next_logits.shape != online_q_next_logits.shape
        or next_action_mask.shape != online_q_next_logits.shape
    ):
        raise ValueError(
            "next q logits and action mask must have matching [batch, actions]"
        )
    if online_q_next_logits.shape[0] != rewards.shape[0]:
        raise ValueError("next q logits and rewards disagree on batch size")

    legal = next_action_mask.bool()
    done = dones.bool()
    if bool(torch.any(~done & ~legal.any(dim=1))):
        raise ValueError("a non-terminal row has no legal next action")

    if online_q_next_logits.shape[1] == 0:
        if bool(torch.any(~done)):
            raise ValueError("a non-terminal row has no next actions")
        return rewards.clone()

    masked_online = online_q_next_logits.masked_fill(
        ~legal, torch.finfo(online_q_next_logits.dtype).min
    )
    best_action = masked_online.argmax(dim=1)
    chosen_target_logits = target_q_next_logits.gather(
        1, best_action.unsqueeze(1)
    ).squeeze(1)
    target_probability = torch.sigmoid(chosen_target_logits)
    bootstrap = rewards + gamma * target_probability
    return torch.where(done, rewards, bootstrap)


class OnlineLearner:
    """Online and target entity models plus the Q-win optimiser."""

    def __init__(
        self,
        *,
        model: EntityTransformer,
        target_model: EntityTransformer,
        vocab: EntityVocab,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        gamma: float,
        gradient_clip: float | None,
    ) -> None:
        if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        self.model = model
        self.target_model = target_model
        self.vocab = vocab
        self.optimizer = optimizer
        self.device = device
        self.gamma = gamma
        self.gradient_clip = gradient_clip
        self.model.entity_vocab = vocab
        self.target_model.entity_vocab = vocab
        for parameter in self.target_model.parameters():
            parameter.requires_grad_(False)
        self.target_model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        *,
        device: torch.device,
        learning_rate: float,
        weight_decay: float,
        gamma: float,
        gradient_clip: float | None,
    ) -> "OnlineLearner":
        loaded = load_entity_model(checkpoint_path, device)
        if loaded is None:
            raise OnlineRLError(
                f"checkpoint {checkpoint_path} is not an entity-transformer "
                "checkpoint; online RL needs the entity Q model"
            )
        model, vocab = loaded
        for parameter in model.parameters():
            parameter.requires_grad_(True)

        target_model = EntityTransformer(model.config).to(device)
        target_model.load_state_dict(model.state_dict())
        target_model.eval()
        for parameter in target_model.parameters():
            parameter.requires_grad_(False)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        return cls(
            model=model,
            target_model=target_model,
            vocab=vocab,
            optimizer=optimizer,
            device=device,
            gamma=gamma,
            gradient_clip=gradient_clip,
        )

    @classmethod
    def resume_from_checkpoint(
        cls,
        checkpoint_path: Path,
        *,
        device: torch.device,
        learning_rate: float,
        weight_decay: float,
        gamma: float,
        gradient_clip: float | None,
    ) -> tuple["OnlineLearner", ResumeState]:
        """Rebuild a learner and its counters from an online-RL checkpoint.

        The online and target weights and the optimiser state are restored.
        The replay buffer is not stored in checkpoints and is not restored.
        """

        try:
            loaded = load_entity_checkpoint(checkpoint_path, device=device)
        except Exception as error:  # noqa: BLE001 - re-raised with context
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} could not be loaded: "
                f"{error}"
            ) from error

        model = loaded.get("model")
        vocab = loaded.get("vocab")
        if not isinstance(model, EntityTransformer) or not isinstance(
            vocab, EntityVocab
        ):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} did not rebuild an "
                "entity model and vocab"
            )
        model.to(device)
        for parameter in model.parameters():
            parameter.requires_grad_(True)

        extra = loaded.get("extra")
        if extra is None:
            extra = {}
        if not isinstance(extra, Mapping):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has invalid extra metadata"
            )

        target_model = EntityTransformer(model.config).to(device)
        target_state = extra.get("target_state")
        try:
            if target_state is None:
                target_model.load_state_dict(model.state_dict())
            else:
                target_model.load_state_dict(target_state)
        except Exception as error:  # noqa: BLE001 - re-raised with context
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has an incompatible "
                f"target state: {error}"
            ) from error

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        optimizer_state = loaded.get("optimizer_state")
        if optimizer_state is not None:
            try:
                optimizer.load_state_dict(optimizer_state)
            except Exception as error:  # noqa: BLE001 - re-raised with context
                raise OnlineRLError(
                    f"resume checkpoint {checkpoint_path} has an incompatible "
                    f"optimizer state: {error}"
                ) from error

        learner = cls(
            model=model,
            target_model=target_model,
            vocab=vocab,
            optimizer=optimizer,
            device=device,
            gamma=gamma,
            gradient_clip=gradient_clip,
        )

        state = extra.get("online_rl")
        if state is None:
            state = {}
        if not isinstance(state, Mapping):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has invalid "
                "online_rl metadata"
            )

        def count(key: str) -> int:
            value = state.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise OnlineRLError(
                    f"resume checkpoint {checkpoint_path} has invalid "
                    f"{key} counter {value!r}"
                )
            return value

        last_episode = state.get("episode", -1)
        if (
            isinstance(last_episode, bool)
            or not isinstance(last_episode, int)
            or last_episode < -1
        ):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has invalid episode "
                f"counter {last_episode!r}"
            )
        epsilon = state.get("epsilon", 1.0)
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(float(epsilon))
            or not 0.0 <= float(epsilon) <= 1.0
        ):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has invalid epsilon "
                f"{epsilon!r}"
            )

        episode_results = extra.get("episodes", ())
        if isinstance(episode_results, (str, bytes)) or not isinstance(
            episode_results, Sequence
        ):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has invalid episode history"
            )
        if not all(isinstance(item, Mapping) for item in episode_results):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has invalid episode history"
            )

        eval_history = extra.get("eval_history", ())
        if isinstance(eval_history, (str, bytes)) or not isinstance(
            eval_history, Sequence
        ):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has invalid eval history"
            )
        if not all(isinstance(item, Mapping) for item in eval_history):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has invalid eval history"
            )

        best_eval = extra.get("best_eval")
        if best_eval is not None and not isinstance(best_eval, Mapping):
            raise OnlineRLError(
                f"resume checkpoint {checkpoint_path} has invalid best eval"
            )

        return learner, ResumeState(
            start_episode=last_episode + 1,
            decisions=count("decisions"),
            training_steps=count("training_steps"),
            epsilon=float(epsilon),
            failures=count("failures"),
            episode_results=tuple(dict(item) for item in episode_results),
            eval_history=tuple(dict(item) for item in eval_history),
            best_eval=None if best_eval is None else dict(best_eval),
        )

    def sync_target(self) -> None:
        """Copy the online weights into the frozen target network."""

        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

    def train_step(
        self, transitions: Sequence[Transition]
    ) -> dict[str, float]:
        """One masked Q-win BCE update on a replay batch."""

        batch = tuple(transitions)
        if not batch:
            raise ValueError("cannot train on an empty batch")

        state_tensors = entity_batch_to_tensors(
            collate_entity_tokens(
                [transition.observation for transition in batch]
            ),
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

        self.model.train()
        output = self.model(
            **state_tensors,
            action_features=current_actions,
            action_mask=current_mask,
        )
        chosen_logits = output.q_win_logits.gather(
            1, chosen.unsqueeze(1)
        ).squeeze(1)

        targets = rewards.clone()
        next_indices = [
            index for index, transition in enumerate(batch) if not transition.done
        ]
        if next_indices:
            next_tokens = [batch[index].next_observation for index in next_indices]
            if any(tokens is None for tokens in next_tokens):  # pragma: no cover
                raise OnlineRLError("non-terminal transition is missing its next state")
            next_state_tensors = entity_batch_to_tensors(
                collate_entity_tokens(next_tokens), device=self.device
            )
            next_actions, next_action_mask = _pad_action_features(
                [batch[index].next_action_features for index in next_indices],
                [batch[index].next_action_mask for index in next_indices],
                device=self.device,
            )
            was_training = self.model.training
            self.model.eval()
            try:
                with torch.no_grad():
                    online_next = self.model(
                        **next_state_tensors,
                        action_features=next_actions,
                        action_mask=next_action_mask,
                    ).q_win_logits
                    target_next = self.target_model(
                        **next_state_tensors,
                        action_features=next_actions,
                        action_mask=next_action_mask,
                    ).q_win_logits
            finally:
                self.model.train(was_training)
            targets[next_indices] = double_dqn_targets(
                rewards=rewards[next_indices],
                dones=dones[next_indices],
                online_q_next_logits=online_next,
                target_q_next_logits=target_next,
                next_action_mask=next_action_mask,
                gamma=self.gamma,
            )

        loss = F.binary_cross_entropy_with_logits(chosen_logits, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.gradient_clip is not None and self.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.gradient_clip
            )
        self.optimizer.step()
        return {
            "loss": float(loss.detach()),
            "target_mean": float(targets.detach().mean()),
            "chosen_q_mean": float(
                torch.sigmoid(chosen_logits.detach()).mean()
            ),
        }


# --- evaluation -------------------------------------------------------------


def _mean_or_none(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def improves_on_best(
    candidate: Mapping[str, Any] | None,
    best: Mapping[str, Any] | None,
) -> bool:
    """Whether an eval entry improves lexicographically on ``best``.

    The metric is ``(wins, mean_final_ante)``. Evaluations with any failure
    are never eligible. A strict improvement is required, so exact ties keep
    the earlier checkpoint.
    """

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
    candidate_key = (wins, float(mean_ante))
    if best is None:
        return True
    if not isinstance(best, Mapping):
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
    return candidate_key > (best_wins, float(best_mean))


def evaluate_policy(
    *,
    learner: OnlineLearner,
    env_bin: Path,
    config: Path,
    seeds: Sequence[int],
    ante_cap: int,
    max_steps: int | None,
    deck: str,
    stake: str,
    completed_episodes: int,
    trigger: str,
) -> dict[str, Any]:
    """Run greedy held-out episodes without touching replay or the optimiser."""

    seed_list = tuple(int(seed) for seed in seeds)
    wins = 0
    final_antes: list[int] = []
    steps: list[int] = []
    end_reasons: dict[str, int] = {}
    failure_details: list[dict[str, Any]] = []

    was_training = learner.model.training
    learner.model.eval()
    try:
        for seed in seed_list:
            def select_action(
                decision: Mapping[str, Any],
                tokens: EntityTokens,
                rows: ActionRows,
                positions: tuple[int, ...],
            ) -> int:
                del decision
                values = q_win_values(
                    learner.model, tokens, rows, device=learner.device
                )
                return epsilon_greedy_action(
                    values, positions, epsilon=0.0
                )

            try:
                collected = collect_episode(
                    env_bin=env_bin,
                    config=config,
                    seed=seed,
                    ante_cap=ante_cap,
                    max_steps=max_steps,
                    deck=deck,
                    stake=stake,
                    vocab=learner.vocab,
                    select_action=select_action,
                    on_transition=None,
                )
            except EpisodeFailure as error:
                failure_details.append(
                    {"seed": seed, "error": str(error)[:500]}
                )
                continue

            result = collected.result
            if result["win"]:
                wins += 1
            final_antes.append(int(result["final_ante"]))
            steps.append(int(result["steps"]))
            reason = str(result.get("end_reason", "unknown"))
            end_reasons[reason] = end_reasons.get(reason, 0) + 1
    finally:
        learner.model.train(was_training)

    valid_count = len(final_antes)
    failures = len(failure_details)
    return {
        "episode": int(completed_episodes),
        "trigger": trigger,
        "seeds": list(seed_list),
        "episodes": len(seed_list),
        "wins": wins,
        "losses": valid_count - wins,
        "win_rate": wins / len(seed_list) if seed_list else 0.0,
        "mean_final_ante": _mean_or_none(final_antes),
        "median_final_ante": (
            float(statistics.median(final_antes)) if final_antes else None
        ),
        "mean_steps": _mean_or_none([float(value) for value in steps]),
        "end_reasons": dict(sorted(end_reasons.items())),
        "failures": failures,
        "failure_seeds": [item["seed"] for item in failure_details],
        "failure_examples": failure_details[:5],
        "valid": bool(seed_list) and failures == 0,
    }


# --- CLI --------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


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
        help="environment config (default: datasets/stage3/bench.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "initial entity-transformer checkpoint (model config + vocab); "
            "required unless --resume is given"
        ),
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "resume an online-RL checkpoint (model, target, optimiser, "
            "counters, epsilon, eval history); replay is not restored"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="checkpoint directory (default: datasets/runs/online_rl)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="number of training episodes to run this invocation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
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
        "--eval-seed-start",
        type=int,
        default=None,
        help=(
            "first held-out eval seed (default: --seed + 1000000); "
            "evaluation is off unless --eval-seed-count > 0"
        ),
    )
    parser.add_argument(
        "--eval-seed-count",
        type=int,
        default=0,
        help="number of held-out eval seeds (default: 0, evaluation off)",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
        help="evaluate every N training episodes (default: 50)",
    )
    parser.add_argument(
        "--eval-max-steps",
        type=int,
        default=None,
        help=(
            "macro-step cap for evaluation (default: same as --max-steps)"
        ),
    )
    parser.add_argument(
        "--replay-capacity",
        type=int,
        default=DEFAULT_REPLAY_CAPACITY,
        help=f"bounded replay size (default: {DEFAULT_REPLAY_CAPACITY})",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.1)
    parser.add_argument(
        "--epsilon-decay",
        type=float,
        default=0.995,
        help="multiplicative decay per collected decision (default: 0.995)",
    )
    parser.add_argument(
        "--target-update",
        type=int,
        default=200,
        help="sync the target network every N gradient steps",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=256,
        help="minimum replay transitions before the first update",
    )
    parser.add_argument(
        "--train-every",
        type=int,
        default=1,
        help="attempt an update every N collected decisions",
    )
    parser.add_argument(
        "--gradient-steps",
        type=int,
        default=1,
        help="gradient steps per update",
    )
    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=1.0,
        help="max gradient norm (<=0 disables clipping)",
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
        raise OnlineRLError("one of --checkpoint or --resume is required")
    if args.checkpoint is not None and args.resume is not None:
        raise OnlineRLError("--checkpoint and --resume are mutually exclusive")
    if args.episodes < 1:
        raise OnlineRLError("--episodes must be at least 1")
    if args.seed < 0:
        raise OnlineRLError("--seed must be non-negative")
    if args.ante_cap < 1:
        raise OnlineRLError("--ante-cap must be at least 1")
    if args.max_steps is not None and args.max_steps < 1:
        raise OnlineRLError("--max-steps must be at least 1")
    if args.eval_seed_start is not None and args.eval_seed_start < 0:
        raise OnlineRLError("--eval-seed-start must be non-negative")
    if args.eval_seed_count < 0:
        raise OnlineRLError("--eval-seed-count must be non-negative")
    if args.eval_every < 1:
        raise OnlineRLError("--eval-every must be at least 1")
    if args.eval_max_steps is not None and args.eval_max_steps < 1:
        raise OnlineRLError("--eval-max-steps must be at least 1")
    if args.replay_capacity < 1:
        raise OnlineRLError("--replay-capacity must be at least 1")
    if args.batch_size < 1:
        raise OnlineRLError("--batch-size must be at least 1")
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        raise OnlineRLError("--lr must be positive and finite")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0.0:
        raise OnlineRLError("--weight-decay must be non-negative and finite")
    if not math.isfinite(args.gamma) or not 0.0 <= args.gamma <= 1.0:
        raise OnlineRLError("--gamma must be in [0, 1]")
    for name, value in (
        ("--epsilon-start", args.epsilon_start),
        ("--epsilon-end", args.epsilon_end),
    ):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise OnlineRLError(f"{name} must be in [0, 1]")
    if (
        not math.isfinite(args.epsilon_decay)
        or not 0.0 < args.epsilon_decay <= 1.0
    ):
        raise OnlineRLError("--epsilon-decay must be in (0, 1]")
    if args.epsilon_end > args.epsilon_start:
        raise OnlineRLError("--epsilon-end cannot exceed --epsilon-start")
    if args.target_update < 1:
        raise OnlineRLError("--target-update must be at least 1")
    if args.warmup < 0:
        raise OnlineRLError("--warmup must be non-negative")
    if args.train_every < 1:
        raise OnlineRLError("--train-every must be at least 1")
    if args.gradient_steps < 1:
        raise OnlineRLError("--gradient-steps must be at least 1")
    if args.torch_threads is not None and args.torch_threads < 1:
        raise OnlineRLError("--torch-threads must be at least 1")
    if args.log_every < 1:
        raise OnlineRLError("--log-every must be at least 1")
    if not isinstance(args.deck, str) or not args.deck.strip():
        raise OnlineRLError("--deck must be a non-empty name")
    if not isinstance(args.stake, str) or not args.stake.strip():
        raise OnlineRLError("--stake must be a non-empty name")


def _checkpoint_payload(
    *,
    learner: OnlineLearner,
    args: argparse.Namespace,
    episode: int,
    episode_results: Sequence[Mapping[str, Any]],
    decisions: int,
    training_steps: int,
    replay_size: int,
    epsilon: float,
    wins: int,
    failures: int,
    total_transitions: int,
    eval_config: Mapping[str, Any],
    eval_history: Sequence[Mapping[str, Any]],
    best_eval: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "target_state": learner.target_model.state_dict(),
        "online_rl": {
            "episode": episode,
            "decisions": decisions,
            "training_steps": training_steps,
            "replay_size": replay_size,
            "epsilon": epsilon,
            "wins": wins,
            "failures": failures,
            "transitions_collected": total_transitions,
            "gamma": args.gamma,
            "target_update": args.target_update,
            "q_head": "q_win only; q_depth is not trained in this pilot",
            "selection": "epsilon-greedy over legal q_win logits",
            "target_semantics": (
                "Double-DQN: online argmax over legal next logits, target "
                "logit sigmoid bootstrap, terminal reward unchanged"
            ),
            "replay_persistence": (
                "not persisted; a resumed run starts with an empty replay "
                "buffer and refills to --warmup before training"
            ),
        },
        "args": _jsonable(vars(args)),
        "episodes": _jsonable(tuple(episode_results)),
        "eval": _jsonable(eval_config),
        "eval_history": _jsonable(tuple(eval_history)),
        "best_eval": _jsonable(best_eval),
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "action_feature_version": ACTION_FEATURE_VERSION,
        "action_feature_dim": ACTION_FEATURE_DIM,
    }


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _append_metric(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(row), sort_keys=True) + "\n")


def _mean_metric(metrics: Sequence[Mapping[str, float]], key: str) -> float | None:
    values = [
        float(item[key])
        for item in metrics
        if key in item and math.isfinite(float(item[key]))
    ]
    return sum(values) / len(values) if values else None


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Run the bounded actor/learner loop and return its summary."""

    _validate_args(args)
    try:
        device = resolve_device(args.device)
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise OnlineRLError(str(error)) from error
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    set_seed(args.seed)

    env_bin = _resolve_input_path(args.env_bin)
    config = _resolve_input_path(args.config)
    if not env_bin.is_file() or not os.access(env_bin, os.X_OK):
        raise OnlineRLError(f"jimbo-env not found or not executable: {env_bin}")
    if not config.is_file():
        raise OnlineRLError(f"config not found: {config}")

    if args.resume is not None:
        resume_path = _resolve_input_path(args.resume)
        if not resume_path.is_file():
            raise OnlineRLError(f"resume checkpoint not found: {resume_path}")
        learner, resume = OnlineLearner.resume_from_checkpoint(
            resume_path,
            device=device,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            gamma=args.gamma,
            gradient_clip=args.gradient_clip,
        )
    else:
        checkpoint = _resolve_input_path(args.checkpoint)
        if not checkpoint.is_file():
            raise OnlineRLError(f"checkpoint not found: {checkpoint}")
        learner = OnlineLearner.from_checkpoint(
            checkpoint,
            device=device,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            gamma=args.gamma,
            gradient_clip=args.gradient_clip,
        )
        resume = ResumeState(
            start_episode=0,
            decisions=0,
            training_steps=0,
            epsilon=args.epsilon_start,
            failures=0,
            episode_results=(),
            eval_history=(),
            best_eval=None,
        )

    replay = ReplayBuffer(args.replay_capacity)
    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    summary_path = output_dir / "summary.json"
    best_path = output_dir / "best.pt"
    latest_path = output_dir / "checkpoint.pt"
    if args.resume is None:
        metrics_path.write_text("", encoding="utf-8")
    else:
        metrics_path.touch(exist_ok=True)

    eval_seed_start = (
        args.eval_seed_start
        if args.eval_seed_start is not None
        else args.seed + 1_000_000
    )
    eval_seeds = tuple(
        range(eval_seed_start, eval_seed_start + args.eval_seed_count)
    )
    eval_max_steps = (
        args.eval_max_steps
        if args.eval_max_steps is not None
        else args.max_steps
    )
    eval_config = {
        "enabled": bool(eval_seeds),
        "seed_start": eval_seed_start,
        "seed_count": args.eval_seed_count,
        "every": args.eval_every,
        "max_steps": eval_max_steps,
        "selection": "lexicographic (wins, mean_final_ante); failures excluded",
    }

    start_episode = resume.start_episode
    epsilon = resume.epsilon
    decisions = resume.decisions
    training_steps = resume.training_steps
    failures = resume.failures
    episode_results: list[dict[str, Any]] = [
        dict(item) for item in resume.episode_results
    ]
    eval_history: list[dict[str, Any]] = [
        dict(item) for item in resume.eval_history
    ]
    best_eval: dict[str, Any] | None = (
        None if resume.best_eval is None else dict(resume.best_eval)
    )
    wins = sum(1 for item in episode_results if item.get("win") is True)
    final_antes = [
        int(item["final_ante"])
        for item in episode_results
        if isinstance(item.get("final_ante"), int)
        and not isinstance(item["final_ante"], bool)
    ]
    total_transitions = sum(
        int(item.get("transitions", 0))
        for item in episode_results
        if isinstance(item.get("transitions"), int)
    )

    started_at = time.perf_counter()
    session_decisions_start = decisions
    run_episodes = 0
    last_episode_index = start_episode - 1
    last_eval_completed: int | None = None

    episode_train_metrics: list[dict[str, float]] = []
    episode_transitions = 0
    episode_training_steps = 0

    def on_transition(transition: Transition) -> None:
        nonlocal decisions, training_steps, epsilon
        nonlocal episode_transitions, episode_training_steps

        replay.add(transition)
        decisions += 1
        episode_transitions += 1
        epsilon = max(args.epsilon_end, epsilon * args.epsilon_decay)
        if len(replay) < args.warmup:
            return
        if decisions % args.train_every != 0:
            return
        for _ in range(args.gradient_steps):
            batch = replay.sample(args.batch_size, rng=rng)
            episode_train_metrics.append(learner.train_step(batch))
            training_steps += 1
            episode_training_steps += 1
            if training_steps % args.target_update == 0:
                learner.sync_target()

    def select_action(
        decision: Mapping[str, Any],
        tokens: EntityTokens,
        rows: ActionRows,
        positions: tuple[int, ...],
    ) -> int:
        del decision
        values = q_win_values(learner.model, tokens, rows, device=device)
        return epsilon_greedy_action(values, positions, epsilon=epsilon, rng=rng)

    def save_model(path: Path, *, episode: int) -> None:
        extra = _checkpoint_payload(
            learner=learner,
            args=args,
            episode=episode,
            episode_results=episode_results,
            decisions=decisions,
            training_steps=training_steps,
            replay_size=len(replay),
            epsilon=epsilon,
            wins=wins,
            failures=failures,
            total_transitions=total_transitions,
            eval_config=eval_config,
            eval_history=eval_history,
            best_eval=best_eval,
        )
        save_checkpoint(
            path,
            model=learner.model,
            vocab=learner.vocab,
            config=learner.model.config,
            optimizer=learner.optimizer,
            epoch=episode if episode >= 0 else None,
            extra=extra,
        )

    def summary_payload() -> dict[str, Any]:
        elapsed = time.perf_counter() - started_at
        mean_final_ante = (
            sum(final_antes) / len(final_antes) if final_antes else None
        )
        best_checkpoint = (
            str(best_path)
            if best_eval is not None and best_path.is_file()
            else None
        )
        train_stats = {
            "episodes": len(episode_results),
            "episodes_run": run_episodes,
            "next_episode": last_episode_index + 1,
            "decisions": decisions,
            "wins": wins,
            "mean_final_ante": mean_final_ante,
            "transitions_collected": total_transitions,
            "transitions_stored": len(replay),
            "training_steps": training_steps,
            "failures": failures,
            "epsilon": epsilon,
        }
        return {
            # Backward-compatible flat keys.
            "episodes": len(episode_results),
            "episodes_run": run_episodes,
            "next_episode": last_episode_index + 1,
            "decisions": decisions,
            "wins": wins,
            "mean_final_ante": mean_final_ante,
            "transitions_stored": len(replay),
            "transitions_collected": total_transitions,
            "training_steps": training_steps,
            "failures": failures,
            "replay_capacity": replay.capacity,
            "epsilon": epsilon,
            "checkpoint": str(latest_path),
            "best_checkpoint": best_checkpoint,
            "metrics": str(metrics_path),
            "summary": str(summary_path),
            # Run metadata and richer sections.
            "config": _jsonable(vars(args)),
            "resume": (
                str(_resolve_input_path(args.resume))
                if args.resume is not None
                else None
            ),
            "replay_restored": False,
            "eval": eval_config,
            "eval_history": _jsonable(eval_history),
            "best_eval": _jsonable(best_eval),
            "train": train_stats,
            "wall_seconds": elapsed,
            "episodes_per_second": (
                run_episodes / elapsed if elapsed > 0.0 else None
            ),
            "decisions_per_second": (
                (decisions - session_decisions_start) / elapsed
                if elapsed > 0.0
                else None
            ),
        }

    def write_summary() -> None:
        _write_json_atomic(summary_path, summary_payload())

    def run_eval(trigger: str, completed_episodes: int) -> bool:
        nonlocal best_eval, last_eval_completed

        entry = evaluate_policy(
            learner=learner,
            env_bin=env_bin,
            config=config,
            seeds=eval_seeds,
            ante_cap=args.ante_cap,
            max_steps=eval_max_steps,
            deck=args.deck,
            stake=args.stake,
            completed_episodes=completed_episodes,
            trigger=trigger,
        )
        eval_history.append(entry)
        last_eval_completed = completed_episodes
        improved = improves_on_best(entry, best_eval)
        if improved:
            best_eval = entry
        for failure in entry.get("failure_examples", ())[:1]:
            print(
                f"eval seed {failure['seed']} failed: {failure['error']}",
                file=sys.stderr,
            )
        print(
            f"eval {trigger} episode={completed_episodes} "
            f"wins={entry['wins']}/{entry['episodes']} "
            f"mean_ante={entry['mean_final_ante']} "
            f"failures={entry['failures']} "
            f"improved={improved}",
            file=sys.stderr,
        )
        return improved

    if eval_seeds:
        improved = run_eval("initial", start_episode)
        if improved:
            save_model(best_path, episode=start_episode - 1)
        write_summary()

    for episode in range(start_episode, start_episode + args.episodes):
        seed = args.seed + episode
        run_episodes += 1
        episode_started = time.perf_counter()
        episode_train_metrics = []
        episode_transitions = 0
        episode_training_steps = 0
        episode_decisions_start = decisions
        result: dict[str, Any] | None = None
        error_message: str | None = None

        try:
            collected = collect_episode(
                env_bin=env_bin,
                config=config,
                seed=seed,
                ante_cap=args.ante_cap,
                max_steps=args.max_steps,
                deck=args.deck,
                stake=args.stake,
                vocab=learner.vocab,
                select_action=select_action,
                on_transition=on_transition,
            )
        except EpisodeFailure as error:
            failures += 1
            error_message = str(error)
            print(
                f"episode {episode} seed {seed} failed: {error}",
                file=sys.stderr,
            )
            if getattr(error, "stderr_tail", ""):
                print(error.stderr_tail, file=sys.stderr)
        else:
            result = dict(collected.result)
            result["transitions"] = len(collected.transitions)
            episode_results.append(result)
            total_transitions += len(collected.transitions)
            wins += 1 if result["win"] else 0
            final_antes.append(int(result["final_ante"]))

        last_episode_index = episode
        episode_wall_seconds = time.perf_counter() - episode_started
        episode_mean_loss = _mean_metric(episode_train_metrics, "loss")
        episode_mean_target = _mean_metric(episode_train_metrics, "target_mean")
        episode_mean_q = _mean_metric(episode_train_metrics, "chosen_q_mean")

        improved = False
        if eval_seeds and (episode + 1) % args.eval_every == 0:
            improved = run_eval("periodic", episode + 1)
            if improved:
                save_model(best_path, episode=episode)

        elapsed = time.perf_counter() - started_at
        metrics_row = {
            "episode": episode,
            "seed": seed,
            "failed": result is None,
            "error": error_message,
            "win": None if result is None else bool(result["win"]),
            "final_ante": None if result is None else int(result["final_ante"]),
            "end_reason": None if result is None else result.get("end_reason"),
            "steps": None if result is None else int(result["steps"]),
            "transitions": episode_transitions,
            "episode_decisions": decisions - episode_decisions_start,
            "decisions": decisions,
            "epsilon": epsilon,
            "replay_size": len(replay),
            "training_steps": training_steps,
            "episode_training_steps": episode_training_steps,
            "loss_mean": episode_mean_loss,
            "target_mean": episode_mean_target,
            "chosen_q_mean": episode_mean_q,
            "wall_seconds": elapsed,
            "episode_wall_seconds": episode_wall_seconds,
            "episodes_per_second": (
                run_episodes / elapsed if elapsed > 0.0 else None
            ),
            "decisions_per_second": (
                (decisions - session_decisions_start) / elapsed
                if elapsed > 0.0
                else None
            ),
            "env_failures": failures,
        }
        _append_metric(metrics_path, metrics_row)

        if result is None:
            print(
                f"episode {episode} seed {seed} failed after "
                f"{episode_transitions} transitions",
                file=sys.stderr,
            )
        elif episode % args.log_every == 0 or episode == (
            start_episode + args.episodes - 1
        ):
            print(
                f"episode {episode} seed {seed} "
                f"win={result['win']} "
                f"final_ante={result['final_ante']} "
                f"steps={result['steps']} "
                f"transitions={len(collected.transitions)} "
                f"buffer={len(replay)} "
                f"training_steps={training_steps} "
                f"epsilon={epsilon:.4f} "
                f"loss={episode_mean_loss}",
                file=sys.stderr,
            )

        save_model(latest_path, episode=episode)
        write_summary()

    completed_episodes = last_episode_index + 1
    if eval_seeds and last_eval_completed != completed_episodes:
        improved = run_eval("final", completed_episodes)
        if improved:
            save_model(best_path, episode=last_episode_index)

    save_model(latest_path, episode=last_episode_index)
    summary = summary_payload()
    _write_json_atomic(summary_path, summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        train(args)
    except (OnlineRLError, ClosedLoopError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


__all__ = [
    "ActionMask",
    "ActionRows",
    "CollectedEpisode",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_REPLAY_CAPACITY",
    "OnlineLearner",
    "OnlineRLError",
    "ReplayBuffer",
    "ResumeState",
    "SelectAction",
    "Transition",
    "build_arg_parser",
    "collect_episode",
    "double_dqn_targets",
    "epsilon_greedy_action",
    "evaluate_policy",
    "improves_on_best",
    "main",
    "q_win_values",
    "train",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
