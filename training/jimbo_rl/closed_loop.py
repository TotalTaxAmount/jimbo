"""Closed-loop evaluation of macro policies against ``jimbo-env``.

``jimbo-env`` owns the run loop and Micro. In ``external`` mode it blocks on
stdin at every macro-owned decision and prints one compact JSON object per
stdout line. This module drives that protocol for three policies:

- ``heuristic``: spawn the binary with ``--policy heuristic`` and only collect
  the terminal result. No checkpoint or PyTorch model is loaded.
- ``value``: probe every legal action on a cloned state, score each resulting
  observation with the entity transformer's ``V_win``/``V_depth`` heads, and
  choose one step of value lookahead.
- ``q``: score every legal action directly with the entity transformer's
  per-action Q heads (``q_win`` logit, terminal-ante distribution, scalar
  ``q_return``, and the weighted multi-horizon ``survival`` head) and
  choose one action. No probe is sent; the decision already carries every legal
  action.

At every blind prompt the env sends a normal ``stage="blind"`` decision whose
legal actions are Joker/consumable sales, consumable uses, and the final
``ContinueBlind`` control. Choosing ``ContinueBlind`` runs exactly one Micro
play/discard and then prompts again; choosing a sale or consumable keeps the
blind open and immediately prompts again.
``--policy value`` and ``--policy q`` both require an explicit ``--checkpoint``
holding an entity-transformer model and vocabulary.

Run from ``training/``::

    python -m jimbo_rl.closed_loop --policy heuristic --seeds 1 2 3 4 5
    python -m jimbo_rl.closed_loop --policy value \
        --checkpoint runs/entity_transformer/best.pt --seeds 1 2 3 4 5
    python -m jimbo_rl.closed_loop --policy q \
        --checkpoint runs/entity_transformer/best.pt --seeds 1 2 3 4 5
    python -m jimbo_rl.closed_loop --policy q --deck Blue --stake Red \
        --checkpoint runs/entity_transformer/best.pt

``--deck``/``--stake`` select the setup for generated runs and are ignored
with ``--fixture``, which carries its own setup. The env validates the names
and echoes the canonical ones (for example ``"Red"``) in its start message;
each episode result records them.

Relative input paths are resolved against the current directory first and the
repository root second, so the documented ``datasets/...`` and ``target/...``
paths work from either location.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from .entities import EntityVocab, collate_entity_tokens, tokenize_observation
from .action_refs import resolve_action_refs
from .entity_transformer import (
    EntityTransformer,
    entity_batch_to_tensors,
    load_checkpoint as load_entity_checkpoint,
    pad_action_references,
)
from .policy import encode_action
from .schema import DEPTH_BINS, DEPTH_MAX_ANTE, DEPTH_MIN_ANTE
from .survival import (
    DEFAULT_POLICY_WEIGHTS,
    SURVIVAL_HORIZONS,
    cleared_through,
    parse_survival_weights,
    weighted_survival_score,
)
from .train_entity import resolve_device

REACH_THRESHOLDS: tuple[int, ...] = (8, 10, 15, 20, 30, 38)

DEFAULT_ENV_BIN = Path("target/release/jimbo-env")
DEFAULT_CONFIG = Path("datasets/stage3/bench.yaml")
DEFAULT_DECK = "Red"
DEFAULT_STAKE = "White"

# Ante values behind each depth-bin logit, in bin order. The Q depth head
# shares the ``V_depth`` layout, so the expected terminal ante is
# ``sum(softmax(q_depth_logits) * DEPTH_ANTE_VALUES)``.
DEPTH_ANTE_VALUES: tuple[int, ...] = tuple(
    range(DEPTH_MIN_ANTE, DEPTH_MAX_ANTE + 1)
)
if len(DEPTH_ANTE_VALUES) != DEPTH_BINS:  # pragma: no cover - schema invariant
    raise RuntimeError("depth ante values disagree with DEPTH_BINS")

PROBE_END_REASONS: tuple[str, ...] = ("win", "lose", "step_cap")

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

STDERR_TAIL_LIMIT = 4000


class ClosedLoopError(RuntimeError):
    """A configuration or model-loading error detectable before a run."""


class EpisodeFailure(RuntimeError):
    """One episode failed; other seeds may continue."""

    def __init__(self, message: str, *, stderr_tail: str = "") -> None:
        super().__init__(message)
        self.stderr_tail = stderr_tail


# --- action selection -------------------------------------------------------


def _logit_values(logits: Sequence[float] | torch.Tensor) -> list[float]:
    """Return finite Python floats from a 1-D tensor or float sequence."""

    if isinstance(logits, torch.Tensor):
        raw = logits.detach().cpu().tolist()
        values = raw if isinstance(raw, list) else [raw]
    else:
        values = list(logits)

    result: list[float] = []
    for value in values:
        if isinstance(value, torch.Tensor):
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"logit is not a real number: {value!r}")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("logits must be finite")
        result.append(number)
    if not result:
        raise ValueError("at least one logit is required")
    return result


def softmax_probabilities(
    logits: Sequence[float] | torch.Tensor,
    temperature: float = 1.0,
) -> list[float]:
    """Return ``softmax(logits / temperature)`` for a finite 1-D logit list."""

    values = _logit_values(logits)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a positive finite number")

    scaled = [value / temperature for value in values]
    peak = max(scaled)
    if not math.isfinite(peak):
        # A temperature this small underflows the scaled logits. Return the
        # greedy limit instead of producing NaNs.
        best = max(range(len(values)), key=values.__getitem__)
        probabilities = [0.0] * len(values)
        probabilities[best] = 1.0
        return probabilities
    exponentials = [math.exp(value - peak) for value in scaled]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def choose_action(
    logits: Sequence[float] | torch.Tensor,
    *,
    temperature: float = 0.0,
    rng: random.Random | None = None,
) -> int:
    """Greedy argmax at temperature 0, otherwise sample from softmax.

    Ties in greedy mode resolve to the lowest index. The caller passes only
    legal-action logits, so padding masks are not needed here.
    """

    values = _logit_values(logits)
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be a non-negative finite number")

    if temperature == 0.0:
        return max(range(len(values)), key=values.__getitem__)

    probabilities = softmax_probabilities(values, temperature)
    source = rng if rng is not None else random
    draw = source.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if draw < cumulative:
            return index
    return len(probabilities) - 1


def _legal_actions(decision: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    legal = decision.get("legal_actions")
    if (
        not isinstance(legal, Sequence)
        or isinstance(legal, (str, bytes, bytearray))
        or not legal
    ):
        raise ClosedLoopError("decision has no legal actions")

    for position, entry in enumerate(legal):
        if not isinstance(entry, Mapping):
            raise ClosedLoopError(f"legal action {position} is not an object")
        declared = entry.get("index")
        if declared is not None and (
            isinstance(declared, bool)
            or not isinstance(declared, int)
            or declared != position
        ):
            raise ClosedLoopError(
                f"legal action {position} declares index {declared!r}; "
                "responses are positional"
            )
    return legal


def _legal_positions(decision: Mapping[str, Any], count: int) -> list[int]:
    mask = decision.get("legal_mask")
    if mask is None:
        return list(range(count))
    if (
        not isinstance(mask, Sequence)
        or isinstance(mask, (str, bytes, bytearray))
        or len(mask) != count
    ):
        raise ClosedLoopError("legal_mask does not match legal_actions")

    positions: list[int] = []
    for position, value in enumerate(mask):
        if value not in (0, 1, True, False):
            raise ClosedLoopError(f"legal_mask[{position}] is not 0 or 1")
        if bool(value):
            positions.append(position)
    if not positions:
        raise ClosedLoopError("decision marks every action illegal")
    return positions


# --- one-step value lookahead ------------------------------------------------


@dataclass(frozen=True)
class ValueCandidate:
    """Value-head score for one probed next state."""

    action_index: int
    p_win: float
    expected_ante: float
    done: bool = False
    end_reason: str | None = None


def _check_value_candidate(candidate: ValueCandidate) -> None:
    if (
        isinstance(candidate.action_index, bool)
        or not isinstance(candidate.action_index, int)
        or candidate.action_index < 0
    ):
        raise ValueError(
            f"candidate action_index is invalid: {candidate.action_index!r}"
        )
    if (
        not math.isfinite(candidate.p_win)
        or not 0.0 <= candidate.p_win <= 1.0
    ):
        raise ValueError(
            f"candidate p_win must be in [0, 1], got {candidate.p_win!r}"
        )
    if not math.isfinite(candidate.expected_ante):
        raise ValueError(
            "candidate expected_ante must be finite, got "
            f"{candidate.expected_ante!r}"
        )


def choose_value_action(
    candidates: Sequence[ValueCandidate],
    *,
    risk_epsilon: float = 0.05,
) -> int:
    """Pick one action from one-step value scores.

    The highest ``p_win`` is the target. Candidates whose ``p_win`` is within
    ``risk_epsilon`` of that target may trade a little win probability for a
    higher ``expected_ante``. Exact score ties resolve to the lower action
    index.
    """

    if not math.isfinite(risk_epsilon) or risk_epsilon < 0.0:
        raise ValueError("risk_epsilon must be a non-negative finite number")
    if not candidates:
        raise ValueError("at least one value candidate is required")

    for candidate in candidates:
        _check_value_candidate(candidate)

    best_p_win = max(candidate.p_win for candidate in candidates)
    risk_floor = best_p_win - risk_epsilon
    eligible = [
        candidate
        for candidate in candidates
        if candidate.p_win >= risk_floor
    ]

    best = min(
        eligible,
        key=lambda candidate: (
            -candidate.expected_ante,
            -candidate.p_win,
            candidate.action_index,
        ),
    )
    return best.action_index


def _resolve_entity_vocab(
    model: EntityTransformer,
    vocab: EntityVocab | None,
) -> EntityVocab:
    """Return the explicit vocab, falling back to the loader-attached one."""

    resolved = vocab if vocab is not None else getattr(model, "entity_vocab", None)
    if not isinstance(resolved, EntityVocab):
        raise ClosedLoopError(
            "entity model is missing its checkpoint vocab; load it with "
            "load_entity_model or pass vocab=..."
        )
    return resolved


def _deck_context_mode(model: EntityTransformer) -> str:
    return getattr(model.config, "deck_context_mode", "none")


def _entity_observation_tensors(
    observation: Mapping[str, Any],
    vocab: EntityVocab,
    device: torch.device,
    *,
    context: str,
    deck_context_mode: str = "none",
) -> dict[str, torch.Tensor]:
    """Tokenize/collate one observation and move its tensors to ``device``.

    ``set_v1`` checkpoints require observation schema 4 with the per-card
    ``deck_cards`` field. Older ``jimbo-env`` binaries emit schema 3, which
    tokenizes to an empty deck context, so they are rejected here instead of
    silently serving a deckless input.
    """

    if deck_context_mode == "set_v1":
        version = observation.get("schema_version")
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version < 4
        ):
            raise ClosedLoopError(
                f"{context}: deck_context_mode 'set_v1' requires observation "
                f"schema 4, got {version!r}"
            )
        if "deck_cards" not in observation:
            raise ClosedLoopError(
                f"{context}: deck_context_mode 'set_v1' requires the "
                "observation deck_cards field"
            )
    try:
        tokens = tokenize_observation(observation, vocab)
        batch = collate_entity_tokens([tokens])
        return entity_batch_to_tensors(batch, device=device)
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ClosedLoopError(f"{context}: {error}") from error


def _score_observation_value(
    model: EntityTransformer,
    observation: Mapping[str, Any],
    device: torch.device,
    *,
    vocab: EntityVocab | None = None,
) -> tuple[float, float]:
    """Return ``(p_win, expected_ante)`` from the entity value heads."""

    resolved_vocab = _resolve_entity_vocab(model, vocab)
    tensors = _entity_observation_tensors(
        observation,
        resolved_vocab,
        device,
        context="tokenize probe observation",
        deck_context_mode=_deck_context_mode(model),
    )
    try:
        with torch.no_grad():
            output = model(**tensors)
            p_win = float(
                model.win_probability(output.win_logits).reshape(-1)[0].item()
            )
            expected_ante = float(
                model.expected_ante(output.depth_logits).reshape(-1)[0].item()
            )
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ClosedLoopError(f"entity value forward: {error}") from error

    if not math.isfinite(p_win) or not 0.0 <= p_win <= 1.0:
        raise ClosedLoopError(
            f"value head produced an invalid p_win {p_win!r}"
        )
    if not math.isfinite(expected_ante):
        raise ClosedLoopError(
            "value head produced a non-finite expected_ante"
        )
    return p_win, expected_ante


def _score_value_probe(
    model: EntityTransformer,
    probe: Mapping[str, Any],
    device: torch.device,
    *,
    vocab: EntityVocab | None = None,
) -> ValueCandidate:
    """Score one validated probe entry.

    A terminal probe uses its ``win`` flag and ``final_ante`` directly. A
    ``step_cap`` end is a harness stop, not a game win, so it scores
    ``p_win = 0.0`` while keeping its final ante as depth. A non-terminal
    probe is encoded and scored by the value heads.
    """

    action_index = probe["action_index"]
    if probe["done"]:
        win = probe["win"]
        final_ante = probe["final_ante"]
        return ValueCandidate(
            action_index=action_index,
            p_win=1.0 if win else 0.0,
            expected_ante=float(final_ante),
            done=True,
            end_reason=probe["end_reason"],
        )

    observation = probe["observation"]
    p_win, expected_ante = _score_observation_value(
        model, observation, device, vocab=vocab
    )
    return ValueCandidate(
        action_index=action_index,
        p_win=p_win,
        expected_ante=expected_ante,
    )


def _load_checkpoint_mapping(
    checkpoint_path: Path, device: torch.device
) -> Mapping[str, Any]:
    """Read a raw checkpoint mapping before rebuilding the entity model."""

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ClosedLoopError(
            f"load checkpoint {checkpoint_path}: {error}"
        ) from error
    if not isinstance(checkpoint, Mapping):
        raise ClosedLoopError(
            f"checkpoint {checkpoint_path} is not a mapping"
        )
    return checkpoint


def load_entity_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[EntityTransformer, EntityVocab]:
    """Load an entity-transformer checkpoint and its vocabulary.

    Entity checkpoints carry ``entity_schema_version`` and are rebuilt through
    :func:`jimbo_rl.entity_transformer.load_checkpoint`. The returned model is
    in eval mode with gradients disabled. Its vocab is attached as
    ``entity_vocab`` so selectors can also accept just the model.
    """

    checkpoint = _load_checkpoint_mapping(checkpoint_path, device)
    if "entity_schema_version" not in checkpoint:
        raise ClosedLoopError(
            f"checkpoint {checkpoint_path} is not an entity-transformer "
            "checkpoint"
        )
    del checkpoint  # free the detection copy before rebuilding the model

    try:
        loaded = load_entity_checkpoint(checkpoint_path, device=device)
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ClosedLoopError(
            f"load entity checkpoint {checkpoint_path}: {error}"
        ) from error

    model = loaded.get("model")
    vocab = loaded.get("vocab")
    if not isinstance(model, EntityTransformer) or not isinstance(
        vocab, EntityVocab
    ):
        raise ClosedLoopError(
            f"entity checkpoint {checkpoint_path} did not rebuild a model "
            "and vocab"
        )

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.entity_vocab = vocab
    model.checkpoint_extra = loaded.get("extra", {})
    return model, vocab


def load_value_model(
    checkpoint_path: Path, device: torch.device
) -> EntityTransformer:
    """Load an entity-transformer checkpoint for value lookahead.

    The checkpoint is rebuilt with its vocabulary and scored through the entity
    value heads. Q-head weights are present in every entity checkpoint but are
    not used by value mode.
    """

    model, _vocab = load_entity_model(checkpoint_path, device)
    return model


def load_q_model(
    checkpoint_path: Path, device: torch.device
) -> EntityTransformer:
    """Load an entity-transformer checkpoint once for Q lookahead.

    Q mode can use the per-action ``q_win_head``/``q_depth_head`` weights or the
    scalar discounted ``q_return_head``. Older checkpoints without the return
    head still load; the missing head is initialized and only used when
    ``q_head="return"`` is requested.
    """

    model, _vocab = load_entity_model(checkpoint_path, device)
    return model


# --- Q lookahead ------------------------------------------------------------


@dataclass(frozen=True)
class QActionScore:
    """Q-head scores for one legal action at the current state."""

    action_index: int
    key: str | None
    p_win: float
    expected_ante: float
    return_value: float | None = None
    survival_score: float | None = None


def _sigmoid(value: float) -> float:
    """Return a numerically stable logistic value for one finite logit."""

    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _filter_skip_positions(
    decision: Mapping[str, Any],
    positions: Sequence[int],
    skip_min_ante: int,
) -> list[int]:
    """Apply the trainer's pre-blind skip ban to legal positions."""

    if skip_min_ante <= 0:
        return list(positions)
    stage = decision.get("stage")
    ante = decision.get("ante")
    if (
        stage != "pre_blind"
        or isinstance(ante, bool)
        or not isinstance(ante, int)
        or ante >= skip_min_ante
    ):
        return list(positions)
    legal = _legal_actions(decision)
    filtered = [
        position
        for position in positions
        if 0 <= position < len(legal)
        and not str(legal[position].get("key", "")).startswith(
            "skip_blind"
        )
    ]
    return filtered or list(positions)


def _filter_skip_scores(
    decision: Mapping[str, Any],
    scores: Sequence[QActionScore],
    skip_min_ante: int,
) -> list[QActionScore]:
    """Apply the trainer's pre-blind skip ban to scored actions."""

    if skip_min_ante <= 0:
        return list(scores)
    stage = decision.get("stage")
    ante = decision.get("ante")
    if (
        stage != "pre_blind"
        or isinstance(ante, bool)
        or not isinstance(ante, int)
        or ante >= skip_min_ante
    ):
        return list(scores)
    filtered = [
        score
        for score in scores
        if not str(score.key or "").startswith("skip_blind")
    ]
    return filtered or list(scores)


def _check_q_score(score: QActionScore) -> None:
    if (
        isinstance(score.action_index, bool)
        or not isinstance(score.action_index, int)
        or score.action_index < 0
    ):
        raise ValueError(
            f"Q score action_index is invalid: {score.action_index!r}"
        )
    if not math.isfinite(score.p_win) or not 0.0 <= score.p_win <= 1.0:
        raise ValueError(
            f"Q score p_win must be in [0, 1], got {score.p_win!r}"
        )
    if not math.isfinite(score.expected_ante):
        raise ValueError(
            "Q score expected_ante must be finite, got "
            f"{score.expected_ante!r}"
        )
    if score.return_value is not None and not math.isfinite(
        score.return_value
    ):
        raise ValueError(
            "Q score return_value must be finite, got "
            f"{score.return_value!r}"
        )
    if score.survival_score is not None and not math.isfinite(
        score.survival_score
    ):
        raise ValueError(
            "Q score survival_score must be finite, got "
            f"{score.survival_score!r}"
        )


def choose_q_action(
    scores: Sequence[QActionScore],
    *,
    risk_epsilon: float = 0.05,
    q_head: str = "win",
) -> int:
    """Pick one action from per-action Q scores.

    ``q_head="return"`` picks the highest scalar discounted return. The legacy
    ``q_head="win"`` mode picks the highest ``p_win`` and lets candidates within
    ``risk_epsilon`` trade a little win probability for a higher expected ante.
    ``q_head="survival"`` picks the highest weighted multi-horizon survival
    score with no risk/ante/p_win tie-breaker. Exact score ties resolve to the
    lower action index.
    """

    if not math.isfinite(risk_epsilon) or risk_epsilon < 0.0:
        raise ValueError("risk_epsilon must be a non-negative finite number")
    if q_head not in ("win", "return", "survival"):
        raise ValueError(
            f"q_head must be 'win', 'return' or 'survival', got {q_head!r}"
        )
    if not scores:
        raise ValueError("at least one Q action score is required")

    for score in scores:
        _check_q_score(score)

    if q_head == "return":
        if any(score.return_value is None for score in scores):
            raise ValueError("q_head='return' requires return_value scores")
        return min(
            scores,
            key=lambda score: (
                -float(score.return_value),
                score.action_index,
            ),
        ).action_index

    if q_head == "survival":
        if any(score.survival_score is None for score in scores):
            raise ValueError(
                "q_head='survival' requires survival_score values"
            )
        return min(
            scores,
            key=lambda score: (
                -float(score.survival_score),
                score.action_index,
            ),
        ).action_index

    best_p_win = max(score.p_win for score in scores)
    risk_floor = best_p_win - risk_epsilon
    eligible = [
        score for score in scores if score.p_win >= risk_floor
    ]

    best = min(
        eligible,
        key=lambda score: (
            -score.expected_ante,
            -score.p_win,
            score.action_index,
        ),
    )
    return best.action_index


def _q_scores_from_values(
    win_values: Sequence[Any],
    depth_values: Sequence[Any],
    legal: Sequence[Mapping[str, Any]],
    positions: Sequence[int],
    *,
    return_values: Sequence[Any] | None = None,
    survival_values: Sequence[Any] | None = None,
) -> list[QActionScore]:
    """Convert raw Q-head rows into validated per-legal-action scores.

    ``survival_values`` are already weighted survival scores (one per legal
    row) computed with the shared masked policy weights.
    """

    if len(win_values) != len(legal):
        raise ClosedLoopError(
            f"Q win head returned {len(win_values)} scores for "
            f"{len(legal)} legal action(s)"
        )
    if len(depth_values) != len(legal):
        raise ClosedLoopError(
            f"Q depth head returned {len(depth_values)} rows for "
            f"{len(legal)} legal action(s)"
        )
    if return_values is not None and len(return_values) != len(legal):
        raise ClosedLoopError(
            f"Q return head returned {len(return_values)} scores for "
            f"{len(legal)} legal action(s)"
        )
    if survival_values is not None and len(survival_values) != len(legal):
        raise ClosedLoopError(
            f"Q survival head returned {len(survival_values)} scores for "
            f"{len(legal)} legal action(s)"
        )

    scores: list[QActionScore] = []
    for position in positions:
        win_value = win_values[position]
        if isinstance(win_value, bool) or not isinstance(
            win_value, (int, float)
        ):
            raise ClosedLoopError(
                f"Q win logit {position} is not a real number: "
                f"{win_value!r}"
            )
        win_logit = float(win_value)
        if not math.isfinite(win_logit):
            raise ClosedLoopError(
                f"Q win logit {position} is not finite"
            )

        depth_logits = _logit_values(depth_values[position])
        if len(depth_logits) != DEPTH_BINS:
            raise ClosedLoopError(
                f"Q depth row {position} has {len(depth_logits)} logits != "
                f"{DEPTH_BINS}"
            )
        probabilities = softmax_probabilities(depth_logits, 1.0)
        expected_ante = sum(
            probability * ante
            for probability, ante in zip(
                probabilities, DEPTH_ANTE_VALUES
            )
        )

        return_value: float | None = None
        if return_values is not None:
            raw_return = return_values[position]
            if isinstance(raw_return, bool) or not isinstance(
                raw_return, (int, float)
            ):
                raise ClosedLoopError(
                    f"Q return value {position} is not a real number: "
                    f"{raw_return!r}"
                )
            return_value = float(raw_return)
            if not math.isfinite(return_value):
                raise ClosedLoopError(
                    f"Q return value {position} is not finite"
                )

        survival_score: float | None = None
        if survival_values is not None:
            raw_survival = survival_values[position]
            if isinstance(raw_survival, bool) or not isinstance(
                raw_survival, (int, float)
            ):
                raise ClosedLoopError(
                    f"Q survival score {position} is not a real number: "
                    f"{raw_survival!r}"
                )
            survival_score = float(raw_survival)
            if not math.isfinite(survival_score):
                raise ClosedLoopError(
                    f"Q survival score {position} is not finite"
                )

        key = legal[position].get("key")
        scores.append(
            QActionScore(
                action_index=position,
                key=key if isinstance(key, str) else None,
                p_win=_sigmoid(win_logit),
                expected_ante=float(expected_ante),
                return_value=return_value,
                survival_score=survival_score,
            )
        )

    for score in scores:
        _check_q_score(score)
    return scores


def _score_q_decision(
    model: EntityTransformer,
    decision: Mapping[str, Any],
    device: torch.device,
    *,
    vocab: EntityVocab | None = None,
    cleared: int | None = None,
    policy_weights: Sequence[float] = DEFAULT_POLICY_WEIGHTS,
) -> list[QActionScore]:
    """Score every legal action of one decision with the entity Q heads.

    Only positions marked legal by ``legal_mask`` are returned. ``p_win`` is
    ``sigmoid(q_win_logit)``, ``expected_ante`` is
    ``sum(softmax(q_depth_logits) * ante)`` over terminal antes 1..38,
    ``return_value`` is the scalar discounted Q-return head, and
    ``survival_score`` is the shared weighted multi-horizon survival score when
    the model exposes ``q_survival_logits``.

    ``cleared`` is the caller-tracked monotone public cleared count; when it is
    omitted the observation's displayed ante is used.
    """

    legal = _legal_actions(decision)
    positions = _legal_positions(decision, len(legal))

    observation = decision.get("observation")
    if not isinstance(observation, Mapping):
        raise ClosedLoopError("decision observation is not an object")

    action_rows: list[tuple[float, ...]] = []
    for entry in legal:
        row = encode_action(entry)
        if len(row) != model.config.action_feature_dim:
            raise ClosedLoopError(
                f"action feature dim {len(row)} != "
                f"{model.config.action_feature_dim}"
            )
        action_rows.append(row)

    resolved_vocab = _resolve_entity_vocab(model, vocab)
    tensors = _entity_observation_tensors(
        observation,
        resolved_vocab,
        device,
        context="tokenize decision observation",
        deck_context_mode=_deck_context_mode(model),
    )
    action_features = torch.tensor(
        [action_rows], dtype=torch.float32, device=device
    )
    # Every row is a legal-list entry, so all rows are valid inputs. The
    # separate legal_mask is applied after scoring.
    action_mask = torch.ones(
        (1, len(action_rows)), dtype=torch.bool, device=device
    )
    primary_refs = None
    secondary_refs = None
    if getattr(model.config, "action_link_mode", "none") != "none":
        references = tuple(
            resolve_action_refs(
                entry, observation, resolved_vocab
            )
            for entry in legal
        )
        primary_refs, secondary_refs = pad_action_references(
            [references],
            secondary_slots=model.config.action_secondary_slots,
            device=device,
        )

    try:
        with torch.no_grad():
            output = model(
                **tensors,
                action_features=action_features,
                action_mask=action_mask,
                action_primary_refs=primary_refs,
                action_secondary_refs=secondary_refs,
            )
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ClosedLoopError(f"entity Q forward: {error}") from error

    win_rows = output.q_win_logits.detach().cpu().tolist()
    depth_rows = output.q_depth_logits.detach().cpu().tolist()
    return_output = getattr(output, "q_return", None)
    return_rows = (
        return_output.detach().cpu().tolist()
        if return_output is not None
        else None
    )
    survival_output = getattr(output, "q_survival_logits", None)
    survival_rows = (
        survival_output.detach().float().cpu().tolist()
        if survival_output is not None
        else None
    )
    if (
        not isinstance(win_rows, list)
        or len(win_rows) != 1
        or not isinstance(win_rows[0], list)
    ):
        raise ClosedLoopError("entity Q win logits have an unexpected shape")
    if (
        not isinstance(depth_rows, list)
        or len(depth_rows) != 1
        or not isinstance(depth_rows[0], list)
    ):
        raise ClosedLoopError("entity Q depth logits have an unexpected shape")
    if return_rows is not None and (
        not isinstance(return_rows, list)
        or len(return_rows) != 1
        or not isinstance(return_rows[0], list)
    ):
        raise ClosedLoopError("entity Q return values have an unexpected shape")
    if survival_rows is not None and (
        not isinstance(survival_rows, list)
        or len(survival_rows) != 1
        or not isinstance(survival_rows[0], list)
        or len(survival_rows[0]) != len(legal)
        or any(
            not isinstance(row, list) or len(row) != SURVIVAL_HORIZONS
            for row in survival_rows[0]
        )
    ):
        raise ClosedLoopError(
            "entity Q survival logits have an unexpected shape"
        )

    survival_values: list[float] | None = None
    if survival_rows is not None:
        effective_cleared = (
            cleared
            if cleared is not None
            else cleared_through(observation)
        )
        survival_values = [0.0] * len(legal)
        for position in positions:
            probabilities = [
                _sigmoid(float(logit)) for logit in survival_rows[0][position]
            ]
            try:
                survival_values[position] = weighted_survival_score(
                    probabilities,
                    cleared=effective_cleared,
                    weights=policy_weights,
                )
            except ValueError as error:
                raise ClosedLoopError(
                    f"survival scoring at cleared={effective_cleared}: {error}"
                ) from error

    return _q_scores_from_values(
        win_rows[0],
        depth_rows[0],
        legal,
        positions,
        return_values=return_rows[0] if return_rows is not None else None,
        survival_values=survival_values,
    )


def _log_q_decision(
    decision: Mapping[str, Any],
    legal: Sequence[Mapping[str, Any]],
    scores: Sequence[QActionScore],
    chosen: int,
) -> None:
    chosen_key = legal[chosen].get("key") if 0 <= chosen < len(legal) else None
    ordered = sorted(
        scores,
        key=lambda score: (
            -score.p_win,
            -score.expected_ante,
            score.action_index,
        ),
    )
    details = " ".join(
        f"{score.action_index}:{score.key} "
        f"p_win={score.p_win:.4f} ante={score.expected_ante:.3f}"
        + (
            f" ret={score.return_value:.3f}"
            if score.return_value is not None
            else ""
        )
        + (
            f" sur={score.survival_score:.3f}"
            if score.survival_score is not None
            else ""
        )
        for score in ordered
    )
    print(
        f"q step={decision.get('step')} stage={decision.get('stage')} "
        f"ante={decision.get('ante')} chosen={chosen}:{chosen_key} "
        f"{details}",
        file=sys.stderr,
    )


def _make_q_selector(
    model: EntityTransformer,
    device: torch.device,
    *,
    risk_epsilon: float,
    q_head: str = "win",
    skip_min_ante: int = 0,
    verbose: bool = False,
    vocab: EntityVocab | None = None,
    policy_weights: Sequence[float] = DEFAULT_POLICY_WEIGHTS,
) -> Callable[[Mapping[str, Any]], int]:
    """Return a selector that scores the decision's own legal actions."""

    vocab = _resolve_entity_vocab(model, vocab)
    last_cleared = 0

    def select_action(decision: Mapping[str, Any]) -> int:
        nonlocal last_cleared
        legal = _legal_actions(decision)
        observation = decision.get("observation")
        if isinstance(observation, Mapping):
            last_cleared = cleared_through(
                observation, previous=last_cleared
            )
        scores = _score_q_decision(
            model,
            decision,
            device,
            vocab=vocab,
            cleared=last_cleared,
            policy_weights=policy_weights,
        )
        scores = _filter_skip_scores(
            decision, scores, skip_min_ante
        )
        chosen = choose_q_action(
            scores, risk_epsilon=risk_epsilon, q_head=q_head
        )
        if verbose:
            _log_q_decision(decision, legal, scores, chosen)
        return chosen

    return select_action


# --- process protocol -------------------------------------------------------


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass
    if process.poll() is None:
        try:
            process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if process.stdout is not None:
        try:
            process.stdout.close()
        except OSError:
            pass


def _reap_process(process: subprocess.Popen[str]) -> int | None:
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass
    try:
        return process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait()


def _stderr_tail(stderr_file: Any, limit: int = STDERR_TAIL_LIMIT) -> str:
    try:
        stderr_file.flush()
        stderr_file.seek(0, os.SEEK_END)
        size = stderr_file.tell()
        stderr_file.seek(max(0, size - limit))
        data = stderr_file.read()
        if isinstance(data, bytes):
            return data.decode("utf-8", errors="replace").strip()
        return str(data).strip()
    except (OSError, ValueError):
        return ""


def _validate_probes(
    message: Mapping[str, Any],
    requested: Sequence[int],
) -> list[dict[str, Any]]:
    """Validate one ``probes`` response against the requested indices."""

    if message.get("type") != "probes":
        raise EpisodeFailure(
            f"expected a probes response, got {message.get('type')!r}"
        )
    raw_probes = message.get("probes")
    if (
        not isinstance(raw_probes, Sequence)
        or isinstance(raw_probes, (str, bytes, bytearray))
    ):
        raise EpisodeFailure("probes response has no probes list")
    if len(raw_probes) != len(requested):
        raise EpisodeFailure(
            f"probes response has {len(raw_probes)} entries for "
            f"{len(requested)} requested action(s)"
        )

    probes: list[dict[str, Any]] = []
    for position, expected_index in enumerate(requested):
        entry = raw_probes[position]
        if not isinstance(entry, Mapping):
            raise EpisodeFailure(f"probe {position} is not an object")

        declared = entry.get("action_index")
        if (
            isinstance(declared, bool)
            or not isinstance(declared, int)
            or declared != expected_index
        ):
            raise EpisodeFailure(
                f"probe {position} declares action_index {declared!r}; "
                f"expected {expected_index}"
            )

        done = entry.get("done")
        if not isinstance(done, bool):
            raise EpisodeFailure(
                f"probe {position} has no boolean done field"
            )

        if done:
            if entry.get("observation") is not None:
                raise EpisodeFailure(
                    f"terminal probe {position} must have a null observation"
                )
            if entry.get("micro_context") is not None:
                raise EpisodeFailure(
                    f"terminal probe {position} must have a null micro_context"
                )
            win = entry.get("win")
            if not isinstance(win, bool):
                raise EpisodeFailure(
                    f"terminal probe {position} has no boolean win"
                )
            final_ante = entry.get("final_ante")
            if (
                isinstance(final_ante, bool)
                or not isinstance(final_ante, int)
                or final_ante < 0
            ):
                raise EpisodeFailure(
                    f"terminal probe {position} has invalid final_ante "
                    f"{final_ante!r}"
                )
            end_reason = entry.get("end_reason")
            if end_reason not in PROBE_END_REASONS:
                raise EpisodeFailure(
                    f"terminal probe {position} has invalid end_reason "
                    f"{end_reason!r}"
                )
            if win != (end_reason == "win"):
                raise EpisodeFailure(
                    f"terminal probe {position} disagrees between win and "
                    f"end_reason {end_reason!r}"
                )
        else:
            if not isinstance(entry.get("observation"), Mapping):
                raise EpisodeFailure(
                    f"non-terminal probe {position} has no observation object"
                )
            if not isinstance(entry.get("micro_context"), Mapping):
                raise EpisodeFailure(
                    f"non-terminal probe {position} has no micro_context "
                    "object"
                )
            for key in ("win", "final_ante", "end_reason"):
                if entry.get(key) is not None:
                    raise EpisodeFailure(
                        f"non-terminal probe {position} must not set {key}"
                    )
            legal = entry.get("legal_actions")
            if legal is not None:
                if (
                    not isinstance(legal, Sequence)
                    or isinstance(legal, (str, bytes, bytearray))
                ):
                    raise EpisodeFailure(
                        f"non-terminal probe {position} legal_actions is not "
                        "a list"
                    )
                for action_position, action in enumerate(legal):
                    if not isinstance(action, Mapping):
                        raise EpisodeFailure(
                            f"non-terminal probe {position} legal action "
                            f"{action_position} is not an object"
                        )
                    declared_action = action.get("index")
                    if declared_action is not None and (
                        isinstance(declared_action, bool)
                        or not isinstance(declared_action, int)
                        or declared_action != action_position
                    ):
                        raise EpisodeFailure(
                            f"non-terminal probe {position} legal action "
                            f"{action_position} declares index "
                            f"{declared_action!r}"
                        )
                mask = entry.get("legal_mask")
                if mask is not None:
                    if (
                        not isinstance(mask, Sequence)
                        or isinstance(mask, (str, bytes, bytearray))
                        or len(mask) != len(legal)
                    ):
                        raise EpisodeFailure(
                            f"non-terminal probe {position} legal_mask does "
                            "not match legal_actions"
                        )
                    for mask_position, value in enumerate(mask):
                        if value not in (0, 1, True, False):
                            raise EpisodeFailure(
                                f"non-terminal probe {position} "
                                f"legal_mask[{mask_position}] is not 0 or 1"
                            )

        probes.append(dict(entry))
    return probes


def _request_probes(
    process: subprocess.Popen[str],
    indices: Sequence[int],
) -> list[dict[str, Any]]:
    """Send one probe request and read exactly one ``probes`` response."""

    requested = list(indices)
    if not requested:
        raise EpisodeFailure("probe request needs at least one action")
    for index in requested:
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise EpisodeFailure(f"invalid probe action index {index!r}")

    if process.stdin is None:
        raise EpisodeFailure("jimbo-env stdin is not piped")
    if process.stdout is None:
        raise EpisodeFailure("jimbo-env stdout is not piped")

    try:
        process.stdin.write(json.dumps({"probe": requested}) + "\n")
        process.stdin.flush()
    except (BrokenPipeError, OSError) as error:
        raise EpisodeFailure(
            f"write probe request to jimbo-env: {error}"
        ) from error

    line = process.stdout.readline()
    if line == "":
        raise EpisodeFailure(
            "jimbo-env ended while waiting for a probes response"
        )
    text = line.strip()
    if not text:
        raise EpisodeFailure("jimbo-env emitted an empty probes line")
    try:
        message = json.loads(text)
    except json.JSONDecodeError as error:
        raise EpisodeFailure(
            f"malformed probes JSON from jimbo-env: {text[:200]!r}: {error}"
        ) from error
    if not isinstance(message, Mapping):
        raise EpisodeFailure(
            f"jimbo-env emitted a non-object probes message: {text[:200]!r}"
        )
    if message.get("type") == "error":
        raw = message.get("message", "unknown error")
        detail = raw if isinstance(raw, str) else str(raw)
        raise EpisodeFailure(f"jimbo-env error while probing: {detail}")
    return _validate_probes(message, requested)


def _start_seed(
    start: Mapping[str, Any],
    requested_seed: int | None,
) -> int:
    seed = start.get("seed", requested_seed)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise EpisodeFailure(f"start message has invalid seed {seed!r}")
    return seed


def _start_setup(
    start: Mapping[str, Any],
    key: str,
    default: str,
) -> str:
    """Return one canonical setup name from a start message.

    Envs older than the deck/stake fields omit them (or serialize them as
    ``null``); those runs keep the historical Red/White defaults. Present
    names are passed through unchanged because ``jimbo-env`` owns
    canonicalization and validation.
    """

    value = start.get(key)
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        raise EpisodeFailure(f"start message has invalid {key} {value!r}")
    return value


def _episode_from_messages(
    start: Mapping[str, Any],
    done: Mapping[str, Any],
    requested_seed: int | None,
) -> dict[str, Any]:
    seed = _start_seed(start, requested_seed)

    win = done.get("win")
    if not isinstance(win, bool):
        raise EpisodeFailure("done message has no boolean win")
    final_ante = done.get("final_ante")
    if (
        isinstance(final_ante, bool)
        or not isinstance(final_ante, int)
        or final_ante < 0
    ):
        raise EpisodeFailure(
            f"done message has invalid final_ante {final_ante!r}"
        )
    end_reason = done.get("end_reason")
    if end_reason not in ("win", "lose", "step_cap"):
        raise EpisodeFailure(
            f"done message has invalid end_reason {end_reason!r}"
        )
    steps = done.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise EpisodeFailure(f"done message has invalid steps {steps!r}")
    if win != (end_reason == "win"):
        raise EpisodeFailure(
            "done message win flag disagrees with end_reason"
        )

    result: dict[str, Any] = {
        "seed": seed,
        "deck": _start_setup(start, "deck", DEFAULT_DECK),
        "stake": _start_setup(start, "stake", DEFAULT_STAKE),
        "win": win,
        "final_ante": final_ante,
        "end_reason": end_reason,
        "steps": steps,
    }
    for key in ("final_score", "final_target"):
        value = done.get(key)
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise EpisodeFailure(
                f"done message has invalid {key} {value!r}"
            )
        result[key] = float(value)
    return result


def _drive_episode(
    process: subprocess.Popen[str],
    *,
    select_action: Callable[..., int] | None,
    requested_seed: int | None,
    supports_probes: bool = False,
    select_intent: Callable[
        [Mapping[str, Any]], Mapping[str, Any] | str | None
    ]
    | None = None,
) -> dict[str, Any]:
    if process.stdout is None:
        raise EpisodeFailure("jimbo-env stdout is not piped")

    def request_probes(indices: Sequence[int]) -> list[dict[str, Any]]:
        return _request_probes(process, indices)

    start_message: Mapping[str, Any] | None = None
    done_message: Mapping[str, Any] | None = None
    error_message: str | None = None

    while True:
        line = process.stdout.readline()
        if line == "":
            break
        text = line.strip()
        if not text:
            continue
        try:
            message = json.loads(text)
        except json.JSONDecodeError as error:
            raise EpisodeFailure(
                f"malformed JSON from jimbo-env: {text[:200]!r}: {error}"
            ) from error
        if not isinstance(message, Mapping):
            raise EpisodeFailure(
                f"jimbo-env emitted a non-object message: {text[:200]!r}"
            )

        kind = message.get("type")
        if kind == "start":
            if start_message is not None:
                raise EpisodeFailure("jimbo-env emitted more than one start")
            start_message = message
        elif kind == "decision":
            if start_message is None:
                raise EpisodeFailure(
                    "jimbo-env emitted a decision before start"
                )
            if select_action is None:
                raise EpisodeFailure(
                    "jimbo-env asked for an external action while running "
                    "the heuristic policy"
                )
            legal = message.get("legal_actions")
            if (
                not isinstance(legal, Sequence)
                or isinstance(legal, (str, bytes, bytearray))
            ):
                raise EpisodeFailure("decision has no legal_actions list")
            try:
                if supports_probes:
                    index = select_action(message, request_probes)
                else:
                    index = select_action(message)
            except EpisodeFailure:
                raise
            except Exception as error:  # noqa: BLE001 - reported per episode
                raise EpisodeFailure(
                    f"policy failed at step {message.get('step')}: {error}"
                ) from error
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < len(legal)
            ):
                raise EpisodeFailure(
                    f"policy returned invalid action_index {index!r} "
                    f"for {len(legal)} legal action(s)"
                )
            if process.stdin is None:
                raise EpisodeFailure("jimbo-env stdin is not piped")
            intent: Mapping[str, Any] | None = None
            if select_intent is not None:
                try:
                    selected_intent = select_intent(message)
                except EpisodeFailure:
                    raise
                except Exception as error:  # noqa: BLE001 - reported per episode
                    raise EpisodeFailure(
                        f"intent policy failed at step {message.get('step')}: {error}"
                    ) from error
                if selected_intent is not None and not isinstance(
                    selected_intent, (Mapping, str)
                ):
                    raise EpisodeFailure(
                        "intent policy returned a non-object, non-string intent"
                    )
                intent = selected_intent
            response: dict[str, Any] = {"action_index": index}
            if intent is not None:
                response["intent"] = intent if isinstance(intent, str) else dict(intent)
            try:
                process.stdin.write(json.dumps(response) + "\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                raise EpisodeFailure(
                    f"write action to jimbo-env: {error}"
                ) from error
        elif kind == "done":
            if start_message is None:
                raise EpisodeFailure("jimbo-env emitted done before start")
            done_message = message
            break
        elif kind == "error":
            raw = message.get("message", "unknown error")
            error_message = raw if isinstance(raw, str) else str(raw)
            break
        else:
            raise EpisodeFailure(
                f"unknown protocol message type {kind!r}"
            )

    if error_message is not None:
        code = _reap_process(process)
        suffix = f" (exit code {code})" if code not in (0, None) else ""
        raise EpisodeFailure(f"jimbo-env error{suffix}: {error_message}")

    if done_message is None:
        code = _reap_process(process)
        raise EpisodeFailure(
            "jimbo-env ended without a done message "
            f"(exit code {code})"
        )

    code = _reap_process(process)
    if code != 0:
        raise EpisodeFailure(f"jimbo-env exited with status {code}")
    if start_message is None:
        raise EpisodeFailure("jimbo-env emitted no start message")
    return _episode_from_messages(start_message, done_message, requested_seed)


def run_episode(
    *,
    env_bin: Path,
    config: Path,
    seed: int | None,
    ante_cap: int,
    max_steps: int | None,
    fixture: Path | None,
    deck: str = DEFAULT_DECK,
    stake: str = DEFAULT_STAKE,
    select_action: Callable[..., int] | None,
    supports_probes: bool = False,
    select_intent: Callable[
        [Mapping[str, Any]], Mapping[str, Any] | str | None
    ]
    | None = None,
    episode_timeout: float | None = None,
) -> dict[str, Any]:
    """Run one ``jimbo-env`` process and return its terminal metrics.

    ``select_action`` is ``None`` for ``--policy heuristic``. Otherwise the
    binary runs in external mode and the callback returns a positional legal
    action index for every macro decision, including blind-stage sale or
    ``ContinueBlind`` decisions. With ``supports_probes`` the callback also
    receives a probe request function and may ask the env to evaluate cloned
    next states before choosing.

    ``deck`` and ``stake`` are passed straight through to ``jimbo-env`` for
    generated runs and ignored with ``fixture``, which carries its own setup.
    ``jimbo-env`` validates the names.

    ``episode_timeout`` is a wall-clock safety limit for one environment
    process. When it fires, the child is killed and the episode is reported as
    a timeout failure instead of blocking a collection batch indefinitely.
    """

    if episode_timeout is not None and (
        not math.isfinite(episode_timeout) or episode_timeout <= 0.0
    ):
        raise ClosedLoopError("episode_timeout must be positive and finite")

    command = [str(env_bin)]
    if fixture is not None:
        command.extend(["--fixture", str(fixture)])
    else:
        if seed is None:
            raise ClosedLoopError("a seed is required without --fixture")
        for flag, value in (("--deck", deck), ("--stake", stake)):
            if not isinstance(value, str) or not value.strip():
                raise ClosedLoopError(f"{flag} must be a non-empty name")
        command.extend(
            [
                "--seed",
                str(seed),
                "--ante-cap",
                str(ante_cap),
                "--deck",
                deck,
                "--stake",
                stake,
            ]
        )
    command.extend(["--config", str(config)])
    command.extend(
        ["--policy", "external" if select_action is not None else "heuristic"]
    )
    if max_steps is not None:
        command.extend(["--max-steps", str(max_steps)])

    stderr_text = ""
    timed_out = threading.Event()
    watchdog: threading.Timer | None = None
    stderr_file = tempfile.TemporaryFile(mode="w+b")
    try:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as error:
            raise EpisodeFailure(
                f"failed to start {env_bin}: {error}"
            ) from error

        if episode_timeout is not None:
            def kill_on_timeout() -> None:
                timed_out.set()
                try:
                    process.kill()
                except OSError:
                    pass

            watchdog = threading.Timer(episode_timeout, kill_on_timeout)
            watchdog.daemon = True
            watchdog.start()

        try:
            episode = _drive_episode(
                process,
                select_action=select_action,
                requested_seed=seed,
                supports_probes=supports_probes,
                select_intent=select_intent,
            )
        finally:
            if watchdog is not None:
                watchdog.cancel()
            _terminate_process(process)
            stderr_text = _stderr_tail(stderr_file)
        if timed_out.is_set():
            raise EpisodeFailure(
                f"episode timed out after {episode_timeout:.1f}s"
            )
        return episode
    except EpisodeFailure as error:
        if timed_out.is_set():
            error = EpisodeFailure(
                f"episode timed out after {episode_timeout:.1f}s"
            )
        if not error.stderr_tail:
            error.stderr_tail = stderr_text
        raise error
    finally:
        if watchdog is not None:
            watchdog.cancel()
        stderr_file.close()


# --- metrics ----------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile over a non-empty sample."""

    if not values:
        raise ValueError("percentile needs at least one value")
    if not 0.0 <= q <= 100.0:
        raise ValueError("percentile q must be in [0, 100]")

    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (q / 100.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def aggregate_episodes(
    episodes: Sequence[Mapping[str, Any]],
    *,
    thresholds: Sequence[int] = REACH_THRESHOLDS,
) -> dict[str, Any]:
    """Aggregate terminal metrics. Failed episodes are excluded by caller."""

    count = len(episodes)
    if count == 0:
        return {
            "episodes": 0,
            "wins": 0,
            "win_rate": None,
            "final_ante": {
                "mean": None,
                "median": None,
                "p90": None,
                "max": None,
            },
            "reach_probability": {
                str(threshold): None for threshold in thresholds
            },
            "mean_steps": None,
            "end_reasons": {},
        }

    wins = sum(1 for episode in episodes if bool(episode.get("win")))
    final_antes = [float(episode["final_ante"]) for episode in episodes]
    steps = [float(episode["steps"]) for episode in episodes]

    end_reasons: dict[str, int] = {}
    for episode in episodes:
        reason = str(episode.get("end_reason", "unknown"))
        end_reasons[reason] = end_reasons.get(reason, 0) + 1

    return {
        "episodes": count,
        "wins": wins,
        "win_rate": wins / count,
        "final_ante": {
            "mean": sum(final_antes) / count,
            "median": float(statistics.median(final_antes)),
            "p90": percentile(final_antes, 90.0),
            "max": max(final_antes),
        },
        "reach_probability": {
            str(threshold): (
                sum(1 for ante in final_antes if ante >= threshold) / count
            )
            for threshold in thresholds
        },
        "mean_steps": sum(steps) / count,
        "end_reasons": dict(sorted(end_reasons.items())),
    }


# --- CLI --------------------------------------------------------------------


def _seed_token(value: str) -> list[int]:
    """Parse one ``--seeds`` token, accepting ``1,2,3`` and ``0x`` seeds."""

    seeds: list[int] = []
    for part in value.split(","):
        text = part.strip()
        if not text:
            raise argparse.ArgumentTypeError(
                f"empty seed in {value!r}"
            )
        try:
            seed = (
                int(text, 16)
                if text.lower().lstrip("+").startswith("0x")
                else int(text, 10)
            )
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"invalid seed {text!r}"
            ) from error
        if seed < 0:
            raise argparse.ArgumentTypeError("seeds must be non-negative")
        seeds.append(seed)
    return seeds


def _resolve_input_path(path: str | Path) -> Path:
    """Resolve repo-relative defaults from either the repo root or training/."""

    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate

    direct = (Path.cwd() / candidate).resolve()
    if direct.exists():
        return direct
    fallback = (REPOSITORY_ROOT / candidate).resolve()
    if fallback.exists():
        return fallback
    return direct


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.seed_count is not None and args.seeds is not None:
        raise ClosedLoopError(
            "--seeds cannot be combined with --seed-count"
        )
    if args.seeds is not None:
        if args.seed_start != 1:
            raise ClosedLoopError(
                "--seeds cannot be combined with --seed-start"
            )
        seeds = [seed for group in args.seeds for seed in group]
    elif args.seed_count is not None:
        if args.seed_count < 1:
            raise ClosedLoopError("--seed-count must be at least 1")
        seeds = list(
            range(args.seed_start, args.seed_start + args.seed_count)
        )
    else:
        seeds = [args.seed_start]
    if any(seed < 0 for seed in seeds):
        raise ClosedLoopError("seeds must be non-negative")
    return seeds


def _log_value_decision(
    decision: Mapping[str, Any],
    legal: Sequence[Mapping[str, Any]],
    candidates: Sequence[ValueCandidate],
    chosen: int,
) -> None:
    chosen_key = legal[chosen].get("key") if 0 <= chosen < len(legal) else None
    ordered = sorted(
        candidates,
        key=lambda candidate: (
            -candidate.p_win,
            -candidate.expected_ante,
            candidate.action_index,
        ),
    )
    details = " ".join(
        f"{candidate.action_index}:{legal[candidate.action_index].get('key')} "
        f"p_win={candidate.p_win:.4f} "
        f"ante={candidate.expected_ante:.3f}"
        + (
            f" end={candidate.end_reason}"
            if candidate.end_reason is not None
            else ""
        )
        for candidate in ordered
    )
    print(
        f"value step={decision.get('step')} stage={decision.get('stage')} "
        f"ante={decision.get('ante')} chosen={chosen}:{chosen_key} "
        f"{details}",
        file=sys.stderr,
    )


def _make_value_selector(
    model: EntityTransformer,
    device: torch.device,
    *,
    risk_epsilon: float,
    skip_min_ante: int = 0,
    verbose: bool = False,
    vocab: EntityVocab | None = None,
) -> Callable[
    [Mapping[str, Any], Callable[[Sequence[int]], Sequence[Mapping[str, Any]]]],
    int,
]:
    vocab = _resolve_entity_vocab(model, vocab)

    def select_action(
        decision: Mapping[str, Any],
        probe: Callable[[Sequence[int]], Sequence[Mapping[str, Any]]],
    ) -> int:
        legal = _legal_actions(decision)
        positions = _filter_skip_positions(
            decision,
            _legal_positions(decision, len(legal)),
            skip_min_ante,
        )
        probes = probe(positions)
        candidates = [
            _score_value_probe(model, entry, device, vocab=vocab)
            for entry in probes
        ]
        chosen = choose_value_action(
            candidates, risk_epsilon=risk_epsilon
        )
        if verbose:
            _log_value_decision(decision, legal, candidates, chosen)
        return chosen

    return select_action


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        choices=("heuristic", "value", "q"),
        default="heuristic",
        help=(
            "heuristic baseline, one-step value lookahead, or direct "
            "per-action Q scoring (default: heuristic)"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "entity-transformer checkpoint; required by --policy value and "
            "--policy q"
        ),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=_seed_token,
        default=None,
        metavar="SEED",
        help="seed(s); also accepts comma lists such as 1,2,3",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=1,
        help="first seed when --seeds is absent (default: 1)",
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=None,
        help="number of consecutive seeds from --seed-start",
    )
    parser.add_argument("--ante-cap", type=int, default=8)
    parser.add_argument(
        "--deck",
        default=DEFAULT_DECK,
        metavar="NAME",
        help=(
            "starting deck for a new run, passed through to jimbo-env "
            f"(default: {DEFAULT_DECK}); ignored with --fixture"
        ),
    )
    parser.add_argument(
        "--stake",
        default=DEFAULT_STAKE,
        metavar="NAME",
        help=(
            "stake for a new run, passed through to jimbo-env "
            f"(default: {DEFAULT_STAKE}); ignored with --fixture"
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--env-bin", type=Path, default=DEFAULT_ENV_BIN)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--risk-epsilon",
        type=float,
        default=0.05,
        help=(
            "value and q modes: how much p_win may be traded for higher "
            "expected ante (default: 0.05)"
        ),
    )
    parser.add_argument(
        "--q-head",
        choices=("win", "return", "survival"),
        default="win",
        help=(
            "q mode: score legal actions by q_win (legacy), by the scalar "
            "discounted q_return head, or by the weighted multi-horizon "
            "survival head (default: win)"
        ),
    )
    parser.add_argument(
        "--survival-policy-weights",
        default=None,
        help=(
            "eight comma-separated non-negative action-selection weights in "
            "ante order (A1..A8); used by q mode with --q-head survival. "
            "Omit to use the checkpoint's stored weights, or the default "
            "vector when the checkpoint has none. These are ranking weights, "
            "not training loss weights"
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="log per-decision probe/Q scores to stderr",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="run one episode from a RunFixture and ignore seeds",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="write the JSON report here"
    )
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop after the first failed episode",
    )
    return parser


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _format_number(value: float | None, *, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _print_summary(report: Mapping[str, Any], output: Path | None) -> None:
    summary = report["summary"]
    print(f"policy: {report['policy']}")
    if report.get("checkpoint"):
        print(f"checkpoint: {report['checkpoint']}")
    if report.get("risk_epsilon") is not None:
        print(f"risk epsilon: {report['risk_epsilon']}")
    if report.get("deck") and report.get("stake"):
        print(f"deck: {report['deck']}  stake: {report['stake']}")
    print(
        f"episodes: {summary['episodes']}  "
        f"wins: {summary['wins']}  "
        f"win_rate: {_format_number(summary['win_rate'])}"
    )
    ante = summary["final_ante"]
    print(
        "final ante: "
        f"mean={_format_number(ante['mean'])} "
        f"median={_format_number(ante['median'])} "
        f"p90={_format_number(ante['p90'])} "
        f"max={_format_number(ante['max'])}"
    )
    reach = "  ".join(
        f"P(ante>={threshold})="
        f"{_format_number(probability)}"
        for threshold, probability in summary["reach_probability"].items()
    )
    print(f"reach: {reach}")
    print(f"mean steps: {_format_number(summary['mean_steps'])}")
    failures = report.get("failures", [])
    if failures:
        print(f"failures: {len(failures)}")
    if output is not None:
        print(f"report: {output}")


def _run(args: argparse.Namespace) -> int:
    if args.ante_cap < 1:
        raise ClosedLoopError("--ante-cap must be at least 1")
    if (
        args.policy in ("value", "q")
        and (
            not math.isfinite(args.risk_epsilon)
            or args.risk_epsilon < 0.0
        )
    ):
        raise ClosedLoopError(
            "--risk-epsilon must be a non-negative finite number"
        )
    if args.policy in ("value", "q") and args.checkpoint is None:
        raise ClosedLoopError(
            f"--policy {args.policy} requires an explicit --checkpoint PATH"
        )
    if args.max_steps is not None and args.max_steps < 0:
        raise ClosedLoopError("--max-steps must be non-negative")
    try:
        survival_policy_weights = (
            parse_survival_weights(
                args.survival_policy_weights,
                name="--survival-policy-weights",
            )
            if args.survival_policy_weights is not None
            else DEFAULT_POLICY_WEIGHTS
        )
    except ValueError as error:
        raise ClosedLoopError(str(error)) from error
    if args.torch_threads is not None:
        if args.torch_threads < 1:
            raise ClosedLoopError("--torch-threads must be at least 1")
        torch.set_num_threads(args.torch_threads)

    env_bin = _resolve_input_path(args.env_bin)
    if not env_bin.is_file() or not os.access(env_bin, os.X_OK):
        raise ClosedLoopError(
            f"jimbo-env not found or not executable: {env_bin}\n"
            "build it from the repository root with: "
            "cargo build --release --bin jimbo-env"
        )

    config = _resolve_input_path(args.config)
    if not config.is_file():
        raise ClosedLoopError(f"config not found: {config}")

    fixture: Path | None = None
    if args.fixture is not None:
        fixture = _resolve_input_path(args.fixture)
        if not fixture.is_file():
            raise ClosedLoopError(f"fixture not found: {fixture}")
        seeds: list[int] = []
    else:
        seeds = _resolve_seeds(args)

    device: torch.device | None = None
    model: EntityTransformer | None = None
    vocab: EntityVocab | None = None
    checkpoint: Path | None = None
    if args.policy in ("value", "q"):
        assert args.checkpoint is not None  # checked above
        checkpoint = _resolve_input_path(args.checkpoint)
        if not checkpoint.is_file():
            raise ClosedLoopError(f"checkpoint not found: {checkpoint}")
        try:
            device = resolve_device(args.device)
        except Exception as error:  # noqa: BLE001 - re-raised with context
            raise ClosedLoopError(str(error)) from error

        if args.policy == "value":
            model = load_value_model(checkpoint, device)
        else:
            model = load_q_model(checkpoint, device)
            survival_mode = getattr(
                model.config, "q_survival_mode", "none"
            )
            if survival_mode == "survival_v1" and args.q_head != "survival":
                raise ClosedLoopError(
                    "survival_v1 checkpoints must use --q-head survival"
                )
            if survival_mode != "survival_v1" and args.q_head == "survival":
                raise ClosedLoopError(
                    "--q-head survival requires a survival_v1 checkpoint"
                )
            if (
                survival_mode == "survival_v1"
                and args.ante_cap != SURVIVAL_HORIZONS
            ):
                raise ClosedLoopError(
                    "survival_v1 checkpoints require --ante-cap "
                    f"{SURVIVAL_HORIZONS}"
                )
            if args.survival_policy_weights is None:
                extra = getattr(model, "checkpoint_extra", {})
                stored_weights = (
                    extra.get("survival_policy_weights")
                    if isinstance(extra, Mapping)
                    else None
                )
                if stored_weights is not None:
                    try:
                        survival_policy_weights = parse_survival_weights(
                            stored_weights,
                            name="checkpoint survival_policy_weights",
                        )
                    except ValueError as error:
                        raise ClosedLoopError(str(error)) from error
        vocab = model.entity_vocab
        print(
            f"loaded checkpoint: {checkpoint} (device={device})",
            file=sys.stderr,
        )

    runs: list[tuple[int | None, Path | None]]
    if fixture is not None:
        runs = [(None, fixture)]
    else:
        runs = [(seed, None) for seed in seeds]

    episodes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for seed, fixture_path in runs:
        select_action: Callable[..., int] | None = None
        if model is not None and device is not None:
            if args.policy == "value":
                select_action = _make_value_selector(
                    model,
                    device,
                    risk_epsilon=args.risk_epsilon,
                    verbose=args.verbose,
                    vocab=vocab,
                )
            elif args.policy == "q":
                select_action = _make_q_selector(
                    model,
                    device,
                    risk_epsilon=args.risk_epsilon,
                    q_head=args.q_head,
                    verbose=args.verbose,
                    vocab=vocab,
                    policy_weights=survival_policy_weights,
                )

        try:
            episode = run_episode(
                env_bin=env_bin,
                config=config,
                seed=seed,
                ante_cap=args.ante_cap,
                max_steps=args.max_steps,
                fixture=fixture_path,
                deck=args.deck,
                stake=args.stake,
                select_action=select_action,
                supports_probes=args.policy == "value",
            )
        except EpisodeFailure as error:
            failures.append(
                {
                    "seed": seed,
                    "error": str(error),
                    "stderr_tail": error.stderr_tail,
                }
            )
            label = (
                f"seed {seed}"
                if seed is not None
                else f"fixture {fixture_path}"
            )
            print(f"error ({label}): {error}", file=sys.stderr)
            if error.stderr_tail:
                print(error.stderr_tail, file=sys.stderr)
            if args.fail_fast:
                break
        else:
            episodes.append(episode)
            print(
                f"seed {episode['seed']}: "
                f"win={episode['win']} "
                f"final_ante={episode['final_ante']} "
                f"end_reason={episode['end_reason']} "
                f"steps={episode['steps']}",
                file=sys.stderr,
            )

    report = {
        "schema_version": 1,
        "policy": args.policy,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "env_bin": str(env_bin),
        "config": str(config),
        "ante_cap": args.ante_cap,
        # With --fixture the env uses the fixture's own setup, so the CLI
        # values are not part of the run; each episode still reports the
        # setup the env echoed in its start message.
        "deck": None if fixture is not None else args.deck,
        "stake": None if fixture is not None else args.stake,
        "risk_epsilon": (
            args.risk_epsilon if args.policy in ("value", "q") else None
        ),
        "q_head": args.q_head if args.policy == "q" else None,
        "survival_policy_weights": (
            list(survival_policy_weights) if args.policy == "q" else None
        ),
        "max_steps": args.max_steps,
        "fixture": str(fixture) if fixture is not None else None,
        "seeds": list(seeds),
        "device": str(device) if device is not None else None,
        "torch_threads": args.torch_threads,
        "episodes": episodes,
        "failures": failures,
        "summary": aggregate_episodes(episodes),
    }

    if args.output is not None:
        try:
            _write_report(args.output, report)
        except OSError as error:
            raise ClosedLoopError(
                f"write report {args.output}: {error}"
            ) from error

    _print_summary(report, args.output)
    return 1 if failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return _run(args)
    except ClosedLoopError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "REACH_THRESHOLDS",
    "ClosedLoopError",
    "EpisodeFailure",
    "QActionScore",
    "ValueCandidate",
    "aggregate_episodes",
    "build_arg_parser",
    "choose_action",
    "choose_q_action",
    "choose_value_action",
    "load_entity_model",
    "load_q_model",
    "load_value_model",
    "main",
    "percentile",
    "run_episode",
    "softmax_probabilities",
]
