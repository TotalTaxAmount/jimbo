"""Action features and soft policy targets for the macro policy model.

This module is intentionally standard-library only. It turns one legal macro
action into a stable, finite feature vector and turns a search summary into a
soft target distribution over the evaluated actions.

Action features contain only action structure: the action kind, a small slot
index, a blind bucket, and up to :data:`MAX_ACTION_TARGETS` target indices.
Card identities and hidden information are never read or encoded.

Policy targets are built only from ``record.search.stats``. Value-only records
keep their existing labels and simply have no policy target. Utilities combine
the search estimate of terminal depth with the game-win rate:

``utility = mean_final_ante + win_weight * game_win_rate``

Newer search summaries carry ``game_win_rate`` directly. Older summaries are
handled by deriving the game-win rate from ``final_antes`` and the configured
ante cap, with the cap taken from ``search.ante_cap`` or the observation's
``ante_end``.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# Version of the deterministic action feature layout. Bump this whenever
# ACTION_FEATURE_NAMES changes meaning or order.
ACTION_FEATURE_VERSION = 1

# Order is part of the feature schema. It mirrors the kind names emitted by the
# Rust ``MacroAction`` serde representation.
ACTION_KINDS: tuple[str, ...] = (
    "SelectBlind",
    "SkipBlind",
    "BuyJoker",
    "BuyConsumable",
    "BuyVoucher",
    "BuyPlayingCard",
    "BuyPack",
    "SellJoker",
    "SellConsumable",
    "UseConsumable",
    "Reroll",
    "LeaveShop",
    "PickPackCard",
    "SkipPack",
    "CashOut",
)

UNIT_ACTION_KINDS = frozenset({"CashOut", "Reroll", "LeaveShop", "SkipPack"})
BLIND_ACTION_KINDS = frozenset({"SelectBlind", "SkipBlind"})
SLOT_ACTION_KINDS = frozenset(
    {
        "BuyJoker",
        "BuyConsumable",
        "BuyVoucher",
        "BuyPlayingCard",
        "BuyPack",
        "SellJoker",
        "SellConsumable",
    }
)
TARGET_ACTION_KINDS = frozenset({"UseConsumable", "PickPackCard"})

BLIND_VALUES: tuple[str, ...] = ("small", "big", "boss", "none")

ACTION_KIND_INDEX = {kind: index for index, kind in enumerate(ACTION_KINDS)}

MAX_ACTION_TARGETS = 8

# Every emitted value is clamped into this range. Action structure never needs
# values outside it; the clamp also keeps malformed input finite.
ACTION_CLAMP = 10.0


def _build_feature_names() -> tuple[str, ...]:
    names: list[str] = [f"action_kind/{kind}" for kind in ACTION_KINDS]
    names.append("slot/has_slot")
    names.append("slot/slot_norm")
    names.append("blind/has_blind")
    names.extend(f"blind/{blind}" for blind in BLIND_VALUES)
    names.append("targets/target_count")
    for slot in range(MAX_ACTION_TARGETS):
        names.append(f"target_{slot}/present")
        names.append(f"target_{slot}/index")
    return tuple(names)


ACTION_FEATURE_NAMES: tuple[str, ...] = _build_feature_names()
ACTION_FEATURE_DIM = len(ACTION_FEATURE_NAMES)


# --- mapping helpers --------------------------------------------------------


def _record_get(record: Any, key: str, default: Any = None) -> Any:
    """Read from a mapping record or a schema dataclass."""

    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _clamp(value: float) -> float:
    return max(-ACTION_CLAMP, min(ACTION_CLAMP, value))


def _slot_norm(index: int) -> float:
    return min(max(index, 0), MAX_ACTION_TARGETS) / MAX_ACTION_TARGETS


def _target_norm(index: int) -> float:
    # Target indices are card/consumable indices, not slot positions, so they
    # keep their raw scale and are only clamped by the global value bound.
    return max(index, 0) / MAX_ACTION_TARGETS


def _normalize_blind(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("small", "big", "boss"):
            return text
    return "none"


def _action_from_record(record: Any) -> Any:
    """Extract the serialized action, accepting either a record or an action."""

    if isinstance(record, str):
        return record
    if isinstance(record, Mapping):
        if "action" in record:
            return record.get("action")
        # Also accept a bare serialized action such as ``{"BuyJoker": 0}``.
        if len(record) == 1:
            only_key = next(iter(record))
            if only_key in ACTION_KIND_INDEX:
                return record
        return None
    return getattr(record, "action", None)


def _parse_action(action: Any) -> tuple[str | None, str, Any]:
    """Return ``(kind, payload_kind, payload)`` without raising on bad shapes."""

    if isinstance(action, str):
        return action, "unit", None
    if isinstance(action, Mapping) and len(action) == 1:
        kind, payload = next(iter(action.items()))
        if not isinstance(kind, str):
            return None, "unknown", payload
        if kind in BLIND_ACTION_KINDS:
            return kind, "blind", payload
        if kind in TARGET_ACTION_KINDS:
            return kind, "targets", payload
        if kind in SLOT_ACTION_KINDS:
            return kind, "slot", payload
        if kind in UNIT_ACTION_KINDS:
            return kind, "unit", None
        return kind, "unknown", payload
    return None, "unknown", None


def encode_action(
    record: Mapping[str, Any],
    *,
    stage: str | None = None,
    observation: Mapping[str, Any] | None = None,
) -> tuple[float, ...]:
    """Encode one action into a fixed-size finite feature vector.

    ``record`` may be a legal-action entry with an ``action`` field, a raw
    transition record, or a bare serialized action. Unknown or malformed
    shapes produce an all-zero vector instead of raising.
    """

    del stage, observation  # Reserved for future phase gating; unused today.

    values = [0.0] * ACTION_FEATURE_DIM
    kind, payload_kind, payload = _parse_action(_action_from_record(record))

    kind_index = ACTION_KIND_INDEX.get(kind) if kind is not None else None
    if kind_index is None:
        return tuple(values)
    values[kind_index] = 1.0

    has_slot_index = len(ACTION_KINDS)
    slot_norm_index = has_slot_index + 1
    has_blind_index = slot_norm_index + 1
    blind_offset = has_blind_index + 1
    target_count_index = blind_offset + len(BLIND_VALUES)
    target_offset = target_count_index + 1

    if payload_kind == "blind":
        values[has_blind_index] = 1.0
        blind = _normalize_blind(payload)
        values[blind_offset + BLIND_VALUES.index(blind)] = 1.0
    elif payload_kind == "slot":
        slot = _as_int(payload)
        if slot is not None:
            values[has_slot_index] = 1.0
            values[slot_norm_index] = _slot_norm(slot)
    elif payload_kind == "targets":
        body = payload if isinstance(payload, Mapping) else {}
        slot = _as_int(body.get("index"))
        if slot is not None:
            values[has_slot_index] = 1.0
            values[slot_norm_index] = _slot_norm(slot)

        raw_targets = body.get("targets")
        targets: list[int] = []
        if isinstance(raw_targets, Sequence) and not isinstance(
            raw_targets, (str, bytes, bytearray)
        ):
            for raw_target in raw_targets:
                target = _as_int(raw_target)
                if target is not None:
                    targets.append(target)
        # The encoder logs targets in sorted order; sorting here keeps the
        # feature stable even if a producer emits them unordered.
        targets.sort()
        values[target_count_index] = _clamp(len(targets) / MAX_ACTION_TARGETS)
        for slot_index, target in enumerate(targets[:MAX_ACTION_TARGETS]):
            present_index = target_offset + slot_index * 2
            values[present_index] = 1.0
            values[present_index + 1] = _target_norm(target)

    return tuple(_clamp(value) for value in values)


# --- soft policy targets ----------------------------------------------------


@dataclass(frozen=True)
class PolicyTarget:
    """Soft action target for one state with evaluated search actions."""

    action_features: tuple[tuple[float, ...], ...]
    action_mask: tuple[bool, ...]
    target_probs: tuple[float, ...]
    utilities: tuple[float, ...]
    legal_indices: tuple[int, ...]
    keys: tuple[str, ...]
    chosen_index: int | None
    best_index: int | None
    stage: str


def _resolve_action(
    legal_actions: Sequence[Any], stat: Mapping[str, Any]
) -> tuple[int, Mapping[str, Any], str] | None:
    """Map a stat onto its legal action, recovering from a stale index."""

    key = stat.get("key")
    if not isinstance(key, str) or not key:
        return None

    legal_index = _as_int(stat.get("legal_index"))
    if legal_index is not None and 0 <= legal_index < len(legal_actions):
        candidate = legal_actions[legal_index]
        if isinstance(candidate, Mapping) and candidate.get("key") == key:
            return legal_index, candidate, key

    for position, candidate in enumerate(legal_actions):
        if isinstance(candidate, Mapping) and candidate.get("key") == key:
            return position, candidate, key
    return None


def _mean_final_ante(stat: Mapping[str, Any]) -> float:
    explicit = _as_float(stat.get("mean_final_ante"))
    if explicit is not None:
        return explicit

    final_antes = stat.get("final_antes")
    if isinstance(final_antes, Sequence) and not isinstance(
        final_antes, (str, bytes, bytearray)
    ):
        values = [value for value in (_as_float(ante) for ante in final_antes) if value is not None]
        if values:
            return sum(values) / len(values)
    return 0.0


def _game_win_rate(
    stat: Mapping[str, Any],
    search: Mapping[str, Any],
    observation: Any,
) -> float:
    explicit = _as_float(stat.get("game_win_rate"))
    if explicit is not None:
        return min(1.0, max(0.0, explicit))

    cap = _as_int(search.get("ante_cap"))
    if cap is None:
        cap = _as_int(_record_get(observation, "ante_end"))

    if cap is None or cap < 8:
        return 0.0

    final_antes = stat.get("final_antes")
    antes: list[int] = []
    if isinstance(final_antes, Sequence) and not isinstance(
        final_antes, (str, bytes, bytearray)
    ):
        antes = [
            ante for ante in (_as_int(value) for value in final_antes) if ante is not None
        ]

    if cap == 8:
        # At cap 8 an ante-8 finish is ambiguous: it can be a Boss win or a
        # Boss loss. The cap-relative ``wins``/``win_rate`` fields resolve it.
        if antes:
            wins = _as_int(stat.get("wins"))
            if wins is not None:
                return min(1.0, max(0.0, wins / len(antes)))
        rate = _as_float(stat.get("win_rate"))
        if rate is not None:
            return min(1.0, max(0.0, rate))
        if not antes:
            return 0.0
        return sum(1 for ante in antes if ante == 8) / len(antes)

    # Above cap 8 a final ante of exactly 8 is a loss at ante 8, so only
    # deeper finishes are game wins.
    if not antes:
        return 0.0
    return sum(1 for ante in antes if ante > 8) / len(antes)


def build_policy_target(
    record: Mapping[str, Any],
    *,
    temperature: float = 0.7,
    win_weight: float = 2.0,
    min_signal: float = 1.0,
    min_trials: int = 2,
) -> PolicyTarget | None:
    """Build a soft action target from a record's search summary.

    Returns ``None`` when the record has no evaluated search stats, when fewer
    than two actions survive filtering, or when the utility spread is below
    ``min_signal``.
    """

    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a positive finite number")
    if not math.isfinite(win_weight):
        raise ValueError("win_weight must be finite")

    search = _record_get(record, "search")
    if not isinstance(search, Mapping):
        return None

    stats = search.get("stats")
    if not isinstance(stats, Sequence) or isinstance(stats, (str, bytes, bytearray)):
        return None

    legal_actions = _record_get(record, "legal_actions")
    if not isinstance(legal_actions, Sequence) or isinstance(
        legal_actions, (str, bytes, bytearray)
    ):
        return None

    observation = _record_get(record, "observation")
    stage = _record_get(record, "stage")
    if not isinstance(stage, str):
        stage = _record_get(observation, "stage", "")
    if not isinstance(stage, str):
        stage = ""

    action_features: list[tuple[float, ...]] = []
    utilities: list[float] = []
    legal_indices: list[int] = []
    keys: list[str] = []
    seen_indices: set[int] = set()

    for raw_stat in stats:
        if not isinstance(raw_stat, Mapping):
            continue

        trials = _as_int(raw_stat.get("trials"))
        if trials is None or trials < min_trials:
            continue

        resolved = _resolve_action(legal_actions, raw_stat)
        if resolved is None:
            continue
        legal_index, action, key = resolved
        if legal_index in seen_indices:
            continue

        utility = _mean_final_ante(raw_stat) + win_weight * _game_win_rate(
            raw_stat, search, observation
        )
        if not math.isfinite(utility):
            continue

        seen_indices.add(legal_index)
        action_features.append(
            encode_action(action, stage=stage, observation=observation)
        )
        utilities.append(utility)
        legal_indices.append(legal_index)
        keys.append(key)

    if len(utilities) < 2:
        return None

    if max(utilities) - statistics.median(utilities) < min_signal:
        return None

    scaled = [utility / temperature for utility in utilities]
    peak = max(scaled)
    exponentials = [math.exp(value - peak) for value in scaled]
    total = sum(exponentials)
    probabilities = [value / total for value in exponentials]

    chosen_key = search.get("chosen_key")
    chosen_index: int | None = None
    if isinstance(chosen_key, str):
        for position, key in enumerate(keys):
            if key == chosen_key:
                chosen_index = position
                break

    best_index = max(range(len(utilities)), key=lambda position: utilities[position])

    return PolicyTarget(
        action_features=tuple(action_features),
        action_mask=tuple(True for _ in utilities),
        target_probs=tuple(probabilities),
        utilities=tuple(utilities),
        legal_indices=tuple(legal_indices),
        keys=tuple(keys),
        chosen_index=chosen_index,
        best_index=best_index,
        stage=stage,
    )


__all__ = [
    "ACTION_FEATURE_DIM",
    "ACTION_FEATURE_NAMES",
    "ACTION_FEATURE_VERSION",
    "ACTION_KINDS",
    "BLIND_VALUES",
    "MAX_ACTION_TARGETS",
    "PolicyTarget",
    "build_policy_target",
    "encode_action",
]
