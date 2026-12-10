"""Action features and counterfactual Q targets for the entity transformer.

This module is intentionally standard-library only. It turns one legal macro
action (including the blind-stage sale/continue controls, or one blind intent
pseudo-action) into a stable, finite feature vector and turns search stats into
per-action Q targets.

Action features contain only action structure: the action kind, a small slot
index, a blind bucket, up to :data:`MAX_ACTION_TARGETS` target indices, and the
fixed :class:`BlindIntent` parameter block. Card identities and hidden
information are never read or encoded.

:func:`build_q_target` reads ``record.search.stats`` and keeps one target per
evaluated action: the game-relative win rate and a normalized distribution over
terminal antes. Newer search summaries carry ``game_win_rate`` directly; older
summaries derive it from ``final_antes`` and the configured ante cap. Q targets
skip stale/unknown legal indices and apply no low-signal filter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .schema import DEPTH_BINS, DEPTH_MIN_ANTE

# Version of the deterministic action feature layout. Bump this whenever
# ACTION_FEATURE_NAMES changes meaning or order.
ACTION_FEATURE_VERSION = 4

# Legacy v3 layout metadata. The v4 layout appends ``BuyAndUseConsumable`` at
# one-hot index 17, so every old column from 17 onward shifts right by one.
ACTION_FEATURE_V3_VERSION = 3
ACTION_FEATURE_V3_DIM = 51
ACTION_FEATURE_V3_TO_V4_INSERT_INDEX = 17

# Order is part of the feature schema. All entries except the Python-only
# ``BlindIntent`` pseudo-action mirror the kind names emitted by the Rust
# ``MacroAction`` serde representation. ``BlindIntent`` is used for behavior
# cloning of Micro's serialized intent; ``BuyAndUseConsumable`` was appended
# after it to preserve every old one-hot index.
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
    "ContinueBlind",
    "BlindIntent",
    "BuyAndUseConsumable",
)

# Serialized ``BlindIntent`` variant names. The order is the fixed order of
# the intent one-hot block.
INTENT_KINDS: tuple[str, ...] = ("Clear", "Farm", "Dig", "Setup")

UNIT_ACTION_KINDS = frozenset(
    {"CashOut", "Reroll", "LeaveShop", "SkipPack", "ContinueBlind"}
)
BLIND_ACTION_KINDS = frozenset({"SelectBlind", "SkipBlind"})
SLOT_ACTION_KINDS = frozenset(
    {
        "BuyJoker",
        "BuyConsumable",
        "BuyAndUseConsumable",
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
INTENT_KIND_INDEX = {kind: index for index, kind in enumerate(INTENT_KINDS)}

MAX_ACTION_TARGETS = 8

# Intent counts use a fixed divisor; the global clamp keeps malformed or huge
# counts finite.
INTENT_COUNT_SCALE = 8.0

# Every emitted value is clamped into this range. Action structure never needs
# values outside it; the clamp also keeps malformed input finite.
ACTION_CLAMP = 10.0


def _build_intent_feature_names() -> tuple[str, ...]:
    names: list[str] = ["intent/has_intent"]
    names.extend(f"intent/kind/{kind}" for kind in INTENT_KINDS)
    names.append("intent/play_count_norm")
    names.append("intent/discard_count_norm")
    names.append("intent/risk_floor")
    names.append("intent/max_discards_norm")
    names.append("intent/max_hands_norm")
    return tuple(names)


INTENT_FEATURE_NAMES: tuple[str, ...] = _build_intent_feature_names()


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
    names.extend(INTENT_FEATURE_NAMES)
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
        # Also accept a bare serialized action such as ``{"BuyJoker": 0}`` or a
        # bare intent such as ``{"Farm": {"risk_floor": 0.8}}``.
        if len(record) == 1:
            only_key = next(iter(record))
            if only_key in ACTION_KIND_INDEX or only_key in INTENT_KIND_INDEX:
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


def _is_intent(value: Any) -> bool:
    """Whether ``value`` names a known serialized ``BlindIntent`` variant."""

    if isinstance(value, str):
        return value in INTENT_KIND_INDEX
    if isinstance(value, Mapping) and len(value) == 1:
        kind = next(iter(value))
        return isinstance(kind, str) and kind in INTENT_KIND_INDEX
    return False


def _normalize_intent(intent: Any) -> tuple[str, tuple[Any, ...]] | None:
    """Return a canonical ``(kind, params)`` signature for a valid intent.

    Malformed variants return ``None`` while still being recognized as intents
    by :func:`_is_intent`, so the encoder can set the ``BlindIntent`` kind and
    leave the parameter block zeroed.
    """

    if isinstance(intent, str):
        return ("Clear", ()) if intent == "Clear" else None
    if not isinstance(intent, Mapping) or len(intent) != 1:
        return None

    kind, payload = next(iter(intent.items()))
    if not isinstance(kind, str) or kind not in INTENT_KIND_INDEX:
        return None
    if kind == "Clear":
        return ("Clear", ()) if payload is None or payload == {} else None
    if not isinstance(payload, Mapping):
        return None

    if kind == "Farm":
        risk_floor = _as_float(payload.get("risk_floor"))
        if risk_floor is None:
            return None
        return ("Farm", (risk_floor,))

    if kind == "Dig":
        risk_floor = _as_float(payload.get("risk_floor"))
        max_discards = _as_int(payload.get("max_discards"))
        max_hands = _as_int(payload.get("max_hands"))
        if (
            risk_floor is None
            or max_discards is None
            or max_hands is None
            or max_discards < 0
            or max_hands < 0
        ):
            return None
        return ("Dig", (risk_floor, max_discards, max_hands))

    # Setup.
    play_count = _as_int(payload.get("play_count"))
    discard_count = _as_int(payload.get("discard_count"))
    if play_count is None or discard_count is None:
        return None
    if play_count < 0 or discard_count < 0:
        return None
    return ("Setup", (play_count, discard_count))


def _encode_intent_block(intent: Any) -> list[float]:
    """Encode the fixed 10-float intent block appended to action features."""

    block = [0.0] * len(INTENT_FEATURE_NAMES)
    signature = _normalize_intent(intent)
    if signature is None:
        return block

    kind, params = signature
    has_intent_index = 0
    kind_offset = has_intent_index + 1
    play_count_index = kind_offset + len(INTENT_KINDS)
    discard_count_index = play_count_index + 1
    risk_floor_index = discard_count_index + 1
    max_discards_index = risk_floor_index + 1
    max_hands_index = max_discards_index + 1

    block[has_intent_index] = 1.0
    block[kind_offset + INTENT_KIND_INDEX[kind]] = 1.0

    if kind == "Farm":
        block[risk_floor_index] = max(0.0, min(1.0, float(params[0])))
    elif kind == "Dig":
        block[risk_floor_index] = max(0.0, min(1.0, float(params[0])))
        block[max_discards_index] = _clamp(params[1] / INTENT_COUNT_SCALE)
        block[max_hands_index] = _clamp(params[2] / INTENT_COUNT_SCALE)
    elif kind == "Setup":
        block[play_count_index] = _clamp(params[0] / INTENT_COUNT_SCALE)
        block[discard_count_index] = _clamp(params[1] / INTENT_COUNT_SCALE)
    return block


def encode_action(
    record: Mapping[str, Any],
    *,
    stage: str | None = None,
    observation: Mapping[str, Any] | None = None,
) -> tuple[float, ...]:
    """Encode one action or blind intent into a fixed-size finite vector.

    ``record`` may be a legal-action entry with an ``action`` field, a raw
    transition record, a bare serialized macro action (including blind-stage
    ``SellJoker``/``SellConsumable``/``ContinueBlind``), or a bare serialized
    ``BlindIntent`` (``"Clear"`` or ``{"Farm": ...}``). Malformed intents still
    set the ``BlindIntent`` kind but leave the intent parameter block zeroed.
    Unknown or malformed non-intent shapes produce an all-zero vector.
    """

    del stage, observation  # Reserved for future phase gating; unused today.

    values = [0.0] * ACTION_FEATURE_DIM
    raw_action = _action_from_record(record)

    if _is_intent(raw_action):
        kind = "BlindIntent"
        payload_kind = "intent"
        payload = raw_action
    else:
        kind, payload_kind, payload = _parse_action(raw_action)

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
    intent_offset = target_offset + MAX_ACTION_TARGETS * 2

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
    elif payload_kind == "intent":
        values[intent_offset : intent_offset + len(INTENT_FEATURE_NAMES)] = (
            _encode_intent_block(payload)
        )

    return tuple(_clamp(value) for value in values)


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
            ante
            for ante in (_as_int(value) for value in final_antes)
            if ante is not None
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


def _resolve_stage(record: Any) -> tuple[str, Any]:
    observation = _record_get(record, "observation")
    stage = _record_get(record, "stage")
    if not isinstance(stage, str):
        stage = _record_get(observation, "stage", "")
    if not isinstance(stage, str):
        stage = ""
    return stage, observation


# --- counterfactual Q targets -------------------------------------------------


@dataclass(frozen=True)
class QTarget:
    """Per-action counterfactual targets from evaluated search stats.

    ``q_win`` is the game-relative win rate of taking each action, and
    ``q_depth`` is the normalized distribution over terminal antes 1..38 for
    that action. Only actions that search actually evaluated are present; the
    mask is therefore all ``True`` and exists so callers can mask Q rows.
    """

    action_features: tuple[tuple[float, ...], ...]
    action_mask: tuple[bool, ...]
    q_win: tuple[float, ...]
    q_depth: tuple[tuple[float, ...], ...]
    legal_indices: tuple[int, ...]
    keys: tuple[str, ...]
    stage: str


def _q_depth_histogram(stat: Mapping[str, Any]) -> tuple[float, ...] | None:
    """Return a normalized 38-bin terminal-ante histogram, or ``None``.

    Antes outside ``[DEPTH_MIN_ANTE, DEPTH_MAX_ANTE]`` are clamped into the
    first/last bin. Non-numeric entries are ignored; a stat with no usable
    ``final_antes`` returns ``None`` and is dropped from the Q target.
    """

    final_antes = stat.get("final_antes")
    if not isinstance(final_antes, Sequence) or isinstance(
        final_antes, (str, bytes, bytearray)
    ):
        return None

    counts = [0.0] * DEPTH_BINS
    total = 0
    for raw_ante in final_antes:
        ante = _as_int(raw_ante)
        if ante is None:
            continue
        index = min(DEPTH_BINS - 1, max(0, ante - DEPTH_MIN_ANTE))
        counts[index] += 1.0
        total += 1

    if total == 0:
        return None
    return tuple(count / total for count in counts)


def _resolve_q_action(
    legal_actions: Sequence[Any], stat: Mapping[str, Any]
) -> tuple[int, Mapping[str, Any], str] | None:
    """Map a stat onto its exact legal action, skipping stale/unknown rows.

    Q targets never recover a stale ``legal_index`` by searching for the key
    elsewhere: search stats are counterfactual and a mismatched index means the
    stat no longer describes the current legal action list.
    """

    key = stat.get("key")
    if not isinstance(key, str) or not key:
        return None

    legal_index = _as_int(stat.get("legal_index"))
    if legal_index is None or not 0 <= legal_index < len(legal_actions):
        return None

    candidate = legal_actions[legal_index]
    if not isinstance(candidate, Mapping) or candidate.get("key") != key:
        return None
    return legal_index, candidate, key


def build_q_target(
    record: Mapping[str, Any],
    *,
    min_trials: int = 2,
) -> QTarget | None:
    """Build per-action Q targets from ``record.search.stats``.

    Returns ``None`` when the record has no search stats, fewer than two
    actions survive filtering, or the record has no usable legal actions.
    Q targets apply no low-signal filter and are built for exploratory records
    too, because search stats are counterfactual.
    """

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

    stage, observation = _resolve_stage(record)

    action_features: list[tuple[float, ...]] = []
    q_win: list[float] = []
    q_depth: list[tuple[float, ...]] = []
    legal_indices: list[int] = []
    keys: list[str] = []
    seen_indices: set[int] = set()

    for raw_stat in stats:
        if not isinstance(raw_stat, Mapping):
            continue

        trials = _as_int(raw_stat.get("trials"))
        if trials is None or trials < min_trials:
            continue

        resolved = _resolve_q_action(legal_actions, raw_stat)
        if resolved is None:
            continue
        legal_index, action, key = resolved
        if legal_index in seen_indices:
            continue

        depth = _q_depth_histogram(raw_stat)
        if depth is None:
            continue

        win_rate = _game_win_rate(raw_stat, search, observation)
        if not math.isfinite(win_rate):
            continue

        seen_indices.add(legal_index)
        action_features.append(
            encode_action(action, stage=stage, observation=observation)
        )
        q_win.append(win_rate)
        q_depth.append(depth)
        legal_indices.append(legal_index)
        keys.append(key)

    if len(q_win) < 2:
        return None

    return QTarget(
        action_features=tuple(action_features),
        action_mask=tuple(True for _ in q_win),
        q_win=tuple(q_win),
        q_depth=tuple(q_depth),
        legal_indices=tuple(legal_indices),
        keys=tuple(keys),
        stage=stage,
    )


__all__ = [
    "ACTION_FEATURE_DIM",
    "ACTION_FEATURE_NAMES",
    "ACTION_FEATURE_VERSION",
    "ACTION_FEATURE_V3_DIM",
    "ACTION_FEATURE_V3_TO_V4_INSERT_INDEX",
    "ACTION_FEATURE_V3_VERSION",
    "ACTION_KINDS",
    "BLIND_VALUES",
    "INTENT_FEATURE_NAMES",
    "INTENT_KINDS",
    "MAX_ACTION_TARGETS",
    "QTarget",
    "build_q_target",
    "encode_action",
]
