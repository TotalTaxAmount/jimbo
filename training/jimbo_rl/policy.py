"""Action features and policy targets for the macro policy model.

This module is intentionally standard-library only. It turns one legal macro
action (or one blind intent pseudo-action) into a stable, finite feature vector
and turns either a search summary or a logged decision into a target
distribution.

Action features contain only action structure: the action kind, a small slot
index, a blind bucket, up to :data:`MAX_ACTION_TARGETS` target indices, and the
fixed :class:`BlindIntent` parameter block. Card identities and hidden
information are never read or encoded.

Search targets are built from ``record.search.stats``. Utilities combine the
search estimate of terminal depth with the game-win rate:

``utility = mean_final_ante + win_weight * game_win_rate``

Newer search summaries carry ``game_win_rate`` directly. Older summaries are
handled by deriving the game-win rate from ``final_antes`` and the configured
ante cap, with the cap taken from ``search.ante_cap`` or the observation's
``ante_end``.

Blind records without search stats use behavior-cloning targets instead: a
one-hot over a fixed candidate intent set when ``micro.intent`` is logged, or a
one-hot over the logged legal :class:`UseConsumable` actions. Other macro
records without search stats and with a valid ``chosen_action_index`` use a
one-hot over their logged legal actions, so heuristic and non-exploratory
exploration decisions act as a bootstrap prior. Exploratory records never get
a behavior target because their actions are random; search targets still apply
to them because search stats are counterfactual. Value-only records keep their
existing labels and simply have no policy target.

Q targets are separate from policy targets. :func:`build_q_target` reads the
same ``search.stats`` but keeps one target per evaluated action: the
game-relative win rate and a normalized distribution over terminal antes. Q
targets skip stale/unknown legal indices and apply no low-signal filter.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .schema import DEPTH_BINS, DEPTH_MIN_ANTE

# Version of the deterministic action feature layout. Bump this whenever
# ACTION_FEATURE_NAMES changes meaning or order.
ACTION_FEATURE_VERSION = 2

# Order is part of the feature schema. The first 15 entries mirror the kind
# names emitted by the Rust ``MacroAction`` serde representation. The final
# ``BlindIntent`` entry is a Python-only pseudo-action used for behavior
# cloning of Micro's serialized intent.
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
    "BlindIntent",
)

# Serialized ``BlindIntent`` variant names. The order is the fixed candidate
# order used by the intent one-hot block and by behavior-cloning targets.
INTENT_KINDS: tuple[str, ...] = ("Clear", "Farm", "Dig", "Setup")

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


def _intent_key(intent: Any) -> str:
    signature = _normalize_intent(intent)
    if signature is None:
        return f"invalid:{intent!r}"
    kind, params = signature
    if not params:
        return kind
    return f"{kind}({','.join(str(value) for value in params)})"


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
    transition record, a bare serialized macro action, or a bare serialized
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


# --- soft policy targets ----------------------------------------------------


@dataclass(frozen=True)
class PolicyTarget:
    """Action target for one state with logged legal actions."""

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


def _resolve_stage(record: Any) -> tuple[str, Any]:
    observation = _record_get(record, "observation")
    stage = _record_get(record, "stage")
    if not isinstance(stage, str):
        stage = _record_get(observation, "stage", "")
    if not isinstance(stage, str):
        stage = ""
    return stage, observation


def _build_search_target(
    record: Mapping[str, Any],
    *,
    temperature: float,
    win_weight: float,
    min_signal: float,
    min_trials: int,
) -> PolicyTarget | None:
    """Existing soft target derived from ``record.search.stats``."""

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


# Fixed intent candidates used by behavior cloning. Dig bounds are narrowed to
# the observation's remaining hands and discards below.
INTENT_FARM_RISK_FLOOR = 0.8
INTENT_DIG_RISK_FLOOR = 0.8


def _blind_intent_candidates(observation: Any) -> list[Any]:
    """Return the fixed, feasible candidate intents for one blind decision."""

    candidates: list[Any] = [
        "Clear",
        {"Farm": {"risk_floor": INTENT_FARM_RISK_FLOOR}},
    ]

    discards_left = _as_int(_record_get(observation, "discards_left"))
    hands_left = _as_int(_record_get(observation, "hands_left"))

    can_dig = (discards_left is None or discards_left > 0) and (
        hands_left is None or hands_left > 0
    )
    if can_dig:
        max_discards = 2 if discards_left is None else min(2, discards_left)
        max_hands = 2 if hands_left is None else min(2, hands_left)
        candidates.append(
            {
                "Dig": {
                    "risk_floor": INTENT_DIG_RISK_FLOOR,
                    "max_discards": max_discards,
                    "max_hands": max_hands,
                }
            }
        )

    if hands_left is None or hands_left > 0:
        candidates.append({"Setup": {"play_count": 1, "discard_count": 0}})
    if discards_left is None or discards_left > 0:
        candidates.append({"Setup": {"play_count": 0, "discard_count": 1}})

    return candidates


def _build_intent_target(
    intent: Any,
    *,
    stage: str,
    observation: Any,
) -> PolicyTarget:
    """One-hot behavior target over fixed intent candidates plus the logged one."""

    candidates = _blind_intent_candidates(observation)
    signatures = [_normalize_intent(candidate) for candidate in candidates]
    chosen_signature = _normalize_intent(intent)
    if chosen_signature is None or chosen_signature not in signatures:
        candidates.append(intent)
        chosen_index = len(candidates) - 1
    else:
        chosen_index = signatures.index(chosen_signature)

    action_features = tuple(
        encode_action(candidate, stage=stage, observation=observation)
        for candidate in candidates
    )
    target_probs = tuple(
        1.0 if position == chosen_index else 0.0
        for position in range(len(candidates))
    )

    return PolicyTarget(
        action_features=action_features,
        action_mask=tuple(True for _ in candidates),
        target_probs=target_probs,
        utilities=target_probs,
        legal_indices=tuple(range(len(candidates))),
        keys=tuple(_intent_key(candidate) for candidate in candidates),
        chosen_index=chosen_index,
        best_index=chosen_index,
        stage=stage,
    )


def _legal_action_key(entry: Any, position: int) -> str:
    if isinstance(entry, Mapping):
        key = entry.get("key")
        if isinstance(key, str) and key:
            return key
    return f"legal:{position}"


def _build_legal_action_target(
    legal_actions: Sequence[Any],
    chosen_index: int,
    *,
    stage: str,
    observation: Any,
) -> PolicyTarget:
    """One-hot behavior target over the logged legal actions."""

    action_features = tuple(
        encode_action(action, stage=stage, observation=observation)
        for action in legal_actions
    )
    target_probs = tuple(
        1.0 if position == chosen_index else 0.0
        for position in range(len(legal_actions))
    )

    return PolicyTarget(
        action_features=action_features,
        action_mask=tuple(True for _ in legal_actions),
        target_probs=target_probs,
        utilities=target_probs,
        legal_indices=tuple(range(len(legal_actions))),
        keys=tuple(
            _legal_action_key(entry, position)
            for position, entry in enumerate(legal_actions)
        ),
        chosen_index=chosen_index,
        best_index=chosen_index,
        stage=stage,
    )


def build_behavior_target(record: Mapping[str, Any]) -> PolicyTarget | None:
    """Build a one-hot behavior-cloning target for a logged decision.

    Search records are handled by :func:`build_policy_target`; this helper
    returns ``None`` when ``record.search.stats`` exists. Exploratory records
    return ``None`` too, because their actions are random and should not be
    cloned. Blind Micro steps with ``micro.intent`` use the fixed intent
    candidate set. Any other record with a valid ``chosen_action_index`` and
    non-empty ``legal_actions`` uses a one-hot over those actions. Other
    records return ``None``.
    """

    search = _record_get(record, "search")
    stats = search.get("stats") if isinstance(search, Mapping) else None
    if isinstance(stats, Sequence) and not isinstance(stats, (str, bytes, bytearray)):
        return None

    if _record_get(record, "exploratory", False):
        return None

    stage, observation = _resolve_stage(record)

    if stage == "blind":
        micro = _record_get(record, "micro")
        intent = micro.get("intent") if isinstance(micro, Mapping) else None
        if intent is not None:
            return _build_intent_target(intent, stage=stage, observation=observation)

    chosen_index = _as_int(_record_get(record, "chosen_action_index"))
    legal_actions = _record_get(record, "legal_actions")
    if (
        chosen_index is not None
        and isinstance(legal_actions, Sequence)
        and not isinstance(legal_actions, (str, bytes, bytearray))
        and len(legal_actions) > 0
        and 0 <= chosen_index < len(legal_actions)
    ):
        return _build_legal_action_target(
            legal_actions,
            chosen_index,
            stage=stage,
            observation=observation,
        )

    return None


def build_policy_target(
    record: Mapping[str, Any],
    *,
    temperature: float = 0.7,
    win_weight: float = 2.0,
    min_signal: float = 1.0,
    min_trials: int = 2,
) -> PolicyTarget | None:
    """Build a policy target for search or behavior-cloning records.

    When ``record.search.stats`` exists, this is the existing soft search
    target and ``min_signal``/``min_trials`` apply; search takes precedence
    over behavior cloning and remains available on exploratory records because
    search stats are counterfactual. Otherwise non-exploratory records with a
    logged ``chosen_action_index`` use a one-hot behavior target, including
    ordinary macro stages and blind consumable decisions. Blind records may
    instead use a fixed intent candidate set when ``micro.intent`` is logged;
    behavior thresholds do not apply to any behavior target.
    """

    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a positive finite number")
    if not math.isfinite(win_weight):
        raise ValueError("win_weight must be finite")

    search = _record_get(record, "search")
    stats = search.get("stats") if isinstance(search, Mapping) else None
    if isinstance(stats, Sequence) and not isinstance(stats, (str, bytes, bytearray)):
        return _build_search_target(
            record,
            temperature=temperature,
            win_weight=win_weight,
            min_signal=min_signal,
            min_trials=min_trials,
        )

    return build_behavior_target(record)


# --- counterfactual Q targets -------------------------------------------------


@dataclass(frozen=True)
class QTarget:
    """Per-action counterfactual targets from evaluated search stats.

    ``q_win`` is the game-relative win rate of taking each action, and
    ``q_depth`` is the normalized distribution over terminal antes 1..38 for
    that action. Only actions that search actually evaluated are present; the
    mask is therefore all ``True`` and exists so callers can treat Q targets
    exactly like the policy action axis.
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

    Unlike the policy builder, Q targets never recover a stale ``legal_index``
    by searching for the key elsewhere: search stats are counterfactual and a
    mismatched index means the stat no longer describes the current legal
    action list.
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
    Unlike policy targets, Q targets apply no low-signal filter and are built
    for exploratory records too, because search stats are counterfactual.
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
    "ACTION_KINDS",
    "BLIND_VALUES",
    "INTENT_FEATURE_NAMES",
    "INTENT_KINDS",
    "MAX_ACTION_TARGETS",
    "PolicyTarget",
    "QTarget",
    "build_behavior_target",
    "build_policy_target",
    "build_q_target",
    "encode_action",
]
