"""Macro hint presets passed to Micro as ``BlindIntent`` JSON.

The list is the fixed action vocabulary for the state-level ``q_hint_win``
head. Keep the order stable: checkpoint weights are indexed by this list.
"""

from __future__ import annotations

from typing import Any, Mapping

# JSON names must match the serde representation of ``jimbo_types::BlindIntent``.
HINT_PRESETS: tuple[dict[str, Any], ...] = (
    {"Clear": None},
    {"Conserve": {"risk_floor": 0.5}},
    {"Farm": {"risk_floor": 0.5}},
    {"Dig": {"risk_floor": 0.5, "max_discards": 5, "max_hands": 2}},
    {"Setup": {"play_count": 1, "discard_count": 0}},
    {"Setup": {"play_count": 0, "discard_count": 1}},
    {"Bias": {"bias": "Face", "risk_floor": 0.5}},
    {"Bias": {"bias": "MajoritySuit", "risk_floor": 0.5}},
    {"Bias": {"bias": "ConnectedRanks", "risk_floor": 0.5}},
    {"Bias": {"bias": "Pairs", "risk_floor": 0.5}},
    {"Bias": {"bias": "Enhanced", "risk_floor": 0.5}},
    {"Bias": {"bias": "HighRank", "risk_floor": 0.5}},
)

HINT_NAMES: tuple[str, ...] = (
    "clear",
    "conserve_discards",
    "farm",
    "dig",
    "setup_play1",
    "setup_discard1",
    "bias_face",
    "bias_majority_suit",
    "bias_connected_ranks",
    "bias_pairs",
    "bias_enhanced",
    "bias_high_rank",
)

HINT_COUNT = len(HINT_PRESETS)
if HINT_COUNT != len(HINT_NAMES):
    raise RuntimeError("hint preset/name count mismatch")


def hint_payload(index: int) -> dict[str, Any] | str | None:
    """Return the JSON value for one hint index."""

    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError(f"hint index must be an integer, got {index!r}")
    if not 0 <= index < HINT_COUNT:
        raise ValueError(f"hint index {index} out of range [0, {HINT_COUNT})")
    name = HINT_NAMES[index]
    if name == "clear":
        return "Clear"
    preset = HINT_PRESETS[index]
    return {key: value for key, value in preset.items() if key != "Clear"}


def normalize_hint(
    value: Mapping[str, Any] | str | None,
) -> Mapping[str, Any] | str | None:
    """Copy a hint value for the JSON protocol."""

    if value is None or isinstance(value, str):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("hint must be an object, string, or None")
    return dict(value)
