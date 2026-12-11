"""Public ante-progression contract for multi-horizon survival targets.

This module is standard-library only. It defines the fixed horizon order
(``clear_ante_1`` .. ``clear_ante_8``), the public cleared-through derivation,
weight parsing, and the single authoritative weighted-survival ranking
primitive used by collection, evaluation and target construction.

Clearing an ante means clearing its boss. The displayed ante is only a
progression hint: Hieroglyph/Petroglyph can lower it, so cleared milestones are
tracked monotonically by the caller. A real-game win is a cap-8 clear and is
handled by the caller as a final override.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

# One probability per ante in fixed order clear_ante_1 .. clear_ante_8.
SURVIVAL_HORIZONS = 8

# Versioned survival modes. ``none`` keeps the legacy q_win objective.
SURVIVAL_MODES = ("none", "survival_v1")

# Initial policy weights for an Ante 8 adaptation phase. These are hypotheses,
# not tuned values: A5 carries the largest mass so intermediate competence is
# retained while A8 experience is collected.
DEFAULT_POLICY_WEIGHTS = (0.05, 0.05, 0.10, 0.15, 0.35, 0.15, 0.10, 0.05)

# Equal per-horizon training weights. Not the action-selection weights.
DEFAULT_LOSS_WEIGHTS = (1.0,) * SURVIVAL_HORIZONS


def parse_survival_weights(
    value: str | Sequence[float], *, name: str
) -> tuple[float, ...]:
    """Parse eight finite non-negative weights with a positive total.

    ``value`` is either a comma-separated string (as accepted by the CLI) or a
    sequence of numbers. Failures raise ``ValueError`` mentioning ``name``.
    """

    if isinstance(value, str):
        parts = value.split(",")
        try:
            entries = tuple(float(part.strip()) for part in parts)
        except ValueError as error:
            raise ValueError(
                f"{name} must be eight comma-separated numbers, got {value!r}"
            ) from error
    elif isinstance(value, Sequence) and not isinstance(
        value, (bytes, bytearray)
    ):
        try:
            entries = tuple(float(entry) for entry in value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{name} must be a sequence of numbers, got {value!r}"
            ) from error
    else:
        raise ValueError(
            f"{name} must be a comma-separated string or a sequence of "
            f"numbers, got {type(value).__name__}"
        )

    if len(entries) != SURVIVAL_HORIZONS:
        raise ValueError(
            f"{name} must have exactly {SURVIVAL_HORIZONS} entries, "
            f"got {len(entries)}"
        )
    if any(not math.isfinite(entry) or entry < 0.0 for entry in entries):
        raise ValueError(
            f"{name} entries must be finite and non-negative, got {entries!r}"
        )
    if sum(entries) <= 0.0:
        raise ValueError(f"{name} must have a positive total")
    return entries


def cleared_through(
    observation: Mapping[str, Any], *, previous: int | None = None
) -> int:
    """Return how many antes the public progression says are already cleared.

    ``observation["ante"]`` is the displayed ante. A missing or invalid value
    falls back to Ante 1. The displayed ante is clamped to 1..8, and its clear
    count is ``ante - 1``.

    When ``previous`` is supplied, the result is ``max(previous, ante - 1)``
    clamped to 0..8. This keeps cleared milestones monotonic if the displayed
    ante falls (Hieroglyph/Petroglyph). The caller handles the final cap win
    override separately.
    """

    ante = observation.get("ante")
    if isinstance(ante, bool) or not isinstance(ante, int):
        ante = 1
    displayed = min(max(ante, 1), SURVIVAL_HORIZONS)
    cleared = displayed - 1

    if previous is None:
        return min(max(cleared, 0), SURVIVAL_HORIZONS)
    if isinstance(previous, bool) or not isinstance(previous, int):
        raise ValueError(
            f"previous cleared count must be an int, got {previous!r}"
        )
    return min(max(previous, cleared, 0), SURVIVAL_HORIZONS)


def normalized_policy_weights(
    cleared: int, weights: Sequence[float]
) -> tuple[float, ...]:
    """Zero already-cleared horizons and renormalize the remaining weights.

    Rankings are unchanged by the renormalization; it fixes the scale used by
    the Watkins tolerance. Raises ``ValueError`` when no positively weighted
    unresolved horizon remains.
    """

    if isinstance(cleared, bool) or not isinstance(cleared, int):
        raise ValueError(f"cleared count must be an int, got {cleared!r}")
    if not 0 <= cleared <= SURVIVAL_HORIZONS:
        raise ValueError(
            f"cleared count must be in [0, {SURVIVAL_HORIZONS}], "
            f"got {cleared}"
        )
    values = tuple(float(weight) for weight in weights)
    if len(values) != SURVIVAL_HORIZONS:
        raise ValueError(
            f"policy weights must have exactly {SURVIVAL_HORIZONS} entries, "
            f"got {len(values)}"
        )
    if any(not math.isfinite(weight) or weight < 0.0 for weight in values):
        raise ValueError("policy weights must be finite and non-negative")

    active = tuple(
        0.0 if index + 1 <= cleared else weight
        for index, weight in enumerate(values)
    )
    total = sum(active)
    if total <= 0.0:
        raise ValueError(
            f"no active positive policy weight remains at cleared={cleared}"
        )
    return tuple(weight / total for weight in active)


def weighted_survival_score(
    probabilities: Sequence[float],
    *,
    cleared: int,
    weights: Sequence[float],
) -> float:
    """Return the weighted survival score for one action's probability vector.

    This is the single authoritative ranking primitive: already-cleared
    horizons are excluded and the remaining weights are renormalized.
    """

    values = tuple(float(probability) for probability in probabilities)
    if len(values) != SURVIVAL_HORIZONS:
        raise ValueError(
            f"survival probabilities must have exactly {SURVIVAL_HORIZONS} "
            f"entries, got {len(values)}"
        )
    if any(not math.isfinite(probability) for probability in values):
        raise ValueError("survival probabilities must be finite")
    active = normalized_policy_weights(cleared, weights)
    return float(
        sum(
            probability * weight
            for probability, weight in zip(values, active)
        )
    )
