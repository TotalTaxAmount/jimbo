"""Per-card public deck context for the entity-transformer model.

The macro observation carries an aggregate ``deck_composition`` block, but the
model can also consume the full publicly known deck as a set of unique card
signatures with multiplicities. This module is the standard-library bridge
between the observation's ``deck_cards`` JSON entries and the padded deck
tensors collated by :mod:`jimbo_rl.entities`.

Wire contract
-------------
Every entry has exactly the six keys ``rank``, ``suit``, ``enhancement``,
``edition``, ``seal`` and ``count``. The five identity strings are mapped to
the existing :class:`~jimbo_rl.entities.EntityVocab` categories; unknown (or
empty) strings map to ``UNK_ID`` and never to ``PAD_ID``. Duplicate signatures
are merged defensively so the stored representation is always sorted, unique
``(signature, count)`` pairs.

Hidden information
------------------
Deck extraction reads only the five public identity axes and ``count``. Entries
marked ``hidden`` are skipped defensively, and card ids, positions, and draw
order are never read. The schema validator rejects hidden-information keys in
a v4 deck entry, so a validated observation can only carry public cards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

DECK_CONTEXT_VERSION = 1
DECK_SIGNATURE_FIELDS: tuple[str, ...] = (
    "rank",
    "suit",
    "enhancement",
    "edition",
    "seal",
)
MAX_DECK_SIGNATURES = 4096

# Kept local to avoid importing :mod:`jimbo_rl.entities` at module import time
# (entities imports this module for ``EntityTokens.deck_context``).
_PAD_ID = 0
_UNK_ID = 1


@dataclass(frozen=True)
class DeckEntry:
    """One unique public card signature and its physical multiplicity."""

    signature: tuple[int, int, int, int, int]
    count: int

    def __post_init__(self) -> None:
        if len(self.signature) != len(DECK_SIGNATURE_FIELDS):
            raise ValueError(
                "deck signatures must have "
                f"{len(DECK_SIGNATURE_FIELDS)} fields, got {len(self.signature)}"
            )
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise ValueError("deck entry count must be an integer")
        if self.count < 1:
            raise ValueError("deck entry count must be >= 1")


@dataclass(frozen=True)
class DeckContext:
    """Sorted unique deck entries plus the total number of public cards."""

    entries: tuple[DeckEntry, ...]
    known_total: int

    def __post_init__(self) -> None:
        if isinstance(self.known_total, bool) or not isinstance(
            self.known_total, int
        ):
            raise ValueError("deck known_total must be an integer")
        if self.known_total < 0:
            raise ValueError("deck known_total must be >= 0")
        if len(self.entries) > MAX_DECK_SIGNATURES:
            raise ValueError(
                "deck context has more than "
                f"{MAX_DECK_SIGNATURES} unique signatures"
            )
        previous: tuple[int, ...] | None = None
        total = 0
        for entry in self.entries:
            if not isinstance(entry, DeckEntry):
                raise ValueError("deck context entries must be DeckEntry objects")
            if previous is not None and entry.signature <= previous:
                raise ValueError(
                    "deck context entries must be sorted by unique signature"
                )
            previous = entry.signature
            total += entry.count
        if total != self.known_total:
            raise ValueError(
                f"deck known_total {self.known_total} does not match "
                f"entry counts {total}"
            )

    @classmethod
    def empty(cls) -> "DeckContext":
        """Return the empty deck context (no public cards)."""

        return cls(entries=(), known_total=0)

    @classmethod
    def from_observation(cls, observation: Any, vocab: Any) -> "DeckContext":
        """Build a deck context from an observation and entity vocab."""

        return deck_context_from_observation(observation, vocab)

    @property
    def is_empty(self) -> bool:
        return not self.entries

    def __len__(self) -> int:
        return len(self.entries)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _encode_axis(vocab: Any, category: str, value: Any) -> int:
    """Encode one identity string, mapping unknown/empty values to ``UNK_ID``."""

    encoded = int(vocab.encode(category, value))
    return _UNK_ID if encoded == _PAD_ID else encoded


def deck_context_from_observation(observation: Any, vocab: Any) -> DeckContext:
    """Extract the sorted unique deck multiset from an observation.

    ``observation`` may be a validated :class:`~jimbo_rl.schema.Observation`
    or a raw mapping. A missing or ``None`` ``deck_cards`` field returns the
    empty context, which keeps schema v2/v3 observations loadable.
    """

    raw = _get(observation, "deck_cards", None)
    if raw is None:
        return DeckContext.empty()
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise ValueError("observation.deck_cards must be a sequence of objects")

    totals: dict[tuple[int, ...], int] = {}
    for index, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"observation.deck_cards[{index}] must be an object"
            )
        # Hidden cards never contribute a public signature. Validated v4
        # observations cannot carry this flag, but skipping it keeps raw
        # tokenization on malformed data from leaking an identity.
        if bool(entry.get("hidden", False)):
            continue

        signature = tuple(
            _encode_axis(vocab, field, entry.get(field, ""))
            for field in DECK_SIGNATURE_FIELDS
        )
        count = entry.get("count", 0)
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError(
                f"observation.deck_cards[{index}].count must be an integer"
            )
        if count < 1:
            raise ValueError(
                f"observation.deck_cards[{index}].count must be >= 1"
            )
        merged = totals.get(signature, 0) + count
        totals[signature] = merged
        if len(totals) > MAX_DECK_SIGNATURES:
            raise ValueError(
                "observation.deck_cards has more than "
                f"{MAX_DECK_SIGNATURES} unique signatures"
            )

    ordered = tuple(
        DeckEntry(signature=signature, count=totals[signature])
        for signature in sorted(totals)
    )
    return DeckContext(entries=ordered, known_total=sum(totals.values()))


__all__ = [
    "DECK_CONTEXT_VERSION",
    "DECK_SIGNATURE_FIELDS",
    "MAX_DECK_SIGNATURES",
    "DeckContext",
    "DeckEntry",
    "deck_context_from_observation",
]
