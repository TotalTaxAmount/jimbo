"""Entity tokenization for the relational Joker/attention model.

This module is standard-library only. It turns one macro ``Observation`` into a
small, fixed-width sequence of typed entities that a transformer can consume,
and collates several observations into padded Python lists (the PyTorch
conversion lives in :mod:`jimbo_rl.entity_transformer`).

Token schema
------------
The token order is deterministic and always::

    GLOBAL, JOKER*, CARD*, CONSUMABLE*, SHOP*, VOUCHER*, TAG*, PACK*

``*`` groups preserve the order they appear in the observation. Entities are
never sorted or deduplicated: Joker order is meaningful for several Jokers and
must survive tokenization. Surplus entities beyond a fixed per-kind cap are
dropped (the existing flat feature vector still carries the aggregate counts).

Every token has:

* ``kind``/``type_id`` -- one of :data:`TOKEN_KINDS`;
* ``category_ids`` -- one integer per axis in :data:`CATEGORY_NAMES`, with
  ``0`` = not applicable / pad and ``1`` = unknown. This fixed axis means the
  model can embed each category independently and sum the embeddings;
* ``features`` -- a fixed :data:`TOKEN_FEATURE_DIM` vector of continuous
  structural values (slot/order, cost, hidden, stickers, state, ...);
* ``position``/``order`` -- the within-kind slot and the logged source order;
* ``valid`` -- always ``True`` for emitted tokens (padding is added only by
  :func:`collate_entity_tokens`).

The GLOBAL token also carries the complete existing 2,554-float flat feature
vector in :attr:`EntityTokens.global_features`; the model projects that vector
directly. Its per-token continuous features are zero because every scalar it
would select is already inside the flat vector.

Hidden information
------------------
Hidden hand cards emit a valid token with ``hidden=1`` and all identity axes
left at pad/zero. Hidden Jokers emit a valid token with ``hidden=1`` and no
key/edition/rarity/state/cost. Card ids are never read.

Actions are not tokenized here. They are represented by
``jimbo_rl.policy.encode_action`` so the Q interface matches search stats, and
no chosen action is ever stored as a target.

The public per-card deck is a parallel input, not a token kind. It lives on
:attr:`EntityTokens.deck_context` and is collated into the padded
``deck_signatures``/``deck_counts``/``deck_mask`` arrays of
:class:`EntityBatch`; the main entity sequence is unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .deck_context import (
    DECK_SIGNATURE_FIELDS,
    DeckContext,
    deck_context_from_observation,
)
from .features import (
    BLINDS,
    BOSSES,
    CONSUMABLE_KINDS,
    DEFAULT_DECK,
    DEFAULT_STAKE,
    DECK_VARIANTS,
    EDITIONS,
    ENHANCEMENTS,
    FEATURE_CLAMP,
    FEATURE_DIM,
    PACK_CATEGORIES,
    PACK_SIZES,
    RANKS,
    RARITIES,
    SEALS,
    SHOP_KINDS,
    STAGES,
    STAKE_VARIANTS,
    SUITS,
    TAGS,
    VOUCHERS,
    encode_observation,
)

ENTITY_SCHEMA_VERSION = 1

PAD_ID = 0
UNK_ID = 1

# --- token types ------------------------------------------------------------

TOKEN_KINDS: tuple[str, ...] = (
    "GLOBAL",
    "JOKER",
    "CARD",
    "CONSUMABLE",
    "SHOP",
    "VOUCHER",
    "TAG",
    "PACK",
)
TOKEN_KIND_IDS: dict[str, int] = {
    kind: index + 1 for index, kind in enumerate(TOKEN_KINDS)
}
GLOBAL_TYPE_ID = TOKEN_KIND_IDS["GLOBAL"]

# Action and CLS tokens are added by the model, not by this tokenizer. They
# share the same type embedding table so the model has one contiguous id space.
ACTION_TYPE_ID = len(TOKEN_KINDS) + 1
CLS_TYPE_ID = len(TOKEN_KINDS) + 2
NUM_TOKEN_TYPES = CLS_TYPE_ID + 1

# Token schema 1 is the legacy layout used by existing checkpoints. Schema 2
# adds larger capacity caps and per-key consumable compression. Capacities and
# the order-normalisation total live on EntityVocab so old checkpoints keep
# their original feature semantics.
TOKEN_SCHEMA_VERSION = 2
LEGACY_TOKEN_CAPS: dict[str, int] = {
    "GLOBAL": 1,
    "JOKER": 12,
    "CARD": 12,
    "CONSUMABLE": 12,
    "SHOP": 24,
    "VOUCHER": 8,
    "TAG": 8,
    "PACK": 12,
}
DEFAULT_TOKEN_CAPS: dict[str, int] = {
    "GLOBAL": 1,
    "JOKER": 16,
    "CARD": 64,
    "CONSUMABLE": 32,
    "SHOP": 24,
    "VOUCHER": 32,
    "TAG": 8,
    "PACK": 12,
}
TOKEN_CAPS: dict[str, int] = dict(DEFAULT_TOKEN_CAPS)
MAX_ENTITY_TOKENS = sum(TOKEN_CAPS.values())

# --- categorical axes -------------------------------------------------------

# One shared, fixed axis across all token kinds. A token only fills the axes
# relevant to it; every other axis stays at PAD_ID (0). This keeps the model's
# embedding layout independent of which entity types happen to be present.
CATEGORY_NAMES: tuple[str, ...] = (
    "joker",
    "consumable",
    "shop",
    "voucher",
    "tag",
    "pack",
    "deck",
    "stake",
    "stage",
    "blind",
    "boss",
    "rank",
    "suit",
    "enhancement",
    "edition",
    "seal",
    "rarity",
    "pack_category",
    "pack_size",
    "kind",
    "shop_category",
)
CATEGORY_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(CATEGORY_NAMES)
}
NUM_CATEGORIES = len(CATEGORY_NAMES)

SHOP_CATEGORIES: tuple[str, ...] = (
    "jokers",
    "consumables",
    "vouchers",
    "playing_cards",
    "packs",
)
_KIND_VOCAB: tuple[str, ...] = tuple(
    dict.fromkeys(CONSUMABLE_KINDS + SHOP_KINDS + ("card",))
)

# Categories whose entries are either stable game constants or stable ids.
# Key vocabularies (joker/consumable/shop/pack) are learned from the train split
# only. Voucher and tag names are also stable save ids, so the known base-game
# names are seeded here and unknown future names are learned from the data.
_BASE_CATEGORIES: dict[str, tuple[str, ...]] = {
    "voucher": VOUCHERS,
    "tag": TAGS,
    "deck": DECK_VARIANTS,
    "stake": STAKE_VARIANTS,
    "stage": STAGES,
    "blind": BLINDS,
    "boss": BOSSES,
    "rank": RANKS,
    "suit": SUITS,
    "enhancement": ENHANCEMENTS,
    "edition": EDITIONS,
    "seal": SEALS,
    "rarity": RARITIES,
    "pack_category": PACK_CATEGORIES,
    "pack_size": PACK_SIZES,
    "kind": _KIND_VOCAB,
    "shop_category": SHOP_CATEGORIES,
}
_DATA_CATEGORIES: tuple[str, ...] = (
    "joker",
    "consumable",
    "shop",
    "voucher",
    "tag",
    "pack",
)

# --- continuous token features ---------------------------------------------

TOKEN_FEATURE_NAMES: tuple[str, ...] = (
    "slot_norm",
    "order_norm",
    "hidden",
    "debuff",
    "cost_log",
    "sell_value_log",
    "listed_cost_norm",
    "effective_cost_norm",
    "free",
    "affordable",
    "owned",
    "state_counter_log",
    "state_aux_norm",
    "state_sell_bonus_log",
    "sticker_eternal",
    "sticker_perishable",
    "sticker_rental",
    "bonus_chips_log",
    "min_targets_norm",
    "max_targets_norm",
    "negative",
    "negative_slot",
    "picks_allowed_norm",
    "picks_remaining_norm",
)
TOKEN_FEATURE_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(TOKEN_FEATURE_NAMES)
}
TOKEN_FEATURE_DIM = len(TOKEN_FEATURE_NAMES)


# --- small helpers ----------------------------------------------------------


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> tuple[Any, ...]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(value)
    return ()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _key(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip().lower()
    return str(value).strip().lower()


def _finite(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else default
    return default


def _clamp(value: float) -> float:
    return max(-FEATURE_CLAMP, min(FEATURE_CLAMP, value))


def _log10p1(value: Any) -> float:
    return _clamp(math.log10(1.0 + max(0.0, _finite(value))))


def _norm(value: Any, cap: float) -> float:
    if cap <= 0.0:
        return 0.0
    return max(0.0, min(1.0, _finite(value) / cap))


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return default


def _as_bool(value: Any) -> float:
    return 1.0 if bool(value) else 0.0


def _entries(values: Iterable[Any]) -> tuple[str, ...]:
    """Normalize, drop empties, and keep first occurrence order."""

    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        canonical = value.strip() if isinstance(value, str) else str(value).strip()
        normalized = _key(canonical)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(canonical)
    return tuple(result)


# --- vocabulary -------------------------------------------------------------


class EntityVocab:
    """Deterministic per-category entity vocabulary.

    Every category reserves id ``0`` for pad/not-applicable and ``1`` for
    unknown. Known entries start at ``2``. Encoding is case-insensitive and
    whitespace-insensitive; the canonical spelling is kept for checkpoint
    readability only.
    """

    def __init__(
        self,
        categories: Mapping[str, Sequence[Any]] | None = None,
        *,
        token_caps: Mapping[str, int] | None = None,
        token_schema_version: int = TOKEN_SCHEMA_VERSION,
    ) -> None:
        if categories is None:
            categories = {
                name: _BASE_CATEGORIES.get(name, ()) for name in CATEGORY_NAMES
            }
        missing = [name for name in CATEGORY_NAMES if name not in categories]
        if missing:
            raise ValueError(f"entity vocab is missing categories: {missing}")
        if token_schema_version not in (1, 2):
            raise ValueError(
                f"unknown token schema version {token_schema_version!r}"
            )
        if token_caps is None:
            token_caps = (
                LEGACY_TOKEN_CAPS
                if token_schema_version == 1
                else DEFAULT_TOKEN_CAPS
            )
        caps = {
            str(name): int(value)
            for name, value in token_caps.items()
        }
        if set(caps) != set(TOKEN_KINDS):
            raise ValueError(
                "token caps must cover exactly the token kinds"
            )
        if any(value < 1 for value in caps.values()):
            raise ValueError("token caps must be positive")
        if caps["GLOBAL"] != 1:
            raise ValueError("the GLOBAL token cap must be 1")
        self._token_caps = caps
        self._token_schema_version = int(token_schema_version)

        self._entries: dict[str, tuple[str, ...]] = {}
        self._lookup: dict[str, dict[str, int]] = {}
        for name in CATEGORY_NAMES:
            entries = _entries(categories[name])
            lookup = {_key(entry): index + 2 for index, entry in enumerate(entries)}
            self._entries[name] = entries
            self._lookup[name] = lookup

    # -- construction -----------------------------------------------------

    @classmethod
    def collect_categories(
        cls, observations: Iterable[Any]
    ) -> dict[str, set[str]]:
        """Collect the learned category keys from observations.

        Callers must pass the train split only. The returned mapping can be
        merged across runs and passed to :meth:`from_collected`, which lets
        corpus preparation build a train-only vocab before tokenization.
        """

        collected: dict[str, set[str]] = {
            name: set() for name in _DATA_CATEGORIES
        }
        for observation in observations:
            _collect_observation(observation, collected)
        return collected

    @classmethod
    def from_collected(
        cls, collected: Mapping[str, Iterable[str]]
    ) -> "EntityVocab":
        """Build a vocab from category keys collected by :meth:`collect_categories`."""

        categories: dict[str, tuple[str, ...]] = {}
        for name in CATEGORY_NAMES:
            if name in _BASE_CATEGORIES:
                base = list(_BASE_CATEGORIES[name])
                extra = sorted(collected.get(name, ()), key=_key)
                categories[name] = _entries([*base, *extra])
            else:
                categories[name] = _entries(sorted(collected.get(name, ()), key=_key))
        return cls(categories)

    @classmethod
    def from_observations(cls, observations: Iterable[Any]) -> "EntityVocab":
        """Build a vocab from observations (callers pass the train split only)."""

        return cls.from_collected(cls.collect_categories(observations))

    @classmethod
    def from_runs(cls, runs: Iterable[Any]) -> "EntityVocab":
        """Build a vocab from run groups using only their observations.

        Pass only the train split. ``runs`` may be ``RunGroup`` objects, bare
        records, or observations; every yielded observation contributes keys.
        """

        return cls.from_observations(_iter_run_observations(runs))

    def with_token_schema(self, version: int) -> "EntityVocab":
        """Return the same categories under a different token schema."""

        return EntityVocab(
            categories=self._entries,
            token_schema_version=version,
        )

    # -- serialization ----------------------------------------------------

    @property
    def token_caps(self) -> Mapping[str, int]:
        return dict(self._token_caps)

    @property
    def token_schema_version(self) -> int:
        return self._token_schema_version

    @property
    def total_tokens(self) -> int:
        return sum(self._token_caps.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_schema_version": ENTITY_SCHEMA_VERSION,
            "token_schema_version": self.token_schema_version,
            "token_caps": dict(self._token_caps),
            "pad_id": PAD_ID,
            "unk_id": UNK_ID,
            "category_names": list(CATEGORY_NAMES),
            "categories": {
                name: list(self._entries[name]) for name in CATEGORY_NAMES
            },
            "category_sizes": list(self.category_sizes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EntityVocab":
        if int(data.get("entity_schema_version", -1)) != ENTITY_SCHEMA_VERSION:
            raise ValueError(
                "entity vocab schema version does not match this tokenizer"
            )
        names = tuple(data.get("category_names", ()))
        if names != CATEGORY_NAMES:
            raise ValueError(
                "entity vocab category order does not match this tokenizer "
                f"(checkpoint: {names!r})"
            )
        if int(data.get("pad_id", PAD_ID)) != PAD_ID or int(
            data.get("unk_id", UNK_ID)
        ) != UNK_ID:
            raise ValueError("entity vocab pad/unk ids do not match this tokenizer")
        categories = data.get("categories")
        if not isinstance(categories, Mapping):
            raise ValueError("entity vocab is missing its categories mapping")
        token_schema_version = int(
            data.get("token_schema_version", 1)
        )
        raw_caps = data.get("token_caps")
        if raw_caps is not None and not isinstance(raw_caps, Mapping):
            raise ValueError("entity vocab token_caps is not a mapping")
        vocab = cls(
            categories=categories,
            token_caps=raw_caps,
            token_schema_version=token_schema_version,
        )
        sizes = tuple(data.get("category_sizes", ()))
        if sizes and tuple(int(size) for size in sizes) != vocab.category_sizes:
            raise ValueError("entity vocab category sizes are inconsistent")
        return vocab

    # -- lookup -----------------------------------------------------------

    @property
    def category_sizes(self) -> tuple[int, ...]:
        return tuple(len(self._entries[name]) + 2 for name in CATEGORY_NAMES)

    @property
    def categories(self) -> tuple[str, ...]:
        return CATEGORY_NAMES

    def entries(self, category: str) -> tuple[str, ...]:
        if category not in self._entries:
            raise KeyError(f"unknown entity category {category!r}")
        return self._entries[category]

    def encode(self, category: str, value: Any) -> int:
        """Return a stable id for ``value``: pad 0, unknown 1, else 2+index."""

        if category not in self._lookup:
            raise KeyError(f"unknown entity category {category!r}")
        key = _key(value)
        if not key:
            return PAD_ID
        return self._lookup[category].get(key, UNK_ID)

    def decode(self, category: str, index: int) -> str | None:
        """Return the canonical entry for an id, or ``None`` for pad/unknown."""

        entries = self.entries(category)
        if index < 2 or index - 2 >= len(entries):
            return None
        return entries[index - 2]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EntityVocab):
            return NotImplemented
        return (
            self._entries == other._entries
            and self._token_caps == other._token_caps
            and self._token_schema_version == other._token_schema_version
        )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            "EntityVocab("
            f"category_sizes={self.category_sizes}, "
            f"token_schema_version={self.token_schema_version})"
        )


def _collect_observation(
    observation: Any, collected: Mapping[str, set[str]]
) -> None:
    if _get(observation, "stage", None) is None:
        return

    for joker in _sequence(_get(observation, "jokers", ())):
        if bool(_get(joker, "hidden", False)):
            continue
        _add_key(collected, "joker", _get(joker, "key", ""))

    for field_name in ("consumables", "negative_consumables"):
        for consumable in _sequence(_get(observation, field_name, ())):
            _add_key(collected, "consumable", _get(consumable, "key", ""))

    shop = _mapping(_get(observation, "shop", {}))
    for category in SHOP_CATEGORIES:
        for offer in _sequence(shop.get(category, ())):
            key = _get(offer, "key", "")
            _add_key(collected, "shop", key)
            details = _mapping(_get(offer, "details", {}))
            kind = _key(_get(details, "kind", ""))
            if kind == "joker":
                _add_key(collected, "joker", key)
            elif kind == "consumable":
                _add_key(collected, "consumable", key)
            elif kind == "voucher":
                _add_key(collected, "voucher", key)
            elif kind == "pack":
                _add_key(collected, "pack", key)

    open_pack = _mapping(_get(observation, "open_pack", {}))
    for content in _sequence(_get(open_pack, "contents", ())):
        key = _get(content, "key", "")
        _add_key(collected, "pack", key)
        kind = _key(_get(content, "kind", ""))
        if kind in CONSUMABLE_KINDS:
            _add_key(collected, "consumable", key)
        elif kind == "joker":
            _add_key(collected, "joker", key)

    for voucher in _sequence(_get(observation, "vouchers", ())):
        _add_key(collected, "voucher", voucher)
    for tag in _sequence(_get(observation, "tags", ())):
        _add_key(collected, "tag", tag)
    for field_name in ("small_blind_tag", "big_blind_tag"):
        _add_key(collected, "tag", _get(observation, field_name, ""))


def _add_key(collected: Mapping[str, set[str]], category: str, value: Any) -> None:
    if category not in collected:
        return
    text = value.strip() if isinstance(value, str) else str(value).strip()
    if text and _key(text) != "hidden":
        collected[category].add(text)


def _iter_run_observations(runs: Iterable[Any]) -> Iterable[Any]:
    for run in runs:
        records = _get(run, "records", None)
        if records is None:
            records = (run,)
        for record in _sequence(records):
            observation = _get(record, "observation", None)
            if observation is None:
                observation = record
            if _get(observation, "stage", None) is not None:
                yield observation


# --- token dataclasses ------------------------------------------------------


@dataclass(frozen=True)
class EntityToken:
    """One typed entity (or the global context token)."""

    kind: str
    category_ids: tuple[int, ...]
    features: tuple[float, ...]
    position: int
    order: int
    valid: bool = True

    def __post_init__(self) -> None:
        if self.kind not in TOKEN_KIND_IDS:
            raise ValueError(f"unknown entity token kind {self.kind!r}")
        if len(self.category_ids) != NUM_CATEGORIES:
            raise ValueError(
                f"category_ids must have {NUM_CATEGORIES} entries, "
                f"got {len(self.category_ids)}"
            )
        if len(self.features) != TOKEN_FEATURE_DIM:
            raise ValueError(
                f"features must have {TOKEN_FEATURE_DIM} entries, "
                f"got {len(self.features)}"
            )

    @property
    def type_id(self) -> int:
        return TOKEN_KIND_IDS[self.kind]

    @property
    def category(self) -> tuple[int, ...]:
        """Alias kept explicit for callers that prefer the singular name."""

        return self.category_ids


@dataclass(frozen=True)
class EntityTokens:
    """All tokens for one observation plus its full flat feature vector."""

    tokens: tuple[EntityToken, ...]
    global_features: tuple[float, ...]
    deck_context: DeckContext = field(default_factory=DeckContext.empty)

    def __post_init__(self) -> None:
        if not self.tokens:
            raise ValueError("an entity token sequence must contain a global token")
        if self.tokens[0].kind != "GLOBAL":
            raise ValueError("the first entity token must be GLOBAL")
        if len(self.global_features) != FEATURE_DIM:
            raise ValueError(
                f"global_features must have {FEATURE_DIM} entries, "
                f"got {len(self.global_features)}"
            )

    def tokens_of_kind(self, kind: str) -> tuple[EntityToken, ...]:
        return tuple(token for token in self.tokens if token.kind == kind)

    def kind_counts(self) -> dict[str, int]:
        counts = {kind: 0 for kind in TOKEN_KINDS}
        for token in self.tokens:
            counts[token.kind] += 1
        return counts

    def __len__(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class EntityBatch:
    """Padded batch of entity tokens as plain Python nested tuples.

    Keeping this standard-library-only avoids importing NumPy/PyTorch here.
    ``entity_transformer.entity_batch_to_tensors`` converts it on demand.

    ``positions`` are transformer position ids with ``0`` reserved for the
    model's CLS token; valid state tokens therefore start at ``1``. Padded
    entries have type/category/feature ``0``, position ``0``, and mask
    ``False``.

    ``deck_signatures``/``deck_counts``/``deck_mask`` are the parallel per-card
    deck input. Rows are right-padded with zero signatures, zero counts, and a
    ``False`` mask, so an all-legacy batch still produces the same rectangular
    arrays with ``max_deck_entries == 0``.
    """

    type_ids: tuple[tuple[int, ...], ...]
    category_ids: tuple[tuple[tuple[int, ...], ...], ...]
    features: tuple[tuple[tuple[float, ...], ...], ...]
    positions: tuple[tuple[int, ...], ...]
    valid_mask: tuple[tuple[bool, ...], ...]
    global_features: tuple[tuple[float, ...], ...]
    token_counts: tuple[int, ...]
    deck_signatures: tuple[tuple[tuple[int, ...], ...], ...] = ()
    deck_counts: tuple[tuple[int, ...], ...] = ()
    deck_mask: tuple[tuple[bool, ...], ...] = ()

    @property
    def batch_size(self) -> int:
        return len(self.type_ids)

    @property
    def max_tokens(self) -> int:
        return len(self.type_ids[0]) if self.type_ids else 0

    @property
    def category_count(self) -> int:
        if not self.category_ids or not self.category_ids[0]:
            return NUM_CATEGORIES
        return len(self.category_ids[0][0])

    def __len__(self) -> int:
        return self.batch_size


# --- token construction -----------------------------------------------------


def _feature_vector(values: Mapping[str, float] | None = None) -> tuple[float, ...]:
    vector = [0.0] * TOKEN_FEATURE_DIM
    if values:
        for name, value in values.items():
            index = TOKEN_FEATURE_INDEX.get(name)
            if index is None:  # pragma: no cover - internal invariant
                raise KeyError(f"unknown token feature {name!r}")
            vector[index] = _clamp(_finite(value))
    return tuple(vector)


def _slot_features(
    slot: int,
    cap: int,
    order: int,
    total_tokens: int,
) -> dict[str, float]:
    return {
        "slot_norm": _norm(slot, cap),
        "order_norm": _norm(order, total_tokens),
    }


def _category_ids(vocab: EntityVocab, **values: Any) -> tuple[int, ...]:
    ids = [PAD_ID] * NUM_CATEGORIES
    for name, value in values.items():
        ids[CATEGORY_INDEX[name]] = vocab.encode(name, value)
    return tuple(ids)


def _make_token(
    kind: str,
    category_ids: tuple[int, ...],
    features: tuple[float, ...],
    position: int,
    order: int,
    *,
    valid: bool = True,
) -> EntityToken:
    return EntityToken(
        kind=kind,
        category_ids=category_ids,
        features=features,
        position=max(0, int(position)),
        order=max(0, int(order)),
        valid=valid,
    )


def _joker_token(vocab: EntityVocab, joker: Any, slot: int) -> EntityToken:
    hidden = bool(_get(joker, "hidden", False))
    stickers = _mapping(_get(joker, "stickers", {}))
    state = _mapping(_get(joker, "state", {}))
    order = _as_int(_get(joker, "order", slot), slot)

    categories = _category_ids(
        vocab,
        joker="" if hidden else _get(joker, "key", ""),
        edition="" if hidden else _get(joker, "edition", ""),
        rarity="" if hidden else _get(joker, "rarity", ""),
    )
    features = _feature_vector(
        {
            **_slot_features(slot, vocab.token_caps["JOKER"], order, vocab.total_tokens),
            "hidden": _as_bool(hidden),
            "debuff": 0.0 if hidden else _as_bool(_get(joker, "debuff", False)),
            "cost_log": 0.0 if hidden else _log10p1(_get(joker, "cost", 0)),
            "sell_value_log": 0.0
            if hidden
            else _log10p1(_get(joker, "sell_value", 0)),
            "state_counter_log": 0.0
            if hidden
            else _log10p1(state.get("counter", 0)),
            "state_aux_norm": 0.0
            if hidden
            else _norm(state.get("aux", 0), 25.0),
            "state_sell_bonus_log": 0.0
            if hidden
            else _log10p1(state.get("sell_bonus", 0)),
            "sticker_eternal": 0.0 if hidden else _as_bool(stickers.get("eternal", False)),
            "sticker_perishable": 0.0
            if hidden
            else _as_bool(stickers.get("perishable", False)),
            "sticker_rental": 0.0 if hidden else _as_bool(stickers.get("rental", False)),
        }
    )
    return _make_token("JOKER", categories, features, slot, order)


def _card_categories(vocab: EntityVocab, card: Any) -> dict[str, Any]:
    if card is None or bool(_get(card, "hidden", False)):
        return {
            "rank": "",
            "suit": "",
            "enhancement": "",
            "edition": "",
            "seal": "",
        }
    return {
        "rank": _get(card, "rank", ""),
        "suit": _get(card, "suit", ""),
        "enhancement": _get(card, "enhancement", ""),
        "edition": _get(card, "edition", ""),
        "seal": _get(card, "seal", ""),
    }


def _card_features(card: Any) -> dict[str, float]:
    if card is None:
        return {}
    hidden = bool(_get(card, "hidden", False))
    return {
        "hidden": _as_bool(hidden),
        "debuff": 0.0 if hidden else _as_bool(_get(card, "debuff", False)),
        "bonus_chips_log": 0.0
        if hidden
        else _log10p1(_get(card, "bonus_chips", 0)),
    }


def _card_token(vocab: EntityVocab, card: Any, slot: int) -> EntityToken:
    order = _as_int(_get(card, "position", slot), slot)
    categories = _category_ids(vocab, **_card_categories(vocab, card))
    features = _feature_vector(
        {
            **_slot_features(slot, vocab.token_caps["CARD"], order, vocab.total_tokens),
            **_card_features(card),
        }
    )
    return _make_token("CARD", categories, features, slot, order)


def consumable_groups(
    observation: Any,
    cap: int,
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Group consumables by public key for schema-2 tokenization.

    The returned group order is first-occurrence order. ``index_to_group`` maps
    each inventory slot to a group index, or ``-1`` when the group was omitted
    by the cap. Normal and negative copies of the same key share a group so
    Perkeo-style duplication cannot exhaust the token budget.
    """

    normal = list(_sequence(_get(observation, "consumables", ())))
    negative = list(_sequence(_get(observation, "negative_consumables", ())))
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    index_to_group: dict[int, int] = {}
    overflow_keys: set[tuple[str, str]] = set()

    for slot, consumable in enumerate(normal + negative):
        is_negative = (
            slot >= len(normal)
            or bool(_get(consumable, "negative", False))
        )
        group_key = (
            _key(_get(consumable, "key", "")),
            _key(_get(consumable, "kind", "")),
        )
        if group_key in overflow_keys:
            index_to_group[slot] = -1
            continue
        group = grouped.get(group_key)
        if group is None:
            if len(grouped) >= cap:
                overflow_keys.add(group_key)
                index_to_group[slot] = -1
                continue
            group = {
                "index": len(order),
                "consumable": consumable,
                "slot": slot,
                "order": _as_int(
                    _get(consumable, "index", slot), slot
                ),
                "count": 0,
                "negative_count": 0,
            }
            grouped[group_key] = group
            order.append(group_key)
        group["count"] += 1
        if is_negative:
            group["negative_count"] += 1
        index_to_group[slot] = int(group["index"])

    return [grouped[key] for key in order], index_to_group


def _consumable_token(
    vocab: EntityVocab,
    consumable: Any,
    slot: int,
    *,
    negative_slot: bool,
    stack_count: int = 1,
    negative_count: int = 0,
    compressed: bool = False,
) -> EntityToken:
    order = _as_int(_get(consumable, "index", slot), slot)
    negative = (
        negative_slot
        or bool(_get(consumable, "negative", False))
        or negative_count > 0
    )
    categories = _category_ids(
        vocab,
        consumable=_get(consumable, "key", ""),
        kind=_get(consumable, "kind", ""),
    )
    features = {
        **_slot_features(
            slot,
            vocab.token_caps["CONSUMABLE"],
            order,
            vocab.total_tokens,
        ),
        "sell_value_log": _log10p1(_get(consumable, "sell_value", 0)),
        "min_targets_norm": _norm(
            _get(consumable, "min_targets", 0), 2.0
        ),
        "max_targets_norm": _norm(
            _get(consumable, "max_targets", 0), 2.0
        ),
        "negative": _as_bool(negative),
        "negative_slot": _as_bool(negative_slot or negative_count > 0),
    }
    if compressed:
        features["state_counter_log"] = _log10p1(stack_count)
        features["state_aux_norm"] = _norm(
            negative_count / max(1, stack_count), 1.0
        )
    return _make_token(
        "CONSUMABLE",
        categories,
        _feature_vector(features),
        slot,
        order,
    )


def _shop_offer_token(
    vocab: EntityVocab,
    offer: Any,
    slot: int,
    order: int,
    category: str,
) -> EntityToken:
    details = _mapping(_get(offer, "details", {}))
    kind = _key(_get(details, "kind", ""))

    category_values: dict[str, Any] = {
        "shop": _get(offer, "key", ""),
        "shop_category": category,
        "kind": kind,
    }
    feature_values: dict[str, float] = {
        **_slot_features(slot, vocab.token_caps["SHOP"], order, vocab.total_tokens),
        "cost_log": _log10p1(_get(details, "cost", 0)),
        "sell_value_log": _log10p1(_get(details, "sell_value", 0)),
        "listed_cost_norm": _norm(_get(offer, "listed_cost", 0), 20.0),
        "effective_cost_norm": _norm(_get(offer, "effective_cost", 0), 20.0),
        "free": _as_bool(_get(offer, "free", False)),
        "affordable": _as_bool(_get(offer, "affordable", False)),
    }

    if kind == "joker":
        stickers = _mapping(_get(details, "stickers", {}))
        state = _mapping(_get(details, "state", {}))
        category_values.update(
            {
                "joker": _get(offer, "key", ""),
                "edition": _get(details, "edition", ""),
                "rarity": _get(details, "rarity", ""),
            }
        )
        feature_values.update(
            {
                "state_counter_log": _log10p1(state.get("counter", 0)),
                "state_aux_norm": _norm(state.get("aux", 0), 25.0),
                "state_sell_bonus_log": _log10p1(state.get("sell_bonus", 0)),
                "sticker_eternal": _as_bool(stickers.get("eternal", False)),
                "sticker_perishable": _as_bool(stickers.get("perishable", False)),
                "sticker_rental": _as_bool(stickers.get("rental", False)),
            }
        )
    elif kind == "consumable":
        category_values.update(
            {
                "consumable": _get(offer, "key", ""),
                "kind": _get(details, "consumable_kind", "consumable"),
            }
        )
        feature_values.update(
            {
                "min_targets_norm": _norm(_get(details, "min_targets", 0), 2.0),
                "max_targets_norm": _norm(_get(details, "max_targets", 0), 2.0),
            }
        )
    elif kind == "voucher":
        category_values["voucher"] = _get(offer, "key", "")
        feature_values["owned"] = _as_bool(_get(details, "owned", False))
    elif kind == "playing_card":
        card = _get(details, "card")
        category_values.update(_card_categories(vocab, card))
        feature_values.update(_card_features(card))
    elif kind == "pack":
        category_values.update(
            {
                "pack": _get(offer, "key", ""),
                "pack_category": _get(details, "category", ""),
                "pack_size": _get(details, "size", ""),
            }
        )
        feature_values["picks_allowed_norm"] = _norm(
            _get(details, "picks_allowed", 0), 3.0
        )

    return _make_token(
        "SHOP",
        _category_ids(vocab, **category_values),
        _feature_vector(feature_values),
        slot,
        order,
    )


def _voucher_token(vocab: EntityVocab, voucher: Any, slot: int) -> EntityToken:
    categories = _category_ids(vocab, voucher=voucher)
    features = _feature_vector(
        {
            **_slot_features(slot, vocab.token_caps["VOUCHER"], slot, vocab.total_tokens),
            "owned": 1.0,
        }
    )
    return _make_token("VOUCHER", categories, features, slot, slot)


def _tag_token(vocab: EntityVocab, tag: Any, slot: int) -> EntityToken:
    categories = _category_ids(vocab, tag=tag)
    features = _feature_vector(_slot_features(slot, vocab.token_caps["TAG"], slot, vocab.total_tokens))
    return _make_token("TAG", categories, features, slot, slot)


def _pack_content_token(
    vocab: EntityVocab,
    content: Any,
    slot: int,
    picks_remaining: Any,
) -> EntityToken:
    kind = _key(_get(content, "kind", ""))
    key = _get(content, "key", "")
    card = _get(content, "card")
    order = _as_int(_get(content, "index", slot), slot)

    category_values: dict[str, Any] = {
        "pack": key,
        "kind": kind,
    }
    if kind in CONSUMABLE_KINDS:
        category_values["consumable"] = key
    elif kind == "joker":
        category_values["joker"] = key
    if card is not None:
        category_values.update(_card_categories(vocab, card))

    features = _feature_vector(
        {
            **_slot_features(slot, vocab.token_caps["PACK"], order, vocab.total_tokens),
            "min_targets_norm": _norm(_get(content, "min_targets", 0), 2.0),
            "max_targets_norm": _norm(_get(content, "max_targets", 0), 2.0),
            "picks_remaining_norm": _norm(picks_remaining, 3.0),
            **_card_features(card),
        }
    )
    return _make_token("PACK", _category_ids(vocab, **category_values), features, slot, order)


# --- public tokenizer -------------------------------------------------------


def tokenize_observation(
    observation: Any,
    vocab: EntityVocab,
) -> EntityTokens:
    """Tokenize one observation into global + ordered entity tokens."""

    flat = tuple(float(value) for value in encode_observation(observation))
    caps = vocab.token_caps
    deck = _get(observation, "deck", None) or DEFAULT_DECK
    stake = _get(observation, "stake", None) or DEFAULT_STAKE
    blind = _get(observation, "blind", None) or "none"
    boss = _get(observation, "boss", None) or "none"

    tokens: list[EntityToken] = [
        _make_token(
            "GLOBAL",
            _category_ids(
                vocab,
                deck=deck,
                stake=stake,
                stage=_get(observation, "stage", ""),
                blind=blind,
                boss=boss,
            ),
            _feature_vector(),
            0,
            0,
        )
    ]

    for slot, joker in enumerate(
        _sequence(_get(observation, "jokers", ()))[: caps["JOKER"]]
    ):
        tokens.append(_joker_token(vocab, joker, slot))

    for slot, card in enumerate(
        _sequence(_get(observation, "hand", ()))[: caps["CARD"]]
    ):
        tokens.append(_card_token(vocab, card, slot))

    normal = list(_sequence(_get(observation, "consumables", ())))
    negative = list(_sequence(_get(observation, "negative_consumables", ())))
    if vocab.token_schema_version >= 2:
        groups, _index_map = consumable_groups(
            observation, caps["CONSUMABLE"]
        )
        for group in groups:
            tokens.append(
                _consumable_token(
                    vocab,
                    group["consumable"],
                    int(group["slot"]),
                    negative_slot=bool(group["negative_count"]),
                    stack_count=int(group["count"]),
                    negative_count=int(group["negative_count"]),
                    compressed=True,
                )
            )
    else:
        consumables = (normal + negative)[: caps["CONSUMABLE"]]
        for slot, consumable in enumerate(consumables):
            tokens.append(
                _consumable_token(
                    vocab,
                    consumable,
                    slot,
                    negative_slot=slot >= len(normal),
                )
            )

    shop = _mapping(_get(observation, "shop", {}))
    offer_order = 0
    shop_tokens: list[EntityToken] = []
    for category in SHOP_CATEGORIES:
        for slot, offer in enumerate(_sequence(shop.get(category, ()))):
            if len(shop_tokens) >= caps["SHOP"]:
                break
            shop_tokens.append(
                _shop_offer_token(vocab, offer, slot, offer_order, category)
            )
            offer_order += 1
        if len(shop_tokens) >= caps["SHOP"]:
            break
    tokens.extend(shop_tokens)

    vouchers = _sequence(_get(observation, "vouchers", ()))
    for slot, voucher in enumerate(vouchers[: caps["VOUCHER"]]):
        tokens.append(_voucher_token(vocab, voucher, slot))

    tag_values = list(_sequence(_get(observation, "tags", ())))
    for field_name in ("small_blind_tag", "big_blind_tag"):
        value = _get(observation, field_name, "")
        if value:
            tag_values.append(value)
    for slot, tag in enumerate(tag_values[: caps["TAG"]]):
        tokens.append(_tag_token(vocab, tag, slot))

    open_pack = _mapping(_get(observation, "open_pack", {}))
    picks_remaining = _get(open_pack, "picks_remaining", 0)
    for slot, content in enumerate(
        _sequence(_get(open_pack, "contents", ()))[: caps["PACK"]]
    ):
        tokens.append(
            _pack_content_token(vocab, content, slot, picks_remaining)
        )

    return EntityTokens(
        tokens=tuple(tokens),
        global_features=flat,
        deck_context=deck_context_from_observation(observation, vocab),
    )


def tokenize_observations(
    observations: Iterable[Any], vocab: EntityVocab
) -> tuple[EntityTokens, ...]:
    """Tokenize a sequence of observations with one shared vocab."""

    return tuple(tokenize_observation(observation, vocab) for observation in observations)


# --- collation --------------------------------------------------------------


def collate_entity_tokens(items: Sequence[EntityTokens]) -> EntityBatch:
    """Pad token sequences into arrays for a batch.

    Valid token values are copied unchanged. Padding never shifts or alters
    them: rows are right-padded and the extra entries are marked invalid.
    """

    if not items:
        raise ValueError("cannot collate an empty entity token batch")

    lengths = [len(item) for item in items]
    max_tokens = max(lengths)
    max_deck_entries = max(len(item.deck_context) for item in items)

    type_ids: list[tuple[int, ...]] = []
    category_ids: list[tuple[tuple[int, ...], ...]] = []
    features: list[tuple[tuple[float, ...], ...]] = []
    positions: list[tuple[int, ...]] = []
    masks: list[tuple[bool, ...]] = []
    global_features: list[tuple[float, ...]] = []
    deck_signatures: list[tuple[tuple[int, ...], ...]] = []
    deck_counts: list[tuple[int, ...]] = []
    deck_masks: list[tuple[bool, ...]] = []

    for item in items:
        row_types: list[int] = []
        row_categories: list[tuple[int, ...]] = []
        row_features: list[tuple[float, ...]] = []
        row_positions: list[int] = []
        row_mask: list[bool] = []

        for index, token in enumerate(item.tokens):
            row_types.append(token.type_id)
            row_categories.append(token.category_ids)
            row_features.append(token.features)
            row_positions.append(index + 1)  # 0 is reserved for the model CLS
            row_mask.append(bool(token.valid))

        pad = max_tokens - len(item.tokens)
        row_types.extend([PAD_ID] * pad)
        row_categories.extend([(PAD_ID,) * NUM_CATEGORIES] * pad)
        row_features.extend([(0.0,) * TOKEN_FEATURE_DIM] * pad)
        row_positions.extend([0] * pad)
        row_mask.extend([False] * pad)

        entries = item.deck_context.entries
        row_deck_signatures = [entry.signature for entry in entries]
        row_deck_counts = [entry.count for entry in entries]
        row_deck_mask = [True] * len(entries)
        deck_pad = max_deck_entries - len(entries)
        row_deck_signatures.extend(
            [(PAD_ID,) * len(DECK_SIGNATURE_FIELDS)] * deck_pad
        )
        row_deck_counts.extend([0] * deck_pad)
        row_deck_mask.extend([False] * deck_pad)

        type_ids.append(tuple(row_types))
        category_ids.append(tuple(row_categories))
        features.append(tuple(row_features))
        positions.append(tuple(row_positions))
        masks.append(tuple(row_mask))
        global_features.append(item.global_features)
        deck_signatures.append(tuple(row_deck_signatures))
        deck_counts.append(tuple(row_deck_counts))
        deck_masks.append(tuple(row_deck_mask))

    return EntityBatch(
        type_ids=tuple(type_ids),
        category_ids=tuple(category_ids),
        features=tuple(features),
        positions=tuple(positions),
        valid_mask=tuple(masks),
        global_features=tuple(global_features),
        token_counts=tuple(lengths),
        deck_signatures=tuple(deck_signatures),
        deck_counts=tuple(deck_counts),
        deck_mask=tuple(deck_masks),
    )


__all__ = [
    "ACTION_TYPE_ID",
    "CATEGORY_INDEX",
    "CATEGORY_NAMES",
    "CLS_TYPE_ID",
    "ENTITY_SCHEMA_VERSION",
    "EntityBatch",
    "EntityToken",
    "EntityTokens",
    "EntityVocab",
    "GLOBAL_TYPE_ID",
    "MAX_ENTITY_TOKENS",
    "NUM_CATEGORIES",
    "NUM_TOKEN_TYPES",
    "PAD_ID",
    "SHOP_CATEGORIES",
    "TOKEN_CAPS",
    "TOKEN_FEATURE_DIM",
    "TOKEN_FEATURE_INDEX",
    "TOKEN_FEATURE_NAMES",
    "TOKEN_KINDS",
    "TOKEN_KIND_IDS",
    "UNK_ID",
    "collate_entity_tokens",
    "tokenize_observation",
    "tokenize_observations",
]
