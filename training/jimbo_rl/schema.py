"""Transition/observation schema constants and JSONL validation.

The Rust encoder emits one compact JSON object per line with
``schema_name == "jimbo.macro.transition"`` and ``schema_version == 5``.
Version 5 adds the terminal-only ``ante_cap`` and ``won_game`` fields, a
game-relative win label that is independent of the configured ante cap. Each
record embeds a ``jimbo.macro.observation`` v2, v3, or v4 object before the
action and, for real steps, another one after it.

Version 5 also extends the ``blind`` stage semantics: a blind step may carry a
macro-owned decision before Micro plays. Its ``legal_actions`` may contain
``SellJoker`` inventory sales, ``SellConsumable`` when the simulator exposes
them, ``UseConsumable`` target sets for in-hand Tarots/Spectrals, and the unit
``ContinueBlind`` control action that hands the blind step back to Micro.
Records with no legal actions (Micro-owned steps from older logs) remain valid.
Other macro actions are still rejected at ``blind``.

This module deliberately uses only the standard library. It validates the
parts the supervised pipeline relies on and enforces the hidden-information
contract:

* a hidden hand card must not carry an id, rank, suit, enhancement, edition,
  or seal;
* a hidden Joker must not carry a key, name, edition, state, cost, or rarity;
* hidden flags are preserved on the parsed dataclasses.

Observation schema v2 adds an optional ``micro_context`` block with
belief-aware Micro planner estimates (``p_clear``, ``expected_cash``, and the
estimated clear ``margin``). These are survival estimates, not hidden-card
identities or future draws.

Observation schema v3 adds the run setup as required non-empty strings:
``deck`` (a ``balatro-types::DeckVariant`` Debug name such as ``"Red"``) and
``stake`` (a ``balatro-types::Stake`` Debug name such as ``"White"``). Version
2 records have no such fields and load with ``deck=None`` and ``stake=None``;
the feature encoder then treats them as Red/White.

Observation schema v4 adds ``deck_cards``: the full publicly known deck as
sorted, run-length encoded ``(rank, suit, enhancement, edition, seal, count)``
entries. Version 4 requires the field and checks that ``sum(count)`` equals
``deck_composition.total``. Versions 2 and 3 default it to an empty tuple so
historical data remains loadable outside deck mode. Deck entries carry no card
id, position, order, or hidden flag; the only hidden-card information remains
the existing aggregate hidden counters.

Rejecting leakage here keeps a malformed or future encoder from silently
teaching the value model hidden card identities.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

# --- versions ---------------------------------------------------------------

TRANSITION_SCHEMA_NAME = "jimbo.macro.transition"
TRANSITION_SCHEMA_VERSION = 5
SUPPORTED_TRANSITION_SCHEMA_VERSIONS = (5,)

OBSERVATION_SCHEMA_NAME = "jimbo.macro.observation"
OBSERVATION_SCHEMA_VERSION = 4
SUPPORTED_OBSERVATION_SCHEMA_VERSIONS = (2, 3, 4)

# Version of the deterministic observation feature layout in ``features.py``.
# Bump this whenever FEATURE_NAMES changes meaning or order.
FEATURE_VERSION = 3

# Observation v3 run setup vocabularies. The order matches
# ``balatro-types::DeckVariant`` and ``balatro-types::Stake`` exactly, and the
# canonical spelling is the Rust Debug variant name. The feature encoder also
# accepts lowercase, display ("Red Deck"), save-id ("b_red"), and ordinal
# spellings, but falls back to these defaults for missing or unknown values.
DECK_VARIANTS: tuple[str, ...] = (
    "Red",
    "Blue",
    "Yellow",
    "Green",
    "Black",
    "Magic",
    "Nebula",
    "Ghost",
    "Abandoned",
    "Checkered",
    "Zodiac",
    "Painted",
    "Anaglyph",
    "Plasma",
    "Erratic",
)
STAKE_VARIANTS: tuple[str, ...] = (
    "White",
    "Red",
    "Green",
    "Black",
    "Blue",
    "Purple",
    "Orange",
    "Gold",
)
DEFAULT_DECK = "Red"
DEFAULT_STAKE = "White"

# Run outcome reasons emitted by the Rust run controller.
END_REASON_WIN = "win"
END_REASON_LOSE = "lose"
END_REASON_STEP_CAP = "step_cap"
END_REASONS = frozenset({END_REASON_WIN, END_REASON_LOSE, END_REASON_STEP_CAP})

# The terminal ante distribution used by ``V_depth``. The Rust ``ante_end`` is
# normally 8; endless runs can go higher. Values are clamped into this range
# when labeled (``depth_label_exact`` records whether clamping happened). The
# range starts at ante 1 so early losses keep their real terminal ante instead
# of collapsing onto the first winning ante.
DEPTH_MIN_ANTE = 1
DEPTH_MAX_ANTE = 38
DEPTH_BINS = DEPTH_MAX_ANTE - DEPTH_MIN_ANTE + 1  # 38

# Class index for an ante is ``ante - DEPTH_INDEX_OFFSET``.
DEPTH_INDEX_OFFSET = 1


def ante_to_index(ante: int) -> int:
    """Map an ante to its depth class index (``ante - 1``)."""

    index = int(ante) - DEPTH_INDEX_OFFSET
    if not 0 <= index < DEPTH_BINS:
        raise ValueError(
            f"ante {ante} is outside [{DEPTH_MIN_ANTE}, {DEPTH_MAX_ANTE}]"
        )
    return index


def index_to_ante(index: int) -> int:
    """Map a depth class index back to an ante (``index + 1``)."""

    if not 0 <= index < DEPTH_BINS:
        raise ValueError(f"depth index {index} is outside [0, {DEPTH_BINS})")
    return DEPTH_INDEX_OFFSET + index


class SchemaError(ValueError):
    """Raised when a transition/observation record violates the contract."""


# --- dataclasses ------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """Validated ``jimbo.macro.observation`` v2/v3/v4 record.

    Scalar fields mirror the JSON. Nested entities stay as read-only mappings
    because the feature encoder only reads them; keeping them raw avoids a
    second, lossy model of the Rust structures. ``micro_context`` is ``None``
    for v2 records; ``deck`` and ``stake`` are ``None`` for v2 records;
    ``deck_cards`` is empty for v2/v3 records.
    """

    schema_version: int
    schema_name: str
    stage: str
    micro_context: Mapping[str, Any] | None
    deck: str | None
    stake: str | None
    ante: int
    ante_end: int
    round: int
    blind: str | None
    next_blind: str
    boss: str | None
    blind_target: float
    score: float
    log10p1_target: float
    log10p1_score: float
    score_ratio: float
    hands_left: int
    discards_left: int
    hands_per_round: int
    discards_per_round: int
    money: int
    debt: int
    interest_max: int
    interest_boundary_distance: int
    money_over_interest_cap: float
    reroll_cost: int
    free_rerolls: int
    deck_size: int
    draw_pile_size: int
    hand_count: int
    hand_size_limit: int
    discard_pile_size: int
    joker_slots: int
    consumable_slots: int
    hand_levels: tuple[Mapping[str, Any], ...]
    vouchers: tuple[str, ...]
    tags: tuple[str, ...]
    small_blind_tag: str
    big_blind_tag: str
    skips: int
    run_stats: Mapping[str, Any]
    jokers: tuple[Mapping[str, Any], ...]
    consumables: tuple[Mapping[str, Any], ...]
    negative_consumables: tuple[Mapping[str, Any], ...]
    shop: Mapping[str, Any]
    open_pack: Mapping[str, Any] | None
    deck_composition: Mapping[str, Any]
    deck_cards: tuple[Mapping[str, Any], ...]
    hand: tuple[Mapping[str, Any], ...]
    hidden_hand_count: int
    hidden_card_count: int
    hidden_joker_count: int
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class TransitionRecord:
    """Validated ``jimbo.macro.transition`` v5 record."""

    schema_version: int
    schema_name: str
    run_id: str
    seed: int
    step: int
    stage: str
    ante: int
    blind: str | None
    observation: Observation
    next_observation: Observation | None
    legal_actions: tuple[Mapping[str, Any], ...]
    legal_mask: tuple[int, ...]
    chosen_action_index: int | None
    chosen_action: Mapping[str, Any] | str | None
    exploratory: bool
    reward: float
    done: bool
    win: bool | None
    final_ante: int | None
    end_reason: str | None
    ante_cap: int | None
    won_game: bool | None
    micro: Mapping[str, Any] | None
    search: Mapping[str, Any] | None
    raw: Mapping[str, Any]


# --- primitive validation helpers ------------------------------------------


def _fail(path: str, message: str) -> None:
    raise SchemaError(f"{path}: {message}")


def _require(obj: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in obj:
        _fail(path, f"missing required key {key!r}")
    return obj[key]


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(path, f"expected object, got {type(value).__name__}")
    return value


def _require_sequence(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        _fail(path, f"expected array, got {type(value).__name__}")
    return value


def _require_str(value: Any, path: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        _fail(path, f"expected string, got {type(value).__name__}")
    if not allow_empty and not value:
        _fail(path, "must be a non-empty string")
    return value


def _require_int(value: Any, path: str, *, minimum: int | None = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, f"expected integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        _fail(path, f"must be >= {minimum}, got {value}")
    return value


def _require_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, f"expected finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        _fail(path, f"non-finite number {value!r}")
    return result


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, f"expected boolean, got {type(value).__name__}")
    return value


def _require_optional_str(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _require_str(value, path, allow_empty=False)


def _require_optional_int(value: Any, path: str, *, minimum: int = 0) -> int | None:
    if value is None:
        return None
    return _require_int(value, path, minimum=minimum)


def _require_optional_bool(value: Any, path: str) -> bool | None:
    if value is None:
        return None
    return _require_bool(value, path)


def _require_optional_float(value: Any, path: str) -> float | None:
    if value is None:
        return None
    return _require_float(value, path)


def _check_finite_tree(value: Any, path: str) -> None:
    """Reject NaN/Infinity anywhere in a decoded JSON value."""

    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(path, f"non-finite number {value!r}")
        return
    if isinstance(value, int):
        return
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                _fail(path, f"object key {key!r} is not a string")
            _check_finite_tree(child, f"{path}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            _check_finite_tree(child, f"{path}[{index}]")
        return
    _fail(path, f"unexpected JSON value type {type(value).__name__}")


# --- observation validation -------------------------------------------------


def _validate_stickers(stickers: Any, path: str) -> None:
    obj = _require_mapping(stickers, path)
    for key in ("eternal", "perishable", "rental"):
        _require_bool(_require(obj, key, path), f"{path}.{key}")


def _validate_card(card: Any, path: str) -> None:
    obj = _require_mapping(card, path)
    hidden = _require_bool(_require(obj, "hidden", path), f"{path}.hidden")
    _require_int(_require(obj, "position", path), f"{path}.position")
    _require_bool(_require(obj, "debuff", path), f"{path}.debuff")
    _require_int(_require(obj, "bonus_chips", path), f"{path}.bonus_chips", minimum=None)

    if hidden:
        # A hidden card must not leak any identity-bearing field.
        if _require(obj, "id", path) is not None:
            _fail(f"{path}.id", "hidden card leaked an id")
        for key in ("rank", "suit", "enhancement", "edition", "seal"):
            if _require(obj, key, path) is not None:
                _fail(f"{path}.{key}", "hidden card leaked an identity field")
        if obj.get("debuff") is not False:
            _fail(f"{path}.debuff", "hidden card must be debuffed=false")
        if obj.get("bonus_chips") != 0:
            _fail(f"{path}.bonus_chips", "hidden card must have bonus_chips=0")
        return

    _require_int(_require(obj, "id", path), f"{path}.id")
    if _require_optional_str(_require(obj, "rank", path), f"{path}.rank") is None:
        _fail(f"{path}.rank", "visible card is missing rank")
    if _require_optional_str(_require(obj, "suit", path), f"{path}.suit") is None:
        _fail(f"{path}.suit", "visible card is missing suit")
    for key in ("enhancement", "edition", "seal"):
        _require_optional_str(obj.get(key), f"{path}.{key}")


def _validate_joker(joker: Any, path: str) -> None:
    obj = _require_mapping(joker, path)
    hidden = _require_bool(_require(obj, "hidden", path), f"{path}.hidden")
    _require_int(_require(obj, "order", path), f"{path}.order")
    _require_str(_require(obj, "key", path), f"{path}.key", allow_empty=True)
    _require_str(_require(obj, "name", path), f"{path}.name", allow_empty=True)
    _require_str(_require(obj, "edition", path), f"{path}.edition", allow_empty=True)
    _require_str(_require(obj, "rarity", path), f"{path}.rarity", allow_empty=True)
    _validate_stickers(_require(obj, "stickers", path), f"{path}.stickers")
    _require_int(_require(obj, "sell_value", path), f"{path}.sell_value")
    _require_int(_require(obj, "cost", path), f"{path}.cost")

    state = _require(obj, "state", path)
    if hidden:
        if obj.get("key") != "hidden" or obj.get("name") != "hidden":
            _fail(path, "hidden Joker leaked key/name")
        if obj.get("edition") != "hidden" or obj.get("rarity") != "hidden":
            _fail(path, "hidden Joker leaked edition/rarity")
        if state is not None:
            _fail(f"{path}.state", "hidden Joker leaked state")
        if obj.get("cost") != 0 or obj.get("sell_value") != 0:
            _fail(path, "hidden Joker leaked cost/sell_value")
        return

    if state is not None:
        state_obj = _require_mapping(state, path)
        _require_float(_require(state_obj, "counter", path), f"{path}.counter")
        _require_float(_require(state_obj, "aux", path), f"{path}.aux")
        _require_int(
            _require(state_obj, "sell_bonus", path),
            f"{path}.sell_bonus",
        )
        _require_optional_str(state_obj.get("selector"), f"{path}.selector")


def _validate_consumable(consumable: Any, path: str) -> None:
    obj = _require_mapping(consumable, path)
    _require_int(_require(obj, "index", path), f"{path}.index")
    _require_str(_require(obj, "key", path), f"{path}.key")
    _require_str(_require(obj, "name", path), f"{path}.name")
    _require_str(_require(obj, "kind", path), f"{path}.kind")
    _require_int(_require(obj, "sell_value", path), f"{path}.sell_value")
    _require_int(_require(obj, "min_targets", path), f"{path}.min_targets")
    _require_int(_require(obj, "max_targets", path), f"{path}.max_targets")
    _require_bool(_require(obj, "negative", path), f"{path}.negative")


def _validate_shop(shop: Any, path: str) -> None:
    obj = _require_mapping(shop, path)
    for category in ("jokers", "consumables", "vouchers", "playing_cards", "packs"):
        offers = _require_sequence(_require(obj, category, path), f"{path}.{category}")
        for index, offer in enumerate(offers):
            offer_path = f"{path}.{category}[{index}]"
            offer_obj = _require_mapping(offer, offer_path)
            _require_int(_require(offer_obj, "index", offer_path), f"{offer_path}.index")
            _require_str(_require(offer_obj, "key", offer_path), f"{offer_path}.key")
            _require_str(_require(offer_obj, "name", offer_path), f"{offer_path}.name")
            _require_int(_require(offer_obj, "listed_cost", offer_path), f"{offer_path}.listed_cost")
            _require_int(
                _require(offer_obj, "effective_cost", offer_path),
                f"{offer_path}.effective_cost",
            )
            _require_bool(_require(offer_obj, "free", offer_path), f"{offer_path}.free")
            _require_bool(
                _require(offer_obj, "affordable", offer_path),
                f"{offer_path}.affordable",
            )
            details = _require_mapping(
                _require(offer_obj, "details", offer_path), f"{offer_path}.details"
            )
            kind = _require_str(_require(details, "kind", offer_path), f"{offer_path}.details.kind")
            if kind == "joker":
                _require_str(_require(details, "rarity", offer_path), f"{offer_path}.details.rarity")
                _require_str(_require(details, "edition", offer_path), f"{offer_path}.details.edition")
                _validate_stickers(
                    _require(details, "stickers", offer_path),
                    f"{offer_path}.details.stickers",
                )
            elif kind == "playing_card":
                _validate_card(
                    _require(details, "card", offer_path),
                    f"{offer_path}.details.card",
                )
            elif kind == "pack":
                _require_str(_require(details, "category", offer_path), f"{offer_path}.details.category")
                _require_str(_require(details, "size", offer_path), f"{offer_path}.details.size")
                _require_int(
                    _require(details, "picks_allowed", offer_path),
                    f"{offer_path}.details.picks_allowed",
                )
            elif kind == "consumable":
                _require_str(
                    _require(details, "consumable_kind", offer_path),
                    f"{offer_path}.details.consumable_kind",
                )
            elif kind == "voucher":
                _require_bool(_require(details, "owned", offer_path), f"{offer_path}.details.owned")
            else:
                _fail(f"{offer_path}.details.kind", f"unknown shop detail kind {kind!r}")


def _validate_open_pack(open_pack: Any, path: str) -> None:
    if open_pack is None:
        return
    obj = _require_mapping(open_pack, path)
    _require_str(_require(obj, "description", path), f"{path}.description", allow_empty=True)
    _require_int(_require(obj, "picks_remaining", path), f"{path}.picks_remaining")
    contents = _require_sequence(_require(obj, "contents", path), f"{path}.contents")
    for index, content in enumerate(contents):
        content_path = f"{path}.contents[{index}]"
        content_obj = _require_mapping(content, content_path)
        _require_int(_require(content_obj, "index", content_path), f"{content_path}.index")
        _require_str(_require(content_obj, "key", content_path), f"{content_path}.key")
        _require_str(_require(content_obj, "name", content_path), f"{content_path}.name")
        _require_str(_require(content_obj, "kind", content_path), f"{content_path}.kind")
        _require_int(
            _require(content_obj, "min_targets", content_path),
            f"{content_path}.min_targets",
        )
        _require_int(
            _require(content_obj, "max_targets", content_path),
            f"{content_path}.max_targets",
        )
        card = content_obj.get("card")
        if card is not None:
            _validate_card(card, f"{content_path}.card")


def _validate_deck_composition(comp: Any, path: str) -> None:
    obj = _require_mapping(comp, path)
    _require_int(_require(obj, "total", path), f"{path}.total")
    for key in ("by_rank", "by_suit", "by_enhancement", "by_edition", "by_seal"):
        counts = _require_mapping(_require(obj, key, path), f"{path}.{key}")
        for name, count in counts.items():
            _require_str(name, f"{path}.{key} key", allow_empty=False)
            _require_int(count, f"{path}.{key}.{name}")


_DECK_CARD_KEYS = frozenset(
    {"rank", "suit", "enhancement", "edition", "seal", "count"}
)
_DECK_CARD_FORBIDDEN_KEYS = frozenset({"id", "position", "order", "hidden"})


def _validate_deck_cards(
    cards: Any, composition_total: int, path: str
) -> tuple[Mapping[str, Any], ...]:
    """Validate the v4 per-card public deck multiset.

    Entries must be run-length encoded ``(rank, suit, enhancement, edition,
    seal, count)`` objects with no hidden-information fields. The sum of counts
    must match the aggregate ``deck_composition.total``.
    """

    items = _require_sequence(cards, path)
    total = 0
    for index, entry in enumerate(items):
        entry_path = f"{path}[{index}]"
        obj = _require_mapping(entry, entry_path)

        for key in sorted(_DECK_CARD_FORBIDDEN_KEYS):
            if key in obj:
                _fail(
                    f"{entry_path}.{key}",
                    "deck entries must not carry hidden-information fields",
                )

        keys = set(obj)
        missing = _DECK_CARD_KEYS - keys
        if missing:
            _fail(
                entry_path,
                f"missing required key(s) {sorted(missing)}",
            )
        extra = keys - _DECK_CARD_KEYS
        if extra:
            _fail(entry_path, f"unexpected key(s) {sorted(extra)}")

        _require_str(obj["rank"], f"{entry_path}.rank", allow_empty=False)
        _require_str(obj["suit"], f"{entry_path}.suit", allow_empty=False)
        for key in ("enhancement", "edition", "seal"):
            _require_str(obj[key], f"{entry_path}.{key}", allow_empty=True)
        total += _require_int(
            obj["count"], f"{entry_path}.count", minimum=1
        )

    if total != composition_total:
        _fail(
            path,
            f"deck card count total {total} does not match "
            f"deck_composition.total {composition_total}",
        )
    return tuple(items)


def _validate_run_stats(stats: Any, path: str) -> None:
    obj = _require_mapping(stats, path)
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
        _require_int(_require(obj, key, path), f"{path}.{key}")
    planets = _require_sequence(_require(obj, "planets_used", path), f"{path}.planets_used")
    for index, planet in enumerate(planets):
        _require_str(planet, f"{path}.planets_used[{index}]")


def _validate_micro_context(value: Any, path: str) -> Mapping[str, Any] | None:
    """Validate the optional v2 Micro survival-context block."""

    if value is None:
        return None
    obj = _require_mapping(value, path)

    last = obj.get("last_blind")
    if last is not None:
        last_path = f"{path}.last_blind"
        last_obj = _require_mapping(last, last_path)
        for key in ("p_clear", "expected_cash", "margin"):
            _require_optional_float(last_obj.get(key), f"{last_path}.{key}")
        if "cleared" in last_obj:
            _require_bool(last_obj["cleared"], f"{last_path}.cleared")
        _require_optional_int(last_obj.get("ante"), f"{last_path}.ante")
        _require_optional_str(last_obj.get("blind"), f"{last_path}.blind")

    current = obj.get("current_blind")
    if current is not None:
        current_path = f"{path}.current_blind"
        current_obj = _require_mapping(current, current_path)
        for key in ("p_clear", "expected_cash"):
            _require_optional_float(current_obj.get(key), f"{current_path}.{key}")

    return obj


def validate_observation(data: Any, *, path: str = "observation") -> Observation:
    """Validate and parse an observation object."""

    obj = _require_mapping(data, path)
    _check_finite_tree(obj, path)

    version = _require_int(_require(obj, "schema_version", path), f"{path}.schema_version")
    if version not in SUPPORTED_OBSERVATION_SCHEMA_VERSIONS:
        _fail(
            f"{path}.schema_version",
            f"expected one of {SUPPORTED_OBSERVATION_SCHEMA_VERSIONS}, got {version}",
        )
    name = _require_str(_require(obj, "schema_name", path), f"{path}.schema_name")
    if name != OBSERVATION_SCHEMA_NAME:
        _fail(f"{path}.schema_name", f"expected {OBSERVATION_SCHEMA_NAME!r}, got {name!r}")

    stage = _require_str(_require(obj, "stage", path), f"{path}.stage")
    micro_context = _validate_micro_context(obj.get("micro_context"), f"{path}.micro_context")

    # Run setup exists only from observation v3. Version 2 records ignore any
    # stray deck/stake keys and load with the Red/White defaults.
    if version >= 3:
        deck = _require_str(_require(obj, "deck", path), f"{path}.deck")
        stake = _require_str(_require(obj, "stake", path), f"{path}.stake")
    else:
        deck = None
        stake = None

    hand_levels = _require_sequence(_require(obj, "hand_levels", path), f"{path}.hand_levels")
    for index, level in enumerate(hand_levels):
        level_path = f"{path}.hand_levels[{index}]"
        level_obj = _require_mapping(level, level_path)
        _require_str(_require(level_obj, "rank", level_path), f"{level_path}.rank")
        _require_int(_require(level_obj, "level", level_path), f"{level_path}.level")
        _require_float(_require(level_obj, "chips", level_path), f"{level_path}.chips")
        _require_float(_require(level_obj, "mult", level_path), f"{level_path}.mult")
        _require_int(_require(level_obj, "plays", level_path), f"{level_path}.plays")

    vouchers = _require_sequence(_require(obj, "vouchers", path), f"{path}.vouchers")
    for index, voucher in enumerate(vouchers):
        _require_str(voucher, f"{path}.vouchers[{index}]")
    tags = _require_sequence(_require(obj, "tags", path), f"{path}.tags")
    for index, tag in enumerate(tags):
        _require_str(tag, f"{path}.tags[{index}]")

    _validate_run_stats(_require(obj, "run_stats", path), f"{path}.run_stats")

    jokers = _require_sequence(_require(obj, "jokers", path), f"{path}.jokers")
    for index, joker in enumerate(jokers):
        _validate_joker(joker, f"{path}.jokers[{index}]")
    for key in ("consumables", "negative_consumables"):
        consumables = _require_sequence(_require(obj, key, path), f"{path}.{key}")
        for index, consumable in enumerate(consumables):
            _validate_consumable(consumable, f"{path}.{key}[{index}]")

    _validate_shop(_require(obj, "shop", path), f"{path}.shop")
    _validate_open_pack(obj.get("open_pack"), f"{path}.open_pack")
    _validate_deck_composition(
        _require(obj, "deck_composition", path), f"{path}.deck_composition"
    )

    # The per-card public deck multiset exists only from observation v4.
    # Legacy v2/v3 records carry only the aggregate composition.
    if version >= 4:
        deck_cards = _validate_deck_cards(
            _require(obj, "deck_cards", path),
            obj["deck_composition"]["total"],
            f"{path}.deck_cards",
        )
    else:
        deck_cards = ()

    hand = _require_sequence(_require(obj, "hand", path), f"{path}.hand")
    for index, card in enumerate(hand):
        _validate_card(card, f"{path}.hand[{index}]")

    hidden_hand_count = _require_int(
        _require(obj, "hidden_hand_count", path), f"{path}.hidden_hand_count"
    )
    hidden_card_count = _require_int(
        _require(obj, "hidden_card_count", path), f"{path}.hidden_card_count"
    )
    hidden_joker_count = _require_int(
        _require(obj, "hidden_joker_count", path), f"{path}.hidden_joker_count"
    )
    hidden_in_hand = sum(1 for card in hand if card.get("hidden") is True)
    if hidden_hand_count != hidden_in_hand:
        _fail(
            f"{path}.hidden_hand_count",
            f"expected {hidden_in_hand} hidden hand cards, got {hidden_hand_count}",
        )
    if hidden_card_count < hidden_hand_count:
        _fail(
            f"{path}.hidden_card_count",
            "must be at least hidden_hand_count",
        )
    hidden_jokers = sum(1 for joker in jokers if joker.get("hidden") is True)
    if hidden_joker_count != hidden_jokers:
        _fail(
            f"{path}.hidden_joker_count",
            f"expected {hidden_jokers} hidden Jokers, got {hidden_joker_count}",
        )

    deck_size = _require_int(_require(obj, "deck_size", path), f"{path}.deck_size")
    composition = obj["deck_composition"]
    if composition["total"] > deck_size:
        _fail(
            f"{path}.deck_composition.total",
            f"known composition {composition['total']} exceeds deck_size {deck_size}",
        )

    return Observation(
        schema_version=version,
        schema_name=name,
        stage=stage,
        micro_context=micro_context,
        deck=deck,
        stake=stake,
        ante=_require_int(_require(obj, "ante", path), f"{path}.ante"),
        ante_end=_require_int(_require(obj, "ante_end", path), f"{path}.ante_end"),
        round=_require_int(_require(obj, "round", path), f"{path}.round"),
        blind=_require_optional_str(_require(obj, "blind", path), f"{path}.blind"),
        next_blind=_require_str(_require(obj, "next_blind", path), f"{path}.next_blind"),
        boss=_require_optional_str(_require(obj, "boss", path), f"{path}.boss"),
        blind_target=_require_float(_require(obj, "blind_target", path), f"{path}.blind_target"),
        score=_require_float(_require(obj, "score", path), f"{path}.score"),
        log10p1_target=_require_float(
            _require(obj, "log10p1_target", path), f"{path}.log10p1_target"
        ),
        log10p1_score=_require_float(
            _require(obj, "log10p1_score", path), f"{path}.log10p1_score"
        ),
        score_ratio=_require_float(_require(obj, "score_ratio", path), f"{path}.score_ratio"),
        hands_left=_require_int(_require(obj, "hands_left", path), f"{path}.hands_left"),
        discards_left=_require_int(
            _require(obj, "discards_left", path), f"{path}.discards_left"
        ),
        hands_per_round=_require_int(
            _require(obj, "hands_per_round", path), f"{path}.hands_per_round"
        ),
        discards_per_round=_require_int(
            _require(obj, "discards_per_round", path), f"{path}.discards_per_round"
        ),
        money=_require_int(_require(obj, "money", path), f"{path}.money"),
        debt=_require_int(_require(obj, "debt", path), f"{path}.debt"),
        interest_max=_require_int(
            _require(obj, "interest_max", path), f"{path}.interest_max"
        ),
        interest_boundary_distance=_require_int(
            _require(obj, "interest_boundary_distance", path),
            f"{path}.interest_boundary_distance",
        ),
        money_over_interest_cap=_require_float(
            _require(obj, "money_over_interest_cap", path),
            f"{path}.money_over_interest_cap",
        ),
        reroll_cost=_require_int(_require(obj, "reroll_cost", path), f"{path}.reroll_cost"),
        free_rerolls=_require_int(
            _require(obj, "free_rerolls", path), f"{path}.free_rerolls"
        ),
        deck_size=deck_size,
        draw_pile_size=_require_int(
            _require(obj, "draw_pile_size", path), f"{path}.draw_pile_size"
        ),
        hand_count=_require_int(_require(obj, "hand_count", path), f"{path}.hand_count"),
        hand_size_limit=_require_int(
            _require(obj, "hand_size_limit", path), f"{path}.hand_size_limit"
        ),
        discard_pile_size=_require_int(
            _require(obj, "discard_pile_size", path), f"{path}.discard_pile_size"
        ),
        joker_slots=_require_int(_require(obj, "joker_slots", path), f"{path}.joker_slots"),
        consumable_slots=_require_int(
            _require(obj, "consumable_slots", path), f"{path}.consumable_slots"
        ),
        hand_levels=tuple(hand_levels),
        vouchers=tuple(vouchers),
        tags=tuple(tags),
        small_blind_tag=_require_str(
            _require(obj, "small_blind_tag", path), f"{path}.small_blind_tag"
        ),
        big_blind_tag=_require_str(
            _require(obj, "big_blind_tag", path), f"{path}.big_blind_tag"
        ),
        skips=_require_int(_require(obj, "skips", path), f"{path}.skips"),
        run_stats=obj["run_stats"],
        jokers=tuple(jokers),
        consumables=tuple(obj["consumables"]),
        negative_consumables=tuple(obj["negative_consumables"]),
        shop=obj["shop"],
        open_pack=obj.get("open_pack"),
        deck_composition=obj["deck_composition"],
        deck_cards=deck_cards,
        hand=tuple(hand),
        hidden_hand_count=hidden_hand_count,
        hidden_card_count=hidden_card_count,
        hidden_joker_count=hidden_joker_count,
        raw=obj,
    )


# --- transition validation --------------------------------------------------


def _is_use_consumable_action(value: Any) -> bool:
    """True for a ``UseConsumable`` variant or a record wrapping one.

    The Rust enum is externally tagged: a bare action is
    ``{"UseConsumable": {"index": 0, "targets": [...]}}`` and a legal-action
    record wraps it under ``action``.
    """

    if not isinstance(value, Mapping):
        return False
    if "UseConsumable" in value:
        payload = value["UseConsumable"]
        if not isinstance(payload, Mapping):
            return False
        index = payload.get("index")
        targets = payload.get("targets")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            return False
        if not isinstance(targets, Sequence) or isinstance(
            targets, (str, bytes, bytearray)
        ):
            return False
        return all(
            isinstance(target, int) and not isinstance(target, bool) and target >= 0
            for target in targets
        )
    if "action" in value:
        return _is_use_consumable_action(value["action"])
    return False


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_blind_macro_action(value: Any) -> bool:
    """True for a macro action legal at the ``blind`` stage.

    The Rust enum is externally tagged. ``ContinueBlind`` is a unit variant, so
    it arrives as the bare string ``"ContinueBlind"`` (the explicit
    ``{"ContinueBlind": null}`` form is accepted too). ``SellJoker`` and
    ``SellConsumable`` carry a non-negative inventory index, and
    ``UseConsumable`` carries ``{"index": N, "targets": [...]}``. A
    legal-action record wraps any of these under ``action``.
    """

    if isinstance(value, str):
        return value == "ContinueBlind"
    if not isinstance(value, Mapping):
        return False
    if "action" in value:
        return is_blind_macro_action(value["action"])
    if "ContinueBlind" in value:
        return value["ContinueBlind"] in (None, {})
    if "SellJoker" in value:
        return _is_non_negative_int(value["SellJoker"])
    if "SellConsumable" in value:
        return _is_non_negative_int(value["SellConsumable"])
    if "UseConsumable" in value:
        return _is_use_consumable_action(value)
    return False


def _validate_legal_actions(actions: Any, legal_mask: Any, stage: str, path: str) -> None:
    items = _require_sequence(actions, f"{path}.legal_actions")
    mask = _require_sequence(legal_mask, f"{path}.legal_mask")
    if len(mask) != len(items):
        _fail(f"{path}.legal_mask", "length must match legal_actions")
    for index, bit in enumerate(mask):
        if bit not in (0, 1) or isinstance(bit, bool):
            _fail(f"{path}.legal_mask[{index}]", "mask entries must be 0 or 1")
        if bit != 1:
            _fail(f"{path}.legal_mask[{index}]", "encoder only emits an all-ones mask")

    for position, action in enumerate(items):
        action_path = f"{path}.legal_actions[{position}]"
        obj = _require_mapping(action, action_path)
        index = _require_int(_require(obj, "index", action_path), f"{action_path}.index")
        if index != position:
            _fail(f"{action_path}.index", f"expected {position}, got {index}")
        _require_str(_require(obj, "key", action_path), f"{action_path}.key")
        action = _require(obj, "action", action_path)
        if not isinstance(action, str):
            _require_mapping(action, f"{action_path}.action")

    if stage == "blind" and items:
        for position, action in enumerate(items):
            if not is_blind_macro_action(action):
                _fail(
                    f"{path}.legal_actions[{position}]",
                    "blind-stage legal actions must be SellJoker, "
                    "SellConsumable, UseConsumable, or ContinueBlind",
                )


def validate_transition(data: Any, *, path: str = "record") -> TransitionRecord:
    """Validate and parse one transition object."""

    obj = _require_mapping(data, path)
    _check_finite_tree(obj, path)

    version = _require_int(_require(obj, "schema_version", path), f"{path}.schema_version")
    if version not in SUPPORTED_TRANSITION_SCHEMA_VERSIONS:
        _fail(
            f"{path}.schema_version",
            f"expected one of {SUPPORTED_TRANSITION_SCHEMA_VERSIONS}, got {version}",
        )
    name = _require_str(_require(obj, "schema_name", path), f"{path}.schema_name")
    if name != TRANSITION_SCHEMA_NAME:
        _fail(f"{path}.schema_name", f"expected {TRANSITION_SCHEMA_NAME!r}, got {name!r}")

    run_id = _require_str(_require(obj, "run_id", path), f"{path}.run_id")
    seed = _require_int(_require(obj, "seed", path), f"{path}.seed")
    step = _require_int(_require(obj, "step", path), f"{path}.step")
    stage = _require_str(_require(obj, "stage", path), f"{path}.stage")
    ante = _require_int(_require(obj, "ante", path), f"{path}.ante")
    blind = _require_optional_str(_require(obj, "blind", path), f"{path}.blind")

    observation = validate_observation(
        _require(obj, "observation", path), path=f"{path}.observation"
    )
    if observation.stage != stage:
        _fail(f"{path}.stage", f"does not match observation.stage {observation.stage!r}")
    if observation.ante != ante:
        _fail(f"{path}.ante", f"does not match observation.ante {observation.ante}")

    next_raw = obj.get("next_observation")
    next_observation = None
    if next_raw is not None:
        next_observation = validate_observation(
            next_raw, path=f"{path}.next_observation"
        )

    legal_actions = tuple(_require_sequence(_require(obj, "legal_actions", path), f"{path}.legal_actions"))
    legal_mask = tuple(_require_sequence(_require(obj, "legal_mask", path), f"{path}.legal_mask"))
    _validate_legal_actions(legal_actions, legal_mask, stage, path)

    chosen_index = _require_optional_int(
        _require(obj, "chosen_action_index", path), f"{path}.chosen_action_index"
    )
    if chosen_index is not None and chosen_index >= len(legal_actions):
        _fail(
            f"{path}.chosen_action_index",
            f"{chosen_index} is outside 0..{len(legal_actions)}",
        )
    chosen_action = obj.get("chosen_action")
    if chosen_action is not None and not isinstance(chosen_action, str):
        _require_mapping(chosen_action, f"{path}.chosen_action")

    exploratory = _require_bool(_require(obj, "exploratory", path), f"{path}.exploratory")
    reward = _require_float(_require(obj, "reward", path), f"{path}.reward")
    done = _require_bool(_require(obj, "done", path), f"{path}.done")

    win_raw = _require(obj, "win", path)
    win = None if win_raw is None else _require_bool(win_raw, f"{path}.win")
    final_ante = _require_optional_int(_require(obj, "final_ante", path), f"{path}.final_ante")
    end_reason = _require_optional_str(
        _require(obj, "end_reason", path), f"{path}.end_reason"
    )
    ante_cap = _require_optional_int(obj.get("ante_cap"), f"{path}.ante_cap")
    won_game = _require_optional_bool(obj.get("won_game"), f"{path}.won_game")

    if done:
        if end_reason not in END_REASONS:
            _fail(f"{path}.end_reason", f"terminal record has invalid reason {end_reason!r}")
        if end_reason == END_REASON_WIN:
            if win is not True:
                _fail(f"{path}.win", "win terminal must have win=true")
            if final_ante is None:
                _fail(f"{path}.final_ante", "win terminal must set final_ante")
        elif end_reason == END_REASON_LOSE:
            if win is not False:
                _fail(f"{path}.win", "lose terminal must have win=false")
            if final_ante is None:
                _fail(f"{path}.final_ante", "lose terminal must set final_ante")
        else:  # step_cap
            if win is not None:
                _fail(f"{path}.win", "step_cap terminal must have win=null")
    else:
        if win is not None:
            _fail(f"{path}.win", "non-terminal record must have win=null")
        if final_ante is not None:
            _fail(f"{path}.final_ante", "non-terminal record must have final_ante=null")
        if end_reason is not None:
            _fail(f"{path}.end_reason", "non-terminal record must have end_reason=null")

    if done and next_observation is None and end_reason in (END_REASON_WIN, END_REASON_LOSE):
        _fail(f"{path}.next_observation", "real terminal step must carry a next_observation")

    micro = obj.get("micro")
    if micro is not None:
        _require_mapping(micro, f"{path}.micro")

    search = obj.get("search")
    if search is not None:
        _require_mapping(search, f"{path}.search")

    return TransitionRecord(
        schema_version=version,
        schema_name=name,
        run_id=run_id,
        seed=seed,
        step=step,
        stage=stage,
        ante=ante,
        blind=blind,
        observation=observation,
        next_observation=next_observation,
        legal_actions=legal_actions,
        legal_mask=legal_mask,
        chosen_action_index=chosen_index,
        chosen_action=chosen_action,
        exploratory=exploratory,
        reward=reward,
        done=done,
        win=win,
        final_ante=final_ante,
        end_reason=end_reason,
        ante_cap=ante_cap,
        won_game=won_game,
        micro=micro,
        search=search,
        raw=obj,
    )


# --- JSONL loading ----------------------------------------------------------


def iter_jsonl(path: str | Path, *, validate: bool = True) -> Iterator[TransitionRecord]:
    """Yield validated records from a JSONL file, with useful line errors."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not validate:
                obj = _require_mapping(data, f"{path}:{line_number}")
                yield obj  # type: ignore[misc]
                continue
            try:
                yield validate_transition(data, path=f"{path}:{line_number}")
            except SchemaError as exc:
                raise SchemaError(f"{path}:{line_number}: {exc}") from exc


def load_jsonl(path: str | Path, *, validate: bool = True) -> list[TransitionRecord]:
    """Load every non-blank line of one transition JSONL file."""

    return list(iter_jsonl(path, validate=validate))


__all__ = [
    "DEFAULT_DECK",
    "DEFAULT_STAKE",
    "DEPTH_BINS",
    "DEPTH_INDEX_OFFSET",
    "DEPTH_MAX_ANTE",
    "DEPTH_MIN_ANTE",
    "DECK_VARIANTS",
    "END_REASON_LOSE",
    "END_REASON_STEP_CAP",
    "END_REASON_WIN",
    "END_REASONS",
    "FEATURE_VERSION",
    "OBSERVATION_SCHEMA_NAME",
    "OBSERVATION_SCHEMA_VERSION",
    "STAKE_VARIANTS",
    "SUPPORTED_OBSERVATION_SCHEMA_VERSIONS",
    "Observation",
    "SchemaError",
    "TRANSITION_SCHEMA_NAME",
    "TRANSITION_SCHEMA_VERSION",
    "SUPPORTED_TRANSITION_SCHEMA_VERSIONS",
    "TransitionRecord",
    "ante_to_index",
    "index_to_ante",
    "is_blind_macro_action",
    "iter_jsonl",
    "load_jsonl",
    "validate_observation",
    "validate_transition",
]
