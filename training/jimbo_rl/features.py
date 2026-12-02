"""Deterministic, versioned observation encoder for the value model.

``encode_observation`` turns one ``jimbo.macro.observation`` v1, v2, or v3
object into a fixed-size ``list[float]``. The layout is data independent: the
same block and slot names are emitted for every observation, so ``FEATURE_DIM``
never changes with the contents of a run.

The v2 ``micro`` block appends eight phase-gated survival features:
last-blind ``p_clear``/expected cash/clear margin/cleared at macro stages, and
the current blind's ``p_clear``/expected cash while a blind is running. These
are belief-aware planner estimates, not hidden card identities or future draws.

The v3 ``setup`` block appends one-hot run identity at the very end of the
vector: 15 deck variants followed by 8 stakes. v1/v2 observations have no
setup fields and therefore encode the defaults Red deck / White stake.

Hidden-information contract
---------------------------
A hand card with ``hidden: true`` contributes its slot presence and hidden
flag, but every identity dimension (rank, suit, enhancement, edition, seal) is
zero. A hidden Joker contributes only its slot presence and hidden flag. The
encoder never reads ``id`` for any card, hidden or visible; card ids correlate
with deck creation order and are identity-bearing.

Every value is finite and clamped to ``[-FEATURE_CLAMP, FEATURE_CLAMP]``.
Unknown categorical values map to an explicit ``unknown`` bucket instead of
growing the vocabulary.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Iterable, Mapping, Sequence

from .schema import (
    DEFAULT_DECK,
    DEFAULT_STAKE,
    DECK_VARIANTS,
    FEATURE_VERSION,
    STAKE_VARIANTS,
    Observation,
)

FEATURE_CLAMP = 10.0

# --- fixed slot budgets -----------------------------------------------------
# These are capacity caps, not trainable parameters. Extra entities beyond the
# cap are summarized by the aggregate counters in their section (and ignored
# slot-wise), so the dimension never grows.
MAX_JOKERS = 8
MAX_CONSUMABLES = 6
MAX_HAND_CARDS = 8
MAX_OPEN_PACK_CONTENTS = 5

MAX_SHOP_JOKERS = 4
MAX_SHOP_CONSUMABLES = 4
MAX_SHOP_VOUCHERS = 2
MAX_SHOP_PLAYING_CARDS = 4
MAX_SHOP_PACKS = 4

JOKER_HASH_BUCKETS = 32
CONSUMABLE_HASH_BUCKETS = 24
OFFER_HASH_BUCKETS = 16
PACK_CONTENT_HASH_BUCKETS = 16
SELECTOR_HASH_BUCKETS = 8

# --- stable vocabularies ----------------------------------------------------
# Order is part of the feature schema. Append-only if changed; bump
# FEATURE_VERSION for any reorder or semantic change.

STAGES: tuple[str, ...] = (
    "pre_blind",
    "blind",
    "post_blind",
    "shop",
    "pack_open",
    "tarot_hand",
    "spectral_hand",
    "end",
)

BLINDS: tuple[str, ...] = ("small", "big", "boss", "none")
NEXT_BLINDS: tuple[str, ...] = ("small", "big", "boss", "none")

# ``MacroObservation.boss`` is the Rust Debug variant name, not the display
# name ("VioletVessel", not "Violet Vessel"). Keep that exact spelling.
BOSSES: tuple[str, ...] = (
    "Arm",
    "Club",
    "Eye",
    "Fish",
    "Flint",
    "Goad",
    "Head",
    "Hook",
    "House",
    "Manacle",
    "Mark",
    "Mouth",
    "Needle",
    "Ox",
    "Pillar",
    "Plant",
    "Psychic",
    "Serpent",
    "Tooth",
    "Wall",
    "Water",
    "Wheel",
    "Window",
    "AmberAcorn",
    "CeruleanBell",
    "CrimsonHeart",
    "VerdantLeaf",
    "VioletVessel",
    "none",
)

EDITIONS: tuple[str, ...] = ("base", "foil", "holographic", "polychrome", "negative")
RARITIES: tuple[str, ...] = ("common", "uncommon", "rare", "legendary")
ENHANCEMENTS: tuple[str, ...] = (
    "none",
    "bonus",
    "mult",
    "wild",
    "glass",
    "steel",
    "stone",
    "gold",
    "lucky",
)
SEALS: tuple[str, ...] = ("none", "gold", "red", "blue", "purple")
RANKS: tuple[str, ...] = (
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "jack",
    "queen",
    "king",
    "ace",
)
SUITS: tuple[str, ...] = ("spade", "club", "heart", "diamond")

HAND_RANKS: tuple[str, ...] = (
    "highcard",
    "pair",
    "twopair",
    "threeofakind",
    "straight",
    "flush",
    "fullhouse",
    "fourofakind",
    "straightflush",
    "fiveofakind",
    "flushhouse",
    "flushfive",
)

CONSUMABLE_KINDS: tuple[str, ...] = ("tarot", "planet", "spectral")
SHOP_KINDS: tuple[str, ...] = ("joker", "consumable", "voucher", "playing_card", "pack")
PACK_CATEGORIES: tuple[str, ...] = ("arcana", "buffoon", "celestial", "standard", "spectral")
PACK_SIZES: tuple[str, ...] = ("normal", "jumbo", "mega")
SELECTOR_KINDS: tuple[str, ...] = ("suit", "value", "rank_suit", "hand_rank", "none")

# Stages where the previous blind's feedback is relevant to the next macro
# decision. The current-blind estimate is only exposed while a blind runs.
MICRO_LAST_STAGES = frozenset({"pre_blind", "post_blind", "shop", "pack_open"})

# Base-game voucher and tag ids. These are stable save-file ids from
# balatro-rs; appending new ids keeps old checkpoints valid only with a feature
# version bump, so the list is frozen for FEATURE_VERSION 1.
VOUCHERS: tuple[str, ...] = (
    "v_antimatter",
    "v_blank",
    "v_clearance_sale",
    "v_crystal_ball",
    "v_directors_cut",
    "v_glow_up",
    "v_grabber",
    "v_hieroglyph",
    "v_hone",
    "v_illusion",
    "v_liquidation",
    "v_magic_trick",
    "v_money_tree",
    "v_nacho_tong",
    "v_observatory",
    "v_omen_globe",
    "v_overstock_norm",
    "v_overstock_plus",
    "v_paint_brush",
    "v_palette",
    "v_petroglyph",
    "v_planet_merchant",
    "v_planet_tycoon",
    "v_recyclomancy",
    "v_reroll_glut",
    "v_reroll_surplus",
    "v_retcon",
    "v_seed_money",
    "v_tarot_merchant",
    "v_tarot_tycoon",
    "v_telescope",
    "v_wasteful",
)

TAGS: tuple[str, ...] = (
    "tag_boss",
    "tag_buffoon",
    "tag_charm",
    "tag_coupon",
    "tag_double",
    "tag_d_six",
    "tag_economy",
    "tag_ethereal",
    "tag_foil",
    "tag_garbage",
    "tag_handy",
    "tag_holo",
    "tag_investment",
    "tag_juggle",
    "tag_meteor",
    "tag_negative",
    "tag_orbital",
    "tag_polychrome",
    "tag_rare",
    "tag_skip",
    "tag_standard",
    "tag_top_up",
    "tag_uncommon",
    "tag_voucher",
)


# --- helpers ----------------------------------------------------------------


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> tuple[Any, ...]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(value)
    return ()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Observation):
        return getattr(obj, key, default)
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return default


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


def _scaled(value: Any, scale: float = 1.0) -> float:
    result = _finite(value)
    if scale and scale != 1.0:
        result /= scale
    return max(-FEATURE_CLAMP, min(FEATURE_CLAMP, result))


def _log_scaled(value: Any, scale: float = 5.0) -> float:
    count = max(0.0, _finite(value))
    return max(0.0, min(FEATURE_CLAMP, math.log10(1.0 + count) / scale))


def _ratio(numerator: Any, denominator: Any, default: float = 0.0) -> float:
    num = _finite(numerator)
    den = _finite(denominator)
    if den <= 0.0:
        return default
    return max(0.0, min(1.0, num / den))


def _clamp01(value: Any) -> float:
    return max(0.0, min(1.0, _finite(value)))


def _log10p1(value: Any) -> float:
    """``log10(1 + max(0, x))``, already inside ``FEATURE_CLAMP``."""

    return max(0.0, min(FEATURE_CLAMP, math.log10(1.0 + max(0.0, _finite(value)))))


def _stable_bucket(namespace: str, key: Any, buckets: int) -> int:
    payload = f"{namespace}\x1f{_key(key)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") % buckets


def _setup_aliases(vocab: Sequence[str], suffix: str) -> dict[str, str]:
    """Map normalized spellings of a setup value to its canonical name."""

    aliases: dict[str, str] = {}
    for index, item in enumerate(vocab):
        key = item.lower()
        aliases[key] = item
        aliases[f"{key} {suffix}"] = item
        aliases[str(index)] = item
    return aliases


# The Rust side may emit the Debug variant name ("Red"), a lowercase name,
# the display name ("Red Deck"), the save id ("b_red"), or an ordinal. Accept
# all of them so a format change cannot silently collapse every run to Red.
_DECK_ALIASES: dict[str, str] = {
    **_setup_aliases(DECK_VARIANTS, "deck"),
    **{f"b_{item.lower()}": item for item in DECK_VARIANTS},
}
_STAKE_ALIASES: dict[str, str] = _setup_aliases(STAKE_VARIANTS, "stake")


def _resolve_setup(value: Any, aliases: Mapping[str, str], default: str) -> str:
    """Return a canonical setup value, defaulting missing/unknown input."""

    key = _key(value)
    if not key:
        return default
    return aliases.get(key, default)


class _Builder:
    """Appends values and names in lockstep so the manifest cannot drift."""

    __slots__ = ("values", "names")

    def __init__(self) -> None:
        self.values: list[float] = []
        self.names: list[str] = []

    def _add(self, name: str, value: float) -> None:
        if not math.isfinite(value):
            value = 0.0
        self.names.append(name)
        self.values.append(max(-FEATURE_CLAMP, min(FEATURE_CLAMP, value)))

    def scalar(self, name: str, value: Any, *, scale: float = 1.0) -> None:
        self._add(name, _scaled(value, scale))

    def log_count(self, name: str, value: Any, *, scale: float = 5.0) -> None:
        self._add(name, _log_scaled(value, scale))

    def log10p1(self, name: str, value: Any) -> None:
        self._add(name, _log10p1(value))

    def ratio(self, name: str, numerator: Any, denominator: Any, *, default: float = 0.0) -> None:
        self._add(name, _ratio(numerator, denominator, default))

    def zeros(self, prefix: str, width: int) -> None:
        for index in range(width):
            self._add(f"{prefix}[{index}]", 0.0)

    def one_hot(self, prefix: str, value: str, vocab: Sequence[str]) -> None:
        """One-hot an already-normalized vocab member; no unknown bucket."""

        for item in vocab:
            self._add(f"{prefix}[{item}]", 1.0 if item == value else 0.0)

    def categorical(
        self,
        prefix: str,
        value: Any,
        vocab: Sequence[str],
        *,
        active: bool = True,
        unknown: bool = True,
    ) -> None:
        if not active:
            for item in vocab:
                self._add(f"{prefix}[{item}]", 0.0)
            if unknown:
                self._add(f"{prefix}[unknown]", 0.0)
            return
        hit = _key(value) in vocab
        target = _key(value)
        for item in vocab:
            self._add(f"{prefix}[{item}]", 1.0 if hit and item == target else 0.0)
        if unknown:
            self._add(f"{prefix}[unknown]", 0.0 if hit else 1.0)

    def multi_hot(
        self,
        prefix: str,
        values: Iterable[Any],
        vocab: Sequence[str],
    ) -> None:
        present = {_key(value) for value in values if _key(value)}
        for item in vocab:
            self._add(f"{prefix}[{item}]", 1.0 if item in present else 0.0)
        unknown = present.difference(vocab)
        self._add(f"{prefix}[unknown]", 1.0 if unknown else 0.0)

    def identity(
        self,
        prefix: str,
        key: Any,
        buckets: int,
        *,
        active: bool = True,
    ) -> None:
        bucket = _stable_bucket(prefix, key, buckets) if active else -1
        for index in range(buckets):
            self._add(f"{prefix}[{index}]", 1.0 if index == bucket else 0.0)


# --- entity encoders --------------------------------------------------------


def _encode_card_identity(
    builder: _Builder,
    prefix: str,
    card: Any,
    *,
    active: bool,
) -> None:
    """Encode a playing card's visible identity. Hidden cards write zeros."""

    builder.categorical(prefix + "/rank", _get(card, "rank"), RANKS, active=active)
    builder.categorical(prefix + "/suit", _get(card, "suit"), SUITS, active=active)
    builder.categorical(
        prefix + "/enhancement",
        _get(card, "enhancement"),
        ENHANCEMENTS,
        active=active,
    )
    builder.categorical(
        prefix + "/edition", _get(card, "edition"), EDITIONS, active=active
    )
    builder.categorical(prefix + "/seal", _get(card, "seal"), SEALS, active=active)
    builder.scalar(prefix + "/debuff", _get(card, "debuff", False) if active else 0)
    builder.log_count(
        prefix + "/bonus_chips", _get(card, "bonus_chips", 0) if active else 0
    )


def _encode_joker(builder: _Builder, prefix: str, joker: Any) -> None:
    present = joker is not None and bool(_mapping(joker))
    builder.scalar(prefix + "/present", 1 if present else 0)
    hidden = bool(_get(joker, "hidden", False)) if present else False
    active = present and not hidden

    builder.scalar(prefix + "/hidden", 1 if hidden else 0)
    builder.identity(prefix + "/identity", _get(joker, "key", ""), JOKER_HASH_BUCKETS, active=active)
    builder.categorical(prefix + "/edition", _get(joker, "edition"), EDITIONS, active=active)
    stickers = _mapping(_get(joker, "stickers", {}))
    for sticker in ("eternal", "perishable", "rental"):
        builder.scalar(
            prefix + f"/sticker/{sticker}",
            stickers.get(sticker, False) if active else 0,
        )
    builder.categorical(prefix + "/rarity", _get(joker, "rarity"), RARITIES, active=active)

    state = _mapping(_get(joker, "state", {}))
    builder.log_count(prefix + "/state/counter", state.get("counter", 0) if active else 0)
    builder.scalar(prefix + "/state/aux", state.get("aux", 0) if active else 0, scale=25.0)
    builder.log_count(prefix + "/state/sell_bonus", state.get("sell_bonus", 0) if active else 0)
    selector = state.get("selector") if active else None
    selector_kind = _key(selector).split(":", 1)[0] if selector else "none"
    builder.categorical(
        prefix + "/state/selector_kind",
        selector_kind,
        SELECTOR_KINDS,
        active=bool(selector),
    )
    builder.identity(
        prefix + "/state/selector",
        selector or "",
        SELECTOR_HASH_BUCKETS,
        active=bool(selector),
    )

    builder.log_count(prefix + "/sell_value", _get(joker, "sell_value", 0) if active else 0)
    builder.log_count(prefix + "/cost", _get(joker, "cost", 0) if active else 0)


def _encode_consumable(builder: _Builder, prefix: str, consumable: Any) -> None:
    present = consumable is not None and bool(_mapping(consumable))
    builder.scalar(prefix + "/present", 1 if present else 0)
    builder.scalar(prefix + "/negative", _get(consumable, "negative", False) if present else 0)
    builder.identity(
        prefix + "/identity",
        _get(consumable, "key", ""),
        CONSUMABLE_HASH_BUCKETS,
        active=present,
    )
    builder.categorical(
        prefix + "/kind", _get(consumable, "kind"), CONSUMABLE_KINDS, active=present
    )
    builder.log_count(prefix + "/sell_value", _get(consumable, "sell_value", 0) if present else 0)
    builder.scalar(prefix + "/min_targets", _get(consumable, "min_targets", 0) if present else 0, scale=2.0)
    builder.scalar(prefix + "/max_targets", _get(consumable, "max_targets", 0) if present else 0, scale=2.0)


def _encode_offer(
    builder: _Builder,
    prefix: str,
    offer: Any,
    *,
    slot_kind: str,
) -> None:
    """Encode one shop offer slot. ``slot_kind`` fixes the per-category layout."""

    present = offer is not None and bool(_mapping(offer))
    builder.scalar(prefix + "/present", 1 if present else 0)
    details = _mapping(_get(offer, "details", {})) if present else {}

    builder.scalar(
        prefix + "/listed_cost", _get(offer, "listed_cost", 0) if present else 0, scale=20.0
    )
    builder.scalar(
        prefix + "/effective_cost",
        _get(offer, "effective_cost", 0) if present else 0,
        scale=20.0,
    )
    builder.scalar(prefix + "/free", _get(offer, "free", False) if present else 0)
    builder.scalar(
        prefix + "/affordable", _get(offer, "affordable", False) if present else 0
    )
    builder.identity(
        prefix + "/identity",
        _get(offer, "key", ""),
        OFFER_HASH_BUCKETS,
        active=present,
    )
    builder.categorical(
        prefix + "/kind", _get(details, "kind"), SHOP_KINDS, active=present
    )

    if slot_kind == "joker":
        builder.categorical(
            prefix + "/edition", _get(details, "edition"), EDITIONS, active=present
        )
        stickers = _mapping(_get(details, "stickers", {}))
        for sticker in ("eternal", "perishable", "rental"):
            builder.scalar(
                prefix + f"/sticker/{sticker}",
                stickers.get(sticker, False) if present else 0,
            )
        builder.categorical(
            prefix + "/rarity", _get(details, "rarity"), RARITIES, active=present
        )
        state = _mapping(_get(details, "state", {}))
        builder.log_count(prefix + "/state/counter", state.get("counter", 0) if present else 0)
        builder.scalar(prefix + "/state/aux", state.get("aux", 0) if present else 0, scale=25.0)
    elif slot_kind == "consumable":
        builder.categorical(
            prefix + "/consumable_kind",
            _get(details, "consumable_kind"),
            CONSUMABLE_KINDS,
            active=present,
        )
        builder.scalar(
            prefix + "/min_targets", _get(details, "min_targets", 0) if present else 0, scale=2.0
        )
        builder.scalar(
            prefix + "/max_targets", _get(details, "max_targets", 0) if present else 0, scale=2.0
        )
    elif slot_kind == "voucher":
        builder.scalar(prefix + "/owned", _get(details, "owned", False) if present else 0)
    elif slot_kind == "playing_card":
        card = _get(details, "card")
        _encode_card_identity(
            builder,
            prefix + "/card",
            card,
            active=present and card is not None,
        )
    elif slot_kind == "pack":
        builder.categorical(
            prefix + "/category", _get(details, "category"), PACK_CATEGORIES, active=present
        )
        builder.categorical(
            prefix + "/size", _get(details, "size"), PACK_SIZES, active=present
        )
        builder.scalar(
            prefix + "/picks_allowed",
            _get(details, "picks_allowed", 0) if present else 0,
            scale=3.0,
        )
    else:  # pragma: no cover - internal invariant
        raise ValueError(f"unknown shop slot kind {slot_kind!r}")


def _encode_open_pack(builder: _Builder, open_pack: Any) -> None:
    present = open_pack is not None and bool(_mapping(open_pack))
    contents = _sequence(_get(open_pack, "contents", ())) if present else ()
    builder.scalar("open_pack/present", 1 if present else 0)
    builder.scalar(
        "open_pack/picks_remaining",
        _get(open_pack, "picks_remaining", 0) if present else 0,
        scale=3.0,
    )
    builder.log_count("open_pack/content_count", len(contents))

    # Aggregate content-kind counts (bounded, independent of slot overflow).
    kind_counts: dict[str, int] = {}
    for content in contents:
        kind = _key(_get(content, "kind"))
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    builder.multi_hot("open_pack/kinds", kind_counts.keys(), CONSUMABLE_KINDS + ("joker", "card"))
    for kind in CONSUMABLE_KINDS + ("joker", "card"):
        builder.log_count(f"open_pack/kind_count[{kind}]", kind_counts.get(kind, 0))

    for slot in range(MAX_OPEN_PACK_CONTENTS):
        prefix = f"open_pack/slots/{slot}"
        content = contents[slot] if slot < len(contents) else None
        slot_present = content is not None
        builder.scalar(prefix + "/present", 1 if slot_present else 0)
        builder.categorical(
            prefix + "/kind",
            _get(content, "kind"),
            CONSUMABLE_KINDS + ("joker", "card"),
            active=slot_present,
        )
        builder.identity(
            prefix + "/identity",
            _get(content, "key", ""),
            PACK_CONTENT_HASH_BUCKETS,
            active=slot_present,
        )
        builder.scalar(
            prefix + "/min_targets",
            _get(content, "min_targets", 0) if slot_present else 0,
            scale=2.0,
        )
        builder.scalar(
            prefix + "/max_targets",
            _get(content, "max_targets", 0) if slot_present else 0,
            scale=2.0,
        )
        card = _get(content, "card")
        _encode_card_identity(
            builder,
            prefix + "/card",
            card,
            active=slot_present and card is not None,
        )


def _encode_deck(builder: _Builder, composition: Any, deck_size: Any) -> None:
    composition = _mapping(composition)
    total = _finite(_get(composition, "total", 0))
    builder.log_count("deck/total", total)
    builder.ratio("deck/known_fraction", total, deck_size)
    builder.log_count("deck/hidden_estimate", max(0.0, _finite(deck_size) - total))

    by_rank = _mapping(_get(composition, "by_rank", {}))
    known_rank = 0.0
    for rank in RANKS:
        count = _finite(by_rank.get(rank, 0))
        known_rank += count
        builder.ratio(f"deck/rank[{rank}]/fraction", count, total)
        builder.log_count(f"deck/rank[{rank}]/count", count)
    builder.log_count("deck/rank_other", max(0.0, total - known_rank))

    by_suit = _mapping(_get(composition, "by_suit", {}))
    known_suit = 0.0
    for suit in SUITS:
        count = _finite(by_suit.get(suit, 0))
        known_suit += count
        builder.ratio(f"deck/suit[{suit}]/fraction", count, total)
        builder.log_count(f"deck/suit[{suit}]/count", count)
    builder.log_count("deck/suit_other", max(0.0, total - known_suit))

    for field, vocab in (
        ("by_enhancement", ENHANCEMENTS),
        ("by_edition", EDITIONS),
        ("by_seal", SEALS),
    ):
        counts = _mapping(_get(composition, field, {}))
        for item in vocab:
            builder.ratio(f"deck/{field}[{item}]", counts.get(item, 0), total)
        builder.ratio(
            f"deck/{field}[other]",
            max(0.0, total - sum(_finite(v) for v in counts.values())),
            total,
        )


def _encode_micro_context(builder: _Builder, obs: Any) -> None:
    """Encode the phase-gated v2 Micro survival block.

    The Rust encoder already gates by stage; this repeats the gate so an
    older/malformed record cannot mix a past blind's outcome into a running
    blind (or vice versa). Absent or out-of-phase context emits zeros with
    ``present=0``.
    """

    stage = _key(_get(obs, "stage"))
    context = _mapping(_get(obs, "micro_context"))
    last = (
        _mapping(context.get("last_blind"))
        if stage in MICRO_LAST_STAGES
        else {}
    )
    current = _mapping(context.get("current_blind")) if stage == "blind" else {}

    builder.scalar("micro/last/present", 1 if last else 0)
    builder.scalar("micro/last/p_clear", _clamp01(last.get("p_clear")) if last else 0.0)
    builder.log10p1(
        "micro/last/expected_cash_log10p1",
        last.get("expected_cash", 0) if last else 0,
    )
    builder.log10p1(
        "micro/last/margin_log10p1", last.get("margin", 0) if last else 0
    )
    builder.scalar("micro/last/cleared", last.get("cleared", False) if last else 0)

    builder.scalar("micro/current/present", 1 if current else 0)
    builder.scalar(
        "micro/current/p_clear", _clamp01(current.get("p_clear")) if current else 0.0
    )
    builder.log10p1(
        "micro/current/expected_cash_log10p1",
        current.get("expected_cash", 0) if current else 0,
    )


def _encode_run_setup(builder: _Builder, obs: Any) -> None:
    """Encode the v3 deck/stake one-hots.

    v1/v2 observations have no setup fields, so missing values fall back to
    Red/White. Unknown values use the same fallback instead of growing the
    vocabulary, which keeps ``FEATURE_DIM`` fixed.
    """

    deck = _resolve_setup(_get(obs, "deck"), _DECK_ALIASES, DEFAULT_DECK)
    stake = _resolve_setup(_get(obs, "stake"), _STAKE_ALIASES, DEFAULT_STAKE)
    builder.one_hot("setup/deck", deck, DECK_VARIANTS)
    builder.one_hot("setup/stake", stake, STAKE_VARIANTS)


# --- main encoder -----------------------------------------------------------


def _encode(obs: Any) -> _Builder:
    builder = _Builder()

    # --- global state ---------------------------------------------------
    builder.categorical("global/stage", _get(obs, "stage"), STAGES)
    builder.categorical("global/blind", _get(obs, "blind", "none") or "none", BLINDS)
    builder.categorical(
        "global/next_blind", _get(obs, "next_blind", "none") or "none", NEXT_BLINDS
    )
    builder.categorical("global/boss", _get(obs, "boss", "none") or "none", BOSSES)

    ante = _get(obs, "ante", 0)
    ante_end = _get(obs, "ante_end", 0)
    builder.scalar("global/ante", ante, scale=10.0)
    builder.log_count("global/ante_log", ante, scale=5.0)
    builder.scalar("global/ante_end", ante_end, scale=38.0)
    builder.ratio("global/ante_progress", ante, ante_end)
    builder.log_count("global/round", _get(obs, "round", 0))

    builder.log_count("global/blind_target_log", _get(obs, "log10p1_target", 0), scale=10.0)
    builder.log_count("global/score_log", _get(obs, "log10p1_score", 0), scale=10.0)
    builder.scalar(
        "global/log10p1_target", _get(obs, "log10p1_target", 0), scale=10.0
    )
    builder.scalar("global/log10p1_score", _get(obs, "log10p1_score", 0), scale=10.0)
    builder.scalar("global/score_ratio", _get(obs, "score_ratio", 0))

    hands_per_round = _get(obs, "hands_per_round", 0)
    discards_per_round = _get(obs, "discards_per_round", 0)
    builder.ratio("global/hands_left_ratio", _get(obs, "hands_left", 0), hands_per_round)
    builder.ratio(
        "global/discards_left_ratio", _get(obs, "discards_left", 0), discards_per_round
    )
    builder.log_count("global/hands_left", _get(obs, "hands_left", 0))
    builder.log_count("global/discards_left", _get(obs, "discards_left", 0))

    builder.log_count("global/money", _get(obs, "money", 0))
    builder.log_count("global/debt", _get(obs, "debt", 0))
    builder.scalar("global/interest_max", _get(obs, "interest_max", 0), scale=10.0)
    builder.scalar(
        "global/interest_boundary_distance",
        _get(obs, "interest_boundary_distance", 0),
        scale=5.0,
    )
    builder.scalar("global/money_over_interest_cap", _get(obs, "money_over_interest_cap", 0))
    builder.log_count("global/reroll_cost", _get(obs, "reroll_cost", 0))
    builder.log_count("global/free_rerolls", _get(obs, "free_rerolls", 0))

    builder.log_count("global/deck_size", _get(obs, "deck_size", 0))
    builder.log_count("global/draw_pile_size", _get(obs, "draw_pile_size", 0))
    builder.log_count("global/discard_pile_size", _get(obs, "discard_pile_size", 0))
    builder.ratio("global/hand_count_ratio", _get(obs, "hand_count", 0), _get(obs, "hand_size_limit", 0))
    builder.scalar("global/hand_size_limit", _get(obs, "hand_size_limit", 0), scale=10.0)
    builder.scalar("global/joker_slots", _get(obs, "joker_slots", 0), scale=10.0)
    builder.scalar("global/consumable_slots", _get(obs, "consumable_slots", 0), scale=5.0)

    stats = _mapping(_get(obs, "run_stats", {}))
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
        builder.log_count(f"global/run_stats/{key}", stats.get(key, 0))
    planets_used = _sequence(stats.get("planets_used", ()))
    builder.log_count("global/run_stats/planets_used", len(planets_used))
    builder.scalar("global/skips", _get(obs, "skips", 0), scale=10.0)

    # --- hand levels ----------------------------------------------------
    level_map: dict[str, Any] = {}
    for level in _sequence(_get(obs, "hand_levels", ())):
        level_map[_key(_get(level, "rank"))] = level
    for rank in HAND_RANKS:
        level = _mapping(level_map.get(rank, {}))
        prefix = f"hand_levels/{rank}"
        builder.scalar(prefix + "/level", level.get("level", 0), scale=10.0)
        builder.log_count(prefix + "/chips", level.get("chips", 0), scale=100.0)
        builder.log_count(prefix + "/mult", level.get("mult", 0), scale=20.0)
        builder.log_count(prefix + "/plays", level.get("plays", 0))

    # --- vouchers / tags ------------------------------------------------
    builder.multi_hot("vouchers", _sequence(_get(obs, "vouchers", ())), VOUCHERS)
    tag_values = list(_sequence(_get(obs, "tags", ())))
    for key in ("small_blind_tag", "big_blind_tag"):
        value = _get(obs, key)
        if value:
            tag_values.append(value)
    builder.multi_hot("tags", tag_values, TAGS)

    # --- Jokers ---------------------------------------------------------
    jokers = _sequence(_get(obs, "jokers", ()))
    builder.log_count("jokers/total", len(jokers))
    builder.scalar("jokers/hidden_total", _get(obs, "hidden_joker_count", 0), scale=5.0)
    for slot in range(MAX_JOKERS):
        _encode_joker(builder, f"jokers/slots/{slot}", jokers[slot] if slot < len(jokers) else None)

    # --- consumables ----------------------------------------------------
    normal = list(_sequence(_get(obs, "consumables", ())))
    negative = list(_sequence(_get(obs, "negative_consumables", ())))
    consumables = normal + negative
    builder.log_count("consumables/total", len(consumables))
    for slot in range(MAX_CONSUMABLES):
        _encode_consumable(
            builder,
            f"consumables/slots/{slot}",
            consumables[slot] if slot < len(consumables) else None,
        )

    # --- shop -----------------------------------------------------------
    shop = _mapping(_get(obs, "shop", {}))
    catalog_specs = (
        ("jokers", MAX_SHOP_JOKERS, "joker"),
        ("consumables", MAX_SHOP_CONSUMABLES, "consumable"),
        ("vouchers", MAX_SHOP_VOUCHERS, "voucher"),
        ("playing_cards", MAX_SHOP_PLAYING_CARDS, "playing_card"),
        ("packs", MAX_SHOP_PACKS, "pack"),
    )
    builder.log_count("shop/offer_count", sum(len(_sequence(shop.get(key, ()))) for key, _, _ in catalog_specs))
    for catalog, slots, slot_kind in catalog_specs:
        offers = _sequence(shop.get(catalog, ()))
        builder.log_count(f"shop/{catalog}/count", len(offers))
        builder.log_count(
            f"shop/{catalog}/affordable_count",
            sum(1 for offer in offers if _get(offer, "affordable", False)),
        )
        for slot in range(slots):
            _encode_offer(
                builder,
                f"shop/{catalog}/{slot}",
                offers[slot] if slot < len(offers) else None,
                slot_kind=slot_kind,
            )

    # --- open pack ------------------------------------------------------
    _encode_open_pack(builder, _get(obs, "open_pack"))

    # --- deck composition ----------------------------------------------
    _encode_deck(
        builder,
        _get(obs, "deck_composition", {}),
        _get(obs, "deck_size", 0),
    )

    # --- hand -----------------------------------------------------------
    hand = _sequence(_get(obs, "hand", ()))
    builder.log_count("hand/count", _get(obs, "hand_count", len(hand)))
    builder.log_count("hand/visible_count", sum(1 for card in hand if not _get(card, "hidden", False)))
    builder.log_count("hand/hidden_count", _get(obs, "hidden_hand_count", 0))
    builder.log_count("hand/hidden_card_count", _get(obs, "hidden_card_count", 0))
    for slot in range(MAX_HAND_CARDS):
        prefix = f"hand/slots/{slot}"
        card = hand[slot] if slot < len(hand) else None
        present = card is not None
        hidden = bool(_get(card, "hidden", False)) if present else False
        builder.scalar(prefix + "/present", 1 if present else 0)
        builder.scalar(prefix + "/hidden", 1 if hidden else 0)
        builder.scalar(prefix + "/identity_known", 1 if present and not hidden else 0)
        _encode_card_identity(builder, prefix + "/card", card, active=present and not hidden)

    # --- Micro survival context (v2) ------------------------------------
    _encode_micro_context(builder, obs)

    # --- run setup (v3, appended last) ----------------------------------
    _encode_run_setup(builder, obs)

    return builder


# Build the manifest once from the encoder itself on an empty observation.
# Every loop above is over fixed batches, so names are data independent.
_EMPTY_OBSERVATION: dict[str, Any] = {
    "schema_version": 3,
    "schema_name": "jimbo.macro.observation",
    "stage": "shop",
    "micro_context": {},
    "deck": DEFAULT_DECK,
    "stake": DEFAULT_STAKE,
    "ante": 1,
    "ante_end": 8,
    "round": 0,
    "blind": None,
    "next_blind": "small",
    "boss": None,
    "blind_target": 0.0,
    "score": 0.0,
    "log10p1_target": 0.0,
    "log10p1_score": 0.0,
    "score_ratio": 0.0,
    "hands_left": 0,
    "discards_left": 0,
    "hands_per_round": 0,
    "discards_per_round": 0,
    "money": 0,
    "debt": 0,
    "interest_max": 1,
    "interest_boundary_distance": 5,
    "money_over_interest_cap": 0.0,
    "reroll_cost": 0,
    "free_rerolls": 0,
    "deck_size": 0,
    "draw_pile_size": 0,
    "hand_count": 0,
    "hand_size_limit": 0,
    "discard_pile_size": 0,
    "joker_slots": 0,
    "consumable_slots": 0,
    "hand_levels": (),
    "vouchers": (),
    "tags": (),
    "small_blind_tag": "",
    "big_blind_tag": "",
    "skips": 0,
    "run_stats": {},
    "jokers": (),
    "consumables": (),
    "negative_consumables": (),
    "shop": {},
    "open_pack": None,
    "deck_composition": {},
    "hand": (),
    "hidden_hand_count": 0,
    "hidden_card_count": 0,
    "hidden_joker_count": 0,
}


def _build_manifest() -> tuple[tuple[str, ...], dict[str, slice]]:
    builder = _encode(_EMPTY_OBSERVATION)
    names = tuple(builder.names)
    slices: dict[str, slice] = {}
    start = 0
    current: str | None = None
    for index, name in enumerate(names):
        section = name.split("/", 1)[0].split("[", 1)[0]
        if section != current:
            if current is not None:
                slices[current] = slice(start, index)
            current = section
            start = index
    if current is not None:
        slices[current] = slice(start, len(names))
    return names, slices


FEATURE_NAMES, FEATURE_SLICES = _build_manifest()
FEATURE_DIM = len(FEATURE_NAMES)
FEATURE_MANIFEST: dict[str, Any] = {
    "feature_version": FEATURE_VERSION,
    "feature_dim": FEATURE_DIM,
    "slices": {name: (span.start, span.stop) for name, span in FEATURE_SLICES.items()},
    "max_jokers": MAX_JOKERS,
    "max_consumables": MAX_CONSUMABLES,
    "max_hand_cards": MAX_HAND_CARDS,
    "max_open_pack_contents": MAX_OPEN_PACK_CONTENTS,
    "decks": list(DECK_VARIANTS),
    "stakes": list(STAKE_VARIANTS),
    "default_deck": DEFAULT_DECK,
    "default_stake": DEFAULT_STAKE,
    "hash_buckets": {
        "joker": JOKER_HASH_BUCKETS,
        "consumable": CONSUMABLE_HASH_BUCKETS,
        "offer": OFFER_HASH_BUCKETS,
        "pack_content": PACK_CONTENT_HASH_BUCKETS,
        "selector": SELECTOR_HASH_BUCKETS,
    },
}


def encode_observation(observation: Observation | Mapping[str, Any]) -> list[float]:
    """Encode one observation into a fixed-size finite float vector."""

    builder = _encode(observation)
    if len(builder.values) != FEATURE_DIM:  # pragma: no cover - invariant guard
        raise RuntimeError(
            f"feature layout drifted: got {len(builder.values)}, expected {FEATURE_DIM}"
        )
    return builder.values


def feature_names() -> tuple[str, ...]:
    """Return the stable per-dimension names."""

    return FEATURE_NAMES


def feature_slice(section: str) -> slice:
    """Return the slice for a top-level manifest section."""

    return FEATURE_SLICES[section]


__all__ = [
    "DEFAULT_DECK",
    "DEFAULT_STAKE",
    "DECK_VARIANTS",
    "FEATURE_CLAMP",
    "FEATURE_DIM",
    "FEATURE_MANIFEST",
    "FEATURE_NAMES",
    "FEATURE_SLICES",
    "FEATURE_VERSION",
    "STAKE_VARIANTS",
    "encode_observation",
    "feature_names",
    "feature_slice",
]
