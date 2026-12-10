"""Typed public action-to-entity references for the entity transformer.

Reference indices address the unpadded entity token sequence emitted by
:func:`jimbo_rl.entities.tokenize_observation`:

* ``0`` is the GLOBAL token;
* Jokers, hand cards, consumables, shop offers, owned vouchers, tags and pack
  contents follow in the tokenizer's fixed order;
* ``-1`` is the only absent-reference sentinel.

The resolver reads only the public observation and the raw serialized macro
action. It never reads card/Joker identities beyond their public slot, hidden
payloads, simulator RNG state or future draws.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .entities import (
    SHOP_CATEGORIES,
    EntityVocab,
    consumable_groups,
)
from .policy import (
    MAX_ACTION_TARGETS,
    _action_from_record,
    _is_intent,
    _parse_action,
    encode_action,
)

ACTION_REFERENCE_SCHEMA_VERSION = 1


def _sequence(value: Any) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return list(value)
    return []


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, Mapping) else default


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


@dataclass(frozen=True)
class ActionEntityRefs:
    """One action's primary and secondary entity references."""

    primary: int = -1
    secondary: tuple[int, ...] = ()
    unresolved: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.primary, bool) or not isinstance(self.primary, int):
            raise ValueError(f"invalid primary reference {self.primary!r}")
        if self.primary < -1:
            raise ValueError(f"invalid primary reference {self.primary!r}")
        if len(self.secondary) > MAX_ACTION_TARGETS:
            raise ValueError(
                f"too many secondary references: {len(self.secondary)}"
            )
        for reference in self.secondary:
            if isinstance(reference, bool) or not isinstance(reference, int):
                raise ValueError(
                    f"invalid secondary reference {reference!r}"
                )
            if reference < -1:
                raise ValueError(
                    f"invalid secondary reference {reference!r}"
                )
        if (
            isinstance(self.unresolved, bool)
            or not isinstance(self.unresolved, int)
            or self.unresolved < 0
        ):
            raise ValueError(
                f"invalid unresolved reference count {self.unresolved!r}"
            )


@dataclass(frozen=True)
class _TokenOffsets:
    joker_start: int
    joker_count: int
    hand_start: int
    hand_count: int
    consumable_start: int
    consumable_count: int
    consumable: Mapping[int, int]
    shop: Mapping[tuple[str, int], int]
    voucher_start: int
    voucher_count: int
    tag_start: int
    tag_count: int
    pack_start: int
    pack_count: int


def _token_offsets(
    observation: Mapping[str, Any],
    vocab: EntityVocab,
) -> _TokenOffsets:
    """Rebuild the tokenizer's public token offsets for one observation."""

    caps = vocab.token_caps
    jokers = _sequence(_get(observation, "jokers", ()))
    hand = _sequence(_get(observation, "hand", ()))
    normal_consumables = _sequence(
        _get(observation, "consumables", ())
    )
    negative_consumables = _sequence(
        _get(observation, "negative_consumables", ())
    )
    consumables = normal_consumables + negative_consumables
    shop_offers = _mapping(_get(observation, "shop", {}))
    vouchers = _sequence(_get(observation, "vouchers", ()))
    tags = list(_sequence(_get(observation, "tags", ())))
    for field in ("small_blind_tag", "big_blind_tag"):
        value = _get(observation, field, "")
        if value:
            tags.append(value)
    open_pack = _mapping(_get(observation, "open_pack", {}))
    contents = _sequence(_get(open_pack, "contents", ()))

    joker_count = min(len(jokers), caps["JOKER"])
    hand_count = min(len(hand), caps["CARD"])
    if vocab.token_schema_version >= 2:
        groups, index_to_group = consumable_groups(
            observation, caps["CONSUMABLE"]
        )
        consumable_count = len(groups)
        group_indices = index_to_group
    else:
        consumable_count = min(
            len(consumables), caps["CONSUMABLE"]
        )
        group_indices = {
            slot: slot for slot in range(consumable_count)
        }
    voucher_count = min(len(vouchers), caps["VOUCHER"])
    tag_count = min(len(tags), caps["TAG"])
    pack_count = min(len(contents), caps["PACK"])

    joker_start = 1
    hand_start = joker_start + joker_count
    consumable_start = hand_start + hand_count
    consumable_map = {
        slot: consumable_start + group
        for slot, group in group_indices.items()
        if group >= 0
    }
    shop_start = consumable_start + consumable_count
    shop_map: dict[tuple[str, int], int] = {}
    offer_order = 0
    for category in SHOP_CATEGORIES:
        for slot, _offer in enumerate(
            _sequence(shop_offers.get(category, ()))
        ):
            if offer_order >= caps["SHOP"]:
                break
            shop_map[(category, slot)] = shop_start + offer_order
            offer_order += 1
        if offer_order >= caps["SHOP"]:
            break
    voucher_start = shop_start + offer_order
    tag_start = voucher_start + voucher_count
    pack_start = tag_start + tag_count
    return _TokenOffsets(
        joker_start=joker_start,
        joker_count=joker_count,
        hand_start=hand_start,
        hand_count=hand_count,
        consumable_start=consumable_start,
        consumable_count=consumable_count,
        consumable=consumable_map,
        shop=shop_map,
        voucher_start=voucher_start,
        voucher_count=voucher_count,
        tag_start=tag_start,
        tag_count=tag_count,
        pack_start=pack_start,
        pack_count=pack_count,
    )


def _slot(payload: Any) -> int | None:
    if isinstance(payload, Mapping):
        return _as_int(payload.get("index"))
    return _as_int(payload)


def resolve_action_refs(
    record: Any,
    observation: Mapping[str, Any],
    vocab: EntityVocab,
) -> ActionEntityRefs:
    """Resolve one raw action against one public observation."""

    raw_action = _action_from_record(record)
    if _is_intent(raw_action):
        return ActionEntityRefs()
    kind, payload_kind, payload = _parse_action(raw_action)
    if kind is None:
        return ActionEntityRefs(unresolved=1)
    offsets = _token_offsets(observation, vocab)
    primary = -1
    secondary: list[int] = []
    unresolved = 0

    index = _slot(payload) if payload_kind in ("slot", "targets") else None
    if kind == "SellJoker":
        if index is None or not 0 <= index < offsets.joker_count:
            unresolved += 1
        else:
            primary = offsets.joker_start + index
    elif kind == "BuyJoker":
        if index is None or ("jokers", index) not in offsets.shop:
            unresolved += 1
        else:
            primary = offsets.shop[("jokers", index)]
    elif kind in ("BuyConsumable", "BuyAndUseConsumable"):
        if index is None or ("consumables", index) not in offsets.shop:
            unresolved += 1
        else:
            primary = offsets.shop[("consumables", index)]
    elif kind == "BuyVoucher":
        if index is None or ("vouchers", index) not in offsets.shop:
            unresolved += 1
        else:
            primary = offsets.shop[("vouchers", index)]
    elif kind == "BuyPlayingCard":
        if index is None or ("playing_cards", index) not in offsets.shop:
            unresolved += 1
        else:
            primary = offsets.shop[("playing_cards", index)]
    elif kind == "BuyPack":
        if index is None or ("packs", index) not in offsets.shop:
            unresolved += 1
        else:
            primary = offsets.shop[("packs", index)]
    elif kind == "SellConsumable":
        primary = (
            offsets.consumable.get(index, -1)
            if index is not None
            else -1
        )
        if primary < 0:
            unresolved += 1
    elif kind == "UseConsumable":
        primary = (
            offsets.consumable.get(index, -1)
            if index is not None
            else -1
        )
        if primary < 0:
            unresolved += 1
        targets = _sequence(_get(payload, "targets", ()))
        for target in targets[:MAX_ACTION_TARGETS]:
            position = _as_int(target)
            if (
                position is None
                or position < 0
                or position >= offsets.hand_count
            ):
                secondary.append(-1)
                unresolved += 1
            else:
                secondary.append(offsets.hand_start + position)
        if len(targets) > MAX_ACTION_TARGETS:
            unresolved += len(targets) - MAX_ACTION_TARGETS
    elif kind == "PickPackCard":
        if index is None or not 0 <= index < offsets.pack_count:
            unresolved += 1
        else:
            primary = offsets.pack_start + index
        targets = _sequence(_get(payload, "targets", ()))
        for target in targets[:MAX_ACTION_TARGETS]:
            position = _as_int(target)
            if (
                position is None
                or position < 0
                or position >= offsets.hand_count
            ):
                secondary.append(-1)
                unresolved += 1
            else:
                secondary.append(offsets.hand_start + position)
        if len(targets) > MAX_ACTION_TARGETS:
            unresolved += len(targets) - MAX_ACTION_TARGETS
    elif kind in (
        "SelectBlind",
        "SkipBlind",
        "Reroll",
        "LeaveShop",
        "SkipPack",
        "CashOut",
        "ContinueBlind",
    ):
        pass
    else:
        return ActionEntityRefs(unresolved=1)

    return ActionEntityRefs(
        primary=primary,
        secondary=tuple(secondary),
        unresolved=unresolved,
    )


def encode_action_with_refs(
    record: Any,
    observation: Mapping[str, Any],
    vocab: EntityVocab,
) -> tuple[tuple[float, ...], ActionEntityRefs]:
    """Encode one action and its public entity references together."""

    return (
        encode_action(record),
        resolve_action_refs(record, observation, vocab),
    )


__all__ = [
    "ACTION_REFERENCE_SCHEMA_VERSION",
    "ActionEntityRefs",
    "encode_action_with_refs",
    "resolve_action_refs",
]
