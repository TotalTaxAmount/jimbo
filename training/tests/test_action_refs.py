"""Tests for typed public action-to-entity reference resolution."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.action_refs import (  # noqa: E402
    ActionEntityRefs,
    encode_action_with_refs,
    resolve_action_refs,
)
from jimbo_rl.entities import EntityVocab, tokenize_observation  # noqa: E402
from jimbo_rl.policy import ACTION_FEATURE_DIM  # noqa: E402


def _observation() -> dict:
    return {
        "deck": "Red",
        "stake": "White",
        "stage": "shop",
        "ante": 1,
        "jokers": [
            {"key": "j_a", "order": 0},
            {"key": "j_b", "order": 1},
        ],
        "hand": [
            {"rank": "Ace", "suit": "spade", "position": 0},
            {"rank": "King", "suit": "heart", "position": 1},
            {"rank": "Queen", "suit": "club", "position": 2},
        ],
        "consumables": [
            {"key": "c_tarot", "index": 0},
            {"key": "c_planet", "index": 1},
        ],
        "negative_consumables": [
            {"key": "c_spectral", "index": 2},
        ],
        "shop": {
            "jokers": [
                {"key": "j_shop0", "index": 0},
                {"key": "j_shop1", "index": 1},
            ],
            "consumables": [
                {"key": "c_shop0", "index": 0},
            ],
            "vouchers": [
                {"key": "v_shop0", "index": 0},
            ],
            "playing_cards": [
                {"key": "card_shop0", "index": 0},
            ],
            "packs": [
                {"key": "p_shop0", "index": 0},
            ],
        },
        "vouchers": ["v_owned0", "v_owned1"],
        "tags": ["tag_owned0"],
        "small_blind_tag": "tag_small",
        "big_blind_tag": "tag_big",
        "open_pack": {
            "contents": [
                {"kind": "tarot", "key": "c_pack0", "index": 0},
                {"kind": "joker", "key": "j_pack1", "index": 1},
            ]
        },
    }


class ActionEntityRefsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.observation = _observation()
        cls.tokens = tokenize_observation(
            cls.observation, EntityVocab()
        ).tokens

    def _refs(self, action) -> ActionEntityRefs:
        return resolve_action_refs(action, self.observation)

    def _assert_token(
        self,
        refs: ActionEntityRefs,
        kind: str,
        position: int | None = None,
    ) -> None:
        self.assertGreaterEqual(refs.primary, 0)
        token = self.tokens[refs.primary]
        self.assertEqual(token.kind, kind)
        if position is not None:
            self.assertEqual(token.position, position)

    def test_owned_and_shop_references_use_exact_slots(self) -> None:
        self._assert_token(
            self._refs({"SellJoker": 0}), "JOKER", position=0
        )
        self._assert_token(
            self._refs({"SellJoker": 1}), "JOKER", position=1
        )
        self._assert_token(
            self._refs({"SellConsumable": 2}), "CONSUMABLE", position=2
        )
        self._assert_token(
            self._refs({"BuyJoker": 1}), "SHOP", position=1
        )
        self._assert_token(
            self._refs({"BuyConsumable": 0}), "SHOP", position=0
        )
        self._assert_token(
            self._refs({"BuyVoucher": 0}), "SHOP", position=0
        )
        self._assert_token(
            self._refs({"BuyPlayingCard": 0}), "SHOP", position=0
        )
        self._assert_token(
            self._refs({"BuyPack": 0}), "SHOP", position=0
        )

        # The shop voucher offer must not resolve to an owned voucher token.
        buy_voucher = self._refs({"BuyVoucher": 0})
        owned_voucher_start = next(
            index
            for index, token in enumerate(self.tokens)
            if token.kind == "VOUCHER"
        )
        self.assertNotEqual(buy_voucher.primary, owned_voucher_start)

    def test_targets_resolve_to_hand_positions(self) -> None:
        use = self._refs(
            {"UseConsumable": {"index": 1, "targets": [0, 2]}}
        )
        self._assert_token(use, "CONSUMABLE", position=1)
        self.assertEqual(
            tuple(self.tokens[index].kind for index in use.secondary),
            ("CARD", "CARD"),
        )
        self.assertEqual(
            tuple(self.tokens[index].position for index in use.secondary),
            (0, 2),
        )
        self.assertEqual(use.unresolved, 0)

        pick = self._refs(
            {"PickPackCard": {"index": 1, "targets": [1]}}
        )
        self._assert_token(pick, "PACK", position=1)
        self.assertEqual(self.tokens[pick.secondary[0]].kind, "CARD")
        self.assertEqual(self.tokens[pick.secondary[0]].position, 1)

    def test_actions_without_required_targets_are_empty(self) -> None:
        for action in (
            "CashOut",
            "Reroll",
            "LeaveShop",
            "SkipPack",
            "ContinueBlind",
            {"SelectBlind": "Small"},
            {"SkipBlind": "Big"},
            "Clear",
        ):
            refs = self._refs(action)
            self.assertEqual(refs.primary, -1, action)
            self.assertEqual(refs.secondary, (), action)
            self.assertEqual(refs.unresolved, 0, action)

    def test_capacity_overflow_is_reported_not_bound_nearby(self) -> None:
        observation = _observation()
        observation["hand"] = [
            {"rank": "Ace", "suit": "spade", "position": index}
            for index in range(20)
        ]
        refs = resolve_action_refs(
            {"UseConsumable": {"index": 0, "targets": [19]}},
            observation,
        )
        self.assertEqual(refs.secondary, (-1,))
        self.assertGreaterEqual(refs.unresolved, 1)

        observation = _observation()
        observation["shop"]["jokers"] = [
            {"key": f"j_{index}", "index": index}
            for index in range(30)
        ]
        refs = resolve_action_refs({"BuyJoker": 29}, observation)
        self.assertEqual(refs.primary, -1)
        self.assertGreaterEqual(refs.unresolved, 1)

    def test_encode_action_with_refs_keeps_feature_schema(self) -> None:
        features, refs = encode_action_with_refs(
            {"SellJoker": 0}, self.observation
        )
        self.assertEqual(len(features), ACTION_FEATURE_DIM)
        self.assertGreaterEqual(refs.primary, 0)

    def test_hidden_identity_does_not_change_references_or_tokens(self) -> None:
        first = _observation()
        first["jokers"][0]["hidden"] = True
        first["jokers"][0]["key"] = "j_hidden_a"
        second = copy.deepcopy(first)
        second["jokers"][0]["key"] = "j_hidden_b"
        first_refs = resolve_action_refs({"SellJoker": 0}, first)
        second_refs = resolve_action_refs({"SellJoker": 0}, second)
        self.assertEqual(first_refs, second_refs)
        first_token = tokenize_observation(
            first, EntityVocab()
        ).tokens[first_refs.primary]
        second_token = tokenize_observation(
            second, EntityVocab()
        ).tokens[second_refs.primary]
        self.assertEqual(first_token.category_ids, second_token.category_ids)
        self.assertEqual(first_token.features, second_token.features)

    def test_reference_validation(self) -> None:
        with self.assertRaises(ValueError):
            ActionEntityRefs(primary=-2)
        with self.assertRaises(ValueError):
            ActionEntityRefs(secondary=(-2,))


if __name__ == "__main__":
    unittest.main()
