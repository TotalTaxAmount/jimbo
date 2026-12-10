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
from jimbo_rl.entities import (  # noqa: E402
    TOKEN_FEATURE_INDEX,
    EntityVocab,
    tokenize_observation,
)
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
        cls.vocab = EntityVocab()
        cls.tokens = tokenize_observation(
            cls.observation, cls.vocab
        ).tokens

    def _refs(self, action) -> ActionEntityRefs:
        return resolve_action_refs(action, self.observation, self.vocab)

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

    def test_buy_and_use_consumable_references_the_shop_offer(self) -> None:
        refs = self._refs({"BuyAndUseConsumable": 0})
        self._assert_token(refs, "SHOP", position=0)
        self.assertEqual(refs.primary, self._refs({"BuyConsumable": 0}).primary)
        self.assertEqual(refs.secondary, ())
        self.assertEqual(refs.unresolved, 0)

        missing = self._refs({"BuyAndUseConsumable": 9})
        self.assertEqual(missing.primary, -1)
        self.assertEqual(missing.secondary, ())
        self.assertGreaterEqual(missing.unresolved, 1)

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

    def test_duplicate_consumables_compress_by_public_key(self) -> None:
        observation = _observation()
        observation["negative_consumables"] = []
        observation["consumables"] = [
            {"key": "c_perkeo_copy", "kind": "tarot", "index": slot}
            for slot in range(5)
        ]
        vocab = EntityVocab()
        tokens = tokenize_observation(observation, vocab).tokens
        consumable_tokens = [
            token for token in tokens if token.kind == "CONSUMABLE"
        ]
        self.assertEqual(len(consumable_tokens), 1)
        counter_index = TOKEN_FEATURE_INDEX["state_counter_log"]
        self.assertGreater(
            consumable_tokens[0].features[counter_index], 0.0
        )
        first = resolve_action_refs(
            {"SellConsumable": 0}, observation, vocab
        )
        last = resolve_action_refs(
            {"SellConsumable": 4}, observation, vocab
        )
        self.assertEqual(first.primary, last.primary)
        self.assertGreaterEqual(first.primary, 0)

    def test_capacity_overflow_is_reported_not_bound_nearby(self) -> None:
        observation = _observation()
        observation["hand"] = [
            {"rank": "Ace", "suit": "spade", "position": index}
            for index in range(70)
        ]
        refs = resolve_action_refs(
            {"UseConsumable": {"index": 0, "targets": [69]}},
            observation,
            EntityVocab(),
        )
        self.assertEqual(refs.secondary, (-1,))
        self.assertGreaterEqual(refs.unresolved, 1)

        observation = _observation()
        observation["shop"]["jokers"] = [
            {"key": f"j_{index}", "index": index}
            for index in range(30)
        ]
        refs = resolve_action_refs({"BuyJoker": 29}, observation, EntityVocab())
        self.assertEqual(refs.primary, -1)
        self.assertGreaterEqual(refs.unresolved, 1)

    def test_encode_action_with_refs_keeps_feature_schema(self) -> None:
        features, refs = encode_action_with_refs(
            {"SellJoker": 0}, self.observation, self.vocab
        )
        self.assertEqual(len(features), ACTION_FEATURE_DIM)
        self.assertGreaterEqual(refs.primary, 0)

    def test_hidden_identity_does_not_change_references_or_tokens(self) -> None:
        first = _observation()
        first["jokers"][0]["hidden"] = True
        first["jokers"][0]["key"] = "j_hidden_a"
        second = copy.deepcopy(first)
        second["jokers"][0]["key"] = "j_hidden_b"
        first_refs = resolve_action_refs({"SellJoker": 0}, first, EntityVocab())
        second_refs = resolve_action_refs({"SellJoker": 0}, second, EntityVocab())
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
