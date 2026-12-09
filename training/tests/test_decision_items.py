"""Tests for the public item snapshot on decision events."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.online_q import _decision_event_payload  # noqa: E402


def observation() -> dict:
    return {
        "stage": "shop",
        "ante": 2,
        "jokers": [
            {
                "order": 0,
                "key": "joker",
                "name": "Joker",
                "hidden": False,
                "rarity": "common",
                "sell_value": 2,
            },
            {
                "order": 1,
                "key": "hidden",
                "name": "hidden",
                "hidden": True,
                "rarity": "hidden",
                "sell_value": 0,
            },
        ],
        "consumables": [
            {
                "index": 0,
                "key": "tarot_hermit",
                "name": "The Hermit",
                "kind": "tarot",
                "sell_value": 1,
                "negative": False,
            }
        ],
        "shop": {
            "jokers": [
                {
                    "index": 0,
                    "key": "blueprint",
                    "name": "Blueprint",
                    "effective_cost": 10,
                }
            ],
            "consumables": [
                {
                    "index": 0,
                    "key": "tarot_temperance",
                    "name": "Temperance",
                    "effective_cost": 3,
                }
            ],
            "vouchers": [],
            "packs": [
                {
                    "index": 0,
                    "key": "buffoon_pack",
                    "name": "Buffoon Pack",
                    "effective_cost": 4,
                }
            ],
            "playing_cards": [],
        },
        "open_pack": {
            "description": "Buffoon Pack",
            "contents": [
                {
                    "index": 0,
                    "key": "jolly_joker",
                    "name": "Jolly Joker",
                    "kind": "joker",
                }
            ],
        },
    }


def payload(chosen_key: str, chosen: int = 0) -> dict:
    legal = [{"key": chosen_key}]
    return _decision_event_payload(
        decision={"stage": "shop", "ante": 2, "observation": observation()},
        legal=legal,
        stage_key="shop",
        ante=2,
        q_head="win",
        q_values=[1.0],
        q_values_effective=None,
        chosen=chosen,
        greedy_index=chosen,
        exploration=False,
        exploration_branch="greedy",
        epsilon=0.0,
        active_count=1,
        latency_ms=1.0,
    )


class DecisionItemsTest(unittest.TestCase):
    def test_owned_and_shop_snapshots_are_public(self) -> None:
        event = payload("buy_joker:0")
        self.assertEqual(event["owned_jokers"][0]["name"], "Joker")
        self.assertEqual(event["owned_jokers"][1]["name"], "hidden")
        self.assertTrue(event["owned_jokers"][1]["hidden"])
        self.assertEqual(event["owned_consumables"][0]["name"], "The Hermit")
        self.assertEqual(event["shop_jokers"][0]["name"], "Blueprint")
        self.assertEqual(event["shop_jokers"][0]["price"], 10.0)
        self.assertEqual(event["shop_packs"][0]["name"], "Buffoon Pack")
        self.assertEqual(event["pack_items"][0]["name"], "Jolly Joker")
        self.assertEqual(event["pack_items"][0]["kind"], "joker")

    def test_buy_action_resolves_to_the_shop_item(self) -> None:
        chosen = payload("buy_joker:0")["chosen_item"]
        self.assertEqual(
            chosen,
            {
                "action": "buy",
                "source": "buy_joker",
                "kind": "joker",
                "slot": 0,
                "key": "blueprint",
                "name": "Blueprint",
                "price": 10.0,
                "hidden": False,
            },
        )

    def test_sell_action_resolves_to_the_owned_joker(self) -> None:
        chosen = payload("sell_joker:1")["chosen_item"]
        self.assertEqual(chosen["action"], "sell")
        self.assertEqual(chosen["source"], "sell_joker")
        self.assertEqual(chosen["name"], "hidden")
        self.assertTrue(chosen["hidden"])

    def test_pack_pick_ignores_target_suffix(self) -> None:
        chosen = payload("pick_pack_card:0:0-1")["chosen_item"]
        self.assertEqual(chosen["action"], "pick")
        self.assertEqual(chosen["kind"], "joker")
        self.assertEqual(chosen["name"], "Jolly Joker")
        self.assertEqual(chosen["slot"], 0)

    def test_unrelated_action_has_no_item(self) -> None:
        self.assertIsNone(payload("leave_shop")["chosen_item"])


if __name__ == "__main__":
    unittest.main()
