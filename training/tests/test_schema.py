"""Tests for observation schema versions and the v4 per-card deck field."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.schema import (  # noqa: E402
    OBSERVATION_SCHEMA_NAME,
    OBSERVATION_SCHEMA_VERSION,
    SUPPORTED_OBSERVATION_SCHEMA_VERSIONS,
    SchemaError,
    validate_observation,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


def _fixture_observations() -> list[dict]:
    records = [
        json.loads(line)
        for line in FIXTURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    observations: list[dict] = []
    for record in records:
        for key in ("observation", "next_observation"):
            if record.get(key):
                observations.append(copy.deepcopy(record[key]))
    return observations


def _deck_cards_for(observation: dict) -> list[dict]:
    """Build a valid standard-deck list matching the aggregate composition."""

    composition = observation["deck_composition"]
    cards = [
        {
            "rank": rank,
            "suit": suit,
            "enhancement": "none",
            "edition": "base",
            "seal": "none",
            "count": 1,
        }
        for rank in composition["by_rank"]
        for suit in composition["by_suit"]
    ]
    total = sum(card["count"] for card in cards)
    if total != composition["total"]:
        raise AssertionError(
            f"test fixture deck helper produced {total}, expected "
            f"{composition['total']}"
        )
    return cards


class ObservationV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        base = _fixture_observations()[0]
        cls.base_v3 = base
        cls.raw = copy.deepcopy(base)
        cls.raw["schema_version"] = 4
        cls.raw["deck_cards"] = _deck_cards_for(base)

    def _valid(self) -> dict:
        return copy.deepcopy(self.raw)

    def test_schema_versions(self) -> None:
        self.assertEqual(OBSERVATION_SCHEMA_VERSION, 4)
        self.assertEqual(SUPPORTED_OBSERVATION_SCHEMA_VERSIONS, (2, 3, 4))

    def test_valid_v4_observation(self) -> None:
        observation = validate_observation(self._valid())
        self.assertEqual(observation.schema_version, 4)
        self.assertEqual(
            observation.schema_name, OBSERVATION_SCHEMA_NAME
        )
        self.assertEqual(
            len(observation.deck_cards), len(self.raw["deck_cards"])
        )
        self.assertEqual(
            sum(entry["count"] for entry in observation.deck_cards),
            observation.deck_composition["total"],
        )

    def test_v4_requires_deck_cards(self) -> None:
        raw = self._valid()
        del raw["deck_cards"]
        with self.assertRaises(SchemaError):
            validate_observation(raw)

    def test_deck_cards_must_be_an_array(self) -> None:
        raw = self._valid()
        raw["deck_cards"] = {}
        with self.assertRaises(SchemaError):
            validate_observation(raw)

    def test_deck_entry_requires_exactly_six_keys(self) -> None:
        for key in ("rank", "suit", "enhancement", "edition", "seal", "count"):
            with self.subTest(missing=key):
                raw = self._valid()
                del raw["deck_cards"][0][key]
                with self.assertRaises(SchemaError):
                    validate_observation(raw)

    def test_deck_entry_rejects_hidden_information_keys(self) -> None:
        for key, value in (
            ("id", 12),
            ("position", 3),
            ("order", 1),
            ("hidden", True),
        ):
            with self.subTest(key=key):
                raw = self._valid()
                raw["deck_cards"][0][key] = value
                with self.assertRaises(SchemaError):
                    validate_observation(raw)

    def test_deck_entry_rejects_other_extras(self) -> None:
        raw = self._valid()
        raw["deck_cards"][0]["name"] = "Ace of Spades"
        with self.assertRaises(SchemaError):
            validate_observation(raw)

    def test_rank_and_suit_may_not_be_empty(self) -> None:
        for key in ("rank", "suit"):
            with self.subTest(key=key):
                raw = self._valid()
                raw["deck_cards"][0][key] = ""
                with self.assertRaises(SchemaError):
                    validate_observation(raw)

    def test_identity_strings_must_be_strings(self) -> None:
        for key in ("enhancement", "edition", "seal"):
            with self.subTest(key=key):
                raw = self._valid()
                raw["deck_cards"][0][key] = 3
                with self.assertRaises(SchemaError):
                    validate_observation(raw)

    def test_count_must_be_positive_integer(self) -> None:
        for bad_count in (0, -1, True, 1.5, "1", None):
            with self.subTest(count=bad_count):
                raw = self._valid()
                raw["deck_cards"][0]["count"] = bad_count
                with self.assertRaises(SchemaError):
                    validate_observation(raw)

    def test_count_total_must_match_composition(self) -> None:
        raw = self._valid()
        raw["deck_cards"][0]["count"] += 1
        with self.assertRaises(SchemaError):
            validate_observation(raw)

        raw = self._valid()
        raw["deck_cards"].pop()
        with self.assertRaises(SchemaError):
            validate_observation(raw)

    def test_hidden_card_leak_is_still_rejected(self) -> None:
        observation = next(
            obs for obs in _fixture_observations() if obs["hand"]
        )
        card = observation["hand"][0]
        card.update(
            {
                "hidden": True,
                "rank": "ace",
                "suit": "spade",
                "enhancement": None,
                "edition": None,
                "seal": None,
                "debuff": False,
                "bonus_chips": 0,
            }
        )
        observation["hidden_hand_count"] = 1
        with self.assertRaises(SchemaError):
            validate_observation(observation)


class LegacyObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = _fixture_observations()[0]

    def test_v3_parses_with_empty_deck_context(self) -> None:
        raw = copy.deepcopy(self.base)
        raw["schema_version"] = 3
        observation = validate_observation(raw)
        self.assertEqual(observation.schema_version, 3)
        self.assertEqual(observation.deck_cards, ())

    def test_v2_parses_with_empty_deck_context(self) -> None:
        raw = copy.deepcopy(self.base)
        raw["schema_version"] = 2
        raw.pop("deck", None)
        raw.pop("stake", None)
        observation = validate_observation(raw)
        self.assertEqual(observation.schema_version, 2)
        self.assertIsNone(observation.deck)
        self.assertIsNone(observation.stake)
        self.assertEqual(observation.deck_cards, ())

    def test_v3_ignores_any_stray_deck_cards(self) -> None:
        raw = copy.deepcopy(self.base)
        raw["schema_version"] = 3
        raw["deck_cards"] = _deck_cards_for(self.base)
        observation = validate_observation(raw)
        self.assertEqual(observation.deck_cards, ())


if __name__ == "__main__":
    unittest.main()
