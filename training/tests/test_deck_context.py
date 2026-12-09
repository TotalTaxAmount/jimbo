"""Tests for per-card public deck extraction."""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.deck_context import (  # noqa: E402
    DECK_CONTEXT_VERSION,
    DECK_SIGNATURE_FIELDS,
    MAX_DECK_SIGNATURES,
    DeckContext,
    DeckEntry,
    deck_context_from_observation,
)
from jimbo_rl.entities import UNK_ID, EntityVocab, tokenize_observation  # noqa: E402


def _entry(
    rank: str = "ace",
    suit: str = "spade",
    enhancement: str = "none",
    edition: str = "base",
    seal: str = "none",
    count: int = 1,
) -> dict:
    return {
        "rank": rank,
        "suit": suit,
        "enhancement": enhancement,
        "edition": edition,
        "seal": seal,
        "count": count,
    }


class DeckContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = EntityVocab()

    def test_module_constants(self) -> None:
        self.assertEqual(DECK_CONTEXT_VERSION, 1)
        self.assertEqual(
            DECK_SIGNATURE_FIELDS,
            ("rank", "suit", "enhancement", "edition", "seal"),
        )
        self.assertEqual(MAX_DECK_SIGNATURES, 4096)

    def test_empty_context(self) -> None:
        empty = DeckContext.empty()
        self.assertTrue(empty.is_empty)
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.entries, ())
        self.assertEqual(empty.known_total, 0)

    def test_missing_deck_cards_returns_empty(self) -> None:
        self.assertEqual(
            deck_context_from_observation({"stage": "shop"}, self.vocab),
            DeckContext.empty(),
        )
        self.assertEqual(
            deck_context_from_observation({"deck_cards": None}, self.vocab),
            DeckContext.empty(),
        )
        self.assertEqual(
            deck_context_from_observation({"deck_cards": ()}, self.vocab),
            DeckContext.empty(),
        )

    def test_duplicates_merge(self) -> None:
        observation = {
            "deck_cards": [
                _entry(count=2),
                _entry(count=3),
                _entry(rank="two", count=1),
            ]
        }
        context = deck_context_from_observation(observation, self.vocab)
        self.assertEqual(context.known_total, 6)
        self.assertEqual(len(context), 2)
        self.assertEqual(
            sorted(entry.count for entry in context.entries), [1, 5]
        )
        self.assertEqual(
            sum(entry.count for entry in context.entries), context.known_total
        )

    def test_entries_are_sorted_by_signature(self) -> None:
        observations = [
            _entry(rank="king"),
            _entry(rank="two"),
            _entry(rank="ace", suit="club"),
            _entry(rank="ace", suit="spade"),
        ]
        forward = deck_context_from_observation(
            {"deck_cards": observations}, self.vocab
        )
        reversed_context = deck_context_from_observation(
            {"deck_cards": list(reversed(observations))}, self.vocab
        )
        self.assertEqual(forward, reversed_context)
        signatures = [entry.signature for entry in forward.entries]
        self.assertEqual(signatures, sorted(signatures))
        self.assertEqual(len(set(signatures)), len(signatures))

    def test_unknown_ids_map_to_unk_not_pad(self) -> None:
        context = deck_context_from_observation(
            {
                "deck_cards": [
                    _entry(
                        rank="mystery_rank",
                        suit="mystery_suit",
                        enhancement="mystery",
                        edition="mystery",
                        seal="mystery",
                    )
                ]
            },
            self.vocab,
        )
        signature = context.entries[0].signature
        self.assertEqual(signature, (UNK_ID,) * 5)
        self.assertNotIn(0, signature)

        # Empty identity strings are also unknown, never pad.
        empty_identity = deck_context_from_observation(
            {"deck_cards": [_entry(enhancement="", edition="", seal="")]},
            self.vocab,
        )
        self.assertEqual(
            empty_identity.entries[0].signature[2:], (UNK_ID, UNK_ID, UNK_ID)
        )

    def test_valid_identity_ids_use_vocab(self) -> None:
        context = deck_context_from_observation(
            {"deck_cards": [_entry(rank="king", suit="heart")]}, self.vocab
        )
        signature = context.entries[0].signature
        self.assertEqual(signature[0], self.vocab.encode("rank", "king"))
        self.assertEqual(signature[1], self.vocab.encode("suit", "heart"))
        for axis, value, index in zip(
            ("enhancement", "edition", "seal"),
            ("none", "base", "none"),
            signature[2:],
        ):
            self.assertEqual(index, self.vocab.encode(axis, value))
            self.assertGreaterEqual(index, 2)

    def test_hidden_identity_is_not_read(self) -> None:
        clean = _entry(rank="king", suit="heart")
        with_metadata = {
            **clean,
            "id": 17,
            "position": 3,
            "order": 9,
        }
        self.assertEqual(
            deck_context_from_observation(
                {"deck_cards": [with_metadata]}, self.vocab
            ),
            deck_context_from_observation({"deck_cards": [clean]}, self.vocab),
        )

        # A hidden entry is skipped entirely; mutating its true identity cannot
        # change the public deck context.
        hidden = {**clean, "hidden": True}
        mutated = {**hidden, "rank": "two", "suit": "club"}
        self.assertEqual(
            deck_context_from_observation({"deck_cards": [hidden]}, self.vocab),
            DeckContext.empty(),
        )
        self.assertEqual(
            deck_context_from_observation({"deck_cards": [mutated]}, self.vocab),
            DeckContext.empty(),
        )

    def test_count_must_be_positive_integer(self) -> None:
        for bad_count in (0, -1, True, 1.5, "2", None):
            with self.subTest(count=bad_count):
                with self.assertRaises(ValueError):
                    deck_context_from_observation(
                        {"deck_cards": [_entry(count=bad_count)]}, self.vocab
                    )

    def test_signature_limit(self) -> None:
        axes = [
            self.vocab.entries(axis)
            for axis in ("rank", "suit", "enhancement", "edition", "seal")
        ]
        combinations = itertools.islice(
            itertools.product(*axes), MAX_DECK_SIGNATURES + 1
        )
        entries = [
            _entry(rank=rank, suit=suit, enhancement=enh, edition=ed, seal=seal)
            for rank, suit, enh, ed, seal in combinations
        ]
        self.assertEqual(len(entries), MAX_DECK_SIGNATURES + 1)
        with self.assertRaises(ValueError):
            deck_context_from_observation(
                {"deck_cards": entries}, self.vocab
            )

        at_cap = deck_context_from_observation(
            {"deck_cards": entries[:-1]}, self.vocab
        )
        self.assertEqual(len(at_cap), MAX_DECK_SIGNATURES)
        self.assertEqual(at_cap.known_total, MAX_DECK_SIGNATURES)

    def test_dataclass_validation(self) -> None:
        with self.assertRaises(ValueError):
            DeckEntry(signature=(1, 2, 3, 4), count=1)
        with self.assertRaises(ValueError):
            DeckEntry(signature=(1, 2, 3, 4, 5), count=0)
        with self.assertRaises(ValueError):
            DeckContext(entries=(DeckEntry(signature=(1, 2, 3, 4, 5), count=2),), known_total=1)
        with self.assertRaises(ValueError):
            DeckContext(
                entries=(
                    DeckEntry(signature=(2, 2, 3, 4, 5), count=1),
                    DeckEntry(signature=(1, 2, 3, 4, 5), count=1),
                ),
                known_total=2,
            )

    def test_tokenize_observation_fills_deck_context(self) -> None:
        raw = {
            "stage": "shop",
            "deck_cards": [_entry(count=4), _entry(rank="two", count=2)],
        }
        tokens = tokenize_observation(raw, self.vocab)
        self.assertEqual(
            tokens.deck_context,
            deck_context_from_observation(raw, self.vocab),
        )
        self.assertEqual(tokens.deck_context.known_total, 6)
        self.assertEqual(len(tokens.deck_context), 2)


if __name__ == "__main__":
    unittest.main()
