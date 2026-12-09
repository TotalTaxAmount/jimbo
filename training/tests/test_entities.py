"""Tests for the standard-library entity token schema."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.dataset import load_runs  # noqa: E402
from jimbo_rl.deck_context import (  # noqa: E402
    DeckContext,
    deck_context_from_observation,
)
from jimbo_rl.entities import (  # noqa: E402
    CATEGORY_INDEX,
    CATEGORY_NAMES,
    LEGACY_TOKEN_CAPS,
    MAX_ENTITY_TOKENS,
    NUM_CATEGORIES,
    PAD_ID,
    TOKEN_CAPS,
    TOKEN_FEATURE_DIM,
    TOKEN_FEATURE_INDEX,
    TOKEN_KINDS,
    UNK_ID,
    EntityVocab,
    collate_entity_tokens,
    tokenize_observation,
)
from jimbo_rl.features import FEATURE_DIM, encode_observation  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


def _raw(record) -> dict:
    return copy.deepcopy(record.raw["observation"])


class EntityVocabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.build = load_runs([FIXTURE])
        cls.run_group = cls.build.runs[0]
        cls.observations = [record.observation for record in cls.run_group.records]
        cls.vocab = EntityVocab.from_runs(cls.build.runs)

    def test_pad_unknown_known_and_decode(self) -> None:
        self.assertEqual(self.vocab.encode("stage", ""), PAD_ID)
        self.assertEqual(self.vocab.encode("stage", None), PAD_ID)
        self.assertEqual(self.vocab.encode("stage", "not_a_stage"), UNK_ID)
        known = self.vocab.encode("stage", "shop")
        self.assertGreaterEqual(known, 2)
        self.assertEqual(self.vocab.decode("stage", known), "shop")
        self.assertIsNone(self.vocab.decode("stage", PAD_ID))
        self.assertIsNone(self.vocab.decode("stage", UNK_ID))
        # Case/space-insensitive encoding.
        self.assertEqual(self.vocab.encode("deck", " red "), self.vocab.encode("deck", "Red"))

    def test_round_trip_and_determinism(self) -> None:
        payload = self.vocab.to_dict()
        restored = EntityVocab.from_dict(payload)
        self.assertEqual(restored, self.vocab)
        self.assertEqual(restored.category_sizes, self.vocab.category_sizes)
        rebuilt = EntityVocab.from_runs(self.build.runs)
        self.assertEqual(rebuilt.to_dict(), payload)
        self.assertEqual(len(payload["category_names"]), NUM_CATEGORIES)
        self.assertEqual(tuple(payload["category_names"]), CATEGORY_NAMES)

    def test_vocab_is_train_only(self) -> None:
        record = next(
            record for record in self.run_group.records if record.observation.jokers
        )
        train = copy.deepcopy(record.raw["observation"])
        holdout = copy.deepcopy(train)
        train["jokers"] = [copy.deepcopy(train["jokers"][0])]
        train["jokers"][0]["key"] = "j_train_only"
        holdout["jokers"] = [copy.deepcopy(holdout["jokers"][0])]
        holdout["jokers"][0]["key"] = "j_holdout_only"

        vocab = EntityVocab.from_observations([train])
        self.assertGreaterEqual(vocab.encode("joker", "j_train_only"), 2)
        self.assertEqual(vocab.encode("joker", "j_holdout_only"), UNK_ID)

    def test_category_sizes_include_pad_and_unknown(self) -> None:
        self.assertEqual(len(self.vocab.category_sizes), NUM_CATEGORIES)
        for size, entries in zip(
            self.vocab.category_sizes, self.vocab.to_dict()["categories"].values()
        ):
            self.assertEqual(size, len(entries) + 2)

    def test_token_caps_are_fixed(self) -> None:
        self.assertEqual(MAX_ENTITY_TOKENS, sum(TOKEN_CAPS.values()))
        self.assertEqual(set(TOKEN_CAPS), set(TOKEN_KINDS))

    def test_new_vocab_uses_current_caps_and_legacy_vocab_keeps_old(self) -> None:
        self.assertEqual(self.vocab.token_schema_version, 2)
        self.assertEqual(
            dict(self.vocab.token_caps), dict(TOKEN_CAPS)
        )
        payload = self.vocab.to_dict()
        payload.pop("token_caps")
        payload.pop("token_schema_version")
        legacy = EntityVocab.from_dict(payload)
        self.assertEqual(legacy.token_schema_version, 1)
        self.assertEqual(
            dict(legacy.token_caps), dict(LEGACY_TOKEN_CAPS)
        )
        self.assertEqual(legacy.total_tokens, 89)


class EntityTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.build = load_runs([FIXTURE])
        cls.run_group = cls.build.runs[0]
        cls.vocab = EntityVocab.from_runs(cls.build.runs)
        cls.shop_record = next(
            record
            for record in cls.run_group.records
            if record.observation.stage == "shop"
        )
        cls.first = cls.shop_record.observation
        cls.second = next(
            record.observation
            for record in cls.run_group.records
            if record.observation.stage == "pack_open"
        )
        cls.hand_record = next(
            record
            for record in cls.run_group.records
            if record.observation.stage == "blind" and record.observation.hand
        )
        cls.hand = cls.hand_record.observation

    def test_global_token_carries_flat_vector(self) -> None:
        tokens = tokenize_observation(self.first, self.vocab)
        global_token = tokens.tokens[0]
        self.assertEqual(global_token.kind, "GLOBAL")
        self.assertEqual(len(tokens.global_features), FEATURE_DIM)
        self.assertEqual(
            list(tokens.global_features), encode_observation(self.first)
        )
        self.assertEqual(
            list(global_token.features), [0.0] * TOKEN_FEATURE_DIM
        )
        self.assertEqual(
            global_token.category_ids[CATEGORY_INDEX["stage"]],
            self.vocab.encode("stage", self.first.stage),
        )

    def test_token_counts_follow_observation(self) -> None:
        tokens = tokenize_observation(self.second, self.vocab)
        counts = tokens.kind_counts()
        self.assertEqual(counts["GLOBAL"], 1)
        self.assertEqual(counts["JOKER"], len(self.second.jokers))
        self.assertEqual(counts["CARD"], len(self.second.hand))
        self.assertEqual(
            counts["CONSUMABLE"],
            len(self.second.consumables) + len(self.second.negative_consumables),
        )
        expected_shop = sum(
            len(self.second.shop.get(category, ()))
            for category in (
                "jokers",
                "consumables",
                "vouchers",
                "playing_cards",
                "packs",
            )
        )
        self.assertEqual(counts["SHOP"], expected_shop)
        self.assertEqual(counts["VOUCHER"], len(self.second.vouchers))
        expected_tags = list(self.second.tags)
        for field in ("small_blind_tag", "big_blind_tag"):
            value = getattr(self.second, field)
            if value:
                expected_tags.append(value)
        self.assertEqual(counts["TAG"], len(expected_tags))
        self.assertEqual(
            counts["PACK"],
            len(self.second.open_pack["contents"])
            if self.second.open_pack
            else 0,
        )
        self.assertEqual(sum(counts.values()), len(tokens.tokens))

    def test_joker_order_is_preserved_and_duplicates_kept(self) -> None:
        raw = _raw(self.shop_record)
        first_key = raw["jokers"][0]["key"]
        second_key = raw["jokers"][1]["key"]

        raw["jokers"] = [copy.deepcopy(raw["jokers"][0]) for _ in range(2)]
        raw["jokers"][0]["key"] = second_key
        raw["jokers"][0]["order"] = 0
        raw["jokers"][1]["key"] = first_key
        raw["jokers"][1]["order"] = 1
        forward = tokenize_observation(raw, self.vocab)

        raw["jokers"] = list(reversed(raw["jokers"]))
        reversed_tokens = tokenize_observation(raw, self.vocab)

        def keys(tokens):
            return [
                token.category_ids[CATEGORY_INDEX["joker"]]
                for token in tokens.tokens
                if token.kind == "JOKER"
            ]

        self.assertEqual(
            keys(forward),
            [
                self.vocab.encode("joker", second_key),
                self.vocab.encode("joker", first_key),
            ],
        )
        self.assertEqual(keys(reversed_tokens), list(reversed(keys(forward))))

        duplicate = copy.deepcopy(raw["jokers"][0])
        raw["jokers"] = [duplicate, copy.deepcopy(duplicate)]
        duplicated = tokenize_observation(raw, self.vocab)
        self.assertEqual(duplicated.kind_counts()["JOKER"], 2)

    def test_hidden_card_identity_is_masked(self) -> None:
        raw = _raw(self.hand_record)
        card = raw["hand"][0]
        card.update(
            {
                "hidden": True,
                "rank": None,
                "suit": None,
                "enhancement": None,
                "edition": None,
                "seal": None,
                "debuff": False,
                "bonus_chips": 0,
            }
        )
        raw["hidden_hand_count"] = 1
        tokens = tokenize_observation(raw, self.vocab)
        card_tokens = [
            token for token in tokens.tokens if token.kind == "CARD"
        ]
        self.assertEqual(len(card_tokens), len(raw["hand"]))
        hidden = card_tokens[0]
        self.assertTrue(hidden.valid)
        self.assertEqual(hidden.features[TOKEN_FEATURE_INDEX["hidden"]], 1.0)
        for axis in ("rank", "suit", "enhancement", "edition", "seal"):
            self.assertEqual(hidden.category_ids[CATEGORY_INDEX[axis]], PAD_ID)

        visible = card_tokens[1]
        for axis in ("rank", "suit", "enhancement", "edition", "seal"):
            self.assertGreaterEqual(visible.category_ids[CATEGORY_INDEX[axis]], 2)

    def test_shop_tokens_keep_category_and_offer_order(self) -> None:
        tokens = tokenize_observation(self.first, self.vocab)
        shop_tokens = [
            token for token in tokens.tokens if token.kind == "SHOP"
        ]
        expected_keys = [
            offer["key"]
            for category in (
                "jokers",
                "consumables",
                "vouchers",
                "playing_cards",
                "packs",
            )
            for offer in self.first.shop.get(category, ())
        ]
        self.assertEqual(
            [token.category_ids[CATEGORY_INDEX["shop"]] for token in shop_tokens],
            [self.vocab.encode("shop", key) for key in expected_keys],
        )
        expected_categories = [
            category
            for category in (
                "jokers",
                "consumables",
                "vouchers",
                "playing_cards",
                "packs",
            )
            for _ in self.first.shop.get(category, ())
        ]
        self.assertEqual(
            [
                token.category_ids[CATEGORY_INDEX["shop_category"]]
                for token in shop_tokens
            ],
            [self.vocab.encode("shop_category", name) for name in expected_categories],
        )

    def test_pack_contents_are_pack_tokens(self) -> None:
        tokens = tokenize_observation(self.second, self.vocab)
        pack_tokens = [token for token in tokens.tokens if token.kind == "PACK"]
        contents = self.second.open_pack["contents"]
        self.assertEqual(len(pack_tokens), len(contents))
        self.assertEqual(
            [token.category_ids[CATEGORY_INDEX["pack"]] for token in pack_tokens],
            [self.vocab.encode("pack", content["key"]) for content in contents],
        )
        self.assertEqual(pack_tokens[0].position, 0)
        self.assertEqual(pack_tokens[-1].position, len(contents) - 1)

    def test_extra_entities_are_capped_not_deduplicated(self) -> None:
        raw = _raw(self.shop_record)
        joker = copy.deepcopy(raw["jokers"][0])
        raw["jokers"] = [
            {**copy.deepcopy(joker), "order": index}
            for index in range(TOKEN_CAPS["JOKER"] + 5)
        ]
        tokens = tokenize_observation(raw, self.vocab)
        self.assertEqual(tokens.kind_counts()["JOKER"], TOKEN_CAPS["JOKER"])
        self.assertEqual(
            [token.position for token in tokens.tokens if token.kind == "JOKER"],
            list(range(TOKEN_CAPS["JOKER"])),
        )

    def test_collate_padding_preserves_valid_tokens(self) -> None:
        first = tokenize_observation(self.first, self.vocab)
        second = tokenize_observation(self.second, self.vocab)
        single = collate_entity_tokens([first])
        padded = collate_entity_tokens([first, second])

        valid = len(first)
        self.assertGreaterEqual(padded.max_tokens, single.max_tokens)
        self.assertEqual(single.max_tokens, valid)
        for row in (single, padded):
            self.assertEqual(len(row.type_ids), row.batch_size)
            self.assertEqual(len(row.category_ids[0]), row.max_tokens)
            self.assertEqual(len(row.category_ids[0][0]), NUM_CATEGORIES)
            self.assertEqual(len(row.features[0][0]), TOKEN_FEATURE_DIM)
            self.assertEqual(len(row.global_features[0]), FEATURE_DIM)

        self.assertEqual(padded.type_ids[0][:valid], single.type_ids[0])
        self.assertEqual(
            padded.category_ids[0][:valid], single.category_ids[0]
        )
        self.assertEqual(padded.features[0][:valid], single.features[0])
        self.assertEqual(padded.positions[0][:valid], single.positions[0])
        self.assertEqual(padded.valid_mask[0][:valid], single.valid_mask[0])
        self.assertEqual(padded.global_features[0], single.global_features[0])

        for row in range(padded.batch_size):
            self.assertTrue(
                all(
                    padded.valid_mask[row][
                        : padded.token_counts[row]
                    ]
                )
            )
            for position in range(padded.token_counts[row], padded.max_tokens):
                self.assertFalse(padded.valid_mask[row][position])
                self.assertEqual(padded.type_ids[row][position], PAD_ID)
                self.assertEqual(padded.positions[row][position], 0)

    def test_legacy_observation_has_empty_deck_context(self) -> None:
        tokens = tokenize_observation(self.first, self.vocab)
        self.assertEqual(tokens.deck_context, DeckContext.empty())
        self.assertTrue(tokens.deck_context.is_empty)
        self.assertEqual(len(tokens.deck_context), 0)
        self.assertEqual(tokens.deck_context.known_total, 0)
        # Direct construction without the new field still works.
        direct = type(tokens)(
            tokens=tokens.tokens, global_features=tokens.global_features
        )
        self.assertEqual(direct.deck_context, DeckContext.empty())

    def test_tokenizer_fills_deck_context(self) -> None:
        raw = _raw(self.shop_record)
        raw["deck_cards"] = [
            {
                "rank": "ace",
                "suit": "spade",
                "enhancement": "none",
                "edition": "base",
                "seal": "none",
                "count": 4,
            },
            {
                "rank": "two",
                "suit": "heart",
                "enhancement": "steel",
                "edition": "base",
                "seal": "none",
                "count": 2,
            },
        ]
        tokens = tokenize_observation(raw, self.vocab)
        expected = deck_context_from_observation(raw, self.vocab)
        self.assertEqual(tokens.deck_context, expected)
        self.assertEqual(tokens.deck_context.known_total, 6)
        self.assertEqual(len(tokens.deck_context), 2)
        self.assertEqual(
            tokens.deck_context.entries[0].signature[0],
            self.vocab.encode("rank", "two"),
        )

    def test_collate_pads_variable_deck_entries(self) -> None:
        first_raw = _raw(self.shop_record)
        second_raw = _raw(self.shop_record)
        first_raw["deck_cards"] = [
            {
                "rank": "ace",
                "suit": "spade",
                "enhancement": "none",
                "edition": "base",
                "seal": "none",
                "count": 4,
            },
            {
                "rank": "two",
                "suit": "heart",
                "enhancement": "none",
                "edition": "base",
                "seal": "none",
                "count": 1,
            },
        ]
        second_raw["deck_cards"] = [
            {
                "rank": rank,
                "suit": suit,
                "enhancement": "none",
                "edition": "base",
                "seal": "none",
                "count": index + 1,
            }
            for index, (rank, suit) in enumerate(
                [
                    ("two", "club"),
                    ("three", "club"),
                    ("four", "club"),
                    ("five", "club"),
                ]
            )
        ]
        first = tokenize_observation(first_raw, self.vocab)
        second = tokenize_observation(second_raw, self.vocab)
        batch = collate_entity_tokens([first, second])

        self.assertEqual(len(batch.deck_signatures), batch.batch_size)
        self.assertEqual(len(batch.deck_signatures[0]), 4)
        self.assertEqual(len(batch.deck_signatures[1]), 4)
        self.assertEqual(len(batch.deck_signatures[0][0]), 5)
        self.assertEqual(len(batch.deck_counts[0]), 4)
        self.assertEqual(len(batch.deck_mask[0]), 4)

        for row, tokens in ((0, first), (1, second)):
            entries = tokens.deck_context.entries
            for index, entry in enumerate(entries):
                self.assertEqual(
                    batch.deck_signatures[row][index], entry.signature
                )
                self.assertEqual(batch.deck_counts[row][index], entry.count)
                self.assertTrue(batch.deck_mask[row][index])
            for index in range(len(entries), 4):
                self.assertEqual(
                    batch.deck_signatures[row][index], (PAD_ID,) * 5
                )
                self.assertEqual(batch.deck_counts[row][index], 0)
                self.assertFalse(batch.deck_mask[row][index])

    def test_collate_fills_deck_arrays_for_all_empty_contexts(self) -> None:
        first = tokenize_observation(self.first, self.vocab)
        second = tokenize_observation(self.second, self.vocab)
        batch = collate_entity_tokens([first, second])
        self.assertEqual(batch.deck_signatures, ((), ()))
        self.assertEqual(batch.deck_counts, ((), ()))
        self.assertEqual(batch.deck_mask, ((), ()))
        self.assertEqual(len(batch.deck_signatures), batch.batch_size)


if __name__ == "__main__":
    unittest.main()
