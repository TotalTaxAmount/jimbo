"""Standard-library feature tests plus an optional PyTorch shape test."""

from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.features import (  # noqa: E402
    DEFAULT_DECK,
    DEFAULT_STAKE,
    DECK_VARIANTS,
    FEATURE_CLAMP,
    FEATURE_DIM,
    FEATURE_MANIFEST,
    FEATURE_NAMES,
    FEATURE_SLICES,
    FEATURE_VERSION,
    STAKE_VARIANTS,
    encode_observation,
)
from jimbo_rl.schema import load_jsonl, validate_observation  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v3_sample.jsonl"

try:  # Torch is optional in this environment.
    import torch  # noqa: F401

    _HAS_TORCH = True
except Exception:  # pragma: no cover - depends on the host environment
    _HAS_TORCH = False

if _HAS_TORCH:
    from jimbo_rl.model import (  # noqa: E402
        ValueNet,
        ante_to_index,
        index_to_ante,
    )
    from jimbo_rl.schema import DEPTH_BINS  # noqa: E402
    from jimbo_rl.train import LABEL_MAPPING  # noqa: E402


def _reverse_mapping(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _reverse_mapping(item) for key, item in reversed(list(value.items()))}
    if isinstance(value, list):
        return [_reverse_mapping(item) for item in value]
    return value


def _value_for(features: list[float], name: str) -> float:
    return features[FEATURE_NAMES.index(name)]


class FeatureTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = load_jsonl(FIXTURE)

    def test_manifest_is_contiguous_and_complete(self) -> None:
        self.assertEqual(FEATURE_DIM, len(FEATURE_NAMES))
        self.assertEqual(len(set(FEATURE_NAMES)), FEATURE_DIM)
        self.assertEqual(FEATURE_MANIFEST["feature_dim"], FEATURE_DIM)
        self.assertEqual(FEATURE_MANIFEST["feature_version"], FEATURE_VERSION)

        spans = sorted(FEATURE_SLICES.values(), key=lambda span: span.start)
        cursor = 0
        for span in spans:
            self.assertEqual(span.start, cursor)
            cursor = span.stop
        self.assertEqual(cursor, FEATURE_DIM)

    def test_setup_vocabulary_is_appended_last(self) -> None:
        expected_setup = tuple(
            [f"setup/deck[{deck}]" for deck in DECK_VARIANTS]
            + [f"setup/stake[{stake}]" for stake in STAKE_VARIANTS]
        )
        self.assertEqual(FEATURE_NAMES[-len(expected_setup) :], expected_setup)
        self.assertEqual(FEATURE_DIM, 2531 + 15 + 8)
        self.assertEqual(FEATURE_VERSION, 3)
        self.assertEqual(FEATURE_MANIFEST["feature_version"], 3)
        self.assertEqual(FEATURE_MANIFEST["decks"], list(DECK_VARIANTS))
        self.assertEqual(FEATURE_MANIFEST["stakes"], list(STAKE_VARIANTS))
        self.assertEqual(FEATURE_MANIFEST["default_deck"], "Red")
        self.assertEqual(FEATURE_MANIFEST["default_stake"], "White")
        self.assertEqual(FEATURE_SLICES["setup"].start, 2531)
        self.assertEqual(FEATURE_SLICES["setup"].stop, FEATURE_DIM)

    def test_v2_observation_defaults_setup_to_red_white(self) -> None:
        raw = copy.deepcopy(self.records[0].raw["observation"])
        raw["schema_version"] = 2
        features = encode_observation(raw)

        self.assertEqual(len(features), FEATURE_DIM)
        self.assertEqual(_value_for(features, "setup/deck[Red]"), 1.0)
        self.assertEqual(_value_for(features, "setup/stake[White]"), 1.0)
        self.assertEqual(
            sum(_value_for(features, f"setup/deck[{deck}]") for deck in DECK_VARIANTS),
            1.0,
        )
        self.assertEqual(
            sum(_value_for(features, f"setup/stake[{stake}]") for stake in STAKE_VARIANTS),
            1.0,
        )
        self.assertEqual(DEFAULT_DECK, "Red")
        self.assertEqual(DEFAULT_STAKE, "White")

    def test_v2_and_v3_encode_to_the_same_dimension(self) -> None:
        v2 = copy.deepcopy(self.records[0].raw["observation"])
        v2["schema_version"] = 2
        v3 = copy.deepcopy(v2)
        v3["schema_version"] = 3
        v3["deck"] = "Plasma"
        v3["stake"] = "Gold"

        v2_features = encode_observation(v2)
        v3_features = encode_observation(v3)
        self.assertEqual(len(v2_features), FEATURE_DIM)
        self.assertEqual(len(v3_features), FEATURE_DIM)
        cut = FEATURE_SLICES["setup"].start
        self.assertEqual(v2_features[:cut], v3_features[:cut])

    def test_v3_setup_round_trips_and_one_hots(self) -> None:
        raw = copy.deepcopy(self.records[0].raw["observation"])
        raw["schema_version"] = 3
        raw["deck"] = "Plasma"
        raw["stake"] = "Gold"

        observation = validate_observation(raw)
        self.assertEqual(observation.schema_version, 3)
        self.assertEqual(observation.deck, "Plasma")
        self.assertEqual(observation.stake, "Gold")

        features = encode_observation(observation)
        self.assertEqual(_value_for(features, "setup/deck[Plasma]"), 1.0)
        self.assertEqual(_value_for(features, "setup/stake[Gold]"), 1.0)
        self.assertEqual(
            sum(_value_for(features, f"setup/deck[{deck}]") for deck in DECK_VARIANTS),
            1.0,
        )
        self.assertEqual(
            sum(_value_for(features, f"setup/stake[{stake}]") for stake in STAKE_VARIANTS),
            1.0,
        )

    def test_setup_accepts_rust_display_and_save_id_spellings(self) -> None:
        raw = copy.deepcopy(self.records[0].raw["observation"])
        raw["schema_version"] = 3
        raw["deck"] = "Plasma"
        raw["stake"] = "Gold"
        expected = encode_observation(raw)

        for deck, stake in (
            ("plasma", "gold"),
            ("Plasma Deck", "Gold Stake"),
            ("b_plasma", "7"),
            ("13", "Gold"),
        ):
            with self.subTest(deck=deck, stake=stake):
                variant = copy.deepcopy(raw)
                variant["deck"] = deck
                variant["stake"] = stake
                self.assertEqual(encode_observation(variant), expected)

    def test_unknown_setup_defaults_to_red_white(self) -> None:
        raw = copy.deepcopy(self.records[0].raw["observation"])
        raw["schema_version"] = 3
        raw["deck"] = "FutureDeck"
        raw["stake"] = "FutureStake"
        features = encode_observation(raw)

        self.assertEqual(_value_for(features, "setup/deck[Red]"), 1.0)
        self.assertEqual(_value_for(features, "setup/stake[White]"), 1.0)

    def test_encoding_is_fixed_shape_and_finite(self) -> None:
        for record in self.records:
            features = encode_observation(record.observation)
            self.assertEqual(len(features), FEATURE_DIM)
            self.assertTrue(all(math.isfinite(value) for value in features))
            self.assertTrue(all(abs(value) <= FEATURE_CLAMP for value in features))

    def test_encoding_is_independent_of_dict_order(self) -> None:
        raw = self.records[1].raw["observation"]
        reordered = _reverse_mapping(raw)
        self.assertEqual(
            encode_observation(raw),
            encode_observation(reordered),
        )

    def test_unknown_categorical_goes_to_unknown_bucket(self) -> None:
        raw = copy.deepcopy(self.records[1].raw["observation"])
        raw["stage"] = "future_stage"
        features = encode_observation(raw)
        self.assertEqual(_value_for(features, "global/stage[unknown]"), 1.0)
        stage_names = [
            name for name in FEATURE_NAMES if name.startswith("global/stage[")
        ]
        self.assertEqual(sum(_value_for(features, name) for name in stage_names), 1.0)

    def test_visible_card_identity_is_encoded(self) -> None:
        raw = copy.deepcopy(self.records[1].raw["observation"])
        card = raw["hand"][0]
        self.assertFalse(card["hidden"])
        features = encode_observation(raw)
        rank_name = f"hand/slots/0/card/rank[{card['rank']}]"
        suit_name = f"hand/slots/0/card/suit[{card['suit']}]"
        self.assertEqual(_value_for(features, rank_name), 1.0)
        self.assertEqual(_value_for(features, suit_name), 1.0)

    def test_hidden_card_writes_zero_identity(self) -> None:
        raw = copy.deepcopy(self.records[1].raw["observation"])
        card = raw["hand"][0]
        card.update(
            {
                "hidden": True,
                "id": None,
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
        raw["hidden_card_count"] = max(1, raw["hidden_card_count"])
        features = encode_observation(raw)

        identity_names = [
            name for name in FEATURE_NAMES if name.startswith("hand/slots/0/card/")
        ]
        self.assertTrue(identity_names)
        for name in identity_names:
            self.assertEqual(_value_for(features, name), 0.0, name)
        self.assertEqual(_value_for(features, "hand/slots/0/hidden"), 1.0)
        self.assertEqual(_value_for(features, "hand/slots/0/identity_known"), 0.0)

    def test_hidden_card_ignores_leaked_placeholder_identity(self) -> None:
        raw = copy.deepcopy(self.records[1].raw["observation"])
        raw["hand"][0].update(
            {
                "hidden": True,
                "id": None,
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
        raw["hidden_card_count"] = max(1, raw["hidden_card_count"])
        baseline = encode_observation(raw)

        # Even if a buggy upstream encoder filled in placeholder identity, the
        # feature encoder must gate on ``hidden`` and ignore it.
        raw["hand"][0]["rank"] = "ace"
        raw["hand"][0]["suit"] = "heart"
        raw["hand"][0]["id"] = 999
        self.assertEqual(encode_observation(raw), baseline)

    def test_hidden_joker_identity_is_masked(self) -> None:
        raw = copy.deepcopy(self.records[3].raw["observation"])
        joker = raw["jokers"][0]
        joker.update(
            {
                "hidden": True,
                "key": "hidden",
                "name": "hidden",
                "edition": "hidden",
                "rarity": "hidden",
                "state": None,
                "cost": 0,
                "sell_value": 0,
                "stickers": {"eternal": False, "perishable": False, "rental": False},
            }
        )
        raw["hidden_joker_count"] = 1
        baseline = encode_observation(raw)
        joker["key"] = "j_identity_that_must_not_leak"
        joker["name"] = "Leaky"
        self.assertEqual(encode_observation(raw), baseline)

        identity_names = [
            name for name in FEATURE_NAMES if name.startswith("jokers/slots/0/identity[")
        ]
        self.assertTrue(identity_names)
        for name in identity_names:
            self.assertEqual(_value_for(baseline, name), 0.0)

    def _micro_names(self) -> list[str]:
        return [name for name in FEATURE_NAMES if name.startswith("micro/")]

    def test_v1_observation_encodes_zero_micro_block(self) -> None:
        raw = copy.deepcopy(self.records[0].raw["observation"])
        self.assertEqual(raw["schema_version"], 1)
        features = encode_observation(raw)
        names = self._micro_names()
        self.assertEqual(len(names), 8)
        for name in names:
            self.assertEqual(_value_for(features, name), 0.0, name)

    def test_v2_shop_observation_encodes_last_blind(self) -> None:
        raw = copy.deepcopy(self.records[0].raw["observation"])
        self.assertEqual(raw["stage"], "shop")
        raw["schema_version"] = 2
        raw["micro_context"] = {
            "last_blind": {
                "p_clear": 0.25,
                "expected_cash": 9.0,
                "margin": 99.0,
                "cleared": True,
                "ante": 2,
                "blind": "big",
            },
            "current_blind": {"p_clear": 0.9, "expected_cash": 7.0},
        }
        features = encode_observation(raw)

        self.assertEqual(_value_for(features, "micro/last/present"), 1.0)
        self.assertEqual(_value_for(features, "micro/last/p_clear"), 0.25)
        self.assertAlmostEqual(
            _value_for(features, "micro/last/expected_cash_log10p1"),
            math.log10(10.0),
        )
        self.assertAlmostEqual(
            _value_for(features, "micro/last/margin_log10p1"),
            math.log10(100.0),
        )
        self.assertEqual(_value_for(features, "micro/last/cleared"), 1.0)

        self.assertEqual(_value_for(features, "micro/current/present"), 0.0)
        self.assertEqual(_value_for(features, "micro/current/p_clear"), 0.0)
        self.assertEqual(
            _value_for(features, "micro/current/expected_cash_log10p1"), 0.0
        )

    def test_v2_blind_observation_encodes_current_blind(self) -> None:
        raw = copy.deepcopy(self.records[2].raw["observation"])
        self.assertEqual(raw["stage"], "blind")
        raw["schema_version"] = 2
        raw["micro_context"] = {
            "last_blind": {
                "p_clear": 1.0,
                "expected_cash": 9.0,
                "margin": 99.0,
                "cleared": True,
                "ante": 2,
                "blind": "big",
            },
            "current_blind": {"p_clear": 0.6, "expected_cash": 4.0},
        }
        features = encode_observation(raw)

        self.assertEqual(_value_for(features, "micro/current/present"), 1.0)
        self.assertEqual(_value_for(features, "micro/current/p_clear"), 0.6)
        self.assertAlmostEqual(
            _value_for(features, "micro/current/expected_cash_log10p1"),
            math.log10(5.0),
        )

        self.assertEqual(_value_for(features, "micro/last/present"), 0.0)
        self.assertEqual(_value_for(features, "micro/last/p_clear"), 0.0)
        self.assertEqual(_value_for(features, "micro/last/cleared"), 0.0)

    def test_micro_block_is_phase_gated(self) -> None:
        raw = copy.deepcopy(self.records[0].raw["observation"])
        raw["schema_version"] = 2
        raw["micro_context"] = {
            "last_blind": {
                "p_clear": 1.0,
                "expected_cash": 9.0,
                "margin": 99.0,
                "cleared": True,
                "ante": 2,
                "blind": "big",
            },
            "current_blind": {"p_clear": 0.6, "expected_cash": 4.0},
        }

        for stage in ("end", "tarot_hand", "spectral_hand"):
            raw["stage"] = stage
            features = encode_observation(raw)
            for name in self._micro_names():
                self.assertEqual(_value_for(features, name), 0.0, f"{stage} {name}")

        # At a blind only the current estimate survives.
        raw["stage"] = "blind"
        features = encode_observation(raw)
        self.assertEqual(_value_for(features, "micro/last/present"), 0.0)
        self.assertEqual(_value_for(features, "micro/current/present"), 1.0)

    def test_micro_values_are_clamped_and_finite(self) -> None:
        raw = copy.deepcopy(self.records[0].raw["observation"])
        raw["schema_version"] = 2
        raw["micro_context"] = {
            "last_blind": {
                "p_clear": 4.0,
                "expected_cash": -50.0,
                "margin": 1e12,
                "cleared": True,
                "ante": 1,
                "blind": "small",
            },
            "current_blind": {"p_clear": -2.0, "expected_cash": -1.0},
        }
        features = encode_observation(raw)
        self.assertEqual(_value_for(features, "micro/last/p_clear"), 1.0)
        self.assertEqual(_value_for(features, "micro/last/expected_cash_log10p1"), 0.0)
        self.assertEqual(
            _value_for(features, "micro/last/margin_log10p1"), FEATURE_CLAMP
        )
        for name in self._micro_names():
            value = _value_for(features, name)
            self.assertTrue(math.isfinite(value), name)
            self.assertLessEqual(abs(value), FEATURE_CLAMP, name)


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class ModelTestCase(unittest.TestCase):
    def test_model_heads_and_expected_ante(self) -> None:
        model = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(32,), dropout=0.0)
        model.eval()
        features = torch.zeros((2, FEATURE_DIM), dtype=torch.float32)
        win_logits, depth_logits = model(features)
        self.assertEqual(tuple(win_logits.shape), (2,))
        self.assertEqual(DEPTH_BINS, 38)
        self.assertEqual(tuple(depth_logits.shape), (2, 38))
        probabilities = model.depth_probabilities(depth_logits)
        self.assertTrue(torch.allclose(probabilities.sum(dim=-1), torch.ones(2)))
        expected = model.expected_ante(depth_logits)
        self.assertTrue(bool(((expected >= 1) & (expected <= 38)).all()))

    def test_ante_index_round_trip(self) -> None:
        for ante in (1, 7, 38):
            self.assertEqual(ante_to_index(ante), ante - 1)
            self.assertEqual(index_to_ante(ante_to_index(ante)), ante)
            self.assertEqual(index_to_ante(ante - 1), ante)

    def test_label_mapping_uses_full_depth_range(self) -> None:
        depth = LABEL_MAPPING["depth"]
        self.assertEqual(depth["min_ante"], 1)
        self.assertEqual(depth["max_ante"], 38)
        self.assertEqual(depth["bins"], 38)
        self.assertEqual(depth["index_offset"], 1)


if __name__ == "__main__":
    unittest.main()
