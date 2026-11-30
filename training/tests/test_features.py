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
    FEATURE_CLAMP,
    FEATURE_DIM,
    FEATURE_MANIFEST,
    FEATURE_NAMES,
    FEATURE_SLICES,
    FEATURE_VERSION,
    encode_observation,
)
from jimbo_rl.schema import load_jsonl  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = (
    REPOSITORY_ROOT / "src" / "engine" / "macros" / "fixtures" / "transitions_v3_sample.jsonl"
)

try:  # Torch is optional in this environment.
    import torch  # noqa: F401

    _HAS_TORCH = True
except Exception:  # pragma: no cover - depends on the host environment
    _HAS_TORCH = False

if _HAS_TORCH:
    from jimbo_rl.model import ValueNet  # noqa: E402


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


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class ModelTestCase(unittest.TestCase):
    def test_model_heads_and_expected_ante(self) -> None:
        model = ValueNet(input_dim=FEATURE_DIM, hidden_sizes=(32,), dropout=0.0)
        model.eval()
        features = torch.zeros((2, FEATURE_DIM), dtype=torch.float32)
        win_logits, depth_logits = model(features)
        self.assertEqual(tuple(win_logits.shape), (2,))
        self.assertEqual(tuple(depth_logits.shape), (2, 32))
        probabilities = model.depth_probabilities(depth_logits)
        self.assertTrue(torch.allclose(probabilities.sum(dim=-1), torch.ones(2)))
        expected = model.expected_ante(depth_logits)
        self.assertTrue(bool(((expected >= 7) & (expected <= 38)).all()))


if __name__ == "__main__":
    unittest.main()
