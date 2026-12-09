"""Tests for the entity value+Q training path (skipped without PyTorch)."""

from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.dataset import RunGroup, Sample, load_runs  # noqa: E402
from jimbo_rl.entities import EntityVocab  # noqa: E402
from jimbo_rl.policy import QTarget, encode_action  # noqa: E402
from jimbo_rl.schema import DEPTH_BINS  # noqa: E402

try:  # Torch is optional in this environment.
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover - depends on the host environment
    _HAS_TORCH = False

if _HAS_TORCH:
    from jimbo_rl.entity_transformer import (  # noqa: E402
        EntityTransformer,
        EntityTransformerConfig,
    )
    from jimbo_rl.train_entity import (  # noqa: E402
        _concat_padded_actions,
        _model_config,
        batch_loss,
        build_arg_parser,
        collect_samples,
        encode_samples,
        evaluate,
        make_batch,
        make_loader,
        main,
        pre_tokenize,
    )

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


class _Obs(dict):
    @property
    def stage(self) -> str:
        return str(self.get("stage", ""))


def _observation(joker_key: str = "j_mad", *, stage: str = "shop") -> _Obs:
    return _Obs(
        {
            "schema_version": 3,
            "schema_name": "jimbo.macro.observation",
            "stage": stage,
            "deck": "Red",
            "stake": "White",
            "ante": 2,
            "ante_end": 8,
            "round": 1,
            "blind": None,
            "next_blind": "small",
            "boss": "Fish",
            "blind_target": 800.0,
            "score": 0.0,
            "log10p1_target": 2.903,
            "log10p1_score": 0.0,
            "score_ratio": 0.0,
            "hands_left": 4,
            "discards_left": 7,
            "hands_per_round": 4,
            "discards_per_round": 7,
            "money": 16,
            "debt": 0,
            "interest_max": 5,
            "interest_boundary_distance": 4,
            "money_over_interest_cap": 1.0,
            "reroll_cost": 5,
            "free_rerolls": 0,
            "deck_size": 52,
            "draw_pile_size": 48,
            "hand_count": 1,
            "hand_size_limit": 7,
            "discard_pile_size": 0,
            "joker_slots": 5,
            "consumable_slots": 2,
            "hand_levels": [],
            "vouchers": [],
            "tags": [],
            "small_blind_tag": "",
            "big_blind_tag": "",
            "skips": 0,
            "run_stats": {},
            "jokers": [
                {
                    "order": 0,
                    "key": joker_key,
                    "name": joker_key,
                    "hidden": False,
                    "edition": "base",
                    "stickers": {
                        "eternal": False,
                        "perishable": False,
                        "rental": False,
                    },
                    "state": {
                        "counter": 0.0,
                        "aux": 0.0,
                        "selector": None,
                        "sell_bonus": 0,
                    },
                    "sell_value": 2,
                    "cost": 4,
                    "rarity": "common",
                }
            ],
            "consumables": [],
            "negative_consumables": [],
            "shop": {},
            "open_pack": None,
            "deck_composition": {"total": 0},
            "hand": [
                {
                    "id": 1,
                    "position": 0,
                    "rank": "ace",
                    "suit": "spade",
                    "enhancement": "none",
                    "edition": "base",
                    "seal": "none",
                    "hidden": False,
                    "debuff": False,
                    "bonus_chips": 0,
                }
            ],
            "hidden_hand_count": 0,
            "hidden_card_count": 0,
            "hidden_joker_count": 0,
        }
    )


def _depth(index: int) -> tuple[float, ...]:
    values = [0.0] * DEPTH_BINS
    values[index] = 1.0
    return tuple(values)


def _q_target() -> QTarget:
    actions = [
        {"index": 0, "key": "cash_out", "action": "CashOut"},
        {
            "index": 1,
            "key": "buy_joker_0",
            "action": {"BuyJoker": 0},
        },
    ]
    return QTarget(
        action_features=tuple(encode_action(action) for action in actions),
        action_mask=(True, True),
        q_win=(0.2, 0.8),
        q_depth=(_depth(2), _depth(4)),
        legal_indices=(0, 1),
        keys=("cash_out", "buy_joker_0"),
        stage="shop",
    )


def _sample(
    *,
    observation: _Obs | None = None,
    q: QTarget | None = None,
    win: int = 1,
    depth: int = 3,
    run_id: str = "run-1",
    step: int = 0,
) -> Sample:
    observation = observation or _observation()
    return Sample(
        run_id=run_id,
        seed=1,
        step=step,
        stage=observation.stage,
        observation=observation,
        exploratory=False,
        win_label=win,
        depth_label=depth,
        depth_label_raw=depth,
        depth_label_exact=True,
        end_reason="win",
        is_next_observation=False,
        q=q,
    )


def _stat(key: str, legal_index: int) -> dict[str, object]:
    return {
        "key": key,
        "legal_index": legal_index,
        "trials": 2,
        "mean_final_ante": 2.0,
        "final_antes": [2, 2],
        "wins": 0,
    }


def _run_with_chosen(
    chosen_index: int,
    chosen_action: object,
) -> RunGroup:
    actions = (
        {"index": 0, "key": "cash_out", "action": "CashOut"},
        {"index": 1, "key": "buy_joker_0", "action": {"BuyJoker": 0}},
    )
    record = SimpleNamespace(
        run_id="run-1",
        seed=1,
        step=0,
        stage="shop",
        observation=_observation(),
        next_observation=None,
        legal_actions=actions,
        search={
            "stats": [_stat("cash_out", 0), _stat("buy_joker_0", 1)],
            "ante_cap": 8,
        },
        exploratory=False,
        chosen_action_index=chosen_index,
        chosen_action=chosen_action,
    )
    return RunGroup(
        run_id="run-1",
        seed=1,
        records=(record,),
        terminal=None,
        win_label=1,
        depth_label=3,
        depth_label_raw=3,
        depth_label_exact=True,
        end_reason="win",
        labeled=True,
        exclusion_reason=None,
    )


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class TrainEntityTests(unittest.TestCase):
    def _model(self, vocab: EntityVocab) -> EntityTransformer:
        torch.manual_seed(0)
        config = EntityTransformerConfig.from_vocab(
            vocab,
            d_model=32,
            nhead=4,
            layers=1,
            ff=64,
            dropout=0.0,
            max_tokens=256,
            max_positions=256,
        )
        return EntityTransformer(config)

    def test_value_and_q_loss_finite_and_missing_q_masked(self) -> None:
        first = _sample(q=_q_target(), step=0)
        second = _sample(q=None, step=1, win=0, depth=5)
        vocab = EntityVocab.from_observations(
            [first.observation, second.observation]
        )
        data = encode_samples([first, second])
        batch = make_batch(data, [0, 1], vocab)

        self.assertEqual(batch.q_loss_mask.shape, (2, 2))
        self.assertTrue(bool(batch.q_loss_mask[0].all()))
        self.assertFalse(bool(batch.q_loss_mask[1].any()))
        self.assertTrue(bool(batch.action_mask[0].all()))
        self.assertFalse(bool(batch.action_mask[1].any()))

        model = self._model(vocab)
        loss, components = batch_loss(
            model,
            batch,
            pos_weight=1.0,
            depth_loss_weight=1.0,
            q_loss_weight=0.5,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(components["q_count"], 2.0)
        self.assertEqual(components["win_count"], 2.0)
        self.assertEqual(components["depth_count"], 2.0)
        self.assertGreater(components["q_loss"], 0.0)
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(bool(torch.isfinite(grad).all()) for grad in gradients))

    def test_all_missing_q_gives_zero_q_loss(self) -> None:
        samples = [_sample(q=None, step=0), _sample(q=None, step=1, win=0)]
        vocab = EntityVocab.from_observations(
            [sample.observation for sample in samples]
        )
        data = encode_samples(samples)
        batch = make_batch(data, [0, 1], vocab)
        self.assertEqual(data.action_count, 0)
        self.assertFalse(bool(batch.q_loss_mask.any()))
        model = self._model(vocab)
        loss, components = batch_loss(model, batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(components["q_count"], 0.0)
        self.assertEqual(components["q_loss"], 0.0)

    def test_chosen_action_does_not_change_loss(self) -> None:
        run_a = _run_with_chosen(0, "CashOut")
        run_b = _run_with_chosen(1, {"BuyJoker": 0})
        samples_a = collect_samples([run_a])
        samples_b = collect_samples([run_b])
        self.assertEqual(samples_a[0].q, samples_b[0].q)

        data_a = encode_samples(samples_a)
        data_b = encode_samples(samples_b)
        for field in (
            "win_targets",
            "depth_targets",
            "win_mask",
            "depth_mask",
            "action_features",
            "action_mask",
            "q_win_targets",
            "q_depth_targets",
            "q_loss_mask",
        ):
            self.assertTrue(
                torch.equal(getattr(data_a, field), getattr(data_b, field)),
                field,
            )

        vocab = EntityVocab.from_observations([samples_a[0].observation])
        batch_a = make_batch(data_a, [0], vocab)
        batch_b = make_batch(data_b, [0], vocab)
        model = self._model(vocab).eval()
        loss_a, components_a = batch_loss(model, batch_a)
        loss_b, components_b = batch_loss(model, batch_b)
        torch.testing.assert_close(loss_a, loss_b)
        self.assertEqual(components_a, components_b)

    def test_evaluate_reports_q_calibration(self) -> None:
        samples = [_sample(q=_q_target(), step=0), _sample(q=None, step=1)]
        vocab = EntityVocab.from_observations(
            [sample.observation for sample in samples]
        )
        data = encode_samples(samples)
        model = self._model(vocab).eval()
        metrics, components = evaluate(
            model,
            data,
            vocab,
            batch_size=2,
            pos_weight=1.0,
            depth_loss_weight=1.0,
            q_loss_weight=0.5,
        )
        self.assertTrue(math.isfinite(components["loss"]))
        self.assertEqual(metrics["win"]["count"], 2)
        self.assertEqual(metrics["depth"]["count"], 2)
        self.assertEqual(metrics["q"]["count"], 1)
        self.assertEqual(metrics["q"]["calibration_count"], 2)
        for key in ("top1", "mean_regret", "win_brier", "win_ece", "depth_nll"):
            value = metrics["q"].get(key)
            self.assertIsNotNone(value, key)
            self.assertTrue(math.isfinite(float(value)), key)

    def test_q_concat_pads_empty_action_batches(self) -> None:
        empty = torch.zeros((2, 0), dtype=torch.float32)
        nonempty = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        joined = _concat_padded_actions([empty, nonempty])
        self.assertEqual(tuple(joined.shape), (5, 4))
        self.assertTrue(torch.equal(joined[:2], torch.zeros((2, 4))))

        empty_masks = torch.zeros((1, 0), dtype=torch.bool)
        masks = torch.ones((1, 4), dtype=torch.bool)
        joined_masks = _concat_padded_actions([empty_masks, masks])
        self.assertEqual(tuple(joined_masks.shape), (2, 4))
        self.assertFalse(bool(joined_masks[0].any()))

        empty_depth = torch.zeros((2, 0, DEPTH_BINS), dtype=torch.float32)
        depth = torch.ones((3, 4, DEPTH_BINS), dtype=torch.float32)
        joined_depth = _concat_padded_actions([empty_depth, depth])
        self.assertEqual(tuple(joined_depth.shape), (5, 4, DEPTH_BINS))

    def test_existing_fixture_batch_is_finite(self) -> None:
        build = load_runs([FIXTURE])
        vocab = EntityVocab.from_runs(build.runs)
        samples = collect_samples(build.runs)
        data = encode_samples(samples)
        batch = make_batch(data, range(len(data)), vocab)
        self.assertEqual(batch.entity.batch_size, len(samples))
        model = self._model(vocab)
        loss, components = batch_loss(model, batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(components["win_count"], float(len(samples)))

    def test_parallel_pre_tokenize_matches_serial(self) -> None:
        build = load_runs([FIXTURE])
        vocab = EntityVocab.from_runs(build.runs)
        samples = collect_samples(build.runs)
        serial = pre_tokenize(encode_samples(samples), vocab, workers=1)
        parallel = pre_tokenize(encode_samples(samples), vocab, workers=2)
        self.assertEqual(serial.tokens, parallel.tokens)

    def test_pre_tokenize_caches_tokens_for_batches(self) -> None:
        samples = [_sample(step=0), _sample(step=1, win=0, depth=5)]
        vocab = EntityVocab.from_observations(
            [sample.observation for sample in samples]
        )
        data = pre_tokenize(encode_samples(samples), vocab)
        self.assertEqual(len(data.tokens), len(data))
        with mock.patch(
            "jimbo_rl.train_entity.tokenize_observation",
            side_effect=AssertionError("tokenization should be cached"),
        ):
            batch = make_batch(data, [0, 1], vocab)
        self.assertEqual(batch.entity.batch_size, 2)
        self.assertEqual(batch.win_targets.tolist(), [1.0, 0.0])

    def test_make_loader_uses_pre_tokenized_samples(self) -> None:
        samples = [_sample(step=0), _sample(step=1, win=0, depth=5)]
        vocab = EntityVocab.from_observations(
            [sample.observation for sample in samples]
        )
        data = pre_tokenize(encode_samples(samples), vocab)
        loader = make_loader(
            data,
            vocab,
            batch_size=2,
            shuffle=False,
            seed=0,
            num_workers=0,
            pin_memory=False,
        )
        batches = list(loader)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].entity.batch_size, 2)

    def test_cli_accepts_entity_throughput_flags(self) -> None:
        args = build_arg_parser().parse_args(
            [
                "--data",
                str(FIXTURE),
                "--amp",
                "--num-workers",
                "4",
                "--no-cache-tokens",
                "--batch-size",
                "512",
            ]
        )
        self.assertTrue(args.amp)
        self.assertEqual(args.num_workers, 4)
        self.assertTrue(args.no_cache_tokens)
        self.assertEqual(args.batch_size, 512)
        self.assertEqual(args.max_positions, 1024)
        self.assertEqual(args.max_tokens, 512)

    def test_deck_context_config_uses_pinned_fields(self) -> None:
        vocab = EntityVocab()
        args = build_arg_parser().parse_args(
            [
                "--data",
                str(FIXTURE),
                "--deck-context-mode",
                "set_v1",
                "--d-model",
                "32",
                "--nhead",
                "4",
            ]
        )
        config = _model_config(args, vocab)
        self.assertEqual(config.deck_context_mode, "set_v1")
        self.assertEqual(config.deck_summary_tokens, 32)
        self.assertEqual(config.deck_encoder_layers, 2)
        self.assertEqual(config.deck_encoder_heads, 4)
        self.assertEqual(config.deck_signature_version, 1)

    def test_set_v1_rejects_legacy_observations(self) -> None:
        with self.assertRaisesRegex(SystemExit, "schema-4 observations"):
            main(
                [
                    "--data",
                    str(FIXTURE),
                    "--deck-context-mode",
                    "set_v1",
                    "--smoke",
                    "--device",
                    "cpu",
                    "--d-model",
                    "32",
                    "--nhead",
                    "4",
                    "--layers",
                    "1",
                    "--ff",
                    "64",
                    "--batch-size",
                    "2",
                    "--limit-runs",
                    "1",
                    "--limit-samples",
                    "2",
                ]
            )

    def test_smoke_cli_writes_no_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "smoke-output"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "--data",
                        str(FIXTURE),
                        "--smoke",
                        "--device",
                        "cpu",
                        "--d-model",
                        "32",
                        "--nhead",
                        "4",
                        "--layers",
                        "1",
                        "--ff",
                        "64",
                        "--batch-size",
                        "2",
                        "--limit-runs",
                        "1",
                        "--limit-samples",
                        "2",
                        "--output-dir",
                        str(output_dir),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertFalse(output_dir.exists())
            self.assertIn('"checkpoint_written": false', stdout.getvalue())
            self.assertIn('"loss_finite": true', stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
