"""Tests for prepared-corpus manifests, shards, and lazy loading."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.corpus import (
    ShardBatchSampler,
    ShardDataset,
    load_corpus,
    prepare_corpus,
    resolve_corpus_path,
)
from jimbo_rl.dataset import load_runs, split_run_ids
from jimbo_rl.entities import EntityVocab
from jimbo_rl.policy import (
    ACTION_FEATURE_DIM,
    ACTION_FEATURE_V3_DIM,
    ACTION_FEATURE_V3_VERSION,
)

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover - depends on the host environment
    _HAS_TORCH = False

if _HAS_TORCH:
    from jimbo_rl.entity_transformer import (
        EntityTransformer,
        EntityTransformerConfig,
        entity_batch_to_tensors,
    )
    from jimbo_rl.train_entity import (
        collect_samples,
        encode_samples,
        evaluate,
        make_batch,
        main,
    )

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


def _fixture_lines() -> list[dict]:
    return [
        json.loads(line)
        for line in FIXTURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_run(path: Path, run_id: str, *, seed: int, joker_key: str | None) -> None:
    lines = _fixture_lines()
    output: list[str] = []
    for raw in lines:
        raw = copy.deepcopy(raw)
        raw["run_id"] = run_id
        raw["seed"] = seed
        if joker_key is not None:
            for joker in raw["observation"].get("jokers", ()):
                joker["key"] = joker_key
                joker["name"] = joker_key
            for joker in (raw.get("next_observation") or {}).get("jokers", ()):
                joker["key"] = joker_key
                joker["name"] = joker_key
        output.append(json.dumps(raw, sort_keys=True))
    path.write_text("\n".join(output) + "\n", encoding="utf-8")


def _make_deck_fixture(path: Path) -> None:
    """Write the sample transitions as schema-4 records with public deck cards."""

    output: list[str] = []
    for raw in _fixture_lines():
        raw = copy.deepcopy(raw)
        for key in ("observation", "next_observation"):
            observation = raw.get(key)
            if not observation:
                continue
            total = int(observation["deck_composition"]["total"])
            observation["schema_version"] = 4
            observation["deck_cards"] = [
                {
                    "rank": "two",
                    "suit": "spade",
                    "enhancement": "none",
                    "edition": "base",
                    "seal": "none",
                    "count": total,
                }
            ]
        output.append(json.dumps(raw, sort_keys=True))
    path.write_text("\n".join(output) + "\n", encoding="utf-8")


def _add_q_stats(path: Path) -> None:
    """Attach two small search targets to every record in a fixture file."""

    lines = _fixture_lines()
    output: list[str] = []
    for raw in lines:
        raw = copy.deepcopy(raw)
        legal = raw.get("legal_actions", ())
        stats = []
        for index, action in enumerate(legal[:2]):
            stats.append(
                {
                    "key": action["key"],
                    "legal_index": index,
                    "trials": 2,
                    "mean_final_ante": 2.0,
                    "final_antes": [2, 2],
                    "wins": 0,
                }
            )
        raw["search"] = {"stats": stats, "ante_cap": 8}
        output.append(json.dumps(raw, sort_keys=True))
    path.write_text("\n".join(output) + "\n", encoding="utf-8")


class CorpusPreparationTests(unittest.TestCase):
    def test_prepare_round_trip_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "run.jsonl"
            _add_q_stats(source)
            output = Path(directory) / "corpus"
            corpus = prepare_corpus(
                [source],
                output,
                val_fraction=0.0,
                test_fraction=0.0,
                workers=1,
            )
            self.assertEqual(corpus.summary["runs"], 1)
            self.assertEqual(corpus.summary["files"], 1)
            self.assertEqual(corpus.summary["splits"]["train"]["samples"], 4)
            self.assertGreater(corpus.summary["splits"]["train"]["q_samples"], 0)
            self.assertTrue((output / "manifest.json").is_file())
            self.assertTrue((output / "vocab.json").is_file())
            self.assertTrue(corpus.shards_for_split("train"))

            loaded = load_corpus(output)
            self.assertEqual(loaded.vocab, corpus.vocab)
            self.assertEqual(loaded.split_ids["train"], corpus.split_ids["train"])
            self.assertEqual(loaded.dataset_summary()["samples"], 4)
            self.assertEqual(loaded.action_feature_version, 4)
            self.assertEqual(loaded.action_feature_dim, ACTION_FEATURE_DIM)
            self.assertEqual(loaded.action_feature_dim, 52)

    def test_manifest_rejects_unknown_action_feature_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "run.jsonl"
            source.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
            output = Path(directory) / "corpus"
            prepare_corpus(
                [source],
                output,
                val_fraction=0.0,
                test_fraction=0.0,
                workers=1,
            )
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for version, dim in (
                (ACTION_FEATURE_V3_VERSION, ACTION_FEATURE_DIM),
                (4, ACTION_FEATURE_V3_DIM),
                (2, ACTION_FEATURE_V3_DIM),
            ):
                broken = copy.deepcopy(manifest)
                broken["schema"]["action_feature_version"] = version
                broken["schema"]["action_feature_dim"] = dim
                manifest_path.write_text(
                    json.dumps(broken), encoding="utf-8"
                )
                with self.assertRaisesRegex(
                    ValueError, "action feature schema mismatch"
                ):
                    load_corpus(output)

    def test_deck_context_corpus_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "run.jsonl"
            _make_deck_fixture(source)
            output = Path(directory) / "corpus"
            corpus = prepare_corpus(
                [source],
                output,
                val_fraction=0.0,
                test_fraction=0.0,
                workers=1,
                require_deck_context=True,
            )
            self.assertEqual(corpus.deck_context_version, 1)
            self.assertEqual(corpus.raw["deck_signature_fields"], [
                "rank", "suit", "enhancement", "edition", "seal"
            ])
            self.assertEqual(corpus.shards[0].samples, 4)
            self.assertGreater(corpus.raw["shards"][0]["deck_entries"], 0)
            if not _HAS_TORCH:
                return
            dataset = ShardDataset(corpus, "train")
            batch = dataset.make_training_batch(range(len(dataset)))
            entity = batch.entity
            self.assertTrue(entity.deck_signatures is not None)
            self.assertEqual(entity.deck_signatures.shape[0], len(dataset))
            self.assertGreater(int(entity.deck_mask.sum()), 0)
            self.assertTrue(bool((entity.deck_counts > 0).any()))

    def test_require_deck_context_rejects_legacy_observations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "run.jsonl"
            source.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "no schema-4 deck_cards"
            ):
                prepare_corpus(
                    [source],
                    Path(directory) / "corpus",
                    val_fraction=0.0,
                    test_fraction=0.0,
                    workers=1,
                    require_deck_context=True,
                )

    def test_manifest_split_is_run_level_and_vocab_is_train_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            keys = {
                "run-train": "j_train_only",
                "run-val": "j_val_only",
                "run-test": "j_test_only",
            }
            paths = []
            for index, (run_id, joker_key) in enumerate(keys.items()):
                path = root / f"{run_id}.jsonl"
                _write_run(path, run_id, seed=100 + index, joker_key=joker_key)
                paths.append(path)

            corpus = prepare_corpus(
                paths,
                root / "corpus",
                seed=7,
                val_fraction=1 / 3,
                test_fraction=1 / 3,
                workers=1,
            )
            self.assertEqual(
                {split: len(corpus.split_ids[split]) for split in ("train", "val", "test")},
                {"train": 1, "val": 1, "test": 1},
            )
            train_id = corpus.split_ids["train"][0]
            held_out = set(corpus.split_ids["val"]) | set(corpus.split_ids["test"])
            entries = set(corpus.vocab.entries("joker"))
            self.assertIn(keys[train_id], entries)
            for run_id in held_out:
                self.assertNotIn(keys[run_id], entries)

    def test_existing_output_requires_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "run.jsonl"
            source.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
            output = Path(directory) / "corpus"
            prepare_corpus(
                [source],
                output,
                val_fraction=0.0,
                test_fraction=0.0,
                workers=1,
            )
            with self.assertRaises(FileExistsError):
                prepare_corpus(
                    [source],
                    output,
                    val_fraction=0.0,
                    test_fraction=0.0,
                    workers=1,
                )
            rebuilt = prepare_corpus(
                [source],
                output,
                val_fraction=0.0,
                test_fraction=0.0,
                workers=1,
                overwrite=True,
            )
            self.assertEqual(rebuilt.summary["runs"], 1)

    def test_resolve_corpus_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "run.jsonl"
            source.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
            output = Path(directory) / "corpus"
            prepare_corpus(
                [source],
                output,
                val_fraction=0.0,
                test_fraction=0.0,
                workers=1,
            )
            self.assertEqual(resolve_corpus_path([output]), output.resolve())
            self.assertEqual(
                resolve_corpus_path([output / "manifest.json"]), output.resolve()
            )
            self.assertIsNone(resolve_corpus_path([source]))
            with self.assertRaises(FileNotFoundError):
                resolve_corpus_path([Path(directory)])


class SplitHelperTests(unittest.TestCase):
    def test_split_run_ids_matches_group_split(self) -> None:
        build = load_runs([FIXTURE])
        ids = [run.run_id for run in build.runs]
        train, val, test = split_run_ids(
            ids, seed=3, val_fraction=0.2, test_fraction=0.2
        )
        self.assertEqual(train, tuple(ids))
        self.assertEqual(val, ())
        self.assertEqual(test, ())
        more = list(ids) + ["run-b", "run-c", "run-d"]
        train, val, test = split_run_ids(
            more, seed=3, val_fraction=0.25, test_fraction=0.25
        )
        self.assertEqual(len(train) + len(val) + len(test), len(more))
        self.assertEqual(set(train) | set(val) | set(test), set(more))


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class ShardDatasetTests(unittest.TestCase):
    def _corpus(self, directory: Path) -> tuple[Path, Path]:
        source = directory / "run.jsonl"
        _add_q_stats(source)
        output = directory / "corpus"
        prepare_corpus(
            [source],
            output,
            val_fraction=0.0,
            test_fraction=0.0,
            workers=1,
        )
        return source, output

    def test_lazy_batch_matches_eager_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, output = self._corpus(Path(directory))
            corpus = load_corpus(output)
            dataset = ShardDataset(corpus, "train")

            build = load_runs([source])
            vocab = EntityVocab.from_runs(build.runs)
            self.assertEqual(vocab, corpus.vocab)
            samples = collect_samples(build.runs)
            eager = encode_samples(samples)
            eager_batch = make_batch(eager, range(len(eager)), vocab)
            lazy_batch = dataset.make_training_batch(range(len(dataset)))

            eager_tensors = entity_batch_to_tensors(eager_batch.entity)
            lazy_tensors = entity_batch_to_tensors(lazy_batch.entity)
            for key in eager_tensors:
                self.assertTrue(
                    torch.equal(eager_tensors[key], lazy_tensors[key]), key
                )
            for key in (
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
                expected = getattr(eager_batch, key)
                actual = getattr(lazy_batch, key)
                self.assertEqual(expected.shape, actual.shape, key)
                self.assertTrue(torch.equal(expected, actual), key)

            self.assertEqual(dataset.q_sample_count, eager.q_sample_count)
            self.assertGreater(dataset.q_sample_count, 0)

    def test_legacy_v3_shard_is_padded_to_v4(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, output = self._corpus(Path(directory))
            corpus = load_corpus(output)
            dataset = ShardDataset(corpus, "train")
            expected = dataset.make_training_batch(range(len(dataset)))
            self.assertEqual(
                expected.action_features.shape[-1], ACTION_FEATURE_DIM
            )

            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["schema"]["action_feature_version"] = (
                ACTION_FEATURE_V3_VERSION
            )
            manifest["schema"]["action_feature_dim"] = ACTION_FEATURE_V3_DIM
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            for entry in manifest["shards"]:
                shard_path = output / entry["path"]
                with np.load(shard_path) as data:
                    arrays = {key: data[key] for key in data.files}
                features = arrays["action_features"].copy()
                self.assertEqual(features.shape[-1], ACTION_FEATURE_DIM)
                features[:, 17] = 0.0
                arrays["action_features"] = np.delete(features, 17, axis=1)
                np.savez(shard_path, **arrays)

            legacy = load_corpus(output)
            self.assertEqual(legacy.action_feature_version, 3)
            self.assertEqual(legacy.action_feature_dim, 51)
            self.assertEqual(
                legacy.shards_for_split("train")[0].actions,
                corpus.shards_for_split("train")[0].actions,
            )
            legacy_dataset = ShardDataset(legacy, "train")
            actual = legacy_dataset.make_training_batch(
                range(len(legacy_dataset))
            )
            self.assertEqual(
                actual.action_features.shape,
                expected.action_features.shape,
            )
            expected_features = expected.action_features.clone()
            expected_features[:, :, 17] = 0.0
            self.assertTrue(
                torch.equal(actual.action_features, expected_features)
            )

    def test_evaluate_matches_eager_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, output = self._corpus(Path(directory))
            corpus = load_corpus(output)
            dataset = ShardDataset(corpus, "train")
            build = load_runs([source])
            samples = collect_samples(build.runs)
            eager = encode_samples(samples)

            torch.manual_seed(0)
            config = EntityTransformerConfig.from_vocab(
                corpus.vocab,
                d_model=32,
                nhead=4,
                layers=1,
                ff=64,
                dropout=0.0,
                max_tokens=256,
                max_positions=256,
            )
            model = EntityTransformer(config).eval()
            eager_metrics, eager_components = evaluate(
                model,
                eager,
                corpus.vocab,
                batch_size=2,
                pos_weight=1.0,
                depth_loss_weight=1.0,
                q_loss_weight=0.5,
            )
            lazy_metrics, lazy_components = evaluate(
                model,
                dataset,
                corpus.vocab,
                batch_size=2,
                pos_weight=1.0,
                depth_loss_weight=1.0,
                q_loss_weight=0.5,
            )
            self.assertAlmostEqual(
                eager_components["loss"], lazy_components["loss"], places=6
            )
            for section in ("win", "depth", "q"):
                for key, expected in eager_metrics[section].items():
                    actual = lazy_metrics[section][key]
                    if isinstance(expected, (int, float)) and expected is not None:
                        self.assertAlmostEqual(float(expected), float(actual), places=6)
                    else:
                        self.assertEqual(expected, actual)

    def test_sampler_covers_every_sample_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, output = self._corpus(Path(directory))
            dataset = ShardDataset(load_corpus(output), "train")
            sampler = ShardBatchSampler(
                dataset, batch_size=3, shuffle=True, seed=11
            )
            seen = [index for batch in sampler for index in batch]
            self.assertEqual(sorted(seen), list(range(len(dataset))))
            again = [index for batch in sampler for index in batch]
            self.assertEqual(seen, again)
            other = [
                index
                for batch in ShardBatchSampler(
                    dataset, batch_size=3, shuffle=True, seed=12
                )
                for index in batch
            ]
            self.assertNotEqual(seen, other)

    def test_limits_filter_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, output = self._corpus(Path(directory))
            corpus = load_corpus(output)
            dataset = ShardDataset(corpus, "train", limit_samples=2)
            self.assertEqual(len(dataset), 2)
            batch = dataset.make_training_batch([0, 1])
            self.assertEqual(batch.entity.type_ids.shape[0], 2)

    def test_smoke_train_from_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = self._corpus(root)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "--data",
                        str(output),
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
                        "--limit-samples",
                        "2",
                        "--output-dir",
                        str(root / "smoke-output"),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn('"data_kind": "corpus"', stdout.getvalue())
            self.assertIn('"checkpoint_written": false', stdout.getvalue())
            self.assertIn('"loss_finite": true', stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
