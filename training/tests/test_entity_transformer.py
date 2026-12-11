"""Tests for the entity transformer value/Q model (skipped without PyTorch)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jimbo_rl.dataset import load_runs  # noqa: E402
from jimbo_rl.entities import (  # noqa: E402
    EntityVocab,
    collate_entity_tokens,
    tokenize_observation,
)
from jimbo_rl.policy import (  # noqa: E402
    ACTION_FEATURE_DIM,
    ACTION_FEATURE_V3_DIM,
    ACTION_FEATURE_V3_VERSION,
    ACTION_FEATURE_VERSION,
)

try:  # Torch is optional in this environment.
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:  # pragma: no cover - depends on the host environment
    _HAS_TORCH = False

if _HAS_TORCH:
    from jimbo_rl.action_refs import ActionEntityRefs  # noqa: E402
    from jimbo_rl.entity_transformer import (  # noqa: E402
        EntityTensorBatch,
        EntityTokenTensorCache,
        EntityTransformer,
        EntityTransformerConfig,
        entity_batch_to_tensors,
        entity_states_to_tensors,
        load_checkpoint,
        pad_action_references,
        save_checkpoint,
    )

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPOSITORY_ROOT / "tests" / "fixtures" / "transitions_v5_sample.jsonl"


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class EntityTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.build = load_runs([FIXTURE])
        cls.run_group = cls.build.runs[0]
        cls.vocab = EntityVocab.from_runs(cls.build.runs)
        cls.observations = [record.observation for record in cls.run_group.records]
        cls.tokens = [tokenize_observation(obs, cls.vocab) for obs in cls.observations]
        cls.batch = collate_entity_tokens(cls.tokens)
        cls.tensors = entity_batch_to_tensors(cls.batch)

    def _config(self, **overrides):
        values = {
            "d_model": 32,
            "nhead": 4,
            "layers": 1,
            "ff": 64,
            "dropout": 0.0,
            "max_tokens": 256,
            "max_positions": 256,
        }
        values.update(overrides)
        return EntityTransformerConfig.from_vocab(self.vocab, **values)

    def _model(self, **overrides):
        torch.manual_seed(0)
        model = EntityTransformer(self._config(**overrides))
        model.eval()
        return model

    def _deck_config(self, **overrides):
        values = {
            "deck_context_mode": "set_v1",
            "deck_summary_tokens": 32,
            "deck_encoder_layers": 1,
            "deck_encoder_heads": 4,
            "deck_signature_version": 1,
        }
        values.update(overrides)
        return self._config(**values)

    def _deck_model(self, **overrides):
        torch.manual_seed(0)
        model = EntityTransformer(self._deck_config(**overrides))
        model.eval()
        return model

    @staticmethod
    def _signature(index: int) -> tuple[int, int, int, int, int]:
        return (2 + index % 4, 2, 2 + index % 2, 2, 1)

    def _deck_inputs(self, rows, *, width=None):
        batch_size = len(rows)
        if width is None:
            width = max((len(row) for row in rows), default=0)
        signatures = torch.zeros(batch_size, width, 5, dtype=torch.long)
        counts = torch.zeros(batch_size, width, dtype=torch.long)
        mask = torch.zeros(batch_size, width, dtype=torch.bool)
        for row_index, row in enumerate(rows):
            for entry_index, (signature, count) in enumerate(row):
                signatures[row_index, entry_index] = torch.tensor(signature)
                counts[row_index, entry_index] = count
                mask[row_index, entry_index] = True
        return {
            "deck_signatures": signatures,
            "deck_counts": counts,
            "deck_mask": mask,
        }

    @staticmethod
    def _with_deck(tensors, deck):
        merged = dict(tensors)
        merged.update(deck)
        return merged

    def _assert_outputs_close(self, left, right) -> None:
        for field in (
            "win_logits",
            "depth_logits",
            "q_win_logits",
            "q_depth_logits",
            "q_return",
            "hint_win_logits",
            "hint_clear_logits",
        ):
            torch.testing.assert_close(
                getattr(left, field), getattr(right, field)
            )

    def test_many_actions_clamp_positions_instead_of_failing(self) -> None:
        model = self._model()
        batch_size = len(self.tokens)
        action_count = 300
        actions = torch.randn(batch_size, action_count, ACTION_FEATURE_DIM)
        mask = torch.ones(batch_size, action_count, dtype=torch.bool)

        with torch.no_grad():
            output = model(
                **self.tensors,
                action_features=actions,
                action_mask=mask,
            )

        self.assertEqual(output.q_win_logits.shape, (batch_size, action_count))
        self.assertEqual(
            output.q_depth_logits.shape, (batch_size, action_count, 38)
        )

    def test_forward_shapes_with_and_without_actions(self) -> None:
        model = self._model()
        batch_size = len(self.tokens)
        action_count = 3
        actions = torch.randn(batch_size, action_count, ACTION_FEATURE_DIM)
        mask = torch.ones(batch_size, action_count, dtype=torch.bool)

        with torch.no_grad():
            with_actions = model(
                **self.tensors,
                action_features=actions,
                action_mask=mask,
            )
            without_actions = model(**self.tensors)

        self.assertEqual(with_actions.win_logits.shape, (batch_size,))
        self.assertEqual(with_actions.depth_logits.shape, (batch_size, 38))
        self.assertEqual(with_actions.q_win_logits.shape, (batch_size, action_count))
        self.assertEqual(
            with_actions.q_depth_logits.shape, (batch_size, action_count, 38)
        )
        self.assertEqual(without_actions.win_logits.shape, (batch_size,))
        self.assertEqual(without_actions.q_win_logits.shape, (batch_size, 0))
        self.assertEqual(without_actions.q_depth_logits.shape, (batch_size, 0, 38))

        for tensor in (
            with_actions.win_logits,
            with_actions.depth_logits,
            with_actions.q_win_logits,
            with_actions.q_depth_logits,
        ):
            self.assertTrue(bool(torch.isfinite(tensor).all()))

    def test_explicit_empty_action_tensor(self) -> None:
        model = self._model()
        batch_size = len(self.tokens)
        actions = torch.zeros(batch_size, 0, ACTION_FEATURE_DIM)
        mask = torch.zeros(batch_size, 0, dtype=torch.bool)
        with torch.no_grad():
            output = model(
                **self.tensors, action_features=actions, action_mask=mask
            )
        self.assertEqual(output.q_win_logits.shape, (batch_size, 0))
        self.assertEqual(output.q_depth_logits.shape, (batch_size, 0, 38))

    def test_q_return_head_shape(self) -> None:
        model = self._model()
        batch_size = len(self.tokens)
        action_count = 3
        actions = torch.randn(batch_size, action_count, ACTION_FEATURE_DIM)
        mask = torch.ones(batch_size, action_count, dtype=torch.bool)
        with torch.no_grad():
            output = model(
                **self.tensors,
                action_features=actions,
                action_mask=mask,
            )
            empty = model(**self.tensors)
        self.assertEqual(output.q_return.shape, (batch_size, action_count))
        self.assertEqual(output.hint_win_logits.shape, (batch_size, 12))
        self.assertEqual(output.hint_clear_logits.shape, (batch_size, 12))
        self.assertEqual(empty.q_return.shape, (batch_size, 0))
        self.assertEqual(empty.hint_win_logits.shape, (batch_size, 12))
        self.assertEqual(empty.hint_clear_logits.shape, (batch_size, 12))
        self.assertTrue(bool(torch.isfinite(output.q_return).all()))

    def test_action_padding_invariance(self) -> None:
        model = self._model()
        batch_size = len(self.tokens)
        actions = torch.randn(batch_size, 2, ACTION_FEATURE_DIM)
        padded = torch.randn(batch_size, 5, ACTION_FEATURE_DIM)
        padded[:, :2] = actions
        mask = torch.zeros(batch_size, 5, dtype=torch.bool)
        mask[:, :2] = True

        with torch.no_grad():
            base = model(
                **self.tensors,
                action_features=actions,
                action_mask=torch.ones(batch_size, 2, dtype=torch.bool),
            )
            extended = model(
                **self.tensors, action_features=padded, action_mask=mask
            )

        torch.testing.assert_close(
            extended.q_win_logits[:, :2], base.q_win_logits
        )
        torch.testing.assert_close(
            extended.q_depth_logits[:, :2], base.q_depth_logits
        )
        torch.testing.assert_close(extended.win_logits, base.win_logits)
        torch.testing.assert_close(extended.depth_logits, base.depth_logits)

    def test_state_padding_invariance(self) -> None:
        model = self._model()
        first = collate_entity_tokens([self.tokens[0]])
        padded = collate_entity_tokens([self.tokens[0], self.tokens[1]])
        first_tensors = entity_batch_to_tensors(first)
        padded_tensors = entity_batch_to_tensors(padded)

        actions = torch.randn(1, 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(1, 2, dtype=torch.bool)
        with torch.no_grad():
            single = model(
                **first_tensors,
                action_features=actions,
                action_mask=action_mask,
            )
            batched = model(
                **padded_tensors,
                action_features=torch.cat([actions, actions], dim=0),
                action_mask=torch.cat([action_mask, action_mask], dim=0),
            )

        torch.testing.assert_close(batched.win_logits[:1], single.win_logits)
        torch.testing.assert_close(batched.depth_logits[:1], single.depth_logits)
        torch.testing.assert_close(
            batched.q_win_logits[:1], single.q_win_logits
        )
        torch.testing.assert_close(
            batched.q_depth_logits[:1], single.q_depth_logits
        )

    def test_action_positions_ignore_unrelated_batch_padding(self) -> None:
        model = self._model()
        short_index = min(
            range(len(self.tokens)),
            key=lambda index: len(self.tokens[index]),
        )
        long_index = max(
            range(len(self.tokens)),
            key=lambda index: len(self.tokens[index]),
        )
        if short_index == long_index:  # pragma: no cover - fixture invariant
            self.skipTest("fixture observations all have the same length")
        short = self.tokens[short_index]
        long = self.tokens[long_index]
        actions = torch.randn(1, 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(1, 2, dtype=torch.bool)
        with torch.no_grad():
            short_single = model(
                **entity_batch_to_tensors(
                    collate_entity_tokens([short])
                ),
                action_features=actions,
                action_mask=action_mask,
            )
            long_single = model(
                **entity_batch_to_tensors(
                    collate_entity_tokens([long])
                ),
                action_features=actions,
                action_mask=action_mask,
            )
            short_first = model(
                **entity_batch_to_tensors(
                    collate_entity_tokens([short, long])
                ),
                action_features=torch.cat([actions, actions], dim=0),
                action_mask=torch.cat([action_mask, action_mask], dim=0),
            )
            long_first = model(
                **entity_batch_to_tensors(
                    collate_entity_tokens([long, short])
                ),
                action_features=torch.cat([actions, actions], dim=0),
                action_mask=torch.cat([action_mask, action_mask], dim=0),
            )
        for single, batched, row in (
            (short_single, short_first, 0),
            (short_single, long_first, 1),
            (long_single, short_first, 1),
            (long_single, long_first, 0),
        ):
            torch.testing.assert_close(
                batched.win_logits[row], single.win_logits[0]
            )
            torch.testing.assert_close(
                batched.depth_logits[row], single.depth_logits[0]
            )
            torch.testing.assert_close(
                batched.q_win_logits[row], single.q_win_logits[0]
            )
            torch.testing.assert_close(
                batched.q_depth_logits[row], single.q_depth_logits[0]
            )
            torch.testing.assert_close(
                batched.q_return[row], single.q_return[0]
            )

    def test_save_load_round_trip(self) -> None:
        model = self._model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "entity.pt"
            save_checkpoint(
                path,
                model=model,
                vocab=self.vocab,
                extra={"note": "round-trip"},
            )
            loaded = load_checkpoint(path, device="cpu")

        self.assertEqual(loaded["config"].to_dict(), model.config.to_dict())
        self.assertEqual(loaded["vocab"], self.vocab)
        self.assertEqual(loaded["extra"]["note"], "round-trip")
        loaded_model = loaded["model"]
        for key, value in model.state_dict().items():
            torch.testing.assert_close(
                loaded_model.state_dict()[key].cpu(), value.cpu()
            )

        actions = torch.randn(len(self.tokens), 2, ACTION_FEATURE_DIM)
        with torch.no_grad():
            expected = model(
                **self.tensors,
                action_features=actions,
                action_mask=torch.ones(len(self.tokens), 2, dtype=torch.bool),
            )
            actual = loaded_model(
                **self.tensors,
                action_features=actions,
                action_mask=torch.ones(len(self.tokens), 2, dtype=torch.bool),
            )
        torch.testing.assert_close(actual.win_logits, expected.win_logits)
        torch.testing.assert_close(
            actual.q_win_logits, expected.q_win_logits
        )

    def test_load_rejects_wrong_action_feature_schema(self) -> None:
        model = self._model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "entity.pt"
            save_checkpoint(path, model=model, vocab=self.vocab)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            for version, dim in (
                (999, ACTION_FEATURE_DIM),
                (ACTION_FEATURE_VERSION, 1),
                (ACTION_FEATURE_V3_VERSION, ACTION_FEATURE_DIM),
                (ACTION_FEATURE_VERSION, ACTION_FEATURE_V3_DIM),
                (2, ACTION_FEATURE_V3_DIM),
            ):
                broken = dict(payload)
                broken["action_feature_version"] = version
                broken["action_feature_dim"] = dim
                broken_path = (
                    Path(directory)
                    / f"broken-{version}-{dim}.pt"
                )
                torch.save(broken, broken_path)
                with self.assertRaises(ValueError):
                    load_checkpoint(broken_path, device="cpu")

    def test_legacy_action_feature_checkpoint_is_migrated(self) -> None:
        model = self._model()
        insert_index = 17
        with torch.no_grad():
            model.action_feature_proj[0].weight[:, insert_index].zero_()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        tensors = entity_batch_to_tensors(
            collate_entity_tokens(self.tokens)
        )
        actions = torch.randn(len(self.tokens), 2, ACTION_FEATURE_DIM)
        actions[:, :, insert_index] = 0.0
        action_mask = torch.ones(len(self.tokens), 2, dtype=torch.bool)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "entity.pt"
            save_checkpoint(
                path,
                model=model,
                vocab=self.vocab,
                optimizer=optimizer,
            )
            payload = torch.load(path, map_location="cpu", weights_only=False)
            legacy = dict(payload)
            state = dict(payload["model_state"])
            weight = state["action_feature_proj.0.weight"]
            state["action_feature_proj.0.weight"] = torch.cat(
                (
                    weight[:, :insert_index],
                    weight[:, insert_index + 1 :],
                ),
                dim=1,
            )
            legacy["model_state"] = state
            legacy["action_feature_version"] = ACTION_FEATURE_V3_VERSION
            legacy["action_feature_dim"] = ACTION_FEATURE_V3_DIM
            config = dict(payload["model_config"])
            config["action_feature_dim"] = ACTION_FEATURE_V3_DIM
            legacy["model_config"] = config
            legacy_path = Path(directory) / "legacy-v3.pt"
            torch.save(legacy, legacy_path)

            loaded = load_checkpoint(legacy_path, device="cpu")

        self.assertEqual(loaded["config"].action_feature_dim, ACTION_FEATURE_DIM)
        self.assertEqual(
            loaded["action_feature_version"], ACTION_FEATURE_VERSION
        )
        self.assertTrue(loaded["action_feature_migrated"])
        self.assertNotIn("optimizer_state", loaded)
        migrated = loaded["model"]
        torch.testing.assert_close(
            migrated.action_feature_proj[0].weight,
            model.action_feature_proj[0].weight,
        )
        torch.testing.assert_close(
            migrated.action_feature_proj[0].bias,
            model.action_feature_proj[0].bias,
        )

        with torch.no_grad():
            expected = model(
                **tensors,
                action_features=actions,
                action_mask=action_mask,
            )
            actual = migrated(
                **tensors,
                action_features=actions,
                action_mask=action_mask,
            )
        for left, right in (
            (actual.win_logits, expected.win_logits),
            (actual.depth_logits, expected.depth_logits),
            (actual.hint_win_logits, expected.hint_win_logits),
            (actual.hint_clear_logits, expected.hint_clear_logits),
            (actual.q_win_logits, expected.q_win_logits),
            (actual.q_depth_logits, expected.q_depth_logits),
            (actual.q_return, expected.q_return),
        ):
            torch.testing.assert_close(left, right)

    def test_linked_zero_init_matches_legacy_outputs(self) -> None:
        legacy = self._model()
        linked = self._model(
            action_link_mode="entity_v1",
            action_secondary_slots=4,
        )
        missing, unexpected = linked.load_state_dict(
            legacy.state_dict(), strict=False
        )
        self.assertEqual(unexpected, [])
        self.assertEqual(
            set(missing),
            {
                "action_primary_proj.weight",
                "action_secondary_proj.weight",
            },
        )
        self.assertFalse(
            bool(linked.action_primary_proj.weight.abs().any())
        )
        self.assertFalse(
            bool(linked.action_secondary_proj.weight.abs().any())
        )

        tokens = collate_entity_tokens([self.tokens[0]])
        tensors = entity_batch_to_tensors(tokens)
        actions = torch.randn(1, 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(1, 2, dtype=torch.bool)
        references = [[
            ActionEntityRefs(primary=1, secondary=(1,)),
            ActionEntityRefs(primary=1, secondary=(1,)),
        ]]
        primary, secondary = pad_action_references(
            references, secondary_slots=4
        )
        with torch.no_grad():
            expected = legacy(
                **tensors,
                action_features=actions,
                action_mask=action_mask,
            )
            actual = linked(
                **tensors,
                action_features=actions,
                action_mask=action_mask,
                action_primary_refs=primary,
                action_secondary_refs=secondary,
            )
        for left, right in (
            (actual.win_logits, expected.win_logits),
            (actual.depth_logits, expected.depth_logits),
            (actual.q_win_logits, expected.q_win_logits),
            (actual.q_depth_logits, expected.q_depth_logits),
            (actual.q_return, expected.q_return),
        ):
            torch.testing.assert_close(left, right)

    def test_linked_model_requires_references(self) -> None:
        linked = self._model(
            action_link_mode="entity_v1",
            action_secondary_slots=4,
        )
        tensors = entity_batch_to_tensors(
            collate_entity_tokens([self.tokens[0]])
        )
        actions = torch.randn(1, 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(1, 2, dtype=torch.bool)
        with torch.no_grad():
            with self.assertRaises(ValueError):
                linked(
                    **tensors,
                    action_features=actions,
                    action_mask=action_mask,
                )

    def test_linked_batch_padding_invariance_with_nonzero_links(self) -> None:
        linked = self._model(
            action_link_mode="entity_v1",
            action_secondary_slots=4,
        )
        linked.train()
        with torch.no_grad():
            linked.action_primary_proj.weight.normal_(std=0.1)
            linked.action_secondary_proj.weight.normal_(std=0.1)
        linked.eval()
        short = collate_entity_tokens([self.tokens[0]])
        long = collate_entity_tokens([self.tokens[1]])
        batched = collate_entity_tokens([self.tokens[0], self.tokens[1]])
        actions = torch.randn(1, 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(1, 2, dtype=torch.bool)
        refs = [[
            ActionEntityRefs(primary=1, secondary=(1,)),
            ActionEntityRefs(primary=1, secondary=(1,)),
        ]]
        primary, secondary = pad_action_references(
            refs, secondary_slots=4
        )
        with torch.no_grad():
            short_out = linked(
                **entity_batch_to_tensors(short),
                action_features=actions,
                action_mask=action_mask,
                action_primary_refs=primary,
                action_secondary_refs=secondary,
            )
            long_out = linked(
                **entity_batch_to_tensors(long),
                action_features=actions,
                action_mask=action_mask,
                action_primary_refs=primary,
                action_secondary_refs=secondary,
            )
            batched_out = linked(
                **entity_batch_to_tensors(batched),
                action_features=torch.cat([actions, actions], dim=0),
                action_mask=torch.cat([action_mask, action_mask], dim=0),
                action_primary_refs=torch.cat([primary, primary], dim=0),
                action_secondary_refs=torch.cat(
                    [secondary, secondary], dim=0
                ),
            )
        for left, right in (
            (batched_out.q_win_logits[0], short_out.q_win_logits[0]),
            (batched_out.q_win_logits[1], long_out.q_win_logits[0]),
            (batched_out.q_return[0], short_out.q_return[0]),
            (batched_out.q_return[1], long_out.q_return[0]),
            (batched_out.win_logits[0], short_out.win_logits[0]),
            (batched_out.win_logits[1], long_out.win_logits[0]),
        ):
            torch.testing.assert_close(left, right)

    def test_link_projection_receives_gradient_and_moves(self) -> None:
        linked = self._model(
            action_link_mode="entity_v1",
            action_secondary_slots=4,
        )
        with torch.no_grad():
            linked.action_primary_proj.weight.normal_(std=0.1)
            linked.action_secondary_proj.weight.normal_(std=0.1)
        optimizer = torch.optim.SGD(
            [
                linked.action_primary_proj.weight,
                linked.action_secondary_proj.weight,
            ],
            lr=0.1,
        )
        before_primary = (
            linked.action_primary_proj.weight.detach().clone()
        )
        before_secondary = (
            linked.action_secondary_proj.weight.detach().clone()
        )
        tensors = entity_batch_to_tensors(
            collate_entity_tokens([self.tokens[0]])
        )
        actions = torch.randn(1, 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(1, 2, dtype=torch.bool)
        primary, secondary = pad_action_references(
            [[
                ActionEntityRefs(primary=1, secondary=(1,)),
                ActionEntityRefs(primary=1, secondary=(1,)),
            ]],
            secondary_slots=4,
        )
        output = linked(
            **tensors,
            action_features=actions,
            action_mask=action_mask,
            action_primary_refs=primary,
            action_secondary_refs=secondary,
        )
        loss = output.q_win_logits.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNotNone(
            linked.action_primary_proj.weight.grad
        )
        self.assertGreater(
            float(linked.action_primary_proj.weight.grad.abs().sum()),
            0.0,
        )
        self.assertIsNotNone(
            linked.action_secondary_proj.weight.grad
        )
        self.assertGreater(
            float(linked.action_secondary_proj.weight.grad.abs().sum()),
            0.0,
        )
        self.assertGreater(
            float(
                linked.token_feature_proj[0].weight.grad.abs().sum()
            ),
            0.0,
            "link path must send gradients back into state embeddings",
        )
        optimizer.step()
        self.assertFalse(
            torch.equal(
                linked.action_primary_proj.weight.detach(),
                before_primary,
            )
        )
        self.assertFalse(
            torch.equal(
                linked.action_secondary_proj.weight.detach(),
                before_secondary,
            )
        )

    def test_linked_checkpoint_migration_and_round_trip(self) -> None:
        legacy = self._model()
        with tempfile.TemporaryDirectory() as directory:
            legacy_path = Path(directory) / "legacy.pt"
            linked_path = Path(directory) / "linked.pt"
            save_checkpoint(legacy_path, model=legacy, vocab=self.vocab)
            migrated = load_checkpoint(
                legacy_path,
                device="cpu",
                action_link_mode="entity_v1",
            )
            linked = migrated["model"]
            self.assertEqual(
                linked.config.action_link_mode, "entity_v1"
            )
            self.assertEqual(
                linked.config.action_secondary_slots, 8
            )
            self.assertFalse(
                bool(linked.action_primary_proj.weight.abs().any())
            )
            save_checkpoint(
                linked_path, model=linked, vocab=self.vocab
            )
            reloaded = load_checkpoint(linked_path, device="cpu")
            self.assertEqual(
                reloaded["model"].config.action_link_mode,
                "entity_v1",
            )

            tensors = entity_batch_to_tensors(
                collate_entity_tokens([self.tokens[0]])
            )
            actions = torch.randn(1, 2, ACTION_FEATURE_DIM)
            action_mask = torch.ones(1, 2, dtype=torch.bool)
            primary, secondary = pad_action_references(
                [[
                    ActionEntityRefs(primary=1),
                    ActionEntityRefs(primary=1),
                ]],
                secondary_slots=8,
            )
            with torch.no_grad():
                legacy_out = legacy(
                    **tensors,
                    action_features=actions,
                    action_mask=action_mask,
                )
                migrated_out = linked(
                    **tensors,
                    action_features=actions,
                    action_mask=action_mask,
                    action_primary_refs=primary,
                    action_secondary_refs=secondary,
                )
                reloaded_out = reloaded["model"](
                    **tensors,
                    action_features=actions,
                    action_mask=action_mask,
                    action_primary_refs=primary,
                    action_secondary_refs=secondary,
                )
            torch.testing.assert_close(
                migrated_out.q_win_logits,
                legacy_out.q_win_logits,
            )
            torch.testing.assert_close(
                reloaded_out.q_win_logits,
                migrated_out.q_win_logits,
            )

    def test_legacy_config_and_checkpoint_remain_none_mode(self) -> None:
        config = self._config()
        self.assertEqual(config.deck_context_mode, "none")
        self.assertEqual(config.deck_summary_tokens, 0)
        self.assertEqual(config.deck_signature_version, 0)
        round_tripped = EntityTransformerConfig.from_dict(config.to_dict())
        self.assertEqual(round_tripped.to_dict(), config.to_dict())

        legacy_data = dict(config.to_dict())
        for key in (
            "deck_context_mode",
            "deck_summary_tokens",
            "deck_encoder_layers",
            "deck_encoder_heads",
            "deck_signature_version",
        ):
            legacy_data.pop(key)
        legacy_config = EntityTransformerConfig.from_dict(legacy_data)
        self.assertEqual(legacy_config.deck_context_mode, "none")
        self.assertEqual(legacy_config.deck_summary_tokens, 0)
        self.assertEqual(legacy_config.deck_signature_version, 0)

        model = self._model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            save_checkpoint(path, model=model, vocab=self.vocab)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["deck_context_version"], 0)
            old_payload = dict(payload)
            old_config = dict(old_payload["model_config"])
            for key in (
                "deck_context_mode",
                "deck_summary_tokens",
                "deck_encoder_layers",
                "deck_encoder_heads",
                "deck_signature_version",
            ):
                old_config.pop(key)
            old_payload["model_config"] = old_config
            old_payload.pop("deck_context_version")
            old_path = Path(directory) / "old.pt"
            torch.save(old_payload, old_path)
            old_loaded = load_checkpoint(old_path, device="cpu")
            self.assertEqual(
                old_loaded["config"].deck_context_mode, "none"
            )
            loaded = load_checkpoint(path, device="cpu")
        self.assertEqual(loaded["config"].deck_context_mode, "none")
        self.assertEqual(loaded["config"].to_dict(), model.config.to_dict())

        actions = torch.randn(len(self.tokens), 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(len(self.tokens), 2, dtype=torch.bool)
        with torch.no_grad():
            expected = model(
                **self.tensors,
                action_features=actions,
                action_mask=action_mask,
            )
            actual = loaded["model"](
                **self.tensors,
                action_features=actions,
                action_mask=action_mask,
            )
        self._assert_outputs_close(actual, expected)

    def test_survival_config_round_trip_and_validation(self) -> None:
        config = self._config(q_survival_mode="survival_v1")
        self.assertEqual(config.q_survival_mode, "survival_v1")
        self.assertEqual(config.q_survival_horizons, 8)
        self.assertEqual(config.q_survival_version, 1)
        round_tripped = EntityTransformerConfig.from_dict(config.to_dict())
        self.assertEqual(round_tripped.to_dict(), config.to_dict())

        legacy_data = dict(config.to_dict())
        for key in (
            "q_survival_mode",
            "q_survival_horizons",
            "q_survival_version",
        ):
            legacy_data.pop(key)
        legacy_config = EntityTransformerConfig.from_dict(legacy_data)
        self.assertEqual(legacy_config.q_survival_mode, "none")
        self.assertEqual(legacy_config.q_survival_horizons, 8)
        self.assertEqual(legacy_config.q_survival_version, 1)

        with self.assertRaises(ValueError):
            self._config(q_survival_mode="survival_v2")
        with self.assertRaises(ValueError):
            self._config(
                q_survival_mode="survival_v1", q_survival_horizons=7
            )
        with self.assertRaises(ValueError):
            self._config(q_survival_mode="survival_v1", q_survival_version=2)

    def test_survival_forward_shape_and_legacy_none(self) -> None:
        model = self._model(q_survival_mode="survival_v1")
        actions = torch.randn(len(self.tokens), 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(len(self.tokens), 2, dtype=torch.bool)
        with torch.no_grad():
            output = model(
                **self.tensors,
                action_features=actions,
                action_mask=action_mask,
            )
            empty = model(**self.tensors)
        logits = output.q_survival_logits
        self.assertIsNotNone(logits)
        self.assertEqual(tuple(logits.shape), (len(self.tokens), 2, 8))
        self.assertTrue(bool(torch.isfinite(logits).all()))
        self.assertEqual(
            tuple(empty.q_survival_logits.shape),
            (len(self.tokens), 0, 8),
        )

        legacy = self._model()
        self.assertFalse(hasattr(legacy, "q_survival_head"))
        with torch.no_grad():
            legacy_output = legacy(
                **self.tensors,
                action_features=actions,
                action_mask=action_mask,
            )
        self.assertIsNone(legacy_output.q_survival_logits)

    def test_survival_head_receives_gradients(self) -> None:
        model = self._model(q_survival_mode="survival_v1")
        model.train()
        actions = torch.randn(len(self.tokens), 2, ACTION_FEATURE_DIM)
        output = model(
            **self.tensors,
            action_features=actions,
            action_mask=torch.ones(len(self.tokens), 2, dtype=torch.bool),
        )
        output.q_survival_logits.sum().backward()
        for parameter in (
            model.q_survival_head.weight,
            model.q_survival_head.bias,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
        self.assertGreater(
            float(model.q_survival_head.bias.grad.abs().sum()), 0.0
        )

    def test_survival_migration_copies_q_win_rows(self) -> None:
        legacy = self._model()
        with torch.no_grad():
            legacy.q_win_head.weight.normal_()
            legacy.q_win_head.bias.normal_()
        source_weight = legacy.q_win_head.weight[0].clone()
        source_bias = legacy.q_win_head.bias[0].clone()
        optimizer = torch.optim.SGD(legacy.parameters(), lr=0.1)
        actions = torch.randn(len(self.tokens), 3, ACTION_FEATURE_DIM)
        action_mask = torch.ones(len(self.tokens), 3, dtype=torch.bool)
        with tempfile.TemporaryDirectory() as directory:
            legacy_path = Path(directory) / "legacy.pt"
            save_checkpoint(
                legacy_path,
                model=legacy,
                vocab=self.vocab,
                optimizer=optimizer,
            )
            migrated = load_checkpoint(
                legacy_path,
                device="cpu",
                q_survival_mode="survival_v1",
            )
            self.assertEqual(
                migrated["config"].q_survival_mode, "survival_v1"
            )
            self.assertEqual(migrated["config"].q_survival_horizons, 8)
            self.assertEqual(migrated["config"].q_survival_version, 1)
            self.assertTrue(migrated["survival_migrated"])
            self.assertNotIn("optimizer_state", migrated)
            model = migrated["model"]
            for horizon in range(8):
                torch.testing.assert_close(
                    model.q_survival_head.weight[horizon], source_weight
                )
                torch.testing.assert_close(
                    model.q_survival_head.bias[horizon], source_bias
                )

            with torch.no_grad():
                legacy_out = legacy(
                    **self.tensors,
                    action_features=actions,
                    action_mask=action_mask,
                )
                migrated_out = model(
                    **self.tensors,
                    action_features=actions,
                    action_mask=action_mask,
                )
            torch.testing.assert_close(
                migrated_out.q_win_logits, legacy_out.q_win_logits
            )
            logits = migrated_out.q_survival_logits
            self.assertEqual(
                tuple(logits.shape), (len(self.tokens), 3, 8)
            )
            # A5 is the fifth output column; all rows start identical.
            torch.testing.assert_close(
                logits[..., 4], migrated_out.q_win_logits
            )
            torch.testing.assert_close(
                logits, logits[..., :1].expand(-1, -1, 8)
            )

            survival_path = Path(directory) / "survival.pt"
            survival_optimizer = torch.optim.SGD(
                model.parameters(), lr=0.1
            )
            save_checkpoint(
                survival_path,
                model=model,
                vocab=self.vocab,
                optimizer=survival_optimizer,
            )
            reloaded = load_checkpoint(survival_path, device="cpu")
            self.assertEqual(
                reloaded["config"].q_survival_mode, "survival_v1"
            )
            self.assertNotIn("survival_migrated", reloaded)
            self.assertIn("optimizer_state", reloaded)
            for horizon in range(8):
                torch.testing.assert_close(
                    reloaded["model"].q_survival_head.weight[horizon],
                    source_weight,
                )
            with self.assertRaisesRegex(
                ValueError, "cannot be explicitly disabled"
            ):
                load_checkpoint(
                    survival_path,
                    device="cpu",
                    q_survival_mode="none",
                )
            explicit = load_checkpoint(
                survival_path,
                device="cpu",
                q_survival_mode="survival_v1",
            )
            self.assertNotIn("survival_migrated", explicit)

            legacy_loaded = load_checkpoint(legacy_path, device="cpu")
            self.assertEqual(
                legacy_loaded["config"].q_survival_mode, "none"
            )
            self.assertFalse(
                hasattr(legacy_loaded["model"], "q_survival_head")
            )
            self.assertNotIn("survival_migrated", legacy_loaded)
            with torch.no_grad():
                legacy_reloaded_out = legacy_loaded["model"](
                    **self.tensors,
                    action_features=actions,
                    action_mask=action_mask,
                )
            self.assertIsNone(legacy_reloaded_out.q_survival_logits)

    def test_survival_migration_requires_source_q_win_head(self) -> None:
        legacy = self._model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            save_checkpoint(path, model=legacy, vocab=self.vocab)
            payload = torch.load(
                path, map_location="cpu", weights_only=False
            )
            state = dict(payload["model_state"])
            del state["q_win_head.weight"]
            del state["q_win_head.bias"]
            payload["model_state"] = state
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "q_win_head"):
                load_checkpoint(
                    path,
                    device="cpu",
                    q_survival_mode="survival_v1",
                )

    def test_set_v1_requires_well_formed_deck_tensors(self) -> None:
        model = self._deck_model()
        state_only = {
            key: value
            for key, value in self.tensors.items()
            if not key.startswith("deck_")
        }
        with torch.no_grad():
            with self.assertRaises(ValueError):
                model(**state_only)
            deck = self._deck_inputs(
                [[(self._signature(0), 1)]] * len(self.tokens)
            )
            missing_mask = dict(deck)
            del missing_mask["deck_mask"]
            with self.assertRaises(ValueError):
                model(**self._with_deck(self.tensors, missing_mask))
            malformed = dict(deck)
            malformed["deck_signatures"] = torch.zeros(
                len(self.tokens), 1, 4, dtype=torch.long
            )
            with self.assertRaises(ValueError):
                model(**self._with_deck(self.tensors, malformed))
            bad_count = dict(deck)
            bad_count["deck_counts"] = torch.zeros(
                len(self.tokens), 1, dtype=torch.long
            )
            with self.assertRaises(ValueError):
                model(**self._with_deck(self.tensors, bad_count))

    def test_none_mode_ignores_supplied_deck_tensors(self) -> None:
        model = self._model()
        deck = self._deck_inputs(
            [
                [(self._signature(0), 4), (self._signature(1), 1)],
                [(self._signature(2), 2)],
                [(self._signature(3), 1)],
                [(self._signature(0), 1)],
            ]
        )
        with torch.no_grad():
            plain = model(**self.tensors)
            with_deck = model(**self._with_deck(self.tensors, deck))
        self._assert_outputs_close(with_deck, plain)

    def test_deck_entry_permutation_invariance(self) -> None:
        model = self._deck_model()
        rows = [
            [
                (self._signature(0), 3),
                (self._signature(1), 1),
                (self._signature(2), 2),
                (self._signature(3), 1),
            ]
        ] * len(self.tokens)
        deck = self._deck_inputs(rows)
        permutation = torch.tensor([2, 0, 3, 1])
        shuffled = {
            "deck_signatures": deck["deck_signatures"][:, permutation],
            "deck_counts": deck["deck_counts"][:, permutation],
            "deck_mask": deck["deck_mask"][:, permutation],
        }
        actions = torch.randn(len(self.tokens), 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(len(self.tokens), 2, dtype=torch.bool)
        with torch.no_grad():
            base_tokens = model._encode_deck(
                deck["deck_signatures"],
                deck["deck_counts"],
                deck["deck_mask"],
            )
            shuffled_tokens = model._encode_deck(
                shuffled["deck_signatures"],
                shuffled["deck_counts"],
                shuffled["deck_mask"],
            )
            base = model(
                **self._with_deck(self.tensors, deck),
                action_features=actions,
                action_mask=action_mask,
            )
            permuted = model(
                **self._with_deck(self.tensors, shuffled),
                action_features=actions,
                action_mask=action_mask,
            )
        torch.testing.assert_close(shuffled_tokens, base_tokens)
        self._assert_outputs_close(permuted, base)

    def test_count_weighted_attention_matches_explicit_expansion(self) -> None:
        model = self._deck_model()
        rows = [
            [
                (self._signature(0), 1),
                (self._signature(1), 3),
                (self._signature(2), 2),
                (self._signature(3), 1),
            ]
        ] * 2
        deck = self._deck_inputs(rows)
        # Isolate count-weighted attention from the entry count features.
        with torch.no_grad():
            model.deck_count_proj.weight.zero_()
            model.deck_count_proj.bias.zero_()
            compact = model._encode_deck(
                deck["deck_signatures"],
                deck["deck_counts"],
                deck["deck_mask"],
            )

        expanded_rows = []
        for row_index, row in enumerate(rows):
            expanded = []
            for signature, count in row:
                expanded.extend([(signature, 1)] * count)
            expanded_rows.append(expanded)
        expanded = self._deck_inputs(expanded_rows)
        with torch.no_grad():
            explicit = model._encode_deck(
                expanded["deck_signatures"],
                expanded["deck_counts"],
                expanded["deck_mask"],
            )
        torch.testing.assert_close(explicit, compact, atol=1e-5, rtol=1e-5)

    def test_count_feature_changes_entry_embedding(self) -> None:
        model = self._deck_model()
        one = self._deck_inputs([[(self._signature(0), 1)]])
        many = self._deck_inputs([[(self._signature(0), 4)]])
        with torch.no_grad():
            one_tokens = model._encode_deck(
                one["deck_signatures"],
                one["deck_counts"],
                one["deck_mask"],
            )
            many_tokens = model._encode_deck(
                many["deck_signatures"],
                many["deck_counts"],
                many["deck_mask"],
            )
        self.assertFalse(bool(torch.allclose(one_tokens, many_tokens)))

    def test_empty_and_fully_masked_decks_are_finite(self) -> None:
        model = self._deck_model()
        empty = {
            "deck_signatures": torch.zeros(len(self.tokens), 0, 5, dtype=torch.long),
            "deck_counts": torch.zeros(len(self.tokens), 0, dtype=torch.long),
            "deck_mask": torch.zeros(len(self.tokens), 0, dtype=torch.bool),
        }
        with torch.no_grad():
            empty_tokens = model._encode_deck(
                empty["deck_signatures"],
                empty["deck_counts"],
                empty["deck_mask"],
            )
            empty_output = model(**self._with_deck(self.tensors, empty))

            masked = self._deck_inputs(
                [
                    [(self._signature(0), 2), (self._signature(1), 1)]
                ] * len(self.tokens)
            )
            masked["deck_mask"] = torch.zeros_like(masked["deck_mask"])
            masked_tokens = model._encode_deck(
                masked["deck_signatures"],
                masked["deck_counts"],
                masked["deck_mask"],
            )
            masked_output = model(**self._with_deck(self.tensors, masked))
        self.assertEqual(empty_tokens.shape, (len(self.tokens), 32, 32))
        self.assertTrue(bool(torch.isfinite(empty_tokens).all()))
        self.assertTrue(bool(torch.isfinite(masked_tokens).all()))
        self.assertTrue(bool(torch.isfinite(empty_output.win_logits).all()))
        self.assertTrue(bool(torch.isfinite(masked_output.win_logits).all()))
        self.assertTrue(bool(torch.isfinite(masked_output.q_depth_logits).all()))

    def test_padded_deck_entries_do_not_change_outputs(self) -> None:
        model = self._deck_model()
        rows = [
            [(self._signature(0), 2), (self._signature(1), 1)],
            [(self._signature(2), 3)],
            [(self._signature(3), 1), (self._signature(0), 1)],
            [(self._signature(1), 2)],
        ]
        compact = self._deck_inputs(rows)
        padded = self._deck_inputs(rows, width=6)
        actions = torch.randn(len(self.tokens), 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(len(self.tokens), 2, dtype=torch.bool)
        with torch.no_grad():
            compact_tokens = model._encode_deck(
                compact["deck_signatures"],
                compact["deck_counts"],
                compact["deck_mask"],
            )
            padded_tokens = model._encode_deck(
                padded["deck_signatures"],
                padded["deck_counts"],
                padded["deck_mask"],
            )
            compact_output = model(
                **self._with_deck(self.tensors, compact),
                action_features=actions,
                action_mask=action_mask,
            )
            padded_output = model(
                **self._with_deck(self.tensors, padded),
                action_features=actions,
                action_mask=action_mask,
            )
        torch.testing.assert_close(padded_tokens, compact_tokens)
        self._assert_outputs_close(padded_output, compact_output)

    def test_action_slice_and_positions_unchanged_with_deck_tokens(self) -> None:
        model = self._deck_model()
        batch_size = len(self.tokens)
        actions = torch.randn(batch_size, 2, ACTION_FEATURE_DIM)
        action_mask = torch.ones(batch_size, 2, dtype=torch.bool)
        padded_actions = torch.randn(batch_size, 5, ACTION_FEATURE_DIM)
        padded_actions[:, :2] = actions
        padded_mask = torch.zeros(batch_size, 5, dtype=torch.bool)
        padded_mask[:, :2] = True
        deck = self._deck_inputs(
            [[(self._signature(0), 2), (self._signature(1), 1)]]
            * batch_size
        )
        with torch.no_grad():
            base = model(
                **self._with_deck(self.tensors, deck),
                action_features=actions,
                action_mask=action_mask,
            )
            extended = model(
                **self._with_deck(self.tensors, deck),
                action_features=padded_actions,
                action_mask=padded_mask,
            )
        self.assertEqual(base.q_win_logits.shape, (batch_size, 2))
        self.assertEqual(base.q_depth_logits.shape, (batch_size, 2, 38))
        torch.testing.assert_close(
            extended.q_win_logits[:, :2], base.q_win_logits
        )
        torch.testing.assert_close(
            extended.q_depth_logits[:, :2], base.q_depth_logits
        )
        torch.testing.assert_close(extended.win_logits, base.win_logits)

        short_index = min(
            range(len(self.tokens)),
            key=lambda index: len(self.tokens[index]),
        )
        long_index = max(
            range(len(self.tokens)),
            key=lambda index: len(self.tokens[index]),
        )
        if short_index == long_index:  # pragma: no cover - fixture invariant
            self.skipTest("fixture observations all have the same length")
        single_actions = torch.randn(1, 2, ACTION_FEATURE_DIM)
        single_mask = torch.ones(1, 2, dtype=torch.bool)
        single_deck = self._deck_inputs(
            [[(self._signature(0), 2), (self._signature(1), 1)]]
        )
        batched_deck = self._deck_inputs(
            [
                [(self._signature(0), 2), (self._signature(1), 1)],
                [(self._signature(0), 2), (self._signature(1), 1)],
            ]
        )
        with torch.no_grad():
            short_single = model(
                **self._with_deck(
                    entity_batch_to_tensors(
                        collate_entity_tokens([self.tokens[short_index]])
                    ),
                    single_deck,
                ),
                action_features=single_actions,
                action_mask=single_mask,
            )
            long_single = model(
                **self._with_deck(
                    entity_batch_to_tensors(
                        collate_entity_tokens([self.tokens[long_index]])
                    ),
                    single_deck,
                ),
                action_features=single_actions,
                action_mask=single_mask,
            )
            short_first = model(
                **self._with_deck(
                    entity_batch_to_tensors(
                        collate_entity_tokens(
                            [self.tokens[short_index], self.tokens[long_index]]
                        )
                    ),
                    batched_deck,
                ),
                action_features=torch.cat([single_actions, single_actions]),
                action_mask=torch.cat([single_mask, single_mask]),
            )
            long_first = model(
                **self._with_deck(
                    entity_batch_to_tensors(
                        collate_entity_tokens(
                            [self.tokens[long_index], self.tokens[short_index]]
                        )
                    ),
                    batched_deck,
                ),
                action_features=torch.cat([single_actions, single_actions]),
                action_mask=torch.cat([single_mask, single_mask]),
            )
        for single, batched, row in (
            (short_single, short_first, 0),
            (short_single, long_first, 1),
            (long_single, short_first, 1),
            (long_single, long_first, 0),
        ):
            torch.testing.assert_close(
                batched.q_win_logits[row], single.q_win_logits[0]
            )
            torch.testing.assert_close(
                batched.q_depth_logits[row], single.q_depth_logits[0]
            )
            torch.testing.assert_close(
                batched.q_return[row], single.q_return[0]
            )
            torch.testing.assert_close(
                batched.win_logits[row], single.win_logits[0]
            )

    def test_deck_tokens_do_not_count_toward_max_tokens(self) -> None:
        state_width = int(self.tensors["type_ids"].shape[1])
        model = self._deck_model(
            max_tokens=state_width,
            max_positions=max(256, state_width),
        )
        deck = self._deck_inputs(
            [[(self._signature(0), 2), (self._signature(1), 1)]]
            * len(self.tokens)
        )
        with torch.no_grad():
            output = model(**self._with_deck(self.tensors, deck))
        self.assertEqual(output.win_logits.shape, (len(self.tokens),))
        self.assertTrue(bool(torch.isfinite(output.win_logits).all()))

    def test_set_v1_checkpoint_round_trip(self) -> None:
        model = self._deck_model()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name.startswith("deck_"):
                    parameter.normal_(std=0.05)
        deck = self._deck_inputs(
            [
                [(self._signature(0), 2), (self._signature(1), 1)],
                [(self._signature(2), 3)],
                [(self._signature(3), 1), (self._signature(0), 1)],
                [(self._signature(1), 2)],
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deck.pt"
            save_checkpoint(path, model=model, vocab=self.vocab)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(
                payload["deck_context_version"], 1
            )
            loaded = load_checkpoint(path, device="cpu")

        self.assertEqual(loaded["config"].deck_context_mode, "set_v1")
        self.assertEqual(loaded["config"].deck_summary_tokens, 32)
        self.assertEqual(loaded["config"].deck_encoder_layers, 1)
        self.assertEqual(loaded["config"].deck_encoder_heads, 4)
        self.assertEqual(loaded["config"].deck_signature_version, 1)
        self.assertEqual(
            loaded["config"].to_dict(), model.config.to_dict()
        )
        loaded_model = loaded["model"]
        for key, value in model.state_dict().items():
            torch.testing.assert_close(
                loaded_model.state_dict()[key].cpu(), value.cpu()
            )

        target = EntityTransformer(model.config)
        missing, unexpected = target.load_state_dict(model.state_dict())
        self.assertEqual(missing, [])
        self.assertEqual(unexpected, [])
        for key in model.state_dict():
            if key.startswith("deck_"):
                torch.testing.assert_close(
                    target.state_dict()[key], model.state_dict()[key]
                )

        with torch.no_grad():
            expected = model(**self._with_deck(self.tensors, deck))
            actual = loaded_model(**self._with_deck(self.tensors, deck))
        self._assert_outputs_close(actual, expected)

    def test_deck_parameters_are_in_optimizer_and_receive_gradients(self) -> None:
        model = self._deck_model().train()
        deck_parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if name.startswith("deck_")
        ]
        self.assertTrue(deck_parameters)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer_ids = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        self.assertTrue(
            all(id(parameter) in optimizer_ids for parameter in deck_parameters)
        )
        deck = self._deck_inputs(
            [[(self._signature(0), 2), (self._signature(1), 1)]]
            * len(self.tokens)
        )
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if name.startswith("deck_")
        }
        output = model(**self._with_deck(self.tensors, deck))
        loss = output.win_logits.sum() + output.q_win_logits.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in deck_parameters
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(
            all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
        )
        self.assertTrue(
            any(float(gradient.abs().sum()) > 0 for gradient in gradients)
        )
        optimizer.step()
        moved = [
            name
            for name, parameter in model.named_parameters()
            if name.startswith("deck_")
            and not torch.equal(parameter.detach(), before[name])
        ]
        self.assertTrue(moved)

    def test_deck_checkpoint_migration_and_validation(self) -> None:
        legacy = self._model()
        deck = self._deck_inputs(
            [[(self._signature(0), 2), (self._signature(1), 1)]]
            * len(self.tokens)
        )
        with tempfile.TemporaryDirectory() as directory:
            legacy_path = Path(directory) / "legacy.pt"
            save_checkpoint(legacy_path, model=legacy, vocab=self.vocab)
            migrated = load_checkpoint(
                legacy_path,
                device="cpu",
                deck_context_mode="set_v1",
            )
            migrated_model = migrated["model"]
            self.assertEqual(
                migrated_model.config.deck_context_mode, "set_v1"
            )
            self.assertEqual(
                migrated_model.config.deck_summary_tokens, 32
            )
            self.assertEqual(
                migrated_model.config.deck_signature_version, 1
            )
            with torch.no_grad():
                output = migrated_model(
                    **self._with_deck(self.tensors, deck)
                )
            self.assertTrue(
                bool(torch.isfinite(output.win_logits).all())
            )

            migrated_path = Path(directory) / "migrated.pt"
            save_checkpoint(
                migrated_path, model=migrated_model, vocab=self.vocab
            )
            reloaded = load_checkpoint(migrated_path, device="cpu")
            self.assertEqual(
                reloaded["config"].deck_context_mode, "set_v1"
            )
            with self.assertRaises(ValueError):
                load_checkpoint(
                    migrated_path,
                    device="cpu",
                    deck_context_mode="none",
                )

            payload = torch.load(
                migrated_path, map_location="cpu", weights_only=False
            )
            broken = dict(payload)
            broken["deck_context_version"] = 99
            broken_path = Path(directory) / "broken.pt"
            torch.save(broken, broken_path)
            with self.assertRaises(ValueError):
                load_checkpoint(broken_path, device="cpu")

    def test_entity_tensor_batch_deck_plumbing(self) -> None:
        model = self._deck_model()
        state_tensors = {
            key: value
            for key, value in self.tensors.items()
            if not key.startswith("deck_")
        }
        legacy = EntityTensorBatch(
            type_ids=state_tensors["type_ids"],
            category_ids=state_tensors["category_ids"],
            features=state_tensors["token_features"],
            positions=state_tensors["positions"],
            valid_mask=state_tensors["valid_mask"],
            global_features=state_tensors["global_features"],
            token_counts=torch.tensor(self.batch.token_counts),
        )
        legacy_converted = entity_batch_to_tensors(legacy)
        self.assertNotIn("deck_signatures", legacy_converted)
        with torch.no_grad():
            with self.assertRaises(ValueError):
                model(batch=legacy)

        deck = self._deck_inputs(
            [[(self._signature(0), 2), (self._signature(1), 1)]]
            * len(self.tokens)
        )
        with_deck = EntityTensorBatch(
            type_ids=state_tensors["type_ids"],
            category_ids=state_tensors["category_ids"],
            features=state_tensors["token_features"],
            positions=state_tensors["positions"],
            valid_mask=state_tensors["valid_mask"],
            global_features=state_tensors["global_features"],
            token_counts=torch.tensor(self.batch.token_counts),
            deck_signatures=deck["deck_signatures"],
            deck_counts=deck["deck_counts"],
            deck_mask=deck["deck_mask"],
        )
        converted = entity_batch_to_tensors(with_deck)
        for key in ("deck_signatures", "deck_counts", "deck_mask"):
            self.assertIn(key, converted)
        with torch.no_grad():
            from_batch = model(batch=with_deck)
            from_tensors = model(**self._with_deck(state_tensors, deck))
        self._assert_outputs_close(from_batch, from_tensors)

    def test_gradient_step(self) -> None:
        torch.manual_seed(1)
        model = EntityTransformer(self._config()).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch_size = len(self.tokens)
        action_count = 2
        actions = torch.randn(batch_size, action_count, ACTION_FEATURE_DIM)
        action_mask = torch.ones(batch_size, action_count, dtype=torch.bool)
        win_targets = torch.tensor([1.0, 0.0, 0.0, 1.0])
        depth_targets = torch.tensor([1, 3, 0, 4], dtype=torch.long)
        q_win_targets = torch.rand(batch_size, action_count)
        q_depth_targets = torch.softmax(
            torch.randn(batch_size, action_count, 38), dim=-1
        )

        optimizer.zero_grad(set_to_none=True)
        output = model(
            **self.tensors,
            action_features=actions,
            action_mask=action_mask,
        )
        loss = (
            F.binary_cross_entropy_with_logits(output.win_logits, win_targets)
            + F.cross_entropy(output.depth_logits, depth_targets)
            + F.binary_cross_entropy_with_logits(
                output.q_win_logits, q_win_targets
            )
            - (
                q_depth_targets
                * F.log_softmax(output.q_depth_logits, dim=-1)
            ).sum(dim=-1).mean()
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(bool(torch.isfinite(grad).all()) for grad in gradients))
        optimizer.step()
        self.assertTrue(
            all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())
        )

    def test_cached_state_tensors_match_uncached_collation(self) -> None:
        cache = EntityTokenTensorCache(capacity=8)
        cached = entity_states_to_tensors(
            [self.tokens[0], self.tokens[1]], cache=cache
        )
        uncached = entity_batch_to_tensors(
            collate_entity_tokens([self.tokens[0], self.tokens[1]])
        )
        self.assertEqual(tuple(cached), tuple(uncached))
        for key, expected in uncached.items():
            self.assertEqual(cached[key].dtype, expected.dtype)
            self.assertTrue(torch.equal(cached[key], expected))
        stats = cache.stats()
        self.assertEqual(stats["entries"], 2)
        self.assertEqual(stats["misses"], 2)

        repeated = entity_states_to_tensors([self.tokens[0]], cache=cache)
        single = entity_batch_to_tensors(collate_entity_tokens([self.tokens[0]]))
        for key, expected in single.items():
            self.assertTrue(torch.equal(repeated[key], expected))
        stats = cache.stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 2)

    def test_state_tensor_cache_is_bounded_and_evicts_lru(self) -> None:
        cache = EntityTokenTensorCache(capacity=1)
        first = entity_states_to_tensors([self.tokens[0]], cache=cache)
        self.assertEqual(len(cache), 1)
        entity_states_to_tensors([self.tokens[1]], cache=cache)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.stats()["evictions"], 1)
        # The evicted state is rebuilt rather than served stale tensors.
        again = entity_states_to_tensors([self.tokens[0]], cache=cache)
        for key, expected in first.items():
            self.assertTrue(torch.equal(again[key], expected))
        self.assertEqual(cache.stats()["misses"], 3)

    def test_disabled_state_tensor_cache_rebuilds_every_state(self) -> None:
        cache = EntityTokenTensorCache(capacity=0)
        entity_states_to_tensors([self.tokens[0]], cache=cache)
        entity_states_to_tensors([self.tokens[0]], cache=cache)
        stats = cache.stats()
        self.assertEqual(stats["entries"], 0)
        self.assertEqual(stats["hits"], 0)
        self.assertEqual(stats["misses"], 2)


if __name__ == "__main__":
    unittest.main()
