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
from jimbo_rl.policy import ACTION_FEATURE_DIM  # noqa: E402

try:  # Torch is optional in this environment.
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:  # pragma: no cover - depends on the host environment
    _HAS_TORCH = False

if _HAS_TORCH:
    from jimbo_rl.action_refs import ActionEntityRefs  # noqa: E402
    from jimbo_rl.entity_transformer import (  # noqa: E402
        EntityTransformer,
        EntityTransformerConfig,
        entity_batch_to_tensors,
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
            for key, value in (
                ("action_feature_version", 999),
                ("action_feature_dim", 1),
            ):
                broken = dict(payload)
                broken[key] = value
                broken_path = Path(directory) / f"broken-{key}.pt"
                torch.save(broken, broken_path)
                with self.assertRaises(ValueError):
                    load_checkpoint(broken_path, device="cpu")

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


if __name__ == "__main__":
    unittest.main()
