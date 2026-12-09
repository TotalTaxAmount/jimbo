"""Entity/attention value-and-Q transformer.

The model consumes the typed entity sequence produced by
:mod:`jimbo_rl.entities`:

``CLS, GLOBAL, JOKER*, CARD*, CONSUMABLE*, SHOP*, VOUCHER*, TAG*, PACK*, ACTION*``

The GLOBAL token is projected from the complete existing 2,554-float flat
feature vector. Entity and action tokens use their own embeddings/features.
Joker order, hand order, and shop slot order are kept by the tokenizer, so the
self-attention layer can model interactions such as "this Joker's value depends
on the Joker before it".

Heads
-----
* value heads from the CLS output: ``win_logit`` and 38-bin ``depth_logits``;
* Q heads from every action token output: per-action ``q_win_logits``,
  38-bin ``q_depth_logits``, and a scalar discounted ``q_return``;
* a state-level ``hint_win_logits`` head for Macro→Micro blind intents.

There is deliberately no policy / behavior-cloning head. The per-action Q
interface is the training target for search labels now and the action-value
interface for later online RL. Actions are represented by
``jimbo_rl.policy.encode_action``; a chosen action is never an input or target.

Importing this module requires PyTorch. The tokenizer
(:mod:`jimbo_rl.entities`) stays standard-library only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

from .entities import (
    ACTION_TYPE_ID,
    CLS_TYPE_ID,
    ENTITY_SCHEMA_VERSION,
    GLOBAL_TYPE_ID,
    NUM_CATEGORIES,
    NUM_TOKEN_TYPES,
    TOKEN_FEATURE_DIM,
    EntityBatch,
    EntityVocab,
)
from .action_refs import (
    ACTION_REFERENCE_SCHEMA_VERSION,
    ActionEntityRefs,
)
from .features import FEATURE_DIM, FEATURE_VERSION
from .policy import ACTION_FEATURE_DIM, ACTION_FEATURE_VERSION, MAX_ACTION_TARGETS
from .schema import DEPTH_BINS, DEPTH_MIN_ANTE


def _default_category_sizes() -> tuple[int, ...]:
    return EntityVocab().category_sizes


@dataclass(frozen=True)
class EntityTransformerConfig:
    """Model and token-schema dimensions.

    ``category_sizes`` is the fixed axis order from
    :data:`jimbo_rl.entities.CATEGORY_NAMES`, including pad and unknown ids.
    Persist it with the vocab so a checkpoint cannot be loaded against a
    tokenizer with a different id layout.
    """

    d_model: int = 128
    nhead: int = 4
    layers: int = 4
    ff: int = 512
    dropout: float = 0.1
    max_tokens: int = 256
    max_positions: int = 256
    action_feature_dim: int = ACTION_FEATURE_DIM
    depth_bins: int = DEPTH_BINS
    depth_min: int = DEPTH_MIN_ANTE
    token_feature_dim: int = TOKEN_FEATURE_DIM
    global_feature_dim: int = FEATURE_DIM
    category_sizes: tuple[int, ...] = field(default_factory=_default_category_sizes)
    num_token_types: int = NUM_TOKEN_TYPES
    hint_count: int = 12
    action_link_mode: str = "none"
    action_secondary_slots: int = 0

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if self.hint_count <= 0:
            raise ValueError("hint_count must be positive")
        if self.nhead <= 0 or self.d_model % self.nhead != 0:
            raise ValueError("nhead must be positive and divide d_model")
        if self.layers <= 0:
            raise ValueError("layers must be positive")
        if self.ff <= 0:
            raise ValueError("ff must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.max_tokens <= 0 or self.max_positions <= 0:
            raise ValueError("max_tokens and max_positions must be positive")
        if self.max_tokens > self.max_positions:
            raise ValueError("max_tokens cannot exceed max_positions")
        if self.action_feature_dim != ACTION_FEATURE_DIM:
            raise ValueError(
                f"action_feature_dim must be {ACTION_FEATURE_DIM}, "
                f"got {self.action_feature_dim}"
            )
        if self.depth_bins != DEPTH_BINS:
            raise ValueError(f"depth_bins must be {DEPTH_BINS}, got {self.depth_bins}")
        if self.depth_min != DEPTH_MIN_ANTE:
            raise ValueError(
                f"depth_min must be {DEPTH_MIN_ANTE}, got {self.depth_min}"
            )
        if self.token_feature_dim != TOKEN_FEATURE_DIM:
            raise ValueError(
                f"token_feature_dim must be {TOKEN_FEATURE_DIM}, "
                f"got {self.token_feature_dim}"
            )
        if self.global_feature_dim != FEATURE_DIM:
            raise ValueError(
                f"global_feature_dim must be {FEATURE_DIM}, "
                f"got {self.global_feature_dim}"
            )
        if len(self.category_sizes) != NUM_CATEGORIES:
            raise ValueError(
                f"category_sizes must have {NUM_CATEGORIES} axes, "
                f"got {len(self.category_sizes)}"
            )
        if any(size <= 1 for size in self.category_sizes):
            raise ValueError("every category axis needs at least pad and unknown ids")
        if self.num_token_types < CLS_TYPE_ID + 1:
            raise ValueError("num_token_types does not cover the CLS/action ids")
        if self.action_link_mode not in ("none", "entity_v1"):
            raise ValueError(
                f"unknown action_link_mode {self.action_link_mode!r}"
            )
        if self.action_secondary_slots < 0:
            raise ValueError("action_secondary_slots must be non-negative")
        if self.action_secondary_slots > MAX_ACTION_TARGETS:
            raise ValueError(
                "action_secondary_slots cannot exceed MAX_ACTION_TARGETS"
            )
        if (
            self.action_link_mode == "none"
            and self.action_secondary_slots != 0
        ):
            raise ValueError(
                "action_secondary_slots requires entity_v1 action linking"
            )

    @classmethod
    def from_vocab(
        cls, vocab: EntityVocab, **overrides: Any
    ) -> "EntityTransformerConfig":
        overrides.setdefault("category_sizes", vocab.category_sizes)
        return cls(**overrides)

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_model": self.d_model,
            "nhead": self.nhead,
            "layers": self.layers,
            "ff": self.ff,
            "dropout": self.dropout,
            "max_tokens": self.max_tokens,
            "max_positions": self.max_positions,
            "action_feature_dim": self.action_feature_dim,
            "depth_bins": self.depth_bins,
            "depth_min": self.depth_min,
            "token_feature_dim": self.token_feature_dim,
            "global_feature_dim": self.global_feature_dim,
            "category_sizes": list(self.category_sizes),
            "num_token_types": self.num_token_types,
            "hint_count": self.hint_count,
            "action_link_mode": self.action_link_mode,
            "action_secondary_slots": self.action_secondary_slots,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EntityTransformerConfig":
        known = {
            "d_model",
            "nhead",
            "layers",
            "ff",
            "dropout",
            "max_tokens",
            "max_positions",
            "action_feature_dim",
            "depth_bins",
            "depth_min",
            "token_feature_dim",
            "global_feature_dim",
            "category_sizes",
            "num_token_types",
            "hint_count",
            "action_link_mode",
            "action_secondary_slots",
        }
        values = {key: value for key, value in data.items() if key in known}
        if "category_sizes" in values and values["category_sizes"] is not None:
            values["category_sizes"] = tuple(
                int(size) for size in values["category_sizes"]
            )
        return cls(**values)


@dataclass(frozen=True)
class EntityTransformerOutput:
    """Value and per-action Q outputs."""

    win_logits: Tensor  # [B]
    depth_logits: Tensor  # [B, depth_bins]
    q_win_logits: Tensor  # [B, A]
    q_depth_logits: Tensor  # [B, A, depth_bins]
    q_return: Tensor  # [B, A] discounted shaped return
    hint_win_logits: Tensor  # [B, hint_count]
    hint_clear_logits: Tensor  # [B, hint_count]


@dataclass(frozen=True)
class EntityTensorBatch:
    """Already-materialized entity batch for the shard fast path.

    Inputs mirror the tensors returned by :func:`entity_batch_to_tensors`, so
    lazy corpus batches can skip building Python nested tuples.
    """

    type_ids: Tensor
    category_ids: Tensor
    features: Tensor
    positions: Tensor
    valid_mask: Tensor
    global_features: Tensor
    token_counts: Tensor

    @property
    def batch_size(self) -> int:
        return int(self.type_ids.shape[0])

    @property
    def max_tokens(self) -> int:
        return int(self.type_ids.shape[1]) if self.type_ids.dim() == 2 else 0

    @property
    def category_count(self) -> int:
        if self.category_ids.dim() != 3:
            return 0
        return int(self.category_ids.shape[2])

    def __len__(self) -> int:
        return self.batch_size


def _move_tensor_batch(
    batch: EntityTensorBatch,
    device: torch.device | str | None,
) -> dict[str, Tensor]:
    type_ids = batch.type_ids
    category_ids = batch.category_ids
    features = batch.features
    positions = batch.positions
    valid_mask = batch.valid_mask
    global_features = batch.global_features

    if type_ids.dim() != 2:
        raise ValueError("type_ids must be [batch, tokens]")
    if category_ids.dim() != 3:
        raise ValueError("category_ids must be [batch, tokens, categories]")
    if features.dim() != 3:
        raise ValueError("features must be [batch, tokens, feature_dim]")
    if positions.shape != type_ids.shape or valid_mask.shape != type_ids.shape:
        raise ValueError("positions/valid_mask must match type_ids")
    if global_features.dim() != 2:
        raise ValueError("global_features must be [batch, feature_dim]")
    if type_ids.shape[0] == 0 or type_ids.shape[1] == 0:
        raise ValueError("cannot convert an empty entity batch")

    tensors = {
        "type_ids": type_ids,
        "category_ids": category_ids,
        "token_features": features,
        "positions": positions,
        "valid_mask": valid_mask,
        "global_features": global_features,
    }
    if device is None:
        return tensors
    return {key: value.to(device) for key, value in tensors.items()}


def entity_batch_to_tensors(
    batch: EntityBatch | EntityTensorBatch,
    *,
    device: torch.device | str | None = None,
) -> dict[str, Tensor]:
    """Convert an entity batch into the model's tensor inputs."""

    if isinstance(batch, EntityTensorBatch):
        return _move_tensor_batch(batch, device)
    if not isinstance(batch, EntityBatch):
        raise TypeError(f"expected EntityBatch, got {type(batch).__name__}")
    if not batch.type_ids:
        raise ValueError("cannot convert an empty entity batch")

    def tensor(value: Any, dtype: torch.dtype) -> Tensor:
        result = torch.tensor(value, dtype=dtype)
        return result if device is None else result.to(device)

    type_ids = tensor(batch.type_ids, torch.long)
    category_ids = tensor(batch.category_ids, torch.long)
    features = tensor(batch.features, torch.float32)
    positions = tensor(batch.positions, torch.long)
    valid_mask = tensor(batch.valid_mask, torch.bool)
    global_features = tensor(batch.global_features, torch.float32)

    if type_ids.dim() != 2:
        raise ValueError("type_ids must be [batch, tokens]")
    if category_ids.dim() != 3:
        raise ValueError("category_ids must be [batch, tokens, categories]")
    if features.dim() != 3:
        raise ValueError("features must be [batch, tokens, feature_dim]")
    if positions.shape != type_ids.shape or valid_mask.shape != type_ids.shape:
        raise ValueError("positions/valid_mask must match type_ids")
    if global_features.dim() != 2:
        raise ValueError("global_features must be [batch, feature_dim]")
    return {
        "type_ids": type_ids,
        "category_ids": category_ids,
        "token_features": features,
        "positions": positions,
        "valid_mask": valid_mask,
        "global_features": global_features,
    }


class EntityTransformer(nn.Module):
    """Batch-first entity transformer with value and per-action Q heads."""

    def __init__(self, config: EntityTransformerConfig | None = None) -> None:
        super().__init__()
        self.config = config or EntityTransformerConfig()

        self.token_type_embedding = nn.Embedding(
            self.config.num_token_types, self.config.d_model, padding_idx=0
        )
        self.category_embeddings = nn.ModuleList(
            [
                nn.Embedding(size, self.config.d_model, padding_idx=0)
                for size in self.config.category_sizes
            ]
        )
        self.position_embedding = nn.Embedding(
            self.config.max_positions, self.config.d_model
        )
        self.token_feature_proj = nn.Sequential(
            nn.Linear(self.config.token_feature_dim, self.config.d_model),
            nn.LayerNorm(self.config.d_model),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
        )
        self.global_feature_proj = nn.Sequential(
            nn.Linear(self.config.global_feature_dim, self.config.d_model),
            nn.LayerNorm(self.config.d_model),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, self.config.d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.input_norm = nn.LayerNorm(self.config.d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=self.config.d_model,
            nhead=self.config.nhead,
            dim_feedforward=self.config.ff,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=self.config.layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(self.config.d_model)

        self.value_win_head = nn.Linear(self.config.d_model, 1)
        self.value_depth_head = nn.Linear(self.config.d_model, self.config.depth_bins)

        self.action_feature_proj = nn.Sequential(
            nn.Linear(self.config.action_feature_dim, self.config.d_model),
            nn.GELU(),
            nn.LayerNorm(self.config.d_model),
            nn.Dropout(self.config.dropout),
        )
        self.action_norm = nn.LayerNorm(self.config.d_model)
        if self.config.action_link_mode == "entity_v1":
            self.action_primary_proj = nn.Linear(
                self.config.d_model, self.config.d_model, bias=False
            )
            nn.init.zeros_(self.action_primary_proj.weight)
            if self.config.action_secondary_slots > 0:
                self.action_secondary_proj = nn.Linear(
                    self.config.d_model, self.config.d_model, bias=False
                )
                nn.init.zeros_(self.action_secondary_proj.weight)
        self.q_win_head = nn.Linear(self.config.d_model, 1)
        self.q_depth_head = nn.Linear(self.config.d_model, self.config.depth_bins)
        self.q_return_head = nn.Linear(self.config.d_model, 1)
        nn.init.normal_(self.q_return_head.weight, std=0.02)
        nn.init.zeros_(self.q_return_head.bias)
        self.hint_win_head = nn.Linear(
            self.config.d_model, self.config.hint_count
        )
        nn.init.normal_(self.hint_win_head.weight, std=0.02)
        nn.init.zeros_(self.hint_win_head.bias)
        self.hint_clear_head = nn.Linear(
            self.config.d_model, self.config.hint_count
        )
        nn.init.normal_(self.hint_clear_head.weight, std=0.02)
        nn.init.zeros_(self.hint_clear_head.bias)

        self.register_buffer(
            "ante_values",
            torch.arange(
                self.config.depth_min,
                self.config.depth_min + self.config.depth_bins,
                dtype=torch.float32,
            ),
            persistent=False,
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def depth_bins(self) -> int:
        return self.config.depth_bins

    def _embed_state(
        self,
        *,
        type_ids: Tensor,
        category_ids: Tensor,
        token_features: Tensor,
        positions: Tensor,
        valid_mask: Tensor,
        global_features: Tensor,
    ) -> tuple[Tensor, Tensor, int]:
        if type_ids.dim() != 2:
            raise ValueError("type_ids must be [batch, tokens]")
        batch_size, token_count = type_ids.shape
        if category_ids.shape[:2] != type_ids.shape:
            raise ValueError("category_ids batch/token shape does not match type_ids")
        if category_ids.shape[-1] != NUM_CATEGORIES:
            raise ValueError(
                f"category_ids needs {NUM_CATEGORIES} axes, "
                f"got {category_ids.shape[-1]}"
            )
        if token_features.shape != (
            batch_size,
            token_count,
            self.config.token_feature_dim,
        ):
            raise ValueError("token_features shape does not match type_ids")
        if positions.shape != type_ids.shape or valid_mask.shape != type_ids.shape:
            raise ValueError("positions/valid_mask shape does not match type_ids")
        if global_features.shape != (batch_size, self.config.global_feature_dim):
            raise ValueError("global_features shape does not match the batch")
        if token_count == 0:
            raise ValueError("the entity sequence needs at least the global token")
        if int(positions.max()) >= self.config.max_positions:
            raise ValueError("token position exceeds max_positions")

        embedded = self.token_feature_proj(token_features)
        embedded = embedded + self.token_type_embedding(type_ids)
        embedded = embedded + self.position_embedding(positions)
        for axis, embedding in enumerate(self.category_embeddings):
            embedded = embedded + embedding(category_ids[..., axis])

        global_mask = type_ids.eq(GLOBAL_TYPE_ID)
        global_count = global_mask.sum(dim=1)
        if not bool(torch.all(global_count == 1)):
            raise ValueError("each row must contain exactly one GLOBAL token")
        global_vector = self.global_feature_proj(global_features).unsqueeze(1)
        embedded = embedded + global_vector * global_mask.unsqueeze(-1).to(
            embedded.dtype
        )
        return self.input_norm(embedded), valid_mask.bool(), token_count

    def _embed_actions(
        self,
        action_features: Tensor | None,
        action_mask: Tensor | None,
        *,
        state_embedded: Tensor,
        state_mask: Tensor,
        state_token_count: int,
        action_primary_refs: Tensor | None,
        action_secondary_refs: Tensor | None,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, int]:
        batch_size = action_features.shape[0] if action_features is not None else 0
        if action_features is None:
            return (
                torch.zeros(
                    (0, 0, self.config.d_model), device=self.device, dtype=dtype
                ),
                torch.zeros((0, 0), device=self.device, dtype=torch.bool),
                0,
            )

        if action_features.dim() != 3:
            raise ValueError("action_features must be [batch, actions, features]")
        if action_features.shape[-1] != self.config.action_feature_dim:
            raise ValueError(
                f"action feature dim {action_features.shape[-1]} != "
                f"{self.config.action_feature_dim}"
            )
        action_count = action_features.shape[1]
        if action_mask is None:
            action_mask = torch.ones(
                (batch_size, action_count),
                dtype=torch.bool,
                device=action_features.device,
            )
        if action_mask.shape != (batch_size, action_count):
            raise ValueError("action_mask must be [batch, actions]")
        action_mask = action_mask.bool()
        if action_count == 0:
            return (
                action_features.new_zeros(
                    (batch_size, 0, self.config.d_model)
                ),
                action_mask,
                0,
            )

        if state_mask.shape != (batch_size, state_token_count):
            raise ValueError(
                "state_mask must match the padded state token width"
            )
        # CLS is position 0; valid state tokens are 1..L. Actions start at
        # L+1 for each row, not at the padded batch width. This keeps a state's
        # action positions identical whether it is scored alone or alongside
        # longer observations. The tokenizer contract is contiguous,
        # right-padded valid state tokens, so the mask sum is the true length.
        state_lengths = state_mask.long().sum(dim=1)
        action_positions = (
            state_lengths[:, None]
            + 1
            + torch.arange(
                action_count,
                device=action_features.device,
            )[None, :]
        )
        # Large legal-action lists (for example a crowded shop) can exceed the
        # learned position table. Clamp overflow to the final position rather
        # than failing the whole decision; action identity comes from the
        # action features and type embedding, not from a unique index.
        action_positions = action_positions.clamp(
            max=self.config.max_positions - 1
        )

        embedded = self.action_feature_proj(action_features)
        embedded = embedded + self.token_type_embedding(
            torch.full(
                (batch_size, action_count),
                ACTION_TYPE_ID,
                dtype=torch.long,
                device=action_features.device,
            )
        )
        embedded = embedded + self.position_embedding(action_positions)

        if self.config.action_link_mode == "entity_v1":
            if action_primary_refs is None:
                raise ValueError(
                    "entity-linked actions require primary references"
                )
            if action_primary_refs.shape != (batch_size, action_count):
                raise ValueError(
                    "action_primary_refs must be [batch, actions]"
                )
            if torch.any(action_primary_refs < -1):
                raise ValueError(
                    "primary references must be -1 or non-negative"
                )
            present_primary = action_primary_refs >= 0
            if torch.any(
                present_primary
                & (
                    action_primary_refs
                    >= state_lengths[:, None]
                )
            ):
                raise ValueError(
                    "primary reference points outside the state tokens"
                )
            primary_index = action_primary_refs.clamp(min=0)
            primary_vectors = torch.gather(
                state_embedded,
                1,
                primary_index.unsqueeze(-1).expand(
                    -1, -1, state_embedded.shape[-1]
                ),
            )
            primary_delta = self.action_primary_proj(primary_vectors)
            primary_delta = primary_delta * present_primary.unsqueeze(
                -1
            ).to(primary_delta.dtype)

            linked = primary_delta
            secondary_slots = self.config.action_secondary_slots
            if secondary_slots > 0:
                if action_secondary_refs is None:
                    raise ValueError(
                        "entity-linked actions require secondary references"
                    )
                expected = (batch_size, action_count, secondary_slots)
                if action_secondary_refs.shape != expected:
                    raise ValueError(
                        "action_secondary_refs must be "
                        f"[batch, actions, {secondary_slots}]"
                    )
                if torch.any(action_secondary_refs < -1):
                    raise ValueError(
                        "secondary references must be -1 or non-negative"
                    )
                present_secondary = action_secondary_refs >= 0
                if torch.any(
                    present_secondary
                    & (
                        action_secondary_refs
                        >= state_lengths[:, None, None]
                    )
                ):
                    raise ValueError(
                        "secondary reference points outside the state tokens"
                    )
                secondary_index = action_secondary_refs.clamp(min=0)
                secondary_index = secondary_index.reshape(
                    batch_size, action_count * secondary_slots
                )
                secondary_vectors = torch.gather(
                    state_embedded,
                    1,
                    secondary_index.unsqueeze(-1).expand(
                        -1, -1, state_embedded.shape[-1]
                    ),
                ).reshape(
                    batch_size,
                    action_count,
                    secondary_slots,
                    state_embedded.shape[-1],
                )
                weights = present_secondary.to(
                    secondary_vectors.dtype
                )
                denominator = weights.sum(dim=2).clamp(min=1.0)
                pooled = (
                    secondary_vectors * weights.unsqueeze(-1)
                ).sum(dim=2) / denominator.unsqueeze(-1)
                any_secondary = present_secondary.any(dim=2)
                secondary_delta = self.action_secondary_proj(pooled)
                secondary_delta = (
                    secondary_delta
                    * any_secondary.unsqueeze(-1).to(
                        secondary_delta.dtype
                    )
                )
                linked = linked + secondary_delta
            embedded = embedded + linked * action_mask.unsqueeze(-1).to(
                linked.dtype
            )
        return embedded, action_mask, action_count

    def forward(
        self,
        batch: EntityBatch | None = None,
        *,
        type_ids: Tensor | None = None,
        category_ids: Tensor | None = None,
        token_features: Tensor | None = None,
        positions: Tensor | None = None,
        valid_mask: Tensor | None = None,
        global_features: Tensor | None = None,
        action_features: Tensor | None = None,
        action_mask: Tensor | None = None,
        action_primary_refs: Tensor | None = None,
        action_secondary_refs: Tensor | None = None,
    ) -> EntityTransformerOutput:
        """Run value + Q inference.

        Pass either an :class:`EntityBatch` as ``batch`` or all six state
        tensors. Action tensors are optional; ``None`` and ``[B, 0, D]`` both
        produce empty Q outputs.
        """

        if batch is not None:
            if any(
                value is not None
                for value in (
                    type_ids,
                    category_ids,
                    token_features,
                    positions,
                    valid_mask,
                    global_features,
                )
            ):
                raise ValueError(
                    "pass either an EntityBatch or explicit state tensors, not both"
                )
            tensors = entity_batch_to_tensors(batch, device=self.device)
            type_ids = tensors["type_ids"]
            category_ids = tensors["category_ids"]
            token_features = tensors["token_features"]
            positions = tensors["positions"]
            valid_mask = tensors["valid_mask"]
            global_features = tensors["global_features"]
        else:
            missing = [
                name
                for name, value in (
                    ("type_ids", type_ids),
                    ("category_ids", category_ids),
                    ("token_features", token_features),
                    ("positions", positions),
                    ("valid_mask", valid_mask),
                    ("global_features", global_features),
                )
                if value is None
            ]
            if missing:
                raise ValueError(f"missing state tensors: {missing}")

        assert type_ids is not None
        assert category_ids is not None
        assert token_features is not None
        assert positions is not None
        assert valid_mask is not None
        assert global_features is not None

        if action_features is not None and action_features.device != self.device:
            action_features = action_features.to(self.device)
        if action_mask is not None and action_mask.device != self.device:
            action_mask = action_mask.to(self.device)
        if (
            action_primary_refs is not None
            and action_primary_refs.device != self.device
        ):
            action_primary_refs = action_primary_refs.to(self.device)
        if (
            action_secondary_refs is not None
            and action_secondary_refs.device != self.device
        ):
            action_secondary_refs = action_secondary_refs.to(self.device)

        batch_size = type_ids.shape[0]
        state_embedded, state_mask, state_token_count = self._embed_state(
            type_ids=type_ids,
            category_ids=category_ids,
            token_features=token_features,
            positions=positions,
            valid_mask=valid_mask,
            global_features=global_features,
        )
        action_embedded, action_valid, action_count = self._embed_actions(
            action_features,
            action_mask,
            state_embedded=state_embedded,
            state_mask=state_mask,
            state_token_count=state_token_count,
            action_primary_refs=action_primary_refs,
            action_secondary_refs=action_secondary_refs,
            dtype=state_embedded.dtype,
        )
        if action_count > 0 and action_embedded.shape[0] != batch_size:
            raise ValueError("action_features and state tensors disagree on batch size")
        if action_count == 0:
            action_embedded = state_embedded.new_zeros(
                (batch_size, 0, self.config.d_model)
            )
            action_valid = torch.zeros(
                (batch_size, 0), dtype=torch.bool, device=state_embedded.device
            )

        # ``max_tokens`` is a state-token capacity. Legal-action lists can be
        # much larger than the state (for example a crowded shop), and the
        # transformer has no fixed sequence bottleneck; only action positions
        # need clamping. Do not reject a decision just because the legal list
        # is long.
        if state_token_count > self.config.max_tokens:
            raise ValueError(
                f"state has {state_token_count} tokens but max_tokens is "
                f"{self.config.max_tokens}"
            )

        cls = self.cls_token.expand(batch_size, 1, -1).to(state_embedded.dtype)
        cls = cls + self.token_type_embedding(
            torch.full(
                (batch_size, 1),
                CLS_TYPE_ID,
                dtype=torch.long,
                device=state_embedded.device,
            )
        )
        cls = cls + self.position_embedding(
            torch.zeros(
                (batch_size, 1), dtype=torch.long, device=state_embedded.device
            )
        )

        sequence = torch.cat([cls, state_embedded, action_embedded], dim=1)
        mask = torch.cat(
            [
                torch.ones(
                    (batch_size, 1), dtype=torch.bool, device=state_embedded.device
                ),
                state_mask,
                action_valid,
            ],
            dim=1,
        )

        encoded = self.encoder(sequence, src_key_padding_mask=~mask)
        encoded = self.final_norm(encoded)

        cls_output = encoded[:, 0]
        win_logits = self.value_win_head(cls_output).squeeze(-1)
        depth_logits = self.value_depth_head(cls_output)
        hint_win_logits = self.hint_win_head(cls_output)
        hint_clear_logits = self.hint_clear_head(cls_output)

        if action_count == 0:
            q_win_logits = win_logits.new_zeros((batch_size, 0))
            q_depth_logits = win_logits.new_zeros(
                (batch_size, 0, self.config.depth_bins)
            )
            q_return = win_logits.new_zeros((batch_size, 0))
        else:
            action_output = encoded[
                :, 1 + state_token_count : 1 + state_token_count + action_count
            ]
            action_output = self.action_norm(action_output)
            q_win_logits = self.q_win_head(action_output).squeeze(-1)
            q_depth_logits = self.q_depth_head(action_output)
            q_return = self.q_return_head(action_output).squeeze(-1)

        return EntityTransformerOutput(
            win_logits=win_logits,
            depth_logits=depth_logits,
            q_win_logits=q_win_logits,
            q_depth_logits=q_depth_logits,
            q_return=q_return,
            hint_win_logits=hint_win_logits,
            hint_clear_logits=hint_clear_logits,
        )

    def win_probability(self, win_logits: Tensor) -> Tensor:
        return torch.sigmoid(win_logits)

    def depth_probabilities(self, depth_logits: Tensor) -> Tensor:
        return torch.softmax(depth_logits, dim=-1)

    def expected_ante(self, depth_logits: Tensor) -> Tensor:
        """Differentiable expected terminal ante from depth logits."""

        probabilities = self.depth_probabilities(depth_logits)
        return (probabilities * self.ante_values.to(probabilities.dtype)).sum(dim=-1)


def pad_action_references(
    rows: Sequence[Sequence[ActionEntityRefs]],
    *,
    secondary_slots: int,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Pad per-row action references along the action and target axes."""

    if secondary_slots < 0 or secondary_slots > MAX_ACTION_TARGETS:
        raise ValueError("invalid secondary reference slot count")
    batch_size = len(rows)
    action_count = max((len(row) for row in rows), default=0)
    primary = torch.full(
        (batch_size, action_count), -1, dtype=torch.long
    )
    secondary = torch.full(
        (batch_size, action_count, secondary_slots),
        -1,
        dtype=torch.long,
    )
    for row_index, row in enumerate(rows):
        for action_index, refs in enumerate(row):
            primary[row_index, action_index] = refs.primary
            for target_index, target in enumerate(
                refs.secondary[:secondary_slots]
            ):
                secondary[row_index, action_index, target_index] = target
    if device is not None:
        primary = primary.to(device)
        secondary = secondary.to(device)
    return primary, secondary


# --- checkpointing ----------------------------------------------------------


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_checkpoint(
    path: str | Path,
    *,
    model: EntityTransformer,
    vocab: EntityVocab,
    config: EntityTransformerConfig | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Save model, config, and vocab together."""

    config = config or model.config
    if tuple(config.category_sizes) != tuple(vocab.category_sizes):
        raise ValueError("model config and vocab category sizes disagree")
    payload: dict[str, Any] = {
        "model_state": model.state_dict(),
        "model_config": config.to_dict(),
        "vocab": vocab.to_dict(),
        "entity_schema_version": ENTITY_SCHEMA_VERSION,
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "action_feature_version": ACTION_FEATURE_VERSION,
        "action_feature_dim": ACTION_FEATURE_DIM,
        "action_reference_schema_version": ACTION_REFERENCE_SCHEMA_VERSION,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if epoch is not None:
        payload["epoch"] = int(epoch)
    if extra is not None:
        payload["extra"] = dict(extra)
    _atomic_torch_save(payload, Path(path))


def load_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    action_link_mode: str | None = None,
    token_schema_version: int | None = None,
) -> dict[str, Any]:
    """Load a checkpoint and rebuild its model/config/vocab.

    ``action_link_mode="entity_v1"`` explicitly migrates an unlinked checkpoint
    to the linked architecture, zero-initializing only the new link projections.
    ``token_schema_version=2`` upgrades a legacy token layout to the larger
    capacity caps and per-key consumable compression.
    """

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint is not a mapping")
    feature_version = int(checkpoint.get("feature_version", -1))
    if feature_version != FEATURE_VERSION:
        raise ValueError(
            f"checkpoint feature version {feature_version} does not match "
            f"{FEATURE_VERSION}"
        )
    if int(checkpoint.get("feature_dim", -1)) != FEATURE_DIM:
        raise ValueError("checkpoint feature dimension does not match the encoder")
    if int(checkpoint.get("entity_schema_version", -1)) != ENTITY_SCHEMA_VERSION:
        raise ValueError(
            "checkpoint entity schema version does not match this tokenizer"
        )
    if (
        int(checkpoint.get("action_feature_version", -1))
        != ACTION_FEATURE_VERSION
    ):
        raise ValueError(
            "checkpoint action feature version does not match this encoder"
        )
    if int(checkpoint.get("action_feature_dim", -1)) != ACTION_FEATURE_DIM:
        raise ValueError(
            "checkpoint action feature dimension does not match this encoder"
        )

    config_data = checkpoint.get("model_config")
    vocab_data = checkpoint.get("vocab")
    if not isinstance(config_data, Mapping) or not isinstance(vocab_data, Mapping):
        raise ValueError("checkpoint is missing model_config or vocab")
    config_data = dict(config_data)
    checkpoint_mode = str(
        config_data.get("action_link_mode", "none")
    )
    migrating_links = False
    if action_link_mode is not None:
        if action_link_mode not in ("none", "entity_v1"):
            raise ValueError(
                f"unknown requested action_link_mode {action_link_mode!r}"
            )
        if action_link_mode != checkpoint_mode:
            if (
                checkpoint_mode != "none"
                or action_link_mode != "entity_v1"
            ):
                raise ValueError(
                    "only unlinked -> entity_v1 checkpoint migration is "
                    "supported"
                )
            migrating_links = True
            config_data["action_link_mode"] = "entity_v1"
            config_data["action_secondary_slots"] = MAX_ACTION_TARGETS
    config = EntityTransformerConfig.from_dict(config_data)
    if config.action_link_mode == "entity_v1":
        reference_version = int(
            checkpoint.get("action_reference_schema_version", -1)
        )
        if (
            not migrating_links
            and reference_version != ACTION_REFERENCE_SCHEMA_VERSION
        ):
            raise ValueError(
                "checkpoint action reference schema version does not match"
            )
    vocab = EntityVocab.from_dict(vocab_data)
    if token_schema_version is not None:
        if token_schema_version not in (1, 2):
            raise ValueError(
                f"unknown requested token schema {token_schema_version!r}"
            )
        if token_schema_version != vocab.token_schema_version:
            if (
                vocab.token_schema_version == 1
                and token_schema_version == 2
            ):
                vocab = vocab.with_token_schema(2)
            else:
                raise ValueError(
                    "only legacy token schema 1 -> 2 upgrade is supported"
                )
    if tuple(config.category_sizes) != tuple(vocab.category_sizes):
        raise ValueError("checkpoint model config and vocab category sizes disagree")

    model = EntityTransformer(config)
    state = checkpoint["model_state"]
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint model_state is not a mapping")
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {
        "q_return_head.weight",
        "q_return_head.bias",
        "hint_win_head.weight",
        "hint_win_head.bias",
        "hint_clear_head.weight",
        "hint_clear_head.bias",
    }
    if migrating_links:
        allowed_missing.update(
            {
                "action_primary_proj.weight",
                "action_secondary_proj.weight",
            }
        )
    unexpected = [key for key in unexpected]
    missing = [key for key in missing if key not in allowed_missing]
    if unexpected or missing:
        raise ValueError(
            "checkpoint model_state does not match the model: "
            f"missing={missing} unexpected={unexpected}"
        )
    model.to(device)
    model.eval()

    result = dict(checkpoint)
    result["model"] = model
    result["config"] = config
    result["vocab"] = vocab
    return result


__all__ = [
    "EntityTensorBatch",
    "EntityTransformer",
    "EntityTransformerConfig",
    "EntityTransformerOutput",
    "entity_batch_to_tensors",
    "load_checkpoint",
    "pad_action_references",
    "save_checkpoint",
]
