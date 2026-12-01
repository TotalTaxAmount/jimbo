"""Shared-encoder value network with value heads and a pointer policy scorer.

``V_win`` is a single logit trained with binary cross-entropy. ``V_depth`` is a
38-way distribution over terminal antes 1..38 trained with cross-entropy.
Expected ante is derived differentiably as ``sum(p(ante) * ante)``, so it can be
reported and used for metrics without a separate regression head.

The pointer policy head scores every evaluated action from the shared trunk
embedding and that action's feature vector, so scores for different legal
actions are produced by one conditional scorer instead of a fixed action logit
table. ``forward`` stays value-only; ``forward_with_policy`` adds the action
logits. A separate Q head scores the same combined action representation with
a per-action win logit and a 38-bin terminal-ante distribution for
Q-lookahead inference (``score_q``).

Importing this module requires PyTorch. The rest of the package (``schema``,
``dataset``, ``features``, ``policy``) is standard-library only.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .features import FEATURE_DIM
from .policy import ACTION_FEATURE_DIM
from .schema import (
    DEPTH_BINS,
    DEPTH_INDEX_OFFSET,
    DEPTH_MAX_ANTE,
    DEPTH_MIN_ANTE,
)


@dataclass(frozen=True)
class ValueNetConfig:
    input_dim: int = FEATURE_DIM
    hidden_sizes: tuple[int, ...] = (256, 256)
    dropout: float = 0.1
    depth_min: int = DEPTH_MIN_ANTE
    depth_max: int = DEPTH_MAX_ANTE
    action_feature_dim: int = ACTION_FEATURE_DIM
    action_hidden_sizes: tuple[int, ...] = (64, 64)
    policy_hidden_sizes: tuple[int, ...] = (128,)
    q_hidden_sizes: tuple[int, ...] = (128,)

    def __post_init__(self) -> None:
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if not self.hidden_sizes or any(size <= 0 for size in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive sizes")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.depth_max < self.depth_min:
            raise ValueError("depth_max must be >= depth_min")
        if (self.depth_min, self.depth_max) != (DEPTH_MIN_ANTE, DEPTH_MAX_ANTE):
            raise ValueError(
                f"depth range must be {DEPTH_MIN_ANTE}..{DEPTH_MAX_ANTE}, "
                f"got {self.depth_min}..{self.depth_max}"
            )
        if self.action_feature_dim <= 0:
            raise ValueError("action_feature_dim must be positive")
        if not self.action_hidden_sizes or any(
            size <= 0 for size in self.action_hidden_sizes
        ):
            raise ValueError("action_hidden_sizes must contain positive sizes")
        if not self.policy_hidden_sizes or any(
            size <= 0 for size in self.policy_hidden_sizes
        ):
            raise ValueError("policy_hidden_sizes must contain positive sizes")
        if not self.q_hidden_sizes or any(size <= 0 for size in self.q_hidden_sizes):
            raise ValueError("q_hidden_sizes must contain positive sizes")

    @property
    def depth_bins(self) -> int:
        return self.depth_max - self.depth_min + 1

    @property
    def ante_values(self) -> tuple[int, ...]:
        return tuple(range(self.depth_min, self.depth_max + 1))

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_sizes": list(self.hidden_sizes),
            "dropout": self.dropout,
            "depth_min": self.depth_min,
            "depth_max": self.depth_max,
            "action_feature_dim": self.action_feature_dim,
            "action_hidden_sizes": list(self.action_hidden_sizes),
            "policy_hidden_sizes": list(self.policy_hidden_sizes),
            "q_hidden_sizes": list(self.q_hidden_sizes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ValueNetConfig":
        known = {field.name for field in fields(cls)}
        values = {key: value for key, value in data.items() if key in known}
        for key in (
            "hidden_sizes",
            "action_hidden_sizes",
            "policy_hidden_sizes",
            "q_hidden_sizes",
        ):
            if key in values and values[key] is not None:
                values[key] = tuple(int(size) for size in values[key])
        # Missing action/policy/Q fields fall back to the dataclass defaults
        # so checkpoints written before those heads still load.
        return cls(**values)


class ValueNet(nn.Module):
    """Shared MLP trunk with win, depth, pointer-policy, and Q heads."""

    def __init__(
        self,
        config: ValueNetConfig | None = None,
        *,
        input_dim: int | None = None,
        hidden_sizes: tuple[int, ...] | None = None,
        dropout: float | None = None,
        depth_min: int | None = None,
        depth_max: int | None = None,
        action_feature_dim: int | None = None,
        action_hidden_sizes: tuple[int, ...] | None = None,
        policy_hidden_sizes: tuple[int, ...] | None = None,
        q_hidden_sizes: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            overrides: dict[str, Any] = {}
            if input_dim is not None:
                overrides["input_dim"] = input_dim
            if hidden_sizes is not None:
                overrides["hidden_sizes"] = tuple(hidden_sizes)
            if dropout is not None:
                overrides["dropout"] = dropout
            if depth_min is not None:
                overrides["depth_min"] = depth_min
            if depth_max is not None:
                overrides["depth_max"] = depth_max
            if action_feature_dim is not None:
                overrides["action_feature_dim"] = action_feature_dim
            if action_hidden_sizes is not None:
                overrides["action_hidden_sizes"] = tuple(action_hidden_sizes)
            if policy_hidden_sizes is not None:
                overrides["policy_hidden_sizes"] = tuple(policy_hidden_sizes)
            if q_hidden_sizes is not None:
                overrides["q_hidden_sizes"] = tuple(q_hidden_sizes)
            config = ValueNetConfig(**overrides)
        self.config = config

        layers: list[nn.Module] = []
        previous = config.input_dim
        for width in config.hidden_sizes:
            layers.extend(
                [
                    nn.Linear(previous, width),
                    nn.LayerNorm(width),
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                ]
            )
            previous = width
        self.encoder = nn.Sequential(*layers)
        self.win_head = nn.Linear(previous, 1)
        self.depth_head = nn.Linear(previous, config.depth_bins)

        action_layers: list[nn.Module] = []
        action_dim = config.action_feature_dim
        for width in config.action_hidden_sizes:
            action_layers.extend([nn.Linear(action_dim, width), nn.ReLU()])
            action_dim = width
        self.action_encoder = nn.Sequential(*action_layers)

        policy_layers: list[nn.Module] = []
        policy_dim = previous + action_dim
        for width in config.policy_hidden_sizes:
            policy_layers.extend([nn.Linear(policy_dim, width), nn.ReLU()])
            policy_dim = width
        policy_layers.append(nn.Linear(policy_dim, 1))
        self.policy_head = nn.Sequential(*policy_layers)

        q_layers: list[nn.Module] = []
        q_dim = previous + action_dim
        for width in config.q_hidden_sizes:
            q_layers.extend([nn.Linear(q_dim, width), nn.ReLU()])
            q_dim = width
        self.q_encoder = nn.Sequential(*q_layers)
        self.q_win_head = nn.Linear(q_dim, 1)
        self.q_depth_head = nn.Linear(q_dim, config.depth_bins)

        self.register_buffer(
            "ante_values",
            torch.arange(
                config.depth_min,
                config.depth_max + 1,
                dtype=torch.float32,
            ),
            persistent=False,
        )

    @property
    def depth_min(self) -> int:
        return self.config.depth_min

    @property
    def depth_max(self) -> int:
        return self.config.depth_max

    @property
    def depth_bins(self) -> int:
        return self.config.depth_bins

    def encode(self, features: Tensor) -> Tensor:
        """Return the shared observation-trunk embedding."""

        return self.encoder(features)

    def value_heads(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(win_logit, depth_logits)`` from a trunk embedding."""

        return self.win_head(hidden).squeeze(-1), self.depth_head(hidden)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(win_logit, depth_logits)``. Value-only, as before."""

        return self.value_heads(self.encode(features))

    def encode_actions(self, hidden: Tensor, action_features: Tensor) -> Tensor:
        """Return the combined ``[state_hidden, action_embedding]`` tensor.

        Input action features are ``[B, A, action_feature_dim]``; the output is
        ``[B, A, state_hidden_dim + action_hidden_dim]`` and is shared by the
        pointer policy and Q heads. An empty action axis returns ``[B, 0, C]``.
        """

        if action_features.dim() != 3:
            raise ValueError("action_features must be [batch, actions, features]")
        if action_features.shape[-1] != self.config.action_feature_dim:
            raise ValueError(
                f"action feature dim {action_features.shape[-1]} != "
                f"{self.config.action_feature_dim}"
            )
        batch = action_features.shape[0]
        if hidden.shape[0] != batch:
            raise ValueError("hidden and action_features disagree on batch size")

        action_count = action_features.shape[1]
        action_embedding = self.action_encoder(action_features)
        expanded = hidden.unsqueeze(1).expand(-1, action_count, -1)
        return torch.cat([expanded, action_embedding], dim=-1)

    def score_actions(
        self,
        hidden: Tensor,
        action_features: Tensor,
        action_mask: Tensor | None = None,
    ) -> Tensor:
        """Score every action in ``[B, A, action_feature_dim]``.

        Returns ``[B, A]``. Masking is left to the caller: padding rows are
        still scored here, and ``action_mask`` is accepted only so callers can
        pass it through. An empty action axis (``A == 0``) returns ``[B, 0]``.
        """

        del action_mask  # Callers mask the returned logits.
        combined = self.encode_actions(hidden, action_features)
        return self.policy_head(combined).squeeze(-1)

    def score_q(
        self,
        hidden: Tensor,
        action_features: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return per-action Q logits from the shared action representation.

        ``q_win_logits`` is ``[B, A]`` and ``q_depth_logits`` is
        ``[B, A, depth_bins]``. An empty action axis returns ``[B, 0]`` and
        ``[B, 0, depth_bins]``. Masking and padding are left to the caller.
        """

        if action_features.dim() != 3:
            raise ValueError("action_features must be [batch, actions, features]")
        if action_features.shape[-1] != self.config.action_feature_dim:
            raise ValueError(
                f"action feature dim {action_features.shape[-1]} != "
                f"{self.config.action_feature_dim}"
            )
        batch = action_features.shape[0]
        if hidden.shape[0] != batch:
            raise ValueError("hidden and action_features disagree on batch size")
        if action_features.shape[1] == 0:
            return (
                hidden.new_zeros((batch, 0)),
                hidden.new_zeros((batch, 0, self.depth_bins)),
            )

        combined = self.encode_actions(hidden, action_features)
        q_hidden = self.q_encoder(combined)
        return (
            self.q_win_head(q_hidden).squeeze(-1),
            self.q_depth_head(q_hidden),
        )

    def forward_with_policy(
        self,
        features: Tensor,
        action_features: Tensor,
        action_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(win_logit, depth_logits, action_logits)``."""

        hidden = self.encode(features)
        win_logits, depth_logits = self.value_heads(hidden)
        action_logits = self.score_actions(hidden, action_features, action_mask)
        return win_logits, depth_logits, action_logits

    def win_probability(self, win_logits: Tensor) -> Tensor:
        return torch.sigmoid(win_logits)

    def depth_probabilities(self, depth_logits: Tensor) -> Tensor:
        return F.softmax(depth_logits, dim=-1)

    def expected_ante(self, depth_logits: Tensor) -> Tensor:
        """Differentiable expected terminal ante from depth logits."""

        probabilities = self.depth_probabilities(depth_logits)
        return (probabilities * self.ante_values.to(probabilities.dtype)).sum(dim=-1)

    @torch.no_grad()
    def predict(
        self,
        features: Tensor,
        action_features: Tensor | None = None,
        action_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Convenience inference bundle (still returns tensors).

        Passing ``action_features`` also adds masked-ready ``action_logits``.
        The default path is value-only and unchanged.
        """

        if action_features is None:
            win_logits, depth_logits = self(features)
            action_logits = None
        else:
            win_logits, depth_logits, action_logits = self.forward_with_policy(
                features, action_features, action_mask
            )
        bundle = {
            "win_logit": win_logits,
            "win_probability": self.win_probability(win_logits),
            "depth_logits": depth_logits,
            "depth_probabilities": self.depth_probabilities(depth_logits),
            "expected_ante": self.expected_ante(depth_logits),
        }
        if action_logits is not None:
            bundle["action_logits"] = action_logits
        return bundle

    def config_dict(self) -> dict[str, Any]:
        return self.config.to_dict()

    @classmethod
    def from_config(cls, config: ValueNetConfig) -> "ValueNet":
        return cls(config=config)

    @classmethod
    def from_config_dict(cls, data: Mapping[str, Any]) -> "ValueNet":
        return cls(config=ValueNetConfig.from_dict(data))


def ante_to_index(ante: int) -> int:
    """Map an ante to its ``V_depth`` class index (``ante - 1``)."""

    index = int(ante) - DEPTH_INDEX_OFFSET
    if not 0 <= index < DEPTH_BINS:
        raise ValueError(
            f"ante {ante} is outside [{DEPTH_MIN_ANTE}, {DEPTH_MAX_ANTE}]"
        )
    return index


def index_to_ante(index: int) -> int:
    """Map a ``V_depth`` class index back to an ante (``index + 1``)."""

    if not 0 <= index < DEPTH_BINS:
        raise ValueError(f"depth index {index} is outside [0, {DEPTH_BINS})")
    return DEPTH_INDEX_OFFSET + index


__all__ = [
    "ValueNet",
    "ValueNetConfig",
    "ante_to_index",
    "index_to_ante",
]
