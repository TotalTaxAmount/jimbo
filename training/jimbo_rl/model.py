"""Shared-encoder value network with win and terminal-depth heads.

``V_win`` is a single logit trained with binary cross-entropy. ``V_depth`` is a
38-way distribution over terminal antes 1..38 trained with cross-entropy.
Expected ante is derived differentiably as ``sum(p(ante) * ante)``, so it can be
reported and used for metrics without a separate regression head.

Importing this module requires PyTorch. The rest of the package (``schema``,
``dataset``, ``features``) is standard-library only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .features import FEATURE_DIM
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
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ValueNetConfig":
        values = dict(data)
        if "hidden_sizes" in values:
            values["hidden_sizes"] = tuple(int(size) for size in values["hidden_sizes"])
        return cls(**values)


class ValueNet(nn.Module):
    """Shared MLP encoder with a win head and a terminal-depth head."""

    def __init__(
        self,
        config: ValueNetConfig | None = None,
        *,
        input_dim: int | None = None,
        hidden_sizes: tuple[int, ...] | None = None,
        dropout: float | None = None,
        depth_min: int | None = None,
        depth_max: int | None = None,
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

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(win_logit, depth_logits)``."""

        encoded = self.encoder(features)
        return self.win_head(encoded).squeeze(-1), self.depth_head(encoded)

    def win_probability(self, win_logits: Tensor) -> Tensor:
        return torch.sigmoid(win_logits)

    def depth_probabilities(self, depth_logits: Tensor) -> Tensor:
        return F.softmax(depth_logits, dim=-1)

    def expected_ante(self, depth_logits: Tensor) -> Tensor:
        """Differentiable expected terminal ante from depth logits."""

        probabilities = self.depth_probabilities(depth_logits)
        return (probabilities * self.ante_values.to(probabilities.dtype)).sum(dim=-1)

    @torch.no_grad()
    def predict(self, features: Tensor) -> dict[str, Tensor]:
        """Convenience inference bundle (still returns tensors)."""

        win_logits, depth_logits = self(features)
        return {
            "win_logit": win_logits,
            "win_probability": self.win_probability(win_logits),
            "depth_logits": depth_logits,
            "depth_probabilities": self.depth_probabilities(depth_logits),
            "expected_ante": self.expected_ante(depth_logits),
        }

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
