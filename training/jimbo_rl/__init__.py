"""Jimbo entity-transformer value/Q training and serving pipeline.

``schema``, ``dataset``, ``policy``, ``entities``, and ``features`` use only the
standard library. ``corpus`` and ``prepare_corpus`` require NumPy.
``metrics``, ``entity_transformer``, ``train_entity``, ``closed_loop``,
``live_loop``, ``online_rl``, and ``value_rl`` require PyTorch.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
