"""Jimbo supervised value-model pipeline (Batch 3.1).

This package is intentionally import-safe without PyTorch or NumPy installed:
``schema``, ``dataset``, and ``features`` use only the standard library.
``model``, ``train``, ``evaluate``, ``closed_loop``, and ``export_onnx`` require
PyTorch.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
