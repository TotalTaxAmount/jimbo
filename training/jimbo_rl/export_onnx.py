"""Optional ONNX export scaffold for a trained ValueNet.

ONNX is not required to train or evaluate. Install the optional extra
(``pip install -e ".[onnx]"`` or ``uv sync --extra onnx``) before using this
script. The graph exposes the shared encoder's two heads:

* ``win_logit``: ``[batch]``
* ``depth_logits``: ``[batch, 32]`` over terminal antes 7..38
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch

from .features import FEATURE_DIM, FEATURE_VERSION
from .model import ValueNet, ValueNetConfig
from .train import LABEL_MAPPING, load_checkpoint


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        import onnx  # noqa: F401
    except ImportError:
        raise SystemExit(
            "onnx is not installed; install the optional 'onnx' extra before exporting"
        )

    device = torch.device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device=device)
    config = ValueNetConfig.from_dict(checkpoint["model_config"])
    if config.input_dim != FEATURE_DIM:
        raise SystemExit(
            f"checkpoint input_dim {config.input_dim} != FEATURE_DIM {FEATURE_DIM}"
        )
    model = ValueNet(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dummy = torch.zeros((args.batch_size, FEATURE_DIM), dtype=torch.float32, device=device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["features"],
        output_names=["win_logit", "depth_logits"],
        dynamic_axes={
            "features": {0: "batch"},
            "win_logit": {0: "batch"},
            "depth_logits": {0: "batch"},
        },
        opset_version=args.opset,
    )
    metadata = {
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "model_config": config.to_dict(),
        "label_mapping": LABEL_MAPPING,
    }
    args.out.with_suffix(args.out.suffix + ".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
