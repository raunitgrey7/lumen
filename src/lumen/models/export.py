"""Export of complete scoring graphs to ONNX.

The exported graph is the whole detector up to calibration: an RGB image in
[0, 1] goes in, the full-resolution anomaly map and the image score come out
(backbone, nearest-neighbour search against the memory bank, upsampling and
smoothing are all inside). Calibration is a per-pixel affine map shared by
every detector, including the numpy-only classical one, so it stays in one
numpy implementation (``lumen.models.calibration``). Serving needs
onnxruntime and numpy only. The TorchScript-based exporter is used
(``dynamo=False``); opset 17 covers reflect padding, average pooling without
padded counts and bilinear resizing.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import torch
from torch import nn

OPSET = 17


def export_onnx(module: nn.Module, path: Path, image_size: int) -> Path:
    """Write ``module`` (image -> map, score) to ``path`` with a dynamic batch axis."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, image_size, image_size)
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Constant folding")
        torch.onnx.export(
            module.eval(),
            (dummy,),
            str(path),
            input_names=["image"],
            output_names=["anomaly_map", "score"],
            dynamic_axes={"image": {0: "batch"}, "anomaly_map": {0: "batch"}, "score": {0: "batch"}},
            opset_version=OPSET,
            dynamo=False,
        )
    return path
