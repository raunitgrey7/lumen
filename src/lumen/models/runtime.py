"""onnxruntime inference for exported detectors; no PyTorch import on this path.

Sessions run on the CPU provider with a fixed number of intra-op threads, so
latency numbers are comparable between runs and the service does not
compete with other processes for every core.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from lumen.data.types import ByteImage

ort.disable_telemetry_events()


class OnnxDetector:
    """An exported detector: uint8 images (n, h, w, 3) to scores (n,) and maps (n, h, w)."""

    def __init__(self, path: Path, threads: int = 1) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.path = path
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def __call__(self, images: ByteImage, batch_size: int = 4) -> tuple[np.ndarray, np.ndarray]:
        scores, maps = [], []
        for start in range(0, len(images), batch_size):
            batch = np.ascontiguousarray(images[start : start + batch_size].transpose(0, 3, 1, 2), dtype=np.float32)
            batch_map, batch_score = self.session.run(["anomaly_map", "score"], {"image": batch / 255.0})
            maps.append(batch_map[:, 0])
            scores.append(batch_score)
        return np.concatenate(scores), np.concatenate(maps)
