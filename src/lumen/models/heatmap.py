"""Turning coarse patch scores into full-resolution anomaly maps.

Every detector scores a grid of patches. Bilinear upsampling with the
patch centres placed at their true pixel positions keeps the map aligned with
the image, and a Gaussian with sigma 4 px suppresses the blocky structure of
the grid, as in PatchCore. Image scores are the maximum of the smoothed map,
so the image decision and the heatmap always agree.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from lumen.data.types import FloatArray

SMOOTHING_SIGMA = 4.0


def upsample_grid(grid: FloatArray, size: int, first_centre: float, stride: float) -> FloatArray:
    """Bilinear map from a (gh, gw) grid with centres at ``first_centre + k * stride`` to (size, size)."""
    gh, gw = grid.shape
    pixel = np.arange(size, dtype=np.float32) + 0.5
    rows = np.clip((pixel - first_centre) / stride, 0.0, gh - 1)
    cols = np.clip((pixel - first_centre) / stride, 0.0, gw - 1)
    yy, xx = np.meshgrid(rows, cols, indexing="ij")
    return ndimage.map_coordinates(grid.astype(np.float32), [yy, xx], order=1, mode="nearest").astype(np.float32)


def smooth(anomaly_map: FloatArray, sigma: float = SMOOTHING_SIGMA) -> FloatArray:
    """Gaussian smoothing with mirror boundaries (the same rule as the ONNX graph's reflect pad)."""
    return ndimage.gaussian_filter(anomaly_map, sigma=sigma, mode="mirror", truncate=4.0).astype(np.float32)
