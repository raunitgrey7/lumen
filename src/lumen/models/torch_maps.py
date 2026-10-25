"""Torch versions of the map post-processing, shared by the exported detectors.

``MapHead`` mirrors ``lumen.models.heatmap`` (bilinear upsampling with
half-pixel centres, Gaussian smoothing with sigma 4 px and whole-sample
reflection at the borders, image score as the map maximum) so that the
PatchCore and CNN graphs exported to ONNX produce full-resolution maps and
scores with no numpy post-processing at serving time.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from lumen.data.types import ByteImage
from lumen.models.heatmap import SMOOTHING_SIGMA


def gaussian_taps(sigma: float, truncate: float = 4.0) -> torch.Tensor:
    """Normalised 1D Gaussian with the same support rule as ``scipy.ndimage.gaussian_filter``."""
    radius = int(truncate * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    taps = torch.exp(-0.5 * (x / sigma) ** 2)
    return taps / taps.sum()


class MapHead(nn.Module):
    """Upsample a (b, 1, h, w) score grid to the image size, smooth it and take the maximum."""

    def __init__(self, image_size: int, sigma: float = SMOOTHING_SIGMA) -> None:
        super().__init__()
        self.image_size = image_size
        taps = gaussian_taps(sigma)
        self.radius = (taps.numel() - 1) // 2
        self.register_buffer("taps_x", taps.view(1, 1, 1, -1))
        self.register_buffer("taps_y", taps.view(1, 1, -1, 1))

    def forward(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        size = (self.image_size, self.image_size)
        up = F.interpolate(grid, size=size, mode="bilinear", align_corners=False)
        r = self.radius
        up = F.conv2d(F.pad(up, (r, r, 0, 0), mode="reflect"), self.taps_x)
        up = F.conv2d(F.pad(up, (0, 0, r, r), mode="reflect"), self.taps_y)
        return up, up.amax(dim=(1, 2, 3))


def to_tensor(images: ByteImage) -> torch.Tensor:
    """(n, h, w, 3) uint8 to (n, 3, h, w) float32 in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float().div_(255.0)


@torch.inference_mode()
def run_batched(module: nn.Module, images: ByteImage, batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Scores (n,) and maps (n, h, w) of a map-producing module over a stack of images."""
    scores, maps = [], []
    for start in range(0, len(images), batch_size):
        batch_maps, batch_scores = module(to_tensor(images[start : start + batch_size]))
        maps.append(batch_maps[:, 0].numpy())
        scores.append(batch_scores.numpy())
    return np.concatenate(scores), np.concatenate(maps)
