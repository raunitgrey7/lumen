"""PatchCore-style anomaly detection on ResNet18 patch embeddings.

Following Roth et al. (2022): features from ``layer2`` and ``layer3`` are
averaged over a 3 x 3 neighbourhood, so each embedding describes a local
patch rather than one receptive-field centre; ``layer3`` is upsampled to the
``layer2`` grid and the two are concatenated into 384-dimensional embeddings
on a 32 x 32 grid (stride 8). The memory bank holds embeddings of nominal
training images only, reduced by greedy k-centre coreset selection, which
keeps the bank's coverage of the nominal distribution while cutting its size
and the cost of the nearest-neighbour search. A test patch's score is the
Euclidean distance to its nearest neighbour in the bank.

Scoring is one ``torch.nn.Module`` (embedding, nearest-neighbour search as a
matrix product over bank chunks, map head) so the exported ONNX graph
computes exactly what the benchmark measured.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from lumen.data.types import ByteImage
from lumen.models.backbone import ResNetFeatures
from lumen.models.torch_maps import MapHead, to_tensor

BANK_CHUNK = 2048
CONTEXT = 32
LAYER_STRIDES = {"layer1": 4, "layer2": 8, "layer3": 16}
DEFAULT_LAYERS = ("layer1", "layer2")


class PatchEmbedder(nn.Module):
    """Locally aggregated backbone features on the grid of the finest chosen layer.

    ``layers`` picks from ``layer1`` (64 channels, stride 4), ``layer2`` (128,
    stride 8) and ``layer3`` (256, stride 16); coarser maps are upsampled to
    the finest grid and concatenated. The image is reflect-padded by
    ``CONTEXT`` pixels before the backbone and the grid is cropped back
    afterwards: without this, patches near the border see the backbone's
    zero padding, look unlike anything in the bank and dominate the image
    scores (measured: every nominal maximum fell within 24 px of the border).
    """

    def __init__(self, backbone: ResNetFeatures, layers: tuple[str, ...] = DEFAULT_LAYERS) -> None:
        super().__init__()
        unknown = set(layers) - set(LAYER_STRIDES)
        if not layers or unknown:
            raise ValueError(f"layers must be a non-empty subset of {sorted(LAYER_STRIDES)}")
        self.backbone = backbone
        self.layers = tuple(name for name in LAYER_STRIDES if name in layers)
        self.stride = LAYER_STRIDES[self.layers[0]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = dict(zip(LAYER_STRIDES, self.backbone(F.pad(x, (CONTEXT,) * 4, mode="reflect")), strict=True))
        chosen = [F.avg_pool2d(maps[name], 3, stride=1, padding=1, count_include_pad=False) for name in self.layers]
        grid = chosen[0].shape[-2:]
        chosen = [chosen[0]] + [F.interpolate(f, size=grid, mode="bilinear", align_corners=False) for f in chosen[1:]]
        crop = CONTEXT // self.stride
        return torch.cat(chosen, dim=1)[:, :, crop:-crop, crop:-crop]


class PatchCoreScorer(nn.Module):
    """Image in [0, 1] to (anomaly map (b, 1, H, W), image score (b,))."""

    def __init__(self, embedder: PatchEmbedder, bank: torch.Tensor, image_size: int) -> None:
        super().__init__()
        self.embedder = embedder
        self.register_buffer("bank", bank.float().contiguous())
        self.register_buffer("bank_sq", (bank.float() ** 2).sum(dim=1))
        self.head = MapHead(image_size)

    def nearest_distance(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Distance of every patch embedding to its nearest bank entry, shape (b, 1, h, w)."""
        b, d, h, w = embeddings.shape
        queries = embeddings.permute(0, 2, 3, 1).reshape(b, h * w, d)
        q_sq = (queries**2).sum(dim=-1, keepdim=True)
        mins = [
            (q_sq - 2.0 * queries @ self.bank[s : s + BANK_CHUNK].T + self.bank_sq[s : s + BANK_CHUNK]).amin(dim=-1)
            for s in range(0, self.bank.shape[0], BANK_CHUNK)
        ]
        best = torch.stack(mins, dim=0).amin(dim=0)
        return best.clamp_min(0.0).sqrt().reshape(b, 1, h, w)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head(self.nearest_distance(self.embedder(x)))


def greedy_coreset(
    features: np.ndarray, n_select: int, seed: int = 0, projection_dim: int = 64, max_candidates: int = 40960
) -> np.ndarray:
    """Indices of an approximate k-centre coreset of ``features`` (n, d).

    Candidates are first subsampled uniformly to ``max_candidates`` and
    projected to ``projection_dim`` random dimensions (Johnson-Lindenstrauss),
    as in the PatchCore paper; each greedy step then adds the candidate
    farthest from the current selection.
    """
    rng = np.random.default_rng(seed)
    n = features.shape[0]
    pool = rng.choice(n, size=min(n, max_candidates), replace=False) if n > max_candidates else np.arange(n)
    if n_select >= pool.size:
        return np.sort(pool)
    proj = rng.standard_normal((features.shape[1], projection_dim)).astype(np.float32) / np.sqrt(projection_dim)
    z = features[pool] @ proj
    z_sq = (z**2).sum(axis=1)
    chosen = np.empty(n_select, dtype=np.int64)
    chosen[0] = int(rng.integers(pool.size))
    min_d = np.maximum(z_sq - 2.0 * z @ z[chosen[0]] + z_sq[chosen[0]], 0.0)
    for k in range(1, n_select):
        chosen[k] = int(np.argmax(min_d))
        min_d = np.minimum(min_d, np.maximum(z_sq - 2.0 * z @ z[chosen[k]] + z_sq[chosen[k]], 0.0))
    return pool[chosen]


@dataclass(frozen=True)
class PatchCoreConfig:
    bank_size: int = 8192
    projection_dim: int = 64
    max_candidates: int = 40960
    batch_size: int = 8
    seed: int = 0


@torch.inference_mode()
def embed(embedder: PatchEmbedder, images: ByteImage, batch_size: int = 8) -> np.ndarray:
    """Embeddings of a stack of images as (n * h * w, d) float32 rows."""
    rows = []
    for start in range(0, len(images), batch_size):
        emb = embedder(to_tensor(images[start : start + batch_size]))
        rows.append(emb.permute(0, 2, 3, 1).reshape(-1, emb.shape[1]).numpy())
    return np.concatenate(rows)


def fit_patchcore(embedder: PatchEmbedder, images: ByteImage, config: PatchCoreConfig) -> PatchCoreScorer:
    """Build the memory bank from nominal images and return the scoring module."""
    features = embed(embedder, images, config.batch_size)
    index = greedy_coreset(features, config.bank_size, config.seed, config.projection_dim, config.max_candidates)
    return PatchCoreScorer(embedder, torch.from_numpy(features[index]), images.shape[1]).eval()
