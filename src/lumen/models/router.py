"""Surface router: which product is this image, and is it any of them?

An upload without a surface label is routed by a nearest-centroid
classifier on global texture statistics (the mean and spread of the patch
descriptors over the image), standardised with nominal training data. The
four materials differ in colour and micro-structure far more than any
defect changes them, so a centroid per surface is enough, and it costs one
classical feature pass. The router also flags images that are farther from
every centroid than any nominal validation image was from its own (with a
25 percent margin), so a photo of something else is reported as such
instead of being scored against the closest product.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumen.data.types import ByteImage
from lumen.features.texture import N_FEATURES, patch_features

OOD_MARGIN = 1.25


def global_features(image: ByteImage) -> np.ndarray:
    """Mean and standard deviation of every patch descriptor over the image (72 values)."""
    feats = patch_features(image).reshape(-1, N_FEATURES)
    return np.concatenate([feats.mean(axis=0), feats.std(axis=0)]).astype(np.float32)


@dataclass(frozen=True)
class RouteDecision:
    surface: str
    distance: float
    known: bool


@dataclass(frozen=True)
class SurfaceRouter:
    surfaces: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    centroids: np.ndarray
    radius: float

    @classmethod
    def fit(cls, train: dict[str, ByteImage], val: dict[str, ByteImage]) -> SurfaceRouter:
        """Centroids from nominal training images, the acceptance radius from nominal validation images."""
        surfaces = tuple(train)
        feats = {s: np.stack([global_features(img) for img in train[s]]) for s in surfaces}
        pooled = np.concatenate(list(feats.values()))
        mean, scale = pooled.mean(axis=0), pooled.std(axis=0) + 1e-6
        centroids = np.stack([((feats[s] - mean) / scale).mean(axis=0) for s in surfaces])
        router = cls(surfaces, mean, scale, centroids, float("inf"))
        own = [router.distances(img)[surfaces.index(s)] for s in surfaces for img in val[s]]
        return cls(surfaces, mean, scale, centroids, float(np.max(own) * OOD_MARGIN))

    def distances(self, image: ByteImage) -> np.ndarray:
        z = (global_features(image) - self.mean) / self.scale
        return np.sqrt(((self.centroids - z) ** 2).sum(axis=1))

    def route(self, image: ByteImage) -> RouteDecision:
        dist = self.distances(image)
        best = int(np.argmin(dist))
        return RouteDecision(self.surfaces[best], float(dist[best]), bool(dist[best] <= self.radius))

    def save(self, path: Path) -> None:
        np.savez(
            path,
            surfaces=np.array(self.surfaces),
            mean=self.mean,
            scale=self.scale,
            centroids=self.centroids,
            radius=np.array(self.radius),
        )

    @classmethod
    def load(cls, path: Path) -> SurfaceRouter:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                tuple(str(s) for s in data["surfaces"]),
                data["mean"],
                data["scale"],
                data["centroids"],
                float(data["radius"]),
            )
