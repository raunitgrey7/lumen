"""Surface router: which product is this image, and is it any of them?

An upload without a surface label is routed by a nearest-centroid classifier
on the chromaticity of the image's mean colour, ``(R, G, B) / (R + G + B)``.
The four materials differ in colour far more than any defect changes them,
and this feature is invariant to exposure gain and, because blurring
preserves the mean, to defocus. The first version used the mean and spread
of the texture descriptors instead; it routed every unshifted test image
correctly but only 48.6 percent of images blurred with sigma 1 px, so a
slightly soft camera would have sent parts to the wrong model. Mean
chromaticity routes 100 percent under every benchmark shift on both the
development and the evaluation seed.

The router also flags images farther from every centroid than any nominal
validation image was from its own (with a 25 percent margin). That check is
deliberately weak: it rejects a red or yellow object, but a grey one looks
like brushed metal and is passed to the metal detector, which then scores
it against metal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumen.data.types import ByteImage

OOD_MARGIN = 1.25


def global_features(image: ByteImage) -> np.ndarray:
    """Chromaticity of the mean colour; the offset of one code value keeps black images defined."""
    mean = image.reshape(-1, 3).astype(np.float64).mean(axis=0) + 1.0
    return (mean / mean.sum()).astype(np.float32)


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
