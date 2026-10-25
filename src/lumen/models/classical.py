"""Classical baseline: a Gaussian density over patch texture descriptors.

Trained on nominal images only, one model per surface. The 36 patch
features of ``lumen.features.texture`` are standardised and modelled by a
single multivariate Gaussian whose covariance is shrunk towards a scaled
identity with the Ledoit-Wolf estimator (the LBP histograms sum to one, so
the sample covariance alone is singular). A patch's anomaly score is its
Mahalanobis distance. Because the textures are stationary, one Gaussian is
shared by all patch positions rather than one per position as in PaDiM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumen.data.types import ByteImage, FloatArray
from lumen.features.texture import N_FEATURES, PATCH, STRIDE, patch_features
from lumen.models.heatmap import smooth, upsample_grid


def ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrunk covariance of centred data ``x`` (n, d) and the shrinkage intensity.

    Follows Ledoit and Wolf (2004): the optimal convex combination of the
    sample covariance and ``mu * I`` under Frobenius loss.
    """
    n, d = x.shape
    x = x.astype(np.float64)
    emp = x.T @ x / n
    mu = np.trace(emp) / d
    x2 = x**2
    beta_ = float((x2.T @ x2).sum() / n - (emp**2).sum())
    delta = float(((emp - mu * np.eye(d)) ** 2).sum())
    beta = min(beta_ / n, delta)
    shrinkage = 0.0 if delta == 0.0 else beta / delta
    return (1.0 - shrinkage) * emp + shrinkage * mu * np.eye(d), float(shrinkage)


@dataclass(frozen=True)
class GaussianPatchModel:
    """Standardisation and Gaussian density of nominal patch features for one surface."""

    mean: np.ndarray
    scale: np.ndarray
    precision: np.ndarray
    shrinkage: float

    @classmethod
    def fit(cls, features: np.ndarray) -> GaussianPatchModel:
        """``features`` has shape (n_patches, d) and comes from nominal images only."""
        mean = features.mean(axis=0)
        scale = features.std(axis=0) + 1e-6
        cov, shrinkage = ledoit_wolf((features - mean) / scale)
        return cls(mean.astype(np.float32), scale.astype(np.float32), np.linalg.inv(cov).astype(np.float32), shrinkage)

    def distance(self, features: np.ndarray) -> np.ndarray:
        """Mahalanobis distance of each feature vector (..., d)."""
        z = (features - self.mean) / self.scale
        return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", z, self.precision, z), 0.0)).astype(np.float32)


class ClassicalDetector:
    """One ``GaussianPatchModel`` per surface; produces 256 x 256 anomaly maps."""

    def __init__(self, models: dict[str, GaussianPatchModel]) -> None:
        self.models = models

    @classmethod
    def fit(cls, images_by_surface: dict[str, ByteImage]) -> ClassicalDetector:
        models = {}
        for surface, images in images_by_surface.items():
            feats = np.concatenate([patch_features(img).reshape(-1, N_FEATURES) for img in images])
            models[surface] = GaussianPatchModel.fit(feats)
        return cls(models)

    def anomaly_map(self, image: ByteImage, surface: str) -> FloatArray:
        grid = self.models[surface].distance(patch_features(image))
        return smooth(upsample_grid(grid, image.shape[0], PATCH / 2, STRIDE))

    def predict(self, images: ByteImage, surface: str) -> tuple[np.ndarray, FloatArray]:
        """Image scores (max of the map) and maps for a stack of images of one surface."""
        maps = np.stack([self.anomaly_map(img, surface) for img in images])
        return maps.reshape(len(maps), -1).max(axis=1), maps

    def save(self, path: Path) -> None:
        arrays = {}
        for surface, model in self.models.items():
            arrays |= {f"{surface}.{name}": getattr(model, name) for name in ("mean", "scale", "precision")}
            arrays[f"{surface}.shrinkage"] = np.array(model.shrinkage)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> ClassicalDetector:
        with np.load(path, allow_pickle=False) as data:
            surfaces = sorted({key.split(".")[0] for key in data.files})
            return cls(
                {
                    s: GaussianPatchModel(
                        data[f"{s}.mean"], data[f"{s}.scale"], data[f"{s}.precision"], float(data[f"{s}.shrinkage"])
                    )
                    for s in surfaces
                }
            )
