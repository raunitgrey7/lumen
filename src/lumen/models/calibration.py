"""Calibration of anomaly maps and decision thresholds on nominal images only.

Raw maps are not comparable across positions: patches near the border have
less real context (the backbone pads, the weave mirrors at the edge), so
their nominal scores run higher, and the image maximum then lands on the
border of a good part. On development data every nominal maximum of the raw
PatchCore map fell within 24 px of the border. ``BorderCalibration``
z-scores each pixel against nominal validation maps at the same distance to
the border (pooled over every pixel at that distance, so each of the 128
profiles rests on thousands of values). A defect at the border still stands
out against the nominal statistics of its own position.

Thresholds are also set from nominal images alone, as a line would have to:
the image threshold is the empirical quantile of nominal validation scores
at the target false positive rate, and the pixel threshold (for the
segmentation masks behind IoU) is the quantile of nominal validation pixels
at the target pixel rate. No defect is ever used to calibrate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumen.data.types import FloatArray

MIN_SIGMA = 1e-6
IMAGE_FPR = 0.01
PIXEL_FPR = 0.001


def border_distance(size: int) -> np.ndarray:
    """Distance in pixels from each pixel to the nearest image border, shape (size, size)."""
    axis = np.arange(size)
    edge = np.minimum(axis, size - 1 - axis)
    return np.minimum(edge[:, None], edge[None, :])


@dataclass(frozen=True)
class BorderCalibration:
    """Per-border-distance mean and standard deviation of nominal map values."""

    mean: np.ndarray
    sigma: np.ndarray

    @classmethod
    def fit(cls, nominal_maps: FloatArray) -> BorderCalibration:
        """``nominal_maps`` has shape (n, size, size) and comes from nominal validation images."""
        distance = border_distance(nominal_maps.shape[-1])
        flat = nominal_maps.reshape(nominal_maps.shape[0], -1)
        index = distance.ravel()
        count = np.bincount(index) * flat.shape[0]
        total = np.bincount(index, weights=flat.sum(axis=0))
        total_sq = np.bincount(index, weights=(flat.astype(np.float64) ** 2).sum(axis=0))
        mean = total / count
        sigma = np.sqrt(np.maximum(total_sq / count - mean**2, 0.0))
        return cls(mean.astype(np.float32), np.maximum(sigma, MIN_SIGMA).astype(np.float32))

    def maps(self, size: int) -> tuple[FloatArray, FloatArray]:
        """Full-size mean and sigma maps, for embedding the calibration in an exported graph."""
        distance = border_distance(size)
        return self.mean[distance], self.sigma[distance]

    def apply(self, maps: FloatArray) -> FloatArray:
        """z-scored maps, same shape as the input (n, size, size) or (size, size)."""
        mean, sigma = self.maps(maps.shape[-1])
        return ((maps - mean) / sigma).astype(np.float32)


def image_scores(maps: FloatArray) -> np.ndarray:
    """Image score as the map maximum, for a stack of maps."""
    return maps.reshape(maps.shape[0], -1).max(axis=1)


def quantile_threshold(nominal_values: np.ndarray, rate: float) -> float:
    """Value exceeded by a fraction ``rate`` of the nominal values (linear interpolation)."""
    return float(np.quantile(np.asarray(nominal_values, dtype=np.float64), 1.0 - rate))


@dataclass(frozen=True)
class Calibration:
    """Everything a deployed detector needs to turn a map into a verdict for one surface."""

    border: BorderCalibration
    image_threshold: float
    pixel_threshold: float

    @classmethod
    def fit(cls, nominal_maps: FloatArray, image_fpr: float = IMAGE_FPR, pixel_fpr: float = PIXEL_FPR) -> Calibration:
        border = BorderCalibration.fit(nominal_maps)
        z = border.apply(nominal_maps)
        return cls(border, quantile_threshold(image_scores(z), image_fpr), quantile_threshold(z.ravel(), pixel_fpr))

    def to_arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {
            f"{prefix}.mean": self.border.mean,
            f"{prefix}.sigma": self.border.sigma,
            f"{prefix}.thresholds": np.array([self.image_threshold, self.pixel_threshold], dtype=np.float64),
        }

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray] | np.lib.npyio.NpzFile, prefix: str) -> Calibration:
        thresholds = arrays[f"{prefix}.thresholds"]
        border = BorderCalibration(arrays[f"{prefix}.mean"], arrays[f"{prefix}.sigma"])
        return cls(border, float(thresholds[0]), float(thresholds[1]))


def save_calibrations(path: Path, calibrations: dict[str, Calibration]) -> None:
    arrays: dict[str, np.ndarray] = {}
    for key, calibration in calibrations.items():
        arrays |= calibration.to_arrays(key)
    np.savez(path, **arrays)


def load_calibrations(path: Path) -> dict[str, Calibration]:
    with np.load(path, allow_pickle=False) as data:
        keys = sorted({name.rsplit(".", 1)[0] for name in data.files})
        return {key: Calibration.from_arrays(data, key) for key in keys}
