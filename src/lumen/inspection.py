"""The inspection core: a verified model bundle and the inspection of one image.

Everything here runs on numpy and onnxruntime. ``ModelBundle.load`` refuses
a bundle whose files do not match the SHA-256 values pinned in its manifest,
so a tampered or half-written model never serves. ``Inspector.inspect``
routes the image to a surface when none is given, runs the chosen detector,
applies the calibration fitted on nominal images, and turns the calibrated
map into a verdict and a list of defect regions (connected components of the
pixel-thresholded map, largest peak first).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from lumen.data.types import ByteImage, FloatArray
from lumen.models.calibration import Calibration, load_calibrations
from lumen.models.classical import ClassicalDetector
from lumen.models.router import SurfaceRouter
from lumen.models.runtime import OnnxDetector

MIN_REGION_PIXELS = 16
BUNDLE_FORMAT = 2  # 2: router on mean chromaticity; format 1 routed on texture statistics
EIGHT_CONNECTED = np.ones((3, 3), dtype=int)


class BundleError(RuntimeError):
    """The model bundle is missing, incomplete or fails verification."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class ModelBundle:
    root: Path
    manifest: dict[str, Any]
    classical: ClassicalDetector
    calibrations: dict[str, Calibration]
    router: SurfaceRouter
    sessions: dict[str, OnnxDetector] = field(default_factory=dict)

    @classmethod
    def load(cls, root: Path, threads: int = 1, verify: bool = True) -> ModelBundle:
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise BundleError(f"no model bundle at {root}; run `lumen train` or `make bench`")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("format") != BUNDLE_FORMAT:
            raise BundleError(
                f"bundle format {manifest.get('format')} at {root}, this version reads {BUNDLE_FORMAT}; run `lumen train`"
            )
        if verify:
            for name, expected in manifest["sha256"].items():
                path = root / name
                if not path.exists() or _sha256(path) != expected:
                    raise BundleError(f"{name} is missing or does not match its pinned SHA-256")
        files = manifest["files"]
        sessions = {key: OnnxDetector(root / name, threads) for key, name in files.items() if name.endswith(".onnx")}
        return cls(
            root,
            manifest,
            ClassicalDetector.load(root / files["classical"]),
            load_calibrations(root / files["calibration"]),
            SurfaceRouter.load(root / files["router"]),
            sessions,
        )

    @property
    def surfaces(self) -> tuple[str, ...]:
        return tuple(self.manifest["surfaces"])

    @property
    def detectors(self) -> tuple[str, ...]:
        return tuple(self.manifest["detectors"])

    def raw_map(self, detector: str, image: ByteImage, surface: str) -> FloatArray:
        """Uncalibrated anomaly map of one image."""
        if detector == "classical":
            return self.classical.anomaly_map(image, surface)
        key = f"patchcore/{surface}" if detector == "patchcore" else detector
        if key not in self.sessions:
            raise BundleError(f"bundle has no {detector!r} model for {surface!r}")
        return self.sessions[key](image[None])[1][0]


@dataclass(frozen=True)
class Region:
    y0: int
    x0: int
    y1: int
    x1: int
    area: int
    peak: float


@dataclass
class Inspection:
    surface: str
    surface_source: str
    surface_known: bool
    route_distance: float | None
    detector: str
    score: float
    threshold: float
    pixel_threshold: float
    verdict: str
    regions: list[Region]
    anomaly_map: FloatArray
    latency_ms: float


def find_regions(z_map: FloatArray, pixel_threshold: float) -> list[Region]:
    """Connected components above the pixel threshold, at least 16 px, highest peak first."""
    labels, _ = ndimage.label(z_map > pixel_threshold, structure=EIGHT_CONNECTED)
    regions = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        inside = labels[box] == index
        area = int(inside.sum())
        if area >= MIN_REGION_PIXELS:
            peak = float(z_map[box][inside].max())
            regions.append(Region(box[0].start, box[1].start, box[0].stop, box[1].stop, area, peak))
    return sorted(regions, key=lambda r: -r.peak)


class Inspector:
    """Stateless inspection on top of a loaded bundle."""

    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle

    def inspect(self, image: ByteImage, surface: str | None = None, detector: str = "patchcore") -> Inspection:
        if detector not in self.bundle.detectors:
            raise ValueError(f"unknown detector {detector!r}")
        start = time.perf_counter()
        source, known, distance = "given", True, None
        if surface is None:
            decision = self.bundle.router.route(image)
            surface, source, known, distance = decision.surface, "router", decision.known, decision.distance
        elif surface not in self.bundle.surfaces:
            raise ValueError(f"unknown surface {surface!r}")
        calibration = self.bundle.calibrations[f"{detector}/{surface}"]
        z_map = calibration.border.apply(self.bundle.raw_map(detector, image, surface))
        score = float(z_map.max())
        return Inspection(
            surface=surface,
            surface_source=source,
            surface_known=known,
            route_distance=distance,
            detector=detector,
            score=score,
            threshold=calibration.image_threshold,
            pixel_threshold=calibration.pixel_threshold,
            verdict="defect" if score > calibration.image_threshold else "good",
            regions=find_regions(z_map, calibration.pixel_threshold),
            anomaly_map=z_map,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )
