"""Training every detector from the seeded splits, and the bundle the service loads.

The benchmark and ``lumen train`` call the same functions, so the models the
README reports on are the models the service serves: one classical Gaussian
and one PatchCore memory bank per surface, one supervised CNN for all
surfaces, calibrations fitted on nominal validation images and the surface
router. Work runs on two threads by default because other jobs share the
machine; the thread count is part of the config so timings are comparable.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from lumen import SURFACES
from lumen.data.dataset import DatasetConfig, Split, load_split
from lumen.data.types import IMAGE_SIZE, ByteImage, FloatArray
from lumen.inspection import BUNDLE_FORMAT
from lumen.models.backbone import RANDOM_INIT, ResNetFeatures, resolve_weights, sha256_file
from lumen.models.calibration import Calibration, save_calibrations
from lumen.models.classical import ClassicalDetector
from lumen.models.cnn import CNNScorer, TrainConfig, TrainHistory, train_cnn
from lumen.models.export import export_onnx
from lumen.models.patchcore import DEFAULT_LAYERS, PatchCoreConfig, PatchCoreScorer, PatchEmbedder, fit_patchcore
from lumen.models.router import SurfaceRouter
from lumen.models.torch_maps import run_batched

DATA_DIR = Path("data")
ARTIFACT_DIR = Path("artifacts/models")
DETECTORS = ("classical", "patchcore", "cnn")


@dataclass(frozen=True)
class PipelineConfig:
    data: DatasetConfig = field(default_factory=DatasetConfig)
    patchcore: PatchCoreConfig = field(default_factory=PatchCoreConfig)
    cnn: TrainConfig = field(default_factory=TrainConfig)
    layers: tuple[str, ...] = DEFAULT_LAYERS
    threads: int = 2
    workers: int = 2
    allow_download: bool = True
    pretrained: bool = True
    data_dir: Path = DATA_DIR
    use_cache: bool = True

    @property
    def weights_dir(self) -> Path:
        return self.data_dir / "weights"


@dataclass
class Splits:
    train: Split
    val: Split
    test: Split
    sup: Split


def load_splits(config: PipelineConfig) -> Splits:
    cache = config.data_dir / "cache" if config.use_cache else None
    return Splits(*(load_split(config.data, name, cache, config.workers) for name in ("train", "val", "test", "sup")))


def images_of(split: Split, surface: str) -> ByteImage:
    return split.images[split.where(surface)]


@dataclass
class Detectors:
    """The three fitted detectors; ``raw_maps`` gives uncalibrated maps for images of one surface."""

    classical: ClassicalDetector
    patchcore: dict[str, PatchCoreScorer]
    cnn: CNNScorer
    backbone: str
    cnn_history: TrainHistory
    timings: dict[str, float] = field(default_factory=dict)

    def raw_maps(self, name: str, images: ByteImage, surface: str) -> FloatArray:
        if name == "classical":
            return self.classical.predict(images, surface)[1]
        if name == "patchcore":
            return run_batched(self.patchcore[surface], images, 4)[1]
        if name == "cnn":
            return run_batched(self.cnn, images, 16)[1]
        raise ValueError(f"unknown detector {name!r}")


def make_embedder(
    config: PipelineConfig, layers: tuple[str, ...] | None = None, pretrained: bool = True
) -> tuple[PatchEmbedder, str]:
    """ResNet18 embedder with verified ImageNet weights, or the seeded random-init fallback."""
    state, source = resolve_weights(config.weights_dir, config.allow_download) if pretrained else (None, RANDOM_INIT)
    return PatchEmbedder(ResNetFeatures(state), layers or config.layers).eval(), source


def fit_patchcore_all(embedder: PatchEmbedder, train: Split, config: PipelineConfig) -> dict[str, PatchCoreScorer]:
    return {surface: fit_patchcore(embedder, images_of(train, surface), config.patchcore) for surface in SURFACES}


def fit_detectors(splits: Splits, config: PipelineConfig, cnn_split: Split | None = None) -> Detectors:
    """Fit every detector; ``cnn_split`` overrides the supervised split (used for the held-out defect run)."""
    torch.set_num_threads(config.threads)
    timings: dict[str, float] = {}
    start = time.perf_counter()
    classical = ClassicalDetector.fit({s: images_of(splits.train, s) for s in SURFACES})
    timings["fit_classical_s"] = time.perf_counter() - start
    start = time.perf_counter()
    embedder, source = make_embedder(config, pretrained=config.pretrained)
    patchcore = fit_patchcore_all(embedder, splits.train, config)
    timings["fit_patchcore_s"] = time.perf_counter() - start
    net, history = train_cnn(cnn_split if cnn_split is not None else splits.sup, config.cnn)
    timings["train_cnn_s"] = history.seconds
    torch.set_num_threads(config.threads)
    return Detectors(classical, patchcore, CNNScorer(net, IMAGE_SIZE).eval(), source, history, timings)


def calibrate(detectors: Detectors, val: Split, names: tuple[str, ...] = DETECTORS) -> dict[str, Calibration]:
    """Calibrations keyed ``"<detector>/<surface>"``, fitted on nominal validation maps."""
    return {
        f"{name}/{surface}": Calibration.fit(detectors.raw_maps(name, images_of(val, surface), surface))
        for name in names
        for surface in SURFACES
    }


def fit_router(splits: Splits) -> SurfaceRouter:
    return SurfaceRouter.fit(
        {s: images_of(splits.train, s) for s in SURFACES}, {s: images_of(splits.val, s) for s in SURFACES}
    )


def write_bundle(
    detectors: Detectors,
    calibrations: dict[str, Calibration],
    router: SurfaceRouter,
    out_dir: Path = ARTIFACT_DIR,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export ONNX graphs and numpy models with a manifest that pins every file's SHA-256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {f"patchcore/{s}": f"patchcore_{s}.onnx" for s in SURFACES} | {
        "cnn": "cnn.onnx",
        "classical": "classical.npz",
        "calibration": "calibration.npz",
        "router": "router.npz",
    }
    for surface, scorer in detectors.patchcore.items():
        export_onnx(scorer, out_dir / files[f"patchcore/{surface}"], IMAGE_SIZE)
    export_onnx(detectors.cnn, out_dir / files["cnn"], IMAGE_SIZE)
    detectors.classical.save(out_dir / files["classical"])
    save_calibrations(out_dir / files["calibration"], calibrations)
    router.save(out_dir / files["router"])
    manifest = {
        "format": BUNDLE_FORMAT,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "backbone": detectors.backbone,
        "image_size": IMAGE_SIZE,
        "surfaces": list(SURFACES),
        "detectors": list(DETECTORS),
        "files": files,
        "sha256": {name: sha256_file(out_dir / name) for name in sorted(set(files.values()))},
        **(extra or {}),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train_and_bundle(config: PipelineConfig, out_dir: Path = ARTIFACT_DIR) -> dict[str, Any]:
    """What ``lumen train`` runs: fit, calibrate and write the bundle without the benchmark."""
    splits = load_splits(config)
    detectors = fit_detectors(splits, config)
    return write_bundle(detectors, calibrate(detectors, splits.val), fit_router(splits), out_dir)
