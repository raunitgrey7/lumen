"""Seeded samples, dataset splits and the on-disk cache.

Every image is addressed by a tuple of integers (dataset seed, split, surface,
defect slot, index) that seeds a ``numpy.random.SeedSequence``. The sequence
spawns independent streams for the texture, the camera and the defect, so a
defective sample and its nominal twin share texture and camera exactly, and
any image can be regenerated on its own in any process.

Splits follow the usual industrial set-up: a nominal-only training split
(the unsupervised detectors never see a defect), a nominal-only validation
split used to calibrate thresholds without defect knowledge, a mixed test
split, and a separate labelled split used only by the supervised CNN.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from lumen import SURFACES
from lumen.data.camera import draw_camera, expose
from lumen.data.defects import DEFECTS_BY_SURFACE, apply_defect
from lumen.data.pcb import render_pcb
from lumen.data.textures import render_fabric, render_metal, render_wood
from lumen.data.types import IMAGE_SIZE, BoolMask, ByteImage, Sample

GENERATOR_VERSION = 1
RENDER_SURFACE = {"metal": render_metal, "fabric": render_fabric, "wood": render_wood, "pcb": render_pcb}
SPLIT_IDS = {"train": 0, "val": 1, "test": 2, "sup": 3}
DEFECT_SLOTS = {"scratch": 1, "dent": 2, "stain": 3, "crack": 4, "missing_component": 5}
GOOD = "good"


def render_sample(surface: str, defect: str | None, key: tuple[int, ...]) -> Sample:
    """Render one 256 x 256 sample; ``defect=None`` gives the nominal twin of the same key."""
    if surface not in RENDER_SURFACE:
        raise ValueError(f"unknown surface {surface!r}")
    texture_seq, camera_seq, defect_seq = np.random.SeedSequence(list(key)).spawn(3)
    render = RENDER_SURFACE[surface](np.random.default_rng(texture_seq), IMAGE_SIZE)
    camera = draw_camera(np.random.default_rng(camera_seq), IMAGE_SIZE)
    if defect is None:
        image = expose(render.radiance, camera)
        return Sample(image, np.zeros(image.shape[:2], dtype=bool), surface, None, 0.0, {"key": list(key)})
    radiance, mask, severity = apply_defect(defect, surface, render, np.random.default_rng(defect_seq))
    meta = {"key": list(key), "area": int(mask.sum())}
    return Sample(expose(radiance, camera), mask, surface, defect, severity, meta)


def sample_key(surface: str, seed: int) -> tuple[int, ...]:
    """Key of a stand-alone demo sample; four words, so it never collides with a five-word dataset key.

    The nominal part and every defective variant of one seed share the key,
    so they are twins: the same texture and camera with and without the defect.
    """
    return (seed, 9, SURFACES.index(surface), 0)


@dataclass(frozen=True)
class DatasetConfig:
    """Sizes per surface; defect counts are per applicable defect type."""

    seed: int = 2026
    n_train: int = 100
    n_val: int = 60
    n_test_good: int = 160
    n_test_defect: int = 40
    n_sup_good: int = 120
    n_sup_defect: int = 30

    def counts(self, split: str) -> tuple[int, int]:
        """(good, defective per type) for a split."""
        return {
            "train": (self.n_train, 0),
            "val": (self.n_val, 0),
            "test": (self.n_test_good, self.n_test_defect),
            "sup": (self.n_sup_good, self.n_sup_defect),
        }[split]


@dataclass
class Split:
    """Images, masks and labels of one split, in a fixed order."""

    images: ByteImage
    masks: BoolMask
    surfaces: np.ndarray
    defects: np.ndarray
    severities: np.ndarray

    def __len__(self) -> int:
        return int(self.images.shape[0])

    @property
    def labels(self) -> np.ndarray:
        return (self.defects != GOOD).astype(np.int64)

    def subset(self, index: np.ndarray) -> Split:
        return Split(
            self.images[index], self.masks[index], self.surfaces[index], self.defects[index], self.severities[index]
        )

    def where(self, surface: str | None = None, defect: str | None = None) -> np.ndarray:
        """Indices matching a surface and/or a defect type (``"good"`` for nominal)."""
        keep = np.ones(len(self), dtype=bool)
        if surface is not None:
            keep &= self.surfaces == surface
        if defect is not None:
            keep &= self.defects == defect
        return np.flatnonzero(keep)


def split_plan(config: DatasetConfig, split: str) -> list[tuple[str, str | None, tuple[int, ...]]]:
    """Ordered (surface, defect, key) triples for a split."""
    n_good, n_defect = config.counts(split)
    plan: list[tuple[str, str | None, tuple[int, ...]]] = []
    for s_id, surface in enumerate(SURFACES):
        plan += [(surface, None, (config.seed, SPLIT_IDS[split], s_id, 0, i)) for i in range(n_good)]
        for defect in DEFECTS_BY_SURFACE[surface]:
            slot = DEFECT_SLOTS[defect]
            plan += [(surface, defect, (config.seed, SPLIT_IDS[split], s_id, slot, i)) for i in range(n_defect)]
    return plan


def _render_chunk(chunk: list[tuple[str, str | None, tuple[int, ...]]]) -> list[Sample]:
    return [render_sample(surface, defect, key) for surface, defect, key in chunk]


def generate_split(config: DatasetConfig, split: str, workers: int = 2) -> Split:
    """Render a split, optionally across ``workers`` processes (order is preserved)."""
    plan = split_plan(config, split)
    if workers <= 1 or len(plan) < 32:
        samples = _render_chunk(plan)
    else:
        chunks = [plan[i : i + 16] for i in range(0, len(plan), 16)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            samples = [s for part in pool.map(_render_chunk, chunks) for s in part]
    return Split(
        images=np.stack([s.image for s in samples]),
        masks=np.stack([s.mask for s in samples]),
        surfaces=np.array([s.surface for s in samples]),
        defects=np.array([s.defect or GOOD for s in samples]),
        severities=np.array([s.severity for s in samples], dtype=np.float32),
    )


def cache_key(config: DatasetConfig, split: str) -> str:
    payload = json.dumps({"version": GENERATOR_VERSION, "split": split, **asdict(config)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(config: DatasetConfig, split: str, cache_dir: Path | None = None, workers: int = 2) -> Split:
    """Load a split from ``cache_dir`` when its checksum matches, otherwise render and cache it."""
    if cache_dir is None:
        return generate_split(config, split, workers)
    path = cache_dir / f"{split}-{cache_key(config, split)}.npz"
    manifest = path.with_suffix(".json")
    if path.exists() and manifest.exists() and json.loads(manifest.read_text()).get("sha256") == _sha256(path):
        with np.load(path, allow_pickle=False) as data:
            masks = np.unpackbits(data["masks"], axis=-1, count=IMAGE_SIZE).astype(bool)
            return Split(data["images"], masks, data["surfaces"], data["defects"], data["severities"])
    data_split = generate_split(config, split, workers)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        images=data_split.images,
        masks=np.packbits(data_split.masks, axis=-1),
        surfaces=data_split.surfaces,
        defects=data_split.defects,
        severities=data_split.severities,
    )
    manifest.write_text(json.dumps({"sha256": _sha256(path), "n": len(data_split), "config": asdict(config)}))
    return data_split
