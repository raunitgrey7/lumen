"""Metrics of one detector on one split, per surface and pooled.

Each surface has its own model and its own score scale, so threshold-free
metrics (image AUROC, AUPRO) are computed per surface and averaged, and the
fixed-FPR operating point is set per surface from that surface's nominal
test images. Per-defect recall then pools the detections of a defect type
over the surfaces it occurs on. Two thresholds are reported because they
answer different questions: the 1 percent FPR point on the test set is the
standard ranking metric, while the deployed threshold comes from nominal
validation images alone and shows what a line would actually get.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from lumen import DEFECTS, SURFACES
from lumen.data.dataset import Split
from lumen.data.types import FloatArray
from lumen.eval.metrics import aupro, auroc, bootstrap_ci, iou, recall_at_fpr, threshold_at_fpr
from lumen.models.calibration import Calibration, border_distance, image_scores

FPR_TARGET = 0.01
N_BOOT = 1000
SEVERITY_BINS = ((0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0001))
ORACLE_LEVELS = np.linspace(0.90, 0.9995, 40)
BORDER_MARGIN = 24

RawMaps = Callable[[np.ndarray, str], FloatArray]


@dataclass
class SurfaceResult:
    """Per-image outcomes of one surface plus its threshold-free metrics."""

    surface: str
    labels: np.ndarray
    defects: np.ndarray
    severities: np.ndarray
    scores: np.ndarray
    detected: np.ndarray
    deployed: np.ndarray
    ious: np.ndarray
    metrics: dict[str, Any]


def oracle_iou(z_maps: FloatArray, masks: np.ndarray) -> float:
    """Best mean IoU over one global threshold chosen on the test maps (an upper bound, not deployable)."""
    defective = masks.reshape(len(masks), -1).any(axis=1)
    maps, truth = z_maps[defective], masks[defective]
    candidates = np.quantile(maps, ORACLE_LEVELS)
    return float(max(np.mean([iou(m > t, g) for m, g in zip(maps, truth, strict=True)]) for t in candidates))


def _auroc_by_defect(scores: np.ndarray, labels: np.ndarray, defects: np.ndarray) -> dict[str, float]:
    """AUROC of nominal images against each defect type present."""
    out = {}
    for defect in DEFECTS:
        keep = (labels == 0) | (defects == defect)
        if np.any(defects == defect):
            out[defect] = auroc(scores[keep], labels[keep])
    return out


def border_max_fraction(maps: FloatArray, labels: np.ndarray, margin: int = BORDER_MARGIN) -> float:
    """Share of nominal images whose map maximum lies within ``margin`` px of the image border."""
    nominal = maps[labels == 0]
    flat = nominal.reshape(len(nominal), -1).argmax(axis=1)
    distance = border_distance(maps.shape[-1]).ravel()[flat]
    return float(np.mean(distance < margin))


def evaluate_surface(raw: FloatArray, split: Split, calibration: Calibration, seed: int) -> SurfaceResult:
    """Metrics for the images of one surface, given their raw maps and that surface's calibration."""
    z = calibration.border.apply(raw)
    labels, scores = split.labels, image_scores(z)
    threshold = threshold_at_fpr(scores[labels == 0], FPR_TARGET)
    ious = np.array(
        [iou(m > calibration.pixel_threshold, g) if g.any() else np.nan for m, g in zip(z, split.masks, strict=True)]
    )
    metrics = {
        "image_auroc": auroc(scores, labels),
        "image_auroc_ci95": bootstrap_ci(auroc, scores, labels, N_BOOT, seed),
        "image_auroc_raw": auroc(image_scores(raw), labels),
        "image_auroc_by_defect": _auroc_by_defect(scores, labels, split.defects),
        "recall_at_1pct_fpr": recall_at_fpr(scores, labels, FPR_TARGET),
        "pixel_aupro": aupro(z, split.masks),
        "pixel_aupro_raw": aupro(raw, split.masks),
        "iou_oracle": oracle_iou(z, split.masks),
        "border_max_fraction_raw": border_max_fraction(raw, labels),
        "border_max_fraction": border_max_fraction(z, labels),
    }
    return SurfaceResult(
        str(split.surfaces[0]) if len(split) else "",
        labels,
        split.defects,
        split.severities,
        scores,
        scores > threshold,
        scores > calibration.image_threshold,
        ious,
        metrics,
    )


def _rate(values: np.ndarray) -> float | None:
    return float(np.mean(values)) if values.size else None


def _mean_metric(results: list[SurfaceResult], key: str) -> float:
    return float(np.mean([r.metrics[key] for r in results]))


def _mean_by_defect(results: list[SurfaceResult]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for defect in DEFECTS:
        values = [
            r.metrics["image_auroc_by_defect"][defect] for r in results if defect in r.metrics["image_auroc_by_defect"]
        ]
        out[defect] = float(np.mean(values)) if values else None
    return out


def bootstrap_mean_auroc(results: list[SurfaceResult], seed: int, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Percentile interval of the mean per-surface AUROC, resampling every surface independently."""
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for b in range(n_boot):
        aucs = []
        for r in results:
            neg, pos = np.flatnonzero(r.labels == 0), np.flatnonzero(r.labels == 1)
            idx = np.concatenate([rng.choice(neg, neg.size), rng.choice(pos, pos.size)])
            aucs.append(auroc(r.scores[idx], r.labels[idx]))
        values[b] = np.mean(aucs)
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def pool(results: list[SurfaceResult], seed: int) -> dict[str, Any]:
    """Pooled and per-defect metrics over all surfaces."""
    cat = {
        key: np.concatenate([getattr(r, key) for r in results])
        for key in ("labels", "defects", "severities", "detected", "deployed", "ious")
    }
    pos, neg = cat["labels"] == 1, cat["labels"] == 0
    severity = {
        f"{lo:.2f}-{min(hi, 1.0):.2f}": _rate(
            cat["detected"][pos & (cat["severities"] >= lo) & (cat["severities"] < hi)]
        )
        for lo, hi in SEVERITY_BINS
    }
    return {
        "image_auroc": {
            "mean": _mean_metric(results, "image_auroc"),
            "ci95": bootstrap_mean_auroc(results, seed),
            "raw_mean": _mean_metric(results, "image_auroc_raw"),
            "per_defect": _mean_by_defect(results),
        },
        "nominal_max_at_border": {
            "raw": _mean_metric(results, "border_max_fraction_raw"),
            "calibrated": _mean_metric(results, "border_max_fraction"),
            "margin_px": BORDER_MARGIN,
        },
        "recall_at_1pct_fpr": {
            "overall": _rate(cat["detected"][pos]),
            "per_defect": {d: _rate(cat["detected"][cat["defects"] == d]) for d in DEFECTS},
            "by_severity": severity,
        },
        "pixel_aupro": {
            "mean": _mean_metric(results, "pixel_aupro"),
            "raw_mean": _mean_metric(results, "pixel_aupro_raw"),
        },
        "iou": {
            "mean": _rate(cat["ious"][pos]),
            "per_defect": {d: _rate(cat["ious"][cat["defects"] == d]) for d in DEFECTS},
            "oracle_mean": _mean_metric(results, "iou_oracle"),
        },
        "deployed": {"fpr": _rate(cat["deployed"][neg]), "recall": _rate(cat["deployed"][pos])},
        "per_surface": {r.surface: r.metrics for r in results},
        "counts": {"good": int(neg.sum()), "defective": int(pos.sum())},
    }


def evaluate_detector(
    raw_maps: RawMaps, split: Split, calibrations: dict[str, Calibration], name: str, seed: int
) -> dict[str, Any]:
    """Evaluate one detector over every surface of ``split``."""
    results = []
    for offset, surface in enumerate(SURFACES):
        sub = split.subset(split.where(surface))
        results.append(
            evaluate_surface(raw_maps(sub.images, surface), sub, calibrations[f"{name}/{surface}"], seed + offset)
        )
    return pool(results, seed)
