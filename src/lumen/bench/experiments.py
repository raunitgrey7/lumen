"""Experiments beyond the main table.

* Robustness: the same subset of test images under each photometric shift
  in ``lumen.data.camera.SHIFTS``, scored with calibrations fitted on
  unshifted nominal images, because that is what happens on a line when a
  lamp ages or a lens drifts: the models and thresholds stay as deployed.
* Held-out defect: the supervised CNN retrained without one defect type,
  to measure what supervision buys on a defect nobody labelled.
* Ablations: PatchCore with another layer choice and with the random-init
  fallback backbone, on the same subset, to show what each choice is worth.
* ONNX parity and latency: exported graphs against PyTorch on the same
  images, and batch-of-one CPU latency for every detector.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lumen import SURFACES
from lumen.bench.evaluate import evaluate_detector
from lumen.data.camera import SHIFTS
from lumen.data.dataset import GOOD, Split
from lumen.data.defects import DEFECTS_BY_SURFACE
from lumen.data.types import IMAGE_SIZE, ByteImage
from lumen.eval.metrics import auroc
from lumen.inspection import Inspector, ModelBundle
from lumen.models.calibration import Calibration, image_scores
from lumen.models.cnn import CNNScorer, train_cnn
from lumen.models.router import SurfaceRouter
from lumen.models.runtime import OnnxDetector
from lumen.models.torch_maps import run_batched, to_tensor
from lumen.pipeline import DETECTORS, Detectors, PipelineConfig, Splits, fit_patchcore_all, images_of, make_embedder


def subset_of(test: Split, n_good: int, n_defect: int) -> Split:
    """The first ``n_good`` nominal and ``n_defect`` images of every defect type, per surface."""
    keep: list[int] = []
    for surface in SURFACES:
        for defect in (GOOD, *DEFECTS_BY_SURFACE[surface]):
            keep.extend(test.where(surface, defect)[: n_good if defect == GOOD else n_defect].tolist())
    return test.subset(np.array(keep))


def _shifted(split: Split, shift: Callable[[ByteImage], ByteImage]) -> Split:
    images = np.stack([shift(img) for img in split.images])
    return Split(images, split.masks, split.surfaces, split.defects, split.severities)


def _deployed_rates(
    detectors: Detectors, calibrations: dict[str, Calibration], split: Split, name: str
) -> dict[str, float]:
    aucs, false_pos, true_pos = [], [], []
    for surface in SURFACES:
        sub = split.subset(split.where(surface))
        cal = calibrations[f"{name}/{surface}"]
        scores = image_scores(cal.border.apply(detectors.raw_maps(name, sub.images, surface)))
        aucs.append(auroc(scores, sub.labels))
        flagged = scores > cal.image_threshold
        false_pos.append(flagged[sub.labels == 0])
        true_pos.append(flagged[sub.labels == 1])
    return {
        "image_auroc_mean": float(np.mean(aucs)),
        "deployed_fpr": float(np.mean(np.concatenate(false_pos))),
        "deployed_recall": float(np.mean(np.concatenate(true_pos))),
    }


def router_accuracy(router: SurfaceRouter, split: Split) -> dict[str, float]:
    decisions = [router.route(img) for img in split.images]
    correct = [d.surface == s for d, s in zip(decisions, split.surfaces, strict=True)]
    return {"accuracy": float(np.mean(correct)), "flagged_unknown": float(np.mean([not d.known for d in decisions]))}


def robustness(
    detectors: Detectors, calibrations: dict[str, Calibration], subset: Split, router: SurfaceRouter
) -> dict[str, Any]:
    """Per shift: AUROC, deployed FPR and recall of every detector, and router accuracy."""
    out: dict[str, Any] = {}
    for shift_name, shift in [("none", lambda image: image), *SHIFTS.items()]:
        moved = subset if shift_name == "none" else _shifted(subset, shift)
        row: dict[str, Any] = {name: _deployed_rates(detectors, calibrations, moved, name) for name in DETECTORS}
        row["router"] = router_accuracy(router, moved)
        out[shift_name] = row
    return out


def train_and_evaluate_cnn(
    splits: Splits, config: PipelineConfig, supervised: Split, seed: int
) -> tuple[dict[str, Any], float]:
    """Train the CNN on ``supervised`` with training seed ``seed``, calibrate on nominal images, evaluate on test."""
    net, history = train_cnn(supervised, replace(config.cnn, seed=seed))
    torch.set_num_threads(config.threads)
    scorer = CNNScorer(net, IMAGE_SIZE).eval()

    def raw(images: ByteImage, surface: str) -> np.ndarray:
        del surface
        return run_batched(scorer, images, 16)[1]

    calibrations = {f"cnn/{s}": Calibration.fit(raw(images_of(splits.val, s), s)) for s in SURFACES}
    return evaluate_detector(raw, splits.test, calibrations, "cnn", config.data.seed), history.seconds


def holdout(splits: Splits, config: PipelineConfig, defect: str) -> tuple[dict[str, Any], float]:
    """Evaluate a CNN trained without ``defect``; returns its metrics and the training time."""
    supervised = splits.sup.subset(np.flatnonzero(splits.sup.defects != defect))
    return train_and_evaluate_cnn(splits, config, supervised, config.cnn.seed)


def patchcore_variant(
    splits: Splits, subset: Split, config: PipelineConfig, layers: tuple[str, ...], pretrained: bool, seed: int
) -> dict[str, Any]:
    """Fit, calibrate and evaluate a PatchCore variant on ``subset``."""
    start = time.perf_counter()
    embedder, source = make_embedder(config, layers, pretrained)
    scorers = fit_patchcore_all(embedder, splits.train, config)

    def raw(images: ByteImage, surface: str) -> np.ndarray:
        return run_batched(scorers[surface], images, 4)[1]

    calibrations = {f"patchcore/{s}": Calibration.fit(raw(images_of(splits.val, s), s)) for s in SURFACES}
    result = evaluate_detector(raw, subset, calibrations, "patchcore", seed)
    return {
        "backbone": source,
        "layers": list(layers),
        "image_auroc_mean": result["image_auroc"]["mean"],
        "image_auroc_per_surface": {s: m["image_auroc"] for s, m in result["per_surface"].items()},
        "pixel_aupro_mean": result["pixel_aupro"]["mean"],
        "recall_at_1pct_fpr": result["recall_at_1pct_fpr"]["overall"],
        "seconds": time.perf_counter() - start,
    }


def onnx_parity(
    detectors: Detectors, calibrations: dict[str, Calibration], bundle: Path, subset: Split, threads: int
) -> dict[str, Any]:
    """Exported graphs against PyTorch on ``subset``: raw and calibrated differences, verdict agreement."""
    out: dict[str, Any] = {}
    for name in ("patchcore", "cnn"):
        stats: dict[str, list[float]] = {"score": [], "map": [], "z_score": [], "agree": [], "auroc_delta": []}
        for surface in SURFACES:
            sub = subset.subset(subset.where(surface))
            module = detectors.patchcore[surface] if name == "patchcore" else detectors.cnn
            file = f"patchcore_{surface}.onnx" if name == "patchcore" else "cnn.onnx"
            t_scores, t_maps = run_batched(module, sub.images, 4)
            o_scores, o_maps = OnnxDetector(bundle / file, threads)(sub.images)
            cal = calibrations[f"{name}/{surface}"]
            zt, zo = image_scores(cal.border.apply(t_maps)), image_scores(cal.border.apply(o_maps))
            stats["score"].append(float(np.abs(t_scores - o_scores).max()))
            stats["map"].append(float(np.abs(t_maps - o_maps).max()))
            stats["z_score"].append(float(np.abs(zt - zo).max()))
            stats["agree"].extend(((zt > cal.image_threshold) == (zo > cal.image_threshold)).tolist())
            stats["auroc_delta"].append(abs(auroc(zt, sub.labels) - auroc(zo, sub.labels)))
        out[name] = {
            "max_abs_score_diff": max(stats["score"]),
            "max_abs_map_diff": max(stats["map"]),
            "max_abs_calibrated_score_diff": max(stats["z_score"]),
            "verdict_agreement": float(np.mean(stats["agree"])),
            "max_auroc_delta": max(stats["auroc_delta"]),
            "images": len(subset),
        }
    return out


def _percentiles(fn: Callable[[int], object], n: int, warmup: int = 10) -> dict[str, float]:
    for i in range(min(warmup, n)):
        fn(i)
    times = []
    for i in range(n):
        start = time.perf_counter()
        fn(i)
        times.append((time.perf_counter() - start) * 1000.0)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)), "n": n}


def latency(detectors: Detectors, bundle_dir: Path, subset: Split, threads: int, n: int = 60) -> dict[str, Any]:
    """Batch-of-one CPU latency with ``threads`` intra-op threads for every serving path."""
    torch.set_num_threads(threads)
    pick = np.linspace(0, len(subset) - 1, n).astype(int)
    images, surfaces = subset.images[pick], subset.surfaces[pick]
    bundle = ModelBundle.load(bundle_dir, threads=threads)
    inspector = Inspector(bundle)
    cnn_onnx = bundle.sessions["cnn"]

    def torch_patchcore(i: int) -> object:
        with torch.inference_mode():
            return detectors.patchcore[str(surfaces[i])](to_tensor(images[i : i + 1]))

    def torch_cnn(i: int) -> object:
        with torch.inference_mode():
            return detectors.cnn(to_tensor(images[i : i + 1]))

    return {
        "threads": threads,
        "classical_numpy": _percentiles(lambda i: detectors.classical.anomaly_map(images[i], str(surfaces[i])), n),
        "patchcore_torch": _percentiles(torch_patchcore, n),
        "patchcore_onnx": _percentiles(lambda i: bundle.sessions[f"patchcore/{surfaces[i]}"](images[i : i + 1]), n),
        "cnn_torch": _percentiles(torch_cnn, n),
        "cnn_onnx": _percentiles(lambda i: cnn_onnx(images[i : i + 1]), n),
        "inspect_routed_patchcore": _percentiles(lambda i: inspector.inspect(images[i]), n),
    }
