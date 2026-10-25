"""Benchmark orchestration: one command from seeds to ``results.json``.

The order mirrors a deployment: render the splits, fit every detector,
calibrate on nominal validation images, evaluate on the test split, export
the bundle the service loads, then run the experiments against the exported
models. Design choices were made on a development dataset (seed 11); the
benchmark uses seed 2026, which was never used while developing.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
import torch

from lumen import DEFECTS, SURFACES
from lumen.bench import experiments, report
from lumen.bench.check import check
from lumen.bench.evaluate import evaluate_detector
from lumen.data.dataset import DatasetConfig
from lumen.data.defects import DEFECTS_BY_SURFACE
from lumen.models.backbone import WEIGHTS_SHA256
from lumen.models.cnn import TrainConfig
from lumen.models.patchcore import PatchCoreConfig
from lumen.pipeline import (
    DETECTORS,
    Detectors,
    PipelineConfig,
    calibrate,
    fit_detectors,
    fit_router,
    load_splits,
    write_bundle,
)


@dataclass(frozen=True)
class BenchOptions:
    out_dir: Path = Path("benchmarks")
    bundle_dir: Path = Path("artifacts/models")
    readme: Path | None = Path("README.md")
    thresholds: Path = Path("benchmarks/thresholds.json")
    holdout: str = "crack"
    quick: bool = False
    allow_download: bool = True
    seed: int = 2026


def pipeline_config(options: BenchOptions) -> PipelineConfig:
    if options.quick:
        return PipelineConfig(
            data=DatasetConfig(
                seed=options.seed, n_train=8, n_val=8, n_test_good=8, n_test_defect=2, n_sup_good=8, n_sup_defect=2
            ),
            patchcore=PatchCoreConfig(bank_size=512),
            cnn=TrainConfig(epochs=2, batch_size=8),
            allow_download=options.allow_download,
            use_cache=False,
        )
    return PipelineConfig(data=DatasetConfig(seed=options.seed), allow_download=options.allow_download)


def progress(message: str) -> None:
    """One progress line per finished stage, flushed so a log file can be followed."""
    print(f"[bench {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _git_commit() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def _meta(
    config: PipelineConfig, detectors: Detectors, splits_sizes: dict[str, int], seconds: dict[str, float]
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": "uv run python -m lumen.bench" + (" " + " ".join(sys.argv[1:]) if sys.argv[1:] else ""),
        "git_commit": _git_commit(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": onnxruntime.__version__,
        "numpy": np.__version__,
        "threads": config.threads,
        "backbone": detectors.backbone,
        "weights_sha256": WEIGHTS_SHA256 if detectors.backbone == "resnet18-imagenet" else None,
        "dataset": {"config": asdict(config.data), "sizes": splits_sizes, "defects_by_surface": DEFECTS_BY_SURFACE},
        "patchcore": {**asdict(config.patchcore), "layers": list(config.layers)},
        "cnn": {
            **asdict(config.cnn),
            "loss_per_epoch": detectors.cnn_history.loss,
            "crops": detectors.cnn_history.crops,
        },
        "timings_s": {**detectors.timings, **seconds},
    }


def _holdout_section(models: dict[str, Any], held: dict[str, Any], defect: str, seconds: float) -> dict[str, Any]:
    def entry(m: dict[str, Any]) -> dict[str, Any]:
        return {
            "recall": m["recall_at_1pct_fpr"]["per_defect"][defect],
            "auroc": m["image_auroc"]["per_defect"][defect],
            "mean_auroc": m["image_auroc"]["mean"],
            "recall_other_defects": {d: m["recall_at_1pct_fpr"]["per_defect"][d] for d in DEFECTS if d != defect},
        }

    return {
        "defect": defect,
        "train_seconds": seconds,
        "models": {
            "cnn_full": entry(models["cnn"]),
            "cnn_holdout": entry(held),
            "patchcore": entry(models["patchcore"]),
            "classical": entry(models["classical"]),
        },
    }


def _experiments(options: BenchOptions, config: PipelineConfig, state: dict[str, Any]) -> dict[str, Any]:
    splits, detectors, calibrations, router = (
        state["splits"],
        state["detectors"],
        state["calibrations"],
        state["router"],
    )
    n_good, n_defect = (4, 1) if options.quick else (40, 8)
    subset = experiments.subset_of(splits.test, n_good, n_defect)
    timer: dict[str, float] = {}
    start = time.perf_counter()
    robust = experiments.robustness(detectors, calibrations, subset, router)
    timer["robustness_s"] = time.perf_counter() - start
    progress(f"robustness on {len(subset)} images x {len(robust)} conditions: {timer['robustness_s']:.1f} s")
    held, held_seconds = experiments.holdout(splits, config, options.holdout, options.seed)
    timer["holdout_s"] = time.perf_counter() - start - timer["robustness_s"]
    progress(f"held-out {options.holdout} CNN: {timer['holdout_s']:.1f} s")
    default_on_subset = evaluate_detector(
        lambda i, s: detectors.raw_maps("patchcore", i, s), subset, calibrations, "patchcore", options.seed
    )
    ablations = {
        "patchcore layer1+layer2, ImageNet (default)": {
            "image_auroc_mean": default_on_subset["image_auroc"]["mean"],
            "pixel_aupro_mean": default_on_subset["pixel_aupro"]["mean"],
            "recall_at_1pct_fpr": default_on_subset["recall_at_1pct_fpr"]["overall"],
        },
        "patchcore layer2+layer3, ImageNet": experiments.patchcore_variant(
            splits, subset, config, ("layer2", "layer3"), True, options.seed
        ),
        "patchcore layer1+layer2, random init": experiments.patchcore_variant(
            splits, subset, config, config.layers, False, options.seed
        ),
    }
    timer["ablations_s"] = time.perf_counter() - start - timer["robustness_s"] - timer["holdout_s"]
    progress(f"PatchCore ablations: {timer['ablations_s']:.1f} s")
    return {
        "robustness": robust,
        "holdout": _holdout_section(state["models"], held, options.holdout, held_seconds),
        "ablations": {"patchcore": ablations, "subset_size": len(subset)},
        "onnx": experiments.onnx_parity(detectors, calibrations, options.bundle_dir, subset, config.threads),
        "latency": experiments.latency(
            detectors, options.bundle_dir, subset, config.threads, n=5 if options.quick else 60
        ),
        "router": experiments.router_accuracy(router, splits.test),
        "_timer": timer,
    }


def run(options: BenchOptions) -> dict[str, Any]:
    """Run everything and write results.json and RESULTS.md into ``options.out_dir``."""
    start = time.perf_counter()
    config = pipeline_config(options)
    splits = load_splits(config)
    data_seconds = time.perf_counter() - start
    progress(f"data ready: {data_seconds:.1f} s")
    detectors = fit_detectors(splits, config)
    progress(
        f"detectors fitted ({detectors.backbone}): {', '.join(f'{k} {v:.1f}' for k, v in detectors.timings.items())}"
    )
    calibrations = calibrate(detectors, splits.val)
    router = fit_router(splits)
    progress("calibrated on nominal validation images")
    eval_start = time.perf_counter()
    models = {
        name: evaluate_detector(
            lambda i, s, n=name: detectors.raw_maps(n, i, s), splits.test, calibrations, name, options.seed
        )
        for name in DETECTORS
    }
    eval_seconds = time.perf_counter() - eval_start
    progress(f"evaluated {len(splits.test)} test images: {eval_seconds:.1f} s")
    write_bundle(detectors, calibrations, router, options.bundle_dir, {"benchmark_seed": options.seed})
    state = {"splits": splits, "detectors": detectors, "calibrations": calibrations, "router": router, "models": models}
    extra = _experiments(options, config, state)
    timer = extra.pop("_timer")
    sizes = {name: len(getattr(splits, name)) for name in ("train", "val", "test", "sup")}
    seconds = {"data_s": data_seconds, "evaluate_s": eval_seconds, **timer}
    results = {"meta": _meta(config, detectors, sizes, seconds), "models": models, **extra}
    results["meta"]["total_seconds"] = time.perf_counter() - start
    results["meta"]["surfaces"] = list(SURFACES)
    options.out_dir.mkdir(parents=True, exist_ok=True)
    (options.out_dir / "results.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    (options.out_dir / "RESULTS.md").write_text(report.full_report(results))
    if options.readme is not None and options.readme.exists():
        report.update_readme(options.readme, report.summary(results))
    return results


def gate(options: BenchOptions) -> bool:
    return check(options.out_dir / "results.json", options.thresholds)
