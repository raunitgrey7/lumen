"""Supervised-model sweep: every defect held out in turn, and CNN seed variance.

The main benchmark holds out one defect type and trains the CNN once. Two
questions need more runs. Does the loss on an unseen defect hold for every
type, or only for cracks? And how much does the CNN move between training
seeds when each defect type has 30 labelled images per surface? This module
answers both on the same data and settings as the main benchmark: three
training seeds on all defects (seed 0 must reproduce the main benchmark's
CNN exactly, which doubles as a determinism check across processes) and
five held-out runs. It takes about ten minutes on two threads and reads the
nominal-only detectors' numbers from ``benchmarks/results.json``, so run
``make bench`` first.

Usage: ``uv run python -m lumen.bench.sweep``
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from lumen import DEFECTS
from lumen.bench import experiments
from lumen.bench.report import fmt, table
from lumen.bench.run import BenchOptions, pipeline_config, progress
from lumen.pipeline import load_splits

SEEDS = (0, 1, 2)


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "image_auroc_mean": metrics["image_auroc"]["mean"],
        "recall_at_1pct_fpr": metrics["recall_at_1pct_fpr"]["overall"],
        "recall_per_defect": metrics["recall_at_1pct_fpr"]["per_defect"],
        "auroc_per_defect": metrics["image_auroc"]["per_defect"],
    }


def run_sweep(out_dir: Path = Path("benchmarks")) -> dict[str, Any]:
    config = pipeline_config(BenchOptions())
    splits = load_splits(config)
    main = json.loads((out_dir / "results.json").read_text())
    seeds = {}
    for seed in SEEDS:
        metrics, seconds = experiments.train_and_evaluate_cnn(splits, config, splits.sup, seed)
        seeds[str(seed)] = _summary(metrics) | {"train_seconds": seconds}
        progress(f"CNN seed {seed}: mean AUROC {metrics['image_auroc']['mean']:.4f}")
    held = {}
    for defect in DEFECTS:
        metrics, seconds = experiments.holdout(splits, config, defect)
        held[defect] = _summary(metrics) | {"train_seconds": seconds}
        progress(f"CNN without {defect}: recall on it {metrics['recall_at_1pct_fpr']['per_defect'][defect]:.3f}")
    reference = {name: main["models"][name]["recall_at_1pct_fpr"]["per_defect"] for name in ("patchcore", "classical")}
    return {
        "seeds": seeds,
        "holdout": held,
        "reference_recall": reference,
        "main_cnn_auroc_mean": main["models"]["cnn"]["image_auroc"]["mean"],
    }


def render(sweep: dict[str, Any]) -> str:
    seeds = sweep["seeds"]
    aucs = np.array([v["image_auroc_mean"] for v in seeds.values()])
    rows = [
        [
            seed,
            fmt(v["image_auroc_mean"]),
            fmt(v["recall_at_1pct_fpr"]),
            *(fmt(v["recall_per_defect"][d]) for d in DEFECTS),
        ]
        for seed, v in seeds.items()
    ]
    head = ["Training seed", "Mean AUROC", "Recall at 1% FPR", *(f"{d} recall" for d in DEFECTS)]
    lines = ["# Supervised-model sweep", "", "**CNN across training seeds** (all defects labelled)", ""]
    lines += [
        *table(head, rows),
        "",
        f"Mean AUROC over seeds {aucs.mean():.3f}, standard deviation {aucs.std(ddof=1):.3f}.",
        "",
    ]
    held_rows = []
    for defect, v in sweep["holdout"].items():
        seen = np.mean([s["recall_per_defect"][defect] for s in seeds.values()])
        held_rows.append(
            [
                defect,
                fmt(v["recall_per_defect"][defect]),
                fmt(float(seen)),
                fmt(sweep["reference_recall"]["patchcore"][defect]),
                fmt(sweep["reference_recall"]["classical"][defect]),
            ]
        )
    head = [
        "Held-out defect",
        "CNN recall, not in training",
        "CNN recall, in training (mean of seeds)",
        "patchcore recall",
        "classical recall",
    ]
    lines += ["**Each defect type held out of the CNN's training data in turn** (recall at 1% FPR on that type)", ""]
    return "\n".join([*lines, *table(head, held_rows)]) + "\n"


def main() -> int:
    start = time.perf_counter()
    sweep = run_sweep()
    sweep["total_seconds"] = time.perf_counter() - start
    Path("benchmarks/sweep.json").write_text(json.dumps(sweep, indent=2, default=float) + "\n")
    Path("benchmarks/SWEEP.md").write_text(render(sweep))
    progress(f"wrote benchmarks/sweep.json in {sweep['total_seconds']:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
