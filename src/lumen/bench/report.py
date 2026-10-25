"""Markdown tables rendered from ``results.json``.

The README's results block is rendered by the same function from the same
file, and a test re-renders it and compares, so the README cannot drift
from the measured numbers.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from lumen import DEFECTS

LABELS = {
    "classical": "classical: LBP + Gabor, Gaussian density",
    "patchcore": "patchcore: ResNet18 layer1+2 memory bank",
    "cnn": "cnn: supervised, per-cell labels",
}
TRAINED_ON = {"classical": "nominal only", "patchcore": "nominal only", "cnn": "labelled defects"}
BEGIN, END = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"


def fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def table(header: list[str], rows: list[list[str]], numeric_from: int = 1) -> list[str]:
    align = ["---" if i < numeric_from else "---:" for i in range(len(header))]
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"] + [
        "| " + " | ".join(r) + " |" for r in rows
    ]


def main_table(results: dict[str, Any]) -> list[str]:
    rows = []
    for name, m in results["models"].items():
        lo, hi = m["image_auroc"]["ci95"]
        rows.append(
            [
                LABELS[name],
                TRAINED_ON[name],
                f"{fmt(m['image_auroc']['mean'])} [{fmt(lo)}, {fmt(hi)}]",
                fmt(m["recall_at_1pct_fpr"]["overall"]),
                fmt(m["pixel_aupro"]["mean"]),
                fmt(m["iou"]["mean"]),
                fmt(m["deployed"]["fpr"]),
                fmt(m["deployed"]["recall"]),
            ]
        )
    header = [
        "Detector",
        "Trained on",
        "Image AUROC [95% CI]",
        "Recall at 1% FPR",
        "Pixel AUPRO",
        "Mean IoU",
        "Deployed FPR",
        "Deployed recall",
    ]
    return table(header, rows, numeric_from=2)


def per_defect_table(results: dict[str, Any]) -> list[str]:
    names = list(results["models"])
    rows = []
    for defect in DEFECTS:
        cells = [fmt(results["models"][n]["recall_at_1pct_fpr"]["per_defect"][defect]) for n in names]
        cells += [fmt(results["models"][n]["image_auroc"]["per_defect"][defect]) for n in names]
        rows.append([defect.replace("_", " "), *cells])
    header = ["Defect", *(f"{n} recall" for n in names), *(f"{n} AUROC" for n in names)]
    return table(header, rows)


def holdout_table(results: dict[str, Any]) -> list[str]:
    held = results["holdout"]
    defect = held["defect"]
    rows = [
        [label, saw, fmt(m["recall"]), fmt(m["auroc"]), fmt(m["mean_auroc"])]
        for label, saw, m in (
            ("cnn trained on all defects", "yes", held["models"]["cnn_full"]),
            (f"cnn trained without {defect}", "no", held["models"]["cnn_holdout"]),
            ("patchcore", "no, nominal only", held["models"]["patchcore"]),
            ("classical", "no, nominal only", held["models"]["classical"]),
        )
    ]
    header = [
        "Model",
        f"Saw {defect} in training",
        f"{defect} recall at 1% FPR",
        f"{defect} AUROC",
        "Mean AUROC, all defects",
    ]
    return table(header, rows, numeric_from=2)


def robustness_table(results: dict[str, Any]) -> list[str]:
    names = list(results["models"])
    rows = []
    for shift, row in results["robustness"].items():
        cells = [fmt(row[n]["image_auroc_mean"]) for n in names] + [fmt(row[n]["deployed_fpr"]) for n in names]
        rows.append([shift, *cells, fmt(row["router"]["accuracy"])])
    header = ["Shift", *(f"{n} AUROC" for n in names), *(f"{n} FPR" for n in names), "Router accuracy"]
    return table(header, rows)


def latency_table(results: dict[str, Any]) -> list[str]:
    lat = results["latency"]
    rows = [[path, fmt(v["p50_ms"], 2), fmt(v["p95_ms"], 2)] for path, v in lat.items() if isinstance(v, dict)]
    return table(["Path (batch of one)", "p50 (ms)", "p95 (ms)"], rows)


def parity_table(results: dict[str, Any]) -> list[str]:
    rows = [
        [
            name,
            f"{p['max_abs_score_diff']:.2e}",
            f"{p['max_abs_map_diff']:.2e}",
            f"{p['max_abs_calibrated_score_diff']:.2e}",
            fmt(p["verdict_agreement"], 4),
            f"{p['max_auroc_delta']:.2e}",
        ]
        for name, p in results["onnx"].items()
    ]
    header = [
        "Graph",
        "Max abs score diff",
        "Max abs map diff",
        "Max abs calibrated score diff",
        "Verdict agreement",
        "Max AUROC delta",
    ]
    return table(header, rows)


def ablation_table(results: dict[str, Any]) -> list[str]:
    rows = [
        [label, fmt(v["image_auroc_mean"]), fmt(v["pixel_aupro_mean"]), fmt(v["recall_at_1pct_fpr"])]
        for label, v in results["ablations"]["patchcore"].items()
    ]
    rows += [
        [
            f"{name} without border calibration (full test)",
            fmt(m["image_auroc"]["raw_mean"]),
            fmt(m["pixel_aupro"]["raw_mean"]),
            "n/a",
        ]
        for name, m in results["models"].items()
    ]
    rows += [
        [
            f"{name} with border calibration (full test)",
            fmt(m["image_auroc"]["mean"]),
            fmt(m["pixel_aupro"]["mean"]),
            fmt(m["recall_at_1pct_fpr"]["overall"]),
        ]
        for name, m in results["models"].items()
    ]
    return table(["Variant", "Image AUROC", "Pixel AUPRO", "Recall at 1% FPR"], rows)


def border_table(results: dict[str, Any]) -> list[str]:
    rows = [
        [name, fmt(m["nominal_max_at_border"]["raw"]), fmt(m["nominal_max_at_border"]["calibrated"])]
        for name, m in results["models"].items()
    ]
    margin = next(iter(results["models"].values()))["nominal_max_at_border"]["margin_px"]
    header = ["Detector", f"Raw maps: share within {margin} px of the border", "Calibrated maps"]
    return table(header, rows)


def summary(results: dict[str, Any]) -> str:
    """The block embedded in the README."""
    lines = ["**Detection and localisation** (test split)", "", *main_table(results), ""]
    lines += ["**Per defect type**: recall at 1% FPR and image AUROC", "", *per_defect_table(results), ""]
    lines += [
        f"**Unseen defect**: {results['holdout']['defect']} held out of the CNN's training data",
        "",
        *holdout_table(results),
        "",
    ]
    lines += ["**Robustness**: thresholds calibrated on unshifted nominal images", "", *robustness_table(results), ""]
    lines += ["**ONNX parity**", "", *parity_table(results), ""]
    lines += [f"**CPU latency**, {results['latency']['threads']} threads", "", *latency_table(results)]
    return "\n".join(lines) + "\n"


def full_report(results: dict[str, Any]) -> str:
    meta = results["meta"]
    head = [
        "# Benchmark results",
        "",
        f"Generated by `{meta['command']}` at {meta['generated_at']} (commit {meta['git_commit']}), "
        f"{meta['platform']}, Python {meta['python']}, torch {meta['torch']}, onnxruntime {meta['onnxruntime']}, "
        f"backbone {meta['backbone']}, {meta['threads']} threads, total {meta['total_seconds']:.1f} s.",
        "",
    ]
    tail = [
        "",
        "**PatchCore ablations** (robustness subset) and border calibration (full test split)",
        "",
        *ablation_table(results),
    ]
    tail += ["", "**Where the maximum of a nominal test image falls**", "", *border_table(results)]
    return "\n".join(head) + "\n" + summary(results) + "\n".join(tail) + "\n"


def update_readme(readme: Path, block: str) -> bool:
    """Replace the text between the results markers; returns False when the markers are absent."""
    text = readme.read_text()
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        return False
    readme.write_text(pattern.sub(lambda _: f"{BEGIN}\n{block}{END}", text))
    return True


def readme_block(readme: Path) -> str | None:
    match = re.search(re.escape(BEGIN) + r"\n(.*?)" + re.escape(END), readme.read_text(), re.DOTALL)
    return match.group(1) if match else None
