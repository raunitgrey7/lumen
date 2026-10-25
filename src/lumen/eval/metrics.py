"""Detection and localisation metrics, implemented from their definitions.

Image level: AUROC as the Mann-Whitney U statistic with average ranks for
ties, and recall at a fixed false positive rate with the threshold chosen
conservatively under ties (a negative tied with the threshold is never
counted as a false positive, so the realised FPR never exceeds the target).
Pixel level: AUPRO (Bergmann et al., MVTec AD), the area under the
per-region-overlap curve up to a pixel FPR of 0.3 divided by 0.3, computed
exactly by sorting; and IoU of a thresholded heatmap. Each connected
component of a ground-truth mask is one region, so a large stain cannot
hide a missed hairline crack. Confidence intervals come from a stratified
bootstrap over images with a fixed seed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata


def _split(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")
    neg, pos = scores[labels == 0], scores[labels == 1]
    if neg.size == 0 or pos.size == 0:
        raise ValueError("need at least one positive and one negative")
    return neg, pos


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Probability that a random positive outscores a random negative (ties count one half)."""
    neg, pos = _split(scores, labels)
    ranks = rankdata(np.concatenate([neg, pos]))
    u = ranks[neg.size :].sum() - pos.size * (pos.size + 1) / 2.0
    return float(u / (pos.size * neg.size))


def threshold_at_fpr(negatives: np.ndarray, fpr: float) -> float:
    """Smallest threshold with at most ``fpr`` of negatives strictly above it.

    The decision rule is ``score > threshold``.
    """
    if not 0.0 <= fpr < 1.0:
        raise ValueError("fpr must be in [0, 1)")
    ordered = np.sort(np.asarray(negatives, dtype=np.float64))[::-1]
    if ordered.size == 0:
        raise ValueError("need at least one negative")
    return float(ordered[int(np.floor(fpr * ordered.size))])


def recall_at_fpr(scores: np.ndarray, labels: np.ndarray, fpr: float = 0.01) -> float:
    """Fraction of positives above the threshold that keeps the FPR at or below ``fpr``."""
    neg, pos = _split(scores, labels)
    return float(np.mean(pos > threshold_at_fpr(neg, fpr)))


EIGHT_CONNECTED = np.ones((3, 3), dtype=int)


def _candidate_pixels(maps: np.ndarray, masks: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scores, normal flags and PRO weights of the pixels scoring at least ``floor``."""
    scores, normal, region_ids, region_sizes = [], [], [], [np.zeros(1)]
    offset = 0
    for index in range(maps.shape[0]):
        labelled, count = ndimage.label(masks[index], structure=EIGHT_CONNECTED)
        keep = maps[index] >= floor
        scores.append(maps[index][keep].astype(np.float64))
        normal.append(~masks[index][keep])
        ids = labelled[keep].astype(np.int64)
        region_ids.append(np.where(ids > 0, ids + offset, 0))
        region_sizes.append(np.bincount(labelled.ravel(), minlength=count + 1)[1:].astype(np.float64))
        offset += count
    if offset == 0:
        raise ValueError("AUPRO needs at least one anomalous region")
    lookup = np.zeros(offset + 1)
    lookup[1:] = 1.0 / (np.concatenate(region_sizes[1:]) * offset)
    return np.concatenate(scores), np.concatenate(normal), lookup[np.concatenate(region_ids)]


def pro_curve(maps: np.ndarray, masks: np.ndarray, fpr_limit: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Exact (FPR, mean PRO) points for every distinct threshold down to just past ``fpr_limit``.

    Only pixels at or above the normal-pixel score where the FPR first
    exceeds the limit can move the curve before the limit, so the sort is
    restricted to those, which keeps the computation exact and fast.
    """
    maps, masks = np.asarray(maps), np.asarray(masks, dtype=bool)
    if maps.shape != masks.shape or maps.ndim != 3:
        raise ValueError("maps and masks must both have shape (n, h, w)")
    normal_scores = maps[~masks]
    if normal_scores.size == 0:
        raise ValueError("AUPRO needs normal pixels")
    keep = min(int(np.ceil(fpr_limit * normal_scores.size)) + 1, normal_scores.size)
    floor = float(np.partition(normal_scores, normal_scores.size - keep)[normal_scores.size - keep])
    scores, normal, pro_w = _candidate_pixels(maps, masks, floor)
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    last_of_run = np.r_[ordered[1:] != ordered[:-1], True]
    fpr = np.r_[0.0, np.cumsum(normal[order] / normal_scores.size)[last_of_run]]
    pro = np.r_[0.0, np.cumsum(pro_w[order])[last_of_run]]
    return fpr, pro


def aupro(maps: np.ndarray, masks: np.ndarray, fpr_limit: float = 0.3) -> float:
    """Normalised area under the PRO curve for pixel FPR in [0, ``fpr_limit``]."""
    fpr, pro = pro_curve(maps, masks, fpr_limit)
    cut = int(np.searchsorted(fpr, fpr_limit, side="right"))
    x, y = fpr[:cut], pro[:cut]
    if x[-1] < fpr_limit and cut < fpr.size:
        t = (fpr_limit - fpr[cut - 1]) / (fpr[cut] - fpr[cut - 1])
        x = np.r_[x, fpr_limit]
        y = np.r_[y, pro[cut - 1] + t * (pro[cut] - pro[cut - 1])]
    return float(np.trapezoid(y, x) / fpr_limit)


def iou(prediction: np.ndarray, truth: np.ndarray) -> float:
    """Intersection over union of two binary masks; two empty masks agree perfectly."""
    prediction, truth = np.asarray(prediction, dtype=bool), np.asarray(truth, dtype=bool)
    union = np.logical_or(prediction, truth).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(prediction, truth).sum() / union)


def mean_iou(maps: np.ndarray, masks: np.ndarray, threshold: float) -> float:
    """Mean per-image IoU of ``map > threshold`` against the masks of defective images."""
    values = [iou(m > threshold, t) for m, t in zip(maps, masks, strict=True) if t.any()]
    if not values:
        raise ValueError("mean IoU needs at least one defective image")
    return float(np.mean(values))


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    scores: np.ndarray,
    labels: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of ``metric`` under stratified resampling of images."""
    rng = np.random.default_rng(seed)
    scores, labels = np.asarray(scores), np.asarray(labels)
    neg_idx, pos_idx = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    values = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(neg_idx, neg_idx.size), rng.choice(pos_idx, pos_idx.size)])
        values[b] = metric(scores[idx], labels[idx])
    alpha = (1.0 - level) / 2.0
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1.0 - alpha))
