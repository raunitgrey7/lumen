"""Metric tests against brute-force definitions, with property-based checks."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import ndimage

from lumen.eval.metrics import aupro, auroc, bootstrap_ci, iou, mean_iou, pro_curve, recall_at_fpr, threshold_at_fpr

scores_strategy = st.lists(st.integers(0, 6), min_size=2, max_size=40)


def brute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


@given(scores=scores_strategy, data=st.data())
@settings(max_examples=80, deadline=None)
def test_auroc_matches_pairwise_definition_with_ties(scores, data):
    labels = np.array(data.draw(st.lists(st.integers(0, 1), min_size=len(scores), max_size=len(scores))))
    if labels.min() == labels.max():
        labels[0] = 1 - labels[0]
    values = np.array(scores, dtype=float)
    assert auroc(values, labels) == pytest.approx(brute_auroc(values, labels))


@given(st.lists(st.integers(-50, 50), min_size=4, max_size=30, unique=True))
@settings(max_examples=50, deadline=None)
def test_auroc_symmetry_and_monotone_invariance(values):
    scores = np.array(values, dtype=float) / 10.0
    labels = (np.arange(len(scores)) % 2).astype(int)
    assert auroc(scores, labels) + auroc(-scores, labels) == pytest.approx(1.0)
    assert auroc(np.exp(scores), labels) == pytest.approx(auroc(scores, labels))


def test_auroc_rejects_single_class_and_shape_mismatch():
    with pytest.raises(ValueError):
        auroc(np.array([1.0, 2.0]), np.array([1, 1]))
    with pytest.raises(ValueError):
        auroc(np.array([1.0, 2.0]), np.array([0, 1, 1]))


@given(st.lists(st.integers(0, 20), min_size=1, max_size=300), st.floats(0.0, 0.5))
@settings(max_examples=80, deadline=None)
def test_threshold_never_exceeds_target_fpr(negatives, fpr):
    values = np.array(negatives, dtype=float)
    threshold = threshold_at_fpr(values, fpr)
    assert np.mean(values > threshold) <= fpr + 1e-12


def test_recall_at_fpr_on_a_hand_example():
    neg = np.arange(100, dtype=float)
    pos = np.array([98.5, 99.5, 120.0, 50.0])
    scores, labels = np.r_[neg, pos], np.r_[np.zeros(100), np.ones(4)].astype(int)
    assert threshold_at_fpr(neg, 0.01) == 98.0
    assert recall_at_fpr(scores, labels, 0.01) == pytest.approx(0.75)
    assert recall_at_fpr(scores, labels, 0.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        threshold_at_fpr(neg, 1.0)


def brute_aupro(maps: np.ndarray, masks: np.ndarray, limit: float = 0.3) -> float:
    """Reference AUPRO: evaluate every distinct threshold explicitly, then integrate."""
    regions = []
    for i in range(len(masks)):
        labelled, count = ndimage.label(masks[i], structure=np.ones((3, 3)))
        regions += [(i, labelled == r) for r in range(1, count + 1)]
    normal = maps[~masks]
    points = [(0.0, 0.0)]
    for t in np.unique(maps)[::-1]:
        fpr = float(np.mean(normal >= t))
        pro = float(np.mean([np.mean(maps[i][r] >= t) for i, r in regions]))
        points.append((fpr, pro))
    x, y = np.array(points).T
    cut = np.searchsorted(x, limit, side="right")
    xs, ys = x[:cut], y[:cut]
    if xs[-1] < limit:
        ys = np.r_[ys, np.interp(limit, x, y)]
        xs = np.r_[xs, limit]
    return float(np.trapezoid(ys, xs) / limit)


def test_aupro_matches_brute_force_reference(rng):
    masks = np.zeros((3, 24, 24), bool)
    masks[0, 3:8, 3:9] = True
    masks[1, 15:17, 2:20] = True
    masks[1, 4:6, 18:22] = True
    maps = rng.random(masks.shape) + 0.6 * masks
    maps = np.round(maps, 2)
    assert aupro(maps, masks) == pytest.approx(brute_aupro(maps, masks), abs=1e-9)


def test_aupro_perfect_random_and_inverted_maps(rng):
    masks = np.zeros((6, 32, 32), bool)
    masks[1, 4:12, 4:12] = True
    masks[3, 20:22, 1:30] = True
    assert aupro(masks.astype(float), masks) == pytest.approx(1.0)
    assert aupro(rng.random(masks.shape), masks) == pytest.approx(0.15, abs=0.04)
    assert aupro(1.0 - masks.astype(float), masks) == pytest.approx(0.0, abs=1e-9)


def test_aupro_weights_regions_equally_not_by_size():
    masks = np.zeros((2, 64, 64), bool)
    masks[0, :40, :40] = True
    masks[1, 10, 10:14] = True
    maps = np.zeros(masks.shape)
    maps[0][masks[0]] = 1.0
    _, pro = pro_curve(maps, masks)
    assert pro.max() == pytest.approx(1.0)
    assert np.any(np.isclose(pro, 0.5))


def test_aupro_requires_regions_and_matching_shapes():
    with pytest.raises(ValueError):
        aupro(np.zeros((2, 8, 8)), np.zeros((2, 8, 8), bool))
    with pytest.raises(ValueError):
        aupro(np.zeros((2, 8, 8)), np.zeros((2, 8, 9), bool))


def test_iou_cases():
    a = np.zeros((10, 10), bool)
    b = a.copy()
    assert iou(a, b) == 1.0
    a[:5] = True
    b[:, :5] = True
    assert iou(a, b) == pytest.approx(25 / 75)
    maps = np.stack([a.astype(float), np.zeros((10, 10))])
    truth = np.stack([a, np.zeros((10, 10), bool)])
    assert mean_iou(maps, truth, 0.5) == 1.0
    with pytest.raises(ValueError):
        mean_iou(maps[1:], truth[1:], 0.5)


def test_bootstrap_interval_contains_the_estimate_and_is_reproducible(rng):
    labels = (rng.random(300) < 0.4).astype(int)
    scores = rng.normal(size=300) + labels
    lo, hi = bootstrap_ci(auroc, scores, labels, n_boot=300, seed=1)
    assert lo < auroc(scores, labels) < hi and hi - lo < 0.2
    assert (lo, hi) == bootstrap_ci(auroc, scores, labels, n_boot=300, seed=1)
