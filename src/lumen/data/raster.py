"""Analytic anti-aliased rasterisation of strokes, rectangles and disks.

Defect masks must be exact, so shapes are rasterised as coverage maps rather
than hard binary stamps: a pixel's coverage is the fraction of its area the
shape occupies (exact for axis-aligned rectangles, a one-pixel linear ramp
on the signed distance for strokes and disks). A pixel with zero coverage is
guaranteed to be untouched by the shape, which is the property the defect
masks are built on.
"""

from __future__ import annotations

import numpy as np

from lumen.data.types import FloatArray


def _axis_overlap(n: int, lo: float, hi: float) -> FloatArray:
    """Length of the overlap of [lo, hi) with each unit pixel interval [i, i + 1)."""
    edges = np.arange(n + 1, dtype=np.float64)
    overlap = np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo)
    return np.clip(overlap, 0.0, 1.0).astype(np.float32)


def rect_coverage(shape: tuple[int, int], y0: float, x0: float, y1: float, x1: float) -> FloatArray:
    """Exact area coverage of the axis-aligned rectangle [y0, y1) x [x0, x1)."""
    return np.outer(_axis_overlap(shape[0], y0, y1), _axis_overlap(shape[1], x0, x1)).astype(np.float32)


def _bbox(ys: np.ndarray, xs: np.ndarray, pad: float, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    y0, y1 = max(int(np.floor(ys.min() - pad)), 0), min(int(np.ceil(ys.max() + pad)) + 1, shape[0])
    x0, x1 = max(int(np.floor(xs.min() - pad)), 0), min(int(np.ceil(xs.max() + pad)) + 1, shape[1])
    if y0 >= y1 or x0 >= x1:
        return None
    return y0, x0, y1, x1


def polyline_signed_distance(points: np.ndarray, half_widths: np.ndarray, yy: FloatArray, xx: FloatArray) -> FloatArray:
    """Signed distance from grid points to the outline of a variable-width stroke.

    ``points`` is (k, 2) in (y, x) pixel coordinates, ``half_widths`` (k,)
    the stroke half width at each vertex, linearly interpolated along each
    segment. Negative inside the stroke.
    """
    a, b = points[:-1].astype(np.float32), points[1:].astype(np.float32)
    ab = b - a
    length2 = np.maximum((ab**2).sum(axis=1), 1e-12)[:, None]
    py, px = yy.reshape(1, -1), xx.reshape(1, -1)
    t = np.clip(((py - a[:, :1]) * ab[:, :1] + (px - a[:, 1:]) * ab[:, 1:]) / length2, 0.0, 1.0)
    dy = py - (a[:, :1] + t * ab[:, :1])
    dx = px - (a[:, 1:] + t * ab[:, 1:])
    hw = half_widths[:-1, None] + t * (half_widths[1:] - half_widths[:-1])[:, None]
    return (np.sqrt(dy**2 + dx**2) - hw).min(axis=0).reshape(yy.shape).astype(np.float32)


def stroke_coverage(points: np.ndarray, half_widths: np.ndarray, shape: tuple[int, int]) -> FloatArray:
    """Coverage in [0, 1] of a variable-width polyline stroke on a pixel grid."""
    out = np.zeros(shape, dtype=np.float32)
    if len(points) < 2:
        return out
    box = _bbox(points[:, 0], points[:, 1], float(half_widths.max()) + 2.0, shape)
    if box is None:
        return out
    y0, x0, y1, x1 = box
    yy, xx = np.meshgrid(
        np.arange(y0, y1, dtype=np.float32) + 0.5, np.arange(x0, x1, dtype=np.float32) + 0.5, indexing="ij"
    )
    out[y0:y1, x0:x1] = np.clip(0.5 - polyline_signed_distance(points, half_widths, yy, xx), 0.0, 1.0)
    return out


def disk_coverage(shape: tuple[int, int], cy: float, cx: float, radius: float) -> FloatArray:
    """Coverage of a disk with a one-pixel anti-aliased rim."""
    out = np.zeros(shape, dtype=np.float32)
    box = _bbox(np.array([cy]), np.array([cx]), radius + 2.0, shape)
    if box is None:
        return out
    y0, x0, y1, x1 = box
    yy, xx = np.meshgrid(
        np.arange(y0, y1, dtype=np.float32) + 0.5, np.arange(x0, x1, dtype=np.float32) + 0.5, indexing="ij"
    )
    out[y0:y1, x0:x1] = np.clip(radius - np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) + 0.5, 0.0, 1.0)
    return out


def blend(image: FloatArray, coverage: FloatArray, colour: FloatArray | tuple[float, ...]) -> FloatArray:
    """Composite a flat colour over ``image`` with per-pixel ``coverage``."""
    target = np.asarray(colour, dtype=np.float32)
    return (image * (1.0 - coverage[..., None]) + target * coverage[..., None]).astype(np.float32)
