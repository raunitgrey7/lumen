"""Physically motivated renderers for the nominal surfaces.

Each renderer returns linear radiance before the camera model, so lighting,
noise and quantisation are applied identically to every surface by
``lumen.data.camera``. One production line runs one product, so each surface
has a single material with lot-to-lot jitter (tint, brightness, scale)
rather than a palette of unrelated products: that is the nominal variation an
inspection model has to accept. Renderers with sharp structure (thread
crossings, ring boundaries) work on a 2x supersampled grid and box-filter
down, which removes aliasing without blurring the final image.
"""

from __future__ import annotations

import numpy as np

from lumen.data.noise import anisotropic_field, power_law_field, smooth_field, smooth_noise_1d
from lumen.data.types import IMAGE_SIZE, FloatArray, SurfaceRender

SUPERSAMPLE = 2


def pixel_grid(size: int, supersample: int = 1) -> tuple[FloatArray, FloatArray]:
    """Row and column coordinates of pixel centres in output-pixel units."""
    n = size * supersample
    axis = (np.arange(n, dtype=np.float32) + 0.5) / supersample
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return yy, xx


def box_downsample(image: FloatArray, factor: int) -> FloatArray:
    """Average non-overlapping ``factor`` x ``factor`` blocks (area sampling)."""
    if factor == 1:
        return image
    h, w = image.shape[0] // factor, image.shape[1] // factor
    shaped = image[: h * factor, : w * factor].reshape(h, factor, w, factor, *image.shape[2:])
    return shaped.mean(axis=(1, 3)).astype(np.float32)


def _rotate(yy: FloatArray, xx: FloatArray, angle: float) -> tuple[FloatArray, FloatArray]:
    """Coordinates along and across a direction at ``angle`` radians from the x axis."""
    cos_a, sin_a = np.float32(np.cos(angle)), np.float32(np.sin(angle))
    return xx * cos_a + yy * sin_a, -xx * sin_a + yy * cos_a


def render_metal(rng: np.random.Generator, size: int = IMAGE_SIZE) -> SurfaceRender:
    """Brushed stainless steel.

    Brushing drags abrasive grit across the part and cuts grooves that are
    long in the stroke direction and narrow across it, so the height field is
    an anisotropic Gaussian field (correlation length 30 to 70 px along the
    stroke, under 1.1 px across). Reflected radiance follows the groove
    slope, which produces the streaks. Anisotropic reflection spreads the
    specular lobe across the grooves, which shows as a broad band
    perpendicular to the stroke.
    """
    shape = (size, size)
    angle = float(rng.normal(0.0, np.deg2rad(1.5)))
    coarse = anisotropic_field(rng, shape, rng.uniform(30.0, 70.0), rng.uniform(0.6, 1.1), angle)
    fine = anisotropic_field(rng, shape, rng.uniform(6.0, 12.0), 0.45, angle)
    lum = rng.uniform(0.50, 0.60) + 0.040 * coarse + 0.022 * fine
    yy, xx = pixel_grid(size)
    along, _ = _rotate(yy, xx, angle)
    band = np.exp(-0.5 * ((along - rng.uniform(0.0, size)) / rng.uniform(50.0, 110.0)) ** 2)
    lum = lum * (1.0 + rng.uniform(0.06, 0.16) * band)
    tint = np.array([1.0, 1.0 + rng.uniform(-0.01, 0.01), 1.0 + rng.uniform(0.0, 0.04)], dtype=np.float32)
    return SurfaceRender((lum[..., None] * tint).astype(np.float32), angle)


def _weave_luminance(rng: np.random.Generator, size: int) -> tuple[FloatArray, np.ndarray]:
    """Luminance of a plain weave on the supersampled grid and the warp-on-top map."""
    n = size * SUPERSAMPLE
    period = 8.5 * rng.uniform(0.97, 1.03)
    yy, xx = pixel_grid(size, SUPERSAMPLE)
    u, v = _rotate(yy, xx, float(rng.normal(0.0, np.deg2rad(1.0))))
    wander_u = 0.7 * smooth_noise_1d(rng, n, 40.0 * SUPERSAMPLE)[:, None]
    wander_v = 0.7 * smooth_noise_1d(rng, n, 40.0 * SUPERSAMPLE)[None, :]
    phase_u = (u + wander_u) / period + rng.uniform(0.0, 1.0)
    phase_v = (v + wander_v) / period + rng.uniform(0.0, 1.0)
    i, j = np.floor(phase_u).astype(np.int64), np.floor(phase_v).astype(np.int64)
    fu, fv = phase_u - i, phase_v - j
    warp_top = (i + j) % 2 == 0
    crown_u, crown_v = np.sin(np.pi * fu) ** 0.7, np.sin(np.pi * fv) ** 0.7
    warp_lum = crown_u * (0.78 + 0.22 * np.sin(np.pi * fv))
    weft_lum = crown_v * (0.78 + 0.22 * np.sin(np.pi * fu))
    warp_gain = 1.0 + 0.07 * rng.standard_normal(64).astype(np.float32)
    weft_gain = 1.0 + 0.07 * rng.standard_normal(64).astype(np.float32)
    lum = np.where(warp_top, warp_lum * warp_gain[i % 64], weft_lum * weft_gain[j % 64])
    return lum.astype(np.float32), warp_top


def render_fabric(rng: np.random.Generator, size: int = IMAGE_SIZE) -> SurfaceRender:
    """Plain-weave chambray: indigo warp, off-white weft, 8.5 px thread pitch.

    The pitch varies by 3 percent between images, the order of real
    thread-count tolerance within one fabric specification. In a plain weave every warp thread passes over one weft thread and under
    the next, so the visible thread alternates in a checkerboard of floats.
    Threads are close to cylinders: radiance falls from the crown to the
    flanks (a sine profile across the thread) and each float darkens where it
    dives under its neighbour. Spinning gives every yarn its own thickness and
    brightness (per-thread gain), threads wander (smooth phase modulation)
    and loose fibres add fine isotropic noise.
    """
    lum, warp_top = _weave_luminance(rng, size)
    warp_colour = np.array([0.20, 0.30, 0.55], dtype=np.float32) * rng.uniform(0.9, 1.1)
    weft_colour = np.array([0.82, 0.80, 0.74], dtype=np.float32) * rng.uniform(0.92, 1.05)
    colour = np.where(warp_top[..., None], warp_colour, weft_colour)
    radiance = (0.06 + 0.88 * lum[..., None]) * colour
    radiance = box_downsample(radiance.astype(np.float32), SUPERSAMPLE)
    hair = 0.025 * smooth_field(rng, (size, size), 0.7)
    return SurfaceRender((radiance + hair[..., None]).astype(np.float32), 0.0)


def _ring_position(rng: np.random.Generator, radius: FloatArray) -> FloatArray:
    """Map distance from the pith to fractional ring index with log-normal ring widths."""
    mean_width = rng.uniform(8.0, 14.0)
    r_min, r_max = float(radius.min()) - 3 * mean_width, float(radius.max()) + 3 * mean_width
    count = int(np.ceil((r_max - r_min) / (0.4 * mean_width))) + 2
    widths = np.exp(rng.normal(np.log(mean_width), 0.25, size=count))
    boundaries = r_min + np.concatenate([[0.0], np.cumsum(widths)])
    return np.interp(radius, boundaries, np.arange(boundaries.size)).astype(np.float32)


def render_wood(rng: np.random.Generator, size: int = IMAGE_SIZE) -> SurfaceRender:
    """Flat-sawn oak.

    Each year the cambium lays down light earlywood that densifies gradually
    into dark latewood and stops abruptly when the next spring begins, so
    density across a ring is a skewed sawtooth (``f ** p`` within the ring).
    A flat-sawn board cuts the roughly cylindrical rings along a plane some
    distance from the pith, which shows them as elongated arcs. Growth
    irregularities perturb the ring radius with a smooth fractal field, ring
    widths vary from year to year (log-normal), fibres add streaks along the
    grain and vessels show as short dark flecks.
    """
    n = size * SUPERSAMPLE
    grain = float(rng.normal(0.0, np.deg2rad(3.0)))
    yy, xx = pixel_grid(size, SUPERSAMPLE)
    along, across = _rotate(yy, xx, grain)
    radius = np.sqrt((across + rng.uniform(120.0, 400.0)) ** 2 + (rng.uniform(0.08, 0.25) * (along - size / 2)) ** 2)
    radius = radius + 6.0 * power_law_field(rng, (n, n), beta=4.6, f_min=1.0 / n)
    position = _ring_position(rng, radius)
    density = (position - np.floor(position)) ** rng.uniform(2.5, 4.5)
    fibre = anisotropic_field(rng, (n, n), 25.0 * SUPERSAMPLE, 0.6 * SUPERSAMPLE, grain)
    vessels = anisotropic_field(rng, (n, n), 3.0 * SUPERSAMPLE, 0.5 * SUPERSAMPLE, grain)
    flecks = 1.0 - 0.25 * np.clip(vessels - 2.4, 0.0, 1.0)
    early = np.array([0.78, 0.58, 0.36], dtype=np.float32) * rng.uniform(0.92, 1.06)
    late = np.array([0.50, 0.33, 0.19], dtype=np.float32) * rng.uniform(0.92, 1.06)
    mix = (density * rng.uniform(0.75, 1.0))[..., None]
    radiance = (early * (1.0 - mix) + late * mix) * ((1.0 + 0.035 * fibre) * flecks)[..., None]
    return SurfaceRender(box_downsample(radiance.astype(np.float32), SUPERSAMPLE), grain)
