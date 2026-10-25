"""Defect renderers with exact pixel masks.

Each renderer edits radiance only where its own coverage or footprint is
positive and returns that support, which becomes the mask. With the
pointwise camera model this makes masks exact: outside the mask a defective
image is bit-identical to its nominal twin (``apply_defect`` also enforces
it). Severity in [0, 1] scales contrast or depth, and for a missing part it
is the part's area relative to the largest part, so recall can be reported
against how subtle a defect is. Contrast and width ranges are set per
surface so that severity 0 sits near the visibility threshold of that
texture: a scratch that is plain on brushed metal is lost in the weave of
fabric at the same contrast, because the visibility of a line depends on
the contrast of the texture around it (visual masking).

Physics behind each defect:

* scratch: a groove cut by a hard particle. Its walls reflect light at a
  different angle from the surrounding finish, so it shows as a thin line
  brighter (specular wall, 70 percent of cases) or darker than the surface;
  on a PCB it cuts through the solder mask and exposes copper.
* dent: a plastic depression with a compact biweight height profile.
  Shading follows the Lambertian cosine between the tilted normal and the
  light; on specular metal the reflected streaks are displaced in proportion
  to the slope, and in wood the crushed fibres darken.
* stain: a dried film of liquid. In the two-flux approximation light
  crosses the film twice, so the surface keeps ``T**2`` of its radiance with
  ``T = exp(-a * c)`` per colour channel (Beer-Lambert), and the film adds
  its own reflectance in proportion to ``1 - T**2``: oil and coffee darken,
  flux residue on a dark solder mask shows as an amber film. Because the
  contact line stays pinned while the liquid evaporates, solute collects at
  the rim (the coffee-ring effect, Deegan et al. 1997).
* crack: a brittle fracture. The path is tortuous with kinks and up to two
  branches, the opening tapers towards the tips and the gap is in shadow.
  Wood checks run along the grain; a cut in fabric shows the dark backing.
* missing component: a pad pair without its part, exposing the pads and the
  solder mask between them.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage

from lumen.data.noise import power_law_field
from lumen.data.pcb import composite
from lumen.data.raster import stroke_coverage
from lumen.data.types import BoolMask, FloatArray, SurfaceRender

DEFECTS_BY_SURFACE: dict[str, tuple[str, ...]] = {
    "metal": ("scratch", "dent", "stain", "crack"),
    "fabric": ("scratch", "stain", "crack"),
    "wood": ("scratch", "dent", "stain", "crack"),
    "pcb": ("scratch", "stain", "crack", "missing_component"),
}
COPPER = np.array([0.72, 0.45, 0.22], dtype=np.float32)
BACKING = np.array([0.04, 0.04, 0.05], dtype=np.float32)
STAIN_ABSORPTION: dict[str, tuple[float, float, float]] = {
    "metal": (0.9, 1.0, 1.25),
    "fabric": (0.55, 1.0, 1.7),
    "wood": (1.2, 1.1, 1.0),
    "pcb": (0.35, 0.65, 1.6),
}
STAIN_ALBEDO: dict[str, tuple[float, float, float]] = {
    "metal": (0.30, 0.28, 0.22),
    "fabric": (0.30, 0.18, 0.09),
    "wood": (0.22, 0.16, 0.11),
    "pcb": (0.62, 0.48, 0.16),
}
SCRATCH_CONTRAST: dict[str, tuple[float, float]] = {
    "metal": (0.04, 0.30),
    "wood": (0.04, 0.30),
    "fabric": (0.12, 0.50),
    "pcb": (0.25, 0.95),
}
CRACK_HALF_WIDTH: dict[str, tuple[float, float]] = {
    "metal": (0.5, 1.5),
    "wood": (0.5, 1.5),
    "fabric": (1.0, 2.5),
    "pcb": (0.5, 1.5),
}
DefectRender = tuple[FloatArray, FloatArray, float]
Renderer = Callable[[np.random.Generator, str, SurfaceRender, float], DefectRender]


def _smooth_path(rng: np.random.Generator, start: np.ndarray, angle: float, length: float) -> np.ndarray:
    """Gently curving path (scratches): heading follows a slow random walk."""
    n = max(int(length / 3.0), 2)
    headings = angle + np.cumsum(rng.normal(0.0, 0.035, n))
    steps = 3.0 * np.stack([np.sin(headings), np.cos(headings)], axis=1)
    return start + np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])


def _crack_path(rng: np.random.Generator, start: np.ndarray, angle: float, length: float) -> np.ndarray:
    """Tortuous path (cracks): slow drift, sparse kinks and local zig-zag."""
    n = max(int(length / 2.0), 2)
    kinks = np.where(rng.random(n) < 0.08, rng.normal(0.0, 0.6, n), 0.0)
    headings = angle + np.cumsum(rng.normal(0.0, 0.05, n) + kinks) + rng.normal(0.0, 0.3, n)
    steps = 2.0 * np.stack([np.sin(headings), np.cos(headings)], axis=1)
    return start + np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])


def _path_inside(
    rng: np.random.Generator,
    size: int,
    make: Callable[[np.ndarray, float], np.ndarray],
    angle: Callable[[], float],
) -> np.ndarray:
    """Draw paths until one stays inside the frame; clip the last attempt otherwise."""
    path = make(rng.uniform(24.0, size - 24.0, 2), angle())
    for _ in range(30):
        if path.min() >= 3.0 and path.max() <= size - 3.0:
            return path
        path = make(rng.uniform(24.0, size - 24.0, 2), angle())
    return np.clip(path, 3.0, size - 3.0)


def _scratch(rng: np.random.Generator, surface: str, render: SurfaceRender, severity: float) -> DefectRender:
    size = render.radiance.shape[0]
    length = rng.uniform(25.0, 110.0)
    path = _path_inside(rng, size, lambda s, a: _smooth_path(rng, s, a, length), lambda: float(rng.uniform(0.0, np.pi)))
    t = np.linspace(0.0, 1.0, len(path))
    half = (rng.uniform(0.5, 1.4) * np.sqrt(np.sin(np.pi * t)) + 0.2).astype(np.float32)
    cov = stroke_coverage(path, half, (size, size))[..., None]
    rad = render.radiance
    low, high = SCRATCH_CONTRAST[surface]
    strength = low + (high - low) * severity
    if surface == "pcb":
        return rad + cov * strength * (COPPER - rad), cov[..., 0], severity
    sign = 1.0 if rng.random() < 0.7 else -1.0
    return rad + cov * sign * strength, cov[..., 0], severity


def _dent_box(size: int, cy: float, cx: float, reach: float) -> tuple[slice, slice, FloatArray, FloatArray]:
    y0, y1 = max(int(cy - reach) - 1, 0), min(int(cy + reach) + 2, size)
    x0, x1 = max(int(cx - reach) - 1, 0), min(int(cx + reach) + 2, size)
    yy, xx = np.meshgrid(
        np.arange(y0, y1, dtype=np.float32) + 0.5, np.arange(x0, x1, dtype=np.float32) + 0.5, indexing="ij"
    )
    return slice(y0, y1), slice(x0, x1), yy, xx


def _dent(rng: np.random.Generator, surface: str, render: SurfaceRender, severity: float) -> DefectRender:
    size = render.radiance.shape[0]
    radius, ratio, theta = rng.uniform(8.0, 22.0), rng.uniform(1.0, 1.6), rng.uniform(0.0, np.pi)
    cy, cx = rng.uniform(radius * ratio + 4.0, size - radius * ratio - 4.0, 2)
    rows, cols, yy, xx = _dent_box(size, cy, cx, radius * ratio)
    c, s = np.cos(theta), np.sin(theta)
    a, b = radius * ratio, radius
    u, v = ((xx - cx) * c + (yy - cy) * s) / a, (-(xx - cx) * s + (yy - cy) * c) / b
    inside = (u**2 + v**2) < 1.0
    fall = np.where(inside, 1.0 - u**2 - v**2, 0.0)
    depth = (0.06 + 0.45 * severity) * radius / 1.54
    gx = 2.0 * depth * fall * (2.0 * u * c / a - 2.0 * v * s / b)
    gy = 2.0 * depth * fall * (2.0 * u * s / a + 2.0 * v * c / b)
    azimuth, elevation = rng.normal(-0.75 * np.pi, 0.3), np.deg2rad(50.0)
    light = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    shading = (-gx * light[0] - gy * light[1] + light[2]) / np.sqrt(gx**2 + gy**2 + 1.0) / light[2]
    shift = 8.0 if surface == "metal" else 2.0
    coords = [yy - 0.5 + shift * gy, xx - 0.5 + shift * gx]
    rad = render.radiance
    moved = np.stack([ndimage.map_coordinates(rad[..., k], coords, order=1, mode="reflect") for k in range(3)], -1)
    factor = shading * (1.0 - 0.12 * severity * fall**2) if surface == "wood" else shading
    out = rad.copy()
    out[rows, cols] = np.where(inside[..., None], moved * factor[..., None], rad[rows, cols])
    support = np.zeros((size, size), dtype=np.float32)
    support[rows, cols] = inside
    return out, support, severity


def _largest_component(mask: BoolMask) -> BoolMask:
    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask
    sizes = ndimage.sum_labels(mask, labels, index=np.arange(1, count + 1))
    return labels == (int(np.argmax(sizes)) + 1)


def _stain(rng: np.random.Generator, surface: str, render: SurfaceRender, severity: float) -> DefectRender:
    size = render.radiance.shape[0]
    radius, ratio, theta = rng.uniform(8.0, 30.0), rng.uniform(1.0, 1.4), rng.uniform(0.0, np.pi)
    reach = 2.0 * radius * ratio + 2.0
    cy, cx = rng.uniform(reach + 2.0, size - reach - 2.0, 2)
    rows, cols, yy, xx = _dent_box(size, cy, cx, reach)
    c, s = np.cos(theta), np.sin(theta)
    rho = np.sqrt((((xx - cx) * c + (yy - cy) * s) / ratio) ** 2 + (-(xx - cx) * s + (yy - cy) * c) ** 2) / radius
    outline = np.clip(power_law_field(rng, yy.shape, beta=2.4, f_min=1.0 / 64.0), -2.5, 2.5)
    level = 1.0 - rho + 0.15 * outline
    cov = np.clip(0.5 + level * radius, 0.0, 1.0) * _largest_component(level * radius > -0.5)
    ring = 0.35 + 0.65 * np.exp(-np.maximum(level * radius, 0.0) / rng.uniform(1.5, 4.0))
    absorb = np.asarray(STAIN_ABSORPTION[surface], dtype=np.float32) * rng.uniform(0.85, 1.15, 3)
    transmit = np.exp(-2.0 * absorb * ((0.06 + 0.5 * severity) * ring * cov)[..., None])
    out = render.radiance.copy()
    albedo = np.asarray(STAIN_ALBEDO[surface], dtype=np.float32)
    out[rows, cols] = render.radiance[rows, cols] * transmit + albedo * (1.0 - transmit)
    support = np.zeros((size, size), dtype=np.float32)
    support[rows, cols] = cov
    return out, support, severity


def _crack(rng: np.random.Generator, surface: str, render: SurfaceRender, severity: float) -> DefectRender:
    size, shape = render.radiance.shape[0], render.radiance.shape[:2]
    length = rng.uniform(30.0, 110.0)

    def heading() -> float:
        if surface == "wood":
            return render.orientation + float(rng.normal(0.0, 0.15)) + float(rng.choice([0.0, np.pi]))
        return float(rng.uniform(0.0, 2.0 * np.pi))

    main = _path_inside(rng, size, lambda s, a: _crack_path(rng, s, a, length), heading)
    t = np.linspace(0.0, 1.0, len(main))
    half = (rng.uniform(*CRACK_HALF_WIDTH[surface]) * (1.0 - 0.8 * t) + 0.15).astype(np.float32)
    cov = stroke_coverage(main, half, shape)
    for _ in range(int(rng.integers(0, 3))):
        at = int(rng.integers(len(main) // 4, len(main) - 1))
        direction = main[at + 1] - main[at]
        angle = float(np.arctan2(direction[0], direction[1])) + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.0))
        branch = _crack_path(rng, main[at], angle, length * rng.uniform(0.2, 0.45))
        tb = np.linspace(0.0, 1.0, len(branch))
        cov = np.maximum(cov, stroke_coverage(branch, (half[at] * (1.0 - 0.8 * tb) + 0.1).astype(np.float32), shape))
    depth = (0.25 + 0.6 * severity) * cov[..., None]
    rad = render.radiance
    if surface == "fabric":
        return rad * (1.0 - depth) + BACKING * depth, cov, severity
    return rad * (1.0 - depth), cov, severity


def _missing_component(rng: np.random.Generator, surface: str, render: SurfaceRender, severity: float) -> DefectRender:
    del severity
    if surface != "pcb" or render.base is None or not render.components:
        raise ValueError("missing_component needs a PCB render with parts")
    index = int(rng.integers(len(render.components)))
    part = render.components[index]
    support = np.zeros(render.radiance.shape[:2], dtype=np.float32)
    y0, x0, y1, x1 = part.bbox
    support[y0:y1, x0:x1] = part.alpha
    return composite(render.base, render.components, skip=index), support, float(part.alpha.sum()) / (18.0 * 9.0)


RENDERERS: dict[str, Renderer] = {
    "scratch": _scratch,
    "dent": _dent,
    "stain": _stain,
    "crack": _crack,
    "missing_component": _missing_component,
}


def apply_defect(
    kind: str, surface: str, render: SurfaceRender, rng: np.random.Generator
) -> tuple[FloatArray, BoolMask, float]:
    """Render one defect; returns radiance, the exact mask and the severity actually used."""
    if kind not in DEFECTS_BY_SURFACE.get(surface, ()):
        raise ValueError(f"defect {kind!r} does not apply to surface {surface!r}")
    severity = float(rng.uniform(0.0, 1.0))
    radiance, support, severity = RENDERERS[kind](rng, surface, render, severity)
    mask = support > 0.0
    radiance = np.where(mask[..., None], radiance, render.radiance).astype(np.float32)
    return radiance, mask, severity
