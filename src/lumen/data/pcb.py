"""PCB-like surface: one board design seen many times, as on an assembly line.

A populated board seen from above is a layered composite. Glass-epoxy
laminate is covered by green solder mask, which is translucent: it looks
darker over bare laminate and lighter over copper, so traces under the mask
show as light-green lines. Pads are left uncovered for soldering (ENIG
finish, gold coloured), vias are plated holes, silkscreen ink marks part
outlines, and two-terminal chip parts (resistors with a black body, ceramic
capacitors with a tan body, both with tinned end caps) sit on pad pairs.
Routing uses 45 degree geometry on an 8 px grid, as real layouts do.

A line builds the same design over and over, so the layout is fixed by
``DESIGN_SEED`` and only what really varies between boards is random: the
board's registration under the camera (up to 3 px), the pick-and-place
offset of each part body relative to its pads (up to 0.6 px), the colour of
each part lot and of the solder mask, and mask thickness. Parts are kept as
separate layers (``Component``) over the bare board, so removing one is an
exact local recomposition: the missing-component defect changes precisely
the pixels the part covered.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from lumen.data.noise import smooth_field
from lumen.data.raster import blend, disk_coverage, rect_coverage, stroke_coverage
from lumen.data.types import IMAGE_SIZE, Component, FloatArray, SurfaceRender

GRID = 8.0
CELL = 32
LAMINATE = (0.07, 0.28, 0.13)
COPPER_UNDER_MASK = (0.15, 0.45, 0.21)
PAD = (0.82, 0.68, 0.36)
SILK = (0.90, 0.90, 0.86)
HOLE = (0.04, 0.04, 0.04)
CAP = (0.80, 0.80, 0.77)
MARKING = (0.24, 0.24, 0.25)
BODY = {"resistor": (0.07, 0.07, 0.08), "capacitor": (0.63, 0.50, 0.33)}
SIZES = ((10.0, 5.0), (14.0, 7.0), (18.0, 9.0))
DESIGN_SEED = 20261025
MAX_SHIFT = 3.0
MAX_PLACEMENT_ERROR = 0.6
Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class Part:
    """A chip part centred at (cy, cx); ``length`` runs along the terminal axis."""

    cy: float
    cx: float
    length: float
    width: float
    vertical: bool
    kind: str
    body_dy: float = 0.0
    body_dx: float = 0.0
    tint: float = 1.0

    def _rect(self, a0: float, a1: float, c0: float, c1: float) -> Rect:
        """Image rectangle (y0, x0, y1, x1) from offsets along and across the part axis."""
        if self.vertical:
            return (self.cy + a0, self.cx + c0, self.cy + a1, self.cx + c1)
        return (self.cy + c0, self.cx + a0, self.cy + c1, self.cx + a1)

    def _body_rect(self, a0: float, a1: float, c0: float, c1: float) -> Rect:
        """Like ``_rect`` but displaced by the pick-and-place offset of the part body."""
        y0, x0, y1, x1 = self._rect(a0, a1, c0, c1)
        return (y0 + self.body_dy, x0 + self.body_dx, y1 + self.body_dy, x1 + self.body_dx)

    def body(self) -> Rect:
        hl, hw = self.length / 2, self.width / 2
        return self._body_rect(-hl, hl, -hw, hw)

    def caps(self) -> list[Rect]:
        hl, hw, cap = self.length / 2, self.width / 2, 0.22 * self.length
        return [self._body_rect(-hl, -hl + cap, -hw, hw), self._body_rect(hl - cap, hl, -hw, hw)]

    def pads(self) -> list[Rect]:
        hl, hw, cap = self.length / 2, self.width / 2 + 1.0, 0.22 * self.length
        return [self._rect(-hl - 2.5, -hl + cap + 1.0, -hw, hw), self._rect(hl - cap - 1.0, hl + 2.5, -hw, hw)]

    def marking(self) -> Rect:
        """The printed value code on top of a resistor body."""
        hl, hw = self.length * 0.18, self.width * 0.22
        return self._body_rect(-hl, hl, -hw, hw)

    def outline(self) -> tuple[Rect, Rect]:
        hl, hw = self.length / 2 + 4.5, self.width / 2 + 3.0
        return self._rect(-hl, hl, -hw, hw), self._rect(-hl + 1.0, hl - 1.0, -hw + 1.0, hw - 1.0)

    def terminals(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Outer pad edge points and the outward unit direction, where traces leave the part."""
        axis = np.array([1.0, 0.0]) if self.vertical else np.array([0.0, 1.0])
        centre = np.array([self.cy, self.cx])
        reach = self.length / 2 + 2.5
        return [(centre - axis * reach, -axis), (centre + axis * reach, axis)]


def _place_parts(rng: np.random.Generator, size: int) -> list[Part]:
    """One part per chosen placement cell; cells are wide enough that parts never overlap."""
    cells = size // CELL
    chosen = rng.choice(cells * cells, size=int(rng.integers(8, 15)), replace=False)
    parts = []
    for index in chosen:
        row, col = divmod(int(index), cells)
        length, width = SIZES[int(rng.integers(len(SIZES)))]
        parts.append(
            Part(
                cy=(row + 0.5) * CELL + float(rng.uniform(-1.5, 1.5)),
                cx=(col + 0.5) * CELL + float(rng.uniform(-1.5, 1.5)),
                length=length,
                width=width,
                vertical=bool(rng.random() < 0.5),
                kind="resistor" if rng.random() < 0.6 else "capacitor",
            )
        )
    return parts


def _rotate45(direction: np.ndarray, steps: int) -> np.ndarray:
    angle = steps * np.pi / 4
    c, s = np.cos(angle), np.sin(angle)
    return np.array([direction[0] * c - direction[1] * s, direction[0] * s + direction[1] * c])


def _route(rng: np.random.Generator, start: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """A trace leaving a terminal: grid-length segments with 45 or 90 degree turns."""
    points, pos, heading = [start], start.copy(), direction.copy()
    for _ in range(int(rng.integers(2, 5))):
        pos = pos + heading * GRID * int(rng.integers(1, 5))
        points.append(pos.copy())
        heading = _rotate45(heading, int(rng.choice([-2, -1, 1, 2])))
    return np.array(points)


def _shifted(rect: Rect, shift: np.ndarray) -> Rect:
    dy, dx = float(shift[0]), float(shift[1])
    return (rect[0] + dy, rect[1] + dx, rect[2] + dy, rect[3] + dx)


@dataclass(frozen=True)
class Design:
    """The fixed board layout: parts, trace polylines with half widths, and via centres."""

    parts: tuple[Part, ...]
    routes: tuple[tuple[np.ndarray, float], ...]
    vias: tuple[np.ndarray, ...]


@cache
def board_design(size: int = IMAGE_SIZE) -> Design:
    """The single design every board on the line is built to (deterministic)."""
    rng = np.random.default_rng(DESIGN_SEED)
    parts = _place_parts(rng, size)
    routes, vias = [], []
    for part in parts:
        for start, direction in part.terminals():
            if rng.random() < 0.75:
                route = _route(rng, start, direction)
                routes.append((route, float(rng.uniform(1.1, 1.6))))
                if rng.random() < 0.4:
                    vias.append(route[-1])
    return Design(tuple(parts), tuple(routes), tuple(vias))


def _copper_layers(design: Design, shift: np.ndarray, size: int) -> tuple[FloatArray, FloatArray]:
    """Trace and pad coverage of the design registered at ``shift``."""
    shape = (size, size)
    traces, pads = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for part in design.parts:
        for rect in part.pads():
            pads = np.maximum(pads, rect_coverage(shape, *_shifted(rect, shift)))
    for route, half in design.routes:
        traces = np.maximum(traces, stroke_coverage(route + shift, np.full(len(route), half, np.float32), shape))
    return traces, pads


def _bare_board(rng: np.random.Generator, size: int, design: Design, shift: np.ndarray) -> FloatArray:
    shape = (size, size)
    traces, pads = _copper_layers(design, shift, size)
    board = np.empty((size, size, 3), dtype=np.float32)
    board[:] = np.asarray(LAMINATE, dtype=np.float32) * rng.uniform(0.95, 1.05)
    board = blend(board, traces, COPPER_UNDER_MASK)
    board = board * (1.0 + 0.05 * smooth_field(rng, shape, 24.0))[..., None]
    board = board + 0.008 * smooth_field(rng, shape, 0.8)[..., None]
    board = blend(board, pads, PAD)
    for centre in design.vias:
        cy, cx = float(centre[0] + shift[0]), float(centre[1] + shift[1])
        board = blend(board, disk_coverage(shape, cy, cx, 2.6), PAD)
        board = blend(board, disk_coverage(shape, cy, cx, 1.2), HOLE)
    for part in design.parts:
        outer, inner = (_shifted(rect, shift) for rect in part.outline())
        ring = np.clip(rect_coverage(shape, *outer) - rect_coverage(shape, *inner), 0.0, 1.0)
        board = blend(board, ring, SILK)
    return board


def _component(part: Part, size: int) -> Component:
    """Coverage and premultiplied colour of one part, cropped to its bounding box."""
    shape = (size, size)
    y0, x0, y1, x1 = part.body()
    box = (
        max(int(np.floor(y0)), 0),
        max(int(np.floor(x0)), 0),
        min(int(np.ceil(y1)), size),
        min(int(np.ceil(x1)), size),
    )
    crop = (slice(box[0], box[2]), slice(box[1], box[3]))
    alpha = rect_coverage(shape, y0, x0, y1, x1)[crop]
    colour = np.empty((*alpha.shape, 3), dtype=np.float32)
    colour[:] = np.asarray(BODY[part.kind], dtype=np.float32) * part.tint
    for rect in part.caps():
        colour = blend(colour, rect_coverage(shape, *rect)[crop], CAP)
    if part.kind == "resistor":
        colour = blend(colour, rect_coverage(shape, *part.marking())[crop], MARKING)
    return Component(bbox=box, alpha=alpha, premult=(alpha[..., None] * colour).astype(np.float32))


def composite(base: FloatArray, components: tuple[Component, ...], skip: int | None = None) -> FloatArray:
    """Board radiance with every part placed, optionally leaving out part ``skip``."""
    out = base.copy()
    for index, comp in enumerate(components):
        if index == skip:
            continue
        y0, x0, y1, x1 = comp.bbox
        region = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = region * (1.0 - comp.alpha[..., None]) + comp.premult
    return out


def _placed_parts(rng: np.random.Generator, design: Design, shift: np.ndarray) -> list[Part]:
    """Design parts registered at ``shift`` with per-board placement error and lot colour."""
    placed = []
    for part in design.parts:
        error = np.clip(rng.normal(0.0, MAX_PLACEMENT_ERROR / 2, 2), -MAX_PLACEMENT_ERROR, MAX_PLACEMENT_ERROR)
        placed.append(
            replace(
                part,
                cy=part.cy + float(shift[0]),
                cx=part.cx + float(shift[1]),
                body_dy=float(error[0]),
                body_dx=float(error[1]),
                tint=float(rng.uniform(0.9, 1.1)),
            )
        )
    return placed


def render_pcb(rng: np.random.Generator, size: int = IMAGE_SIZE) -> SurfaceRender:
    """One board of the fixed design; see the module docstring for what varies."""
    design = board_design(size)
    shift = rng.uniform(-MAX_SHIFT, MAX_SHIFT, 2)
    base = _bare_board(rng, size, design, shift)
    components = tuple(_component(part, size) for part in _placed_parts(rng, design, shift))
    return SurfaceRender(composite(base, components), 0.0, base=base, components=components)
