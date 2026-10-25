"""Array aliases and the records shared by the generator, models and benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
ByteImage = NDArray[np.uint8]
BoolMask = NDArray[np.bool_]

IMAGE_SIZE = 256


@dataclass(frozen=True)
class Component:
    """A two-terminal surface-mount part on the PCB surface.

    ``alpha`` and ``premult`` are the part's coverage and premultiplied colour
    inside ``bbox`` (y0, x0, y1, x1). Parts never overlap, so removing one is
    an exact local recomposition, which is what the missing-component defect
    relies on for its pixel mask.
    """

    bbox: tuple[int, int, int, int]
    alpha: FloatArray
    premult: FloatArray


@dataclass(frozen=True)
class SurfaceRender:
    """Linear radiance of a nominal surface before the camera model.

    ``orientation`` is the dominant direction in radians (brushing direction,
    grain, warp); defects such as wood checks follow it. ``base`` and
    ``components`` are set only for the PCB surface.
    """

    radiance: FloatArray
    orientation: float
    base: FloatArray | None = None
    components: tuple[Component, ...] = ()


@dataclass
class Sample:
    """One rendered image with its exact defect mask and generation metadata."""

    image: ByteImage
    mask: BoolMask
    surface: str
    defect: str | None
    severity: float
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> int:
        return 0 if self.defect is None else 1
