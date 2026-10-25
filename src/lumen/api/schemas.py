"""Typed request and response models of the inspection API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Detector = Literal["patchcore", "classical", "cnn"]
SurfaceName = Literal["metal", "fabric", "wood", "pcb"]
SurfaceChoice = Literal["auto", "metal", "fabric", "wood", "pcb"]
DefectName = Literal["scratch", "dent", "stain", "crack", "missing_component"]


class RegionOut(BaseModel):
    """A connected region of the thresholded anomaly map, in 256 x 256 working coordinates."""

    y0: int
    x0: int
    y1: int
    x1: int
    area: int = Field(description="pixels above the pixel threshold")
    peak: float = Field(description="highest calibrated score inside the region")


class ImageInfo(BaseModel):
    original_width: int
    original_height: int
    format: str
    resized: bool


class InspectionOut(BaseModel):
    id: str
    filename: str | None = None
    surface: SurfaceName
    surface_source: Literal["given", "router"]
    surface_known: bool = Field(description="false when the router found no surface close enough")
    route_distance: float | None = None
    detector: Detector
    verdict: Literal["good", "defect"]
    score: float = Field(description="image score: maximum of the calibrated anomaly map (z units)")
    threshold: float = Field(description="image threshold fitted on nominal validation images (1 percent FPR)")
    pixel_threshold: float
    regions: list[RegionOut]
    latency_ms: float
    image: ImageInfo
    overlay_png_base64: str | None = None


class RejectedUpload(BaseModel):
    filename: str | None
    error: str


class BatchSummary(BaseModel):
    received: int
    inspected: int
    good: int
    defect: int
    rejected: int


class BatchOut(BaseModel):
    results: list[InspectionOut]
    rejected: list[RejectedUpload]
    summary: BatchSummary


class HistoryItem(BaseModel):
    id: str
    at: str
    filename: str | None
    surface: SurfaceName
    detector: Detector
    verdict: Literal["good", "defect"]
    score: float
    threshold: float
    thumbnail_png_base64: str


class ThresholdOut(BaseModel):
    image: float
    pixel: float


class ModelsOut(BaseModel):
    backbone: str
    created_at: str
    image_size: int
    surfaces: list[str]
    detectors: list[str]
    thresholds: dict[str, ThresholdOut] = Field(description="keyed '<detector>/<surface>'")
    files: dict[str, str]


class ServiceHealth(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    bundle_loaded: bool
    backbone: str | None
    uptime_s: float
    error: str | None = None
