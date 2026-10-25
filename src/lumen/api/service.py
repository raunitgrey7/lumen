"""Service state: the loaded bundle, the inspector, metrics and recent history.

The bundle is loaded once at start-up. If it is missing or fails its
checksums the service still starts, reports ``degraded`` on ``/health`` and
answers inspection requests with 503 and the reason, which is easier to
operate than a crash loop.
"""

from __future__ import annotations

import base64
import threading
import time
import uuid
from collections import deque
from datetime import UTC, datetime

import numpy as np
from PIL import Image

from lumen.api.metrics import MetricsRegistry
from lumen.api.schemas import HistoryItem, InspectionOut
from lumen.api.settings import Settings
from lumen.imaging import DecodedImage, encode_png, overlay
from lumen.inspection import BundleError, Inspection, Inspector, ModelBundle


class ServiceUnavailableError(RuntimeError):
    """No usable model bundle is loaded."""


def overlay_image(decoded: DecodedImage, result: Inspection) -> np.ndarray:
    boxes = [(r.y0, r.x0, r.y1, r.x1) for r in result.regions]
    return overlay(decoded.pixels, result.anomaly_map, result.pixel_threshold, boxes)


class Services:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.metrics = MetricsRegistry()
        self.started_at = time.time()
        self.history: deque[HistoryItem] = deque(maxlen=settings.history_size)
        self.lock = threading.Lock()
        self.bundle: ModelBundle | None = None
        self.load_error: str | None = None
        try:
            self.bundle = ModelBundle.load(settings.bundle_dir, threads=settings.threads)
        except (BundleError, OSError, KeyError, ValueError) as exc:
            self.load_error = str(exc)
        if self.bundle is not None:
            self.metrics.model_info.set(
                1, backbone=self.bundle.manifest["backbone"], created_at=self.bundle.manifest["created_at"]
            )

    @property
    def inspector(self) -> Inspector:
        if self.bundle is None:
            raise ServiceUnavailableError(self.load_error or "model bundle not loaded")
        return Inspector(self.bundle)

    def inspect(
        self, decoded: DecodedImage, filename: str | None, surface: str | None, detector: str, with_overlay: bool
    ) -> tuple[InspectionOut, np.ndarray]:
        """Inspect a decoded image; returns the response model and the overlay pixels."""
        result = self.inspector.inspect(decoded.pixels, surface, detector)
        pixels = overlay_image(decoded, result)
        out = InspectionOut.model_validate(
            {
                "id": uuid.uuid4().hex[:12],
                "filename": filename,
                "surface": result.surface,
                "surface_source": result.surface_source,
                "surface_known": result.surface_known,
                "route_distance": result.route_distance,
                "detector": detector,
                "verdict": result.verdict,
                "score": result.score,
                "threshold": result.threshold,
                "pixel_threshold": result.pixel_threshold,
                "regions": [vars(r) for r in result.regions],
                "latency_ms": round(result.latency_ms, 3),
                "image": {
                    "original_width": decoded.original_size[0],
                    "original_height": decoded.original_size[1],
                    "format": decoded.source_format,
                    "resized": decoded.resized,
                },
                "overlay_png_base64": base64.b64encode(encode_png(pixels)).decode() if with_overlay else None,
            }
        )
        self._record(out, pixels, result)
        return out, pixels

    def _record(self, out: InspectionOut, pixels: np.ndarray, result: Inspection) -> None:
        thumbnail = np.asarray(Image.fromarray(pixels).resize((128, 128), Image.Resampling.BILINEAR))
        item = HistoryItem(
            id=out.id,
            at=datetime.now(UTC).isoformat(timespec="seconds"),
            filename=out.filename,
            surface=out.surface,
            detector=out.detector,
            verdict=out.verdict,
            score=out.score,
            threshold=out.threshold,
            thumbnail_png_base64=base64.b64encode(encode_png(thumbnail)).decode(),
        )
        with self.metrics.lock:
            self.metrics.inspections.inc(surface=out.surface, detector=out.detector, verdict=out.verdict)
            self.metrics.inspection_seconds.observe(result.latency_ms / 1000.0, detector=out.detector)
            if not out.surface_known:
                self.metrics.unknown_surface.inc()
        with self.lock:
            self.history.appendleft(item)
