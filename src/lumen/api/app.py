"""Application factory: routes, middleware, error handling and the dashboard.

``/health`` and ``/metrics`` stay open for probes and scrapers; every
``/v1`` route requires ``X-API-Key`` when ``APP_API_KEY`` is set. Uploads
are read with a hard byte limit before decoding, and inspection runs in the
thread pool so a slow image never blocks the event loop.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from lumen.api.auth import require_api_key
from lumen.api.logging import configure_logging, request_logging_middleware
from lumen.api.schemas import (
    BatchOut,
    BatchSummary,
    DefectName,
    Detector,
    HistoryItem,
    InspectionOut,
    ModelsOut,
    RejectedUpload,
    ServiceHealth,
    SurfaceChoice,
    SurfaceName,
)
from lumen.api.service import Services, ServiceUnavailableError
from lumen.api.settings import Settings
from lumen.data.dataset import render_sample, sample_key
from lumen.data.defects import DEFECTS_BY_SURFACE
from lumen.imaging import ImageRejectedError, decode_image, encode_png

STATIC_DIR = Path(__file__).parent / "static"


def _version() -> str:
    try:
        return package_version("lumen")
    except PackageNotFoundError:
        return "0.0.0"


def _services(request: Request) -> Services:
    return request.app.state.services


async def _read_upload(upload: UploadFile, services: Services) -> bytes:
    limit = services.settings.max_upload_bytes
    data = await upload.read(limit + 1)
    if len(data) > limit:
        services.metrics.rejected.inc(reason="too_large")
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"upload exceeds {limit} bytes")
    return data


async def _inspect_upload(
    upload: UploadFile, services: Services, surface: SurfaceChoice, detector: Detector, with_overlay: bool
) -> tuple[InspectionOut, np.ndarray]:
    """Read, validate, decode and inspect one upload; returns the result and the overlay pixels."""
    data = await _read_upload(upload, services)
    try:
        decoded = await run_in_threadpool(decode_image, data)
    except ImageRejectedError as exc:
        services.metrics.rejected.inc(reason="invalid_image")
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    chosen = None if surface == "auto" else surface
    try:
        return await run_in_threadpool(services.inspect, decoded, upload.filename, chosen, detector, with_overlay)
    except ServiceUnavailableError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


def register_inspection_routes(app: FastAPI) -> None:
    guard = [Depends(require_api_key)]

    @app.post("/v1/inspect", response_model=InspectionOut, dependencies=guard)
    async def inspect(
        request: Request,
        file: UploadFile = File(...),
        surface: SurfaceChoice = Form("auto"),
        detector: Detector = Form("patchcore"),
        overlay: bool = Form(True),
    ) -> InspectionOut:
        result, _ = await _inspect_upload(file, _services(request), surface, detector, overlay)
        return result

    @app.post("/v1/inspect/overlay", dependencies=guard, responses={200: {"content": {"image/png": {}}}})
    async def inspect_overlay(
        request: Request,
        file: UploadFile = File(...),
        surface: SurfaceChoice = Form("auto"),
        detector: Detector = Form("patchcore"),
    ) -> Response:
        result, pixels = await _inspect_upload(file, _services(request), surface, detector, False)
        headers = {
            "X-Lumen-Verdict": result.verdict,
            "X-Lumen-Score": f"{result.score:.4f}",
            "X-Lumen-Threshold": f"{result.threshold:.4f}",
            "X-Lumen-Surface": result.surface,
        }
        return Response(encode_png(pixels), media_type="image/png", headers=headers)

    @app.post("/v1/inspect/batch", response_model=BatchOut, dependencies=guard)
    async def inspect_batch(
        request: Request,
        files: list[UploadFile] = File(...),
        surface: SurfaceChoice = Form("auto"),
        detector: Detector = Form("patchcore"),
        overlay: bool = Form(False),
    ) -> BatchOut:
        services = _services(request)
        if len(files) > services.settings.max_batch:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE, f"at most {services.settings.max_batch} files per batch"
            )
        results, rejected = [], []
        for upload in files:
            try:
                results.append((await _inspect_upload(upload, services, surface, detector, overlay))[0])
            except HTTPException as exc:
                if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
                    raise
                rejected.append(RejectedUpload(filename=upload.filename, error=str(exc.detail)))
        defects = sum(r.verdict == "defect" for r in results)
        summary = BatchSummary(
            received=len(files),
            inspected=len(results),
            good=len(results) - defects,
            defect=defects,
            rejected=len(rejected),
        )
        return BatchOut(results=results, rejected=rejected, summary=summary)


def register_info_routes(app: FastAPI) -> None:
    guard = [Depends(require_api_key)]

    @app.get("/v1/models", response_model=ModelsOut, dependencies=guard)
    def models(request: Request) -> ModelsOut:
        bundle = _services(request).bundle
        if bundle is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, _services(request).load_error or "no bundle")
        m = bundle.manifest
        thresholds = {
            key: {"image": cal.image_threshold, "pixel": cal.pixel_threshold}
            for key, cal in bundle.calibrations.items()
        }
        return ModelsOut.model_validate(
            {
                "backbone": m["backbone"],
                "created_at": m["created_at"],
                "image_size": m["image_size"],
                "surfaces": m["surfaces"],
                "detectors": m["detectors"],
                "thresholds": thresholds,
                "files": m["files"],
            }
        )

    @app.get("/v1/history", response_model=list[HistoryItem], dependencies=guard)
    def history(request: Request, limit: int = Query(12, ge=1, le=100)) -> list[HistoryItem]:
        services = _services(request)
        with services.lock:
            return list(services.history)[:limit]

    @app.get("/v1/samples/{surface}", dependencies=guard, responses={200: {"content": {"image/png": {}}}})
    def sample(
        surface: SurfaceName, defect: DefectName | None = None, seed: int = Query(0, ge=0, le=1_000_000)
    ) -> Response:
        """A generated sample (not from any training split) for trying the service."""
        if defect is not None and defect not in DEFECTS_BY_SURFACE[surface]:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"{defect} does not occur on {surface}")
        smp = render_sample(surface, defect, sample_key(surface, seed))
        headers = {"X-Lumen-Defect": defect or "none", "X-Lumen-Severity": f"{smp.severity:.3f}"}
        return Response(encode_png(smp.image), media_type="image/png", headers=headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application; pass ``settings`` explicitly in tests."""
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = Services(settings)
        yield

    app = FastAPI(title="lumen", version=_version(), lifespan=lifespan)
    app.state.settings = settings
    app.middleware("http")(_metrics_middleware)
    app.middleware("http")(request_logging_middleware)
    register_inspection_routes(app)
    register_info_routes(app)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/health", response_model=ServiceHealth)
    def health(request: Request) -> ServiceHealth:
        services = _services(request)
        bundle = services.bundle
        return ServiceHealth(
            status="ok" if bundle is not None else "degraded",
            version=app.version,
            bundle_loaded=bundle is not None,
            backbone=None if bundle is None else bundle.manifest["backbone"],
            uptime_s=round(time.time() - services.started_at, 3),
            error=services.load_error,
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(request: Request) -> PlainTextResponse:
        return PlainTextResponse(
            _services(request).metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8"
        )

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


async def _metrics_middleware(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Count and time requests by route template so ids in paths do not explode the label set."""
    start = time.perf_counter()
    response = await call_next(request)
    services: Services | None = getattr(request.app.state, "services", None)
    if services is not None:
        route = request.scope.get("route")
        template = getattr(route, "path", "unmatched")
        with services.metrics.lock:
            services.metrics.http_requests.inc(method=request.method, path=template, status=str(response.status_code))
            services.metrics.http_duration.observe(time.perf_counter() - start, method=request.method, path=template)
    return response


def build_app() -> FastAPI:
    """Factory for ``uvicorn --factory``."""
    return create_app()
