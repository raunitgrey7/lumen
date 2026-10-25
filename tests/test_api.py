"""HTTP API tests through FastAPI's TestClient against a tiny real bundle."""

from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen.api.app import create_app
from lumen.api.logging import JsonFormatter, request_id_var
from lumen.api.settings import Settings


def _sample(client: TestClient, surface: str = "metal", defect: str | None = "scratch", seed: int = 3) -> bytes:
    params = {"seed": seed} | ({"defect": defect} if defect else {})
    response = client.get(f"/v1/samples/{surface}", params=params)
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    return response.content


def _post(client: TestClient, data: bytes, **form: str) -> object:
    return client.post("/v1/inspect", files={"file": ("part.png", data, "image/png")}, data=form)


def test_health_reports_the_loaded_bundle(client: TestClient):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["bundle_loaded"] and body["backbone"] == "resnet18-random-init"


def test_inspect_returns_verdict_score_regions_and_overlay(client: TestClient):
    response = _post(client, _sample(client), surface="metal", detector="patchcore")
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"] in {"good", "defect"} and body["surface"] == "metal" and body["surface_source"] == "given"
    assert (body["verdict"] == "defect") == (body["score"] > body["threshold"])
    overlay = Image.open(io.BytesIO(base64.b64decode(body["overlay_png_base64"])))
    assert overlay.size == (256, 256) and isinstance(body["regions"], list)
    assert response.headers["x-request-id"]


@pytest.mark.parametrize("detector", ["classical", "cnn"])
def test_every_detector_is_served(client: TestClient, detector: str):
    body = _post(client, _sample(client, "wood", "stain"), detector=detector, overlay="false").json()
    assert body["detector"] == detector and body["overlay_png_base64"] is None and body["surface_source"] == "router"


def test_overlay_endpoint_returns_png_with_verdict_headers(client: TestClient):
    files = {"file": ("p.png", _sample(client, "pcb", "missing_component"), "image/png")}
    response = client.post("/v1/inspect/overlay", files=files)
    assert response.status_code == 200 and response.content.startswith(b"\x89PNG")
    score, threshold = float(response.headers["x-lumen-score"]), float(response.headers["x-lumen-threshold"])
    assert (response.headers["x-lumen-verdict"] == "defect") == (score > threshold)
    assert response.headers["x-lumen-surface"] == "pcb"


def test_batch_reports_partial_failures(client: TestClient):
    files = [
        ("files", ("a.png", _sample(client, "metal", None), "image/png")),
        ("files", ("b.txt", b"not an image at all", "text/plain")),
        ("files", ("c.png", _sample(client, "fabric", "crack"), "image/png")),
    ]
    body = client.post("/v1/inspect/batch", files=files, data={"detector": "classical"}).json()
    summary = body["summary"]
    assert (summary["received"], summary["inspected"], summary["rejected"]) == (3, 2, 1)
    assert summary["good"] + summary["defect"] == 2 and len(body["results"]) == 2
    assert body["rejected"][0]["filename"] == "b.txt"


def test_limits_reject_large_uploads_and_batches(settings: Settings):
    tight = Settings(**{**vars(settings), "max_upload_bytes": 1000, "max_batch": 2})
    with TestClient(create_app(tight)) as client:
        assert _post(client, _sample(client)).status_code == 413
        files = [("files", (f"{i}.png", b"x", "image/png")) for i in range(3)]
        assert client.post("/v1/inspect/batch", files=files).status_code == 413
        assert "lumen_rejected_uploads_total" in client.get("/metrics").text


@pytest.mark.parametrize(
    ("form", "payload"),
    [({}, b"garbage bytes"), ({"surface": "glass"}, None), ({"detector": "magic"}, None), ({"overlay": "maybe"}, None)],
)
def test_invalid_requests_get_422(client: TestClient, form: dict[str, str], payload: bytes | None):
    response = _post(client, payload if payload is not None else _sample(client), **form)
    assert response.status_code == 422


def test_samples_validate_defect_and_surface(client: TestClient):
    assert client.get("/v1/samples/metal", params={"defect": "missing_component"}).status_code == 422
    assert client.get("/v1/samples/glass").status_code == 422
    assert client.get("/v1/samples/pcb", params={"seed": -1}).status_code == 422
    assert _sample(client, "pcb", None, 5) == _sample(client, "pcb", None, 5)


def test_history_and_models(client: TestClient):
    _post(client, _sample(client, "wood", "dent"))
    history = client.get("/v1/history", params={"limit": 1}).json()
    assert len(history) == 1 and base64.b64decode(history[0]["thumbnail_png_base64"]).startswith(b"\x89PNG")
    models = client.get("/v1/models").json()
    assert set(models["thresholds"]) == {
        f"{d}/{s}" for d in ("classical", "patchcore", "cnn") for s in ("metal", "fabric", "wood", "pcb")
    }


def test_metrics_exposition_counts_inspections(client: TestClient):
    _post(client, _sample(client, "metal", None), surface="metal")
    text = client.get("/metrics").text
    assert "# TYPE lumen_inspections_total counter" in text
    assert 'lumen_inspections_total{detector="patchcore",surface="metal",verdict=' in text
    assert 'lumen_model_info{backbone="resnet18-random-init"' in text
    assert 'lumen_http_requests_total{method="POST",path="/v1/inspect",status="200"}' in text


def test_api_key_is_enforced_when_configured(settings: Settings):
    with TestClient(create_app(Settings(**{**vars(settings), "api_key": "s3cret"}))) as client:
        assert client.get("/v1/models").status_code == 401
        assert client.get("/v1/models", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/v1/models", headers={"X-API-Key": "s3cret"}).status_code == 200
        assert client.get("/health").status_code == 200 and client.get("/metrics").status_code == 200


def test_request_ids_are_echoed_only_when_safe(client: TestClient):
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == "abc-123"
    unsafe = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"}).headers["x-request-id"]
    assert unsafe != "bad id\nwith newline" and len(unsafe) == 32


def test_degraded_service_without_a_bundle(tmp_path: Path):
    with TestClient(create_app(Settings(bundle_dir=tmp_path / "missing", log_level="WARNING"))) as client:
        health = client.get("/health").json()
        assert health["status"] == "degraded" and "no model bundle" in health["error"]
        response = client.post("/v1/inspect", files={"file": ("p.png", _sample(client), "image/png")})
        assert response.status_code == 503 and "no model bundle" in response.json()["detail"]
        assert client.get("/v1/models").status_code == 503


def test_dashboard_and_static_files_are_served(client: TestClient):
    page = client.get("/")
    assert page.status_code == 200 and "lumen" in page.text and "/static/app.js" in page.text
    assert client.get("/static/app.js").status_code == 200 and client.get("/static/style.css").status_code == 200


def test_json_log_lines_carry_the_request_id():
    token = request_id_var.set("req-42")
    try:
        record = logging.LogRecord("lumen.http", logging.INFO, __file__, 1, "request", None, None)
        record.status = 200
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert line["request_id"] == "req-42" and line["status"] == 200 and line["message"] == "request"


def test_serving_path_never_imports_torch():
    import subprocess
    import sys

    code = "import sys, lumen.cli, lumen.api.app, lumen.inspection; sys.exit(int('torch' in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_unexpected_errors_become_json_with_the_request_id(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    def explode(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("lumen.api.service.Services.inspect", explode)
    no_raise = TestClient(client.app, raise_server_exceptions=False)
    response = no_raise.post(
        "/v1/inspect", files={"file": ("p.png", _sample(client), "image/png")}, headers={"X-Request-ID": "trace-7"}
    )
    assert response.status_code == 500 and response.headers["x-request-id"] == "trace-7"
    assert response.json() == {"detail": "internal error", "request_id": "trace-7"}
    assert "boom" not in response.text
    assert 'path="/v1/inspect",status="500"' in client.get("/metrics").text
