"""Bundle verification, inspection results and region extraction."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from lumen.data.dataset import Split
from lumen.inspection import BundleError, Inspector, ModelBundle, find_regions


def test_bundle_loads_and_verifies(bundle_dir: Path):
    bundle = ModelBundle.load(bundle_dir)
    assert bundle.surfaces == ("metal", "fabric", "wood", "pcb")
    assert set(bundle.detectors) == {"classical", "patchcore", "cnn"}
    assert bundle.manifest["backbone"] == "resnet18-random-init"
    assert len(bundle.calibrations) == 12


def test_tampered_bundle_is_refused(bundle_dir: Path, tmp_path: Path):
    copy = tmp_path / "bundle"
    shutil.copytree(bundle_dir, copy)
    model = copy / "patchcore_metal.onnx"
    model.write_bytes(model.read_bytes()[:-4] + b"\x00\x00\x00\x00")
    with pytest.raises(BundleError, match=r"patchcore_metal\.onnx"):
        ModelBundle.load(copy)
    (copy / "manifest.json").unlink()
    with pytest.raises(BundleError, match="no model bundle"):
        ModelBundle.load(copy)


@pytest.mark.parametrize("detector", ["patchcore", "classical", "cnn"])
def test_inspection_is_consistent_with_its_threshold(bundle_dir: Path, tiny_test: Split, detector: str):
    inspector = Inspector(ModelBundle.load(bundle_dir))
    image = tiny_test.images[tiny_test.where("wood", "stain")[0]]
    result = inspector.inspect(image, "wood", detector)
    assert result.anomaly_map.shape == (256, 256)
    assert result.score == pytest.approx(float(result.anomaly_map.max()))
    assert (result.verdict == "defect") == (result.score > result.threshold)
    assert result.surface_source == "given" and result.latency_ms > 0


def test_router_is_used_when_no_surface_is_given(bundle_dir: Path, tiny_test: Split):
    inspector = Inspector(ModelBundle.load(bundle_dir))
    index = tiny_test.where("pcb", "good")[0]
    result = inspector.inspect(tiny_test.images[index])
    assert result.surface_source == "router" and result.route_distance is not None


def test_inspection_is_deterministic(bundle_dir: Path, tiny_test: Split):
    inspector = Inspector(ModelBundle.load(bundle_dir))
    a = inspector.inspect(tiny_test.images[0], "metal")
    b = inspector.inspect(tiny_test.images[0], "metal")
    assert a.score == b.score and np.array_equal(a.anomaly_map, b.anomaly_map)


def test_unknown_surface_and_detector_are_rejected(bundle_dir: Path, tiny_test: Split):
    inspector = Inspector(ModelBundle.load(bundle_dir))
    with pytest.raises(ValueError, match="surface"):
        inspector.inspect(tiny_test.images[0], "glass")
    with pytest.raises(ValueError, match="detector"):
        inspector.inspect(tiny_test.images[0], "metal", "magic")


def test_find_regions_orders_by_peak_and_drops_specks():
    z = np.zeros((64, 64), np.float32)
    z[5:15, 5:15] = 3.0
    z[30:40, 30:42] = 9.0
    z[60, 60] = 50.0
    regions = find_regions(z, 1.0)
    assert [(r.y0, r.x0, r.y1, r.x1) for r in regions] == [(30, 30, 40, 42), (5, 5, 15, 15)]
    assert regions[0].area == 120 and regions[0].peak == 9.0


def test_bundle_of_another_format_is_refused(bundle_dir: Path, tmp_path: Path):
    import json

    copy = tmp_path / "old"
    shutil.copytree(bundle_dir, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["format"] = 1
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="format 1"):
        ModelBundle.load(copy)
