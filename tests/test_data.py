"""Generator tests: noise statistics, rasterisation, texture physics, exact masks, camera, splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lumen import SURFACES
from lumen.data import camera
from lumen.data.dataset import DatasetConfig, generate_split, load_split, render_sample, sample_key, split_plan
from lumen.data.defects import DEFECTS_BY_SURFACE, apply_defect
from lumen.data.noise import anisotropic_field, power_law_field, smooth_noise_1d, standardize
from lumen.data.pcb import board_design, render_pcb
from lumen.data.raster import disk_coverage, rect_coverage, stroke_coverage
from lumen.data.textures import render_fabric, render_metal, render_wood

PAIRS = [(s, d) for s in SURFACES for d in DEFECTS_BY_SURFACE[s]]


def _autocorr(field: np.ndarray, dy: int, dx: int) -> float:
    a = field[: field.shape[0] - dy, : field.shape[1] - dx]
    b = field[dy:, dx:]
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def test_standardize_gives_zero_mean_unit_std_and_handles_constants(rng):
    z = standardize(rng.normal(3.0, 7.0, (64, 64)).astype(np.float32))
    assert abs(float(z.mean())) < 1e-5 and abs(float(z.std()) - 1.0) < 1e-4
    assert np.all(standardize(np.full((8, 8), 2.0, np.float32)) == 0.0)


def test_anisotropic_field_is_correlated_along_its_direction(rng):
    field = anisotropic_field(rng, (128, 128), sigma_along=20.0, sigma_across=0.8, angle=0.0)
    assert _autocorr(field, 0, 6) > 0.8
    assert _autocorr(field, 6, 0) < 0.1


def test_power_law_field_steeper_spectrum_is_smoother(rng):
    rough = power_law_field(np.random.default_rng(1), (128, 128), beta=1.5)
    smooth = power_law_field(np.random.default_rng(1), (128, 128), beta=4.0)
    assert _autocorr(smooth, 0, 2) > _autocorr(rough, 0, 2)


def test_smooth_noise_1d_is_standardised(rng):
    noise = smooth_noise_1d(rng, 500, 10.0)
    assert noise.shape == (500,) and abs(float(noise.std()) - 1.0) < 1e-4


@given(y0=st.floats(0, 100), x0=st.floats(0, 100), h=st.floats(0.5, 100), w=st.floats(0.5, 100))
@settings(max_examples=60, deadline=None)
def test_rect_coverage_integrates_to_the_exact_area(y0, x0, h, w):
    coverage = rect_coverage((256, 256), y0, x0, y0 + h, x0 + w)
    assert coverage.min() >= 0.0 and coverage.max() <= 1.0
    assert coverage.sum() == pytest.approx(h * w, rel=1e-4, abs=1e-3)


def test_stroke_and_disk_coverage_are_local_and_sized():
    points = np.array([[50.0, 20.0], [50.0, 120.0]])
    coverage = stroke_coverage(points, np.array([1.5, 1.5], np.float32), (256, 256))
    assert coverage[:40].sum() == 0.0 and coverage[60:].sum() == 0.0
    assert coverage.sum() == pytest.approx(100 * 3.0 + np.pi * 1.5**2, rel=0.05)
    disk = disk_coverage((64, 64), 32.0, 32.0, 10.0)
    assert disk.sum() == pytest.approx(np.pi * 100.0, rel=0.02)


def test_brushed_metal_streaks_follow_the_brushing_direction():
    radiance = render_metal(np.random.default_rng(3)).radiance.mean(axis=-1)
    assert _autocorr(radiance, 0, 4) > _autocorr(radiance, 4, 0) + 0.3


def test_fabric_weave_has_its_thread_pitch():
    lum = render_fabric(np.random.default_rng(4)).radiance.mean(axis=-1)
    spectrum = np.abs(np.fft.rfft(lum - lum.mean(), axis=1)).mean(axis=0)
    peak_period = 256 / (np.argmax(spectrum[5:]) + 5)
    assert 7.5 < peak_period < 9.5 or 15.0 < peak_period < 19.0


def test_wood_rings_run_along_the_grain():
    render = render_wood(np.random.default_rng(5))
    lum = render.radiance.mean(axis=-1)
    assert abs(render.orientation) < 0.2
    assert _autocorr(lum, 0, 4) > _autocorr(lum, 4, 0)


def test_pcb_is_one_design_with_registration_shift():
    a, b = render_pcb(np.random.default_rng(1)), render_pcb(np.random.default_rng(2))
    assert len(a.components) == len(b.components) == len(board_design().parts)
    green = a.radiance[..., 1] > a.radiance[..., 0]
    assert green.mean() > 0.8
    offsets = [np.subtract(ca.bbox, cb.bbox) for ca, cb in zip(a.components, b.components, strict=True)]
    assert max(np.abs(o).max() for o in offsets) <= 8


@pytest.mark.parametrize(("surface", "defect"), PAIRS)
def test_defect_changes_only_masked_pixels(surface, defect):
    key = (17, 2, SURFACES.index(surface), 1, 3)
    good, bad = render_sample(surface, None, key), render_sample(surface, defect, key)
    assert bad.mask.any() and not good.mask.any()
    assert np.array_equal(good.image[~bad.mask], bad.image[~bad.mask])
    assert np.abs(good.image[bad.mask].astype(int) - bad.image[bad.mask]).mean() > 0.5
    assert 0.0 <= bad.severity <= 1.0


@given(seed=st.integers(0, 10_000), pair=st.sampled_from(PAIRS))
@settings(max_examples=25, deadline=None)
def test_mask_exactness_holds_for_any_seed(seed, pair):
    surface, defect = pair
    key = (seed, 2, SURFACES.index(surface), 1, 0)
    good, bad = render_sample(surface, None, key), render_sample(surface, defect, key)
    assert bad.mask.any()
    assert np.array_equal(good.image[~bad.mask], bad.image[~bad.mask])


@pytest.mark.parametrize(("surface", "defect"), [("metal", "missing_component"), ("pcb", "dent"), ("fabric", "dent")])
def test_inapplicable_defects_are_rejected(surface, defect):
    render = {"metal": render_metal, "pcb": render_pcb, "fabric": render_fabric}[surface](np.random.default_rng(0))
    with pytest.raises(ValueError, match="does not apply"):
        apply_defect(defect, surface, render, np.random.default_rng(0))


def test_missing_component_mask_is_the_part_footprint():
    render = render_pcb(np.random.default_rng(8))
    radiance, mask, severity = apply_defect("missing_component", "pcb", render, np.random.default_rng(1))
    areas = [int((c.alpha > 0).sum()) for c in render.components]
    assert int(mask.sum()) in areas and 0.2 < severity <= 1.0
    assert np.array_equal(radiance[~mask], render.radiance[~mask])


def test_unknown_surface_is_rejected():
    with pytest.raises(ValueError, match="unknown surface"):
        render_sample("glass", None, (1, 2, 3))


def test_camera_model_is_pointwise(rng):
    cam = camera.draw_camera(np.random.default_rng(2), 32)
    radiance = rng.uniform(0.2, 0.8, (32, 32, 3)).astype(np.float32)
    changed = radiance.copy()
    changed[10, 12] += 0.3
    diff = camera.expose(radiance, cam) != camera.expose(changed, cam)
    assert diff.any() and not diff[np.arange(32) != 10].any()
    assert not np.delete(diff[10], 12, axis=0).any()


def test_sensor_noise_grows_with_signal():
    cam = camera.draw_camera(np.random.default_rng(3), 128)
    flat = np.ones((128, 128), np.float32)
    dark = camera.expose(np.full((128, 128, 3), 0.1, np.float32), camera.CameraDraw(flat, cam.noise, 4e-3, 0.004))
    bright = camera.expose(np.full((128, 128, 3), 0.8, np.float32), camera.CameraDraw(flat, cam.noise, 4e-3, 0.004))
    assert bright.astype(float).std() > 1.5 * dark.astype(float).std()


def test_shifts_change_images_as_documented():
    image = render_sample("metal", None, (1, 1, 0, 0, 0)).image
    assert camera.exposure(image, 0.7).mean() < 0.75 * image.mean()
    ramp = camera.gradient(image, 0.3).astype(float)
    assert ramp[:, :32].mean() > ramp[:, -32:].mean() * 1.4
    detail = lambda img: np.abs(np.diff(img.astype(float), axis=0)).mean()  # noqa: E731
    assert detail(camera.blur(image, 2.0)) < 0.6 * detail(image)
    assert set(camera.SHIFTS) == {"exposure_0.7", "exposure_1.3", "gradient_0.3", "blur_1.0", "blur_2.0"}


def test_same_key_same_sample_and_different_keys_differ():
    a = render_sample("wood", "crack", (3, 2, 2, 4, 9))
    b = render_sample("wood", "crack", (3, 2, 2, 4, 9))
    c = render_sample("wood", "crack", (3, 2, 2, 4, 10))
    assert np.array_equal(a.image, b.image) and np.array_equal(a.mask, b.mask) and a.severity == b.severity
    assert not np.array_equal(a.image, c.image)


def test_demo_samples_are_twins():
    good, bad = (
        render_sample("fabric", None, sample_key("fabric", 4)),
        render_sample("fabric", "stain", sample_key("fabric", 4)),
    )
    assert np.array_equal(good.image[~bad.mask], bad.image[~bad.mask])


def test_split_plan_counts_and_disjoint_keys():
    config = DatasetConfig(n_train=3, n_val=2, n_test_good=2, n_test_defect=1)
    test_plan = split_plan(config, "test")
    assert len(split_plan(config, "train")) == 12
    assert len(test_plan) == 4 * 2 + sum(len(d) for d in DEFECTS_BY_SURFACE.values())
    keys = {k for name in ("train", "val", "test", "sup") for _, _, k in split_plan(config, name)}
    total = sum(len(split_plan(config, name)) for name in ("train", "val", "test", "sup"))
    assert len(keys) == total


def test_generation_is_identical_across_worker_counts():
    config = DatasetConfig(seed=9, n_test_good=8, n_test_defect=2)
    serial, parallel = generate_split(config, "test", workers=1), generate_split(config, "test", workers=2)
    assert np.array_equal(serial.images, parallel.images) and np.array_equal(serial.masks, parallel.masks)
    assert serial.labels.sum() == 2 * 15


def test_cache_round_trip_and_tamper_detection(tmp_path: Path):
    config = DatasetConfig(seed=4, n_train=2)
    first = load_split(config, "train", tmp_path, workers=1)
    cached = next(tmp_path.glob("train-*.npz"))
    second = load_split(config, "train", tmp_path, workers=1)
    assert np.array_equal(first.images, second.images) and np.array_equal(first.masks, second.masks)
    cached.write_bytes(cached.read_bytes()[:-10] + b"0123456789")
    third = load_split(config, "train", tmp_path, workers=1)
    assert np.array_equal(first.images, third.images)
