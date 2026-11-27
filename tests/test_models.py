"""Model tests: features, classical density, PatchCore, CNN, calibration, router, export, weights."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from lumen.data import camera
from lumen.data.dataset import Split, render_sample
from lumen.features.texture import N_FEATURES, gabor_energy, lbp_riu2, patch_features, patch_pool
from lumen.models import backbone
from lumen.models.calibration import (
    BorderCalibration,
    Calibration,
    border_distance,
    load_calibrations,
    save_calibrations,
)
from lumen.models.classical import ClassicalDetector, GaussianPatchModel, ledoit_wolf
from lumen.models.cnn import (
    CNNScorer,
    DefectCNN,
    TrainConfig,
    balance_defect_types,
    cell_labels,
    sample_crops,
    train_cnn,
)
from lumen.models.export import export_onnx
from lumen.models.heatmap import smooth, upsample_grid
from lumen.models.patchcore import BANK_CHUNK, PatchCoreScorer, PatchEmbedder, greedy_coreset
from lumen.models.router import SurfaceRouter
from lumen.models.runtime import OnnxDetector
from lumen.models.torch_maps import MapHead, run_batched


@given(seed=st.integers(0, 1000))
@settings(max_examples=20, deadline=None)
def test_lbp_is_invariant_to_strictly_increasing_intensity_maps(seed):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (40, 40)).astype(np.uint8)
    lut = np.sort(rng.choice(np.arange(1000), 256, replace=False))
    for radius in (1, 3):
        assert np.array_equal(lbp_riu2(image, radius), lbp_riu2(lut[image], radius))


def test_lbp_labels_flat_and_spot_patterns():
    flat = np.full((9, 9), 7, np.uint8)
    assert np.all(lbp_riu2(flat, 1) == 8)
    spot = flat.copy()
    spot[4, 4] = 200
    assert lbp_riu2(spot, 1)[4, 4] == 0
    assert lbp_riu2(np.random.default_rng(0).integers(0, 255, (30, 30)).astype(np.uint8), 1).max() <= 9


def test_gabor_bank_is_orientation_selective():
    x = np.arange(256, dtype=np.float32)
    stripes = np.tile(np.sin(2 * np.pi * 0.16 * x), (256, 1)).astype(np.float32)
    energy = gabor_energy(stripes).reshape(3, 4, 256, 256).mean(axis=(2, 3))
    assert np.unravel_index(np.argmax(energy), energy.shape) == (1, 0)


def test_patch_pool_and_features_shapes():
    assert np.allclose(patch_pool(np.ones((2, 256, 256), np.float32)), 1.0)
    feats = patch_features(render_sample("metal", None, (1, 1, 0, 0, 0)).image)
    assert feats.shape == (15, 15, N_FEATURES) and np.isfinite(feats).all()


def test_ledoit_wolf_is_positive_definite_and_shrinks_little_with_plenty_of_data(rng):
    x = rng.normal(size=(5000, 6)) * np.arange(1, 7)
    cov, shrinkage = ledoit_wolf(x - x.mean(axis=0))
    assert np.allclose(cov, cov.T) and np.linalg.eigvalsh(cov).min() > 0
    assert 0.0 <= shrinkage < 0.05
    _, small_sample = ledoit_wolf(rng.normal(size=(8, 6)))
    assert small_sample > shrinkage


def test_gaussian_patch_model_distance(rng):
    feats = rng.normal(size=(2000, 4)).astype(np.float32)
    model = GaussianPatchModel.fit(feats)
    assert model.distance(model.mean[None])[0] == pytest.approx(0.0, abs=1e-5)
    near, far = model.distance(np.full((1, 4), 0.5, np.float32)), model.distance(np.full((1, 4), 4.0, np.float32))
    assert far[0] > near[0] > 0


def test_classical_detector_round_trip(tmp_path: Path):
    images = np.stack([render_sample("wood", None, (2, 0, 2, 0, i)).image for i in range(3)])
    detector = ClassicalDetector.fit({"wood": images})
    detector.save(tmp_path / "c.npz")
    loaded = ClassicalDetector.load(tmp_path / "c.npz")
    assert np.allclose(detector.anomaly_map(images[0], "wood"), loaded.anomaly_map(images[0], "wood"))


def test_greedy_coreset_properties(rng):
    feats = rng.normal(size=(600, 16)).astype(np.float32)
    small, large = greedy_coreset(feats, 20, seed=3), greedy_coreset(feats, 80, seed=3)
    assert len(set(small.tolist())) == 20 and np.array_equal(small, greedy_coreset(feats, 20, seed=3))

    def radius(index: np.ndarray) -> float:
        d = ((feats[:, None] - feats[index][None]) ** 2).sum(-1)
        return float(np.sqrt(d.min(axis=1)).max())

    assert radius(large) < radius(small)
    assert len(greedy_coreset(feats, 1000)) == 600


def test_nearest_distance_matches_brute_force_across_bank_chunks(rng):
    bank = torch.from_numpy(rng.normal(size=(BANK_CHUNK + 300, 8)).astype(np.float32))
    scorer = PatchCoreScorer(torch.nn.Identity(), bank, 64)  # type: ignore[arg-type]
    emb = torch.from_numpy(rng.normal(size=(2, 8, 4, 5)).astype(np.float32))
    got = scorer.nearest_distance(emb)
    queries = emb.permute(0, 2, 3, 1).reshape(2, 20, 8)
    expected = torch.cdist(queries, bank[None].expand(2, -1, -1)).amin(-1).reshape(2, 1, 4, 5)
    assert torch.allclose(got, expected, atol=1e-3)


def test_embedder_grid_follows_the_finest_layer():
    net = backbone.ResNetFeatures(None, seed=0)
    x = torch.rand(1, 3, 256, 256)
    with torch.inference_mode():
        assert PatchEmbedder(net, ("layer1", "layer2"))(x).shape == (1, 192, 64, 64)
        assert PatchEmbedder(net, ("layer2", "layer3"))(x).shape == (1, 384, 32, 32)
    with pytest.raises(ValueError):
        PatchEmbedder(net, ("layer9",))


def test_torch_map_head_matches_numpy_heatmap(rng):
    grid = rng.random((16, 16)).astype(np.float32)
    with torch.inference_mode():
        up, score = MapHead(256)(torch.from_numpy(grid)[None, None])
    expected = smooth(upsample_grid(grid, 256, first_centre=8.0, stride=16.0))
    assert np.abs(up[0, 0].numpy() - expected).max() < 1e-4
    assert float(score[0]) == pytest.approx(float(up.max()))


def test_cnn_shapes_cell_labels_and_crops(rng):
    with torch.inference_mode():
        assert DefectCNN(8)(torch.rand(2, 3, 256, 256)).shape == (2, 1, 16, 16)
    masks = np.zeros((1, 32, 32), bool)
    masks[0, 0:2, 0:3] = True
    masks[0, 20, 20] = True
    assert cell_labels(masks, 16, 4).tolist() == [[[1.0, 0.0], [0.0, 0.0]]]
    sample = render_sample("metal", "scratch", (1, 3, 0, 1, 0))
    images, crop_masks = sample_crops(
        rng, sample.image[None].repeat(20, 0), sample.mask[None].repeat(20, 0), TrainConfig()
    )
    assert images.shape == (20, 128, 128, 3) and crop_masks.any(axis=(1, 2)).mean() > 0.5


def test_balancing_repeats_rare_defect_types_only():
    defects = np.array(["good"] * 5 + ["scratch"] * 4 + ["dent"] * 2 + ["missing_component"])
    index = balance_defect_types(defects)
    counts = {kind: int((defects[index] == kind).sum()) for kind in set(defects)}
    assert counts == {"good": 5, "scratch": 4, "dent": 4, "missing_component": 4}
    assert set(index.tolist()) == set(range(defects.size)), "no image is dropped"
    assert np.array_equal(index, balance_defect_types(defects)), "same input, same order"


def test_balancing_leaves_nominal_only_and_even_splits_alone():
    assert balance_defect_types(np.array(["good"] * 3)).tolist() == [0, 1, 2]
    even = np.array(["good", "scratch", "crack", "scratch", "crack"])
    assert balance_defect_types(even).tolist() == [0, 1, 2, 3, 4]


def test_balanced_training_sees_more_crops_than_unbalanced(tiny_test: Split):
    base = TrainConfig(epochs=1, batch_size=8, width=8, threads=1)
    _, plain = train_cnn(tiny_test, replace(base, balance_defects=False))
    _, balanced = train_cnn(tiny_test, base)
    extra = balance_defect_types(tiny_test.defects).size - len(tiny_test)
    assert plain.crops == len(tiny_test) and balanced.crops == len(tiny_test) + extra


def test_cnn_training_is_deterministic(tiny_test: Split):
    config = TrainConfig(epochs=1, batch_size=8, width=8, threads=1)
    first, _ = train_cnn(tiny_test, config)
    second, _ = train_cnn(tiny_test, config)
    for a, b in zip(first.state_dict().values(), second.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_border_calibration_standardises_nominal_maps(rng):
    maps = rng.normal(1.0, 0.2, (20, 64, 64)).astype(np.float32)
    distance = border_distance(64)
    maps += (distance < 4)[None] * 3.0
    border = BorderCalibration.fit(maps)
    z = border.apply(maps)
    assert abs(float(z[:, distance == 0].mean())) < 0.05 and abs(float(z[:, distance == 20].std()) - 1.0) < 0.05
    assert distance[0, 0] == 0 and distance[32, 32] == 31


def test_calibration_thresholds_and_round_trip(rng, tmp_path: Path):
    maps = rng.normal(size=(200, 32, 32)).astype(np.float32)
    cal = Calibration.fit(maps, image_fpr=0.05, pixel_fpr=0.01)
    scores = cal.border.apply(maps).reshape(200, -1).max(axis=1)
    assert np.mean(scores > cal.image_threshold) == pytest.approx(0.05, abs=0.011)
    save_calibrations(tmp_path / "cal.npz", {"patchcore/metal": cal})
    loaded = load_calibrations(tmp_path / "cal.npz")["patchcore/metal"]
    assert loaded.image_threshold == cal.image_threshold and np.array_equal(loaded.border.sigma, cal.border.sigma)


def test_router_routes_surfaces_under_shifts_and_flags_foreign_colours(tmp_path: Path):
    surfaces = ("metal", "fabric", "wood", "pcb")
    train = {
        s: np.stack([render_sample(s, None, (6, 0, i, 0, k)).image for k in range(3)]) for i, s in enumerate(surfaces)
    }
    val = {
        s: np.stack([render_sample(s, None, (6, 1, i, 0, k)).image for k in range(3)]) for i, s in enumerate(surfaces)
    }
    router = SurfaceRouter.fit(train, val)
    for i, surface in enumerate(surfaces):
        image = render_sample(surface, "stain", (6, 2, i, 3, 0)).image
        for shifted in (image, camera.exposure(image, 0.7), camera.blur(image, 2.0), camera.gradient(image, 0.3)):
            assert router.route(shifted).surface == surface
    red = np.zeros((256, 256, 3), np.uint8)
    red[..., 0] = 200
    assert not router.route(red).known
    grey = np.full((256, 256, 3), 128, np.uint8)
    assert router.route(grey).surface == "metal"
    router.save(tmp_path / "r.npz")
    assert SurfaceRouter.load(tmp_path / "r.npz").route(red).distance == pytest.approx(router.route(red).distance)


def test_onnx_export_matches_torch(tmp_path: Path, tiny_test: Split):
    images = tiny_test.images[:3]
    net = backbone.ResNetFeatures(None, seed=0)
    bank = torch.from_numpy(np.random.default_rng(0).normal(size=(300, 192)).astype(np.float32))
    for module in (PatchCoreScorer(PatchEmbedder(net), bank, 256).eval(), CNNScorer(DefectCNN(8), 256).eval()):
        path = export_onnx(module, tmp_path / "m.onnx", 256)
        t_scores, t_maps = run_batched(module, images, 2)
        o_scores, o_maps = OnnxDetector(path, threads=1)(images)
        assert np.abs(t_scores - o_scores).max() < 1e-3 * max(1.0, float(np.abs(t_scores).max()))
        assert np.abs(t_maps - o_maps).max() < 1e-3 * max(1.0, float(np.abs(t_maps).max()))


def test_weights_are_rejected_when_the_checksum_does_not_match(tmp_path: Path):
    fake = tmp_path / "fake.pth"
    fake.write_bytes(b"not the weights")
    with pytest.raises(backbone.WeightsError, match="SHA-256"):
        backbone.fetch_weights(tmp_path / "cache", url=fake.resolve().as_uri())
    assert not any((tmp_path / "cache").iterdir())
    state, source = backbone.resolve_weights(tmp_path / "empty", allow_download=False)
    assert state is None and source == backbone.RANDOM_INIT
    assert backbone.sha256_file(fake) == __import__("hashlib").sha256(b"not the weights").hexdigest()
