"""Shared fixtures: tiny seeded splits and a tiny trained model bundle.

Everything here runs offline: the bundle uses the random-init backbone, so
the suite never touches the network and does not depend on whether the
ImageNet weights happen to be cached.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from lumen.api.app import create_app
from lumen.api.settings import Settings
from lumen.data.dataset import DatasetConfig, Split, generate_split
from lumen.models.cnn import TrainConfig
from lumen.models.patchcore import PatchCoreConfig
from lumen.pipeline import PipelineConfig, train_and_bundle

torch.set_num_threads(2)

TINY = DatasetConfig(seed=5, n_train=6, n_val=6, n_test_good=4, n_test_defect=1, n_sup_good=6, n_sup_defect=2)


@pytest.fixture(scope="session")
def tiny_config(tmp_path_factory: pytest.TempPathFactory) -> PipelineConfig:
    return PipelineConfig(
        data=TINY,
        patchcore=PatchCoreConfig(bank_size=256),
        cnn=TrainConfig(epochs=2, batch_size=8),
        allow_download=False,
        pretrained=False,
        data_dir=tmp_path_factory.mktemp("data"),
        use_cache=False,
        workers=1,
    )


@pytest.fixture(scope="session")
def tiny_test(tiny_config: PipelineConfig) -> Split:
    return generate_split(tiny_config.data, "test", workers=1)


@pytest.fixture(scope="session")
def bundle_dir(tiny_config: PipelineConfig, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("bundle")
    train_and_bundle(tiny_config, out)
    return out


@pytest.fixture
def settings(bundle_dir: Path) -> Settings:
    return Settings(bundle_dir=bundle_dir, log_level="WARNING", threads=1)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
