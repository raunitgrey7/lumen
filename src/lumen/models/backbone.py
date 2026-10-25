"""ResNet18 feature extractor with checksum-verified ImageNet weights.

PatchCore-style detectors work because mid-level ImageNet features already
separate local textures well. The weights (44.7 MB) are downloaded once from
download.pytorch.org into ``data/weights``, verified against a pinned
SHA-256 and never fetched again; a corrupted or tampered file is rejected
and deleted. When no network is available the extractor falls back to a
seeded random initialisation, which needs no download, keeps every test and
the service working, and is reported as a separate backbone in the
benchmark so its cost is measured rather than hidden.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
WEIGHTS_FILE = "resnet18-f37072fd.pth"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PRETRAINED = "resnet18-imagenet"
RANDOM_INIT = "resnet18-random-init"

log = logging.getLogger(__name__)


class WeightsError(RuntimeError):
    """The weights file could not be obtained or failed verification."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_weights(cache_dir: Path, url: str = WEIGHTS_URL, timeout: float = 60.0) -> Path:
    """Return the verified weights file, downloading it once if needed."""
    path = cache_dir / WEIGHTS_FILE
    if path.exists():
        if sha256_file(path) == WEIGHTS_SHA256:
            return path
        path.unlink()
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, partial.open("wb") as out:
            for block in iter(lambda: response.read(1 << 20), b""):
                out.write(block)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise WeightsError(f"download failed: {exc}") from exc
    if sha256_file(partial) != WEIGHTS_SHA256:
        partial.unlink()
        raise WeightsError("downloaded weights failed SHA-256 verification")
    os.replace(partial, path)
    return path


def resolve_weights(cache_dir: Path, allow_download: bool = True) -> tuple[dict[str, torch.Tensor] | None, str]:
    """Verified ImageNet state dict and its label, or ``(None, RANDOM_INIT)`` as the fallback."""
    path = cache_dir / WEIGHTS_FILE
    try:
        if allow_download:
            path = fetch_weights(cache_dir)
        elif not (path.exists() and sha256_file(path) == WEIGHTS_SHA256):
            raise WeightsError("weights not cached and download disabled")
    except WeightsError as exc:
        log.warning("using the random-init backbone: %s", exc)
        return None, RANDOM_INIT
    return torch.load(path, map_location="cpu", weights_only=True), PRETRAINED


class ResNetFeatures(nn.Module):
    """ResNet18 up to ``layer3``; returns the ``layer1``, ``layer2`` and ``layer3`` maps (strides 4, 8, 16).

    Input is RGB in [0, 1], shape (b, 3, h, w); ImageNet normalisation is
    part of the module so exported graphs take plain images.
    """

    def __init__(self, state_dict: dict[str, torch.Tensor] | None = None, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        net = resnet18(weights=None)
        if state_dict is not None:
            net.load_state_dict(state_dict)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.layer1(self.stem((x - self.mean) / self.std))
        f2 = self.layer2(f1)
        return f1, f2, self.layer3(f2)
