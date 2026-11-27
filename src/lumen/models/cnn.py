"""Supervised baseline: a small fully convolutional defect classifier.

A line that has collected labelled defects can train a classifier, and that
is the comparison an unsupervised detector has to survive. The network is
six 3 x 3 convolutions with batch norm (strides 2, 2, 1, 2, 1, 2) and a
1 x 1 head that classifies every 16 x 16 cell as defective or not, with a
55 px receptive field for context. It is trained on 128 x 128 crops with
the strongest labels available, a per-cell label from the exact mask (a
cell is defective when it holds at least 4 mask pixels), using a weighted
binary cross-entropy because defective cells are rare. Development runs
with crop-level labels only (max or log-sum-exp pooled) learned too slowly
to be a fair baseline in a few minutes of training.

Two settings decide whether this baseline is fair, and both were found the
hard way. Defect types are not equally common in the labelled split: a
missing component occurs on one surface and marks two to four cells per
image, so it supplied about one positive cell in a thousand and a network
trained on the split as it comes never learned it (recall 0.000 on the
type, on the training images too). ``balance_defect_types`` repeats the
images of rarer types until every type is seen as often as the commonest.
And 40 epochs stopped while the loss was still falling: on development data
80 balanced epochs raised mean AUROC from 0.906 to 0.985.

At test time the network runs fully convolutionally on whole images; the
image score is the maximum of the smoothed cell-logit map, which doubles as
a coarse heatmap. Training is seeded and uses deterministic algorithms on a
fixed number of threads: the same seed gives the same weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from lumen.data.dataset import GOOD, Split
from lumen.data.types import BoolMask, ByteImage
from lumen.models.torch_maps import MapHead, to_tensor

CELL = 16


def _block(c_in: int, c_out: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()
    )


class DefectCNN(nn.Module):
    """Image in [0, 1] (b, 3, h, w) to defect logits per 16 x 16 cell (b, 1, h / 16, w / 16)."""

    def __init__(self, width: int = 16) -> None:
        super().__init__()
        w = width
        self.features = nn.Sequential(
            _block(3, w, 2), _block(w, 2 * w, 2), _block(2 * w, 2 * w, 1),
            _block(2 * w, 4 * w, 2), _block(4 * w, 4 * w, 1), _block(4 * w, 4 * w, 2),
        )  # fmt: skip
        self.head = nn.Conv2d(4 * w, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features((x - 0.5) / 0.25))


class CNNScorer(nn.Module):
    """Whole-image scoring: logit grid to a smoothed full-size map and its maximum."""

    def __init__(self, net: DefectCNN, image_size: int) -> None:
        super().__init__()
        self.net = net
        self.head = MapHead(image_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head(self.net(x))


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 80
    batch_size: int = 32
    crop: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    defect_crop_prob: float = 0.7
    min_cell_pixels: int = 4
    positive_weight: float = 8.0
    width: int = 16
    balance_defects: bool = True
    seed: int = 0
    threads: int = 2


@dataclass
class TrainHistory:
    loss: list[float] = field(default_factory=list)
    positive_rate: list[float] = field(default_factory=list)
    seconds: float = 0.0
    crops: int = 0


def cell_labels(masks: BoolMask, cell: int, min_pixels: int) -> np.ndarray:
    """Label each ``cell`` x ``cell`` block of each mask (n, h, w): 1 when it holds ``min_pixels`` defect pixels."""
    n, h, w = masks.shape
    counts = masks.reshape(n, h // cell, cell, w // cell, cell).sum(axis=(2, 4))
    return (counts >= min_pixels).astype(np.float32)


def balance_defect_types(defects: np.ndarray) -> np.ndarray:
    """Indices that repeat the images of rarer defect types up to the count of the commonest.

    Nominal images are kept once. The result is deterministic: every index
    first, then whole and partial repeats of each rare type in label order.
    """
    kinds = sorted({str(d) for d in defects} - {GOOD})
    index = [np.arange(defects.size)]
    if kinds:
        members = {kind: np.flatnonzero(defects == kind) for kind in kinds}
        target = max(m.size for m in members.values())
        index += [np.resize(m, target - m.size) for m in members.values() if m.size < target]
    return np.concatenate(index)


def sample_crops(
    rng: np.random.Generator, images: ByteImage, masks: BoolMask, config: TrainConfig
) -> tuple[ByteImage, BoolMask]:
    """One crop per image with its mask; crops of defective images are centred near the defect."""
    size, crop = images.shape[1], config.crop
    out = np.empty((len(images), crop, crop, 3), dtype=np.uint8)
    out_masks = np.empty((len(images), crop, crop), dtype=bool)
    for i, (image, mask) in enumerate(zip(images, masks, strict=True)):
        if mask.any() and rng.random() < config.defect_crop_prob:
            ys, xs = np.nonzero(mask)
            k = int(rng.integers(ys.size))
            centre = np.array([ys[k], xs[k]]) + rng.uniform(-crop / 3, crop / 3, 2)
            y0, x0 = np.clip(np.round(centre - crop / 2), 0, size - crop).astype(int)
        else:
            y0, x0 = rng.integers(0, size - crop + 1, 2)
        patch, patch_mask = image[y0 : y0 + crop, x0 : x0 + crop], mask[y0 : y0 + crop, x0 : x0 + crop]
        if rng.random() < 0.5:
            patch, patch_mask = patch[:, ::-1], patch_mask[:, ::-1]
        if rng.random() < 0.5:
            patch, patch_mask = patch[::-1], patch_mask[::-1]
        out[i], out_masks[i] = patch, patch_mask
    return out, out_masks


def train_cnn(split: Split, config: TrainConfig) -> tuple[DefectCNN, TrainHistory]:
    """Train on a labelled split (images, masks); deterministic for a fixed seed and thread count."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        return _train(split, config)
    finally:
        torch.use_deterministic_algorithms(previous)


def _train(split: Split, config: TrainConfig) -> tuple[DefectCNN, TrainHistory]:
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    net = DefectCNN(config.width)
    if config.balance_defects:
        split = split.subset(balance_defect_types(split.defects))
    steps_per_epoch = int(np.ceil(len(split) / config.batch_size))
    optimiser = torch.optim.AdamW(net.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=config.lr, total_steps=config.epochs * steps_per_epoch, pct_start=0.15
    )
    history, start = TrainHistory(), time.perf_counter()
    net.train()
    for _ in range(config.epochs):
        order, losses, positives = rng.permutation(len(split)), [], []
        for step in range(steps_per_epoch):
            batch = order[step * config.batch_size : (step + 1) * config.batch_size]
            crops, crop_masks = sample_crops(rng, split.images[batch], split.masks[batch], config)
            labels = torch.from_numpy(cell_labels(crop_masks, CELL, config.min_cell_pixels))
            logits = net(to_tensor(crops))[:, 0]
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=torch.tensor(config.positive_weight))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            losses.append(loss.item())
            positives.append(float(labels.amax(dim=(1, 2)).mean()))
            history.crops += len(batch)
        history.loss.append(float(np.mean(losses)))
        history.positive_rate.append(float(np.mean(positives)))
    history.seconds = time.perf_counter() - start
    return net.eval(), history
