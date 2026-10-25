"""Local texture descriptors: LBP histograms, Gabor energies and colour statistics.

These are the classical tools for texture inspection and they are a useful
baseline because each feature has a physical reading. Local binary patterns
(Ojala et al. 2002, rotation-invariant uniform variant) encode the sign of
intensity differences around a pixel, which makes them blind to any
monotonic change of brightness or contrast; they respond to micro-structure
such as groove edges and fibre crossings. A Gabor bank (Daugman 1985)
measures oriented energy at a few spatial frequencies, which is where
periodic weaves, brushing and grain put their energy and where scratches and
cracks add some. Colour means catch stains, which change absorption rather
than structure.

Neighbours are sampled at integer offsets (the 3 x 3 ring for radius 1 and
the rounded circle for radius 3), so the LBP code is exactly invariant to
strictly increasing intensity maps; bilinear sampling would only be
invariant to affine ones. Features are pooled over 32 x 32 patches with
stride 16, giving a 15 x 15 grid per 256 x 256 image.
"""

from __future__ import annotations

import numpy as np

from lumen.data.types import ByteImage, FloatArray

LBP_OFFSETS: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)),
    3: ((0, 3), (-2, 2), (-3, 0), (-2, -2), (0, -3), (2, -2), (3, 0), (2, 2)),
}
LBP_BINS = 10
GABOR_FREQUENCIES = (0.08, 0.16, 0.32)
GABOR_ORIENTATIONS = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
PATCH, STRIDE = 32, 16
GABOR_PAD = 32
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
N_FEATURES = 3 + 1 + 2 * LBP_BINS + len(GABOR_FREQUENCIES) * len(GABOR_ORIENTATIONS)


def luminance(image: ByteImage) -> FloatArray:
    """Rec. 601 luma in [0, 1]."""
    return (image.astype(np.float32) @ LUMA) / 255.0


def lbp_riu2(gray: np.ndarray, radius: int) -> np.ndarray:
    """Rotation-invariant uniform LBP labels in [0, 9] for 8 neighbours at ``radius``.

    Uniform patterns (at most two 0/1 transitions around the circle) are
    labelled by their number of set bits (0 to 8); all others share label 9.
    """
    offsets = LBP_OFFSETS[radius]
    padded = np.pad(gray, radius, mode="reflect")
    h, w = gray.shape
    bits = np.stack(
        [padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w] >= gray for dy, dx in offsets]
    ).astype(np.int8)
    transitions = np.abs(bits - np.roll(bits, 1, axis=0)).sum(axis=0)
    return np.where(transitions <= 2, bits.sum(axis=0), LBP_BINS - 1).astype(np.int64)


def gabor_bank(shape: tuple[int, int]) -> np.ndarray:
    """Transfer functions (k, h, w) of complex Gabor filters with one-octave bandwidth."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    bank = []
    for freq in GABOR_FREQUENCIES:
        sigma_f = freq / 3.0
        for theta in GABOR_ORIENTATIONS:
            u0, v0 = freq * np.cos(theta), freq * np.sin(theta)
            bank.append(np.exp(-((fx - u0) ** 2 + (fy - v0) ** 2) / (2.0 * sigma_f**2)))
    return np.stack(bank).astype(np.complex64)


_BANK_CACHE: dict[tuple[int, int], np.ndarray] = {}


def gabor_energy(gray: FloatArray) -> FloatArray:
    """Magnitude of every Gabor response, shape (k, h, w); reflect padding avoids wrap-around."""
    padded = np.pad(gray - gray.mean(), GABOR_PAD, mode="reflect")
    bank = _BANK_CACHE.setdefault(padded.shape, gabor_bank(padded.shape))
    responses = np.fft.ifft2(np.fft.fft2(padded)[None] * bank)
    crop = (slice(None), slice(GABOR_PAD, -GABOR_PAD), slice(GABOR_PAD, -GABOR_PAD))
    return np.abs(responses[crop]).astype(np.float32)


def patch_pool(channels: FloatArray) -> FloatArray:
    """Mean of (c, h, w) maps over 32 x 32 patches at stride 16, returned as (gh, gw, c)."""
    c, h, w = channels.shape
    blocks = channels.reshape(c, h // STRIDE, STRIDE, w // STRIDE, STRIDE).mean(axis=(2, 4))
    pooled = (blocks[:, :-1, :-1] + blocks[:, 1:, :-1] + blocks[:, :-1, 1:] + blocks[:, 1:, 1:]) / 4.0
    return np.moveaxis(pooled, 0, -1).astype(np.float32)


def patch_features(image: ByteImage) -> FloatArray:
    """Texture descriptor per patch, shape (15, 15, N_FEATURES) for a 256 x 256 image."""
    rgb = np.moveaxis(image.astype(np.float32) / 255.0, -1, 0)
    gray = luminance(image)
    gray8 = np.round(gray * 255.0).astype(np.uint8)
    one_hot = [lbp_riu2(gray8, r)[None] == np.arange(LBP_BINS)[:, None, None] for r in LBP_OFFSETS]
    channels = np.concatenate(
        [rgb, gray[None] ** 2, *(h.astype(np.float32) for h in one_hot), np.log1p(gabor_energy(gray))]
    )
    pooled = patch_pool(channels)
    mean_luma = pooled[..., :3] @ LUMA
    pooled[..., 3] = np.sqrt(np.maximum(pooled[..., 3] - mean_luma**2, 0.0))
    return pooled


def patch_centres(grid: int = 15) -> np.ndarray:
    """Pixel coordinate of each patch centre along one axis."""
    return (np.arange(grid) * STRIDE + PATCH / 2).astype(np.float32)
