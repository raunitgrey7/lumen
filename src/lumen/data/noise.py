"""Spectral synthesis of stationary Gaussian random fields.

Most surface textures in this generator are Gaussian random fields with a
chosen power spectrum. Brushed metal has a long correlation length along the
brushing direction and a short one across it; stain outlines and growth
irregularities in wood follow power-law (fractal) spectra. Filtering white
noise in the Fourier domain gives exact control of the spectrum at the cost
of two FFTs per field, which at 256 x 256 is well under a millisecond. The
fields are periodic because of the FFT; that is harmless for textures and
avoids boundary artefacts.
"""

from __future__ import annotations

import numpy as np

from lumen.data.types import FloatArray


def standardize(field: FloatArray) -> FloatArray:
    """Zero mean, unit standard deviation; a constant field maps to zeros."""
    centred = field - field.mean()
    std = float(centred.std())
    if std < 1e-12:
        return np.zeros_like(field, dtype=np.float32)
    return (centred / std).astype(np.float32)


def _frequency_grid(shape: tuple[int, int]) -> tuple[FloatArray, FloatArray]:
    """Frequencies in cycles per pixel for an ``rfft2`` of the given shape."""
    fy = np.fft.fftfreq(shape[0]).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(shape[1]).astype(np.float32)[None, :]
    return fy, fx


def _filter_white_noise(rng: np.random.Generator, shape: tuple[int, int], transfer: FloatArray) -> FloatArray:
    noise = rng.standard_normal(shape, dtype=np.float32)
    field = np.fft.irfft2(np.fft.rfft2(noise) * transfer, s=shape)
    return standardize(field)


def anisotropic_field(
    rng: np.random.Generator,
    shape: tuple[int, int],
    sigma_along: float,
    sigma_across: float,
    angle: float,
) -> FloatArray:
    """Gaussian-correlated field elongated along ``angle`` (radians, image x axis is 0).

    ``sigma_along`` and ``sigma_across`` are the standard deviations in pixels
    of the Gaussian smoothing kernel along and across the given direction.
    """
    fy, fx = _frequency_grid(shape)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    f_along = fx * cos_a + fy * sin_a
    f_across = -fx * sin_a + fy * cos_a
    transfer = np.exp(-2.0 * np.pi**2 * ((sigma_along * f_along) ** 2 + (sigma_across * f_across) ** 2))
    return _filter_white_noise(rng, shape, transfer.astype(np.float32))


def smooth_field(rng: np.random.Generator, shape: tuple[int, int], sigma: float) -> FloatArray:
    """Isotropic Gaussian-correlated field with kernel width ``sigma`` pixels."""
    return anisotropic_field(rng, shape, sigma, sigma, 0.0)


def power_law_field(
    rng: np.random.Generator,
    shape: tuple[int, int],
    beta: float,
    f_min: float = 1.0 / 256.0,
) -> FloatArray:
    """Fractal field with power spectrum proportional to ``1 / f**beta``.

    ``beta`` near 2 gives rough, cloud-like outlines; larger values give
    smoother, larger-scale undulation. Frequencies below ``f_min`` are
    clamped so the mean does not dominate.
    """
    fy, fx = _frequency_grid(shape)
    radius = np.sqrt(fx**2 + fy**2)
    transfer = np.maximum(radius, f_min) ** (-beta / 2.0)
    transfer[0, 0] = 0.0
    return _filter_white_noise(rng, shape, transfer.astype(np.float32))


def smooth_noise_1d(rng: np.random.Generator, n: int, sigma: float) -> FloatArray:
    """Gaussian-correlated 1D noise of length ``n``, standardised."""
    noise = rng.standard_normal(n).astype(np.float32)
    freqs = np.fft.rfftfreq(n).astype(np.float32)
    transfer = np.exp(-2.0 * np.pi**2 * (sigma * freqs) ** 2)
    return standardize(np.fft.irfft(np.fft.rfft(noise) * transfer, n=n))
