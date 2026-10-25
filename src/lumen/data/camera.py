"""Camera model for nominal capture and the photometric shifts used for robustness.

Capture is pointwise on purpose. Illumination is a smooth multiplicative
field (exposure gain, a linear gradient from an off-axis light, cos^4-like
vignetting approximated by a quadratic fall-off), sensor noise follows the
standard photon-transfer model (shot noise variance proportional to signal
plus a constant read-noise floor), and the result is quantised to 8 bits.
Because no step mixes neighbouring pixels, a defect changes exactly the
pixels inside its mask, and a nominal and a defective render that share a
camera draw are bit-identical outside the mask.

The shifts are applied to finished 8-bit images at test time only. They
model what changes on a real line without the product changing: a lamp
ageing or a different exposure (gain), a light moved to one side
(gradient), and a lens out of focus or vibration (Gaussian blur).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from lumen.data.types import ByteImage, FloatArray


@dataclass(frozen=True)
class CameraDraw:
    """Random state of one capture; shared between the nominal and defective render of a sample."""

    illumination: FloatArray
    noise: FloatArray
    shot_gain: float
    read_sigma: float


def draw_camera(rng: np.random.Generator, size: int) -> CameraDraw:
    """Sample the nominal illumination field and a sensor noise realisation."""
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    azimuth = rng.uniform(0.0, 2.0 * np.pi)
    ramp = 1.0 + rng.uniform(0.0, 0.06) * (xx * np.cos(azimuth) + yy * np.sin(azimuth))
    vignette = 1.0 - rng.uniform(0.0, 0.08) * (xx**2 + yy**2) / 2.0
    illumination = (rng.uniform(0.94, 1.06) * ramp * vignette).astype(np.float32)
    noise = rng.standard_normal((size, size, 3), dtype=np.float32)
    return CameraDraw(illumination, noise, float(rng.uniform(2e-4, 6e-4)), float(rng.uniform(0.004, 0.008)))


def quantize(values: FloatArray) -> ByteImage:
    """Map [0, 1] to 8-bit codes with rounding and saturation."""
    return np.clip(np.round(values * 255.0), 0, 255).astype(np.uint8)


def expose(radiance: FloatArray, camera: CameraDraw) -> ByteImage:
    """Apply illumination, photon-transfer noise and 8-bit quantisation."""
    signal = radiance * camera.illumination[..., None]
    sigma = np.sqrt(camera.shot_gain * np.clip(signal, 0.0, None) + camera.read_sigma**2)
    return quantize(signal + sigma * camera.noise)


def _to_float(image: ByteImage) -> FloatArray:
    return image.astype(np.float32) / 255.0


def exposure(image: ByteImage, gain: float) -> ByteImage:
    """Global exposure change, with saturation like a real sensor."""
    return quantize(_to_float(image) * gain)


def gradient(image: ByteImage, strength: float) -> ByteImage:
    """Illumination falling linearly from ``1 + strength`` on the left to ``1 - strength`` on the right."""
    ramp = np.linspace(1.0 + strength, 1.0 - strength, image.shape[1], dtype=np.float32)
    return quantize(_to_float(image) * ramp[None, :, None])


def blur(image: ByteImage, sigma: float) -> ByteImage:
    """Defocus approximated by an isotropic Gaussian point spread function."""
    return quantize(ndimage.gaussian_filter(_to_float(image), sigma=(sigma, sigma, 0.0), mode="reflect"))


Shift = Callable[[ByteImage], ByteImage]

SHIFTS: dict[str, Shift] = {
    "exposure_0.7": lambda image: exposure(image, 0.7),
    "exposure_1.3": lambda image: exposure(image, 1.3),
    "gradient_0.3": lambda image: gradient(image, 0.3),
    "blur_1.0": lambda image: blur(image, 1.0),
    "blur_2.0": lambda image: blur(image, 2.0),
}
