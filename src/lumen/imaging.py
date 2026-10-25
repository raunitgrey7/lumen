"""Decoding untrusted uploads and rendering heatmap overlays.

Uploads are hostile until proven otherwise. ``decode_image`` reads only the
header before deciding: the format must be PNG, JPEG or BMP, the pixel count
must stay under a limit (a 40 KB PNG can declare a 65,000 x 65,000 canvas,
the classic decompression bomb), and truncated or corrupt data is rejected
with a clear message rather than a stack trace. Accepted images are
converted to RGB (palette, grey, alpha and 16-bit inputs included) and
resized to the 256 x 256 working resolution.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

from lumen.data.types import IMAGE_SIZE, ByteImage, FloatArray

ALLOWED_FORMATS = frozenset({"PNG", "JPEG", "BMP"})
MAX_PIXELS = 4096 * 4096
MIN_SIDE = 32
_INFERNO = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], dtype=np.float32)


class ImageRejectedError(ValueError):
    """The upload is not an image this service accepts; the message is safe to return."""


@dataclass(frozen=True)
class DecodedImage:
    pixels: ByteImage
    original_size: tuple[int, int]
    source_format: str
    resized: bool


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
        values = np.asarray(image, dtype=np.float64)
        span = max(float(values.max() - values.min()), 1e-9)
        image = Image.fromarray(np.round((values - values.min()) / span * 255.0).astype(np.uint8))
    if image.mode in {"RGBA", "LA", "PA"} or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (0, 0, 0, 255))
        image = Image.alpha_composite(background, image)
    return image.convert("RGB")


def decode_image(data: bytes) -> DecodedImage:
    """Validate and decode an upload into a 256 x 256 RGB array."""
    if not data:
        raise ImageRejectedError("empty upload")
    try:
        image = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError as exc:
        raise ImageRejectedError(f"image exceeds the {MAX_PIXELS} pixel limit") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageRejectedError("not a decodable image") from exc
    if image.format not in ALLOWED_FORMATS:
        raise ImageRejectedError(f"unsupported format {image.format}; use PNG, JPEG or BMP")
    width, height = image.size
    if width * height > MAX_PIXELS:
        raise ImageRejectedError(f"image of {width}x{height} exceeds the {MAX_PIXELS} pixel limit")
    if min(width, height) < MIN_SIDE:
        raise ImageRejectedError(f"image of {width}x{height} is smaller than {MIN_SIDE} px on a side")
    try:
        image.load()
        rgb = _to_rgb(image)
    except (OSError, ValueError, SyntaxError) as exc:
        raise ImageRejectedError("truncated or corrupt image data") from exc
    resized = rgb.size != (IMAGE_SIZE, IMAGE_SIZE)
    if resized:
        rgb = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return DecodedImage(np.asarray(rgb, dtype=np.uint8).copy(), (width, height), str(image.format), resized)


def encode_png(pixels: ByteImage) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def colormap(values: FloatArray) -> ByteImage:
    """Inferno-like perceptual colour map for values in [0, 1]."""
    position = np.clip(values, 0.0, 1.0) * (len(_INFERNO) - 1)
    low = np.floor(position).astype(int)
    high = np.minimum(low + 1, len(_INFERNO) - 1)
    frac = (position - low)[..., None]
    return np.round(_INFERNO[low] * (1.0 - frac) + _INFERNO[high] * frac).astype(np.uint8)


def overlay(
    image: ByteImage, z_map: FloatArray, pixel_threshold: float, boxes: list[tuple[int, int, int, int]]
) -> ByteImage:
    """Blend the calibrated map over the image where it approaches the pixel threshold; outline regions."""
    scale = max(pixel_threshold, 1e-6)
    alpha = (np.clip((z_map - 0.5 * scale) / scale, 0.0, 1.0) * 0.7)[..., None]
    heat = colormap(z_map / (2.0 * scale)).astype(np.float32)
    out = np.round(image.astype(np.float32) * (1.0 - alpha) + heat * alpha).astype(np.uint8)
    for y0, x0, y1, x1 in boxes:
        out[y0, x0:x1] = out[y1 - 1, x0:x1] = (0, 255, 255)
        out[y0:y1, x0] = out[y0:y1, x1 - 1] = (0, 255, 255)
    return out
