"""Upload validation (adversarial inputs) and overlay rendering."""

from __future__ import annotations

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from lumen.imaging import ImageRejectedError, colormap, decode_image, encode_png, overlay


def _encode(image: Image.Image, fmt: str, **kwargs: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


def _png_header_only(width: int, height: int) -> bytes:
    """A PNG whose header declares a huge canvas, with almost no data: a decompression bomb."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00" * 64)) + chunk(b"IEND", b"")
    )


def test_decodes_png_and_resizes_to_working_resolution():
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 200, 3)).astype(np.uint8))
    decoded = decode_image(_encode(image, "PNG"))
    assert decoded.pixels.shape == (256, 256, 3) and decoded.pixels.dtype == np.uint8
    assert decoded.original_size == (200, 300) and decoded.resized and decoded.source_format == "PNG"


@pytest.mark.parametrize("mode", ["L", "LA", "RGBA", "P", "I;16", "1", "CMYK"])
def test_every_pixel_mode_becomes_rgb(mode):
    base = Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 64, 3)).astype(np.uint8))
    image = base.convert("I;16") if mode == "I;16" else base.convert(mode)
    fmt = "JPEG" if mode == "CMYK" else "PNG"
    decoded = decode_image(_encode(image, fmt))
    assert decoded.pixels.shape == (256, 256, 3)


def test_jpeg_and_bmp_are_accepted_and_gif_is_not():
    image = Image.new("RGB", (64, 64), (120, 30, 200))
    assert decode_image(_encode(image, "JPEG")).source_format == "JPEG"
    assert decode_image(_encode(image, "BMP")).source_format == "BMP"
    with pytest.raises(ImageRejectedError, match="unsupported format"):
        decode_image(_encode(image, "GIF"))


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"", "empty"),
        (b"definitely not an image" * 10, "not a decodable image"),
        (_png_header_only(65000, 65000), "pixel limit"),
        (_png_header_only(8, 8), "smaller than"),
    ],
)
def test_hostile_uploads_are_rejected_with_a_clear_reason(payload, message):
    with pytest.raises(ImageRejectedError, match=message):
        decode_image(payload)


def test_truncated_image_is_rejected():
    data = _encode(Image.fromarray(np.random.default_rng(2).integers(0, 255, (128, 128, 3)).astype(np.uint8)), "PNG")
    with pytest.raises(ImageRejectedError):
        decode_image(data[: len(data) // 2])


def test_colormap_is_monotone_in_brightness():
    colours = colormap(np.linspace(0.0, 1.0, 50)).astype(float) @ np.array([0.299, 0.587, 0.114])
    assert np.all(np.diff(colours) >= -1e-9)


def test_overlay_leaves_quiet_pixels_alone_and_boxes_regions():
    image = np.full((256, 256, 3), 90, np.uint8)
    z = np.zeros((256, 256), np.float32)
    z[100:120, 100:120] = 10.0
    out = overlay(image, z, 4.0, [(100, 100, 120, 120)])
    assert np.array_equal(out[:50, :50], image[:50, :50])
    assert not np.array_equal(out[110, 110], image[110, 110])
    assert tuple(out[100, 105]) == (0, 255, 255)
    png = encode_png(out)
    assert png.startswith(b"\x89PNG") and Image.open(io.BytesIO(png)).size == (256, 256)
