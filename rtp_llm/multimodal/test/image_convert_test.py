"""Alpha-aware image conversion tests (transparency composited, not dropped).

Reproduces the Aone 89927967 defect one: an RGBA line-art PNG whose
background is (0, 0, 0, 0) turns fully black under a plain
``convert("RGB")``, hiding the dark strokes. The conversion must composite
transparency onto white instead, while leaving opaque inputs bit-identical.
"""

import io
import unittest
import zlib

import numpy as np
from PIL import Image

from rtp_llm.multimodal.image_convert import (
    _has_transparency,
    convert_image_mode,
    rgba_to_rgb,
)


def _png_bytes(mode, pixels, **extra_chunks):
    """Build a minimal PNG with explicit mode pixels and optional chunks."""
    if mode == "RGBA":
        raw = b"".join(b"\x00" + bytes(row) for row in pixels)
        color_type = 6
    elif mode == "RGB":
        raw = b"".join(b"\x00" + bytes(row) for row in pixels)
        color_type = 2
    elif mode == "P":
        raw = b"".join(b"\x00" + bytes(row) for row in pixels)
        color_type = 3
    elif mode == "L":
        raw = b"".join(b"\x00" + bytes(row) for row in pixels)
        color_type = 0
    else:
        raise ValueError(mode)
    height = len(pixels)
    width = len(pixels[0]) // (4 if mode == "RGBA" else 3 if mode == "RGB" else 1)

    def chunk(tag, data):
        if isinstance(tag, str):
            tag = tag.encode("ascii")
        body = tag + data
        return (
            len(data).to_bytes(4, "big")
            + body
            + (zlib.crc32(body) & 0xFFFFFFFF).to_bytes(4, "big")
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(
        b"IHDR",
        width.to_bytes(4, "big")
        + height.to_bytes(4, "big")
        + bytes([8, color_type, 0, 0, 0]),
    )
    for tag, data in extra_chunks.items():
        png += chunk(tag, data)
    png += chunk(b"IDAT", zlib.compress(raw))
    png += chunk(b"IEND", b"")
    return png


def _palette_trns_image():
    """P-mode PNG whose palette index 0 is fully transparent (tRNS)."""
    image = Image.new("P", (2, 2))
    image.putpalette([0, 0, 0, 0, 0, 255])
    image.putdata([0, 0, 1, 1])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", transparency=0)
    buffer.seek(0)
    return Image.open(buffer)


def _rgb_trns_image():
    """RGB-mode PNG carrying a tRNS chunk (color-key transparency)."""
    image = Image.new("RGB", (2, 2))
    image.putdata([(255, 0, 0), (0, 0, 255), (255, 0, 0), (0, 0, 255)])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", transparency=(255, 0, 0))
    buffer.seek(0)
    return Image.open(buffer)


def _rgba_image(transparent=(0, 0, 0, 0), opaque=(0, 0, 0, 255)):
    """2x2 image: top-left transparent, bottom-right opaque."""
    return Image.open(
        io.BytesIO(
            _png_bytes(
                "RGBA",
                [
                    [
                        *(transparent[:3]),
                        transparent[3],
                        *(transparent[:3]),
                        transparent[3],
                    ],
                    [*(opaque[:3]), opaque[3], *(opaque[:3]), opaque[3]],
                ],
            )
        )
    )


class TestHasTransparency(unittest.TestCase):
    def test_rgba_mode(self):
        self.assertTrue(_has_transparency(Image.new("RGBA", (2, 2))))

    def test_la_mode(self):
        self.assertTrue(_has_transparency(Image.new("LA", (2, 2))))

    def test_opaque_rgb(self):
        self.assertFalse(_has_transparency(Image.new("RGB", (2, 2))))

    def test_palette_with_trns(self):
        image = _palette_trns_image()
        self.assertEqual(image.mode, "P")
        self.assertTrue(_has_transparency(image))

    def test_rgb_png_with_trns(self):
        image = _rgb_trns_image()
        self.assertEqual(image.mode, "RGB")
        self.assertTrue(_has_transparency(image))


class TestRgbaToRgb(unittest.TestCase):
    def test_fully_transparent_becomes_white(self):
        image = Image.new("RGBA", (3, 3), (0, 0, 0, 0))
        out = rgba_to_rgb(image)
        arr = np.asarray(out)
        self.assertEqual(out.mode, "RGB")
        self.assertTrue((arr == 255).all())

    def test_opaque_pixels_keep_foreground(self):
        image = Image.new("RGBA", (3, 3), (10, 200, 30, 255))
        out = rgba_to_rgb(image)
        self.assertTrue((np.asarray(out) == [10, 200, 30]).all())

    def test_half_alpha_blends(self):
        image = Image.new("RGBA", (3, 3), (0, 0, 0, 128))
        out = rgba_to_rgb(image, background_color=(255, 255, 255))
        # fg*128/255 + bg*127/255 ~ 127 for white bg and black fg
        values = np.asarray(out)
        self.assertTrue(np.allclose(values, 127, atol=2))

    def test_custom_background(self):
        image = Image.new("RGBA", (3, 3), (0, 0, 0, 0))
        out = rgba_to_rgb(image, background_color=(9, 8, 7))
        self.assertTrue((np.asarray(out) == [9, 8, 7]).all())


class TestConvertImageMode(unittest.TestCase):
    def test_transparent_rgba_composited(self):
        image = _rgba_image()
        out = convert_image_mode(image, "RGB")
        arr = np.asarray(out)
        # transparent row -> white background
        self.assertTrue((arr[0] == 255).all())
        # opaque black row stays black
        self.assertTrue((arr[1] == 0).all())

    def test_la_mode_composited(self):
        image = Image.new("LA", (3, 3), (0, 0))
        out = convert_image_mode(image, "RGB")
        self.assertTrue((np.asarray(out) == 255).all())

    def test_palette_trns_composited(self):
        image = _palette_trns_image()
        out = convert_image_mode(image, "RGB")
        arr = np.asarray(out)
        self.assertTrue((arr[0] == 255).all())  # transparent index -> white
        self.assertTrue((arr[1] == [0, 0, 255]).all())  # opaque blue kept

    def test_opaque_rgb_bit_identical_to_plain_convert(self):
        png = _png_bytes(
            "RGB",
            [[10, 200, 30, 5, 6, 7], [250, 1, 99, 128, 128, 128]],
        )
        image = Image.open(io.BytesIO(png))
        expected = np.asarray(image.convert("RGB"))
        actual = np.asarray(convert_image_mode(image, "RGB"))
        self.assertTrue((expected == actual).all())

    def test_grayscale_passthrough(self):
        image = Image.new("L", (3, 3), 128)
        out = convert_image_mode(image, "RGB")
        self.assertTrue((np.asarray(out) == 128).all())

    def test_same_mode_returns_image(self):
        image = Image.new("RGB", (3, 3))
        self.assertIs(convert_image_mode(image, "RGB"), image)


class TestLineArtVisibility(unittest.TestCase):
    """End-to-end guard for the 89927967 defect scenario."""

    def _line_art_png(self):
        # 8x8: transparent background, one opaque black stroke row.
        rows = []
        for y in range(8):
            row = []
            for x in range(8):
                if y == 4:
                    row += [0, 0, 0, 255]
                else:
                    row += [0, 0, 0, 0]
            rows.append(row)
        return _png_bytes("RGBA", rows)

    def test_stroke_survives_conversion(self):
        image = Image.open(io.BytesIO(self._line_art_png()))
        plain = np.asarray(image.convert("RGB"))  # old buggy behavior
        fixed = np.asarray(convert_image_mode(image, "RGB"))

        # Old path: the black stroke is invisible against the black drop.
        self.assertTrue((plain == 0).all())
        # Fixed path: background is white and the stroke stays black.
        self.assertTrue((fixed[4] == 0).all())  # stroke row (y == 4)
        self.assertTrue((fixed[[0, 1, 2, 5, 6, 7]] == 255).all())  # background


if __name__ == "__main__":
    unittest.main()
