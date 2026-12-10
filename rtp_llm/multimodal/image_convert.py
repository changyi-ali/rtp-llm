"""Alpha-aware image mode conversion for multimodal preprocessing.

Transparent source images (RGBA/LA/PA modes, or PNGs carrying a tRNS chunk)
must be composited onto a solid background before entering ViT preprocessing.
A plain ``convert("RGB")`` drops the alpha channel instead, so fully
transparent pixels ``(0, 0, 0, 0)`` render as black and dark line art on a
transparent canvas becomes invisible against the black background.

The conversion semantics follow vLLM PR #18569 (v0.9.0) and its follow-ups
(#44974, #61986): detect transparency by mode *and* by the ``transparency``
info key (palette or even RGB PNGs can carry a tRNS chunk), promote to RGBA,
then composite with the alpha channel as paste mask. The default white
background matches the observed behavior of the DeepSeek official API and
the vLLM default; callers may override ``background_color``.
"""

from PIL import Image


def _has_transparency(image: Image.Image) -> bool:
    """Whether the image carries transparency data.

    Covers RGBA/LA/PA modes plus the tRNS chunk (``"transparency"`` in
    ``image.info``), which palette-mode and even RGB-mode PNGs may carry.
    """
    if image.mode in ("RGBA", "LA", "PA"):
        return True
    return "transparency" in getattr(image, "info", {})


def rgba_to_rgb(
    image: Image.Image,
    background_color=(255, 255, 255),
) -> Image.Image:
    """Composite an RGBA image onto a solid background.

    ``paste(image, mask=alpha)`` is the alpha composite
    ``result = fg * (a/255) + bg * (1 - a/255)``: alpha==0 takes the
    background, alpha==255 keeps the foreground, and partial alpha blends.
    """
    assert image.mode == "RGBA"
    converted = Image.new("RGB", image.size, background_color)
    converted.paste(image, mask=image.split()[3])  # 3 is the alpha channel
    return converted


def convert_image_mode(
    image: Image.Image,
    to_mode: str,
    background_color=(255, 255, 255),
) -> Image.Image:
    """Convert image mode, compositing transparency instead of dropping it.

    Opaque images are unchanged: without transparency data this falls back
    to the plain PIL ``convert`` path, so existing behavior is preserved
    bit-for-bit for JPEG and opaque PNG inputs.
    """
    if to_mode == "RGB" and _has_transparency(image):
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        return rgba_to_rgb(image, background_color)
    if image.mode == to_mode:
        return image
    return image.convert(to_mode)
