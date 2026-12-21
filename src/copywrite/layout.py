"""Stage 3 word-image cleanup and height normalization utilities."""

import numpy as np
from PIL import Image

DEFAULT_WHITE_THRESHOLD: int = 240
DEFAULT_TRIM_PADDING: int = 2
DEFAULT_TARGET_HEIGHT: int = 64

__all__ = [
    "DEFAULT_TARGET_HEIGHT",
    "DEFAULT_TRIM_PADDING",
    "DEFAULT_WHITE_THRESHOLD",
    "normalize_word_height",
    "trim_whitespace",
]


def _is_strict_int(value: object) -> bool:
    """Return True if value is an int (or numpy integer) and not a bool."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _to_opaque_rgb(image: Image.Image) -> Image.Image:
    """Validate a PIL image and return an independent opaque RGB copy."""
    if not isinstance(image, Image.Image):
        raise TypeError(
            f"Expected a PIL Image, got {type(image).__name__}."
        )
    if image.width == 0 or image.height == 0:
        raise ValueError("Input PIL image must have non-zero width and height.")
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB").copy()


def trim_whitespace(
    image: Image.Image,
    *,
    white_threshold: int = DEFAULT_WHITE_THRESHOLD,
    padding: int = DEFAULT_TRIM_PADDING,
    trim_vertical: bool = True,
) -> Image.Image:
    """Crop excess near-white margins around a synthesized word image.

    Pixels whose grayscale luminance falls below ``white_threshold`` are treated
    as dark ink. Set ``trim_vertical=False`` when stitching words produced on a
    shared vertical baseline band so relative ascender/descender heights stay
    consistent. All-white images return an RGB copy without crashing.
    """
    rgb = _to_opaque_rgb(image)
    if not _is_strict_int(white_threshold) or not (1 <= int(white_threshold) <= 255):
        raise ValueError(
            f"white_threshold must be an integer in [1, 255], got {white_threshold!r}."
        )
    if not _is_strict_int(padding) or int(padding) < 0:
        raise ValueError(f"padding must be an integer >= 0, got {padding!r}.")
    if not isinstance(trim_vertical, bool):
        raise TypeError(
            f"trim_vertical must be a bool, got {type(trim_vertical).__name__}."
        )

    threshold = int(white_threshold)
    pad = int(padding)
    gray = np.asarray(rgb.convert("L"), dtype=np.uint8)
    ink_mask = gray < threshold
    if not np.any(ink_mask):
        return rgb

    ys, xs = np.nonzero(ink_mask)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(rgb.width, int(xs.max()) + 1 + pad)
    if trim_vertical:
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(rgb.height, int(ys.max()) + 1 + pad)
    else:
        y0 = 0
        y1 = rgb.height
    return rgb.crop((x0, y0, x1, y1))


def normalize_word_height(
    image: Image.Image,
    target_height: int = DEFAULT_TARGET_HEIGHT,
) -> Image.Image:
    """Scale a word image to ``target_height`` while preserving aspect ratio.

    Uses Lanczos resampling for clean stroke edges and returns an opaque RGB
    copy without modifying the input image.
    """
    rgb = _to_opaque_rgb(image)
    if not _is_strict_int(target_height) or int(target_height) < 1:
        raise ValueError(
            f"target_height must be an integer >= 1, got {target_height!r}."
        )
    height = int(target_height)
    if rgb.height == height:
        return rgb

    scale = height / rgb.height
    new_width = max(1, int(round(rgb.width * scale)))
    return rgb.resize((new_width, height), Image.Resampling.LANCZOS)
