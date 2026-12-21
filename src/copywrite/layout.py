"""Stage 3 word-image cleanup, height normalization, and multi-line canvas layout."""

from collections.abc import Sequence

import numpy as np
from PIL import Image

DEFAULT_WHITE_THRESHOLD: int = 240
DEFAULT_TRIM_PADDING: int = 2
DEFAULT_TARGET_HEIGHT: int = 64
DEFAULT_MAX_WIDTH: int = 1024
DEFAULT_WORD_SPACING: int = 24
DEFAULT_LINE_SPACING: int = 20
DEFAULT_MARGIN: int = 40

__all__ = [
    "DEFAULT_LINE_SPACING",
    "DEFAULT_MARGIN",
    "DEFAULT_MAX_WIDTH",
    "DEFAULT_TARGET_HEIGHT",
    "DEFAULT_TRIM_PADDING",
    "DEFAULT_WHITE_THRESHOLD",
    "DEFAULT_WORD_SPACING",
    "layout_words",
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


def _validate_non_negative_int(value: object, name: str) -> int:
    """Validate that a parameter is an integer >= 0 (excluding bool)."""
    if not _is_strict_int(value) or int(value) < 0:  # type: ignore[arg-type]
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}.")
    return int(value)  # type: ignore[arg-type]


def _validate_positive_int(value: object, name: str) -> int:
    """Validate that a parameter is an integer >= 1 (excluding bool)."""
    if not _is_strict_int(value) or int(value) < 1:  # type: ignore[arg-type]
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return int(value)  # type: ignore[arg-type]


def layout_words(
    word_images: Sequence[Image.Image],
    *,
    max_width: int = DEFAULT_MAX_WIDTH,
    word_spacing: int = DEFAULT_WORD_SPACING,
    line_spacing: int = DEFAULT_LINE_SPACING,
    margin: int = DEFAULT_MARGIN,
    target_height: int = DEFAULT_TARGET_HEIGHT,
    white_threshold: int = DEFAULT_WHITE_THRESHOLD,
    trim_padding: int = DEFAULT_TRIM_PADDING,
    trim_vertical: bool = False,
) -> Image.Image:
    """Arrange synthesized word images onto a clean white multi-line RGB canvas.

    Trims each word's excess margins, normalizes height to ``target_height``,
    and greedily wraps words onto new lines whenever adding the next word would
    exceed ``max_width - 2 * margin``. An individual word wider than the
    available line width is placed intact on its own line rather than looping
    or truncating.
    """
    if isinstance(word_images, (str, bytes, Image.Image)) or not isinstance(
        word_images, Sequence
    ):
        raise TypeError(
            "word_images must be a sequence of PIL Image objects."
        )
    if len(word_images) == 0:
        raise ValueError("word_images must contain at least one word image.")

    max_w = _validate_positive_int(max_width, "max_width")
    w_space = _validate_non_negative_int(word_spacing, "word_spacing")
    l_space = _validate_non_negative_int(line_spacing, "line_spacing")
    margin_px = _validate_non_negative_int(margin, "margin")
    height_px = _validate_positive_int(target_height, "target_height")

    available_width = max_w - 2 * margin_px
    if available_width < 1:
        raise ValueError(
            f"margin ({margin_px}) leaves no horizontal space inside max_width ({max_w})."
        )

    prepared = [
        normalize_word_height(
            trim_whitespace(
                word,
                white_threshold=white_threshold,
                padding=trim_padding,
                trim_vertical=trim_vertical,
            ),
            target_height=height_px,
        )
        for word in word_images
    ]

    lines: list[list[Image.Image]] = []
    current_line: list[Image.Image] = []
    current_width = 0

    for word in prepared:
        if not current_line:
            current_line = [word]
            current_width = word.width
        elif current_width + w_space + word.width <= available_width:
            current_line.append(word)
            current_width += w_space + word.width
        else:
            lines.append(current_line)
            current_line = [word]
            current_width = word.width
    if current_line:
        lines.append(current_line)

    line_widths = [
        sum(word.width for word in line) + w_space * (len(line) - 1)
        for line in lines
    ]
    canvas_width = max(line_widths) + 2 * margin_px
    canvas_height = (
        2 * margin_px
        + len(lines) * height_px
        + (len(lines) - 1) * l_space
    )

    canvas = Image.new("RGB", (canvas_width, canvas_height), (255, 255, 255))
    cursor_y = margin_px
    for line in lines:
        cursor_x = margin_px
        for word in line:
            canvas.paste(word, (cursor_x, cursor_y))
            cursor_x += word.width + w_space
        cursor_y += height_px + l_space
    return canvas

