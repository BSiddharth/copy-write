"""Unit tests for Stage 3 word trimming and height normalization."""

import numpy as np
import pytest
from PIL import Image

from copywrite.layout import (
    DEFAULT_TARGET_HEIGHT,
    DEFAULT_TRIM_PADDING,
    DEFAULT_WHITE_THRESHOLD,
    normalize_word_height,
    trim_whitespace,
)


def _make_padded_word(
    canvas_size: tuple[int, int],
    ink_box: tuple[int, int, int, int],
    ink_color: tuple[int, int, int] = (20, 20, 20),
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Create a synthetic RGB word image with a solid dark ink rectangle."""
    w, h = canvas_size
    arr = np.full((h, w, 3), bg_color, dtype=np.uint8)
    x0, y0, x1, y1 = ink_box
    arr[y0:y1, x0:x1] = ink_color
    return Image.fromarray(arr, mode="RGB")


def test_trim_whitespace_strips_surrounding_white_padding_with_inner_margin() -> None:
    """Normal word centered in generous padding trims down to ink bounds + padding."""
    assert DEFAULT_WHITE_THRESHOLD == 240
    assert DEFAULT_TRIM_PADDING == 2
    assert DEFAULT_TARGET_HEIGHT == 64

    word = _make_padded_word((256, 64), (80, 18, 170, 46))
    trimmed = trim_whitespace(word, padding=2)

    assert isinstance(trimmed, Image.Image)
    assert trimmed.mode == "RGB"
    # Ink spans 90x28; with 2px padding on each side -> 94x32
    assert trimmed.size == (94, 32)
    arr = np.asarray(trimmed)
    assert np.all(arr[2:-2, 2:-2] == 20)
    assert np.all(arr[:2, :, :] == 255)
    assert np.all(arr[-2:, :, :] == 255)


def test_trim_whitespace_handles_tight_crops_and_extra_wide_padding() -> None:
    """Tight crops touching edges clamp safely and extra-wide canvases strip cleanly."""
    # Ink touches every border
    tight = _make_padded_word((40, 20), (0, 0, 40, 20))
    tight_trimmed = trim_whitespace(tight, padding=4)
    assert tight_trimmed.size == (40, 20)

    # Extra-wide canvas with small word on the far right
    wide = _make_padded_word((600, 80), (480, 25, 530, 55))
    wide_trimmed = trim_whitespace(wide, padding=0)
    assert wide_trimmed.size == (50, 30)


def test_trim_whitespace_can_trim_horizontally_only_to_preserve_baseline() -> None:
    """Setting trim_vertical=False preserves original height while stripping left/right margins."""
    word = _make_padded_word((256, 64), (70, 22, 160, 42))
    trimmed = trim_whitespace(word, padding=3, trim_vertical=False)

    assert trimmed.size == (96, 64)


def test_trim_whitespace_ignores_near_white_background_noise_above_threshold() -> None:
    """Off-white VAE background noise (>= white_threshold) is trimmed as background."""
    word = _make_padded_word(
        (200, 64),
        (60, 16, 120, 48),
        ink_color=(30, 30, 30),
        bg_color=(248, 248, 248),
    )
    trimmed = trim_whitespace(word, white_threshold=240, padding=0)
    assert trimmed.size == (60, 32)


def test_trim_whitespace_handles_all_white_blank_image_without_crashing() -> None:
    """All-white blank images return an independent RGB copy of the same size."""
    blank = Image.new("RGB", (128, 64), (255, 255, 255))
    out = trim_whitespace(blank)

    assert isinstance(out, Image.Image)
    assert out.mode == "RGB"
    assert out.size == (128, 64)
    assert out is not blank


def test_trim_whitespace_composites_rgba_transparency_onto_white() -> None:
    """Transparent RGBA borders are treated as white background."""
    rgba = Image.new("RGBA", (100, 40), (0, 0, 0, 0))
    for x in range(30, 70):
        for y in range(10, 30):
            rgba.putpixel((x, y), (15, 15, 15, 255))

    trimmed = trim_whitespace(rgba, padding=0)

    assert trimmed.mode == "RGB"
    assert trimmed.size == (40, 20)


@pytest.mark.parametrize("bad_img", ["not-an-image", np.zeros((20, 40), dtype=np.uint8), None])
def test_trim_whitespace_rejects_non_pil_input(bad_img: object) -> None:
    """Non-PIL inputs raise TypeError."""
    with pytest.raises(TypeError, match="PIL Image"):
        trim_whitespace(bad_img)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"white_threshold": 0},
        {"white_threshold": 256},
        {"white_threshold": True},
        {"padding": -1},
        {"padding": True},
        {"trim_vertical": "yes"},
    ],
)
def test_trim_whitespace_rejects_invalid_parameters(kwargs: dict) -> None:
    """Invalid threshold, padding, or trim_vertical parameters fail cleanly."""
    img = Image.new("RGB", (40, 20), (255, 255, 255))
    with pytest.raises((ValueError, TypeError)):
        trim_whitespace(img, **kwargs)


@pytest.mark.parametrize(
    ("src_size", "target_height"),
    [
        ((100, 50), 64),
        ((90, 30), 64),
        ((150, 120), 64),
        ((80, 64), 64),
        ((23, 37), 48),
        ((5, 100), 10),
    ],
)
def test_normalize_word_height_preserves_aspect_ratio_within_one_pixel(
    src_size: tuple[int, int], target_height: int
) -> None:
    """Scaling to target_height preserves aspect ratio within 1px rounding."""
    src_w, src_h = src_size
    img = _make_padded_word(src_size, (0, 0, src_w, src_h))

    out = normalize_word_height(img, target_height=target_height)

    assert isinstance(out, Image.Image)
    assert out.mode == "RGB"
    assert out.height == target_height
    expected_width = max(1, int(round(src_w * (target_height / src_h))))
    assert abs(out.width - expected_width) <= 1
    assert out is not img


def test_normalize_word_height_rejects_invalid_inputs() -> None:
    """Non-PIL inputs, zero-sized images, and non-positive target_height fail cleanly."""
    with pytest.raises(TypeError, match="PIL Image"):
        normalize_word_height(np.zeros((20, 40, 3), dtype=np.uint8))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-zero"):
        normalize_word_height(Image.new("RGB", (0, 20)))

    img = Image.new("RGB", (40, 20), (255, 255, 255))
    for bad_height in (0, -10, True, 64.5):
        with pytest.raises(ValueError, match="target_height"):
            normalize_word_height(img, target_height=bad_height)  # type: ignore[arg-type]
