"""Unit tests for Stage 3 word trimming and height normalization."""

import numpy as np
import pytest
from PIL import Image

from copywrite.layout import (
    DEFAULT_LINE_SPACING,
    DEFAULT_MARGIN,
    DEFAULT_MAX_WIDTH,
    DEFAULT_TARGET_HEIGHT,
    DEFAULT_TRIM_PADDING,
    DEFAULT_WHITE_THRESHOLD,
    DEFAULT_WORD_SPACING,
    layout_words,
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


def test_layout_words_wraps_multi_line_and_computes_exact_canvas_dimensions() -> None:
    """Words wrap onto new lines when exceeding max_width - 2 * margin and keep white margins."""
    assert DEFAULT_MAX_WIDTH > 0
    assert DEFAULT_WORD_SPACING >= 0
    assert DEFAULT_LINE_SPACING >= 0
    assert DEFAULT_MARGIN >= 0

    # 5 words each 80px ink wide inside 200x64 canvases (trim_padding=0 -> trimmed width 80)
    words = [_make_padded_word((200, 64), (40, 12, 120, 52)) for _ in range(5)]

    # max_width=240, margin=20 -> available_width=200
    # 2 words per line: 80 + 20 + 80 = 180 <= 200; 3rd word would be 280 > 200 -> 3 lines (2, 2, 1)
    canvas = layout_words(
        words,
        max_width=240,
        word_spacing=20,
        line_spacing=15,
        margin=20,
        target_height=64,
        trim_padding=0,
    )

    assert isinstance(canvas, Image.Image)
    assert canvas.mode == "RGB"
    # Widest line is 180px + 2*20 margin = 220px
    assert canvas.width == 220
    # 3 lines * 64 + 2 gaps * 15 + 2*20 margin = 192 + 30 + 40 = 262px
    assert canvas.height == 262

    arr = np.asarray(canvas)
    # Outer margins are pure white
    assert np.all(arr[:20, :, :] == 255)
    assert np.all(arr[-20:, :, :] == 255)
    assert np.all(arr[:, :20, :] == 255)
    assert np.all(arr[:, -20:, :] == 255)
    # Horizontal gap between word 1 and word 2 on line 1 (x=100..120) is pure white
    assert np.all(arr[20:84, 100:120, :] == 255)
    # Vertical line spacing between line 1 and line 2 (y=84..99) is pure white
    assert np.all(arr[84:99, :, :] == 255)
    # Ink exists on all 3 expected line bands
    assert np.any(arr[20:84, 20:100] < 128)
    assert np.any(arr[99:163, 120:200] < 128)
    assert np.any(arr[178:242, 20:100] < 128)
    # Line 3 only has 1 word, so right side of line 3 is pure white
    assert np.all(arr[178:242, 100:, :] == 255)


def test_layout_words_single_word_and_height_proportionality() -> None:
    """Single word renders cleanly and multi-line height grows proportionally with line_spacing."""
    w1 = _make_padded_word((160, 64), (30, 10, 110, 54))
    w2 = _make_padded_word((160, 64), (30, 10, 110, 54))

    one_line = layout_words(
        [w1],
        max_width=300,
        word_spacing=20,
        line_spacing=25,
        margin=30,
        target_height=50,
        trim_padding=0,
    )
    two_lines = layout_words(
        [w1, w2],
        max_width=140,  # available=80; single word width ~62 -> 2nd word wraps
        word_spacing=20,
        line_spacing=25,
        margin=30,
        target_height=50,
        trim_padding=0,
    )

    assert one_line.height == 2 * 30 + 50
    assert two_lines.height == one_line.height + 50 + 25


def test_layout_words_places_oversized_single_word_on_own_line_without_hanging() -> None:
    """A single word wider than max_width - 2 * margin is placed intact on its own line."""
    small = _make_padded_word((100, 64), (10, 10, 60, 54))    # 50px ink
    huge = _make_padded_word((400, 64), (20, 10, 320, 54))    # 300px ink (> available=160)
    tail = _make_padded_word((100, 64), (10, 10, 60, 54))     # 50px ink

    canvas = layout_words(
        [small, huge, tail],
        max_width=200,
        word_spacing=20,
        line_spacing=10,
        margin=20,
        target_height=64,
        trim_padding=0,
    )

    # 3 lines: [small], [huge], [tail]
    assert canvas.width == 300 + 40
    assert canvas.height == 2 * 20 + 3 * 64 + 2 * 10


def test_layout_words_rejects_empty_list_and_invalid_parameters() -> None:
    """Empty word list, non-sequence image, and invalid geometry params raise clear errors."""
    word = _make_padded_word((100, 64), (20, 10, 80, 54))

    with pytest.raises(ValueError, match="at least one"):
        layout_words([])

    with pytest.raises(TypeError, match="sequence"):
        layout_words(word)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="margin"):
        layout_words([word], max_width=80, margin=40)

    with pytest.raises(ValueError, match="word_spacing"):
        layout_words([word], word_spacing=-5)

    with pytest.raises(ValueError, match="line_spacing"):
        layout_words([word], line_spacing=-1)

    with pytest.raises(ValueError, match="max_width"):
        layout_words([word], max_width=0)

