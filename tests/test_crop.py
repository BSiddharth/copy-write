"""Unit tests for Stage 1b word box detection and filtering."""

import cv2
import numpy as np
import pytest
from PIL import Image

from copywrite.crop import (
    DEFAULT_MAX_ASPECT_RATIO,
    DEFAULT_MAX_HEIGHT_RATIO,
    DEFAULT_MAX_WIDTH_RATIO,
    DEFAULT_MIN_ASPECT_RATIO,
    DEFAULT_MIN_BOX_AREA,
    DEFAULT_MIN_BOX_HEIGHT,
    DEFAULT_MIN_BOX_WIDTH,
    detect_word_boxes,
    filter_word_boxes,
)


def _draw_synthetic_word(
    canvas: np.ndarray,
    x: int,
    y: int,
    num_letters: int = 4,
    letter_w: int = 10,
    letter_h: int = 24,
    letter_gap: int = 3,
) -> tuple[int, int, int, int]:
    """Draw blocky dark ink letters on a white binary canvas and return expected bbox."""
    cursor_x = x
    for idx in range(num_letters):
        # Vertical stem + crossbar so each letter resembles real strokes
        cv2.rectangle(
            canvas,
            (cursor_x, y),
            (cursor_x + 2, y + letter_h - 1),
            0,
            thickness=-1,
        )
        cv2.rectangle(
            canvas,
            (cursor_x, y + letter_h // 2 - 1),
            (cursor_x + letter_w - 1, y + letter_h // 2 + 1),
            0,
            thickness=-1,
        )
        if idx % 2 == 0:
            cv2.rectangle(
                canvas,
                (cursor_x + letter_w - 3, y + 4),
                (cursor_x + letter_w - 1, y + letter_h - 1),
                0,
                thickness=-1,
            )
        cursor_x += letter_w + letter_gap
    total_w = num_letters * letter_w + (num_letters - 1) * letter_gap
    return (x, y, total_w, letter_h)


def test_filter_word_boxes_keeps_valid_words_and_drops_noise_and_artifacts() -> None:
    """filter_word_boxes drops specks, tall margin artifacts, multi-line blobs, and long rules."""
    image_shape = (300, 500)
    valid_word_1 = (30, 40, 65, 28)
    valid_word_2 = (140, 42, 80, 26)
    noise_speck = (10, 10, 4, 4)              # tiny noise speck
    narrow_dot = (250, 15, 8, 20)             # below min_width
    short_dash = (280, 15, 30, 6)             # below min_height
    small_area_box = (320, 15, 12, 10)        # area 120 < DEFAULT_MIN_BOX_AREA
    margin_line = (5, 10, 14, 260)            # tall vertical margin artifact
    multiline_blob = (40, 30, 120, 180)       # overly tall multi-line blob (60% height)
    wide_border = (10, 270, 460, 20)          # overly wide border (>85% width & aspect > 12)
    thin_rule = (50, 200, 260, 14)            # aspect ratio ~18.6 > max_aspect_ratio

    candidates = [
        valid_word_1,
        noise_speck,
        narrow_dot,
        short_dash,
        small_area_box,
        margin_line,
        multiline_blob,
        wide_border,
        thin_rule,
        valid_word_2,
    ]

    kept = filter_word_boxes(candidates, image_shape)

    assert kept == [valid_word_1, valid_word_2]


def test_filter_word_boxes_respects_custom_thresholds() -> None:
    """Configurable size and aspect-ratio bounds control filtering behavior."""
    assert DEFAULT_MIN_BOX_WIDTH > 0
    assert DEFAULT_MIN_BOX_HEIGHT > 0
    assert DEFAULT_MIN_BOX_AREA > 0
    assert 0.0 < DEFAULT_MAX_HEIGHT_RATIO <= 1.0
    assert 0.0 < DEFAULT_MAX_WIDTH_RATIO <= 1.0
    assert 0.0 < DEFAULT_MIN_ASPECT_RATIO < DEFAULT_MAX_ASPECT_RATIO

    boxes = [(10, 10, 20, 20), (50, 10, 100, 20), (200, 10, 60, 120)]
    kept = filter_word_boxes(
        boxes,
        image_shape=(200, 400),
        min_width=25,
        min_height=15,
        min_area=400,
        max_height_ratio=0.7,
        max_width_ratio=0.9,
        min_aspect_ratio=0.4,
        max_aspect_ratio=6.0,
    )

    assert kept == [(50, 10, 100, 20), (200, 10, 60, 120)]


def test_filter_word_boxes_accepts_3d_image_shape_and_empty_input() -> None:
    """3-tuple (H, W, C) image shapes and empty box sequences work cleanly."""
    assert filter_word_boxes([], (200, 400)) == []
    assert filter_word_boxes([(20, 30, 50, 25)], (200, 400, 3)) == [(20, 30, 50, 25)]


@pytest.mark.parametrize(
    "bad_shape",
    [(0, 400), (200, 0), (-10, 400), (200,), (200, 400, 3, 1), (True, 400)],
)
def test_filter_word_boxes_rejects_invalid_image_shape(bad_shape: tuple) -> None:
    """Invalid image_shape tuples raise ValueError."""
    with pytest.raises(ValueError, match="image_shape"):
        filter_word_boxes([], bad_shape)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_box",
    [(10, 10, 0, 20), (10, 10, 20, -5), (-1, 10, 20, 20), (10, 10, 20)],
)
def test_filter_word_boxes_rejects_malformed_boxes(bad_box: tuple) -> None:
    """Malformed or non-positive bounding boxes raise ValueError."""
    with pytest.raises(ValueError, match="box"):
        filter_word_boxes([bad_box], (200, 400))  # type: ignore[list-item]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_width": 0},
        {"min_height": -1},
        {"min_area": True},
        {"max_height_ratio": 0.0},
        {"max_height_ratio": 1.2},
        {"max_width_ratio": float("nan")},
        {"min_aspect_ratio": 0.0},
        {"min_aspect_ratio": 5.0, "max_aspect_ratio": 2.0},
    ],
)
def test_filter_word_boxes_rejects_invalid_thresholds(kwargs: dict) -> None:
    """Invalid filter threshold parameters raise ValueError."""
    with pytest.raises(ValueError):
        filter_word_boxes([(20, 20, 40, 20)], (200, 400), **kwargs)


def test_detect_word_boxes_segments_multi_word_two_line_paragraph_in_reading_order() -> None:
    """Distinct words across two lines with baseline jitter are detected and sorted top-to-bottom, left-to-right."""
    canvas = np.full((260, 520), 255, dtype=np.uint8)

    # Line 1 with realistic vertical baseline wobble (word 3 sits higher than word 1)
    expected_1 = _draw_synthetic_word(canvas, x=30, y=48, num_letters=4)
    expected_2 = _draw_synthetic_word(canvas, x=150, y=54, num_letters=5)
    expected_3 = _draw_synthetic_word(canvas, x=310, y=44, num_letters=4)

    # Line 2 well below Line 1
    expected_4 = _draw_synthetic_word(canvas, x=35, y=148, num_letters=5)
    expected_5 = _draw_synthetic_word(canvas, x=210, y=142, num_letters=4)

    # Noise dots scattered around the page should be ignored
    canvas[12:15, 18:21] = 0
    canvas[100:103, 250:253] = 0
    canvas[230:234, 480:484] = 0

    snapshot = canvas.copy()
    boxes = detect_word_boxes(canvas)

    expected = [expected_1, expected_2, expected_3, expected_4, expected_5]
    assert len(boxes) == len(expected)
    for got, exp in zip(boxes, expected, strict=True):
        gx, gy, gw, gh = got
        ex, ey, ew, eh = exp
        assert abs(gx - ex) <= 2
        assert abs(gy - ey) <= 2
        assert abs(gw - ew) <= 4
        assert abs(gh - eh) <= 4

    # Input image must not be mutated
    np.testing.assert_array_equal(canvas, snapshot)


def test_detect_word_boxes_bridges_horizontal_ruled_line_cut_through_word() -> None:
    """Words sliced horizontally by 2px line removal remain a single intact word box."""
    canvas = np.full((200, 400), 255, dtype=np.uint8)
    expected = _draw_synthetic_word(canvas, x=60, y=70, num_letters=5, letter_h=30)
    # Simulate a 2px gap left where remove_horizontal_lines erased a ruled line
    canvas[84:86, :] = 255

    boxes = detect_word_boxes(canvas)

    assert len(boxes) == 1
    gx, gy, gw, gh = boxes[0]
    ex, ey, ew, eh = expected
    assert abs(gx - ex) <= 2
    assert abs(gy - ey) <= 2
    assert abs(gw - ew) <= 4
    assert abs(gh - eh) <= 4


def test_detect_word_boxes_returns_empty_list_for_blank_page() -> None:
    """All-white binary image produces zero word boxes."""
    blank = np.full((200, 400), 255, dtype=np.uint8)
    assert detect_word_boxes(blank) == []


def test_detect_word_boxes_can_return_unfiltered_boxes_when_requested() -> None:
    """Setting apply_filter=False exposes raw candidate boxes including small specks."""
    canvas = np.full((200, 400), 255, dtype=np.uint8)
    _draw_synthetic_word(canvas, x=40, y=60, num_letters=4)
    canvas[15:19, 15:19] = 0  # 4x4 noise dot

    filtered = detect_word_boxes(canvas, apply_filter=True)
    unfiltered = detect_word_boxes(canvas, apply_filter=False)

    assert len(filtered) == 1
    assert len(unfiltered) == 2


def test_detect_word_boxes_accepts_custom_dilate_kernel() -> None:
    """Custom dilate_kernel overrides default grouping distance."""
    canvas = np.full((200, 400), 255, dtype=np.uint8)
    _draw_synthetic_word(canvas, x=30, y=60, num_letters=3)
    _draw_synthetic_word(canvas, x=88, y=60, num_letters=3)  # ~22px gap from first word

    separate = detect_word_boxes(canvas, dilate_kernel=(7, 3))
    merged = detect_word_boxes(canvas, dilate_kernel=(31, 3))

    assert len(separate) == 2
    assert len(merged) == 1


@pytest.mark.parametrize("bad_input", ["not-an-array", Image.new("L", (40, 40))])
def test_detect_word_boxes_rejects_non_ndarray(bad_input: object) -> None:
    """Non-ndarray inputs raise TypeError."""
    with pytest.raises(TypeError, match="Expected a numpy array"):
        detect_word_boxes(bad_input)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_array",
    [
        np.zeros((20, 20, 3), dtype=np.uint8),
        np.empty((0, 0), dtype=np.uint8),
        np.zeros((20, 20), dtype=np.float32),
    ],
)
def test_detect_word_boxes_rejects_invalid_images(bad_array: np.ndarray) -> None:
    """detect_word_boxes requires a non-empty 2D uint8 binary image."""
    with pytest.raises(ValueError):
        detect_word_boxes(bad_array)


@pytest.mark.parametrize("bad_kernel", [(0, 3), (5, -1), (5,), (True, 3), (5.5, 3)])
def test_detect_word_boxes_rejects_invalid_dilate_kernel(bad_kernel: object) -> None:
    """dilate_kernel must be a pair of positive integers when provided."""
    canvas = np.full((100, 200), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="dilate_kernel"):
        detect_word_boxes(canvas, dilate_kernel=bad_kernel)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_flag", ["true", 1, 0, None])
def test_detect_word_boxes_rejects_non_bool_apply_filter(bad_flag: object) -> None:
    """apply_filter must be a strict bool."""
    canvas = np.full((100, 200), 255, dtype=np.uint8)
    with pytest.raises(TypeError, match="apply_filter"):
        detect_word_boxes(canvas, apply_filter=bad_flag)  # type: ignore[arg-type]


def test_detect_word_boxes_validates_filter_params_upfront() -> None:
    """Invalid filter thresholds fail fast even on blank images or apply_filter=False."""
    blank = np.full((100, 200), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="min_width"):
        detect_word_boxes(blank, apply_filter=False, min_width=0)

