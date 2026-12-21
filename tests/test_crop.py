"""Unit tests for Stage 1b word box detection and filtering."""

import cv2
import numpy as np
import pytest
from PIL import Image

from copywrite.crop import (
    DEFAULT_CROP_PADDING,
    DEFAULT_CROP_SIZE,
    DEFAULT_MAX_ASPECT_RATIO,
    DEFAULT_MAX_HEIGHT_RATIO,
    DEFAULT_MAX_WIDTH_RATIO,
    DEFAULT_MIN_ASPECT_RATIO,
    DEFAULT_MIN_BOX_AREA,
    DEFAULT_MIN_BOX_HEIGHT,
    DEFAULT_MIN_BOX_WIDTH,
    DEFAULT_NUM_CROPS,
    detect_word_boxes,
    filter_word_boxes,
    normalize_word_crop,
    select_style_crops,
)
from copywrite.preprocess import preprocess_image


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


def test_normalize_word_crop_preserves_aspect_ratio_and_centers_on_white_rgb_canvas() -> None:
    """normalize_word_crop scales preserving aspect ratio onto a 256x64 white RGB canvas."""
    assert DEFAULT_CROP_SIZE == (256, 64)
    assert DEFAULT_NUM_CROPS == 5
    assert DEFAULT_CROP_PADDING >= 0

    # Square 40x40 dark crop should scale to fit available height and center horizontally
    crop = np.zeros((40, 40), dtype=np.uint8)
    snapshot = crop.copy()

    out = normalize_word_crop(crop, padding=4)

    assert isinstance(out, Image.Image)
    assert out.mode == "RGB"
    assert out.size == (256, 64)
    arr = np.asarray(out)
    # Borders are pure white (255, 255, 255)
    assert np.all(arr[:4, :, :] == 255)
    assert np.all(arr[-4:, :, :] == 255)
    assert np.all(arr[:, :90, :] == 255)
    assert np.all(arr[:, -90:, :] == 255)
    # Dark square should span roughly 56x56 centered around x=128, y=32
    ink_ys, ink_xs = np.nonzero(np.any(arr < 200, axis=2))
    ink_w = int(ink_xs.max() - ink_xs.min() + 1)
    ink_h = int(ink_ys.max() - ink_ys.min() + 1)
    assert abs(ink_w - 56) <= 1
    assert abs(ink_h - 56) <= 1
    assert abs((ink_xs.min() + ink_xs.max()) / 2.0 - 127.5) <= 1.5
    assert abs((ink_ys.min() + ink_ys.max()) / 2.0 - 31.5) <= 1.5
    np.testing.assert_array_equal(crop, snapshot)


def test_normalize_word_crop_handles_wide_crops_and_pil_inputs() -> None:
    """Wide word crops constrain by width and accept RGB/RGBA PIL images cleanly."""
    # Very wide 400x20 dark strip should constrain by available width (248px), height ~12px
    wide = np.zeros((20, 400, 3), dtype=np.uint8)
    out = normalize_word_crop(wide, padding=4)

    assert out.size == (256, 64)
    assert out.mode == "RGB"
    arr = np.asarray(out)
    ink_ys, ink_xs = np.nonzero(np.any(arr < 200, axis=2))
    ink_w = int(ink_xs.max() - ink_xs.min() + 1)
    ink_h = int(ink_ys.max() - ink_ys.min() + 1)
    assert abs(ink_w - 248) <= 1
    assert abs(ink_h - 12) <= 1

    # Transparent PIL RGBA input composites onto white
    rgba = Image.new("RGBA", (60, 20), (0, 0, 0, 0))
    for x in range(10, 50):
        for y in range(5, 15):
            rgba.putpixel((x, y), (10, 10, 10, 255))
    pil_out = normalize_word_crop(rgba)
    assert pil_out.size == (256, 64)
    assert pil_out.mode == "RGB"
    assert pil_out.getpixel((0, 0)) == (255, 255, 255)
    assert pil_out.getpixel((128, 32)) == (10, 10, 10)


@pytest.mark.parametrize(
    "bad_input",
    ["not-an-image", 123, None],
)
def test_normalize_word_crop_rejects_invalid_types(bad_input: object) -> None:
    """Unsupported input types raise TypeError."""
    with pytest.raises(TypeError):
        normalize_word_crop(bad_input)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_size": (0, 64)},
        {"target_size": (256, -1)},
        {"padding": -1},
        {"padding": 32},
        {"padding": True},
    ],
)
def test_normalize_word_crop_rejects_invalid_size_or_padding(kwargs: dict) -> None:
    """Invalid target_size or oversized padding raises ValueError."""
    crop = np.zeros((20, 40), dtype=np.uint8)
    with pytest.raises(ValueError):
        normalize_word_crop(crop, **kwargs)


def test_select_style_crops_returns_five_distinct_rgb_crops_when_enough_words_exist() -> None:
    """When >= 5 words are detected, returns 5 distinct 256x64 RGB crops and no warnings."""
    canvas = np.full((300, 620), 255, dtype=np.uint8)
    _draw_synthetic_word(canvas, x=25, y=40, num_letters=4)
    _draw_synthetic_word(canvas, x=140, y=40, num_letters=5)
    _draw_synthetic_word(canvas, x=280, y=40, num_letters=6)
    _draw_synthetic_word(canvas, x=440, y=40, num_letters=4)
    _draw_synthetic_word(canvas, x=30, y=140, num_letters=5)
    _draw_synthetic_word(canvas, x=190, y=140, num_letters=6)
    _draw_synthetic_word(canvas, x=360, y=140, num_letters=5)

    crops, boxes, warnings = select_style_crops(canvas)

    assert len(crops) == 5
    assert len(boxes) == 5
    assert len(set(boxes)) == 5
    assert warnings == []
    for crop in crops:
        assert isinstance(crop, Image.Image)
        assert crop.mode == "RGB"
        assert crop.size == (256, 64)
        # Each crop actually contains dark ink pixels
        assert np.any(np.asarray(crop) < 128)


def test_select_style_crops_repeats_best_crops_and_warns_when_fewer_than_five_words() -> None:
    """When only 2 words exist, repeats best crops to reach 5 and emits a clear warning."""
    canvas = np.full((200, 420), 255, dtype=np.uint8)
    _draw_synthetic_word(canvas, x=30, y=70, num_letters=5)
    _draw_synthetic_word(canvas, x=200, y=70, num_letters=4)

    crops, boxes, warnings = select_style_crops(canvas)

    assert len(crops) == 5
    assert len(boxes) == 5
    assert len(set(boxes)) == 2
    assert len(warnings) == 1
    assert "2" in warnings[0]
    assert "5" in warnings[0]
    for crop in crops:
        assert isinstance(crop, Image.Image)
        assert crop.mode == "RGB"
        assert crop.size == (256, 64)
    # Repeated crops are independent PIL instances
    assert crops[0] is not crops[2]


def test_select_style_crops_raises_value_error_when_zero_words_found() -> None:
    """Blank page with zero detected words raises ValueError."""
    blank = np.full((200, 400), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="No valid word"):
        select_style_crops(blank)


def test_select_style_crops_penalizes_tall_multiline_merged_outlier() -> None:
    """When 5 clean single-line words exist alongside a tall 2-line merge, single words win."""
    canvas = np.full((420, 720), 255, dtype=np.uint8)
    clean_boxes = [
        _draw_synthetic_word(canvas, x=30, y=40, num_letters=6, letter_h=30),
        _draw_synthetic_word(canvas, x=180, y=40, num_letters=6, letter_h=30),
        _draw_synthetic_word(canvas, x=330, y=40, num_letters=6, letter_h=30),
        _draw_synthetic_word(canvas, x=480, y=40, num_letters=6, letter_h=30),
        _draw_synthetic_word(canvas, x=30, y=140, num_letters=6, letter_h=30),
    ]
    # Simulate a tall 2-line merged blob (height=110 vs median=30) with similar width
    _draw_synthetic_word(canvas, x=300, y=220, num_letters=6, letter_h=30)
    _draw_synthetic_word(canvas, x=300, y=300, num_letters=6, letter_h=30)
    canvas[250:300, 340:344] = 0  # touching descender connecting the two lines
    merged_box = (300, 220, 75, 110)

    all_boxes = clean_boxes + [merged_box]
    _, selected_boxes, warnings = select_style_crops(canvas, boxes=all_boxes)

    assert warnings == []
    assert merged_box not in selected_boxes
    assert set(selected_boxes) == set(clean_boxes)


def test_select_style_crops_validates_explicit_boxes_bounds() -> None:
    """Explicitly passed boxes outside image bounds raise ValueError."""
    canvas = np.full((100, 200), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="bounds"):
        select_style_crops(canvas, boxes=[(180, 10, 40, 20)])


def test_stage1_end_to_end_lined_paper_photo_to_five_style_crops() -> None:
    """Stage 1 checkpoint: synthetic lined-paper shadowed photo yields 5 normalized 256x64 RGB crops."""
    height, width = 300, 620
    gradient = np.linspace(125, 240, width, dtype=np.float32)
    paper = np.tile(gradient, (height, 1))
    rgb = np.stack([paper, paper, np.clip(paper + 4, 0, 255)], axis=2).astype(np.uint8)

    # Ruled notebook lines across the full width
    for row in (78, 79, 178, 179):
        rgb[row, :, :] = np.clip(rgb[row, :, :].astype(np.int16) - 70, 0, 255).astype(np.uint8)

    # Draw 6 words sitting on/crossing the ruled lines
    ink_mask = np.full((height, width), 255, dtype=np.uint8)
    _draw_synthetic_word(ink_mask, x=30, y=54, num_letters=4, letter_h=28)
    _draw_synthetic_word(ink_mask, x=150, y=54, num_letters=5, letter_h=28)
    _draw_synthetic_word(ink_mask, x=300, y=54, num_letters=5, letter_h=28)
    _draw_synthetic_word(ink_mask, x=450, y=54, num_letters=4, letter_h=28)
    _draw_synthetic_word(ink_mask, x=40, y=154, num_letters=5, letter_h=28)
    _draw_synthetic_word(ink_mask, x=210, y=154, num_letters=5, letter_h=28)

    stroke_pixels = ink_mask == 0
    rgb[stroke_pixels] = np.clip(
        rgb[stroke_pixels].astype(np.int16) - 105, 0, 255
    ).astype(np.uint8)

    cleaned = preprocess_image(rgb, remove_lines=True)
    crops, boxes, warnings = select_style_crops(cleaned)

    assert len(crops) == 5
    assert len(boxes) == 5
    assert len(set(boxes)) == 5
    assert warnings == []
    for crop in crops:
        assert crop.mode == "RGB"
        assert crop.size == (256, 64)
        assert np.any(np.asarray(crop) < 128)


