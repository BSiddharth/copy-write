"""Unit tests for Stage 1a image loading, shadow removal, and ruled-line suppression."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from copywrite.preprocess import (
    DEFAULT_ADAPTIVE_BLOCK_SIZE,
    DEFAULT_ADAPTIVE_C,
    DEFAULT_MIN_LINE_RATIO,
    SUPPORTED_EXTENSIONS,
    binarize_adaptive,
    load_image,
    preprocess_image,
    remove_horizontal_lines,
    to_grayscale,
)


def test_supported_extensions_contains_expected_formats() -> None:
    """Supported extensions match the V1 image formats."""
    assert SUPPORTED_EXTENSIONS == frozenset({".jpg", ".jpeg", ".png"})


@pytest.mark.parametrize("ext", [".jpg", ".jpeg", ".png", ".PNG"])
@pytest.mark.parametrize("as_str", [False, True])
def test_load_image_accepts_supported_file_paths(
    tmp_path: Path, ext: str, as_str: bool
) -> None:
    """Valid .jpg, .jpeg, and .png paths load as RGB uint8 numpy arrays."""
    pixels = np.full((24, 32, 3), 240, dtype=np.uint8)
    pixels[6:18, 10:22] = (20, 40, 120)
    image_path = tmp_path / f"sample{ext}"
    Image.fromarray(pixels).save(image_path)

    source: Path | str = str(image_path) if as_str else image_path
    loaded = load_image(source)

    assert isinstance(loaded, np.ndarray)
    assert loaded.dtype == np.uint8
    assert loaded.ndim == 3
    assert loaded.shape == (24, 32, 3)
    if ext.lower() == ".png":
        np.testing.assert_array_equal(loaded, pixels)


def test_load_image_applies_exif_orientation(tmp_path: Path) -> None:
    """JPEG photos with EXIF orientation metadata are transposed upright."""
    image = Image.new("RGB", (40, 20), (255, 255, 255))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees clockwise
    image_path = tmp_path / "rotated.jpg"
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    loaded = load_image(image_path)

    assert loaded.shape == (40, 20, 3)


def test_load_image_accepts_pil_images() -> None:
    """PIL images in RGB, L, and RGBA modes convert cleanly to RGB arrays."""
    rgb_img = Image.new("RGB", (16, 12), (10, 20, 30))
    gray_img = Image.new("L", (16, 12), 180)
    rgba_img = Image.new("RGBA", (16, 12), (0, 0, 0, 0))
    rgba_img.putpixel((4, 5), (10, 10, 10, 255))

    rgb_out = load_image(rgb_img)
    gray_out = load_image(gray_img)
    rgba_out = load_image(rgba_img)

    assert rgb_out.shape == (12, 16, 3)
    assert rgb_out.dtype == np.uint8
    np.testing.assert_array_equal(rgb_out[0, 0], [10, 20, 30])

    assert gray_out.shape == (12, 16, 3)
    assert gray_out.dtype == np.uint8
    np.testing.assert_array_equal(gray_out[0, 0], [180, 180, 180])

    assert rgba_out.shape == (12, 16, 3)
    assert rgba_out.dtype == np.uint8
    # Transparent background composites onto white rather than black.
    np.testing.assert_array_equal(rgba_out[0, 0], [255, 255, 255])
    np.testing.assert_array_equal(rgba_out[5, 4], [10, 10, 10])


@pytest.mark.parametrize("size", [(0, 10), (10, 0), (0, 0)])
def test_load_image_rejects_zero_dimension_pil_images(
    size: tuple[int, int],
) -> None:
    """PIL images with zero width or zero height raise ValueError."""
    empty_img = Image.new("RGB", size)
    with pytest.raises(ValueError, match="non-zero width and height"):
        load_image(empty_img)


def test_load_image_composites_palette_and_pa_transparency_onto_white(
    tmp_path: Path,
) -> None:
    """Indexed P PNGs with tRNS and in-memory PA images composite onto white."""
    palette = [0, 0, 0, 20, 30, 40] + [0] * 762

    indexed = Image.new("P", (16, 12), 0)
    indexed.putpalette(palette)
    indexed.putpixel((4, 5), 1)
    indexed_path = tmp_path / "indexed_transparent.png"
    indexed.save(indexed_path, format="PNG", transparency=0)

    pa_img = Image.new("PA", (16, 12), (0, 0))
    pa_img.putpalette(palette)
    pa_img.putpixel((4, 5), (1, 255))

    indexed_out = load_image(indexed_path)
    pa_out = load_image(pa_img)

    assert indexed_out.shape == (12, 16, 3)
    assert indexed_out.dtype == np.uint8
    np.testing.assert_array_equal(indexed_out[0, 0], [255, 255, 255])
    np.testing.assert_array_equal(indexed_out[5, 4], [20, 30, 40])

    assert pa_out.shape == (12, 16, 3)
    assert pa_out.dtype == np.uint8
    np.testing.assert_array_equal(pa_out[0, 0], [255, 255, 255])
    np.testing.assert_array_equal(pa_out[5, 4], [20, 30, 40])


def test_load_image_accepts_numpy_arrays_without_mutating_input() -> None:
    """RGB, grayscale, RGBA, and non-contiguous numpy arrays return independent RGB copies."""
    rgb = np.full((12, 16, 3), 220, dtype=np.uint8)
    rgb[:, 0] = (15, 25, 35)
    rgb_snapshot = rgb.copy()

    gray = np.full((12, 16), 150, dtype=np.uint8)
    gray_snapshot = gray.copy()

    rgba = np.zeros((12, 16, 4), dtype=np.uint8)
    rgba[3, 4] = (12, 14, 16, 255)
    rgba_snapshot = rgba.copy()

    non_contiguous = rgb[:, ::-1, :]

    rgb_out = load_image(rgb)
    rgb_out[0, 0] = (0, 0, 0)
    np.testing.assert_array_equal(rgb, rgb_snapshot)

    gray_out = load_image(gray)
    gray_out[0, 0] = (0, 0, 0)
    assert gray_out.shape == (12, 16, 3)
    np.testing.assert_array_equal(gray_out[1, 1], [150, 150, 150])
    np.testing.assert_array_equal(gray, gray_snapshot)

    rgba_out = load_image(rgba)
    assert rgba_out.shape == (12, 16, 3)
    np.testing.assert_array_equal(rgba_out[0, 0], [255, 255, 255])
    np.testing.assert_array_equal(rgba_out[3, 4], [12, 14, 16])
    np.testing.assert_array_equal(rgba, rgba_snapshot)

    flipped_out = load_image(non_contiguous)
    assert flipped_out.shape == (12, 16, 3)
    np.testing.assert_array_equal(
        flipped_out[:, -1], np.full((12, 3), (15, 25, 35), dtype=np.uint8)
    )


@pytest.mark.parametrize("filename", ["sample.bmp", "sample.gif", "notes.txt", "no_extension"])
@pytest.mark.parametrize("create_file", [False, True])
def test_load_image_rejects_unsupported_extensions(
    tmp_path: Path, filename: str, create_file: bool
) -> None:
    """Unsupported file extensions raise ValueError whether or not the file exists."""
    target = tmp_path / filename
    if create_file:
        target.write_bytes(b"placeholder")

    with pytest.raises(ValueError, match="Unsupported image extension"):
        load_image(target)


def test_load_image_rejects_missing_file_or_directory(tmp_path: Path) -> None:
    """Missing files and directory paths with valid extensions raise FileNotFoundError."""
    missing = tmp_path / "does_not_exist.png"
    folder = tmp_path / "folder.png"
    folder.mkdir()

    with pytest.raises(FileNotFoundError, match="Image file not found"):
        load_image(missing)

    with pytest.raises(FileNotFoundError, match="Image file not found"):
        load_image(folder)


def test_load_image_rejects_empty_path_and_corrupted_file(tmp_path: Path) -> None:
    """Empty path strings and unreadable image bytes raise ValueError."""
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-a-valid-png")

    with pytest.raises(ValueError, match="empty"):
        load_image("")

    with pytest.raises(ValueError, match="empty"):
        load_image("   ")

    with pytest.raises(ValueError, match="Could not decode image"):
        load_image(corrupt)


@pytest.mark.parametrize(
    "bad_array",
    [
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((8, 8, 3), dtype=np.float32),
        np.zeros((8,), dtype=np.uint8),
        np.zeros((8, 8, 2), dtype=np.uint8),
    ],
)
def test_load_image_rejects_invalid_arrays(bad_array: np.ndarray) -> None:
    """Empty, non-uint8, or malformed channel arrays raise ValueError."""
    with pytest.raises(ValueError):
        load_image(bad_array)


@pytest.mark.parametrize("bad_input", [None, 123])
def test_load_image_rejects_invalid_types(bad_input: object) -> None:
    """Non-path, non-image, non-array inputs raise TypeError."""
    with pytest.raises(TypeError, match="Unsupported image input type"):
        load_image(bad_input)  # type: ignore[arg-type]


def test_to_grayscale_converts_rgb_and_rgba_to_2d_uint8() -> None:
    """RGB and RGBA images convert to 2D uint8 grayscale preserving ink contrast."""
    rgb = np.full((20, 30, 3), (240, 235, 225), dtype=np.uint8)
    rgb[5:15, 10:15] = (15, 25, 90)

    rgba = np.full((20, 30, 4), (240, 235, 225, 255), dtype=np.uint8)
    rgba[5:15, 10:15] = (15, 25, 90, 255)

    gray_from_rgb = to_grayscale(rgb)
    gray_from_rgba = to_grayscale(rgba)

    assert gray_from_rgb.shape == (20, 30)
    assert gray_from_rgb.dtype == np.uint8
    assert gray_from_rgb[10, 12] < gray_from_rgb[0, 0]

    assert gray_from_rgba.shape == (20, 30)
    assert gray_from_rgba.dtype == np.uint8
    assert gray_from_rgba[10, 12] < gray_from_rgba[0, 0]


def test_to_grayscale_composites_transparent_rgba_onto_white() -> None:
    """Transparent RGBA pixels composite onto white rather than becoming black ink."""
    rgba = np.zeros((12, 16, 4), dtype=np.uint8)
    rgba[5, 4] = (10, 10, 10, 255)
    rgba[6, 6] = (0, 0, 0, 128)
    snapshot = rgba.copy()

    out = to_grayscale(rgba)

    assert out.shape == (12, 16)
    assert out.dtype == np.uint8
    assert out[0, 0] == 255
    assert out[5, 4] == 10
    assert 100 <= int(out[6, 6]) <= 150
    np.testing.assert_array_equal(rgba, snapshot)


def test_to_grayscale_returns_independent_copy_for_2d_input() -> None:
    """Passing a 2D grayscale array returns a copy without sharing memory."""
    gray = np.full((16, 16), 190, dtype=np.uint8)
    gray[4:8, 4:8] = 30
    snapshot = gray.copy()

    out = to_grayscale(gray)
    out[0, 0] = 0

    np.testing.assert_array_equal(gray, snapshot)
    assert out[4, 4] == 30


@pytest.mark.parametrize("bad_input", ["not-an-array", Image.new("RGB", (4, 4))])
def test_to_grayscale_rejects_non_ndarray_inputs(bad_input: object) -> None:
    """Non-ndarray inputs raise TypeError in to_grayscale."""
    with pytest.raises(TypeError, match="Expected a numpy array"):
        to_grayscale(bad_input)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_array",
    [
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
        np.zeros((10,), dtype=np.uint8),
        np.zeros((10, 10, 2), dtype=np.uint8),
    ],
)
def test_to_grayscale_rejects_invalid_arrays(bad_array: np.ndarray) -> None:
    """Empty, non-uint8, or malformed channel arrays raise ValueError."""
    with pytest.raises(ValueError):
        to_grayscale(bad_array)


def test_binarize_adaptive_removes_synthetic_shadow_gradient_and_preserves_strokes() -> None:
    """Adaptive Gaussian thresholding flattens uneven shadows while keeping dark strokes."""
    assert DEFAULT_ADAPTIVE_BLOCK_SIZE == 31
    assert DEFAULT_ADAPTIVE_C == 15

    height, width = 200, 400
    gradient = np.linspace(80, 245, width, dtype=np.float32)
    img = np.tile(gradient, (height, 1)).astype(np.uint8)

    stroke_mask = np.zeros((height, width), dtype=bool)
    stroke_mask[50:150, 40:45] = True
    stroke_mask[50:150, 200:205] = True
    stroke_mask[50:150, 350:355] = True
    stroke_mask[98:103, 40:355] = True
    img[stroke_mask] = np.clip(img[stroke_mask].astype(np.int16) - 65, 0, 255).astype(
        np.uint8
    )
    snapshot = img.copy()

    out = binarize_adaptive(img)

    assert out.shape == (height, width)
    assert out.dtype == np.uint8
    assert set(np.unique(out)) == {0, 255}
    assert np.all(out[~stroke_mask] == 255)
    assert np.all(out[stroke_mask] == 0)
    np.testing.assert_array_equal(img, snapshot)


@pytest.mark.parametrize("intensity", [240, 110])
def test_binarize_adaptive_uniform_paper_becomes_pure_white(intensity: int) -> None:
    """Uniform light or shadowed blank paper binarizes to pure white."""
    blank = np.full((64, 64), intensity, dtype=np.uint8)

    out = binarize_adaptive(blank)

    assert out.shape == (64, 64)
    assert out.dtype == np.uint8
    assert np.all(out == 255)


@pytest.mark.parametrize(("block_size", "c"), [(21, 10), (21, 12.5)])
def test_binarize_adaptive_accepts_custom_parameters(
    block_size: int, c: float
) -> None:
    """Custom odd block sizes and numeric C offsets produce binary uint8 output."""
    img = np.full((80, 80), 210, dtype=np.uint8)
    img[20:60, 38:42] = 40

    out = binarize_adaptive(img, block_size=block_size, c=c)

    assert out.shape == (80, 80)
    assert out.dtype == np.uint8
    assert set(np.unique(out)) == {0, 255}
    assert np.all(out[20:60, 38:42] == 0)


def test_binarize_adaptive_rejects_non_ndarray_input() -> None:
    """Non-ndarray input raises TypeError in binarize_adaptive."""
    with pytest.raises(TypeError, match="Expected a numpy array"):
        binarize_adaptive("not-an-array")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_array",
    [
        np.zeros((20, 20, 3), dtype=np.uint8),
        np.empty((0, 0), dtype=np.uint8),
        np.zeros((20, 20), dtype=np.float32),
    ],
)
def test_binarize_adaptive_rejects_invalid_images(bad_array: np.ndarray) -> None:
    """binarize_adaptive requires a non-empty 2D uint8 grayscale image."""
    with pytest.raises(ValueError):
        binarize_adaptive(bad_array)


@pytest.mark.parametrize("bad_block_size", [1, 2, 0, -5, 30, True, 31.0])
def test_binarize_adaptive_rejects_invalid_block_size(bad_block_size: object) -> None:
    """block_size must be an odd integer >= 3 (and not a bool)."""
    img = np.full((40, 40), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="block_size"):
        binarize_adaptive(img, block_size=bad_block_size)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_c",
    [True, False, "15", None, float("nan"), float("inf"), float("-inf")],
)
def test_binarize_adaptive_rejects_invalid_c(bad_c: object) -> None:
    """Non-numeric, boolean, and non-finite values are rejected for c."""
    img = np.full((40, 40), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="c"):
        binarize_adaptive(img, c=bad_c)  # type: ignore[arg-type]


def test_stage1a_shadowed_photo_roundtrip_from_disk(tmp_path: Path) -> None:
    """Loading, grayscaling, and binarizing a shadowed RGB PNG keeps only dark ink."""
    height, width = 180, 360
    grad = np.linspace(90, 245, width, dtype=np.float32)
    base_gray = np.tile(grad, (height, 1))
    rgb = np.stack(
        [
            np.clip(base_gray - 4, 0, 255),
            base_gray,
            np.clip(base_gray + 6, 0, 255),
        ],
        axis=2,
    ).astype(np.uint8)

    stroke_mask = np.zeros((height, width), dtype=bool)
    stroke_mask[40:140, 50:55] = True
    stroke_mask[40:140, 180:185] = True
    stroke_mask[40:140, 305:310] = True
    stroke_mask[88:93, 50:310] = True
    # Subtract strongly in RGB so dark blue ink remains well below local shadowed paper.
    rgb[stroke_mask] = np.clip(
        rgb[stroke_mask].astype(np.int16) - np.array([85, 75, 45]), 0, 255
    ).astype(np.uint8)

    photo_path = tmp_path / "shadowed_note.png"
    Image.fromarray(rgb).save(photo_path)

    loaded = load_image(photo_path)
    gray = to_grayscale(loaded)
    binary = binarize_adaptive(gray)

    assert binary.shape == (height, width)
    assert binary.dtype == np.uint8
    assert set(np.unique(binary)) == {0, 255}
    assert np.all(binary[~stroke_mask] == 255)
    assert np.all(binary[stroke_mask] == 0)


def test_remove_horizontal_lines_erases_full_width_lines_and_preserves_crossing_vertical_strokes() -> None:
    """Morphological opening removes full-width ruled lines while keeping vertical and short strokes."""
    assert DEFAULT_MIN_LINE_RATIO == 0.25

    height, width = 200, 400
    binary = np.full((height, width), 255, dtype=np.uint8)

    line_mask = np.zeros((height, width), dtype=bool)
    line_mask[70:72, :] = True
    line_mask[140:142, :] = True

    stroke_mask = np.zeros((height, width), dtype=bool)
    stroke_mask[45:165, 80:85] = True
    stroke_mask[45:165, 220:225] = True
    stroke_mask[95:100, 205:240] = True

    binary[line_mask] = 0
    binary[stroke_mask] = 0
    snapshot = binary.copy()

    out = remove_horizontal_lines(binary)

    assert out.shape == (height, width)
    assert out.dtype == np.uint8
    assert set(np.unique(out)) == {0, 255}
    assert np.all(out[line_mask & ~stroke_mask] == 255)
    assert np.all(out[stroke_mask & ~line_mask] == 0)
    assert np.all(out[95:100, 205:240] == 0)
    np.testing.assert_array_equal(binary, snapshot)


def test_remove_horizontal_lines_respects_min_line_ratio_threshold_and_edges() -> None:
    """Even kernel width erases exact-threshold lines without shifting or eating edge strokes."""
    binary = np.full((80, 200), 255, dtype=np.uint8)
    binary[10, 50:100] = 0      # exact 50px middle line (= 0.25 * 200)
    binary[20, 50:99] = 0       # 49px middle line (< 0.25 * 200)
    binary[30, 0:50] = 0        # exact 50px line touching left edge
    binary[35, 150:200] = 0     # exact 50px line touching right edge
    binary[45, 0:30] = 0        # 30px stroke touching left edge
    binary[50, 170:200] = 0     # 30px stroke touching right edge
    binary[5:25, 101] = 0       # vertical stroke after 1px white gap at x=100

    out = remove_horizontal_lines(binary, min_line_ratio=0.25)

    assert np.sum(out[10, 50:100] == 0) == 0
    assert np.sum(out[20, 50:99] == 0) == 49
    assert np.sum(out[30, 0:50] == 0) == 0
    assert np.sum(out[35, 150:200] == 0) == 0
    assert np.sum(out[45, 0:30] == 0) == 30
    assert np.sum(out[50, 170:200] == 0) == 30
    assert np.sum(out[5:25, 101] == 0) == 20
    assert out[10, 100] == 255


def test_remove_horizontal_lines_accepts_custom_min_line_ratio_and_narrow_images() -> None:
    """Custom ratios, integer 1, narrow widths below floor, and non-contiguous views all behave cleanly."""
    img = np.full((60, 200), 255, dtype=np.uint8)
    img[10, 20:100] = 0   # 80px line
    img[25, 10:130] = 0   # 120px line
    img[40, 0:199] = 0    # 199px line
    img[50, 0:200] = 0    # 200px full-width line

    out_half = remove_horizontal_lines(img, min_line_ratio=0.5)
    assert np.sum(out_half[10, 20:100] == 0) == 80
    assert np.sum(out_half[25, 10:130] == 0) == 0

    out_full = remove_horizontal_lines(img, min_line_ratio=1)
    assert np.sum(out_full[40, 0:199] == 0) == 199
    assert np.sum(out_full[50, 0:200] == 0) == 0

    narrow = np.full((20, 10), 255, dtype=np.uint8)
    narrow[10, :] = 0
    out_narrow = remove_horizontal_lines(narrow)
    assert out_narrow.shape == (20, 10)
    assert np.sum(out_narrow[10, :] == 0) == 10

    flipped_base = np.full((40, 200), 255, dtype=np.uint8)
    flipped_base[15, :] = 0
    flipped_base[5:35, 30:34] = 0
    flipped_snapshot = flipped_base.copy()
    flipped_view = flipped_base[:, ::-1]

    out_flipped = remove_horizontal_lines(flipped_view)
    assert out_flipped.shape == (40, 200)
    assert np.sum(out_flipped[15, :160] == 0) == 0
    assert np.all(out_flipped[5:15, 166:170] == 0)
    assert np.all(out_flipped[16:35, 166:170] == 0)
    np.testing.assert_array_equal(flipped_base, flipped_snapshot)


def test_remove_horizontal_lines_enforces_15px_minimum_kernel_floor() -> None:
    """Kernel width is clamped to 15px when width * min_line_ratio is smaller."""
    binary = np.full((40, 40), 255, dtype=np.uint8)
    binary[10, 5:19] = 0  # 14px horizontal line (< 15px floor)
    binary[25, 5:20] = 0  # 15px horizontal line (== 15px floor)

    out = remove_horizontal_lines(binary, min_line_ratio=0.25)

    assert np.sum(out[10, 5:19] == 0) == 14
    assert np.sum(out[25, 5:20] == 0) == 0


def test_remove_horizontal_lines_erases_tilted_and_micro_broken_ruled_lines() -> None:
    """Slightly tilted phone-camera ruled lines and thin broken rules are erased while keeping strokes."""
    import cv2

    height, width = 300, 800
    binary = np.full((height, width), 255, dtype=np.uint8)

    # Draw two thin ruled lines tilted by ~-1.5 deg and ~+2.0 deg (realistic phone photo skew)
    line_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.line(line_mask, (0, 100), (width - 1, 79), 255, thickness=2)
    cv2.line(line_mask, (0, 200), (width - 1, 228), 255, thickness=2)
    # Add small 2px binarization breaks along the ruled lines
    line_mask[:, 250:252] = 0
    line_mask[:, 520:522] = 0
    binary[line_mask > 0] = 0

    # Draw vertical letter strokes crossing both tilted lines
    stroke_mask = np.zeros((height, width), dtype=bool)
    stroke_mask[60:140, 120:126] = True
    stroke_mask[60:140, 400:406] = True
    stroke_mask[175:255, 300:306] = True
    binary[stroke_mask] = 0

    out = remove_horizontal_lines(binary)

    line_only = (line_mask > 0) & ~stroke_mask
    # Vast majority (>95%) of tilted ruled-line pixels outside letter strokes must be removed
    remaining_line_ratio = float(np.mean(out[line_only] == 0))
    assert remaining_line_ratio < 0.05
    # Crossing vertical letter strokes remain completely intact (even across the intersection!)
    assert np.all(out[stroke_mask] == 0)


@pytest.mark.parametrize("bad_angle", [-1.0, 50.0, True, "10", float("nan"), float("inf")])
def test_remove_horizontal_lines_rejects_invalid_max_line_angle(bad_angle: object) -> None:
    """max_line_angle must be a finite real number in [0, 45]."""
    img = np.full((40, 200), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="max_line_angle"):
        remove_horizontal_lines(img, max_line_angle=bad_angle)  # type: ignore[arg-type]


def test_remove_horizontal_lines_blank_white_image_stays_white() -> None:
    """An all-white binary image remains pure white after line suppression."""
    blank = np.full((64, 128), 255, dtype=np.uint8)

    out = remove_horizontal_lines(blank)

    assert out.shape == (64, 128)
    assert out.dtype == np.uint8
    assert np.all(out == 255)


@pytest.mark.parametrize("bad_input", ["not-an-array", Image.new("L", (16, 16))])
def test_remove_horizontal_lines_rejects_non_ndarray_input(bad_input: object) -> None:
    """Non-ndarray inputs raise TypeError in remove_horizontal_lines."""
    with pytest.raises(TypeError, match="Expected a numpy array"):
        remove_horizontal_lines(bad_input)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_array",
    [
        np.zeros((20, 20, 3), dtype=np.uint8),
        np.empty((0, 0), dtype=np.uint8),
        np.zeros((20, 20), dtype=np.float32),
    ],
)
def test_remove_horizontal_lines_rejects_invalid_images(bad_array: np.ndarray) -> None:
    """remove_horizontal_lines requires a non-empty 2D uint8 binary image."""
    with pytest.raises(ValueError):
        remove_horizontal_lines(bad_array)


@pytest.mark.parametrize(
    "bad_ratio",
    [0, 0.0, -0.25, 1.01, True, False, "0.25", None, float("nan"), float("inf"), float("-inf")],
)
def test_remove_horizontal_lines_rejects_invalid_min_line_ratio(bad_ratio: object) -> None:
    """min_line_ratio must be a finite real number in (0, 1]."""
    img = np.full((40, 200), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="min_line_ratio"):
        remove_horizontal_lines(img, min_line_ratio=bad_ratio)  # type: ignore[arg-type]


def test_preprocess_image_removes_ruled_lines_by_default_and_preserves_when_disabled(
    tmp_path: Path,
) -> None:
    """End-to-end Stage 1a strips shadows and ruled lines unless remove_lines=False."""
    height, width = 200, 400
    gradient = np.linspace(110, 240, width, dtype=np.float32)
    paper = np.tile(gradient, (height, 1))
    rgb = np.stack(
        [paper, paper, np.clip(paper + 5, 0, 255)],
        axis=2,
    ).astype(np.uint8)

    line_rows = [70, 71, 140, 141]
    line_mask = np.zeros((height, width), dtype=bool)
    line_mask[line_rows, :] = True
    rgb[line_mask] = np.clip(rgb[line_mask].astype(np.int16) - 70, 0, 255).astype(
        np.uint8
    )

    stroke_mask = np.zeros((height, width), dtype=bool)
    stroke_mask[45:165, 80:85] = True
    stroke_mask[45:165, 220:225] = True
    stroke_mask[95:100, 205:240] = True
    rgb[stroke_mask] = np.clip(rgb[stroke_mask].astype(np.int16) - 95, 0, 255).astype(
        np.uint8
    )

    photo_path = tmp_path / "lined_note.png"
    Image.fromarray(rgb).save(photo_path)

    background_mask = ~stroke_mask & ~line_mask
    line_only_mask = line_mask & ~stroke_mask
    stroke_only_mask = stroke_mask & ~line_mask

    cleaned = preprocess_image(photo_path)
    assert cleaned.shape == (height, width)
    assert cleaned.dtype == np.uint8
    assert set(np.unique(cleaned)) == {0, 255}
    assert np.all(cleaned[background_mask] == 255)
    assert np.all(cleaned[line_only_mask] == 255)
    assert np.all(cleaned[stroke_only_mask] == 0)

    with_lines = preprocess_image(photo_path, remove_lines=False)
    assert with_lines.shape == (height, width)
    assert with_lines.dtype == np.uint8
    assert set(np.unique(with_lines)) == {0, 255}
    assert np.all(with_lines[background_mask] == 255)
    assert np.all(with_lines[line_only_mask] == 0)
    assert np.all(with_lines[stroke_only_mask] == 0)


def test_preprocess_image_accepts_str_pil_and_numpy_inputs_without_mutating(
    tmp_path: Path,
) -> None:
    """preprocess_image accepts paths, PIL images, RGB arrays, and grayscale arrays."""
    rgb = np.full((80, 160, 3), 235, dtype=np.uint8)
    rgb[30:32, :] = 60
    rgb[15:65, 50:54] = 20
    gray = to_grayscale(rgb)
    rgb_snapshot = rgb.copy()
    gray_snapshot = gray.copy()

    image_path = tmp_path / "sample_lined.png"
    pil_img = Image.fromarray(rgb)
    pil_img.save(image_path)

    out_str = preprocess_image(str(image_path))
    out_path = preprocess_image(image_path)
    out_pil = preprocess_image(pil_img)
    out_rgb = preprocess_image(rgb)
    out_gray = preprocess_image(gray)

    for out in (out_str, out_path, out_pil, out_rgb, out_gray):
        assert out.shape == (80, 160)
        assert out.dtype == np.uint8
        assert set(np.unique(out)) == {0, 255}

    np.testing.assert_array_equal(out_str, out_path)
    np.testing.assert_array_equal(out_path, out_pil)
    np.testing.assert_array_equal(out_pil, out_rgb)
    np.testing.assert_array_equal(rgb, rgb_snapshot)
    np.testing.assert_array_equal(gray, gray_snapshot)


def test_preprocess_image_forwards_min_line_ratio() -> None:
    """Custom min_line_ratio controls the horizontal line length threshold."""
    img = np.full((120, 200, 3), 230, dtype=np.uint8)
    img[60:62, 60:140] = 50   # 80px horizontal line (40% of width)
    img[20:100, 30:35] = 20   # dark vertical stroke

    removed = preprocess_image(img, min_line_ratio=0.25)
    kept = preprocess_image(img, min_line_ratio=0.5)

    assert np.all(removed[60:62, 60:140] == 255)
    assert np.all(removed[20:100, 30:35] == 0)
    assert np.all(kept[60:62, 60:140] == 0)
    assert np.all(kept[20:100, 30:35] == 0)


def test_preprocess_image_forwards_c_offset() -> None:
    """Custom c offset is forwarded to adaptive thresholding."""
    img = np.full((120, 200, 3), 230, dtype=np.uint8)
    img[20:100, 98:102] = 216  # 14 intensity units darker than paper

    sensitive = preprocess_image(img, remove_lines=False, block_size=31, c=5)
    strict = preprocess_image(img, remove_lines=False, block_size=31, c=15)

    assert np.all(sensitive[20:100, 98:102] == 0)
    assert np.all(strict[20:100, 98:102] == 255)


def test_preprocess_image_forwards_block_size() -> None:
    """Custom block_size is forwarded to adaptive thresholding."""
    img = np.full((120, 200, 3), 230, dtype=np.uint8)
    img[50:65, 90:105] = 20  # solid 15x15 dark patch

    small_block = preprocess_image(img, remove_lines=False, block_size=5, c=15)
    large_block = preprocess_image(img, remove_lines=False, block_size=31, c=15)

    assert small_block[57, 97] == 255
    assert large_block[57, 97] == 0


@pytest.mark.parametrize("bad_flag", ["false", 1, 0, None])
def test_preprocess_image_rejects_non_bool_remove_lines(bad_flag: object) -> None:
    """remove_lines must be a strict bool."""
    img = np.full((40, 80, 3), 230, dtype=np.uint8)
    with pytest.raises(TypeError, match="remove_lines"):
        preprocess_image(img, remove_lines=bad_flag)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_ratio", [-0.1, 1.5, True])
def test_preprocess_image_rejects_invalid_min_line_ratio_even_when_disabled(
    bad_ratio: object,
) -> None:
    """min_line_ratio is validated upfront even when remove_lines=False."""
    img = np.full((40, 80, 3), 230, dtype=np.uint8)
    with pytest.raises(ValueError, match="min_line_ratio"):
        preprocess_image(
            img,
            remove_lines=False,
            min_line_ratio=bad_ratio,  # type: ignore[arg-type]
        )


def test_preprocess_image_propagates_path_errors(tmp_path: Path) -> None:
    """Missing files and unsupported extensions surface load_image errors cleanly."""
    with pytest.raises(FileNotFoundError, match="Image file not found"):
        preprocess_image(tmp_path / "missing.png")

    with pytest.raises(ValueError, match="Unsupported image extension"):
        preprocess_image(tmp_path / "note.bmp")
