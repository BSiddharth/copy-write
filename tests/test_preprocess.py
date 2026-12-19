"""Unit tests for Stage 1a image loading and shadow removal utilities."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from copywrite.preprocess import (
    DEFAULT_ADAPTIVE_BLOCK_SIZE,
    DEFAULT_ADAPTIVE_C,
    SUPPORTED_EXTENSIONS,
    binarize_adaptive,
    load_image,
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
