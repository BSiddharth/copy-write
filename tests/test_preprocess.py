"""Unit tests for Stage 1a image loading and shadow removal utilities."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from copywrite.preprocess import SUPPORTED_EXTENSIONS, load_image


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
