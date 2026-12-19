"""Stage 1a preprocessing utilities: image loading and adaptive shadow removal."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
DEFAULT_ADAPTIVE_BLOCK_SIZE: int = 31
DEFAULT_ADAPTIVE_C: int = 15
ImageInput = str | Path | Image.Image | np.ndarray

__all__ = [
    "DEFAULT_ADAPTIVE_BLOCK_SIZE",
    "DEFAULT_ADAPTIVE_C",
    "ImageInput",
    "SUPPORTED_EXTENSIONS",
    "binarize_adaptive",
    "load_image",
    "to_grayscale",
]


def _pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    """Apply EXIF orientation and convert a PIL image to an opaque RGB uint8 array."""
    oriented = ImageOps.exif_transpose(image)
    has_alpha = oriented.mode in ("RGBA", "LA") or (
        oriented.mode == "P" and "transparency" in oriented.info
    )
    if has_alpha:
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        rgb = oriented.convert("RGB")
    return np.asarray(rgb, dtype=np.uint8).copy()


def load_image(source: ImageInput) -> np.ndarray:
    """Load a supported image input into an independent RGB ``uint8`` numpy array.

    Accepts ``.jpg``, ``.jpeg``, and ``.png`` paths (correcting EXIF orientation),
    PIL images, or ``uint8`` numpy arrays (grayscale, RGB, or RGBA). Transparent
    inputs are composited onto a white background so ink remains readable.
    """
    if isinstance(source, (str, Path)):
        if isinstance(source, str) and not source.strip():
            raise ValueError("Image path must not be empty.")
        path = Path(source)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported image extension '{path.suffix}'. Supported: {supported}."
            )
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        try:
            with Image.open(path) as img:
                return _pil_to_rgb_array(img)
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Could not decode image file '{path}': {exc}") from exc

    if isinstance(source, Image.Image):
        if source.width == 0 or source.height == 0:
            raise ValueError("Input PIL image must have non-zero width and height.")
        return _pil_to_rgb_array(source)

    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise ValueError("Input numpy image must not be empty.")
        if source.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 numpy image array, got dtype {source.dtype}."
            )
        if source.ndim == 2:
            return cv2.cvtColor(np.ascontiguousarray(source), cv2.COLOR_GRAY2RGB)
        if source.ndim == 3 and source.shape[2] == 3:
            return source.copy()
        if source.ndim == 3 and source.shape[2] == 4:
            return _pil_to_rgb_array(Image.fromarray(np.ascontiguousarray(source)))
        raise ValueError(
            f"Expected 2D grayscale or 3D RGB/RGBA uint8 array, got shape {source.shape}."
        )

    raise TypeError(f"Unsupported image input type: {type(source).__name__}.")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a 2D grayscale, RGB, or RGBA ``uint8`` array to 2D grayscale.

    Always returns an independent ``uint8`` array so downstream stages can inspect
    or transform luminance without mutating the original loaded photo.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected a numpy array, got {type(image).__name__}.")
    if image.size == 0:
        raise ValueError("Input numpy image must not be empty.")
    if image.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 numpy image array, got dtype {image.dtype}."
        )
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGBA2GRAY)
    raise ValueError(
        f"Expected 2D grayscale or 3D RGB/RGBA uint8 array, got shape {image.shape}."
    )


def binarize_adaptive(
    gray_img: np.ndarray,
    block_size: int = DEFAULT_ADAPTIVE_BLOCK_SIZE,
    c: float = DEFAULT_ADAPTIVE_C,
) -> np.ndarray:
    """Remove uneven lighting via adaptive Gaussian thresholding.

    Compares each pixel against a Gaussian-weighted mean of its local
    ``block_size × block_size`` neighborhood minus ``c``, outputting ``0`` for dark
    ink strokes and ``255`` for flattened white paper background.
    """
    if not isinstance(gray_img, np.ndarray):
        raise TypeError(f"Expected a numpy array, got {type(gray_img).__name__}.")
    if gray_img.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale image, got shape {gray_img.shape}."
        )
    if gray_img.size == 0:
        raise ValueError("Input grayscale image must not be empty.")
    if gray_img.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 grayscale image array, got dtype {gray_img.dtype}."
        )
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size < 3
        or block_size % 2 == 0
    ):
        raise ValueError(
            f"block_size must be an odd integer >= 3, got {block_size!r}."
        )
    if not isinstance(c, (int, float)) or isinstance(c, bool):
        raise ValueError(f"c must be a real number, got {c!r}.")

    return cv2.adaptiveThreshold(
        np.ascontiguousarray(gray_img),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        float(c),
    )
