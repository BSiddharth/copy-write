"""Stage 1a preprocessing utilities: image loading and adaptive shadow removal."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
ImageInput = str | Path | Image.Image | np.ndarray

__all__ = ["ImageInput", "SUPPORTED_EXTENSIONS", "load_image"]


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
