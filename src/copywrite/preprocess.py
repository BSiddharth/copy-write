"""Stage 1a preprocessing utilities: loading, shadow removal, and line suppression."""

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
DEFAULT_ADAPTIVE_BLOCK_SIZE: int = 31
DEFAULT_ADAPTIVE_C: int = 15
DEFAULT_MIN_LINE_RATIO: float = 0.25
DEFAULT_MAX_LINE_ANGLE: float = 10.0
_MIN_LINE_KERNEL_WIDTH: int = 15
ImageInput = str | Path | Image.Image | np.ndarray

__all__ = [
    "DEFAULT_ADAPTIVE_BLOCK_SIZE",
    "DEFAULT_ADAPTIVE_C",
    "DEFAULT_MAX_LINE_ANGLE",
    "DEFAULT_MIN_LINE_RATIO",
    "ImageInput",
    "SUPPORTED_EXTENSIONS",
    "binarize_adaptive",
    "load_image",
    "preprocess_image",
    "remove_horizontal_lines",
    "to_grayscale",
]


def _pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    """Apply EXIF orientation and convert a PIL image to an opaque RGB uint8 array."""
    oriented = ImageOps.exif_transpose(image)
    if oriented.has_transparency_data:
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        rgb = oriented.convert("RGB")
    return np.array(rgb, dtype=np.uint8)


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
            return cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
        if source.ndim == 3 and source.shape[2] == 3:
            return source.copy()
        if source.ndim == 3 and source.shape[2] == 4:
            return _pil_to_rgb_array(Image.fromarray(source))
        raise ValueError(
            f"Expected 2D grayscale or 3D RGB/RGBA uint8 array, got shape {source.shape}."
        )

    raise TypeError(f"Unsupported image input type: {type(source).__name__}.")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a 2D grayscale, RGB, or RGBA ``uint8`` array to 2D grayscale.

    Transparent RGBA inputs are composited onto a white background so ink stays
    readable (matching ``load_image``). Always returns an independent ``uint8``
    array so downstream stages can inspect or transform luminance without
    mutating the original loaded photo.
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
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        rgb = _pil_to_rgb_array(Image.fromarray(image))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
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
    if not isinstance(c, (int, float)) or isinstance(c, bool) or not math.isfinite(c):
        raise ValueError(f"c must be a finite real number, got {c!r}.")

    return cv2.adaptiveThreshold(
        gray_img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        float(c),
    )


def _validate_min_line_ratio(min_line_ratio: float) -> float:
    """Validate that min_line_ratio is a finite real number in (0, 1]."""
    if (
        not isinstance(min_line_ratio, (int, float))
        or isinstance(min_line_ratio, bool)
        or not math.isfinite(min_line_ratio)
        or not (0.0 < min_line_ratio <= 1.0)
    ):
        raise ValueError(
            f"min_line_ratio must be a finite number in (0, 1], got {min_line_ratio!r}."
        )
    return float(min_line_ratio)


def _validate_max_line_angle(max_line_angle: float) -> float:
    """Validate that max_line_angle is a finite real number in [0, 45] degrees."""
    if (
        not isinstance(max_line_angle, (int, float))
        or isinstance(max_line_angle, bool)
        or not math.isfinite(max_line_angle)
        or not (0.0 <= max_line_angle <= 45.0)
    ):
        raise ValueError(
            f"max_line_angle must be a finite number in [0, 45], got {max_line_angle!r}."
        )
    return float(max_line_angle)


def remove_horizontal_lines(
    binary_img: np.ndarray,
    min_line_ratio: float = DEFAULT_MIN_LINE_RATIO,
    *,
    max_line_angle: float = DEFAULT_MAX_LINE_ANGLE,
) -> np.ndarray:
    """Suppress ruled notebook lines using morphological opening and tilted Hough detection.

    First applies exact horizontal morphological opening to strip unbroken 0-degree
    lines at least ``max(15, int(width * min_line_ratio))`` pixels wide. When
    ``max_line_angle > 0``, follows with a Probabilistic Hough pass over the
    residual ink to catch slightly tilted or micro-broken phone-camera ruled
    lines (within ``±max_line_angle`` degrees) while preserving taller crossing
    vertical letter strokes via vertical morphological protection.
    """
    if not isinstance(binary_img, np.ndarray):
        raise TypeError(f"Expected a numpy array, got {type(binary_img).__name__}.")
    if binary_img.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale/binary image, got shape {binary_img.shape}."
        )
    if binary_img.size == 0:
        raise ValueError("Input binary image must not be empty.")
    if binary_img.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 binary image array, got dtype {binary_img.dtype}."
        )
    ratio = _validate_min_line_ratio(min_line_ratio)
    max_angle = _validate_max_line_angle(max_line_angle)

    height, width = binary_img.shape
    kernel_width = max(_MIN_LINE_KERNEL_WIDTH, int(width * ratio))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    erode_anchor = (kernel_width // 2, 0)
    dilate_anchor = (kernel_width - 1 - kernel_width // 2, 0)
    inv = cv2.bitwise_not(binary_img)
    eroded = cv2.erode(
        inv,
        kernel,
        anchor=erode_anchor,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    lines = cv2.dilate(
        eroded,
        kernel,
        anchor=dilate_anchor,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    cleaned_inv = cv2.subtract(inv, lines)

    if max_angle > 0.0 and np.any(cleaned_inv):
        max_line_h = max(5, min(11, int(round(height * 0.012)) | 1))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max_line_h))
        thick_strokes = cv2.morphologyEx(
            cleaned_inv,
            cv2.MORPH_OPEN,
            vert_kernel,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        thin_ink = cv2.subtract(cleaned_inv, thick_strokes)

        max_gap = min(20, max(0, kernel_width // 15))
        detected = cv2.HoughLinesP(
            cleaned_inv,
            rho=1,
            theta=np.pi / 720,
            threshold=kernel_width,
            minLineLength=kernel_width,
            maxLineGap=max_gap,
        )
        if detected is not None:
            hough_mask = np.zeros_like(cleaned_inv)
            has_tilted_lines = False
            for seg in detected.reshape(-1, 4):
                x1, y1, x2, y2 = (int(v) for v in seg)
                dx = x2 - x1
                dy = y2 - y1
                if dx == 0:
                    continue
                angle_deg = abs(math.degrees(math.atan2(dy, dx)))
                if angle_deg <= max_angle:
                    slope = dy / dx
                    y_left = int(round(y1 - slope * x1))
                    y_right = int(round(y1 + slope * (width - 1 - x1)))
                    cv2.line(
                        hough_mask,
                        (0, y_left),
                        (width - 1, y_right),
                        255,
                        thickness=max_line_h,
                    )
                    has_tilted_lines = True
            if has_tilted_lines:
                tilted_lines = cv2.bitwise_and(thin_ink, hough_mask)
                cleaned_inv = cv2.subtract(cleaned_inv, tilted_lines)

    return cv2.bitwise_not(cleaned_inv)


def preprocess_image(
    image: ImageInput,
    remove_lines: bool = True,
    *,
    block_size: int = DEFAULT_ADAPTIVE_BLOCK_SIZE,
    c: float = DEFAULT_ADAPTIVE_C,
    min_line_ratio: float = DEFAULT_MIN_LINE_RATIO,
    max_line_angle: float = DEFAULT_MAX_LINE_ANGLE,
) -> np.ndarray:
    """Run Stage 1a preprocessing: load, grayscale, adaptive threshold, and optional line removal.

    Accepts a supported image path, PIL image, or uint8 numpy array and returns a
    2D ``uint8`` binary image (``0`` ink, ``255`` white background).
    """
    if not isinstance(remove_lines, bool):
        raise TypeError(
            f"remove_lines must be a bool, got {type(remove_lines).__name__}."
        )
    _validate_min_line_ratio(min_line_ratio)
    _validate_max_line_angle(max_line_angle)
    loaded = load_image(image)
    gray = to_grayscale(loaded)
    binary = binarize_adaptive(gray, block_size=block_size, c=c)
    if remove_lines:
        return remove_horizontal_lines(
            binary,
            min_line_ratio=min_line_ratio,
            max_line_angle=max_line_angle,
        )
    return binary
