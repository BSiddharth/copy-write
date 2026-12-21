"""Stage 1b word detection and bounding-box filtering utilities."""

from collections.abc import Sequence
import math

import cv2
import numpy as np

BoundingBox = tuple[int, int, int, int]

DEFAULT_MIN_BOX_WIDTH: int = 12
DEFAULT_MIN_BOX_HEIGHT: int = 10
DEFAULT_MIN_BOX_AREA: int = 150
DEFAULT_MAX_HEIGHT_RATIO: float = 0.50
DEFAULT_MAX_WIDTH_RATIO: float = 0.85
DEFAULT_MIN_ASPECT_RATIO: float = 0.25
DEFAULT_MAX_ASPECT_RATIO: float = 12.0

__all__ = [
    "BoundingBox",
    "DEFAULT_MAX_ASPECT_RATIO",
    "DEFAULT_MAX_HEIGHT_RATIO",
    "DEFAULT_MAX_WIDTH_RATIO",
    "DEFAULT_MIN_ASPECT_RATIO",
    "DEFAULT_MIN_BOX_AREA",
    "DEFAULT_MIN_BOX_HEIGHT",
    "DEFAULT_MIN_BOX_WIDTH",
    "detect_word_boxes",
    "filter_word_boxes",
]


def _is_strict_int(value: object) -> bool:
    """Return True if value is an int (or numpy integer) and not a bool."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_positive_int(value: object, name: str) -> int:
    """Validate that a parameter is a positive integer (excluding bool)."""
    if not _is_strict_int(value) or int(value) < 1:  # type: ignore[arg-type]
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return int(value)  # type: ignore[arg-type]


def _validate_positive_float(
    value: object,
    name: str,
    *,
    max_value: float | None = None,
) -> float:
    """Validate that a parameter is a finite positive real number (optionally <= max_value)."""
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}.")
    result = float(value)
    if max_value is not None and result > max_value:
        raise ValueError(
            f"{name} must be in (0, {max_value}], got {value!r}."
        )
    return result


def _validate_binary_image(binary_img: np.ndarray) -> tuple[int, int]:
    """Validate a 2D uint8 binary/grayscale numpy image and return (height, width)."""
    if not isinstance(binary_img, np.ndarray):
        raise TypeError(
            f"Expected a numpy array, got {type(binary_img).__name__}."
        )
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
    height, width = binary_img.shape
    return int(height), int(width)


def _validate_image_shape(
    image_shape: tuple[int, int] | tuple[int, int, int],
) -> tuple[int, int]:
    """Validate an image shape tuple (H, W) or (H, W, C) and return (H, W)."""
    if not isinstance(image_shape, tuple) or len(image_shape) not in (2, 3):
        raise ValueError(
            f"image_shape must be a (H, W) or (H, W, C) tuple, got {image_shape!r}."
        )
    height, width = image_shape[0], image_shape[1]
    if not _is_strict_int(height) or not _is_strict_int(width):
        raise ValueError(
            f"image_shape dimensions must be positive integers, got {image_shape!r}."
        )
    if int(height) < 1 or int(width) < 1:
        raise ValueError(
            f"image_shape dimensions must be >= 1, got {image_shape!r}."
        )
    if len(image_shape) == 3:
        channels = image_shape[2]
        if not _is_strict_int(channels) or int(channels) < 1:
            raise ValueError(
                f"image_shape channels must be >= 1, got {image_shape!r}."
            )
    return int(height), int(width)


def _validate_box(box: BoundingBox) -> BoundingBox:
    """Validate a single (x, y, w, h) bounding box."""
    if not isinstance(box, tuple) or len(box) != 4:
        raise ValueError(f"Each box must be a 4-tuple (x, y, w, h), got {box!r}.")
    x, y, w, h = box
    if not all(_is_strict_int(v) for v in (x, y, w, h)):
        raise ValueError(f"Bounding box values must be integers, got {box!r}.")
    xi, yi, wi, hi = int(x), int(y), int(w), int(h)
    if xi < 0 or yi < 0 or wi < 1 or hi < 1:
        raise ValueError(
            f"Bounding box must have x >= 0, y >= 0, w >= 1, h >= 1; got {box!r}."
        )
    return (xi, yi, wi, hi)


def _default_dilate_kernel(height: int, width: int) -> tuple[int, int]:
    """Compute a resolution-aware odd (kx, ky) dilation kernel to merge letters into words."""
    kx = max(5, min(25, int(round(width * 0.015)))) | 1
    ky = max(3, min(7, int(round(height * 0.008)))) | 1
    return (kx, ky)


def _validate_dilate_kernel(dilate_kernel: tuple[int, int]) -> tuple[int, int]:
    """Validate a user-supplied (kx, ky) dilation kernel tuple."""
    if not isinstance(dilate_kernel, tuple) or len(dilate_kernel) != 2:
        raise ValueError(
            f"dilate_kernel must be a (kx, ky) tuple of positive ints, got {dilate_kernel!r}."
        )
    kx, ky = dilate_kernel
    if not _is_strict_int(kx) or not _is_strict_int(ky) or int(kx) < 1 or int(ky) < 1:
        raise ValueError(
            f"dilate_kernel entries must be integers >= 1, got {dilate_kernel!r}."
        )
    return (int(kx), int(ky))


def _sort_boxes_reading_order(boxes: list[BoundingBox]) -> list[BoundingBox]:
    """Sort bounding boxes top-to-bottom by text line, then left-to-right within each line."""
    if len(boxes) <= 1:
        return list(boxes)

    by_vertical_center = sorted(boxes, key=lambda b: (b[1] + b[3] / 2.0, b[0]))
    lines: list[list[BoundingBox]] = []

    for box in by_vertical_center:
        _, y, _, h = box
        cy = y + h / 2.0
        if not lines:
            lines.append([box])
            continue

        current_line = lines[-1]
        line_cy = sum(b[1] + b[3] / 2.0 for b in current_line) / len(current_line)
        line_h = sum(b[3] for b in current_line) / len(current_line)
        if abs(cy - line_cy) <= 0.5 * max(h, line_h):
            current_line.append(box)
        else:
            lines.append([box])

    ordered: list[BoundingBox] = []
    for line in lines:
        line.sort(key=lambda b: (b[0], b[1]))
        ordered.extend(line)
    return ordered


def _validate_filter_params(
    *,
    min_width: int,
    min_height: int,
    min_area: int,
    max_height_ratio: float,
    max_width_ratio: float,
    min_aspect_ratio: float,
    max_aspect_ratio: float,
) -> tuple[int, int, int, float, float, float, float]:
    """Validate all filter_word_boxes threshold parameters."""
    min_w = _validate_positive_int(min_width, "min_width")
    min_h = _validate_positive_int(min_height, "min_height")
    min_a = _validate_positive_int(min_area, "min_area")
    max_h_ratio = _validate_positive_float(
        max_height_ratio, "max_height_ratio", max_value=1.0
    )
    max_w_ratio = _validate_positive_float(
        max_width_ratio, "max_width_ratio", max_value=1.0
    )
    min_ar = _validate_positive_float(min_aspect_ratio, "min_aspect_ratio")
    max_ar = _validate_positive_float(max_aspect_ratio, "max_aspect_ratio")
    if max_ar < min_ar:
        raise ValueError(
            f"max_aspect_ratio ({max_ar}) must be >= min_aspect_ratio ({min_ar})."
        )
    return (min_w, min_h, min_a, max_h_ratio, max_w_ratio, min_ar, max_ar)


def filter_word_boxes(
    boxes: Sequence[BoundingBox],
    image_shape: tuple[int, int] | tuple[int, int, int],
    *,
    min_width: int = DEFAULT_MIN_BOX_WIDTH,
    min_height: int = DEFAULT_MIN_BOX_HEIGHT,
    min_area: int = DEFAULT_MIN_BOX_AREA,
    max_height_ratio: float = DEFAULT_MAX_HEIGHT_RATIO,
    max_width_ratio: float = DEFAULT_MAX_WIDTH_RATIO,
    min_aspect_ratio: float = DEFAULT_MIN_ASPECT_RATIO,
    max_aspect_ratio: float = DEFAULT_MAX_ASPECT_RATIO,
) -> list[BoundingBox]:
    """Filter candidate bounding boxes to drop noise specks, margin lines, and multi-line blobs.

    Preserves the input order of surviving ``(x, y, w, h)`` boxes while rejecting
    regions that fail configurable minimum pixel dimensions, relative page-size
    caps, or width-to-height aspect-ratio bounds.
    """
    img_h, img_w = _validate_image_shape(image_shape)
    min_w, min_h, min_a, max_h_ratio, max_w_ratio, min_ar, max_ar = (
        _validate_filter_params(
            min_width=min_width,
            min_height=min_height,
            min_area=min_area,
            max_height_ratio=max_height_ratio,
            max_width_ratio=max_width_ratio,
            min_aspect_ratio=min_aspect_ratio,
            max_aspect_ratio=max_aspect_ratio,
        )
    )

    kept: list[BoundingBox] = []
    for raw_box in boxes:
        x, y, w, h = _validate_box(raw_box)
        if w < min_w or h < min_h or (w * h) < min_a:
            continue
        if (h / img_h) > max_h_ratio or (w / img_w) > max_w_ratio:
            continue
        aspect_ratio = w / h
        if aspect_ratio < min_ar or aspect_ratio > max_ar:
            continue
        kept.append((x, y, w, h))
    return kept


def detect_word_boxes(
    binary_img: np.ndarray,
    *,
    dilate_kernel: tuple[int, int] | None = None,
    apply_filter: bool = True,
    min_width: int = DEFAULT_MIN_BOX_WIDTH,
    min_height: int = DEFAULT_MIN_BOX_HEIGHT,
    min_area: int = DEFAULT_MIN_BOX_AREA,
    max_height_ratio: float = DEFAULT_MAX_HEIGHT_RATIO,
    max_width_ratio: float = DEFAULT_MAX_WIDTH_RATIO,
    min_aspect_ratio: float = DEFAULT_MIN_ASPECT_RATIO,
    max_aspect_ratio: float = DEFAULT_MAX_ASPECT_RATIO,
) -> list[BoundingBox]:
    """Detect candidate word bounding boxes from a 2D binary ink image in reading order.

    Inverts dark ink (`< 128`) to foreground, applies horizontal morphological
    dilation to connect neighboring letters inside each word (and small vertical
    dilation to bridge gaps left by ruled-line removal), extracts external
    contours, tightens each box back to true ink bounds, optionally filters out
    noise/artifacts via ``filter_word_boxes``, and sorts boxes top-to-bottom,
    left-to-right.
    """
    height, width = _validate_binary_image(binary_img)
    if not isinstance(apply_filter, bool):
        raise TypeError(
            f"apply_filter must be a bool, got {type(apply_filter).__name__}."
        )
    kernel_size = (
        _default_dilate_kernel(height, width)
        if dilate_kernel is None
        else _validate_dilate_kernel(dilate_kernel)
    )
    _validate_filter_params(
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
        max_height_ratio=max_height_ratio,
        max_width_ratio=max_width_ratio,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
    )

    ink_mask = np.where(binary_img < 128, np.uint8(255), np.uint8(0))
    if not np.any(ink_mask):
        return []

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    dilated = cv2.dilate(
        ink_mask,
        kernel,
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    raw_boxes: list[BoundingBox] = []
    for contour in contours:
        rx, ry, rw, rh = cv2.boundingRect(contour)
        region_mask = np.zeros((rh, rw), dtype=np.uint8)
        shifted = contour - np.array([[[rx, ry]]], dtype=contour.dtype)
        cv2.drawContours(region_mask, [shifted], contourIdx=-1, color=255, thickness=-1)
        ink_in_contour = cv2.bitwise_and(ink_mask[ry : ry + rh, rx : rx + rw], region_mask)
        ys, xs = np.nonzero(ink_in_contour)
        if xs.size == 0:
            continue
        tx = int(rx + xs.min())
        ty = int(ry + ys.min())
        tw = int(xs.max() - xs.min() + 1)
        th = int(ys.max() - ys.min() + 1)
        raw_boxes.append((tx, ty, tw, th))

    boxes = (
        filter_word_boxes(
            raw_boxes,
            (height, width),
            min_width=min_width,
            min_height=min_height,
            min_area=min_area,
            max_height_ratio=max_height_ratio,
            max_width_ratio=max_width_ratio,
            min_aspect_ratio=min_aspect_ratio,
            max_aspect_ratio=max_aspect_ratio,
        )
        if apply_filter
        else raw_boxes
    )
    return _sort_boxes_reading_order(boxes)
