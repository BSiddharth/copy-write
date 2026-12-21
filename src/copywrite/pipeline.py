"""End-to-end CopyWrite pipeline orchestration and 5-stage debug panel builder."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from copywrite.crop import (
    BoundingBox,
    DEFAULT_CROP_PADDING,
    DEFAULT_CROP_SIZE,
    DEFAULT_NUM_CROPS,
    detect_word_boxes,
    select_style_crops,
)
from copywrite.layout import (
    DEFAULT_LINE_SPACING,
    DEFAULT_MARGIN,
    DEFAULT_MAX_WIDTH,
    DEFAULT_TARGET_HEIGHT,
    DEFAULT_TRIM_PADDING,
    DEFAULT_WHITE_THRESHOLD,
    DEFAULT_WORD_SPACING,
    layout_words,
)
from copywrite.preprocess import (
    DEFAULT_ADAPTIVE_BLOCK_SIZE,
    DEFAULT_ADAPTIVE_C,
    DEFAULT_MIN_LINE_RATIO,
    ImageInput,
    load_image,
    preprocess_image,
)
from copywrite.synthesizer import (
    DEFAULT_NUM_STEPS,
    DEFAULT_SEED,
    validate_goal_text,
)

__all__ = [
    "PipelineConfig",
    "PipelineResult",
    "WordSynthesizer",
    "build_debug_panel",
    "run_pipeline",
]


@runtime_checkable
class WordSynthesizer(Protocol):
    """Protocol implemented by DiffusionPenSynthesizer and CPU test fakes."""

    def synthesize_words(
        self,
        goal_text: str,
        style_crops: Sequence[Image.Image],
        *,
        num_steps: int | None = None,
        seed: int | None = None,
        writer_label: int | None = None,
    ) -> list[Image.Image]:
        """Generate one stylized RGB word image per word in ``goal_text``."""


@dataclass
class PipelineConfig:
    """Configuration for all four CopyWrite V1 pipeline stages."""

    # Stage 1a: Preprocessing
    remove_lines: bool = True
    block_size: int = DEFAULT_ADAPTIVE_BLOCK_SIZE
    adaptive_c: float = DEFAULT_ADAPTIVE_C
    min_line_ratio: float = DEFAULT_MIN_LINE_RATIO

    # Stage 1b: Word detection & style cropping
    num_style_crops: int = DEFAULT_NUM_CROPS
    crop_size: tuple[int, int] = DEFAULT_CROP_SIZE
    crop_padding: int = DEFAULT_CROP_PADDING

    # Stage 2: Synthesis
    num_steps: int = DEFAULT_NUM_STEPS
    seed: int | None = DEFAULT_SEED
    writer_label: int | None = None

    # Stage 3: Multi-line layout
    max_width: int = DEFAULT_MAX_WIDTH
    word_spacing: int = DEFAULT_WORD_SPACING
    line_spacing: int = DEFAULT_LINE_SPACING
    margin: int = DEFAULT_MARGIN
    target_height: int = DEFAULT_TARGET_HEIGHT
    white_threshold: int = DEFAULT_WHITE_THRESHOLD
    trim_padding: int = DEFAULT_TRIM_PADDING
    trim_vertical: bool = False

    # Learning & debug visualization
    include_debug_panel: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.remove_lines, bool):
            raise TypeError(
                f"remove_lines must be a bool, got {type(self.remove_lines).__name__}."
            )
        if not isinstance(self.trim_vertical, bool):
            raise TypeError(
                f"trim_vertical must be a bool, got {type(self.trim_vertical).__name__}."
            )
        if not isinstance(self.include_debug_panel, bool):
            raise TypeError(
                "include_debug_panel must be a bool, "
                f"got {type(self.include_debug_panel).__name__}."
            )


@dataclass
class PipelineResult:
    """Structured output capturing every intermediate stage of a CopyWrite run."""

    original: Image.Image
    cleaned: np.ndarray
    boxes: list[BoundingBox]
    style_crops: list[Image.Image]
    generated_words: list[Image.Image]
    output: Image.Image
    warnings: list[str] = field(default_factory=list)
    selected_boxes: list[BoundingBox] = field(default_factory=list)
    debug_panel: Image.Image | None = None


def _draw_boxes_overlay(
    cleaned: np.ndarray,
    boxes: Sequence[BoundingBox],
    selected_boxes: Sequence[BoundingBox],
) -> np.ndarray:
    """Render detected word boxes on an RGB copy of the cleaned image."""
    overlay = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
    h, w = cleaned.shape[:2]
    thickness = max(2, min(h, w) // 160)
    selected_set = set(selected_boxes)

    for box in boxes:
        x, y, bw, bh = box
        color = (220, 70, 30) if box in selected_set else (34, 150, 70)
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), color, thickness=thickness)
    return overlay


def _compose_style_crops_strip(style_crops: Sequence[Image.Image]) -> np.ndarray:
    """Stack style crops vertically with crisp borders for easy visual inspection."""
    if not style_crops:
        return np.full((64, 256, 3), 255, dtype=np.uint8)

    border = 2
    gap = 8
    bordered: list[np.ndarray] = []
    max_w = max(crop.width for crop in style_crops) + 2 * border

    for crop in style_crops:
        rgb = np.asarray(crop.convert("RGB"), dtype=np.uint8)
        framed = np.full(
            (rgb.shape[0] + 2 * border, max_w, 3), 200, dtype=np.uint8
        )
        framed[border : border + rgb.shape[0], border : border + rgb.shape[1]] = rgb
        bordered.append(framed)

    spacer = np.full((gap, max_w, 3), 255, dtype=np.uint8)
    parts: list[np.ndarray] = []
    for idx, item in enumerate(bordered):
        if idx > 0:
            parts.append(spacer)
        parts.append(item)
    return np.concatenate(parts, axis=0)


def build_debug_panel(
    result: PipelineResult,
    *,
    dpi: int = 120,
) -> Image.Image:
    """Compose a 5-stage learning and debugging visualization panel into an RGB PIL image.

    Renders ``Original → Cleaned → Detected Boxes → Top 5 Style Crops → Final Output``
    using Matplotlib's headless ``FigureCanvasAgg`` so no display server is needed.
    """
    if not isinstance(result, PipelineResult):
        raise TypeError(
            f"Expected a PipelineResult, got {type(result).__name__}."
        )
    if not isinstance(dpi, int) or isinstance(dpi, bool) or dpi < 50:
        raise ValueError(f"dpi must be an integer >= 50, got {dpi!r}.")

    fig = Figure(figsize=(15.0, 8.0), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 6, hspace=0.28, wspace=0.18, top=0.89, bottom=0.08, left=0.03, right=0.97)

    ax_orig = fig.add_subplot(gs[0, 0:2])
    ax_clean = fig.add_subplot(gs[0, 2:4])
    ax_boxes = fig.add_subplot(gs[0, 4:6])
    ax_crops = fig.add_subplot(gs[1, 0:3])
    ax_out = fig.add_subplot(gs[1, 3:6])

    ax_orig.imshow(np.asarray(result.original.convert("RGB")))
    ax_orig.set_title("1. Original Photo", fontsize=11, fontweight="bold", pad=8)

    ax_clean.imshow(result.cleaned, cmap="gray", vmin=0, vmax=255)
    ax_clean.set_title("2. Cleaned (Shadows & Lines Removed)", fontsize=11, fontweight="bold", pad=8)

    boxes_overlay = _draw_boxes_overlay(result.cleaned, result.boxes, result.selected_boxes)
    ax_boxes.imshow(boxes_overlay)
    ax_boxes.set_title(
        f"3. Detected Boxes ({len(result.boxes)} found; selected in orange)",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )

    crops_strip = _compose_style_crops_strip(result.style_crops)
    ax_crops.imshow(crops_strip)
    ax_crops.set_title(
        f"4. Top {len(result.style_crops)} Style Crops (256x64 RGB)",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )

    ax_out.imshow(np.asarray(result.output.convert("RGB")))
    ax_out.set_title("5. Final Output", fontsize=11, fontweight="bold", pad=8)

    for ax in (ax_orig, ax_clean, ax_boxes, ax_crops, ax_out):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(1.0)

    fig.suptitle(
        "CopyWrite — 5-Stage Pipeline Debug Panel",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    if result.warnings:
        warning_text = " | ".join(result.warnings)
        fig.text(
            0.5,
            0.025,
            f"Warning: {warning_text}",
            ha="center",
            va="center",
            fontsize=9.5,
            color="#9a3412",
        )

    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    return Image.fromarray(rgb, mode="RGB")


def run_pipeline(
    photo: ImageInput,
    goal_text: str,
    synthesizer: WordSynthesizer,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Run all CopyWrite stages end-to-end: preprocess → crop → synthesize → layout.

    Accepts any object implementing ``synthesize_words(...)`` so the full flow
    runs identically with ``DiffusionPenSynthesizer`` on Colab GPU and with
    lightweight fakes on local CPU.
    """
    validate_goal_text(goal_text)

    if not hasattr(synthesizer, "synthesize_words") or not callable(
        synthesizer.synthesize_words
    ):
        raise TypeError(
            "synthesizer must provide a callable synthesize_words(...) method."
        )
    if config is not None and not isinstance(config, PipelineConfig):
        raise TypeError(
            f"config must be a PipelineConfig or None, got {type(config).__name__}."
        )
    cfg = config if config is not None else PipelineConfig()

    # Stage 1a: Load upright RGB image and suppress shadows + optional ruled lines
    original_rgb = load_image(photo)
    original_pil = Image.fromarray(original_rgb, mode="RGB")
    cleaned = preprocess_image(
        original_rgb,
        remove_lines=cfg.remove_lines,
        block_size=cfg.block_size,
        c=cfg.adaptive_c,
        min_line_ratio=cfg.min_line_ratio,
    )

    # Stage 1b: Detect word bounding boxes and select normalized 256×64 RGB crops
    detected_boxes = detect_word_boxes(cleaned)
    style_crops, selected_boxes, warnings = select_style_crops(
        cleaned,
        boxes=detected_boxes,
        num_crops=cfg.num_style_crops,
        target_size=cfg.crop_size,
        padding=cfg.crop_padding,
    )

    # Stage 2: Synthesize stylized word images for goal_text
    generated_words = list(
        synthesizer.synthesize_words(
            goal_text,
            style_crops,
            num_steps=cfg.num_steps,
            seed=cfg.seed,
            writer_label=cfg.writer_label,
        )
    )

    # Stage 3: Trim whitespace, normalize height, and wrap words onto a white canvas
    output = layout_words(
        generated_words,
        max_width=cfg.max_width,
        word_spacing=cfg.word_spacing,
        line_spacing=cfg.line_spacing,
        margin=cfg.margin,
        target_height=cfg.target_height,
        white_threshold=cfg.white_threshold,
        trim_padding=cfg.trim_padding,
        trim_vertical=cfg.trim_vertical,
    )

    result = PipelineResult(
        original=original_pil,
        cleaned=cleaned,
        boxes=detected_boxes,
        style_crops=style_crops,
        generated_words=generated_words,
        output=output,
        warnings=warnings,
        selected_boxes=selected_boxes,
    )
    if cfg.include_debug_panel:
        result.debug_panel = build_debug_panel(result)
    return result
