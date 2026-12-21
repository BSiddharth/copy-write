"""End-to-end CopyWrite pipeline orchestration across all four stages."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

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

    def __post_init__(self) -> None:
        if not isinstance(self.remove_lines, bool):
            raise TypeError(
                f"remove_lines must be a bool, got {type(self.remove_lines).__name__}."
            )
        if not isinstance(self.trim_vertical, bool):
            raise TypeError(
                f"trim_vertical must be a bool, got {type(self.trim_vertical).__name__}."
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

    return PipelineResult(
        original=original_pil,
        cleaned=cleaned,
        boxes=detected_boxes,
        style_crops=style_crops,
        generated_words=generated_words,
        output=output,
        warnings=warnings,
        selected_boxes=selected_boxes,
    )
