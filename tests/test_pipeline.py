"""End-to-end CPU tests for pipeline orchestration using a fake synthesizer."""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from copywrite.pipeline import (
    PipelineConfig,
    PipelineResult,
    build_debug_panel,
    run_pipeline,
)
from copywrite.synthesizer import tokenize_goal_text


def _draw_synthetic_word(
    canvas: np.ndarray,
    x: int,
    y: int,
    num_letters: int = 4,
    letter_w: int = 10,
    letter_h: int = 26,
    letter_gap: int = 3,
) -> None:
    """Draw dark synthetic ink strokes on a white binary canvas."""
    cursor_x = x
    for idx in range(num_letters):
        cv2.rectangle(canvas, (cursor_x, y), (cursor_x + 2, y + letter_h - 1), 0, -1)
        cv2.rectangle(
            canvas,
            (cursor_x, y + letter_h // 2 - 1),
            (cursor_x + letter_w - 1, y + letter_h // 2 + 1),
            0,
            -1,
        )
        if idx % 2 == 0:
            cv2.rectangle(
                canvas,
                (cursor_x + letter_w - 3, y + 4),
                (cursor_x + letter_w - 1, y + letter_h - 1),
                0,
                -1,
            )
        cursor_x += letter_w + letter_gap


def _make_synthetic_lined_photo(num_words: int = 6) -> np.ndarray:
    """Create a shadowed RGB lined-paper photo containing ``num_words`` distinct words."""
    height, width = 280, 620
    gradient = np.linspace(125, 240, width, dtype=np.float32)
    paper = np.tile(gradient, (height, 1))
    rgb = np.stack([paper, paper, np.clip(paper + 4, 0, 255)], axis=2).astype(np.uint8)

    for row in (78, 79, 178, 179):
        rgb[row, :, :] = np.clip(
            rgb[row, :, :].astype(np.int16) - 70, 0, 255
        ).astype(np.uint8)

    ink_mask = np.full((height, width), 255, dtype=np.uint8)
    positions = [
        (30, 54),
        (150, 54),
        (300, 54),
        (450, 54),
        (40, 154),
        (210, 154),
    ]
    for idx, (x, y) in enumerate(positions[:num_words]):
        _draw_synthetic_word(ink_mask, x=x, y=y, num_letters=4 + (idx % 2))

    stroke_pixels = ink_mask == 0
    rgb[stroke_pixels] = np.clip(
        rgb[stroke_pixels].astype(np.int16) - 105, 0, 255
    ).astype(np.uint8)
    return rgb


class _FakeSynthesizer:
    """Deterministic CPU synthesizer stand-in for pipeline orchestration tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def synthesize_words(
        self,
        goal_text: str,
        style_crops: Sequence[Image.Image],
        *,
        num_steps: int | None = None,
        seed: int | None = None,
        writer_label: int | None = None,
    ) -> list[Image.Image]:
        words = tokenize_goal_text(goal_text)
        self.calls.append(
            {
                "goal_text": goal_text,
                "num_crops": len(style_crops),
                "crop_sizes": [crop.size for crop in style_crops],
                "num_steps": num_steps,
                "seed": seed,
                "writer_label": writer_label,
            }
        )
        images: list[Image.Image] = []
        for idx, word in enumerate(words):
            arr = np.full((64, 256, 3), 255, dtype=np.uint8)
            width = min(180, max(24, len(word) * 18))
            arr[14:50, 30 : 30 + width] = (20 + idx * 10, 20, 20)
            images.append(Image.fromarray(arr, mode="RGB"))
        return images


def test_run_pipeline_end_to_end_on_lined_paper_photo_and_saves_png(
    tmp_path: Path,
) -> None:
    """Full 4-stage pipeline runs on a shadowed lined-paper photo and outputs a valid PNG."""
    photo_path = tmp_path / "lined_sample.png"
    Image.fromarray(_make_synthetic_lined_photo(num_words=6), mode="RGB").save(
        photo_path
    )

    synth = _FakeSynthesizer()
    config = PipelineConfig(
        remove_lines=True,
        num_steps=25,
        seed=123,
        writer_label=0,
        max_width=400,
        word_spacing=20,
        line_spacing=16,
        margin=24,
    )

    result = run_pipeline(photo_path, "Hello CopyWrite handwriting demo", synth, config)

    assert isinstance(result, PipelineResult)
    assert isinstance(result.original, Image.Image)
    assert result.original.mode == "RGB"
    assert result.cleaned.ndim == 2
    assert result.cleaned.dtype == np.uint8
    assert len(result.boxes) == 6
    assert len(result.style_crops) == 5
    assert all(c.size == (256, 64) and c.mode == "RGB" for c in result.style_crops)
    assert len(result.generated_words) == 4
    assert isinstance(result.output, Image.Image)
    assert result.output.mode == "RGB"
    assert result.warnings == []

    # Verify config forwarded into Stage 2 synthesizer
    assert len(synth.calls) == 1
    assert synth.calls[0]["num_crops"] == 5
    assert synth.calls[0]["num_steps"] == 25
    assert synth.calls[0]["seed"] == 123
    assert synth.calls[0]["writer_label"] == 0

    # Verify output PNG writes cleanly and has white margins + dark ink
    out_path = tmp_path / "output.png"
    result.output.save(out_path)
    reloaded = Image.open(out_path)
    arr = np.asarray(reloaded)
    assert np.all(arr[:24, :, :] == 255)
    assert np.any(arr < 128)


def test_run_pipeline_propagates_fewer_than_five_words_warning() -> None:
    """When fewer than 5 words exist in photo, pipeline repeats crops and propagates warnings."""
    photo = _make_synthetic_lined_photo(num_words=2)
    synth = _FakeSynthesizer()

    result = run_pipeline(photo, "Short test", synth)

    assert len(result.boxes) == 2
    assert len(result.style_crops) == 5
    assert len(result.warnings) == 1
    assert "2" in result.warnings[0]
    assert "5" in result.warnings[0]
    assert len(result.generated_words) == 2


def test_run_pipeline_supports_remove_lines_false_on_blank_paper_photo() -> None:
    """Pipeline runs cleanly with remove_lines=False on unlined handwriting photos."""
    canvas = np.full((260, 620, 3), 240, dtype=np.uint8)
    ink = np.full((260, 620), 255, dtype=np.uint8)
    for x in (30, 150, 270, 390, 500):
        _draw_synthetic_word(ink, x=x, y=90, num_letters=4)
    canvas[ink == 0] = (20, 20, 30)

    synth = _FakeSynthesizer()
    result = run_pipeline(
        canvas,
        "Clean blank paper",
        synth,
        config=PipelineConfig(remove_lines=False),
    )

    assert len(result.boxes) == 5
    assert len(result.style_crops) == 5
    assert result.warnings == []
    assert result.output.mode == "RGB"


def test_run_pipeline_validates_inputs_early() -> None:
    """Invalid goal text, synthesizer, or config raises clear errors."""
    photo = _make_synthetic_lined_photo(num_words=5)
    synth = _FakeSynthesizer()

    with pytest.raises(ValueError, match="empty"):
        run_pipeline(photo, "   ", synth)

    with pytest.raises(TypeError, match="synthesize_words"):
        run_pipeline(photo, "Hello", object())  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="PipelineConfig"):
        run_pipeline(photo, "Hello", synth, config="bad")  # type: ignore[arg-type]


def test_run_pipeline_populates_debug_panel_only_when_requested() -> None:
    """run_pipeline skips debug_panel by default and populates an RGB image when enabled."""
    photo = _make_synthetic_lined_photo(num_words=6)
    synth = _FakeSynthesizer()

    without_panel = run_pipeline(
        photo,
        "Hello CopyWrite",
        synth,
        config=PipelineConfig(include_debug_panel=False),
    )
    assert without_panel.debug_panel is None

    with_panel = run_pipeline(
        photo,
        "Hello CopyWrite",
        synth,
        config=PipelineConfig(include_debug_panel=True),
    )
    assert isinstance(with_panel.debug_panel, Image.Image)
    assert with_panel.debug_panel.mode == "RGB"
    assert with_panel.debug_panel.width >= 1000
    assert with_panel.debug_panel.height >= 500
    arr = np.asarray(with_panel.debug_panel)
    # Panel contains both white background and rendered non-white titles/boxes/crops
    assert np.any(arr == 255)
    assert np.any(arr < 150)


def test_build_debug_panel_draws_boxes_and_renders_with_warnings() -> None:
    """build_debug_panel renders cleanly on headless Agg canvas including warning state."""
    photo = _make_synthetic_lined_photo(num_words=2)
    synth = _FakeSynthesizer()
    result = run_pipeline(photo, "Two words", synth)
    assert len(result.warnings) == 1

    panel = build_debug_panel(result, dpi=100)

    assert isinstance(panel, Image.Image)
    assert panel.mode == "RGB"
    assert panel.size == (1500, 800)


def test_build_debug_panel_and_config_validate_inputs() -> None:
    """Invalid include_debug_panel, result type, or dpi raise clear errors."""
    with pytest.raises(TypeError, match="include_debug_panel"):
        PipelineConfig(include_debug_panel="yes")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="PipelineResult"):
        build_debug_panel("not-a-result")  # type: ignore[arg-type]

    photo = _make_synthetic_lined_photo(num_words=5)
    result = run_pipeline(photo, "Hello", _FakeSynthesizer())
    with pytest.raises(ValueError, match="dpi"):
        build_debug_panel(result, dpi=10)

