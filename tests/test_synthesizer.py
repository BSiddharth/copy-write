"""Unit tests for Stage 2 synthesizer config, validation, and CPU-safe imports."""

from pathlib import Path
import sys

import pytest
from PIL import Image

import copywrite.synthesizer as synth_mod
from copywrite.synthesizer import (
    DEFAULT_DEVICE,
    DEFAULT_NUM_STEPS,
    DEFAULT_SEED,
    EXPECTED_STYLE_CROP_COUNT,
    EXPECTED_STYLE_CROP_SIZE,
    SynthesisConfig,
    check_gpu_dependencies,
    require_gpu_dependencies,
    tokenize_goal_text,
    validate_goal_text,
    validate_style_crops,
)


def _make_style_crops(
    count: int = 5,
    size: tuple[int, int] = (256, 64),
    mode: str = "RGB",
) -> list[Image.Image]:
    """Create deterministic synthetic style crops for validation tests."""
    color = (255, 255, 255, 255) if mode == "RGBA" else (255, 255, 255) if mode == "RGB" else 255
    return [Image.new(mode, size, color) for _ in range(count)]


def test_synthesizer_module_imports_cleanly_without_gpu_packages() -> None:
    """Importing copywrite.synthesizer must not eagerly load torch, diffusers, or transformers."""
    assert synth_mod is not None
    for forbidden in ("torch", "diffusers", "transformers"):
        assert forbidden not in sys.modules


def test_synthesis_config_defaults_and_path_coercion() -> None:
    """SynthesisConfig exposes PRD defaults and coerces string repo paths to Path."""
    cfg = SynthesisConfig()
    assert cfg.num_steps == DEFAULT_NUM_STEPS == 50
    assert cfg.seed == DEFAULT_SEED == 42
    assert cfg.writer_label is None
    assert cfg.diffusionpen_repo_dir is None
    assert cfg.device == DEFAULT_DEVICE == "cuda"

    custom = SynthesisConfig(
        num_steps=25,
        seed=None,
        writer_label=0,
        diffusionpen_repo_dir="/content/DiffusionPen",  # type: ignore[arg-type]
        device="cpu",
    )
    assert custom.num_steps == 25
    assert custom.seed is None
    assert custom.writer_label == 0
    assert custom.diffusionpen_repo_dir == Path("/content/DiffusionPen")
    assert custom.device == "cpu"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_steps": 0},
        {"num_steps": -10},
        {"num_steps": True},
        {"num_steps": 50.0},
        {"seed": -1},
        {"seed": False},
        {"writer_label": -1},
        {"writer_label": True},
        {"device": ""},
        {"device": "   "},
        {"diffusionpen_repo_dir": "   "},
        {"guidance_scale": -0.5},
        {"guidance_scale": float("nan")},
        {"style_crop_count": 0},
        {"style_crop_size": (256, 0)},
    ],
)
def test_synthesis_config_rejects_invalid_values(kwargs: dict) -> None:
    """Invalid SynthesisConfig parameters raise ValueError."""
    with pytest.raises(ValueError):
        SynthesisConfig(**kwargs)


def test_validate_and_tokenize_goal_text_accepts_english_text() -> None:
    """English words with punctuation and multiline whitespace tokenize cleanly."""
    cleaned = validate_goal_text("  Hello, world!\n  CopyWrite 2026.  ")
    assert cleaned == "Hello, world!\n  CopyWrite 2026."
    assert tokenize_goal_text("  Hello,   world!\nCopyWrite 2026. ") == [
        "Hello,",
        "world!",
        "CopyWrite",
        "2026.",
    ]


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "   ",
        "\n\t  ",
        "こんにちは世界",
        "Hello مرحبا",
        "Привет",
        "Hello 😀",
        "hello\x00world",
    ],
)
def test_validate_goal_text_rejects_empty_and_non_english_inputs(bad_text: str) -> None:
    """Empty, whitespace-only, non-English, and control-character inputs raise ValueError."""
    with pytest.raises(ValueError):
        validate_goal_text(bad_text)


@pytest.mark.parametrize("bad_input", [None, 123, ["hello"]])
def test_validate_goal_text_rejects_non_string_inputs(bad_input: object) -> None:
    """Non-string goal_text raises TypeError."""
    with pytest.raises(TypeError, match="str"):
        validate_goal_text(bad_input)  # type: ignore[arg-type]


def test_validate_style_crops_accepts_five_256x64_images_and_normalizes_to_rgb() -> None:
    """Five 256x64 PIL images pass validation and return independent RGB copies."""
    assert EXPECTED_STYLE_CROP_COUNT == 5
    assert EXPECTED_STYLE_CROP_SIZE == (256, 64)

    gray_crops = _make_style_crops(count=5, size=(256, 64), mode="L")
    validated = validate_style_crops(gray_crops)

    assert len(validated) == 5
    for src, out in zip(gray_crops, validated, strict=True):
        assert isinstance(out, Image.Image)
        assert out.mode == "RGB"
        assert out.size == (256, 64)
        assert out is not src


@pytest.mark.parametrize("count", [0, 1, 4, 6])
def test_validate_style_crops_rejects_wrong_crop_count(count: int) -> None:
    """Style crop lists with count != 5 raise ValueError."""
    crops = _make_style_crops(count=count)
    with pytest.raises(ValueError, match="5"):
        validate_style_crops(crops)


@pytest.mark.parametrize("bad_size", [(128, 64), (256, 32), (64, 256)])
def test_validate_style_crops_rejects_wrong_crop_size(
    bad_size: tuple[int, int],
) -> None:
    """Style crops with size != (256, 64) raise ValueError."""
    crops = _make_style_crops(count=4) + [Image.new("RGB", bad_size, (255, 255, 255))]
    with pytest.raises(ValueError, match="256"):
        validate_style_crops(crops)


def test_validate_style_crops_rejects_non_sequence_and_non_pil_items() -> None:
    """Bare images and non-PIL elements raise TypeError."""
    single_img = Image.new("RGB", (256, 64), (255, 255, 255))
    with pytest.raises(TypeError, match="sequence"):
        validate_style_crops(single_img)  # type: ignore[arg-type]

    bad_list = _make_style_crops(count=4) + ["not-an-image"]
    with pytest.raises(TypeError, match="PIL Image"):
        validate_style_crops(bad_list)  # type: ignore[arg-type]


def test_gpu_dependency_checks_report_missing_packages_without_importing_torch() -> None:
    """Lazy dependency checks inspect specs safely without loading GPU frameworks."""
    status = check_gpu_dependencies(("numpy", "_nonexistent_gpu_pkg_xyz"))
    assert status == {"numpy": True, "_nonexistent_gpu_pkg_xyz": False}

    require_gpu_dependencies(("numpy",))
    with pytest.raises(ImportError, match="_nonexistent_gpu_pkg_xyz"):
        require_gpu_dependencies(("numpy", "_nonexistent_gpu_pkg_xyz"))

    assert "torch" not in sys.modules
