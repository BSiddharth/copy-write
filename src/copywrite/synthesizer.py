"""Stage 2 synthesizer configuration, input validation, and lazy GPU checks.

All heavy ML/GPU dependencies (``torch``, ``diffusers``, ``transformers``,
``huggingface_hub``) are kept out of top-level imports so ``copywrite`` stays
importable and testable on CPU-only machines.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path

from PIL import Image

EXPECTED_STYLE_CROP_COUNT: int = 5
EXPECTED_STYLE_CROP_SIZE: tuple[int, int] = (256, 64)
DEFAULT_NUM_STEPS: int = 50
DEFAULT_SEED: int = 42
DEFAULT_DEVICE: str = "cuda"
DIFFUSIONPEN_HF_REPO: str = "konnik/DiffusionPen"
SD15_HF_REPO: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CANINE_HF_REPO: str = "google/canine-c"
REQUIRED_GPU_PACKAGES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "diffusers",
    "transformers",
    "huggingface_hub",
    "timm",
)

__all__ = [
    "CANINE_HF_REPO",
    "DEFAULT_DEVICE",
    "DEFAULT_NUM_STEPS",
    "DEFAULT_SEED",
    "DIFFUSIONPEN_HF_REPO",
    "EXPECTED_STYLE_CROP_COUNT",
    "EXPECTED_STYLE_CROP_SIZE",
    "REQUIRED_GPU_PACKAGES",
    "SD15_HF_REPO",
    "SynthesisConfig",
    "check_gpu_dependencies",
    "require_gpu_dependencies",
    "tokenize_goal_text",
    "validate_goal_text",
    "validate_style_crops",
]


def _is_strict_int(value: object) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_positive_int(value: object, name: str) -> int:
    """Validate that a parameter is an integer >= 1 (excluding bool)."""
    if not _is_strict_int(value) or value < 1:  # type: ignore[operator]
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return int(value)  # type: ignore[arg-type]


def _validate_non_negative_int(value: object, name: str) -> int:
    """Validate that a parameter is an integer >= 0 (excluding bool)."""
    if not _is_strict_int(value) or value < 0:  # type: ignore[operator]
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}.")
    return int(value)  # type: ignore[arg-type]


@dataclass
class SynthesisConfig:
    """Configuration for DiffusionPen few-shot handwriting synthesis."""

    num_steps: int = DEFAULT_NUM_STEPS
    seed: int | None = DEFAULT_SEED
    writer_label: int | None = None
    diffusionpen_repo_dir: Path | None = None
    device: str = DEFAULT_DEVICE
    hf_repo_id: str = DIFFUSIONPEN_HF_REPO
    vae_repo_id: str = SD15_HF_REPO
    text_encoder_repo_id: str = CANINE_HF_REPO
    guidance_scale: float = 1.0
    style_crop_count: int = EXPECTED_STYLE_CROP_COUNT
    style_crop_size: tuple[int, int] = EXPECTED_STYLE_CROP_SIZE

    def __post_init__(self) -> None:
        self.num_steps = _validate_positive_int(self.num_steps, "num_steps")

        if self.seed is not None:
            self.seed = _validate_non_negative_int(self.seed, "seed")

        if self.writer_label is not None:
            self.writer_label = _validate_non_negative_int(
                self.writer_label, "writer_label"
            )

        if self.diffusionpen_repo_dir is not None:
            if isinstance(self.diffusionpen_repo_dir, str):
                if not self.diffusionpen_repo_dir.strip():
                    raise ValueError("diffusionpen_repo_dir must not be empty.")
                self.diffusionpen_repo_dir = Path(self.diffusionpen_repo_dir)
            elif not isinstance(self.diffusionpen_repo_dir, Path):
                raise TypeError(
                    "diffusionpen_repo_dir must be a Path, str, or None; "
                    f"got {type(self.diffusionpen_repo_dir).__name__}."
                )

        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError(
                f"device must be a non-empty string, got {self.device!r}."
            )
        self.device = self.device.strip()

        for attr_name in ("hf_repo_id", "vae_repo_id", "text_encoder_repo_id"):
            val = getattr(self, attr_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"{attr_name} must be a non-empty string, got {val!r}."
                )
            setattr(self, attr_name, val.strip())

        if (
            not isinstance(self.guidance_scale, (int, float))
            or isinstance(self.guidance_scale, bool)
            or not math.isfinite(self.guidance_scale)
            or self.guidance_scale < 0.0
        ):
            raise ValueError(
                f"guidance_scale must be a finite number >= 0, got {self.guidance_scale!r}."
            )
        self.guidance_scale = float(self.guidance_scale)

        self.style_crop_count = _validate_positive_int(
            self.style_crop_count, "style_crop_count"
        )
        if (
            not isinstance(self.style_crop_size, tuple)
            or len(self.style_crop_size) != 2
        ):
            raise ValueError(
                "style_crop_size must be a (width, height) tuple, "
                f"got {self.style_crop_size!r}."
            )
        self.style_crop_size = (
            _validate_positive_int(self.style_crop_size[0], "style_crop_size[0]"),
            _validate_positive_int(self.style_crop_size[1], "style_crop_size[1]"),
        )


def validate_goal_text(goal_text: str) -> str:
    """Validate that ``goal_text`` is non-empty printable English (ASCII) text.

    IAM-pretrained DiffusionPen targets English text via character-level CANINE
    embeddings; rejecting non-ASCII scripts early avoids silent garbled output.
    """
    if not isinstance(goal_text, str):
        raise TypeError(
            f"goal_text must be a str, got {type(goal_text).__name__}."
        )
    stripped = goal_text.strip()
    if not stripped:
        raise ValueError("goal_text must not be empty or whitespace-only.")

    for ch in stripped:
        code = ord(ch)
        if code > 127:
            raise ValueError(
                "goal_text contains non-English/non-ASCII characters; "
                "CopyWrite V1 supports English ASCII text only."
            )
        if not (ch.isprintable() or ch in ("\n", "\r", "\t")):
            raise ValueError(
                f"goal_text contains unsupported control character: {ch!r}."
            )
    return stripped


def tokenize_goal_text(goal_text: str) -> list[str]:
    """Validate English ``goal_text`` and split it into whitespace-delimited words."""
    return validate_goal_text(goal_text).split()


def validate_style_crops(
    style_crops: Sequence[Image.Image],
    *,
    expected_count: int = EXPECTED_STYLE_CROP_COUNT,
    expected_size: tuple[int, int] = EXPECTED_STYLE_CROP_SIZE,
) -> list[Image.Image]:
    """Validate style reference crops and return independent opaque RGB copies.

    Ensures ``style_crops`` contains exactly ``expected_count`` PIL images of
    size ``expected_size`` (``(256, 64)`` for DiffusionPen's style encoder).
    """
    count = _validate_positive_int(expected_count, "expected_count")
    if not isinstance(expected_size, tuple) or len(expected_size) != 2:
        raise ValueError(
            f"expected_size must be a (width, height) tuple, got {expected_size!r}."
        )
    exp_size = (
        _validate_positive_int(expected_size[0], "expected_size[0]"),
        _validate_positive_int(expected_size[1], "expected_size[1]"),
    )

    if isinstance(style_crops, (str, bytes, Image.Image)) or not isinstance(
        style_crops, Sequence
    ):
        raise TypeError("style_crops must be a sequence of PIL Image objects.")

    if len(style_crops) != count:
        raise ValueError(
            f"Expected exactly {count} style crops, got {len(style_crops)}."
        )

    normalized: list[Image.Image] = []
    for idx, crop in enumerate(style_crops):
        if not isinstance(crop, Image.Image):
            raise TypeError(
                f"style_crops[{idx}] must be a PIL Image, got {type(crop).__name__}."
            )
        if crop.size != exp_size:
            raise ValueError(
                f"style_crops[{idx}] must have size {exp_size}, got {crop.size}."
            )
        if crop.has_transparency_data:
            rgba = crop.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            normalized.append(Image.alpha_composite(bg, rgba).convert("RGB"))
        else:
            normalized.append(crop.convert("RGB").copy())
    return normalized


def check_gpu_dependencies(
    packages: Sequence[str] = REQUIRED_GPU_PACKAGES,
) -> dict[str, bool]:
    """Check whether GPU/ML runtime packages are installed without importing them."""
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in packages}


def require_gpu_dependencies(
    packages: Sequence[str] = REQUIRED_GPU_PACKAGES,
) -> None:
    """Raise a clear ImportError if any required Colab/GPU package is missing."""
    availability = check_gpu_dependencies(packages)
    missing = [pkg for pkg, present in availability.items() if not present]
    if missing:
        missing_str = ", ".join(missing)
        raise ImportError(
            f"Missing GPU synthesis dependencies: {missing_str}. "
            'Install them in your Colab/GPU runtime with: pip install -e ".[colab]"'
        )
