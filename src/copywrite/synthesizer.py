"""Stage 2 standalone DiffusionPen synthesizer wrapper, config, and validation.

All heavy ML/GPU dependencies (``torch``, ``diffusers``, ``transformers``,
``huggingface_hub``) are imported lazily inside runtime methods so ``copywrite``
stays importable and testable on CPU-only machines.

Upstream architecture and checkpoint references:
- https://github.com/koninik/DiffusionPen/blob/main/train.py
- https://github.com/koninik/DiffusionPen/blob/main/unet.py
- https://github.com/koninik/DiffusionPen/blob/main/feature_extractor.py
- https://huggingface.co/konnik/DiffusionPen
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

EXPECTED_STYLE_CROP_COUNT: int = 5
EXPECTED_STYLE_CROP_SIZE: tuple[int, int] = (256, 64)
DEFAULT_NUM_STEPS: int = 50
DEFAULT_SEED: int = 42
DEFAULT_DEVICE: str = "cuda"
DIFFUSIONPEN_HF_REPO: str = "konnik/DiffusionPen"
DIFFUSIONPEN_EMA_CKPT_FILENAME: str = "diffusionpen_iam_model_path/models/ema_ckpt.pt"
DIFFUSIONPEN_STYLE_CKPT_FILENAME: str = "style_models/iam_style_diffusionpen.pth"
SD15_HF_REPO: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CANINE_HF_REPO: str = "google/canine-c"
CANINE_MAX_LENGTH: int = 40
VAE_SCALING_FACTOR: float = 0.18215
IAM_STYLE_CLASSES: int = 339
IAM_VOCAB_SIZE: int = 79
REQUIRED_GPU_PACKAGES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "diffusers",
    "transformers",
    "huggingface_hub",
    "timm",
    "einops",
)

_UNSET: Any = object()

__all__ = [
    "CANINE_HF_REPO",
    "CANINE_MAX_LENGTH",
    "DEFAULT_DEVICE",
    "DEFAULT_NUM_STEPS",
    "DEFAULT_SEED",
    "DIFFUSIONPEN_EMA_CKPT_FILENAME",
    "DIFFUSIONPEN_HF_REPO",
    "DIFFUSIONPEN_STYLE_CKPT_FILENAME",
    "DiffusionPenModels",
    "DiffusionPenSynthesizer",
    "EXPECTED_STYLE_CROP_COUNT",
    "EXPECTED_STYLE_CROP_SIZE",
    "IAM_STYLE_CLASSES",
    "IAM_VOCAB_SIZE",
    "REQUIRED_GPU_PACKAGES",
    "SD15_HF_REPO",
    "SynthesisConfig",
    "VAE_SCALING_FACTOR",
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


@dataclass
class DiffusionPenModels:
    """Container for lazily loaded DiffusionPen inference components."""

    unet: Any
    style_encoder: Any
    vae: Any
    scheduler: Any
    tokenizer: Any
    text_encoder: Any
    torch_module: Any


def _unwrap_state_dict(raw: Any) -> dict[str, Any]:
    """Extract a raw mapping from a checkpoint object (supports nested 'state_dict')."""
    if isinstance(raw, Mapping) and "state_dict" in raw and isinstance(
        raw["state_dict"], Mapping
    ):
        return dict(raw["state_dict"])
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Expected checkpoint state dict mapping, got {type(raw).__name__}."
        )
    return dict(raw)


def _normalize_unet_state_dict(
    raw_state_dict: Mapping[str, Any],
    target_keys: set[str],
) -> dict[str, Any]:
    """Strip DataParallel ``module.`` prefixes so upstream checkpoints load on single GPU/CPU.

    Upstream ``train.py`` wraps both ``UNetModel`` and ``CanineModel`` in
    ``nn.DataParallel`` before saving ``ema_ckpt.pt``.
    """
    normalized: dict[str, Any] = {}
    for key, value in raw_state_dict.items():
        if key in target_keys:
            normalized[key] = value
            continue
        candidate = key[7:] if key.startswith("module.") else key
        if candidate in target_keys:
            normalized[candidate] = value
            continue
        nested = candidate.replace("text_encoder.module.", "text_encoder.", 1)
        normalized[nested] = value
    return normalized


def _filter_style_state_dict(
    raw_state_dict: Mapping[str, Any],
    model_state_dict: Mapping[str, Any],
) -> dict[str, Any]:
    """Match backbone weights from ``iam_style_diffusionpen.pth`` into ``ImageEncoder``.

    Drops classifier-head parameters that do not exist when ``num_classes=0``
    (matching upstream ``train.py`` lines 730-733).
    """
    updated = dict(model_state_dict)
    matched = 0
    for key, value in raw_state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        if clean_key in updated:
            target = updated[clean_key]
            if getattr(target, "shape", None) == getattr(value, "shape", None):
                updated[clean_key] = value
                matched += 1
    if matched == 0:
        raise ValueError(
            "No compatible style encoder weights matched ImageEncoder state dict."
        )
    return updated


def _import_diffusionpen_runtime(repo_dir: Path) -> dict[str, Any]:
    """Lazily import GPU frameworks and upstream DiffusionPen modules (bypassing train.py)."""
    repo_str = str(repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    torch_mod = importlib.import_module("torch")
    diffusers_mod = importlib.import_module("diffusers")
    transformers_mod = importlib.import_module("transformers")
    hf_hub_mod = importlib.import_module("huggingface_hub")
    unet_mod = importlib.import_module("unet")
    feat_mod = importlib.import_module("feature_extractor")

    return {
        "torch": torch_mod,
        "AutoencoderKL": diffusers_mod.AutoencoderKL,
        "DDIMScheduler": diffusers_mod.DDIMScheduler,
        "CanineTokenizer": transformers_mod.CanineTokenizer,
        "CanineModel": transformers_mod.CanineModel,
        "hf_hub_download": hf_hub_mod.hf_hub_download,
        "UNetModel": unet_mod.UNetModel,
        "ImageEncoder": feat_mod.ImageEncoder,
    }


class DiffusionPenSynthesizer:
    """Standalone DiffusionPen inference engine that bypasses upstream ``train.py``.

    Loads ``UNetModel``, ``ImageEncoder`` (MobileNetV2), Stable Diffusion v1.5
    ``AutoencoderKL`` + ``DDIMScheduler``, and ``google/canine-c`` directly from
    public Hugging Face repos without downloading the raw IAM dataset.
    """

    def __init__(
        self,
        config: SynthesisConfig | None = None,
        *,
        models: DiffusionPenModels | None = None,
    ) -> None:
        self.config = config if config is not None else SynthesisConfig()
        self._models: DiffusionPenModels | None = models

    @property
    def is_loaded(self) -> bool:
        """Return True when DiffusionPen inference models are initialized in memory."""
        return self._models is not None

    def load_models(self, *, force_reload: bool = False) -> DiffusionPenModels:
        """Download and initialize DiffusionPen checkpoints without invoking ``train.py``.

        Uses optional ``HF_TOKEN`` from the environment when present and treats
        its absence as non-fatal because all V1 Hugging Face repos are public.
        """
        if self._models is not None and not force_reload:
            return self._models

        require_gpu_dependencies()
        repo_dir = self.config.diffusionpen_repo_dir
        if repo_dir is None:
            raise ValueError(
                "SynthesisConfig.diffusionpen_repo_dir must point to a cloned "
                "koninik/DiffusionPen directory before calling load_models()."
            )
        missing_files = [
            name
            for name in ("unet.py", "feature_extractor.py")
            if not (repo_dir / name).is_file()
        ]
        if missing_files:
            raise FileNotFoundError(
                f"DiffusionPen repo directory '{repo_dir}' is missing required file(s): "
                f"{', '.join(missing_files)}."
            )

        runtime = _import_diffusionpen_runtime(repo_dir)
        torch_mod = runtime["torch"]
        device = self.config.device
        hf_token = os.environ.get("HF_TOKEN") or None

        ema_ckpt_path = runtime["hf_hub_download"](
            repo_id=self.config.hf_repo_id,
            filename=DIFFUSIONPEN_EMA_CKPT_FILENAME,
            token=hf_token,
        )
        style_ckpt_path = runtime["hf_hub_download"](
            repo_id=self.config.hf_repo_id,
            filename=DIFFUSIONPEN_STYLE_CKPT_FILENAME,
            token=hf_token,
        )

        tokenizer = runtime["CanineTokenizer"].from_pretrained(
            self.config.text_encoder_repo_id,
            token=hf_token,
        )
        text_encoder = runtime["CanineModel"].from_pretrained(
            self.config.text_encoder_repo_id,
            token=hf_token,
        )
        text_encoder = text_encoder.to(device).eval()
        text_encoder.requires_grad_(False)

        # Exact IAM UNetModel architecture from koninik/DiffusionPen/train.py
        unet_args = SimpleNamespace(interpolation=False, mix_rate=None)
        unet = runtime["UNetModel"](
            image_size=(
                self.config.style_crop_size[1],
                self.config.style_crop_size[0],
            ),
            in_channels=4,
            model_channels=320,
            out_channels=4,
            num_res_blocks=1,
            attention_resolutions=(1, 1),
            channel_mult=(1, 1),
            num_heads=4,
            num_classes=IAM_STYLE_CLASSES,
            context_dim=320,
            vocab_size=IAM_VOCAB_SIZE,
            text_encoder=text_encoder,
            args=unet_args,
        )
        raw_unet_ckpt = _unwrap_state_dict(
            torch_mod.load(ema_ckpt_path, map_location=device)
        )
        unet_state = _normalize_unet_state_dict(
            raw_unet_ckpt, set(unet.state_dict().keys())
        )
        unet.load_state_dict(unet_state, strict=True)
        unet = unet.to(device).eval()
        unet.requires_grad_(False)

        vae = runtime["AutoencoderKL"].from_pretrained(
            self.config.vae_repo_id,
            subfolder="vae",
            token=hf_token,
        )
        vae = vae.to(device).eval()
        vae.requires_grad_(False)

        scheduler = runtime["DDIMScheduler"].from_pretrained(
            self.config.vae_repo_id,
            subfolder="scheduler",
            token=hf_token,
        )

        style_encoder = runtime["ImageEncoder"](
            model_name="mobilenetv2_100",
            num_classes=0,
            pretrained=False,
            trainable=False,
        )
        raw_style_ckpt = _unwrap_state_dict(
            torch_mod.load(style_ckpt_path, map_location=device)
        )
        filtered_style_state = _filter_style_state_dict(
            raw_style_ckpt, style_encoder.state_dict()
        )
        style_encoder.load_state_dict(filtered_style_state)
        style_encoder = style_encoder.to(device).eval()
        style_encoder.requires_grad_(False)

        self._models = DiffusionPenModels(
            unet=unet,
            style_encoder=style_encoder,
            vae=vae,
            scheduler=scheduler,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            torch_module=torch_mod,
        )
        return self._models

    def _crops_to_style_tensor(
        self, crops: Sequence[Image.Image], torch_module: Any
    ) -> Any:
        """Convert validated 256×64 RGB crops to a ``(5, 3, 64, 256)`` tensor in ``[-1, 1]``."""
        arrays = [
            (np.asarray(crop, dtype=np.float32) / 255.0 - 0.5) / 0.5
            for crop in crops
        ]
        # Stack to (N, H, W, C) then transpose to (N, C, H, W)
        batch = np.ascontiguousarray(np.stack(arrays, axis=0).transpose(0, 3, 1, 2))
        return torch_module.from_numpy(batch).to(self.config.device)

    @staticmethod
    def _decode_latent_to_pil(latent: Any, vae: Any) -> Image.Image:
        """Decode a single ``(1, 4, 8, 32)`` VAE latent tensor into an RGB PIL image."""
        scaled = (1.0 / VAE_SCALING_FACTOR) * latent
        decoded = vae.decode(scaled).sample
        pixels = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
        arr = (
            pixels.detach()
            .cpu()
            .float()
            .permute(0, 2, 3, 1)
            .numpy()[0]
        )
        uint8_img = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(uint8_img, mode="RGB")

    def encode_style(self, style_crops: Sequence[Image.Image]) -> Any:
        """Encode 5 validated style crops once into MobileNetV2 style features."""
        crops = validate_style_crops(
            style_crops,
            expected_count=self.config.style_crop_count,
            expected_size=self.config.style_crop_size,
        )
        models = self._models if self._models is not None else self.load_models()
        torch_mod = models.torch_module
        with torch_mod.no_grad():
            style_tensor = self._crops_to_style_tensor(crops, torch_mod)
            return models.style_encoder(style_tensor).to(self.config.device)

    def synthesize_words(
        self,
        goal_text: str,
        style_crops: Sequence[Image.Image],
        *,
        num_steps: int | None = None,
        seed: int | None = _UNSET,
        writer_label: int | None = _UNSET,
    ) -> list[Image.Image]:
        """Generate one ``256×64`` RGB word image per word in ``goal_text``.

        Encodes ``style_crops`` once, then runs DDIM denoising for each word
        conditioned on CANINE character embeddings, extracted style features,
        and optional ``writer_label`` (``None`` or IAM class integer).
        """
        words = tokenize_goal_text(goal_text)
        crops = validate_style_crops(
            style_crops,
            expected_count=self.config.style_crop_count,
            expected_size=self.config.style_crop_size,
        )

        steps = (
            self.config.num_steps
            if num_steps is None
            else _validate_positive_int(num_steps, "num_steps")
        )
        effective_seed = self.config.seed if seed is _UNSET else seed
        if effective_seed is not None:
            effective_seed = _validate_non_negative_int(effective_seed, "seed")
        effective_label = (
            self.config.writer_label if writer_label is _UNSET else writer_label
        )
        if effective_label is not None:
            effective_label = _validate_non_negative_int(
                effective_label, "writer_label"
            )

        models = self._models if self._models is not None else self.load_models()
        torch_mod = models.torch_module
        device = self.config.device
        crop_w, crop_h = self.config.style_crop_size
        latent_shape = (1, 4, crop_h // 8, crop_w // 8)

        generated: list[Image.Image] = []
        with torch_mod.no_grad():
            style_tensor = self._crops_to_style_tensor(crops, torch_mod)
            style_features = models.style_encoder(style_tensor).to(device)
            labels_tensor = (
                None
                if effective_label is None
                else torch_mod.tensor(
                    [effective_label], dtype=torch_mod.long, device=device
                )
            )

            for word_idx, word in enumerate(words):
                text_features = models.tokenizer(
                    [word],
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                    max_length=CANINE_MAX_LENGTH,
                ).to(device)

                generator = None
                if effective_seed is not None:
                    generator = torch_mod.Generator().manual_seed(
                        effective_seed + word_idx
                    )
                latents = torch_mod.randn(latent_shape, generator=generator).to(device)

                models.scheduler.set_timesteps(steps)
                for timestep in models.scheduler.timesteps:
                    t_item = (
                        int(timestep.item())
                        if hasattr(timestep, "item")
                        else int(timestep)
                    )
                    t_tensor = torch_mod.full(
                        (1,), t_item, dtype=torch_mod.long, device=device
                    )
                    noise_pred = models.unet(
                        latents,
                        timesteps=t_tensor,
                        context=text_features,
                        y=labels_tensor,
                        style_extractor=style_features,
                    )
                    latents = models.scheduler.step(
                        noise_pred, timestep, latents
                    ).prev_sample

                generated.append(self._decode_latent_to_pil(latents, models.vae))

        return generated

