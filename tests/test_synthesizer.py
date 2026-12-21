"""Unit tests for Stage 2 synthesizer config, validation, and CPU-safe imports."""

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import copywrite.synthesizer as synth_mod
from copywrite.synthesizer import (
    DEFAULT_DEVICE,
    DEFAULT_NUM_STEPS,
    DEFAULT_SEED,
    DIFFUSIONPEN_EMA_CKPT_FILENAME,
    DIFFUSIONPEN_STYLE_CKPT_FILENAME,
    EXPECTED_STYLE_CROP_COUNT,
    EXPECTED_STYLE_CROP_SIZE,
    DiffusionPenModels,
    DiffusionPenSynthesizer,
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


class _FakeTensor:
    """Minimal numpy-backed tensor stand-in for CPU unit testing without PyTorch."""

    def __init__(self, data: np.ndarray, device: str = "cpu") -> None:
        self.data = np.asarray(data)
        self.device = device

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def to(self, device: str) -> "_FakeTensor":
        return _FakeTensor(self.data.copy(), device=str(device))

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return _FakeTensor(self.data.copy(), device="cpu")

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self.data.astype(np.float32), device=self.device)

    def clamp(self, lo: float, hi: float) -> "_FakeTensor":
        return _FakeTensor(np.clip(self.data, lo, hi), device=self.device)

    def permute(self, *dims: int) -> "_FakeTensor":
        return _FakeTensor(np.transpose(self.data, dims), device=self.device)

    def numpy(self) -> np.ndarray:
        return self.data.copy()

    def item(self) -> int | float:
        return self.data.item()

    def __mul__(self, other: float) -> "_FakeTensor":
        return _FakeTensor(self.data * other, device=self.device)

    def __rmul__(self, other: float) -> "_FakeTensor":
        return _FakeTensor(other * self.data, device=self.device)

    def __truediv__(self, other: float) -> "_FakeTensor":
        return _FakeTensor(self.data / other, device=self.device)

    def __add__(self, other: float) -> "_FakeTensor":
        return _FakeTensor(self.data + other, device=self.device)


class _FakeBatchEncoding(dict):
    """Minimal tokenizer output supporting .to(device)."""

    def to(self, device: str) -> "_FakeBatchEncoding":
        return _FakeBatchEncoding(
            {k: v.to(device) if hasattr(v, "to") else v for k, v in self.items()}
        )


class _FakeGenerator:
    """Deterministic generator recording manual_seed calls."""

    def __init__(self) -> None:
        self.seeds: list[int] = []
        self.rng = np.random.default_rng(0)

    def manual_seed(self, seed: int) -> "_FakeGenerator":
        self.seeds.append(seed)
        self.rng = np.random.default_rng(seed)
        return self


class _FakeTorch:
    """Lightweight fake torch namespace for testing inference loops on CPU."""

    long = np.int64
    float32 = np.float32

    def __init__(self) -> None:
        self.created_generators: list[_FakeGenerator] = []

    def Generator(self) -> _FakeGenerator:
        gen = _FakeGenerator()
        self.created_generators.append(gen)
        return gen

    def no_grad(self):
        return nullcontext()

    def from_numpy(self, arr: np.ndarray) -> _FakeTensor:
        return _FakeTensor(arr)

    def tensor(self, data: object, dtype=None, device: str = "cpu") -> _FakeTensor:
        arr = np.asarray(data, dtype=dtype)
        return _FakeTensor(arr, device=device)

    def full(
        self, shape: tuple[int, ...], fill_value: int, dtype=None, device: str = "cpu"
    ) -> _FakeTensor:
        return _FakeTensor(np.full(shape, fill_value, dtype=dtype), device=device)

    def randn(
        self, shape: tuple[int, ...], generator: _FakeGenerator | None = None
    ) -> _FakeTensor:
        rng = generator.rng if generator is not None else np.random.default_rng(999)
        return _FakeTensor(rng.standard_normal(shape).astype(np.float32))


class _FakeStyleEncoder:
    def __init__(self) -> None:
        self.calls: list[tuple[int, ...]] = []

    def __call__(self, tensor: _FakeTensor) -> _FakeTensor:
        self.calls.append(tensor.shape)
        return _FakeTensor(np.ones((tensor.shape[0], 1280), dtype=np.float32), device=tensor.device)


class _FakeTokenizer:
    def __init__(self) -> None:
        self.texts: list[list[str]] = []

    def __call__(
        self,
        texts: list[str],
        *,
        padding: str,
        truncation: bool,
        return_tensors: str,
        max_length: int,
    ) -> _FakeBatchEncoding:
        assert padding == "max_length"
        assert truncation is True
        assert return_tensors == "pt"
        assert max_length == 40
        self.texts.append(list(texts))
        return _FakeBatchEncoding(
            {"input_ids": _FakeTensor(np.ones((len(texts), max_length), dtype=np.int64))}
        )


class _FakeUNet:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(
        self,
        x: _FakeTensor,
        *,
        timesteps: _FakeTensor,
        context: _FakeBatchEncoding,
        y: _FakeTensor | None,
        style_extractor: _FakeTensor,
    ) -> _FakeTensor:
        self.calls.append(
            {
                "x_shape": x.shape,
                "t": int(timesteps.numpy()[0]),
                "y": None if y is None else int(y.numpy()[0]),
                "style_shape": style_extractor.shape,
                "context_keys": sorted(context.keys()),
            }
        )
        return _FakeTensor(np.zeros_like(x.numpy()), device=x.device)


class _FakeScheduler:
    def __init__(self) -> None:
        self.set_steps_calls: list[int] = []
        self.timesteps: list[_FakeTensor] = []

    def set_timesteps(self, num_steps: int) -> None:
        self.set_steps_calls.append(num_steps)
        self.timesteps = [
            _FakeTensor(np.array(step, dtype=np.int64))
            for step in reversed(range(num_steps))
        ]

    def step(
        self, noise_pred: _FakeTensor, timestep: _FakeTensor, sample: _FakeTensor
    ) -> SimpleNamespace:
        return SimpleNamespace(prev_sample=_FakeTensor(sample.numpy() * 0.5, device=sample.device))


class _FakeVAE:
    def __init__(self) -> None:
        self.decode_inputs: list[np.ndarray] = []

    def decode(self, latents: _FakeTensor) -> SimpleNamespace:
        self.decode_inputs.append(latents.numpy())
        # Produce deterministic pixel pattern encoding mean latent value
        val = float(np.clip(np.mean(latents.numpy()), -1.0, 1.0))
        sample = np.full((1, 3, 64, 256), val, dtype=np.float32)
        return SimpleNamespace(sample=_FakeTensor(sample, device=latents.device))


def _build_fake_synthesizer(
    *,
    num_steps: int = 3,
    seed: int | None = 42,
    writer_label: int | None = None,
) -> tuple[
    DiffusionPenSynthesizer,
    _FakeTorch,
    _FakeStyleEncoder,
    _FakeTokenizer,
    _FakeUNet,
    _FakeScheduler,
    _FakeVAE,
]:
    fake_torch = _FakeTorch()
    style_encoder = _FakeStyleEncoder()
    tokenizer = _FakeTokenizer()
    unet = _FakeUNet()
    scheduler = _FakeScheduler()
    vae = _FakeVAE()
    models = DiffusionPenModels(
        unet=unet,
        style_encoder=style_encoder,
        vae=vae,
        scheduler=scheduler,
        tokenizer=tokenizer,
        text_encoder=object(),
        torch_module=fake_torch,
    )
    config = SynthesisConfig(
        num_steps=num_steps,
        seed=seed,
        writer_label=writer_label,
        device="cpu",
    )
    synth = DiffusionPenSynthesizer(config=config, models=models)
    return synth, fake_torch, style_encoder, tokenizer, unet, scheduler, vae


def test_diffusionpen_checkpoint_constants_match_hf_manifest() -> None:
    """Checkpoint filenames match the verified konnik/DiffusionPen HF repo paths."""
    assert DIFFUSIONPEN_EMA_CKPT_FILENAME == "diffusionpen_iam_model_path/models/ema_ckpt.pt"
    assert DIFFUSIONPEN_STYLE_CKPT_FILENAME == "style_models/iam_style_diffusionpen.pth"


def test_synthesize_words_encodes_style_once_and_generates_each_word_deterministically() -> None:
    """Style crops encode once, DDIM loops per word with deterministic seeding, and RGB 256x64 images return."""
    synth, fake_torch, style_encoder, tokenizer, unet, scheduler, vae = (
        _build_fake_synthesizer(num_steps=4, seed=100, writer_label=None)
    )
    crops = _make_style_crops(count=5, size=(256, 64), mode="RGB")

    outputs = synth.synthesize_words("Hello CopyWrite world", crops)

    assert len(outputs) == 3
    for img in outputs:
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"
        assert img.size == (256, 64)

    # Style encoder called exactly once with (5, 3, 64, 256)
    assert style_encoder.calls == [(5, 3, 64, 256)]
    # Tokenizer called once per word in order
    assert tokenizer.texts == [["Hello"], ["CopyWrite"], ["world"]]
    # Scheduler configured with num_steps=4 for each of the 3 words
    assert scheduler.set_steps_calls == [4, 4, 4]
    # UNet ran 3 words * 4 steps = 12 times, always with y=None and (5, 1280) style features
    assert len(unet.calls) == 12
    assert all(call["x_shape"] == (1, 4, 8, 32) for call in unet.calls)
    assert all(call["y"] is None for call in unet.calls)
    assert all(call["style_shape"] == (5, 1280) for call in unet.calls)
    # Deterministic per-word seeds derived from base seed=100
    assert [g.seeds for g in fake_torch.created_generators] == [[100], [101], [102]]
    assert len(vae.decode_inputs) == 3

    # Re-running with identical seed produces identical pixels
    synth2, *_ = _build_fake_synthesizer(num_steps=4, seed=100, writer_label=None)
    outputs2 = synth2.synthesize_words("Hello CopyWrite world", crops)
    for img1, img2 in zip(outputs, outputs2, strict=True):
        np.testing.assert_array_equal(np.asarray(img1), np.asarray(img2))


def test_synthesize_words_forwards_writer_label_none_vs_zero_and_per_call_overrides() -> None:
    """writer_label=None vs writer_label=0 and num_steps/seed overrides propagate cleanly to UNet."""
    synth, fake_torch, _, _, unet, scheduler, _ = _build_fake_synthesizer(
        num_steps=5, seed=7, writer_label=0
    )
    crops = _make_style_crops(count=5)

    synth.synthesize_words("alpha", crops)
    assert len(unet.calls) == 5
    assert all(call["y"] == 0 for call in unet.calls)
    assert scheduler.set_steps_calls == [5]
    assert [g.seeds for g in fake_torch.created_generators] == [[7]]

    # Per-call overrides switch writer_label to None, num_steps to 2, and seed to 99
    unet.calls.clear()
    scheduler.set_steps_calls.clear()
    fake_torch.created_generators.clear()

    synth.synthesize_words("beta", crops, num_steps=2, seed=99, writer_label=None)
    assert len(unet.calls) == 2
    assert all(call["y"] is None for call in unet.calls)
    assert scheduler.set_steps_calls == [2]
    assert [g.seeds for g in fake_torch.created_generators] == [[99]]


def test_synthesize_words_supports_unseeded_generation() -> None:
    """seed=None runs without calling manual_seed on a Generator."""
    synth, fake_torch, _, _, unet, _, _ = _build_fake_synthesizer(
        num_steps=2, seed=None, writer_label=None
    )
    crops = _make_style_crops(count=5)

    outputs = synth.synthesize_words("hello", crops)
    assert len(outputs) == 1
    assert len(unet.calls) == 2
    assert fake_torch.created_generators == []


def test_normalize_state_dict_strips_dataparallel_prefixes() -> None:
    """DataParallel 'module.' and nested 'text_encoder.module.' prefixes normalize cleanly."""
    raw = {
        "module.time_embed.0.weight": 1,
        "module.text_encoder.module.encoder.weight": 2,
        "module.out.weight": 3,
    }
    target_keys = {
        "time_embed.0.weight",
        "text_encoder.encoder.weight",
        "out.weight",
    }

    normalized = synth_mod._normalize_unet_state_dict(raw, target_keys)

    assert normalized == {
        "time_embed.0.weight": 1,
        "text_encoder.encoder.weight": 2,
        "out.weight": 3,
    }


def test_load_models_uses_hf_download_without_requiring_hf_token_or_train_py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_models loads DiffusionPen components directly without HF_TOKEN or train.py."""
    # Create a fake DiffusionPen repo directory containing only unet.py & feature_extractor.py
    (tmp_path / "unet.py").write_text("class UNetModel: pass\n", encoding="utf-8")
    (tmp_path / "feature_extractor.py").write_text(
        "class ImageEncoder: pass\n", encoding="utf-8"
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)

    download_calls: list[dict] = []
    loaded_events: list[str] = []

    class _DummyModule:
        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, device: str):
            loaded_events.append(f"{self.name}.to({device})")
            return self

        def eval(self):
            loaded_events.append(f"{self.name}.eval()")
            return self

        def requires_grad_(self, flag: bool):
            return self

        def state_dict(self):
            return {"weight": np.zeros((2, 2))}

        def load_state_dict(self, state_dict, strict: bool = True):
            loaded_events.append(f"{self.name}.load_state_dict({sorted(state_dict.keys())})")

    def _fake_hf_download(*, repo_id: str, filename: str, token: str | None = None) -> str:
        download_calls.append({"repo_id": repo_id, "filename": filename, "token": token})
        return str(tmp_path / Path(filename).name)

    def _fake_unet_cls(**kwargs):
        assert kwargs["image_size"] == (64, 256)
        assert kwargs["in_channels"] == 4
        assert kwargs["model_channels"] == 320
        assert kwargs["num_classes"] == 339
        assert kwargs["args"].interpolation is False
        assert kwargs["args"].mix_rate is None
        return _DummyModule("unet")

    def _fake_encoder_cls(**kwargs):
        assert kwargs["model_name"] == "mobilenetv2_100"
        assert kwargs["num_classes"] == 0
        return _DummyModule("style_encoder")

    fake_runtime = {
        "torch": SimpleNamespace(
            load=lambda path, map_location=None: {"module.weight": np.zeros((2, 2))},
        ),
        "AutoencoderKL": SimpleNamespace(
            from_pretrained=lambda repo, subfolder=None, token=None: _DummyModule("vae")
        ),
        "DDIMScheduler": SimpleNamespace(
            from_pretrained=lambda repo, subfolder=None, token=None: _DummyModule("scheduler")
        ),
        "CanineTokenizer": SimpleNamespace(
            from_pretrained=lambda repo, token=None: _DummyModule("tokenizer")
        ),
        "CanineModel": SimpleNamespace(
            from_pretrained=lambda repo, token=None: _DummyModule("text_encoder")
        ),
        "hf_hub_download": _fake_hf_download,
        "UNetModel": _fake_unet_cls,
        "ImageEncoder": _fake_encoder_cls,
    }

    monkeypatch.setattr(synth_mod, "require_gpu_dependencies", lambda: None)
    monkeypatch.setattr(
        synth_mod, "_import_diffusionpen_runtime", lambda repo_dir: fake_runtime
    )

    synth = DiffusionPenSynthesizer(
        SynthesisConfig(diffusionpen_repo_dir=tmp_path, device="cpu")
    )
    models = synth.load_models()

    assert synth.is_loaded is True
    assert models.unet.name == "unet"
    assert models.style_encoder.name == "style_encoder"
    assert len(download_calls) == 2
    assert all(call["token"] is None for call in download_calls)
    assert {call["filename"] for call in download_calls} == {
        DIFFUSIONPEN_EMA_CKPT_FILENAME,
        DIFFUSIONPEN_STYLE_CKPT_FILENAME,
    }
    assert "unet.load_state_dict(['weight'])" in loaded_events
    assert "style_encoder.load_state_dict(['weight'])" in loaded_events
    # Confirm train.py was never needed or created
    assert not (tmp_path / "train.py").exists()


def test_load_models_raises_clear_errors_when_repo_dir_missing_or_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_models surfaces clear errors when DiffusionPen repo dir is unset or incomplete."""
    monkeypatch.setattr(synth_mod, "require_gpu_dependencies", lambda: None)

    unset_synth = DiffusionPenSynthesizer(SynthesisConfig(diffusionpen_repo_dir=None))
    with pytest.raises(ValueError, match="diffusionpen_repo_dir"):
        unset_synth.load_models()

    incomplete_synth = DiffusionPenSynthesizer(
        SynthesisConfig(diffusionpen_repo_dir=tmp_path)
    )
    with pytest.raises(FileNotFoundError, match="unet.py"):
        incomplete_synth.load_models()


def test_synthesizer_source_has_no_hardcoded_local_paths() -> None:
    """Source code in synthesizer.py must not contain hardcoded local paths."""
    source = Path(synth_mod.__file__).read_text(encoding="utf-8")
    assert "D:\\" not in source
    assert "C:\\" not in source

