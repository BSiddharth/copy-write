# Spec & PRD: CopyWrite — V1

**Status:** Draft — DiffusionPen Selected (Post-Spike 01)  
**Target Environment:** Google Colab Pro (GPU: T4/L4/A100, Python 3.13, PyTorch 2.14.1+cu130)  
**Source Inputs:**
- Idea brief: [copy-write.md](ideas/copy-write.md)
- Backbone spike notes: [01-backbone-comparison.md](spikes/01-backbone-comparison.md)
- Spike notebook: [01_backbone_comparison.ipynb](../spikes/01_backbone_comparison.ipynb)

---

## 1. Objective

**CopyWrite** is a modular Python/ML project that takes **any photo of handwritten English text** plus **arbitrary English goal text** and outputs an image of that goal text rendered in the writer's handwriting style.

It serves two primary goals:
1. **Working Portfolio Demo:** An effortless "drop any photo → get styled text" experience (no printed calibration sheet required) that reviewers can run on Colab Pro / Gradio with minimal setup.
2. **Top-Down Learning Platform:** Clean, inspectable pipeline stages (classical CV preprocessing → word detection → neural style encoding → latent diffusion synthesis) so the builder can understand the ML/CV theory by inspecting intermediate visual outputs rather than getting stuck debugging training collapse from scratch.

### Spike 01 Findings (Evidence Baseline)
Validated **DiffusionPen** (ECCV 2024) on Colab Pro (Python 3.13, PyTorch 2.14.1+cu130):
- **Compatibility:** Clean install, zero version conflicts, no IAM dataset download needed.
- **Checkpoints:** Public, ungated on Hugging Face (`konnik/DiffusionPen`, `stable-diffusion-v1-5/stable-diffusion-v1-5`, `google/canine-c`).
- **Architectural discovery:** `train.py` unconditionally tries to load the raw IAM dataset even in `--train_mode sampling`, so we bypass it and load the modules directly (`UNetModel`, `ImageEncoder`, `AutoencoderKL`, `DDIMScheduler`, `CanineTokenizer`/`CanineModel`).
- **Rubric scores:** Installs `5/5`, Checkpoint download `5/5`, Custom image support `4/5`, Baseline style/readability `3/5` (crushed 6-line ruled-paper paragraph repeated 5× with placeholder `labels=0`).
- **Key lever:** Removing ruled lines and feeding **5 distinct single-word crops (~64px tall)** instead of one crushed paragraph is the #1 lever for fidelity and spelling accuracy.
- **One-DM (Spike B):** Deferred (targets Python 3.8 + manual Google Drive downloads).

### Functional Requirements
*(**FR** = Functional Requirement — what the system must do.)*

- **FR-1: Image Loading & Cleanup** — Accept `.jpg`, `.jpeg`, `.png`; convert to grayscale; apply adaptive Gaussian thresholding for shadow removal; optionally remove horizontal ruled notebook lines with OpenCV morphological opening.
- **FR-2: Automatic Word Detection & Style Crop Selection** — Segment cleaned image into word boxes (OpenCV contour/projection baseline, evaluating EasyOCR if needed); filter noise specks and multi-line blobs; normalize up to 5 distinct word crops to `256×64` RGB on white background (repeating best crops with a warning if `< 5` words are found).
- **FR-3: Standalone DiffusionPen Synthesis Engine** — Wrap DiffusionPen inference in `src/copywrite/synthesizer.py` bypassing `train.py`; support arbitrary English text via `google/canine-c`; expose `num_steps` (default `50`), `seed`, and writer-label conditioning (`labels=None` vs `labels=0`, validated before locking default).
- **FR-4: Line Layout & Image Stitching** — Trim horizontal whitespace on generated words, normalize heights consistently, and wrap words onto a clean white canvas with configurable spacing and margins.
- **FR-5: Learning & Debug Visualization Mode** — Produce an optional step-by-step panel: `Original → Cleaned (lines removed) → Detected Boxes → Top 5 Style Crops → Final Output`.
- **FR-6: Colab Pro Notebook + Lightweight Gradio UI** — Reproducible Colab Pro notebook invoking the `src/copywrite/` package with a Gradio UI (upload photo, enter goal text, toggle `remove_lines` and debug view, set `seed`/`num_steps`, download PNG).

---

## 2. Tech Stack

- **Language & Packaging:** Python `>=3.10` (tested on `3.13` in Colab Pro), single source of truth in `pyproject.toml` (`src/` layout) managed locally with **`uv`** (`uv.lock` + `.venv/`).
- **Core / CPU dependencies (`[project.dependencies]`):** `numpy`, `opencv-python-headless`, `Pillow`, `matplotlib`.
- **Dev / Test dependencies (`[dependency-groups]` `dev`):** `pytest`.
- **Colab / GPU optional extra (`[project.optional-dependencies]` `colab`):** `diffusers`, `transformers`, `accelerate`, `huggingface_hub`, `einops`, `timm`, `kornia`, `gradio` (reuses Colab's preinstalled `torch` `2.14+cu130` — don't pin `torch` in `pyproject.toml`).
- **External Repo (cloned at runtime on Colab, not vendored):** `https://github.com/koninik/DiffusionPen` (record tested commit SHA during build).
- **Pretrained Models (public Hugging Face, no token required):**
  - `konnik/DiffusionPen` (`ema_ckpt.pt`, `iam_style_diffusionpen.pth`)
  - `stable-diffusion-v1-5/stable-diffusion-v1-5` (`vae`, `scheduler`)
  - `google/canine-c` (character-level tokenizer & encoder)

---

## 3. Commands

```bash
# Local setup with uv (creates .venv/ and installs core + dev deps from uv.lock)
uv sync

# Add a dependency (updates pyproject.toml and uv.lock)
uv add <package>
uv add --dev <package>

# Run unit tests
uv run pytest -v

# Run a single test file
uv run pytest tests/test_preprocess.py -v

# Colab Pro setup (inside notebook, installs into Colab's active runtime)
!pip install -q -e ".[colab]"
```

---

## 4. Project Structure

```text
copy-write/
├── docs/
│   ├── PRD.md                    → This V1 spec & PRD
│   ├── ideas/copy-write.md       → Original ideation one-pager
│   └── spikes/                   → Spike notes and findings
├── notebooks/
│   └── copywrite_demo.ipynb      → Clean Colab Pro + Gradio demo notebook
├── spikes/
│   └── 01_backbone_comparison.ipynb  → Completed Spike 01 throwaway notebook
├── src/
│   └── copywrite/
│       ├── __init__.py
│       ├── preprocess.py         → Stage 1a: grayscale, adaptive threshold, line removal
│       ├── crop.py               → Stage 1b: word detection & top-5 256×64 crop selector
│       ├── synthesizer.py        → Stage 2: standalone DiffusionPen wrapper (GPU)
│       ├── layout.py             → Stage 3: whitespace trim, scaling & line-wrap canvas
│       └── pipeline.py           → End-to-end runner + debug panel builder
├── tests/
│   ├── test_preprocess.py        → CPU tests with synthetic lined-paper images
│   ├── test_crop.py              → CPU tests with synthetic multi-word images
│   ├── test_layout.py            → CPU tests for wrapping, spacing & edge cases
│   ├── test_synthesizer.py       → CPU config/validation tests (no GPU needed)
│   └── test_pipeline.py          → End-to-end test using a mocked synthesizer
├── pyproject.toml                → Package metadata & deps (core, dev, colab extra)
├── uv.lock                       → Reproducible local lockfile (managed by uv)
├── .gitignore                    → Excludes weights, samples, outputs, venvs
├── .gitattributes                → Consistent LF line endings across Windows/Colab
└── README.md                     → Portfolio overview & conceptual stage notes
```

### High-Level Data Flow

```text
[User Photo] ──► preprocess.py (grayscale, adaptive thresh, line removal)
                      │
                      ▼
                 crop.py (detect words, select & pad 5 × 256×64 RGB crops)
                      │
                      ▼
[Goal Text]  ──► synthesizer.py (CANINE + MobileNetV2 + UNet + DDIM + SD v1.5 VAE)
                      │
                      ▼
                 layout.py (trim whitespace, normalize height, wrap onto white canvas)
                      │
                      ▼
                [Output PNG]  (+ optional debug visualization panel)
```

---

## 5. Code Style

- Simple, readable, well-commented functions — favor clarity for learning over heavy abstractions.
- Explicit type hints and short docstrings explaining *what* the stage does conceptually (not just parameter names).
- `snake_case` for functions/modules, `PascalCase` for dataclasses/classes, `UPPER_SNAKE_CASE` for constants.
- Pure functions where possible (take `np.ndarray` / `PIL.Image`, return `np.ndarray` / `PIL.Image`) so stages stay easy to inspect and test.

```python
from pathlib import Path
import cv2
import numpy as np


def remove_horizontal_lines(binary_img: np.ndarray, min_line_ratio: float = 0.25) -> np.ndarray:
    """Suppress ruled notebook lines using morphological opening.

    Inverts ink to white, isolates wide horizontal structures (width >= ratio * image width),
    and erases them from the original mask so vertical letter strokes stay intact.
    """
    if binary_img.ndim != 2:
        raise ValueError("Expected a 2D grayscale/binary image.")
    h, w = binary_img.shape
    kernel_width = max(15, int(w * min_line_ratio))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    inv = cv2.bitwise_not(binary_img)
    lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned_inv = cv2.subtract(inv, lines)
    return cv2.bitwise_not(cleaned_inv)
```

---

## 6. Testing Strategy

- **Framework:** `pytest` (runs locally on CPU in a few seconds — no GPU or downloads required).
- **CPU-first split:**
  - `preprocess.py`, `crop.py`, `layout.py` → tested with deterministic synthetic NumPy/Pillow images (verifying line removal, word box filtering, exact `256×64` output shape, `< 5` crop warning, line wrapping, empty/single-word inputs).
  - `synthesizer.py` → local tests cover input validation and config defaults; actual DiffusionPen weight loading & generation are verified manually on Colab Pro.
  - `pipeline.py` → end-to-end orchestration test using a tiny fake/mocked synthesizer.
- **Visual validation (Colab Pro):** Compare V1 output against Spike 01's `3/5` baseline on a real phone photo and inspect the debug panel.
- **Rule:** Never break local `pytest` to make Colab code work; keep GPU imports lazy inside `synthesizer.py` so `import copywrite` works on CPU-only machines.

---

## 7. Boundaries

- **Always do:**
  - Run `pytest` before committing code changes.
  - Keep every stage (`preprocess`, `crop`, `synthesizer`, `layout`) decoupled with clear input/output types.
  - Use lazy GPU/ML imports in `synthesizer.py` so core CV modules stay testable on CPU.
  - Make commits atomic with descriptive messages (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
  - Keep optional `HF_TOKEN` handling non-fatal when absent.
- **Ask first:**
  - Adding heavy dependencies (e.g., `easyocr`, `paddleocr`, or new pretrained models).
  - Changing the DiffusionPen backbone (e.g., switching to One-DM).
  - Modifying V1 scope or promoting any deferred V2 item.
  - Running destructive git operations or changing repo layout.
- **Never do:**
  - Commit secrets, tokens, API keys, user handwriting photos, or model weight files (`*.pt`, `*.pth`, `*.ckpt`).
  - Vendor/copy the entire upstream `DiffusionPen` repo into this repository.
  - Delete or weaken failing tests just to make CI/pytest green.
  - Hardcode local absolute paths (e.g., `D:\...`) inside `src/` or `notebooks/`.

---

## 8. Success Criteria (V1 Done When...)

- Given a single phone photo of English handwriting (blank **or** lined paper, ~1–3 sentences) and 1–3 lines of English goal text:
  1. Stage 1 produces **5 normalized `256×64` RGB word crops** with ruled lines and uneven shadows suppressed (and emits a clear warning if fewer than 5 intact words are found).
  2. Output PNG renders the goal text on a **clean white background**, readable by eye with visibly better style fidelity than Spike 01's `3/5` baseline.
  3. End-to-end runtime is **< 60 seconds** per short sentence on a Colab Pro GPU (after one-time model load).
  4. Debug panel displays all intermediate stages (`Original → Cleaned → Detected Boxes → 5 Style Crops → Output`).
  5. `pytest -v` passes locally on CPU with zero GPU or Hugging Face downloads.
  6. Fresh Colab Pro runtime runs `notebooks/copywrite_demo.ipynb` top-to-bottom without manual edits or secrets.

---

## 9. Out of Scope (Deferred)

- **V2: In-place photo text replacement** — Deferred until V1 white-background style fidelity is nailed; avoids mixing synthesis errors with inpainting/lighting harmonization errors.
- **Model training / LoRA fine-tuning from scratch** — Deferred to avoid silent training-collapse debugging before V1 ships.
- **Non-English scripts & stylized calligraphy** — Deferred because IAM-pretrained DiffusionPen is English-focused.
- **Multi-page document layout / PDF export** — Deferred to keep V1 focused on 1–3 lines of output text.
- **Local CPU inference optimization** — Deferred because Colab Pro GPU is our target runtime.
- **Calibration sheet "pro mode"** — Deferred because zero-setup "drop any photo" is much stronger for portfolio demos.

---

## 10. Open Questions

- **Word detector (decide during implementation):** Start with lightweight **OpenCV contour/projection segmentation** (zero extra deps); only evaluate **EasyOCR / PaddleOCR** if OpenCV misses words or splits cursive strokes on real phone photos.
- **DiffusionPen `labels` conditioning (verify on Colab Pro):** `labels` is an IAM writer class ID (`0..338`) that tells the UNet to mix in one of the 339 training writers, whereas `style_extractor` reads the style directly from 5 uploaded word photos. Test `labels=None` vs `labels=0` side-by-side with 5 clean word crops before locking the default in `synthesizer.py`.
