# CopyWrite V1 — Task Checklist

Plan document: [tasks/plan.md](plan.md)  
Source spec: [docs/PRD.md](../docs/PRD.md)

---

## Phase 1: Foundation

## Task 1: Scaffold Python package configuration

**Description:** Set up the `src/`-layout Python package in `pyproject.toml` (single source of truth for core, dev, and `colab` optional dependencies), `uv.lock`, git hygiene files, and an initial package import smoke test so local `uv` + `pytest` workflows work cleanly on CPU.

**Acceptance criteria:**
- [x] `pyproject.toml` configures `copywrite` under `src/` layout for Python `>=3.10`.
- [x] `pyproject.toml` defines `[project.dependencies]` (core CPU deps), `[dependency-groups]` `dev` (`pytest`), and `[project.optional-dependencies]` `colab` (GPU + Gradio + DiffusionPen deps, without pinning `torch`) matching `docs/PRD.md` Section 2, with `uv.lock` generated.
- [x] `.gitignore` excludes `.venv/`, weights (`*.pt`, `*.pth`, `*.ckpt`), samples, and outputs; `.gitattributes` enforces LF line endings.

**Verification:**
- [x] Environment installs cleanly: `uv sync`
- [x] Tests pass: `uv run pytest -v`
- [x] Manual check: `uv run python -c "import copywrite"` succeeds with exit code 0 on CPU.

**Dependencies:** None

**Files likely touched:**
- `pyproject.toml`
- `uv.lock`
- `.gitignore`
- `.gitattributes`
- `src/copywrite/__init__.py`

**Estimated scope:** Medium (5 small config/init files)

---

## Checkpoint: Foundation (After Task 1)
- [x] `uv run pytest -v` runs without errors
- [x] `import copywrite` succeeds on CPU with no GPU packages installed
- [x] Review with human before proceeding

---

## Phase 2: Stage 1 — Preprocessing & Word Cropping (FR-1, FR-2)

## Task 2: Implement image loading and shadow removal

**Description:** Create Stage 1a core utilities in `preprocess.py` to load `.jpg`, `.jpeg`, and `.png` images, convert them to grayscale, and apply adaptive Gaussian thresholding to strip uneven phone-camera shadows.

**Acceptance criteria:**
- [x] `load_image` accepts a file path (`str | Path`), `PIL.Image.Image`, or `np.ndarray` and rejects unsupported extensions or missing files with clear errors.
- [x] `to_grayscale` and `binarize_adaptive` produce a 2D `uint8` binary image (`0` ink, `255` white background) that removes a synthetic illumination gradient while preserving synthetic dark strokes.
- [x] All functions are pure, type-hinted, and documented with concise conceptual docstrings.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_preprocess.py -v`
- [x] Manual check: Verify synthetic shadowed image test confirms background becomes uniformly white (`255`) and text strokes remain black (`0`).

**Dependencies:** Task 1

**Files likely touched:**
- `src/copywrite/preprocess.py`
- `tests/test_preprocess.py`

**Estimated scope:** Small (2 files)

---

## Task 3: Implement horizontal ruled-line removal

**Description:** Add OpenCV morphological-opening ruled-line suppression and a top-level `preprocess_image(image, remove_lines=True)` helper to `preprocess.py` so notebook lines are erased without destroying vertical letter strokes.

**Acceptance criteria:**
- [x] `remove_horizontal_lines` validates 2D input and suppresses wide horizontal lines (`>= min_line_ratio * width`) while preserving vertical/short letter strokes.
- [x] `preprocess_image(image, remove_lines=True)` runs load → grayscale → adaptive threshold → optional line removal and returns a 2D binary `np.ndarray`.
- [x] Synthetic lined-paper tests verify ruled lines are removed when `remove_lines=True` and preserved when `remove_lines=False`.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_preprocess.py -v`
- [x] Manual check: Confirm vertical strokes crossing a synthetic horizontal line retain ink pixels after `remove_horizontal_lines`.

**Dependencies:** Task 2

**Files likely touched:**
- `src/copywrite/preprocess.py`
- `tests/test_preprocess.py`

**Estimated scope:** Small (2 files)

---

## Task 4: Implement OpenCV word box detection

**Description:** Create Stage 1b word segmentation in `crop.py` using OpenCV morphological dilation and contour extraction to locate candidate word bounding boxes and filter out noise specks and multi-line blobs.

**Acceptance criteria:**
- [x] `detect_word_boxes` takes a 2D binary image and returns `(x, y, w, h)` bounding boxes sorted in reading order (top-to-bottom, left-to-right).
- [x] `filter_word_boxes` drops tiny noise specks and overly tall multi-line or margin-artifact blobs using configurable min/max size and aspect-ratio heuristics.
- [x] Synthetic multi-word image tests confirm each distinct word is detected as a separate box and noise dots are ignored.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_crop.py -v`
- [x] Manual check: Confirm reading-order sorting on a 2-line synthetic paragraph image.

**Dependencies:** Task 3

**Files likely touched:**
- `src/copywrite/crop.py`
- `tests/test_crop.py`

**Estimated scope:** Small (2 files)

---

## Task 5: Implement top-5 style crop selection

**Description:** Complete `crop.py` by normalizing detected word crops onto `256×64` RGB white canvases and selecting up to 5 distinct representative crops, emitting a clear warning and repeating best crops when fewer than 5 words are found.

**Acceptance criteria:**
- [x] `normalize_word_crop` resizes a word crop preserving aspect ratio and centers it on a `256×64` RGB white (`255`) canvas.
- [x] `select_style_crops` returns a tuple of `(crops, boxes, warnings)` with exactly `num_crops=5` `PIL.Image.Image` crops of size `(256, 64)` in `"RGB"` mode.
- [x] When fewer than 5 valid words are detected, `select_style_crops` repeats the best available crops to reach 5 and records a clear warning message (and raises `ValueError` if 0 words are found).

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_crop.py -v`
- [x] Manual check: Confirm synthetic 2-word image returns 5 RGB `256×64` crops plus a non-empty warning.

**Dependencies:** Task 4

**Files likely touched:**
- `src/copywrite/crop.py`
- `tests/test_crop.py`

**Estimated scope:** Small (2 files)

---

## Checkpoint: Stage 1 CV Pipeline (After Tasks 2–5)
- [x] `uv run pytest tests/test_preprocess.py tests/test_crop.py -v` passes
- [x] Synthetic lined-paper image flows cleanly from `preprocess_image` → `select_style_crops` into 5 `256×64` RGB crops
- [ ] Review with human before proceeding

---

## Phase 3: Stage 3 — Layout & Stitching (FR-4)

## Task 6: Implement word trimming and height normalization

**Description:** Create Stage 3 word-cleanup helpers in `layout.py` to crop excess white borders around synthesized word images and scale words to a consistent height while preserving aspect ratio.

**Acceptance criteria:**
- [x] `trim_whitespace` strips surrounding white padding from a word `PIL.Image.Image` (with configurable threshold and small inner padding) and handles all-white images safely without crashing.
- [x] `normalize_word_height` scales a trimmed word image to `target_height` preserving aspect ratio with high-quality resampling.
- [x] Unit tests cover normal words, tight crops, extra-wide padding, and blank-image edge cases.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_layout.py -v`
- [x] Manual check: Confirm aspect ratio is preserved within 1px rounding across varying input dimensions.

**Dependencies:** Task 1

**Files likely touched:**
- `src/copywrite/layout.py`
- `tests/test_layout.py`

**Estimated scope:** Small (2 files)

---

## Task 7: Implement multi-line word wrapping canvas

**Description:** Add `layout_words` to `layout.py` to arrange trimmed, normalized word images onto a clean white RGB canvas with configurable `max_width`, `word_spacing`, `line_spacing`, and `margin`.

**Acceptance criteria:**
- [x] `layout_words` wraps words onto new lines whenever adding the next word exceeds `max_width - 2 * margin`, producing a white RGB `PIL.Image.Image`.
- [x] Handles edge cases cleanly: empty word list (raises `ValueError`), single word, and a single word wider than `max_width` (places on its own line without infinite loop).
- [x] Unit tests assert exact line wrapping counts, canvas dimensions, and pure white background pixels outside ink regions.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_layout.py -v`
- [x] Manual check: Confirm multi-line output height increases proportionally with line count and `line_spacing`.

**Dependencies:** Task 6

**Files likely touched:**
- `src/copywrite/layout.py`
- `tests/test_layout.py`

**Estimated scope:** Small (2 files)

---

## Checkpoint: Stage 3 Layout (After Tasks 6–7)
- [x] `uv run pytest tests/test_preprocess.py tests/test_crop.py tests/test_layout.py -v` passes
- [x] All CPU CV and layout stages have clean, deterministic tests
- [ ] Review with human before proceeding

---

## Phase 4: Stage 2 — Synthesizer & Pipeline Orchestration (FR-3, FR-5)

## Task 8: Define synthesizer config and input validation

**Description:** Create the CPU-safe foundation of `synthesizer.py`: `SynthesisConfig` dataclass, input validation for style crops and goal text, word tokenization, and lazy GPU dependency checks so importing the module never requires `torch` or `diffusers`.

**Acceptance criteria:**
- [x] `SynthesisConfig` exposes `num_steps: int = 50`, `seed: int | None = 42`, `writer_label: int | None = None`, `diffusionpen_repo_dir: Path | None`, and `device: str = "cuda"`.
- [x] Validation functions reject empty/non-English-whitespace-only goal text, `num_steps <= 0`, or style crop lists whose count != 5 or size != `(256, 64)`.
- [x] `import copywrite.synthesizer` succeeds on a CPU-only machine with zero `torch`/`diffusers` imports at module load time.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_synthesizer.py -v`
- [x] Manual check: Verify `sys.modules` does not contain `torch` after `import copywrite.synthesizer`.

**Dependencies:** Task 1

**Files likely touched:**
- `src/copywrite/synthesizer.py`
- `tests/test_synthesizer.py`

**Estimated scope:** Small (2 files)

---

## Task 9: Implement standalone DiffusionPen inference engine

**Description:** Complete `DiffusionPenSynthesizer` in `synthesizer.py` to bypass upstream `train.py` by directly loading `UNetModel`, `ImageEncoder`, `AutoencoderKL`, `DDIMScheduler`, and `CanineTokenizer`/`CanineModel` from Hugging Face (`konnik/DiffusionPen`, `stable-diffusion-v1-5/stable-diffusion-v1-5`, `google/canine-c`), encoding the 5 style crops, and generating word images deterministically with `seed` and `writer_label`.

**Acceptance criteria:**
- [x] `load_models` downloads/loads checkpoints via `huggingface_hub` / `diffusers` / `transformers` without requiring `HF_TOKEN` (optional token is non-fatal if absent) and without invoking `train.py`.
- [x] `synthesize_words(goal_text, style_crops)` encodes the 5 `256×64` style crops once, runs DDIM sampling for each word in `goal_text` using `num_steps`, `seed`, and `writer_label` (`None` or `int`), and returns `list[PIL.Image.Image]`.
- [x] Unit tests with mocked model components verify word loop, deterministic seeding call, and `writer_label=None` vs `writer_label=0` forwarding on CPU.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_synthesizer.py -v`
- [x] Manual check: Confirm no hardcoded local paths (e.g., `D:\...`) exist in `synthesizer.py`.

**Dependencies:** Task 8

**Files likely touched:**
- `src/copywrite/synthesizer.py`
- `tests/test_synthesizer.py`

**Estimated scope:** Small (2 files)

---

## Task 10: Implement end-to-end pipeline orchestration

**Description:** Create `pipeline.py` with `PipelineConfig`, `PipelineResult`, and `run_pipeline` to connect `preprocess` → `crop` → `synthesizer` → `layout`, accepting an injectable synthesizer so the full flow is testable on CPU with a fake synthesizer.

**Acceptance criteria:**
- [x] `run_pipeline(photo, goal_text, synthesizer, config)` executes all four stages in order and returns a `PipelineResult` containing `original`, `cleaned`, `boxes`, `style_crops`, `generated_words`, `output`, and `warnings`.
- [x] `remove_lines`, `seed`, `num_steps`, and layout options are configurable via `PipelineConfig`.
- [x] End-to-end CPU test in `tests/test_pipeline.py` runs `run_pipeline` on a synthetic lined-paper image with a fake synthesizer and verifies output PNG and propagated warnings.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_pipeline.py -v`
- [x] Manual check: Verify `run_pipeline` works with both `remove_lines=True` and `remove_lines=False`.

**Dependencies:** Tasks 5, 7, 9

**Files likely touched:**
- `src/copywrite/pipeline.py`
- `tests/test_pipeline.py`

**Estimated scope:** Small (2 files)

---

## Task 11: Implement debug visualization panel

**Description:** Add `build_debug_panel(result: PipelineResult) -> PIL.Image.Image` in `pipeline.py` to render the 5-stage visual inspection strip (`Original → Cleaned → Detected Boxes → Top 5 Style Crops → Final Output`) for learning and debugging.

**Acceptance criteria:**
- [x] `build_debug_panel` draws detected bounding boxes on the cleaned image and composes all 5 stages with clear titles into a single RGB `PIL.Image.Image`.
- [x] `run_pipeline` optionally populates `result.debug_panel` when `config.include_debug_panel=True` and skips it when `False`.
- [x] Unit test verifies `build_debug_panel` returns a non-empty RGB image of expected dimensions without requiring a display server (uses non-interactive `Agg` backend if matplotlib is used).

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_pipeline.py -v`
- [x] Manual check: Save a debug panel from the mocked test to a temporary path (outside git) and inspect layout readability.

**Dependencies:** Task 10

**Files likely touched:**
- `src/copywrite/pipeline.py`
- `tests/test_pipeline.py`

**Estimated scope:** Small (2 files)

---

## Checkpoint: Full Local Pipeline (After Tasks 8–11)
- [x] Full test suite passes on CPU: `uv run pytest -v`
- [x] Zero GPU packages or Hugging Face downloads needed for local tests
- [x] Mocked end-to-end pipeline produces both output PNG and 5-stage debug panel
- [ ] Review with human before proceeding

---

## Phase 5: Colab Pro Demo, Validation & Documentation (FR-6)

## Task 12: Create Colab Pro Gradio demo notebook

**Description:** Build `notebooks/copywrite_demo.ipynb` so a fresh Colab Pro GPU runtime can install `copywrite`, clone `koninik/DiffusionPen`, load checkpoints, and launch a Gradio UI (photo upload, goal text, `remove_lines` toggle, debug panel toggle, `seed`, `num_steps`, and PNG download).

**Acceptance criteria:**
- [ ] Notebook installs deps via `!pip install -q -e ".[colab]"` and clones `koninik/DiffusionPen` without hardcoded local paths or required secrets.
- [ ] Gradio interface exposes photo upload, goal text input, `remove_lines` checkbox, debug view checkbox, `seed` and `num_steps` controls, output PNG preview + download, and warning display.
- [ ] Notebook includes a concise non-Gradio quick-test cell for direct inspection of `PipelineResult` and `debug_panel`.

**Verification:**
- [ ] Tests pass: `uv run pytest -v` (confirm repo stays green)
- [ ] Manual check: Validate notebook JSON parses cleanly (`python -m json.tool notebooks/copywrite_demo.ipynb`) and contains zero hardcoded local paths or tokens.

**Dependencies:** Task 11

**Files likely touched:**
- `notebooks/copywrite_demo.ipynb`

**Estimated scope:** Small (1 file)

---

## Task 13: Validate on Colab Pro and lock defaults

**Description:** Run `notebooks/copywrite_demo.ipynb` on a fresh Colab Pro GPU runtime using real phone photos (blank and lined paper) to resolve the two PRD open questions (`labels=None` vs `labels=0`, and OpenCV word detection quality) and verify V1 performance and visual criteria.

**Acceptance criteria:**
- [ ] Side-by-side Colab comparison of `writer_label=None` vs `writer_label=0` with 5 clean word crops is completed and the winning default is locked in `src/copywrite/synthesizer.py`.
- [ ] Tested `koninik/DiffusionPen` commit SHA is recorded and pinned in `notebooks/copywrite_demo.ipynb`.
- [ ] Real phone photo end-to-end runtime is `< 60s` per short sentence (after model load) and output visually beats Spike 01's `3/5` baseline; if OpenCV word detection fails on real photos, escalate before adding any OCR dependency.

**Verification:**
- [ ] Tests pass: `uv run pytest -v`
- [ ] Manual check: Run `notebooks/copywrite_demo.ipynb` top-to-bottom on a fresh Colab Pro runtime without manual edits and inspect the 5-stage debug panel.

**Dependencies:** Task 12

**Files likely touched:**
- `src/copywrite/synthesizer.py`
- `notebooks/copywrite_demo.ipynb`
- `docs/PRD.md` (optional: mark open questions resolved)

**Estimated scope:** Small (2–3 files)

---

## Task 14: Write portfolio README with stage notes

**Description:** Create `README.md` documenting CopyWrite V1 as both a portfolio demo and a top-down learning resource, covering architecture, conceptual notes for each pipeline stage, local CPU development/testing commands, and Colab Pro setup.

**Acceptance criteria:**
- [ ] Explains the 4 pipeline stages (`preprocess`, `crop`, `synthesizer`, `layout`) conceptually for learners, including the data-flow diagram.
- [ ] Documents exact local `uv` setup and `pytest` commands plus Colab Pro notebook usage.
- [ ] Clearly states V1 scope, known limitations (English-only, white background), and deferred V2 direction.

**Verification:**
- [ ] Tests pass: `uv run pytest -v`
- [ ] Manual check: Verify all links in `README.md` resolve to existing repo files.

**Dependencies:** Task 13

**Files likely touched:**
- `README.md`

**Estimated scope:** Small (1 file)

---

## Checkpoint: V1 Complete (After Tasks 12–14)
- [ ] All acceptance criteria in `docs/PRD.md` Section 8 met
- [ ] `uv run pytest -v` passes locally on CPU
- [ ] Fresh Colab Pro runtime runs `notebooks/copywrite_demo.ipynb` top-to-bottom cleanly
- [ ] Ready for final review
