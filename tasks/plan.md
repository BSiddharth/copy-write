# Implementation Plan: CopyWrite — V1

Source spec: [docs/PRD.md](../docs/PRD.md)

## Overview

CopyWrite V1 is a modular Python/ML pipeline that takes any phone photo of handwritten English text (blank or lined paper) plus arbitrary English goal text and outputs an image of the goal text rendered in the writer's handwriting style on a clean white background. The codebase is organized into decoupled, CPU-testable CV and layout stages (`preprocess.py`, `crop.py`, `layout.py`, `pipeline.py`) paired with a lazy-imported GPU synthesis wrapper (`synthesizer.py`) around **DiffusionPen** (bypassing upstream `train.py`), delivered via a reproducible Google Colab Pro + Gradio notebook.

## Architecture Decisions

- **CPU-first testability with lazy GPU imports:** `torch`, `diffusers`, `transformers`, and `DiffusionPen` imports live inside `synthesizer.py` methods/loaders so `import copywrite` and the full `pytest` suite run locally on CPU in seconds with zero weight downloads.
- **Bypass upstream `train.py`:** Per Spike 01, `DiffusionPen/train.py` unconditionally loads the raw IAM dataset even in sampling mode. `synthesizer.py` directly instantiates `UNetModel`, `ImageEncoder`, `AutoencoderKL`, `DDIMScheduler`, and `CanineTokenizer`/`CanineModel` from public Hugging Face repos (`konnik/DiffusionPen`, `stable-diffusion-v1-5/stable-diffusion-v1-5`, `google/canine-c`).
- **OpenCV baseline before heavy OCR:** Start Stage 1b word detection with zero-extra-dependency OpenCV morphological dilation + contour filtering; only evaluate EasyOCR/PaddleOCR if real phone photos reveal word-splitting failures during Colab validation.
- **External repo cloned at runtime, not vendored:** `koninik/DiffusionPen` is cloned inside the Colab notebook and pinned to a tested commit SHA rather than copied into this repository.
- **Pure functions per stage:** Each stage accepts and returns `np.ndarray` or `PIL.Image.Image` so intermediate outputs are easy to inspect in the learning/debug visualization panel.

## Dependency Graph

```
Task 1 (Package & tooling scaffold)
 ├── Task 2 (Image load + shadow removal)
 │    └── Task 3 (Ruled-line removal)
 │         └── Task 4 (Word box detection)
 │              └── Task 5 (Top-5 256×64 crop selector) ──┐
 ├── Task 6 (Word trim + height normalize)                │
 │    └── Task 7 (Multi-line wrap canvas) ────────────────┼── Task 10 (End-to-end pipeline)
 └── Task 8 (Synthesizer config + validation)             │        └── Task 11 (Debug panel)
      └── Task 9 (DiffusionPen inference engine) ─────────┘                 │
                                                                            ▼
                                                           Task 12 (Colab Pro + Gradio notebook)
                                                                            │
                                                                            ▼
                                                           Task 13 (Colab GPU validation & lock defaults)
                                                                            │
                                                                            ▼
                                                           Task 14 (Portfolio README)
```

## Parallelization Opportunities

- **Safe to parallelize after Task 1:**
  - Track A: Stage 1 CV (`Tasks 2–5`)
  - Track B: Stage 3 Layout (`Tasks 6–7`)
  - Track C: Stage 2 Synthesizer (`Tasks 8–9`)
- **Must be sequential:** `Task 1` before all tracks; `Task 10` after Tracks A, B, and C; `Task 11` after `Task 10`; `Tasks 12 → 13 → 14`.

## Task List

Detailed acceptance criteria, verification commands, dependencies, and file scopes are tracked in [tasks/todo.md](todo.md).

### Phase 1: Foundation
- [ ] Task 1: Scaffold Python package configuration

### Checkpoint: Foundation (After Task 1)
- [ ] `uv run pytest -v` runs cleanly on CPU
- [ ] `import copywrite` succeeds with zero GPU dependencies

### Phase 2: Stage 1 — Preprocessing & Word Cropping (FR-1, FR-2)
- [ ] Task 2: Implement image loading and shadow removal
- [ ] Task 3: Implement horizontal ruled-line removal
- [ ] Task 4: Implement OpenCV word box detection
- [ ] Task 5: Implement top-5 style crop selection

### Checkpoint: Stage 1 CV Pipeline (After Tasks 2–5)
- [ ] `uv run pytest tests/test_preprocess.py tests/test_crop.py -v` passes
- [ ] Synthetic lined-paper photo produces 5 normalized `256×64` RGB word crops

### Phase 3: Stage 3 — Layout & Stitching (FR-4)
- [ ] Task 6: Implement word trimming and height normalization
- [ ] Task 7: Implement multi-line word wrapping canvas

### Checkpoint: Stage 3 Layout (After Tasks 6–7)
- [ ] `uv run pytest tests/test_layout.py -v` passes
- [ ] Multi-word wrapping and edge cases (empty, single word, oversized word) verified

### Phase 4: Stage 2 — Synthesizer & Pipeline Orchestration (FR-3, FR-5)
- [ ] Task 8: Define synthesizer config and input validation
- [ ] Task 9: Implement standalone DiffusionPen inference engine
- [ ] Task 10: Implement end-to-end pipeline orchestration
- [ ] Task 11: Implement debug visualization panel

### Checkpoint: Full Local Pipeline (After Tasks 8–11)
- [ ] Full `uv run pytest -v` suite passes on CPU with zero GPU/HF downloads
- [ ] Mocked end-to-end pipeline produces output PNG and 5-stage debug panel

### Phase 5: Colab Pro Demo, Validation & Docs (FR-6)
- [ ] Task 12: Create Colab Pro Gradio demo notebook
- [ ] Task 13: Validate on Colab Pro and lock defaults
- [ ] Task 14: Write portfolio README with stage notes

### Checkpoint: V1 Complete (After Tasks 12–14)
- [ ] All V1 success criteria in `docs/PRD.md` Section 8 verified
- [ ] Fresh Colab Pro runtime runs `notebooks/copywrite_demo.ipynb` top-to-bottom without edits
- [ ] Ready for final review

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| OpenCV contour detector splits cursive words or merges tight lines on real phone photos | High | Validate on real lined and blank photos in Task 13; tune morphological kernel ratios first, and only ask to add EasyOCR/PaddleOCR if tuning fails. |
| `labels=None` vs `labels=0` causes unexpected style drift or shape errors in DiffusionPen UNet | High | Expose `writer_label: int \| None` in `SynthesisConfig` (Task 8–9) and test both side-by-side on Colab Pro (Task 13) before locking the default. |
| Upstream `koninik/DiffusionPen` changes break imports or checkpoint paths | Medium | Record and check out a verified commit SHA in `notebooks/copywrite_demo.ipynb` during Task 13. |
| Ruled-line morphological opening erases horizontal letter strokes (e.g., `t`, `f`, `z`) | Medium | Require `min_line_ratio >= 0.25` of image width so only full-width notebook rules are removed; test with synthetic letters crossing ruled lines in Task 3. |
| Accidental GPU/torch import at package top level breaks local CPU tests | Medium | Keep all `torch`/`diffusers`/`transformers` imports lazy inside `synthesizer.py` methods and assert CPU-only importability in `tests/test_synthesizer.py`. |

## Open Questions

- **Word detector sufficiency:** Does OpenCV morphological dilation + contour filtering reliably isolate 5 intact words on real phone photos, or will we need to ask before adding EasyOCR? (Resolved in Task 13.)
- **DiffusionPen `labels` default:** Should `writer_label` default to `None` (pure style-encoder conditioning) or `0` (IAM writer ID fallback)? (Resolved via A/B visual check in Task 13.)
