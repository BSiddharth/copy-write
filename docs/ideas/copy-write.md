# CopyWrite — Few-Shot Handwriting Style Transfer Pipeline

## Problem Statement
How might we let anyone drop a single photo of arbitrary handwriting and generate new text in that same handwriting style — in a modular Python/ML pipeline that delivers a working portfolio demo fast while building deep conceptual understanding of computer vision and generative models?

## Recommended Direction
Build a **Top-Down Modular Pretrained Pipeline** split into clean, swappable stages, running on **Google Colab Pro**:

1. **Stage 1 — Style Extraction (CV + OCR):** Accept any photo of handwritten text, detect word bounding boxes (e.g., PaddleOCR / EasyOCR), deskew and clean the background (adaptive thresholding / ink binarization), and extract 5–15 clean word crops that represent the writer's style.
2. **Stage 2 — Few-Shot Handwriting Synthesis (V1 Core):** Feed the extracted style crops + user's goal text into a pretrained few-shot handwriting model (evaluating **One-DM**, **DiffusionPen**, or **VATr** pretrained on IAM) to generate each goal word/line on a plain white background, then stitch lines into a clean output image.
3. **Stage 3 — In-Place Photo Replacement (V2 Extension, Deferred):** Erase original text from the source photo using an inpainter (e.g., **LaMa**) and composite the generated ink back onto the original paper texture, lighting, and perspective.

This direction avoids "training-loop purgatory" (where beginners + coding agents burn hours debugging silent GAN/diffusion collapse) while keeping every stage inspectable so you can peel back the onion conceptually — visualizing OCR boxes, style embeddings, and denoising steps as you go.

## Key Assumptions to Validate
- [ ] **Pretrained weights & setup work cleanly on Colab Pro** — *How to test:* Run a 1-hour spike notebook installing and running inference on 1–2 candidate models (e.g., One-DM and DiffusionPen/VATr) using their official IAM checkpoints and sample inputs.
- [ ] **Phone-photo preprocessing bridges the IAM domain gap** — *How to test:* Take 3–5 real phone photos of handwriting (varying lighting, lined vs. blank paper), run the Stage 1 binarization + word-crop pipeline, and check whether the generated output still recognizably matches each writer's style.
- [ ] **Auto word-detection handles messy handwriting reliably** — *How to test:* Run PaddleOCR / text detection on those same 3–5 phone photos and verify it extracts at least 5 clean, intact word crops without slicing letters in half.

## MVP Scope (V1)
**In:**
- Single-photo input (any photo of English handwritten text, ~1–3 sentences).
- Automated preprocessing pipeline: word detection, cropping, and ink/background cleanup.
- Pretrained few-shot handwriting generator producing crisp black-on-white output for arbitrary goal text (1–3 lines).
- Reproducible Colab Pro notebook + lightweight Gradio demo UI so anyone (including portfolio reviewers) can test it with zero setup.
- Short conceptual notes/visualizations for each stage (intermediate crops, binarized masks, final output) to reinforce theoretical learning and showcase understanding in the README.

**Out (for V1):**
- In-place text replacement on the original photo background (V2).
- Training or fine-tuning models from scratch.
- Full multi-page document layout / pagination.

## Not Doing (and Why)
- **Training a handwriting model from scratch** — High risk of burning Colab credits debugging silent training collapse without prior ML intuition; we can always fine-tune a single module later once V1 works.
- **Requiring a printed calibration sheet** — Kills portfolio demo usability; nobody reviewing your repo will print and scan a form just to try it.
- **V2 background preservation & lighting harmonization in V1** — Mixing handwriting synthesis quality issues with photo compositing issues makes it impossible to tell which stage is failing. Nail white-background style fidelity first.
- **Non-English scripts & stylized calligraphy** — IAM-pretrained models are English-only; supporting other scripts requires different datasets and models.
- **Local CPU optimization** — Colab Pro gives us GPU access; optimizing for CPU inference adds engineering friction with zero learning benefit right now.

## Open Questions
- Which specific pretrained backbone (**One-DM**, **DiffusionPen**, or **VATr**) has the cleanest working weights, dependencies, and visual fidelity on Colab Pro today? (Resolved by our first validation spike.)
- Should the project live primarily as a clean Python package (`src/`) invoked by a Colab notebook, or notebook-first with scripts extracted later?
