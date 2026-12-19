# Spike 01 — Candidate Handwriting Backbones

This spike compares the three pretrained few-shot handwriting models identified in [copy-write.md](../ideas/copy-write.md) before we commit to one for V1.

## Comparison Summary

| Model | Venue | Repo | Checkpoint Hosting | Style Input | Colab Pro Ergonomics |
|---|---|---|---|---|---|
| **DiffusionPen** | ECCV 2024 | [koninik/DiffusionPen](https://github.com/koninik/DiffusionPen) | **Hugging Face** ([konnik/DiffusionPen](https://huggingface.co/konnik/DiffusionPen)) + SD v1.5 VAE | Style encoder (5–15 word images or writer id) | **Best** — weights pull cleanly via `huggingface_hub` / `diffusers`, built-in paragraph sampling mode |
| **One-DM** | ECCV 2024 | [dailenson/One-DM](https://github.com/dailenson/One-DM) | Google Drive / Baidu Netdisk | **One-shot** (single word image + Laplacian high-freq map) | **Medium** — requires Python 3.8-era deps + manual/gdown download of 3 checkpoints (`One-DM`, `vae_HTR138.pth`, `ResNet18`) |
| **VATr / VATr++** | CVPR 2023 / TPAMI 2024 | [aimagelab/VATr](https://github.com/aimagelab/VATr) | Google Drive (`vatr.pth`, `IAM-32.pickle`, `resnet_18_pretrained.pth`) | Few-shot word images (15-style benchmark) | **Lower** — older PyTorch 1.13 / Python 3.9 pinning often clashes with default Colab images |

## Recommendation for the Spike
1. **Test DiffusionPen first** — fastest path to a working Colab Pro demo because checkpoints are on Hugging Face and it already uses `diffusers` + Stable Diffusion v1.5's VAE (which also aligns nicely with future V2 inpainting).
2. **Test One-DM second** — compelling if its *one-shot* high-frequency (Laplacian) style extraction noticeably outperforms DiffusionPen on real phone photos.
3. **Skip VATr unless both diffusion models disappoint** — older dependency pinning (PyTorch 1.13) adds setup friction with lower modern upside.

## How to Run
Upload [01_backbone_comparison.ipynb](../../spikes/01_backbone_comparison.ipynb) to Google Colab Pro with a GPU runtime (T4 or A100/L4), run the cells top to bottom, and record your verdict in the rubric at the bottom of the notebook.

## Outcome (Completed)
- **Winner:** **DiffusionPen** — ran cleanly on Colab Pro (Python 3.13, PyTorch 2.14.1+cu130) with public Hugging Face weights (`konnik/DiffusionPen`, `stable-diffusion-v1-5/stable-diffusion-v1-5`, `google/canine-c`).
- **One-DM (Spike B):** Skipped as unnecessary fallback since DiffusionPen passed cleanly.
- **Rubric scores (DiffusionPen):** Installs `5/5`, Checkpoint download `5/5`, Custom image support `4/5` (standalone wrapper needed to bypass `train.py`'s unconditional IAM dataset load), Baseline style/readability `3/5` (tested with a crushed 6-line ruled-paper paragraph repeated 5× and placeholder `labels=0` instead of 5 distinct blank-paper word crops).
- **Next step:** Build Stage 1 preprocessing (ruled-line removal + 5-word cropping) and compare against this `3/5` baseline, including `labels=None` vs `labels=0`.
