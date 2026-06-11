# MLLM_MoSLT — Moroccan Sign Language → Arabic Translation with a Multimodal LLM

Gloss-free isolated sign recognition/translation for **Moroccan Sign Language (MoSL)**: sign video → diacritized Arabic word, built around a frozen **Qwen2.5-3B-Instruct** LLM with **QLoRA** adapters and a two-stream visual front-end. Trains end-to-end on a **single 16 GB GPU** (Kaggle T4).

> Master's thesis project — Ez-Zahra Radouan, Ibn Zohr University (FPO Ouarzazate), 2026.
> **Agents / contributors: read [`AGENTS.md`](AGENTS.md) before changing anything.**

## Architecture

1. **Skeleton stream** — MediaPipe Holistic: 120 keypoints/frame (body 8, hands 21+21, face 70) × (x,y) = **240 dims**, T=128, torso-centered normalization, interpolation + attention mask → Transformer encoder (4 layers, d=384, 6 heads).
2. **RGB stream** — 32 sampled frames → frozen **CLIP ViT-B/32** → (32, 768) → light Transformer encoder (2 layers).
3. **Temporal pooling** → 32 visual tokens per stream → **residual fusion** (skeleton primary, RGB correction; learned null embedding when RGB is missing).
4. **Projector** — 2-layer MLP + **RMS rescaling** (critical: matches the magnitude of pretrained embeddings) → tokens inserted just before the answer span in the chat template.
5. **Qwen2.5-3B-Instruct** frozen in 4-bit NF4 + **LoRA** (r=16, α=32, dropout 0.05 on q,k,v,o,gate,up,down).
6. **Loss** = CE on the answer span + auxiliary classification loss (λ=1.0) against modality collapse. **Two-phase training**: Stage A visual pretraining (probe classifier, no LLM), then joint.

## Data

- **2,216 clips, 1,610 unique Arabic labels** (`text_ar`). ~**74% of labels have exactly ONE clip** ("near-one-shot") — this is the binding constraint of the whole project.
- Leak-free split **by label**: train 1,658 / dev 439 / test 119 (all dev/test labels appear in train).
- The preprocessed dataset (`mslt_preprocessed/`: npz skeletons, CLIP rgb features, tensors.h5, meta CSVs) is **not in this repo** (too large). Get it here: **{{LIEN_KAGGLE_DATASET}}**
- `MIN_FREQ` experiments keep only labels with ≥ K clips (original split preserved):

| K | classes | train / dev / test | chance top-1 |
|---|---------|--------------------|--------------|
| 1 (full) | 1,610 | 1,658 / 439 / 119 | 0.06% |
| 2 | 439 | 487 / 439 / 119 | 0.23% |
| 4 | 31  | 79 / 31 / 31      | 3.2%  |
| 6 | 5   | 20 / 5 / 5        | 20%   |

## Repository structure

```
notebooks/                  # original pipeline (full dataset)
  pfe-code_pretraitement_execute.ipynb       # preprocessing (already run)
  pfe-code_pipline_full_execute.ipynb        # training, full dataset
  pfe-code-slt_evaluation_*.ipynb            # evaluation, full dataset
notebooks_filter/           # MIN_FREQ experiments (set MIN_FREQ in the top cell)
  pfe-code_pipline_full_MINFREQ_execute.ipynb
  pfe-code-slt_evaluation_MINFREQ_execute.ipynb
notebook3_results/          # measured results, full dataset (JSON/CSV + curves)
notebooks_filter_resultat/
  notebook3_results_minfreq2/   # measured results, MIN_FREQ=2 (history, curves, qualitative)
figures/                    # report figures
```

## Measured baselines (honest numbers — beat them, don't fake them)

| Metric | Full (1,610 cls) | MIN_FREQ=2 (439 cls) |
|---|---|---|
| Stage A visual probe, top-1 / top-5 | 5.0% / 6.0% | **5.24% / 10.0%** |
| End-to-end constrained (pool-200, prior-corrected, 30 clips) | 3.3% / 3.3% | {{À_COMPLÉTER_30/30}} |
| Counterfactual Δ = logp(label\|video) − logp(label\|zero) | **+2.03** (40/40 positive) | ≈ **+1.4** (~39/40 positive) |
| Free-generation exact-match | ~0 | 0/100 |
| Dev CE at last checkpoint | 1.66 | 3.19 |

Reading: the model **genuinely uses the video** (counterfactual), free decoding is **prior-dominated** (expected under near-one-shot), and the **bottleneck is data, not architecture** — the Stage A probe ceiling (~5%) caps everything downstream on the big lexicons.

## How to run

Designed for **Kaggle (1× T4 16 GB)**. Attach the dataset, open a notebook, set `MIN_FREQ` (filter notebooks), Run All. Reference timings on T4: training epoch (K=2) ≈ 29–32 min (dev generation eval dominates); Stage A ≈ 18 min; constrained scoring ≈ 77 s/clip vs 200 candidates.
