# AGENTS.md — instructions for AI agents working on this repository

You are working on a Master's-thesis research codebase (sign language translation, low-resource). Read `README.md` first for architecture, data and baselines. Then follow these rules — they encode hard-won experience.

## 1. Non-negotiable integrity rules

- **Never modify the train/dev/test split.** It is leak-free by label; that property must survive every change.
- **Never evaluate on training clips**, never augment or duplicate dev/test, never shrink or bias the candidate lexicon of the constrained evaluation.
- **Always report accuracy next to its chance level** (lexicon size changes between MIN_FREQ experiments).
- If a change would inflate metrics without real learning, do not do it — flag it in your report instead.
- **Justify before you run**: every hyperparameter or architecture change needs a 1–3 sentence written justification (reasoning, prior result, or literature) before launching.
- **One factor at a time** (or a small clean grid), always compared to the baseline with the same seed and protocol.

## 2. Objectives, in strict priority order

- **P1 — MIN_FREQ=6** (cheap, iterate here first): reach **≥ 50% top-1 in constrained decoding** (full 5-class lexicon, prior-corrected) on the 10 held-out clips. Also report free-generation exact-match. Full run ≈ 30–60 min on a T4.
- **P2 — MIN_FREQ=4**: maximize constrained top-1 (target ≥ 25–50%; chance 3.2%; 62 held-out clips).
- **P3 — MIN_FREQ=2**: improve constrained top-1/top-5 over the baseline (pool-200 prior-corrected protocol).
- **Out of scope**: chasing 50% exact-match on the full 1,610-class set. The measured visual-probe ceiling there is ~5% — data-imposed. If you believe an architecture change can move that ceiling, prove it on the **Stage A probe first** (cheap) before any end-to-end run.

## 3. Levers you may use (each with written justification)

1. **Hyperparameters**: lr_head, lr_lora, max_epochs, batch/grad_accum, LoRA r/α/dropout, aux-loss λ, label smoothing, warmup ratio, scheduler, Stage A schedule.
2. **Architecture** (yes, layer counts may change): skeleton encoder depth 2–8, d_model 256–512, num_visual_tokens 8–64, RGB encoder depth, fusion variant (residual / gated / concat+MLP), projector depth 1–3. For any visual-side change, also report the **Stage A probe top-1/top-5** so we see whether the visual ceiling itself moved.
3. **Data-side (likely highest leverage under near-one-shot — prioritize)**: skeleton augmentation on TRAIN ONLY (temporal jitter/resampling, small Gaussian keypoint noise, small rotation/scale), feature-space mixup, RGB dropout. Horizontal mirroring ONLY with an explicit argument that it is linguistically safe for these isolated signs (left/right can be meaningful in sign languages).
4. **Training regime**: longer Stage A, freeze/unfreeze schedules, model selection on dev_loss.
5. **Decoding**: keep the constrained protocol semantics (mean per-token log-likelihood per candidate, prior-corrected by subtracting the zero-video score). You may make it faster (KV-cache reuse of the prompt+video prefix) but not change what it measures.

## 4. Known pitfalls — we already hit all of these

- **Early stopping on exact-match is noise here** (best "EM" was 2/439 clips at epoch 0 and it killed a healthy run). Select and early-stop on **dev_loss**; patience ≥ half of max_epochs.
- **Tiny subsets break gradient accumulation**: K=6 has 20 train clips → 5 micro-batches/epoch; grad_accum=8 ⇒ ~1 optimizer step/epoch. Use grad_accum 1–2 for K=4/6.
- **The checkpoint directory is SHARED across runs** in the original notebooks. The auxiliary head size differs between MIN_FREQ values → loading a stale checkpoint crashes or corrupts. Wipe checkpoints between configs; prefer per-config run dirs.
- **Constrained-eval cost explodes with lexicon size**: 439 candidates × 558 clips ≈ 20 h on a T4. Full-lexicon eval is for K=4/6 only; for K=2 use pool-200 (1 true + 199 fixed-seed distractors) or implement KV-cache prefix reuse.
- **Prior correction matters**: raw likelihood ranking is dominated by the language prior; always report corrected (and raw alongside).
- **Do not remove the RMS rescaling** of projected visual tokens — without it the LLM ignores them.
- The 432 MB training-output zips and the dataset are NOT in the repo; get the dataset from the Kaggle link in `README.md`.

## 5. Method & reporting requirements

- Fixed seeds; log every run as (config JSON → metrics row) in one experiments table.
- Per experiment: config delta vs baseline, justification, epochs, final train/dev loss, Stage A probe (if visual side changed), constrained top-1/top-5 + chance, free-gen EM, wall-clock, GPU.
- With 10–62 eval clips, report raw counts ("6/10") alongside percentages; note the wide confidence intervals.
- If two consecutive justified changes fail to improve both dev_loss and constrained top-1, stop that lever and write down why.

## 6. Deliverables

1. Experiments table + best config per MIN_FREQ ∈ {6, 4, 2}.
2. A justification note for every hyperparameter of each best config.
3. `results_minfreq{K}.json` files written by the evaluation notebook + best checkpoints (link or artifact — do not commit weights to git).
4. ≤1-page analysis: what helped, what didn't, did any change move the Stage A probe ceiling, and your evidence-based conclusion on the bottleneck (data vs architecture).
5. Code changes as a **pull request** with `# [ONA]` comments marking your modifications.

## 7. Execution environment

This environment may have **no GPU**. Check first. If no GPU is available: do all code work, config preparation and justifications here, and either (a) use the Kaggle API (`kaggle kernels push`) with credentials provided as environment secrets — never hard-code credentials — to launch runs on Kaggle T4s, or (b) prepare ready-to-run notebooks and ask the maintainer to execute them on Kaggle and report results back.
