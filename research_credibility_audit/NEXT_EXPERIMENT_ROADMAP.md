# Next-experiment roadmap (resource-aware)

Date: 2026-12-12.

**Constraints:** Kaggle T4, about 30 GPU-h/week (secondary source; check the account's actual quota). All GPU costs below are **estimates** scaled from v2.1 timings, which measured 4–11 min per run at ≤ 50 epochs. No results are predicted.

## Stage 0: methodology and data integrity (no GPU)

| Experiment | Research question | Model | Dataset | Training setup | Evaluation | Priority | Expected GPU cost | Reason |
|---|---|---|---|---|---|---|---|---|
| S0.1 Split v2 | Can BUSI be split without same-scan leakage? | — | BUSI | dHash ≤ 6 or correlation ≥ 0.98, plus two-rater visual merges; class-mixed groups resolved by a written rule | split report: fold balance, zero cross-fold pairs | **P0** | 0 | 11.4% of test images leak under v1 |
| S0.2 Deterministic pipeline | Can one fold be re-run bit-identically? | all arms | — | seeded augmentation per worker; deterministic CE and bilinear; `use_deterministic_algorithms` | unit tests on CPU | **P0** | 0 | the unseeded augmentation defect |
| S0.3 Evaluation validation | Do metrics match hand-computed cases? | — | synthetic | — | existing 21 tests plus FP-threshold and IoU ≥ 0.5 tests | P0 | 0 | — |
| S0.4 Licences and second dataset | Which external set is usable and untouched? | — | BUS-UCLM / BrEaST | — | licence text, patient structure, manifest hash | **P0** | 0 | the primary endpoint needs an untouched set |
| S0.5 Contamination check | Did any foundation model train on BUSI or BUS-BRA? | MedSAM, SAM 2.1, SAM 3 | — | read the training-data lists | written table | P0 | 0 | SAMUS used BUSI |
| S0.6 Pre-registration | Fix the contrasts, endpoints and analysis before outputs exist | — | — | analysis script tested on v2.1 outputs | tag `protocol-v3.0-prereg` | **P0** | 0 | prevents post-hoc choices |

## Stage 1: reproducibility gate and decoder-matched factorial

| Experiment | Research question | Model | Dataset | Training setup | Evaluation | Priority | Expected GPU cost | Reason |
|---|---|---|---|---|---|---|---|---|
| S1.0 Two-run test | Is training bit-reproducible on a T4? | Swin, A | BUSI fold 0 | identical seed twice, no test evaluation | identical weights and history | **P0** | ~0.5 h | gate for everything after it |
| S1.1 Factorial, Swin row | Does the single-scale vs skip decoder change BUS-BRA generalization for Swin? | Swin (single-scale), B (skip) | BUSI → BUS-BRA (+ 2nd external) | v3 recipe, 5 folds × 3 seeds | per-image Dice (mixed model), FP, detection | **P1** | ~4–6 h | the decoder confound |
| S1.2 Factorial, CNN row | Same question for a CNN encoder | ConvNeXt-T A′ / B′ (recommended primary) or ResNet-50 A / ResNet-50 U-Net | same | same | same | **P1** | ~4–7 h | the encoder vs decoder decomposition |

**Is this enough to isolate the encoder and decoder effects? (INT)** With ConvNeXt-T, mostly yes:
- the decoder is identical across encoders;
- the pretraining recipe is similar;
- parameters are about 29–32 M.

With ResNet-50 alone, "encoder" still bundles the architecture with the pretraining recipe and stage widths.

## Stage 2: robustness and statistical validation

| Experiment | Research question | Model | Dataset | Training setup | Evaluation | Priority | Expected GPU cost | Reason |
|---|---|---|---|---|---|---|---|---|
| S2.1 Analysis | Effect sizes with dependence-aware uncertainty | Stage 1 arms | — | — | mixed model + corrected t + patient-cluster bootstrap; variance components (fold, seed) | P1 | 0 | v2.1 statistics were naive |
| S2.2 Failure analysis | Where do models fail (empty predictions, small lesions, devices)? | Stage 1 arms | BUS-BRA (device, BI-RADS, size subgroups) | — | descriptive only | P2 | 0 | FN/FP trade-off finding |
| S2.3 Pretraining factor | How much does ImageNet initialization contribute? | Swin and the CNN arm from scratch | BUSI → externals | 5 × 3 | as S1 | P2 | ~6–10 h | the pretraining confound |
| S2.4 Profiling | Compute cost per arm | all | — | — | parameters, FLOPs, latency, peak memory at batch 1 and 16 | P2 | ~0.3 h | never measured |

## Stage 3: medical foundation models (supervisor Requirement B)

| Experiment | Research question | Model | Dataset | Training setup | Evaluation | Priority | Expected GPU cost | Reason |
|---|---|---|---|---|---|---|---|---|
| S3.1 MedSAM, box | How well does a medical SAM segment BUS lesions given a lesion box? | MedSAM ViT-B | BUSI test folds; BUS-BRA (uses its `BBOX` field or a GT-derived box); 2nd external | none (zero-shot) | per-image Dice; **reported as oracle-prompt** | **P1** | < 1 h | cheapest way to meet the commitment |
| S3.2 SAM 2.1, box and automatic | Does the newer generic SAM match MedSAM? | SAM 2.1 small | same | none | Dice; for AMG, pick the mask with the best IoU or a top-score rule; declare the rule in advance | P1 | ~1 h | supervisor named SAM 2 |
| S3.3 SAM 3 / 3.1, text and box | Do concept prompts work on breast ultrasound? | SAM 3.1 (gated access) | same | none | Dice for text-only, box-only and both | P1 | ~1–2 h | supervisor's "SAM version 3" (confirm first) |
| S3.4 Automatic cascade | Can a foundation model run without manual prompts? | best of S3.1–3.3, with boxes from the best Stage 1 model | same | none | fully automatic Dice, directly comparable with Stage 1 | P2 | ~1 h | fair comparison |
| S3.5 Adapter fine-tuning | Does light fine-tuning on BUSI help external transfer? | MedSAM or SAM 2.1 + LoRA or adapter | BUSI folds → externals | 5 folds × 1 seed (a budget choice) | same as Stage 1 | P3 | ~4–8 h | optional |

## Stage 4: CNN and hybrid architectures (only where a question needs them)

| Experiment | Research question | Model | Dataset | Training setup | Evaluation | Priority | Expected GPU cost | Reason |
|---|---|---|---|---|---|---|---|---|
| S4.1 Absolute-accuracy anchor | Is our recipe competitive with the published level? | DeepLabV3+ with a pretrained encoder (or nnU-Net 2D) | BUSI → BUS-BRA | v3 protocol, 5 × 1 at first | as Stage 1 | **P1** | ~3–6 h | 0.692 vs a published 0.809 |
| S4.2 Capacity-matched dense Swin | Is the MoE null result just a capacity effect? | dense Swin with widened FFN (≈81 M) | BUSI → BUS-BRA | 5 × 1 | as v2.1 | P3 (if the supervisor keeps MoE) | ~1 h | closes the MoE question |

## Stage 5: second external dataset

| Candidate | Verified characteristics | Fit | Issue |
|---|---|---|---|
| BUS-UCLM ([Mendeley](https://data.mendeley.com/datasets/7fvgj4jsp7), doi 10.17632/7fvgj4jsp7.3) | 683 images, 38 patients, 419 normal (VF, earlier session) | normal images allow external FP measurement | only 38 patients, so wide CIs; licence not reviewed |
| BrEaST (*Sci. Data* 2024, doi 10.1038/s41597-024-02984-z; TCIA, CC BY 4.0) | 256 images and patients (VF, earlier session) | one image per patient; already used in recent cross-dataset papers | no normal images |

**Recommendation (INT):** BUS-UCLM as primary if its licence permits; BrEaST as secondary. Downloading needs your permission.

## Stage 6: literature comparison

Write the comparison table with "direct" vs "contextual" labels (see `LITERATURE_AND_2026_BENCHMARK_REVIEW.md`). Include the S3 and S4.1 reproductions as the only direct comparisons.

## Stage 7: final analysis

Run the pre-registered script once. Report the main encoder and decoder effects and their interaction, with CIs, and state "inconclusive" where the CI includes both directions. Everything else is labelled exploratory.

## Budget summary (estimates)

| Block | GPU-h |
|---|---|
| S1.0 + S1.1 + S1.2 (ConvNeXt-T as primary CNN) | 9–14 |
| S3.1–S3.4 | 3–5 |
| S4.1 | 3–6 |
| S2.3 (pretraining) | 6–10 |
| S2.4, S4.2, S3.5 (optional) | 5–9 |
| **Essential path (S1, S3.1–3.4, S4.1)** | **≈ 15–25** (about 1 Kaggle week) |
