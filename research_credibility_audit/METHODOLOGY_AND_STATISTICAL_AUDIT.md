# Methodology and statistical audit

Date: 2026-12-12. Scope: protocol v2.1 (primary benchmark) and the historical phases it replaced. No training, GPU use, downloads, or changes to splits, configs or results.

**Labels**
- **VF:** verified fact, re-derived in this audit from raw artifacts.
- **RNV:** reported, not independently verified.
- **INT:** interpretation.
- **HYP:** hypothesis.
- **PLAN:** planned work.
- **ME:** missing evidence.

**Evidence.** The scripts and their outputs are in `evidence/`:
- `scripts/verify_v21.py` recomputes every v2.1 metric from the 50 per-image CSVs.
- `scripts/dup_cross.py` screens BUS-BRA for internal duplicates and for overlap with BUSI.

---

## 1. Integrity of the v2.1 artifacts

| Check | Result | Label |
|---|---|---|
| Runs present | 25 (5 models × folds 0–4 × seed 42) | VF |
| Code commit recorded by every run | `a79ef0ed…`, `dirty: false` in all 25 | VF |
| Split used | `split_sha256 2d434d7b…fd05a1`, the same in all 25. It equals the SHA-256 of the committed `splits/busi_5fold_v1.json` | VF |
| `metrics.json` / `all_runs.csv` vs per-image CSVs | max absolute difference 2.2e-16 | VF |
| BUSI test coverage | for each model, the 5 test folds cover 780 unique images exactly once | VF |
| BUS-BRA coverage | 1,875 unique rows in each of the 25 runs | VF |
| Checkpoint selection | `best_epoch` equals the argmax of `val_img_dice_lesion` in `history.csv` in all 25 | VF |
| Hardware | Tesla T4 in all 25; 192.0 GPU-minutes in total | VF |
| BUS-BRA used for training, selection or tuning | Not in v2.1 code: selection uses the inner BUSI validation fold; BUS-BRA is only evaluated | VF (code + metadata) |
| BUS-BRA used for research design | **Yes, informally.** BUS-BRA results from Phases 7–12 and v2.0 were viewed before later design choices, such as moving to CNNs after Phase 10 and amending the v2.1 selection rule | VF (git and document order) |

**INT:** The v2.1 numbers are computed correctly from the model outputs. The problems are in the design, not the arithmetic.

## 2. Re-derived v2.1 results (mean ± SD over 5 folds, %)

| Metric | Swin | Swin-MoE | U-Net | Attention U-Net | ResNet-50 U-Net |
|---|---|---|---|---|---|
| BUSI Dice, all images | 70.7 ± 3.9 | 68.7 ± 5.4 | 67.1 ± 4.0 | 68.5 ± 3.3 | 73.4 ± 4.0 |
| BUSI Dice, lesion images | 72.3 ± 2.6 | 71.2 ± 4.0 | 70.1 ± 3.4 | 70.6 ± 2.1 | 74.0 ± 3.3 |
| BUSI pooled foreground Dice | 76.6 ± 3.0 | 75.1 ± 4.3 | 71.0 ± 5.9 | 72.6 ± 3.4 | 74.7 ± 4.4 |
| BUSI normal-image FP, any pixel | 37.1 ± 10.0 | 42.9 ± 13.5 | 46.7 ± 16.5 | 41.6 ± 13.8 | 30.1 ± 15.1 |
| BUSI normal-image FP, > 1% of image | 28.2 ± 7.6 | 30.1 ± 14.7 | 27.0 ± 6.7 | 27.4 ± 13.1 | 23.1 ± 12.1 |
| BUSI detection, IoU ≥ 0.5 | 74.3 ± 5.0 | 71.4 ± 5.2 | 70.0 ± 4.8 | 71.3 ± 1.2 | 76.2 ± 3.7 |
| **BUS-BRA Dice** | **69.2 ± 1.8** | **68.8 ± 3.7** | 60.3 ± 5.4 | 57.7 ± 5.3 | 57.6 ± 6.0 |
| BUS-BRA IoU | 57.3 ± 1.5 | 56.5 ± 3.7 | 50.4 ± 4.4 | 48.8 ± 4.3 | 49.2 ± 5.3 |
| BUS-BRA recall | 81.3 ± 4.0 | 82.0 ± 3.3 | 66.6 ± 9.0 | 61.2 ± 7.8 | 63.0 ± 8.5 |
| BUS-BRA precision (NaN-skipping, as reported) | 67.9 ± 2.7 | 65.9 ± 3.7 | 74.0 ± 5.6 | 78.5 ± 3.4 | 78.1 ± 3.5 |
| ↳ images excluded from precision (empty prediction) | 3.5 | 1.8 | 11.2 | 16.3 | 22.2 |
| BUS-BRA precision, pooled over lesion images | 72.4 ± 3.1 | 68.9 ± 4.9 | 74.9 ± 5.9 | 78.3 ± 3.5 | 79.3 ± 3.9 |
| BUS-BRA detection, TP > 0 | 94.8 ± 2.4 | 96.3 ± 1.4 | 86.1 ± 6.1 | 81.5 ± 6.4 | 76.4 ± 7.0 |
| BUS-BRA detection, IoU ≥ 0.5 | 70.0 ± 2.1 | 67.7 ± 6.1 | 59.3 ± 6.4 | 57.6 ± 5.7 | 58.7 ± 6.4 |
| BUS-BRA images with Dice < 0.1 | 6.8 | 5.6 | 17.6 | 22.5 | 25.7 |
| BUS-BRA **patient-level** Dice (1,064 cases) | 69.7 ± 1.7 | 69.2 ± 3.6 | 60.5 ± 4.9 | 58.3 ± 4.7 | 58.0 ± 5.9 |
| Parameters | 29,290,108 | 81,148,732 | 31,037,698 | 31,389,230 | 32,520,994 |
| Mean epochs run / best epoch | 42.8 / 33.6 | 34.6 / 24.6 | 43.2 / 35.2 | 43.8 / 35.4 | 28.6 / 18.6 (min 5) |
| Mean wall time per run (s), including evaluation | 364 | 448 | 582 | 659 | 253 |

**VF:** every value in the v2.1 report's main table reproduces.

**VF, new in this audit:**
- **The detection gap shrinks at IoU ≥ 0.5.** Under TP > 0, the Swin vs CNN detection gap is 8.7–18.4 pp. Under IoU ≥ 0.5, it is 10.7–12.4 pp.
- **Image-level and patient-level BUS-BRA Dice agree to within 0.7 pp.** The ranking is unchanged.
- **The normal-image FP ranking depends on the threshold.** Under "any pixel", U-Net is worst (46.7%). Under "> 1% of the image", all CNNs score 23–27% and both Swin models 28–30%.

**Not recorded:**
- Inference latency, FLOPs and peak GPU memory were not recorded in v2.1 (`protocol_v2/*.py` has no memory or latency instrumentation). **ME.**
- Wall time includes evaluation and is not an inference benchmark.

## 3. Statistical validity

### 3.1 Paired tests across folds

Folds share about 75% of their training images, so the five fold estimates are correlated. A plain paired t-test over folds understates the variance (Nadeau and Bengio's corrected resampled t-test addresses this; the citation is to be checked before use).

The BUS-BRA test set is the same 1,875 images in every fold, so the folds share their test data too.

**Recomputed in this audit for BUS-BRA lesion Dice:**
- Naive Holm-adjusted p-values: two contrasts reach 0.039, Swin-MoE vs U-Net and Swin-MoE vs Attention U-Net. **VF**
- Nadeau–Bengio, with n_test/n_train = 156/624: smallest uncorrected p = 0.016. **Smallest Holm-adjusted p = 0.160. No contrast survives.** **VF**
- An exact sign-flip test with n = 5 folds cannot go below p = 0.0625. Five out of five wins is the best possible result. **VF**
- The 90% CIs for Swin minus each CNN are +2.8 to +20.4 pp (Attention U-Net), +2.9 to +20.4 pp (ResNet-50 U-Net) and −0.5 to +18.3 pp (U-Net). **VF**

**INT:**
- **The Swin advantage on BUS-BRA is consistent but not confirmed.** It holds in 5 of 5 folds and is about 9–12 pp, but it is not statistically confirmed. The v2.1 report's bold "Holm" marks are not valid as confirmatory statements.
- **No correction is exact here.** Nadeau–Bengio was derived for test sets resampled from one pool. With a fixed external test set it is a conservative heuristic. The honest summary is to report naive and corrected values together and claim neither as definitive.

### 3.2 Equivalence (Swin vs Swin-MoE)

| Quantity | Value | Label |
|---|---|---|
| Per-fold BUS-BRA differences, Swin − Swin-MoE (pp) | +7.58, −0.84, −0.95, −0.90, −2.52 | VF |
| Mean / median | +0.47 / −0.90 (opposite signs) | VF |
| TOST at ±3 pp, naive SE | p = 0.117 (fails) | VF |
| TOST at ±3 pp, Nadeau–Bengio SE | p = 0.202 (fails) | VF |
| 90% Nadeau–Bengio CI | −5.3 to +6.2 pp | VF |

**INT:** equivalence is **not** established. The data are only "no detected difference".

### 3.3 Power

From the v2.1 fold-to-fold SD of the paired differences (5 folds, α = 0.05 two-sided, 80% power):

| Contrast | SD of the difference (pp) | MDE, naive | MDE, Nadeau–Bengio |
|---|---|---|---|
| Swin vs ResNet-50 U-Net | 6.09 | 10.1 | 15.2 |
| Swin vs U-Net | 6.58 | 10.9 | 16.4 |
| Swin vs Swin-MoE | 4.04 | 6.7 | 10.1 |

**VF:** these are computed by `verify_v21.py`. The v3 plan quotes "≈ 16 pp", computed with n_train = 546 rather than 624, so its figures are slightly different but consistent.

**Why small differences stay inconclusive even with more seeds (INT):**
- The Nadeau–Bengio variance factor is (1/J + n_test/n_train), where J is the number of runs. The n_test/n_train = 0.25 term does not shrink with more seeds or folds.
- With J = 15 runs (5 folds × 3 seeds), the factor falls only from 0.45 to 0.32. That assumes every seed counts as an independent replicate, which is optimistic.
- The best-case MDE is therefore still about 10–13 pp for Swin-vs-CNN-sized variances.
- **A 3 pp smallest effect of interest cannot be resolved by any design that fits on Kaggle.** Equivalence at ±3 pp is therefore unattainable.

### 3.4 Multiplicity

- The v2.1 report applies Holm within each endpoint, over 10 pairs. Nothing was pre-registered as primary, and three or more endpoints were tested.
- Holm over all 30 BUS-BRA and BUSI tests gives a smallest naive value of 0.079 (prior audit). **RNV in this pass:** the family was not re-run here.
- **INT:** a single pre-registered primary contrast is needed, or a small pre-declared family.

### 3.5 Metric definitions

| Issue | Finding | Label |
|---|---|---|
| Missed lesions in Dice | An empty prediction on a lesion image scores Dice 0. This is consistent across models | VF |
| Missed lesions in precision | Precision is undefined (NaN) and skipped. 1.8–22.2% of BUS-BRA images are excluded, which inflates CNN precision. Pooled precision narrows the gap: Swin 72.4 vs ResNet-50 U-Net 79.3 | VF |
| Normal images in "all-image" Dice | Empty prediction = 1, any FP = 0. All-image Dice therefore mixes a detection task with segmentation | VF |
| "Detection" | The report means TP > 0 only. Both definitions are now in §2 | VF |
| Image vs patient level | BUSI has no patient IDs. BUS-BRA has 1,064 cases (253 with one image, 811 with two); patient-level and image-level results agree (§2). The repo's earlier "1,063 patients" is wrong | VF |
| Normal-image FP robustness | About 26.6 normal images per fold (24–29), so the per-fold binomial SE is about 9–10 pp. The ranking is threshold-dependent (§2). Two "normal" images are copies of annotated benign images | VF |

## 4. Data leakage and duplicates

### 4.1 BUSI

| Item | Value | Label |
|---|---|---|
| Images / masks | 780 images (437 benign, 210 malignant, 133 normal), 798 masks | VF (v2.1 report; split checked against local copy) |
| Patient IDs | not provided in the BUSI release | VF (no metadata file in the local copy) |
| v1 grouping (dHash ≤ 2) | 104 groups, 229 images | RNV here; VF in the earlier audit |
| Stricter rule (dHash ≤ 6 or thumbnail correlation ≥ 0.98) | 143 groups, 322 images, 8 class-mixed groups | VF (evidence: `protocol_v3_plan/evidence/split/`) |
| Test images with a near-copy in their own fold's training/validation data, under the stricter rule | 89 of 780 (11.4%) | VF in the earlier audit (`results/protocol_v2_1/audit_scripts/leak.py`); not re-run in this pass |
| Same-lesion series still missed by the stricter rule | 51 review-band pairs, e.g. malignant (3)–(9) | VF (earlier session) |
| Mask disagreement inside groups | 23 of 156 doubly-annotated pairs have IoU < 0.5 | VF (earlier session) |
| Effect of leakage on v2.1 | Leaked lesion images scored *lower*. The clean subset changes means by +0.3 to +0.7 pp; the ranking is unchanged | VF (earlier audit) |

**INT:** the v2.1 BUSI split is **not leakage-free**. Leakage does not appear to drive the ranking, but in-domain numbers cannot be called clean.

### 4.2 BUS-BRA and cross-dataset overlap (new in this audit)

Method: dHash 8×8 and 32×32 thumbnail correlation, the same rule as above, on all 1,875 BUS-BRA images and 780 BUSI images. Image content only.

| Check | Result | Label |
|---|---|---|
| BUS-BRA near-duplicate pairs across different cases | 1 pair (bus_0110-l / bus_0536-r): dHash 6 but correlation 0.57, so likely a hash collision, not a copy. Visual check not done | VF (screen), ME (visual) |
| BUS-BRA near-duplicates within a case | 0 under the rule. The two images of a case are different views, not copies | VF |
| BUSI ↔ BUS-BRA pairs | 0. Smallest Hamming distance 8, largest correlation 0.923; no pair has correlation ≥ 0.95 | VF |
| BUS-BRA devices | GE Logiq 7 (902), GE Logiq 5 (809), Toshiba Aplio 300 (139), U-Systems (25) | VF (`bus_data.csv`) |
| BUS-BRA pathology | 1,268 benign, 607 malignant, **no normal images** | VF |

**Limits of this screen:**
- It catches near-identical frames but not re-cropped or re-scaled copies.
- BUS-BRA images are cropped differently from BUSI.
- **INT:** cross-dataset overlap is unlikely but not ruled out.

## 5. Reproducibility

| Item | Finding | Label |
|---|---|---|
| Augmentation RNG | albumentations 2.0.8 `Compose` is unseeded. Global seeds do not control it; workers share one stream; the stream repeats each epoch | VF (earlier session, CPU check) |
| CUDA determinism | Only cuDNN flags are set. `use_deterministic_algorithms` is never called | VF (code) |
| Strict deterministic mode | PyTorch documents that bilinear-interpolation backward and NLLLoss raise errors under it on CUDA | RNV (PyTorch documentation, not yet run on a T4) |
| Seeds | one per fold (42) | VF |
| Provenance | commit, split hash, environment and wall time recorded per run | VF |

**INT:** v2.1 runs cannot be reproduced bit-for-bit. Same-epoch v2.0/v2.1 pairs differ by up to about 8 pp, so a single run per fold mixes architecture effects with training noise.

## 6. Confounds and model fairness

| Confound | Evidence | Consequence | Label |
|---|---|---|---|
| Decoder | Swin and Swin-MoE: one 7×7 stage-4 map, a conv head, then ×32 bilinear upsampling. All CNNs: multi-scale skip U-Nets | "Swin > CNN" is "Swin with single-scale head > CNN U-Nets" | VF (code) |
| Pretraining | Swin, Swin-MoE and ResNet-50 U-Net use ImageNet weights; U-Net and Attention U-Net are trained from scratch. The two pretraining recipes also differ (HF Swin-T vs torchvision IMAGENET1K_V1) | Encoder family is confounded with pretraining source and quality | VF (configs) |
| Capacity | Swin-MoE has 2.77× Swin's parameters. No parameter-matched dense control | An MoE null result cannot be separated from a capacity null result | VF |
| Early stopping | ResNet-50 U-Net's mean best epoch is 18.6 (minimum 5); for the others it is 25–35 | Pretrained CNN selection may pick early, BUSI-overfit checkpoints; the effect on BUS-BRA is unknown | VF, INT |
| Input resolution | All models run at 224 px, scored at native resolution | Fair across models; may cap absolute accuracy (see the literature review) | VF, HYP |
| Normal images in training | Included, about 17% of BUSI | Shared across models. Published BUSI→BUS-BRA baselines often exclude normal images | VF, INT |
| Hyperparameters | One recipe (from Phase 9B, tuned on Swin) for all models | May favour Swin | INT |

## 7. Historical phases (summary)

| Phase | Main defect | Status |
|---|---|---|
| 1–3, Aug SegMoTE | Single run; the SegMoTE report has two incompatible result sets | Not citable |
| 6 | Trained **and** tested on BUS-BRA with an image-level split | Never call it zero-shot |
| 7 | Single seed; checkpoint provenance only reported | Preliminary |
| 8 | Compared macro and foreground precision/recall; evaluated at 352 px a model trained at 224 px | Invalid as a finding |
| 9 | Auxiliary loss never backpropagated; n = 3 | Superseded |
| 9B–12 | Splits differ across phases for the same seed; phantom third class drives model selection; masks matched by first-file glob; pooled 224-px metrics | Historical; superseded by v2.1 |
| Nov 26–27 closure documents | Wrong "identical partitions" claim; wrong in-domain table; post-hoc multiplicity family; "SAM 3 does not exist" (SAM 3 exists, arXiv 2511.16719) | Partly invalid |

Sources for these rows: `MASTER_RESEARCH_PROJECT_OVERVIEW.md` §3, §9 and `protocol_v2/README.md`. They were checked for consistency with git history. Raw re-verification of each historical number was not repeated in this pass (RNV).
