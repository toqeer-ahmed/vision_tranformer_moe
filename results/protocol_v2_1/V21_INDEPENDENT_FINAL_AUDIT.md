# Independent audit of the Protocol v2.1 results report

| | |
|---|---|
| Audited document | `results/protocol_v2_1/PROTOCOL_V2_1_RESULTS.md`, commit `f73bbbf` |
| Raw data | `protocol_v2_1_runs_results.zip` (25 runs) and `protocol_v2_results.zip` (v2.0, 25 runs), plus local copies of BUSI (`datasets/extracted_busi`) and BUS-BRA (`datasets/extracted_busbra`) |
| Date | 2026-12-12 |
| Ground rules | No training, no protocol change. No BUS-BRA result was used to tune anything. |

Every number below was recomputed from scratch, without reusing the code that produced the audited report:
- Per-image Dice, IoU, precision and recall were rebuilt from the raw `tp/fp/fn/tn` columns rather than read from the CSVs' derived columns.
- The ground truth was rebuilt from the local mask files.
- The paired tests and Holm correction were reimplemented. Holm was also checked by hand.

The scripts are in `results/protocol_v2_1/audit_scripts/`.

The audited report was written by the same assistant that performed this audit. Every claim in it was treated as unverified.

**Severity scale**

| Severity | Meaning |
|---|---|
| Critical | Invalidates a headline result |
| Major | Changes how a headline result may be stated; must be fixed or disclosed before publication |
| Moderate | Misleading statistic or wording in a secondary claim |
| Minor | Imprecision with no effect on conclusions |

---

## 0. Summary

**No Critical discrepancies.** Every number in the report is arithmetically correct and traceable to the raw per-image data: all 45 table cells, all 30 paired tests, the gaps, the correlations and the false-positive rates. The ground truth matches the local mask files pixel-count for pixel-count.

**Four Major problems.** None is an arithmetic error. Each is an over-interpretation, or a protocol defect the report does not disclose:

1. **The split still leaks near-duplicates (§8).** The duplicate grouping (dHash ≤ 2) misses many same-scan copies. 89 BUSI test images (11.4%) have a visually confirmed copy in the same fold's train or validation set. The measured effect on the reported in-domain means is small, and BUS-BRA is unaffected. The report's statement that the split "groups near-duplicates" is nevertheless materially incomplete.
2. **Training is not deterministic (§9).** The v2.0 and v2.1 runs of the same fold differ from epoch 1. Runs that selected the same epoch differ by up to 8.2 pp on BUS-BRA. The report's claim that the v2.0→v2.1 change "came from the selection rule", and that "the selection rule alone" moved one run by 37.2 pp, is not supported as stated.
3. **The significance claims do not survive appropriate corrections (§2–3).** These are the two "Holm-significant" BUS-BRA results and two BUSI results. Nothing is significant after any of the following:
   - correcting for overlapping training folds (Nadeau–Bengio);
   - correcting across all 30 tests;
   - using an exact non-parametric test, whose smallest possible p-value with n = 5 is 0.0625.
4. **"Swin-MoE is not better than dense Swin" is too strong (§10).** Swin-MoE beats dense Swin in 4 of 5 folds on BUS-BRA. Swin's +0.47 pp mean comes from one fold (+7.6 pp). Equivalence is not established at any margin tighter than about ±5 pp.

**A new confound not mentioned in the report (§10).** The Swin models decode from the last encoder stage alone: a 7×7 feature map, upsampled 32× with no skip connections. All three CNNs are U-Nets with full-resolution skip connections. "Transformer vs CNN" is therefore confounded with "coarse single-scale head vs multi-scale skip decoder", as well as with pretraining.

**Git (§11).** The split file and the results report are committed and pushed, and are byte-identical on GitHub.

---

## 1. Metrics against the raw per-image CSVs

| Check | Result |
|---|---|
| Per-row identities in both sweeps, 50 runs, about 101,500 rows. Dice = 2TP/(2TP+FP+FN) with 1 for an empty GT and empty prediction; IoU; precision; recall; `gt_area` = TP+FN; `pred_area` = TP+FP; `detected` = [TP > 0]; `false_positive_image` = [pred > 0 on an empty GT] | Largest error 1.1e-16; 0 integer mismatches |
| BUSI GT area against local masks (all masks OR-merged at > 127): 780 images, 798 masks, 17 multi-mask images | 0 of 3,900 test rows differ |
| BUSI pixel count (TP+FP+FN+TN) against the native H×W of the local image | 0 mismatches. Metrics really are at native resolution |
| BUS-BRA GT area and size against the 1,875 local masks | 0 mismatches. GT identical across all 25 runs |
| `metrics.json` against the independent recomputation | Largest difference 2.2e-16 |
| Report §3 table: 45 cells (mean and SD) | 45 of 45 match after rounding |

**Discrepancy D6 (Moderate): per-image precision is computed on different image subsets per model.**
- `img_precision_lesion` averages only over images with a non-empty prediction (`metrics.py`, NaN-mean). The excluded share of BUS-BRA images is: Swin 3.5%, Swin-MoE 1.8%, U-Net 11.2%, Attention U-Net 16.3%, ResNet-50 U-Net 22.2%.
- The report's precision column therefore compares models on different image subsets, which favours the models that miss more often.
- The qualitative claim (CNNs have higher precision) survives two checks:

  | Model | Pooled precision | Per-image precision on the common subset (≈1,290 images all 5 models predict on) |
  |---|---|---|
  | Swin | 72.4 | 70.7 |
  | Swin-MoE | 68.9 | 69.9 |
  | U-Net | 74.9 | 75.8 |
  | Attention U-Net | 78.3 | 79.6 |
  | ResNet-50 U-Net | 79.3 | 78.9 |

- HD95 has the same conditioning: missed images are excluded via `hd95_n`.
- *Fix:* footnote the column, and report pooled precision or precision on the common subset.

**Discrepancy D10 (Minor):** the "median predicted/true area ratio" is the mean of the five per-fold medians. The pooled medians over 9,375 rows are 1.24 / 1.27 / 1.03 / 0.92 / 0.99, against the reported 1.25 / 1.27 / 1.01 / 0.90 / 0.96. Immaterial.

## 2. Five-fold paired comparisons and Holm correction

All 30 paired t-tests (3 endpoints × 10 pairs) were recomputed in two ways, by hand and with `scipy.stats.ttest_rel`, which agree to 1e-12. Holm was reimplemented and checked by hand. For BUS-BRA: 10×0.0039 = 0.039 and 9×0.0042 = 0.038, giving 0.039 for both; 8×0.0129 = 0.103.

**Every Δ, CI, p, Holm value and win count in report §4 is reproduced exactly.**

The issue is not the arithmetic but whether the test is appropriate. **D3 (Major):**

| BUS-BRA lesion Dice | Δ (pp) | Naive p | Holm within endpoint | Holm across 30 tests | Nadeau–Bengio p | Nadeau–Bengio Holm | Exact sign-flip p |
|---|---|---|---|---|---|---|---|
| Swin-MoE − U-Net | +8.43 | 0.0042 | **0.039** | 0.114 | 0.020 | 0.181 | 0.0625 |
| Swin-MoE − Attention U-Net | +11.01 | 0.0039 | **0.039** | 0.108 | 0.018 | 0.181 | 0.0625 |
| Swin − Attention U-Net | +11.49 | 0.0136 | 0.103 | — | 0.054 | 0.412 | 0.0625 |
| Swin − ResNet-50 U-Net | +11.65 | 0.0129 | 0.103 | — | 0.051 | 0.412 | 0.0625 |
| Swin − U-Net | +8.91 | 0.0388 | 0.198 | — | 0.124 | 0.656 | 0.0625 |

| BUSI Dice (all images) | Δ (pp) | Naive p | Holm within endpoint | Holm across 30 tests | Nadeau–Bengio p | Nadeau–Bengio Holm |
|---|---|---|---|---|---|---|
| Swin-MoE − ResNet-50 U-Net | −4.67 | 0.0029 | **0.026** | 0.083 | 0.014 | 0.128 |
| Attention U-Net − ResNet-50 U-Net | −4.92 | 0.0026 | **0.026** | 0.079 | 0.013 | 0.128 |

Why these corrections apply:
- **Overlapping training sets.** Any two folds share about 75% of their training images, and on BUS-BRA all five models are scored on the *same* 1,875 images. The five fold differences are therefore not independent, and the naive paired t-test understates their variance. The Nadeau–Bengio corrected resampled t-test inflates the variance by (1/k + n_test/n_train) / (1/k), here (0.2 + 0.285) / 0.2 = 2.4.
- **No primary endpoint was pre-registered.** Holm was applied per endpoint, but three endpoints were tested.
- **Five folds cap non-parametric tests.** With n = 5, an exact sign-flip or Wilcoxon test cannot go below p = 0.0625. A 5/5 fold win is "consistent", not "significant".

The **direction** of the transformer > CNN result on BUS-BRA is very consistent: 6 of 6 transformer–CNN pairs, 5 of 5 folds each. Its **statistical significance** at n = 5, with one seed per fold, is not established.

## 3. Confidence intervals and p-values

- The t critical value (df = 4) is 2.7764. All 30 CIs equal Δ ± 2.7764·SD/√5, and all p-values equal 2·t.sf(|t|, 4). **Correct.**
- **What the CIs describe:** variation across *these five splits* for *one training run each*. They omit training noise (§9) and the dependence between folds. Nadeau–Bengio CIs are about 1.56× wider. For example, Swin − Attention U-Net on BUS-BRA becomes −0.3 to +23.3 pp instead of +3.9 to +19.1.
- **The BUS-BRA Swin − Swin-MoE CI hinges on one fold.** The per-fold differences are +7.58, −0.84, −0.95, −0.90 and −2.52 pp. The mean (+0.47) and the median (−0.90) have opposite signs, so a t-based CI on this sample rests on one point.

## 4. BUSI-to-BUS-BRA generalization gaps

Gap = BUSI test lesion Dice − BUS-BRA lesion Dice, per fold, in pp.

| Model | Reported | Recomputed mean | 95% CI | Per-fold gaps | p (gap = 0) |
|---|---|---|---|---|---|
| Swin | ≈ 3 | 3.08 | −0.11 to +6.27 | 0.3, 3.6, 1.8, 2.5, 7.1 | 0.055 |
| Swin-MoE | — | 2.41 | −1.07 to +5.89 | 5.8, −0.8, 1.0, 1.1, 4.9 | 0.127 |
| U-Net | — | 9.76 | +3.99 to +15.54 | 16.7, 5.5, 11.3, 5.5, 9.8 | 0.009 |
| Attention U-Net | — | 12.85 | +7.93 to +17.77 | 17.5, 10.8, 12.8, 7.4, 15.7 | 0.002 |
| ResNet-50 U-Net | ≈ 16 | 16.42 | +10.19 to +22.65 | 13.7, 13.9, 24.9, 12.6, 17.0 | 0.002 |

- **The reported gaps are correct.**
- **Gap differences:**

  | Comparison | Δ (pp) | Folds | Naive p | Nadeau–Bengio p |
  |---|---|---|---|---|
  | ResNet-50 U-Net − Swin | +13.3 | 5/5 | 0.006 | 0.027 |
  | ResNet-50 U-Net − Swin-MoE | +14.0 | 5/5 | — | 0.029 |
  | Attention U-Net − Swin | +9.8 | — | — | 0.040 |
  | U-Net − Swin | +6.7 | — | — | 0.197 |

  The ResNet-50 U-Net vs transformer gap difference is the most robust between-model contrast in the study. It is still uncorrected for multiplicity.
- **Wording, Moderate.** A model's "drop" mixes model robustness with dataset difficulty. Only *differences* between gaps are interpretable. The Swin and Swin-MoE gaps are not distinguishable from zero.
- **The gap depends on which BUSI metric is used.** Using BUSI Dice over all images instead, the gaps are 1.4 / −0.0 / 6.8 / 10.7 / 15.8. The lesion-only figure is the right one, because BUS-BRA has no normal images.

## 5. Spearman correlations

All values reproduce, checked by manual ranking, `scipy.stats.spearmanr` and a 20,000-permutation test. Average ranks are used for the 5 tied best-epoch values.

| Pair, over 25 runs | ρ | p | Permutation p |
|---|---|---|---|
| Best epoch vs BUS-BRA Dice | 0.166 | 0.428 | 0.423 |
| Validation lesion Dice vs BUS-BRA Dice | −0.093 | 0.658 | 0.656 |
| BUSI test lesion Dice vs BUS-BRA Dice | 0.271 | 0.190 | 0.188 |
| v2.0 best epoch vs BUS-BRA Dice | 0.531 | 0.006 | (as quoted earlier) |

**D5 (Moderate): the statistics are right, but the interpretation is not.**
- **"BUSI test rank does not predict BUS-BRA rank (ρ = 0.27 over 25 runs)."** A pooled run-level correlation is not a statement about model ranks:
  - The model-level correlation over the 5 model means is ρ = −0.10 (n = 5, uninformative). The meaningful descriptive fact is a rank reversal: ResNet-50 U-Net is 1st on BUSI and 5th on BUS-BRA.
  - *Within* each model, the correlation across folds is **positive**: Swin 0.3, Swin-MoE 0.9, U-Net 0.8, Attention U-Net 0.8, ResNet-50 U-Net 0.5. Pooling across models hides this, because each model sits at a different level.
- **"Validation lesion Dice does not predict BUS-BRA Dice (ρ = −0.09)."** This is absence of evidence, not evidence of absence. With n = 25 runs that are not independent, the within-model values range from −0.9 to +0.9 and n = 5 each. *Wording:* "no detectable association in this sweep".

## 6. Normal-image false-positive rates

| Model | Reported v2.0 → v2.1 (fold means) | Recomputed | Pooled v2.1 (133 normals) | Folds where the rate rose | FP area > 1% of image (v2.0 → v2.1) | Median FP area |
|---|---|---|---|---|---|---|
| Swin | 22.7 → 37.1 | ✓ | 37.6 | 5/5 | 14.3 → 28.6 | 2.1% |
| Swin-MoE | 35.7 → 42.9 | ✓ | 43.6 | 3/5 (1 tied) | 25.6 → 30.8 | 2.6% |
| U-Net | 25.8 → 46.7 | ✓ | 47.4 | 4/5 (1 tied) | 16.5 → 27.1 | 1.2% |
| Attention U-Net | 30.3 → 41.6 | ✓ | 42.1 | 3/5 (1 tied) | 17.3 → 27.8 | 1.9% |
| ResNet-50 U-Net | 22.0 → 30.1 | ✓ | 30.1 | 4/5 | 19.5 → 23.3 | 2.3% |

**D9 (Minor).**
- "Rose for every model" is true for the fold means, but not fold by fold.
- It is also confounded by training nondeterminism (§9): the v2.0 and v2.1 runs are different training runs.
- With 24–29 normal images per fold, the binomial 95% interval on a fold-level rate is about ±18 pp. On the pooled 133 it is about ±8 pp.
- The any-single-pixel definition is the strictest possible. Report a minimum-area variant (for example > 1% of the image) alongside it.

Two of the 133 normal images, normal (1) and normal (34), are copies of benign images with annotated lesions (§8). Swin, Swin-MoE and ResNet-50 U-Net "detect" the lesion on both and are scored as false positives. That accounts for about 1.5 pp of the false-positive rate.

## 7. Detection rates and near-zero Dice (BUS-BRA, 5 × 1,875 rows)

| Model | Detection (TP > 0), reported | Dice ≥ 0.1 | IoU ≥ 0.5 | Near-zero Dice < 0.1 (pooled) | Range across folds | Empty prediction |
|---|---|---|---|---|---|---|
| Swin | 94.8 ✓ | 93.2 | 70.0 | 6.8% ✓ | 4.0–10.6 | 3.5% |
| Swin-MoE | 96.3 ✓ | 94.4 | 67.7 | 5.6% ✓ | 3.5–7.7 | 1.8% |
| U-Net | 86.1 ✓ | 82.4 | 59.3 | 17.6% ✓ | 12.7–30.4 | 11.2% |
| Attention U-Net | 81.5 ✓ | 77.5 | 57.6 | 22.5% ✓ | 13.0–32.0 | 16.3% |
| ResNet-50 U-Net | 76.4 ✓ | 74.3 | 58.7 | 25.7% ✓ | 17.9–36.2 | 22.2% |

- **D7 (Minor).** "Detection" means a single overlapping pixel. Under a conventional IoU ≥ 0.5 criterion, the transformer advantage shrinks from about 9–20 pp to about 8–12 pp but keeps its direction. Report both definitions.
- **D8 (Minor).** The report says "3–4× more near-zero-Dice images". The actual ratios range from 17.6/6.8 = 2.6× to 25.7/5.6 = 4.6×.

## 8. Duplicate-group dependence and class-mixed groups

**The split file is internally sound.** My own dHash implementation reproduces the 104 groups (229 images; sizes 85×2, 17×3, 2×4) exactly. No group is split across train, validation and test in any fold. There are no near-duplicates between BUSI and BUS-BRA: the minimum dHash distance across the two datasets is 7, and no pair is within 4.

**D1 (Major): the grouping threshold is too strict.**

**How the candidates were found.** I compared every BUSI image pair with dHash and a second, independent similarity: the correlation of 32×32 grayscale thumbnails. I then looked at the 60 strongest ungrouped candidates that put one image in a test fold and the other in that fold's train or validation set.
- All 60 were **visually the same scan**, apart from slight crops or overlays.
- Most sit at dHash distance 3–4, just above the threshold of 2.
- A series of six images, malignant (4)–(9), is the same scan at dHash distances up to 17.

**How large the leak is:**

| Rule | Groups | Images in groups | Test images with a copy in the same fold's train/val | Per fold |
|---|---|---|---|---|
| Split (dHash ≤ 2) | 104 | 229 | 0 | — |
| Strict (dHash ≤ 6 or thumbnail corr ≥ 0.98) | 143 | 322 | **89 (11.4%)** | 21 / 15 / 24 / 19 / 10 |
| Broad (dHash ≤ 8 or corr ≥ 0.97) | 148 | 334 | 106 (13.6%) | — |

A spot check of the broad rule's weakest pairs (dHash 7–8 with corr < 0.93) found some genuinely different images. The **strict rule is the defensible estimate.**

**How much it changed the results (observational; no retraining):**
- Leaked lesion test images (n = 72) scored **lower**, not higher, than clean ones. Lesion Dice, leaked vs clean: Swin 67.4 vs 72.9, Swin-MoE 67.8 vs 71.5, U-Net 65.2 vs 70.7, Attention U-Net 65.8 vs 71.1, ResNet-50 U-Net 67.7 vs 74.8.
- Restricted to the clean subset, the in-domain means rise by 0.3–0.7 pp: 72.86 / 71.51 / 70.64 / 71.18 / 74.73. The model ranking is unchanged.
- The duplicated scans appear to be a harder subset, so the leak did not inflate the reported in-domain means. It nevertheless violates the stated protocol.
- BUS-BRA results are unaffected, except through which BUSI images ended up in training.

**Clustering in image-level statistics.** A group-cluster bootstrap over 556 groups barely widens the image-level CIs compared with an i.i.d. bootstrap. For example, ResNet-50 U-Net − Swin is +1.69 pp, with a cluster CI of +0.04 to +3.31 against an i.i.d. CI of +0.27 to +3.09. Group-weighted fold means differ from image-weighted ones by at most 0.5 pp. Image-level tests remain inappropriate for model inference in any case, because they ignore training variance.

**D11 (Moderate): all 8 class-mixed groups are the same scan with conflicting labels.** I checked each visually.

| Group | Labels and masks | What it shows |
|---|---|---|
| benign (269) / normal (1) | Same scan. One has an 8,237 px lesion mask, the other an empty "normal" mask | GT contradiction |
| benign (437) / normal (34) | Same scan. A 1,757 px mask vs an empty mask | GT contradiction |
| benign (131) / benign (42) / malignant (51) | Same scan. Masks of 67,475, 16,545 and 22,299 px | Pathology label and lesion extent both disagree, by up to 4× |
| benign (333) / malignant (77) | Same scan with a benign and a malignant label | Pathology conflict |
| benign (399) / malignant (93) | Same scan with a benign and a malignant label | Pathology conflict |
| benign (406) / malignant (94) | Same scan with a benign and a malignant label | Pathology conflict |
| benign (433) / malignant (145) | Same scan with a benign and a malignant label | Pathology conflict |
| benign (164) / benign (85) / malignant (52) | Same scan with conflicting labels | Pathology conflict |

These conflicts affect stratification and the false-positive metric (§6). They cap attainable Dice on a handful of images, and are known BUSI data-quality issues worth citing.

## 9. Is the v2.0 → v2.1 difference caused by checkpoint selection?

**What is confirmed:**
- The only configuration difference between the 25 matched run pairs is `training.selection_metric`.
- The code diff `e4448cd..a79ef0e` touches only the selection default, the version string, documentation and notebook bookkeeping.
- The split partition is identical. The two files' hashes differ only through `created_utc`.

**D2 (Major): the runs are not the same training trajectory.**
- `history.csv` differs between v2.0 and v2.1 **from epoch 1 in all 25 pairs**. The epoch-1 training loss differs by 1e-4 to 5e-2.
- `deterministic: true` only sets `cudnn.deterministic`. The code never calls `torch.use_deterministic_algorithms(True)`, so non-deterministic CUDA kernels remain active: atomics in the bilinear-upsampling backward pass and the MoE scatter, for example. `run_metadata.json` reports `cudnn_deterministic: true`, which reads as "reproducible" but is not.
- Run-to-run noise measured directly, from pairs that selected the same or an adjacent epoch:

  | Run | Epochs (v2.0 / v2.1) | BUS-BRA Dice change |
  |---|---|---|
  | Swin-MoE fold 4 | 34 / 34 | **+8.2 pp** |
  | Attention U-Net fold 2 | 35 / 35 | −2.1 pp |
  | Attention U-Net fold 3 | 34 / 35 | +9.4 pp |
  | Attention U-Net fold 4 | 27 / 26 | −5.4 pp |

- **So a single run's BUS-BRA Dice carries roughly ±5–9 pp of training noise.**

**What the evidence supports:**
- The largest v2.1 gains are all in runs where v2.0 had selected a very early epoch:

  | Run | Epoch (v2.0 → v2.1) | Gain |
  |---|---|---|
  | Swin fold 3 | 2 → 38 | +26.4 |
  | Swin fold 4 | 9 → 39 | +19.6 |
  | U-Net fold 4 | 14 → 48 | +37.2 |
  | Attention U-Net fold 0 | 11 → 33 | +15.3 |

- In v2.0, best epoch and BUS-BRA Dice were correlated (ρ = 0.53, p = 0.006); in v2.1 they are not (ρ = 0.17).
- The selection rule is therefore a **plausible, probably dominant contributor for those runs**. Its exact size per run cannot be separated from training noise with the data available, because only the selected checkpoint was ever evaluated on the test sets.

*Required rewording:* see §12.

**The pre-registration claim** ("amendment committed before any v2.0 test or BUS-BRA result was opened") is **supported by the session log but not provable from git**:
- The v2.0 zip reached Downloads at 19:09:40 UTC; amendment `88627a7` was committed at 19:11:54 UTC.
- In between, only split, metadata and validation histories were displayed. Test CSVs were read programmatically for their ground-truth area column only, for the duplicate check; no prediction metric was printed.
- The first test-set output appears at 19:12:10 UTC, after the commit.
- State it as process testimony, with the commit timestamp.

## 10. Are the conclusions qualified enough for five folds and one seed?

| Report claim | Verdict |
|---|---|
| "Swin-MoE is not better than dense Swin, either in-domain or zero-shot" | **Too strong (D4, Major).** Zero-shot: Swin-MoE wins 4/5 folds; the median difference favours Swin-MoE by 0.9 pp. A TOST at ±3 pp fails (p = 0.12). The Nadeau–Bengio 90% CI is −5.5 to +6.5 pp. In-domain, Swin is ahead in 3/5 folds by +1.1 pp, which is not significant. The defensible statement is "no evidence of a difference; differences larger than about ±5 pp are unlikely". "Equivalent", used in commit message `f73bbbf`, is not supported. |
| v2.0 "MoE more stable" was a selection artefact | Partly supported. Both v2.0 and v2.1 fold SDs are dominated by single runs and by training noise (§9). Neither sweep supports a stability claim for either model. |
| "Both Swin models beat all three CNNs on BUS-BRA by 8–12 pp, in 5/5 folds" | **Numbers correct.** Significance is not established (§2). There is also an undisclosed decoder confound (below). |
| "ResNet-50 U-Net is best in-domain, margins small" | Correct, and appropriately hedged. Only 2 pairs pass naive within-endpoint Holm, and none pass after correction. |
| "Loses the most out of domain (about −16 vs about −3 pp)" | Correct. Frame it as a relative gap; the Swin gap is not distinguishable from zero. |
| Pretraining confound disclosed | Correct, but **incomplete**. |

**The undisclosed decoder confound.** `models/swin.py` decodes only the last Swin stage, a 7×7×768 map, through a 3×3 conv and a 1×1 conv, then bilinearly upsamples 32×. There are no skip connections. Every CNN is a U-Net with full-resolution skips.

The Swin masks are therefore necessarily smooth, low-frequency blobs. That fits several observations:
- the transformers over-segment (median area ratio about 1.25);
- they rarely miss a lesion completely;
- they generalize better.

A coarse, single-scale output is a strong shape prior that is insensitive to speckle and texture, the very properties that change between scanners. The BUS-BRA advantage could come partly or largely from the head rather than from attention.

**Other qualifications the report lacks:**
- one seed per fold;
- training noise of ±5–9 pp per run;
- Swin-MoE has 81.1M parameters against Swin's 29.3M;
- BUS-BRA has 1,875 images from 1,064 patients, so image-level statistics on it are patient-clustered.

**Supporting subgroup check (descriptive, post hoc).** The transformer advantage on BUS-BRA holds:
- in both pathology strata (benign 68.7 / 67.9 vs CNNs 57.1–61.7; malignant 70.4 / 70.6 vs 55.1–58.6);
- across BI-RADS 2–5;
- on all four devices. The narrowest margin is GE Logiq 7, where ResNet-50 U-Net reaches 64.8 against 67.7–68.4 for the transformers. The U-Systems stratum has only 25 images.

## 11. Git and repository state

| Check | Result |
|---|---|
| Local `HEAD` (master) | `f73bbbf` "results: freeze BUSI split and record protocol v2.1 results", author toqeer-ahmed |
| `origin/main` and `origin/master` after `git fetch` | Both `f73bbbf`. Working tree clean before this audit |
| GitHub API, `contents/…?ref=main` | `splits/busi_5fold_v1.json`: blob `837bb614…`, 142,552 B. `results/protocol_v2_1/PROTOCOL_V2_1_RESULTS.md`: blob `a50c4d42…`, 8,607 B. Both identical to the local blobs |
| sha256 of the raw split file downloaded from GitHub | `2d434d7b91d6…`, equal to `split_sha256` in all 25 v2.1 `run_metadata.json` files |
| Split against local BUSI | `verify_split` passes: 780 images, file-list sha `9be1928b…`, fold sizes 547/75/158 … 551/77/152 |
| Repository visibility | **Public**, default branch `main` |
| Raw per-run outputs | Not in the repo (zip only). The report's numbers cannot be checked from the repo alone |

The audit itself, this file and `audit_scripts/`, is **not committed**.

## 12. Discrepancy register

| ID | Severity | Location | Evidence | Required action |
|---|---|---|---|---|
| D1 | Major | Report §6 "split groups near-duplicates"; split v1 | 89 test images (11.4%) have a visually confirmed same-scan copy in that fold's train/val (dHash 3–17) | Disclose. Add a clean-subset sensitivity table (available now, no training). Fix in a pre-registered v3 split |
| D2 | Major | Report §5.1, §6 ("selection rule alone … +37.2 pp") | `history.csv` differs from epoch 1 in 25/25 pairs; same-epoch pair differs by 8.2 pp | Reword (below). Enable deterministic algorithms in v3 |
| D3 | Major | Report §4 "Holm-significant" | Nadeau–Bengio Holm ≥ 0.13; across 30 tests ≥ 0.079; exact minimum p = 0.0625 | State the corrected results. Describe 5/5 as "consistent", not "significant" |
| D4 | Major | Report §5.1, commit `f73bbbf` message | Swin-MoE wins 4/5 folds on BUS-BRA; TOST ±3 pp fails | "No evidence of a difference" |
| D5 | Moderate | Report §5.3, §6 Spearman wording | Within-model ρ +0.3 to +0.9; model-level ρ = −0.10 (n = 5) | Reword |
| D6 | Moderate | Report §3 precision column | Excluded images 1.8–22.2% | Footnote; add pooled or common-subset precision |
| D11 | Moderate | BUSI labels | 8 same-scan groups with conflicting labels; 2 normal images are copies of lesion images | Disclose; optional sensitivity excluding the 2 conflicting normals |
| — | Moderate | Report §6 limitations | Swin uses a 7×7 single-scale head with no skips; CNNs use skip decoders | Add as a confound |
| D7 | Minor | Report §3 detection | TP > 0 definition; IoU ≥ 0.5 gives 70.0 / 67.7 / 59.3 / 57.6 / 58.7 | Report both definitions |
| D8 | Minor | Report §5.2 "3–4×" | 2.6–4.6× | Correct the range |
| D9 | Minor | Report §6 false-positive increase | Folds up 3–5/5; ±8–18 pp binomial uncertainty | Qualify |
| D10 | Minor | Report §3 area ratio | Mean of fold medians, not a pooled median | Label it |
| D12 | Minor | Report §7 "Reproducing this table" | Non-deterministic training | Say that re-runs will differ by several pp per run |

Suggested replacement wording for D2:

> "The v2.1 re-run differs from v2.0 in the selection rule and, because GPU training was not bit-deterministic, in the training trajectory. The largest changes occurred in runs where v2.0 had selected epochs 2–14, which is consistent with premature selection. Same-epoch run pairs differ by up to 8 pp, so per-run attributions are approximate."

---

## 13. Answers

### Which conclusions are sufficiently supported?
1. **Every reported number is correct and traceable.** The data pipeline works as described: native resolution, merged masks, per-image metrics, and correct fold partitions.
2. **No evidence that MoE helps Swin.** This holds in-domain and zero-shot, for this configuration (4 experts, top-2, warm-started from Swin-T) and this data. That is the cleanest null result in the study.
3. **On BUS-BRA, both Swin variants outperform all three CNN U-Nets in every fold.** Their advantage comes from detecting lesions (fewer near-zero-Dice images), not from sharper boundaries: the CNNs have higher precision and the transformers over-segment. This holds across pathology, BI-RADS and most devices. It is a consistent *descriptive* result.
4. **ResNet-50 U-Net has the largest BUSI-to-BUS-BRA gap**, about 13–14 pp larger than either transformer's, with Nadeau–Bengio p ≈ 0.03 uncorrected.
5. **Checkpoint selection can move single-run external results by tens of points,** and selecting on normal-image flips (v2.0) produced several pathologically early checkpoints. This is a genuine methodological finding, provided it is worded as in §9.

### Which claims need weaker wording?

| Topic | Current wording | Supported wording |
|---|---|---|
| Swin vs Swin-MoE | "Not better" / "equivalent" | "No detectable difference; differences beyond about ±5 pp unlikely" |
| Significance | "Holm-significant" | "Consistent in 5/5 folds; not significant after correcting for the dependence between folds" |
| Cause of v2.0 → v2.1 change | "Came from the selection rule" / "the selection rule alone" | "Associated with the selection rule, plus training nondeterminism" |
| Predictiveness | "BUSI rank does not predict BUS-BRA rank" / "validation does not predict" | "Rank reversal between ResNet-50 U-Net and the transformers; no detectable association across the pooled runs; within-model associations positive" |
| Normal-image false positives | "Rose for every model" | "Rose on average", with the binomial uncertainty |
| Split | "Leakage-controlled split" | "Near-duplicates partly controlled" (D1) |
| Transformer advantage | "Transformer vs CNN" | Name the decoder and pretraining confounds |

### What is the most important missing control experiment?

**A decoder-matched encoder swap.** Keep everything else fixed and change one factor:
- **(a)** an ImageNet-pretrained **CNN encoder with the exact Swin head**: last stage only, 3×3 + 1×1 conv, 32× bilinear upsampling. ResNet-50 stage 4 is already implemented; ConvNeXt-T is the pretraining- and size-matched counterpart of Swin-T;
- **(b)** **Swin-T with a skip-connection decoder**, U-Net or UPerNet style.

If (a) closes most of the BUS-BRA gap, the "transformer" advantage is really an advantage of the coarse head. If (b) keeps it, attention is the better-supported explanation.

The paper's main claim rests on this contrast. The scratch ResNet-50 run only tests pretraining within the CNN family, which ResNet-50 U-Net's own poor zero-shot result already argues is not the main driver. The parameter-matched dense Swin (Swin-S) matters only for the MoE question, which is already null.

### What should we do next to strengthen this research for publication?

1. **Now, with no training:**
   - Amend the results report wording as in §12.
   - Add the Nadeau–Bengio tests, the clean-subset BUSI table, pooled and common-subset precision, IoU ≥ 0.5 detection, the false-positive area threshold and the descriptive BUS-BRA subgroups.
   - Keep v2.1 as the reported primary analysis; v2.0 stays a sensitivity analysis.
2. **Pre-register a v3 protocol before any new training.** Commit it, then run:
   - **Split:** stricter duplicate grouping (dHash ≤ 6 or thumbnail correlation ≥ 0.98, with a visual check of each group), handling the 8 label-conflict groups explicitly. The decision rests on image similarity only, not on any result.
   - **Determinism:** `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, verified by running one fold twice.
   - **Seeds:** **3 seeds × 5 folds**, to separate split variance from training noise.
   - **Endpoints:** BUS-BRA lesion Dice and BUSI lesion Dice as primary, with the normal-image false-positive rate as a co-primary specificity endpoint.
   - **Statistics:** Nadeau–Bengio or a mixed model with fold and seed effects, and Holm across the pre-declared primary contrasts only.
3. **Run the controls:** the decoder-matched swap above first, then scratch ResNet-50 U-Net, then a parameter-matched dense Swin.
4. **Add a second external test set,** so the generalization claim does not rest on one dataset.
5. **Publish the raw per-run outputs** (per-image CSVs, histories, metadata) with the paper or in the repo, so every number can be checked.
