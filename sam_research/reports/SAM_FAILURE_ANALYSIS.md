# SAM research — failure analysis

Status 2026-12-12: **no SAM-family model has been run yet** (GPU runs pending on Kaggle). This document fixes the failure taxonomy and the analyses in advance. It already contains the analysis of the two non-learned box-fill references, which were computed locally on CPU from the real data. No SAM-family number appears below because none exists.

## 1. Failure taxonomy (`report.py::failure_category`, applied per image)

| Category | Rule (lesion images unless stated) |
|---|---|
| `good` | Dice ≥ 0.80 |
| `lesion_missed_empty` | empty prediction |
| `lesion_missed_wrong_region` | prediction non-empty, no overlap with GT |
| `over_segmentation` | predicted area > 1.5 × GT area |
| `under_segmentation` | predicted area < 0.67 × GT area |
| `boundary_error` | the rest (overlap, plausible size, Dice < 0.80) |
| `normal_correct_reject` / `normal_fp_small` / `normal_fp_large` | normal BUSI image: empty / FP ≤ 1 % / FP > 1 % of pixels |

The thresholds are fixed here, before any SAM result. Counts per model, condition and variant go to `failure_category_counts.csv`. Every per-image category goes to `failure_cases_all.csv`.

## 2. Pre-declared analyses (to run on the Kaggle results)

1. **Shared vs model-specific failures:** for each image, count how many models fail it (category ≠ `good`). Images failed by all models are "hard cases"; they are inspected visually (BUS-BRA only in shared figures).
2. **Strata** (`strata_lesion_dice.csv`): lesion-size tertile (by GT area fraction), BUSI class, BUS-BRA device (four scanners), pathology and BI-RADS.
3. **Exp 3 error decomposition:**
   - (a) generator missed the lesion: no box, so SAM cannot recover it;
   - (b) generator box hit (IoU ≥ 0.5) but SAM degraded the mask;
   - (c) SAM repaired a poor generator mask.

   This comes from joining `fold{k}_generator_per_image.csv` with the Exp 3 rows by image.
4. **Normal-image false positives** (BUSI, 133 images): Exp 2 and Exp 3 only, because Exp 1 gives no prompt on normal images.
5. **Margin sensitivity** (Exp 1): how Dice changes across margins 0/5/10/20 %, compared with the box-fill references at the same margins.

## 3. Box-fill references: what the oracle box alone gives (measured, CPU)

The values come from `sam_research/results/tables_local/` (`exp1_oracle_*.csv`, `failure_category_counts.csv`, `strata_lesion_dice.csv`, all recomputed from `per_image.csv`). The full table is in `SAM_RESULTS_REPORT.md` §3.

- **The box carries most of the signal.** A filled tight GT box already reaches 0.82 (BUS-BRA) and 0.84 (BUSI) lesion Dice. The ellipse inscribed in it reaches 0.89. At the primary 5 % margin, the references are 0.72 / 0.74 (box) and 0.84 / 0.85 (ellipse). Lesions are compact and roughly elliptical, so the box is a strong shape prior.
- **The margin is a large, systematic effect.** Going from 0 to 20 % margin costs 0.29 (box) and 0.26 (ellipse) Dice on BUS-BRA. Any SAM model's oracle score must be quoted with its margin. Comparisons across papers that use different box jitter are not meaningful.
- **Failure categories of the references** (5 % margin):

  | Reference | Dataset | good | over-seg. | boundary | missed |
  |---|---|---|---|---|---|
  | filled box | BUS-BRA | 23 | 1,852 | 0 | 0 |
  | filled box | BUSI | 63 | 584 | 0 | 0 |
  | ellipse | BUS-BRA | 1,477 | 317 | 81 | 0 |
  | ellipse | BUSI | 505 | 100 | 42 | 0 |

  A filled box always contains the lesion, so its only failure mode is over-segmentation. The 81 BUS-BRA images where even the ellipse makes a boundary error are presumably irregular, non-elliptical lesions (not yet checked visually). They are the first candidates for the hard-case analysis of SAM models.
- **Strata (5 % ellipse, BUS-BRA):** Toshiba Aplio 300 is lowest (0.806, n = 139) and U-Systems highest (0.860, n = 25). Malignant is 0.809 vs benign 0.851. Small, medium and large tertiles are flat (0.843 / 0.830 / 0.839). For a shape-only reference, size does not matter, and malignancy (more irregular margins) plausibly does. SAM-family strata are judged relative to these values.

## 4. Data issues found while building the pipeline (not model failures)

- BUS-BRA `bus_0845-s`: the dataset's own `BBOX` is much wider than the GT mask's extent (x0 = 214 vs 291), so either the BBOX annotation or the mask is inconsistent. **It is kept and evaluated with the mask (the ground truth used for all models).** It is flagged here.
- BUS-BRA `bus_0856-l`, `bus_0857-r`, `bus_0912-l`, `bus_0990-l`: the `Height` in `bus_data.csv` differs from the image file (by 2–52 px). Masks match the image files, so metrics are unaffected. Recorded in `results/checks/busbra_bbox_check.json`.
- The other 1,874 BUS-BRA images: the GT-mask box agrees with the dataset's BBOX within 1 px on all edges. With x and y swapped, the median IoU would drop from 0.98 to 0.25. **This confirms the image–mask pairing and the box orientation independently.**
