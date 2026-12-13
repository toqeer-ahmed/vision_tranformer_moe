# SAM-family results report

Status 2026-12-12. **No SAM-family model has been run yet.** The GPU runs (pilot, then full matrix) are pending on the user's Kaggle T4. This report contains only:
- (§2) the recomputed v2.1 baselines;
- (§3) the non-learned oracle-box references, computed locally on CPU on all 2,655 images;
- (§4) the empty tables that the Kaggle results will fill.

No number in this report is estimated or copied from a summary. Every value comes from per-image CSVs via `sam_research/report.py` (outputs in `sam_research/results/tables_local/`).

## 1. Provenance

| Item | Value |
|---|---|
| Code | `sam_research` 0.1.0, untracked in repo `master` @ `1926e30` (`run_metadata.json` records git status) |
| Data | BUSI 780 images (647 lesion / 133 normal); BUS-BRA 1,875 images / 1,064 cases; native resolution |
| Split | `splits/busi_5fold_v1.json`, sha256 `2d434d7b…fd05a1`, verified against disk |
| Box-fill runs | CPU, local; 151–180 s (box) per dataset; `sam_research/results/runs_local/boxfill_*/oracle/*/run_metadata.json` |
| Baselines | v2.1 per-image CSVs (25 runs, commit `a79ef0e`), recomputed by `report.py::baselines` |

## 2. Supervised baselines (protocol v2.1, recomputed; image-only at inference)

Mean ± SD over the 5 fold models (seed 42). Lesion-image Dice.

| Model | BUS-BRA Dice | BUS-BRA det. IoU ≥ 0.5 | BUSI test Dice | BUSI normal FP (any) | BUSI normal FP > 1 % |
|---|---|---|---|---|---|
| Swin | 0.692 ± 0.018 | 0.700 | 0.723 | 0.371 | 0.282 |
| Swin-MoE | 0.688 ± 0.037 | 0.677 | 0.712 | 0.429 | 0.301 |
| U-Net | 0.603 ± 0.054 | 0.594 | 0.701 | 0.467 | 0.270 |
| Attention U-Net | 0.577 ± 0.053 | 0.576 | 0.706 | 0.416 | 0.274 |
| ResNet50-U-Net | 0.576 ± 0.060 | 0.587 | 0.740 | 0.301 | 0.231 |

All five BUS-BRA values agree with those given in the request. No pairwise difference is statistically established: the smallest Nadeau–Bengio Holm-adjusted p is 0.160 (credibility audit).

## 3. Oracle-prompted segmentation performance — non-learned references (GT box given)

**These rows use the ground-truth box. They are not comparable with §2.** The prediction is the oracle box itself (`boxfill_box`) or the ellipse inscribed in it (`boxfill_ellipse`). There is no model and no training. Lesion images only (normal images receive no oracle box). The CI is a 95 % cluster bootstrap, with cases as clusters on BUS-BRA and images on BUSI.

### BUS-BRA (n = 1,875 lesion images, 1,064 cases)

| Reference | Margin | Dice mean ± SD (image) | 95 % CI | Median | IoU | Precision | Recall | HD95 median (px) | Det. IoU ≥ 0.5 | Patient-level Dice |
|---|---|---|---|---|---|---|---|---|---|---|
| filled box | 0 % | 0.821 ± 0.048 | 0.818–0.823 | 0.829 | 0.698 | 0.698 | 1.000 | 24.1 | 0.996 | 0.822 |
| filled box | **5 %** | **0.722 ± 0.046** | 0.720–0.725 | 0.729 | 0.567 | 0.567 | 1.000 | 31.5 | 0.878 | 0.723 |
| filled box | 10 % | 0.647 ± 0.045 | 0.644–0.649 | 0.652 | 0.480 | 0.480 | 1.000 | 38.4 | 0.365 | 0.648 |
| filled box | 20 % | 0.528 ± 0.047 | 0.526–0.531 | 0.529 | 0.361 | 0.361 | 1.000 | 52.0 | 0.015 | 0.530 |
| ellipse | 0 % | 0.895 ± 0.052 | 0.892–0.897 | 0.904 | 0.813 | 0.847 | 0.953 | 11.7 | 0.999 | 0.895 |
| ellipse | **5 %** | **0.837 ± 0.051** | 0.835–0.840 | 0.846 | 0.723 | 0.728 | 0.990 | 16.5 | 0.997 | 0.839 |
| ellipse | 10 % | 0.763 ± 0.048 | 0.760–0.766 | 0.770 | 0.619 | 0.620 | 0.998 | 21.9 | 0.961 | 0.764 |
| ellipse | 20 % | 0.632 ± 0.051 | 0.629–0.635 | 0.634 | 0.464 | 0.464 | 1.000 | 32.8 | 0.197 | 0.634 |

### BUSI (n = 647 lesion images; each image scored once, per-fold SD of the fold means ≈ 0.005)

| Reference | Margin | Dice mean ± SD | 95 % CI | Median | HD95 median (px) | Det. IoU ≥ 0.5 |
|---|---|---|---|---|---|---|
| filled box | 0 % | 0.838 ± 0.061 | 0.833–0.843 | 0.856 | 35.3 | 0.989 |
| filled box | **5 %** | **0.742 ± 0.057** | 0.738–0.747 | 0.756 | 45.9 | 0.872 |
| filled box | 10 % | 0.667 ± 0.054 | 0.663–0.672 | 0.681 | 56.6 | 0.606 |
| filled box | 20 % | 0.549 ± 0.053 | 0.545–0.554 | 0.557 | 77.2 | 0.019 |
| ellipse | 0 % | 0.894 ± 0.063 | 0.889–0.899 | 0.911 | 15.8 | 0.995 |
| ellipse | **5 %** | **0.850 ± 0.065** | 0.844–0.855 | 0.868 | 22.1 | 0.988 |
| ellipse | 10 % | 0.781 ± 0.061 | 0.776–0.786 | 0.796 | 32.0 | 0.935 |
| ellipse | 20 % | 0.653 ± 0.058 | 0.649–0.658 | 0.662 | 49.4 | 0.461 |

Specificity and pixel accuracy are in `exp1_oracle_*.csv`. Examples for the 5 % box on BUS-BRA: specificity 0.922, pixel accuracy 0.934.

### What §3 establishes

1. **An oracle box by itself, with no model, beats every supervised v2.1 baseline on BUS-BRA.** The 5 % box gives 0.722 and the 5 % ellipse 0.837, against Swin's 0.692. The ellipse also exceeds the published supervised BUSI→BUS-BRA single model (0.809; Zhang et al., a different protocol). Most of an oracle-prompted score is therefore information supplied by the oracle, not by the segmenter.
2. **The bar for Exp 1 is the ellipse reference at the same margin, not the baselines.** A SAM-family model "adds value under oracle prompting" only if it beats 0.837 on BUS-BRA (0.850 on BUSI) at the 5 % margin. Literature oracle-box results for MedSAM on BUSI (0.75–0.78; `SAM_LITERATURE_REVIEW_2024_2026.md`) are *below* our ellipse reference. Their boxes and protocols differ, but this shows how weak oracle-box evidence is.
3. **Margin dominates.** Going from 0 to 20 % margin costs about 0.29 Dice for the box and about 0.26 for the ellipse. Oracle results must always state the box margin or jitter.
4. **Dice varies little across BUS-BRA devices and lesion sizes for these references** (5 % ellipse: GE Logiq 5 0.848, GE Logiq 7 0.832, Toshiba 0.806, U-Systems 0.860; benign 0.851 vs malignant 0.809). Malignant lesions are less elliptical. This gives a shape-only baseline per stratum for the SAM failure analysis.

## 4. Kaggle T4 pilot, 2026-12-13 (feasibility and bug check only)

**Status: pilot, not a result.** 20 BUS-BRA images (`[::94][:20]`) and 20 BUSI images (8 benign, 8 malignant, 4 normal), fixed before any run. The protocol forbids choosing any rule, threshold, prompt or margin from these numbers, and none was chosen. Raw files: `results/kaggle_pilot_2026-12-13/` (CSV/JSON only; the mask zip stays private).

**Provenance.** Repo `5422ad7`; segment-anything `dca509f`; sam2 `2b90b9f`; numpy 2.0.2, OpenCV 4.13.0; checkpoint sha256 values in `checkpoints.json`. 32 runs OK, 2 UNSUPPORTED (box-fill in Exp 2, as declared), 0 failed. Wall time 38 min. MedSAM: NOT RUN (checkpoint not attached). SAM 3: NOT RUN (no Hugging Face access). Exp 3: NOT RUN (v2.1 checkpoints not attached).

**Consistency check.** The box-fill references on Kaggle match the local CPU runs image by image (BUSI and BUS-BRA, 4 margins). The data loading, prompts and metrics are therefore identical on both machines.

### Runtime and memory (T4, per image, including I/O and metrics)

| Model | Exp | s/img BUS-BRA | s/img BUSI | peak GPU (GiB) | projected full (h) |
|---|---|---|---|---|---|
| sam_vit_b | oracle | 0.50 | 0.58 | 2.7 | 0.4 |
| sam_vit_l | oracle | 1.35 | 1.37 | 4.3 | 1.0 |
| sam_vit_h | oracle | 2.39 | 2.45 | 5.6 | 1.8 |
| sam2.1 tiny / small / base+ / large | oracle | 0.27 / 0.29 / 0.42 / 0.86 | 0.33 / 0.35 / 0.47 / 0.87 | ≤ 1.4 | 0.2 / 0.2 / 0.3 / 0.6 |
| sam_vit_b / l / h | auto | 5.68 / 7.35 / 9.58 | 5.59 / 7.71 / 9.99 | ≤ 5.6 | 4.2 / 5.5 / 7.2 |
| sam2.1 tiny / small / base+ / large | auto | 4.67 / 4.70 / 4.95 / 5.88 | 4.68 / 4.72 / 5.07 / 5.90 | ≤ 3.2 | 3.4 / 3.5 / 3.7 / 4.3 |

Full matrix as declared: Exp 1 ≈ 4.6 h, Exp 2 ≈ 31.8 h. The automatic mask generator (1,024 point prompts per image) costs 5–10 s per image. Exp 2 for every model size would exceed one week of Kaggle GPU quota (30 h). All models fit in T4 memory (16 GiB).

### What the pilot shows (descriptive, n = 20 + 16 lesion images; no claims)

- **Exp 1 (oracle box, 5 % margin).** Every SAM-family model is above the ellipse reference on most of the same images. On BUS-BRA it wins on 15–19 of 20 images; on BUSI, on 11–14 of 16. Pilot means on BUS-BRA: 0.85–0.90 against the ellipse's 0.82. The large SDs of SAM 2.1 and ViT-B come from one image, `bus_0698-s`. There, 5 of 7 models segment a tiny region inside the box (0.2 % of the image, Dice ≈ 0.03).
- **Exp 2 (automatic, official defaults + rule R1).** Near zero on BUS-BRA: SAM 0.11–0.12 and SAM 2.1 0.00. On BUSI: SAM 0.37–0.51 and SAM 2.1 0.17–0.29. On BUSI normal images, SAM + R1 marks something on all 4 of 4 images. The **oracle-selection upper bound** (best candidate chosen with the ground truth) is also low on BUS-BRA: SAM 0.28–0.51, SAM 2.1 ≤ 0.06. The candidates rarely contain the lesion, so a better selection rule cannot fix this.
- **SAM 2.1 automatic mode proposes very few masks with its official defaults.** It gives a median of 0–4 candidates per image (none for 1–11 of 20 images), against 24–39 for SAM. Meta's example notebook uses a denser, non-default setting (64×64 points, crop layer, m2m, looser thresholds). The protocol pre-declares the defaults, so that setting is not run. It would cost several times the default's GPU time.

### Bugs found by the pilot and fixed before the full run

1. **Oracle-selection upper bound skipped images with no candidates.** It averaged over fewer images (e.g. 9 of 16 instead of 16 of 16), which inflated it. Fixed: such an image now gets an empty mask (Dice 0). A unit test was added. The pilot's `oracle_selection_*.csv` predate the fix: they are kept unchanged as raw files and must not be quoted.
2. **The feasibility table labelled rows by family ("sam") instead of the model name.** Fixed. The table above was rebuilt from `run_metadata.json`.

## 5. To be filled from the Kaggle runs (empty until then)

| Table | Source file | Status |
|---|---|---|
| Exp 1: oracle-prompted SAM / MedSAM / SAM 2.1 / SAM 3, 4 margins, both datasets | `exp1_oracle_{busi,busbra}.csv` | pending GPU |
| Exp 2: automatic (AMG + R1; SAM 3 text), with normal-image FP | `exp2_automatic_*.csv` | pending GPU |
| Exp 2 analysis: oracle-selection upper bound | `oracle_selection_*.csv` | pending GPU |
| Exp 3 generator alone (box and mask metrics) | `generator_summary.json`, `fold*_generator_per_image.csv` | pending recovery of the v2.1 checkpoints |
| Exp 3: predicted box → SAM | `exp3_predicted_*.csv` | pending GPU |
| Primary test (Exp 3 vs generator, 4 models, Holm, TOST ±2 pts) | `primary_exp3_vs_generator.json` | pending GPU |
| Runtime / memory / storage | `feasibility_{pilot,full}.csv` | pending GPU |

Models marked unsupported for a condition (MedSAM and box-fill in Exp 2) get no row. SAM 3 rows say *NOT RUN* if Hugging Face access is not granted.
