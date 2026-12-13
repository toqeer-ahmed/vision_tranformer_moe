# SAM-family experimental protocol (Stage 3; fixed before any SAM result exists)

Version 1.0, 2026-12-12. This document fixes every rule, threshold, prompt and margin **before** any SAM-family model has been run on GPU. Any change after the first GPU result must be logged in §10 with its reason and date, and results under the changed rule are reported as *exploratory*. The implementation is `sam_research/` (constants in `run.py` and `postprocess.py`).

## 1. Question

How do the official SAM-family models (SAM, MedSAM, SAM 2.1, SAM 3) segment breast-ultrasound lesions on BUSI and on the external BUS-BRA set, under three prompting regimes that differ in **how much ground truth the model is given at inference**? How do the results relate to the protocol v2.1 supervised baselines?

## 2. Datasets and roles

| Dataset | Role | Images | Notes |
|---|---|---|---|
| BUSI | in-domain evaluation. Exp 3 box generators were trained on its training folds. | 780 (647 lesion, 133 normal) | Frozen split `splits/busi_5fold_v1.json` (sha256 `2d434d7b…`). Each image is evaluated by the fold where it is a **test** image. |
| BUS-BRA | external evaluation (**not** an untouched confirmatory set: it was inspected in v2/v2.1) | 1,875 (all lesion) | Patient = `Case` (1,064). No tuning of any kind on it. |

All images are evaluated. None is dropped for being difficult. Identifiers, class labels and case IDs are kept in every per-image row. Normal BUSI images are kept and scored for false positives.

## 3. Experiments (separate tables; never one pooled leaderboard)

### Exp 1 — Oracle-prompted segmentation performance

- **Prompt:** one box per 8-connected component of the **ground-truth** mask with area ≥ 16 px. Smaller components are ignored, and the number ignored is recorded. The box is the tight box (`x1`, `y1` exclusive), expanded on each side by `margin × box width/height` and clipped to the image.
- **Margins:** 0, 5, 10 and 20 %. **The primary margin is 5 %.** The others form the pre-declared margin-sensitivity analysis.
- **Multiple components:** each box is prompted separately (`multimask_output = False`), and the predicted masks are OR-merged.
- **Normal images:** no lesion means no oracle box. They are recorded as *oracle not applicable* (`oracle_na = 1`) and are **excluded from Exp 1 lesion metrics**. Exp 1 says nothing about false positives.
- **SAM 3:** box via `add_geometric_prompt`. Primary = the highest-scoring instance if its score is > 0.5 (model-native threshold), otherwise empty. Secondary (labelled) = the highest-scoring instance at any score.
- **Labelling rule:** every table and figure from Exp 1 is titled "Oracle-prompted segmentation performance (GT box given)". These numbers are **not** comparable with automatic models.
- **Non-learned references:** `boxfill_box` (prediction = the box) and `boxfill_ellipse` (the ellipse inscribed in the box). These show how much a SAM model adds beyond the oracle box.

### Exp 2 — Automatic segmentation (no ground truth at inference)

- **SAM, SAM 2.1:** the official automatic mask generator with its **official default parameters** (untuned). One mask per image is chosen by **rule R1**, fixed here:
  1. keep candidates with area between 0.2 % and 60 % of the image;
  2. drop candidates whose bounding box touches ≥ 2 image borders (closer than 2 px);
  3. pick the candidate with the highest `predicted_iou × stability_score`;
  4. if no candidate is left, the prediction is empty.

  R1 was written from general knowledge of breast ultrasound layout. It was **not** fitted to any image of either dataset.
- **Oracle-selection upper bound** (analysis only, separate table): the candidate with the best IoU against the ground truth. It uses ground truth, so it is never reported as automatic.
- **SAM 3:** text prompts. **The primary prompt is "breast lesion".** "breast tumor" and "mass" are pre-declared sensitivity prompts. Primary mask = the union of instances with score > 0.5. Secondary = the top-1 instance with score > 0.5. Prompts are not ranked or selected on any data.
- **Full-dataset scope (amended 2026-12-13, see §10):** Exp 2 is run on the full datasets for **SAM ViT-H and SAM 2.1 Hiera-L** (the largest model of each family) and SAM 3 if available. SAM ViT-B/L and SAM 2.1 tiny/small/base+ are reported **from the 20 + 20-image pilot only**, labelled exploratory. Reason: GPU budget, not results.
- **MedSAM, box-fill references:** **unsupported**: these are box-only models, so there is no row. A whole-image box is *not* reported as automatic segmentation.

### Exp 3 — Predicted-box prompting (Image → box generator → SAM)

- **Box generator:** the protocol v2.1 Swin (vanilla) model of each fold, `best_model.pth` from the original v2.1 runs (commit `a79ef0e`). These were trained on BUSI training folds only and selected on inner validation. If those checkpoints cannot be recovered, retrain with `protocol_v2/train.py` and the same config, and report the deviation (§10).
- **Masks:** the generator's argmax mask at native resolution, made exactly as in `protocol_v2/evaluate.py`.
- **Boxes:** one per predicted component ≥ 16 px, with a 5 % margin (the primary Exp 1 margin, fixed). An empty generator mask gives no prompt and an empty prediction. A false-positive component on a normal image is prompted, so SAM's false positives are counted honestly.
- **Which generator:** a BUSI image uses the generator of the fold in which it is a test image. A BUS-BRA image is processed by **all five** fold generators, giving five predictions per image, aggregated as mean ± SD over the five folds. This is the same format as the v2.1 BUS-BRA baselines.
- **Generator reported on its own:** mask metrics and box metrics (best box IoU, hit rate at IoU ≥ 0.5, false-positive boxes) in `generator_summary.json`. This separates *box error* from *refinement error*.

## 4. Preprocessing (model-native; nothing tuned)

The image is read as RGB uint8 at native size (grayscale replicated to three channels), and each model applies its own official preprocessing:
- SAM / SAM 2.1 resize the longest side to 1024 and normalise internally.
- MedSAM uses a 1024² bicubic resize and per-image min–max (as `MedSAM_Inference.py`).
- SAM 3 uses a 1008² resize with mean 0.5 / std 0.5.

Masks are always returned and scored at native resolution. No CLAHE, cropping or test-time augmentation is used.

## 5. Metrics (`sam_research/evaluation.py`)

**Per image, at native resolution.** The base record comes from `protocol_v2.metrics.per_image_metrics`, so the conventions are identical to v2.1. The metrics are:
- Dice, IoU, precision, recall (sensitivity), specificity, pixel accuracy;
- HD95 (MONAI convention, pixels);
- detection at any overlap (TP > 0) and at IoU ≥ 0.5;
- empty prediction;
- predicted-area fraction.

**Empty-mask rules:**

| Case | Dice/IoU | Precision | Recall | HD95 | FP flags |
|---|---|---|---|---|---|
| lesion, empty prediction | 0 | NaN (counted) | 0 | NaN (counted) | – |
| normal, empty prediction | 1 | NaN | NaN | NaN | `fp_any = 0` |
| normal, prediction > 0 px | 0 | 0 | NaN | NaN | `fp_any = 1`; `fp_gt1pct = 1` if > 1 % of pixels |

**Aggregates** (lesion and normal images are always summarised separately):
- mean ± SD, median and IQR;
- 95 % CI by cluster bootstrap (2,000 resamples, percentile, seed 0). The clusters are BUS-BRA cases; for BUSI each image is its own cluster, because BUSI has no patient IDs;
- patient-level Dice (mean over a case's images first);
- pooled Dice (summed TP/FP/FN);
- the number of undefined precision and HD95 values.

BUSI rows also report each test fold's Dice and their mean ± SD.

**Recomputability:** every number is recomputed by `report.py` from `per_image.csv`. Predicted masks are saved as PNG.

## 6. Comparisons and what each row knew at inference

| Row | Image | GT box | Trained on BUSI labels | Comparable with |
|---|---|---|---|---|
| v2.1 baselines (Swin, MoE, U-Nets) | ✓ | – | ✓ (training folds) | Exp 2, Exp 3 |
| Exp 1 (all models, box-fill) | ✓ | **✓** | MedSAM: other medical data. Others: no. | Exp 1 only |
| Exp 2 | ✓ | – | no (zero-shot) | v2.1 baselines, Exp 3 |
| Exp 3 | ✓ | – | via the box generator | v2.1 baselines (Swin = the generator alone), Exp 2 |

Note on SD columns: the v2.1 BUS-BRA SD is **between fold models**. A zero-shot model in Exp 1/2 has one prediction per image, so its SD is **between images**. These are not interchangeable. Exp 3 on BUS-BRA reports both.

## 7. Pre-declared statistical analysis

**Primary (confirmatory within this study):** on BUS-BRA, Exp 3 refinement vs the generator alone (v2.1 Swin).
- Comparisons for **SAM ViT-H, MedSAM, SAM 2.1-L, SAM 3**: 4 comparisons, Holm-adjusted.
- Per generator fold, the paired per-image Dice difference (same images, same boxes) is computed. The case-cluster bootstrap 95 % CI of the mean difference is computed for each fold, and the mean over folds is reported.
- A claim of difference needs the Holm-adjusted bootstrap p < 0.05 **and** consistent sign in ≥ 4/5 folds.
- The equivalence margin for "no meaningful change" is ±2 Dice points (TOST on the case-cluster bootstrap).

**Everything else is descriptive or exploratory:** Exp 1 rankings, Exp 2 vs baselines, margin sensitivity, prompt sensitivity, BUSI results. No significance claims are made there. Fold-level baseline comparisons use the Nadeau–Bengio correction if reported (as in the audit).

## 8. Pilot (feasibility only)

- **Images:** BUSI = the first 8 benign, 8 malignant and 4 normal images by sorted ID. BUS-BRA = every 94th image by sorted ID (20 images). These are fixed lists in the notebook and remain part of the full evaluation.
- **Purpose:** runtime, peak GPU memory, storage, crashes and API mistakes only. **No rule, prompt, threshold or margin may be changed because of pilot Dice.**
- **A model goes to the full run if** it runs without error, peak memory is < 15 GiB, and the projected time fits the session budget.
- **A fix made after the pilot** (e.g. a dtype problem on T4) is logged in §10.

## 9. Out of scope for this protocol version

- Fine-tuning any SAM-family model (see `SAM_NEXT_STEPS.md`, which would require its own protocol amendment and training on BUSI training folds only).
- SAM 3.1 (no image API).
- Point prompts.
- Ensembles.
- Test-time augmentation.

## 10. Deviation log

| Date | Change | Reason | Results affected |
|---|---|---|---|
| 2026-12-12 | Notebook only: SAM 3 package installed with `--no-deps` (its declared `numpy>=1.26,<2` pin not applied; other declared dependencies installed explicitly). SAM 3 is installed only when the gated HF checkpoint is accessible. | Installing SAM 3 normally downgraded numpy to 1.26.4, which is incompatible with Kaggle's OpenCV 4.13 (needs numpy ≥ 2) used by the shared data pipeline. | None yet (no SAM 3 run). SAM 3 results, if obtained, are produced under numpy 2; recorded in `code_versions.json`. |
| 2026-12-12 | Notebook only: dataset auto-discovery ignores code/result/checkpoint folders and requires BUS-BRA content (`bus_data.csv` or `bus_*` images). | An attached code dataset containing `results/.../busbra` folders was mistaken for data in the first pilot attempt. | None (pilot stopped before any run). |
| 2026-12-13 | `run.py`: the oracle-selection upper bound now scores an image with no AMG candidates as an empty mask (Dice 0) instead of skipping it. | Pilot showed SAM 2.1 AMG returns no candidates for up to 11/20 images; skipping them shrank the denominator and inflated the bound. A bug fix, not a method change. | Pilot `oracle_selection_*.csv` only (kept as raw, superseded). |
| 2026-12-13 | Notebook feasibility table labels rows by model config name. | Labelled by family, so SAM sizes were indistinguishable. | None (reporting only). |
| 2026-12-13 | Exp 2 full-dataset runs limited to SAM ViT-H and SAM 2.1 Hiera-L (+ SAM 3 if available); the other five sizes are reported from the pilot only, labelled exploratory. Exp 1 and Exp 3 unchanged. | The pilot projected 31.8 T4-hours for Exp 2 at all sizes, above Kaggle's 30 h weekly GPU quota. The choice is by model size (largest per family), fixed before any full-dataset run and not based on pilot scores. Exp 2 is exploratory (§7), so no confirmatory analysis changes. | Exp 2 tables: five model sizes have pilot-size n only. Supervisor asked to confirm. |
