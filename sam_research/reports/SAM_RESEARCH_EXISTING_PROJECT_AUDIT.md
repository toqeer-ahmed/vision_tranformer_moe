# SAM research — audit of the existing project (Stage 1)

Date: 2026-12-12. Scope: what in the repository the SAM-family study can reuse, what it must not change, and which facts constrain the design. Everything below was read from the files named. Earlier conclusions were not relied on.

## 1. Repository state

| Item | Value | How checked |
|---|---|---|
| Branch / HEAD | `master` at `1926e30` (one local commit ahead of `origin`) | `git log` |
| Protocol v2.1 code commit | `a79ef0e` (local tag `protocol-v2.1`), recorded in all 25 run metadata files, `dirty: false` | `run_metadata.json` ×25 |
| Frozen split | `splits/busi_5fold_v1.json`, sha256 `2d434d7b…fd05a1` | `split_sha256` |
| Untracked | `research_credibility_audit/`, `sam_research/` (this work) | `git status` |
| Security | `askpass.bat` (PAT) and `temp_key` (ED25519 private key) are in public history (`ba5cb8b`). They are **not yet revoked**, so nothing in this study may be pushed until the owner revokes them. | earlier audit |

## 2. Existing pipeline (protocol v2.1), as implemented

| Stage | Implementation | Reused by SAM study? |
|---|---|---|
| File discovery | `protocol_v2/files.py::discover_samples`: exact image↔mask pairing (BUSI `_mask`, `_mask_1`; BUS-BRA `mask_`→`bus_`). It raises on orphans, missing masks or duplicate stems. | **Yes, unchanged** |
| Mask handling | `protocol_v2/data.py::load_mask_union`: OR of all masks, pixel > 127, nearest-neighbour resize to the image size if they differ | **Yes, unchanged** |
| Image loading | `load_image`: PIL → RGB uint8 (grayscale is replicated to three equal channels) | **Yes** (native resolution. Each SAM model resizes internally.) |
| Split | 5-fold StratifiedGroupKFold, seed 2026, dHash ≤ 2 near-duplicate groups, inner validation 1/8. Fold sizes (train/val/test): 547/75/158, 542/73/165, 556/73/151, 546/80/154, 551/77/152 | **Yes**: BUSI test-fold labels for per-fold reporting. Box generator for Exp 3. |
| Model input | 224×224 resize, ImageNet normalisation | No: SAM models use their own preprocessing (§4). |
| Selection | best epoch on validation `img_dice_lesion`, patience 10, max 50 epochs | Only for the Exp 3 box generator (already trained) |
| Evaluation | `protocol_v2/evaluate.py`: logits are upsampled bilinearly to the native mask size, then argmax. `metrics.py::per_image_metrics` at native resolution. | **Metrics reused**. The same upsampling is reproduced in `box_generator.py`. |
| Metrics conventions | empty GT + empty prediction → Dice = IoU = 1. Empty GT + any prediction → 0. Precision, recall and HD95 are NaN on an empty denominator. HD95 follows MONAI (max of the two directed 95th percentiles), in native pixels. | **Yes, identical.** A unit test asserts equality with `per_image_metrics`. |
| Checkpoints | `train.py` saves `best_model.pth` per run. The v2.1 Kaggle notebook ran with `KEEP_CHECKPOINTS = True`, so the checkpoints should still be in that notebook version's Output. **They are not in the downloaded zip.** | Needed for Exp 3 (§6) |
| Prediction masks | **Not saved** by v2.1 (only per-image metric CSVs) | `box_generator.py` regenerates them from checkpoints |
| Provenance | `protocol_v2/provenance.py`: git commit/dirty, environment, UTC time | **Yes** |

## 3. Datasets (verified on disk)

| Dataset | Images | Lesion / normal | Identifiers kept | Patient IDs | Notes |
|---|---|---|---|---|---|
| BUSI (`Dataset_BUSI_with_GT`) | 780 | 647 lesion (437 benign, 210 malignant) / 133 normal | file stem, e.g. `benign (12)` | **none**: each image is its own cluster | 798 mask files. 17 images have ≥ 2 masks (16 with two, one with three), OR-merged. Near-duplicates are grouped in the split. Licence: **redistribution NOT APPROVED** (`protocol_v3_plan/LICENCE_REVIEW.md`). |
| BUS-BRA | 1,875 | 1,875 lesion / **0 normal** | `bus_0001-l` etc. | `Case` column of `bus_data.csv` (1,064 cases: 253 with one image, 811 with two) | Four devices. Has a `BBOX` column. MIT-style licence with a citation requirement. |

Consequences for the SAM study:
- Normal-image false positives can only be measured on BUSI (133 images). BUS-BRA has none.
- BUS-BRA confidence intervals must resample **cases**, not images. 811 cases contribute two images.
- **BUS-BRA is no longer an untouched confirmatory test set.** It was inspected during v2/v2.1 and in the credibility audit. In this study it is an *external evaluation set*. Nothing (prompt text, AMG rule, threshold, margin) is chosen on it. All such choices are pre-declared in `SAM_EXPERIMENTAL_PROTOCOL.md` before any SAM result exists.
- The Kaggle notebook builds a *flat* BUS-BRA copy (symlinks into `images/`, `masks/`) that omitted `bus_data.csv`. The SAM notebook copies it, so patient IDs survive.
- Duplicate screen (credibility audit, `dup_cross.py`): 0 BUSI↔BUS-BRA near-duplicate pairs (minimum dHash Hamming distance 8, maximum 32×32 correlation 0.923). This supports, but does not prove, that BUSI-trained generators are disjoint from BUS-BRA. The split is therefore **not** described as "leakage-free". Within BUSI, near-duplicates are grouped but not removed.

## 4. Verified v2.1 baselines (recomputed, not copied)

These were recomputed from the 25 `busbra_per_image.csv` files (`research_credibility_audit/evidence/scripts/verify_v21.py`). The maximum difference from `all_runs.csv` is 2.2e-16. BUS-BRA lesion-image Dice, mean ± SD over the 5 fold models (seed 42):

| Model | BUS-BRA Dice | Patient-level Dice | Det. IoU ≥ 0.5 | BUSI normal FP > 1 % |
|---|---|---|---|---|
| Swin (vanilla) | 69.2 ± 1.8 | 69.7 | 70.0 | 28.2 |
| Swin-MoE | 68.8 ± 3.7 | 69.2 | 67.7 | 30.1 |
| U-Net | 60.3 ± 5.4 | 60.5 | 59.3 | 27.0 |
| Attention U-Net | 57.7 ± 5.3 | 58.3 | 57.6 | 27.4 |
| ResNet50-U-Net | 57.6 ± 6.0 | 58.0 | 58.7 | 23.1 |

All five numbers in the request (69.2 ± 1.8, 68.8 ± 3.7, 60.3 ± 5.4, 57.7 ± 5.3, 57.6 ± 6.0) match. Nadeau–Bengio-corrected pairwise tests: smallest Holm-adjusted p = 0.160. **No pairwise difference among the baselines is statistically established.** `sam_research/report.py --baselines` recomputes the first column again from the per-image CSVs.

What the baselines "knew" at inference: **the image only** (fully automatic). Their training saw BUSI labels from the training folds. They are therefore directly comparable only with **Exp 2 (automatic)** and **Exp 3 (predicted box)**, **never with Exp 1 (oracle box)**.

## 5. What already exists for SAM-family work

| Searched for | Found |
|---|---|
| SAM / MedSAM / SAM 2 / SAM 3 code, configs, notebooks, results | **None** in the repository (also confirmed by the credibility audit: "SAM family 0/4") |
| Prompt generation, box utilities | None |
| Foundation-model checkpoints | None (no `.pth`/`.pt` tracked; `*.pth` is git-ignored) |

## 6. Constraints that shape the design

1. **No local GPU** (local torch 2.9.1+cpu). Model inference runs only on the user's Kaggle T4 (Kaggle: torch 2.10.0+cu128, Python 3.12). Locally only CPU unit tests and the weight-free box-fill references run.
2. **Exp 3 needs a box generator trained without test data.** The cleanest option is the *original* v2.1 Swin `best_model.pth` of each fold (Kaggle Output of the v2.1 run). Fallback: retrain with `protocol_v2/train.py` and the same config. That will not reproduce the original bit-for-bit, because the augmentations are unseeded (`PROTOCOL_V2_1_ADDENDUM.md`), so the generator's own metrics must then be reported next to the v2.1 numbers.
3. **No BUSI pixels in the public repository.** Predicted masks and figures with BUSI images stay local (`sam_research/.gitignore`). Only BUS-BRA figures may be shared, with the BUS-BRA citation.
4. **Do not modify** `protocol_v2/`, `splits/`, configs or any v2.1 result. The SAM package only imports from them.
5. **Pushing is blocked** until the leaked credentials are revoked. The Kaggle notebook therefore supports `CODE_DIR` (the repository uploaded as a private Kaggle dataset) as well as `git clone`.

## 7. Supervisor questions raised by this audit (not silently assumed)

1. BUS-BRA has been inspected. Should a third, never-inspected external set (e.g. BUS-UCLM, UDIAT/Dataset B, licence permitting) be reserved as the confirmatory test, with BUS-BRA demoted to development-external?
2. Is per-fold BUSI reporting (zero-shot models scored on each v1 test fold) the comparison the supervisor wants? Or all 780 images at once? Both are produced.
3. Fine-tuning SAM-family models on BUSI training folds is in scope of the request but outside the T4 budget for the large variants. Should it be limited to MedSAM / SAM ViT-B / SAM 2.1-small decoder-only fine-tuning (see `SAM_NEXT_STEPS.md`)?
