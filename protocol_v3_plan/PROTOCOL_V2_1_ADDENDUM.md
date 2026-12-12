# Protocol v2.1 — dated addendum

**Date:** 2026-12-12
**Applies to:** `results/protocol_v2_1/PROTOCOL_V2_1_RESULTS.md` (commit `f73bbbf`) and `results/protocol_v2_1/V21_INDEPENDENT_FINAL_AUDIT.md` (commit `c3cff75`).
**Status:** this addendum adds context and limitations. It changes **no** v2.1 number, run, configuration, split or selection rule. The original documents are left as committed. Where the two disagree, this addendum and its sources take precedence for interpretation.

**Frozen record**
- **Code:** all 25 v2.1 runs record git commit `a79ef0edb8fba7fddfb38111f57d60f0e9896357` with `dirty: false` (`run_metadata.json`).
- **Split:** the runs record split SHA-256 `2d434d7b…fd05a1`. That equals the SHA-256 of `splits/busi_5fold_v1.json`, which was committed later, in `f73bbbf`.

**Sources for every item below**
- `protocol_v3_plan/V2_1_AUDIT_CORRECTIONS.md`: items A1–A14 and B1–B7, with replacement wording;
- `V21_INDEPENDENT_FINAL_AUDIT.md`;
- the evidence in `protocol_v3_plan/evidence/`.

No new training or evaluation was run for this addendum.

---

## 1. Unseeded augmentation and remaining nondeterminism

- **Augmentation was not seeded.** With albumentations 2.0.8, the `Compose` pipeline uses its own random generator. It ignores the NumPy, `random` and torch seeds that the trainer sets, and `get_transforms` passes no seed.

  A CPU check with the real `protocol_v2` code (`evidence/scripts/aug_rng_check.py`, output in `evidence/model_prototype/aug_rng_check_output.txt`) found:
  - with the same seed and the same image order, augmentations differ between runs;
  - both DataLoader workers draw the same augmentation stream;
  - that stream repeats each epoch.
- **GPU kernels were not deterministic.** The `deterministic: true` setting only sets cuDNN flags. `torch.use_deterministic_algorithms(True)` is never called, so non-deterministic CUDA kernels remain possible. This was not measured separately.
- **Consequences**
  - Individual v2.1 runs cannot be reproduced exactly. Same-epoch v2.0/v2.1 pairs differ by up to about 8 pp.
  - The v2.0 → v2.1 change cannot be attributed to the selection rule alone.
  - All arms shared the same pipeline, so the defect applies to every model.
- **Correction to the audit.** The audit attributed run-to-run divergence to GPU nondeterminism alone. That attribution is withdrawn: unseeded augmentation is a confirmed cause, and GPU nondeterminism is a plausible one (B1).

## 2. Remaining duplicate leakage

- **Leakage remains under a stricter rule.** The v1 split groups near-duplicates at dHash Hamming ≤ 2. Under dHash ≤ 6 or thumbnail correlation ≥ 0.98, 89 of 780 test images (11.4%) still have a near-identical copy in the same fold's training or validation data.
- **Visual confirmation.** The 60 closest pairs were confirmed visually.
- **Clean-subset sensitivity.** Removing leaked images raises mean lesion Dice by +0.3 to +0.7 pp. The model ranking does not change. Leaked lesion images scored **lower** than clean ones.
- **Rule limits.** Even the stricter rule misses same-lesion series (e.g. malignant (3)–(9)), so it is necessary but not sufficient (B3).
- **Conflicting labels and masks**
  - Eight same-scan groups carry conflicting class labels.
  - Normal (1) and normal (34) are copies of annotated benign images. This accounts for about 1.5 pp of the normal-image false-positive rate of models that "detect" those lesions.
  - Of 156 linked pairs where both copies are annotated, 23 have mask IoU < 0.5 (B4).

## 3. Decoder architecture confound

- **The comparison is not transformer vs CNN in general.** Both Swin models decode one 7 × 7 feature map from the last stage: a 3 × 3 and 1 × 1 conv head, then 32× bilinear upsampling, with no skip connections. All three CNNs are U-Nets with multi-scale skip connections. The v2.1 contrast is therefore *Swin encoder + single-scale head* versus *CNN encoder + skip decoder* (A5; audit register, unnumbered row; recorded here as **D13**).
- **The encoder and decoder effects cannot be separated** with v2.1 data. Protocol v3 proposes the decoder-swapped controls (`DECODER_MATCHED_EXPERIMENT_PLAN.md`).

## 4. Pretraining differences

- **Which arms were pretrained.** Swin, Swin-MoE and ResNet-50 U-Net start from ImageNet weights (`pretrained: true` in their configs). Swin-MoE has warm-initialised experts (`warm_init: true`). U-Net and Attention U-Net train from scratch.
- **Pretraining is therefore partly confounded with architecture.**
- **What the data suggest.** ResNet-50 U-Net is pretrained and still the weakest on BUS-BRA. That argues against pretraining being the *whole* explanation, but it does not measure the effect of pretraining.
- **The control was not run.** The control config `configs/protocol_v2/resnet50_unet_scratch.yaml` exists but has not been run. Swin was never trained from scratch.

## 5. Statistical limitations from dependent folds

- **Folds are not independent.** Cross-validation folds share most of their training data. Fold-paired t-tests that treat the five folds as independent therefore understate uncertainty.
- **Corrected tests.** With the Nadeau–Bengio corrected t-test, no between-model contrast is significant after Holm correction. The smallest Holm-adjusted p is 0.181. Holm across all 30 tests gives 0.079 at the smallest. With n = 5 folds, the smallest attainable exact sign-flip p is 0.0625 (A1).
- **Corrected wording.** The "Holm" significance marks in the results report (0.039, 0.026) come from the naive test and should not be read as confirmatory. The defensible statement is: both Swin models score higher than all three CNNs on BUS-BRA in 5 of 5 folds (+8.4 to +11.7 pp). The result is consistent, but it is not statistically confirmed once fold dependence is accounted for.
- **One seed per fold.** Training-run variance cannot be separated from split variance.
- **Low power.** From the v2.1 fold spread with the corrected test, the 80%-power minimum detectable BUS-BRA difference is about 16 pp for Swin vs ResNet-50 U-Net and about 10 pp for Swin vs Swin-MoE (B5).
- **Other reporting corrections**
  - Precision is averaged only over images with a non-empty prediction (A7).
  - "Detection" means TP > 0 only (A9).
  - The model-level BUSI–BUS-BRA rank correlation rests on n = 5 (A6).

## 6. Limits of the Swin vs Swin-MoE interpretation

- **Fold-level results.** On BUS-BRA, Swin-MoE beats dense Swin in 4 of 5 folds. The +0.47 pp mean in favour of Swin comes from a single fold (+7.58 pp). The other four folds are −0.84, −0.95, −0.90 and −2.52 pp, so the mean and the median have opposite signs.
- **Equivalence is not shown.** A TOST at ±3 pp fails (p ≈ 0.12). The Nadeau–Bengio 90% CI is −5.5 to +6.5 pp.
- **Corrected wording.** The supported statement is *"no evidence of a difference; differences larger than about ±5–6 pp are unlikely; equivalence within ±3 pp is not shown"*. "Not better" and "equivalent" (commit message `f73bbbf`) overstate this (A2).
- **The comparison is not capacity-matched.** Swin-MoE has 81.1 M parameters against Swin's 29.3 M. A null result says nothing about MoE at matched capacity.

## 7. Other corrections

Minor wording corrections A10–A12 and B6–B7 are listed with replacement text in `V2_1_AUDIT_CORRECTIONS.md`. B6 is the register numbering: D1–D12 plus the unnumbered decoder row, recorded here as D13.

## 8. What this addendum does not do

- It does not re-run, re-select or re-score any v2.1 run.
- It does not change the v1 split or the frozen code. v2.1 remains the primary v2 analysis and v2.0 the sensitivity analysis.
- It does not add results that do not already exist in the sources above. The no-training re-analyses listed in `V2_1_AUDIT_CORRECTIONS.md` Part C(2) are not reproduced here beyond the figures quoted from the audit.
