# Protocol v2.1 results: 5 models × 5 folds, BUSI → BUS-BRA

Date: 2026-12-12. This is the primary result set under protocol v2.1. The v2.0 sweep (selection on `img_dice_all`) is kept as a sensitivity analysis only. See `protocol_v2/AMENDMENT_v2.1_selection_metric.md`, which was committed in `88627a7` before any v2.0 test-fold or BUS-BRA result was opened.

The protocol is frozen from this point on. Any further change made after seeing these test numbers would amount to tuning on the test set, so it would have to be reported as exploratory.

## 1. Provenance

| Item | Value |
|---|---|
| Runs | 25: swin_vanilla, swin_standard_moe, unet, attention_unet, resnet50_unet × folds 0–4 × seed 42 |
| Code | commit `a79ef0e`, no uncommitted changes in any run, no smoke runs, protocol 2.1.0 |
| Selection | `img_dice_lesion` on the inner validation fold, patience 10, at most 50 epochs |
| Hardware | Kaggle Tesla T4, torch 2.10.0+cu128; 192 GPU-minutes in total |
| Split | `splits/busi_5fold_v1.json`, sha256 `2d434d7b91d6…`, file-list sha256 `9be1928bfbbb…` |
| Split sizes (train / val / test) | f0 547/75/158, f1 542/73/165, f2 556/73/151, f3 546/80/154, f4 551/77/152 |

The split file committed here is the one these runs used. The v2.0 sweep used a file with the same folds, samples and duplicate groups. Its sha256 (`b8052deaab…`) differs only because the hash covers the `created_utc` field. Future runs should reuse the committed file rather than regenerate it.

The only config difference between the v2.0 and v2.1 runs is `training.selection_metric` (`img_dice_all` → `img_dice_lesion`).

## 2. Integrity checks

- For every model, the five test folds together cover all 780 BUSI images, each exactly once. Every run has 1,875 unique BUS-BRA rows.
- Every `metrics.json` was recomputed from the per-image CSVs; the largest difference is 2.2e-16.
- In all 25 runs, `best_epoch` and `best_val_score` equal the argmax of `val_img_dice_lesion` in `history.csv`.
- The split was verified against a local copy of BUSI (780 images, 798 masks).

## 3. Results

Values are mean ± SD over 5 folds, in percent. Dice is per image at native resolution.

| Model | BUSI Dice (all imgs) | BUSI Dice (lesion imgs) | BUSI pooled FG Dice | BUSI normal-image FP rate | BUS-BRA Dice | BUS-BRA IoU | BUS-BRA recall | BUS-BRA precision | BUS-BRA detection |
|---|---|---|---|---|---|---|---|---|---|
| Swin | 70.7 ± 3.9 | 72.3 ± 2.6 | 76.6 ± 3.0 | 37.1 ± 10.0 | **69.2 ± 1.8** | 57.3 ± 1.5 | 81.3 ± 4.0 | 67.9 ± 2.7 | 94.8 ± 2.4 |
| Swin-MoE | 68.7 ± 5.4 | 71.2 ± 4.0 | 75.1 ± 4.3 | 42.9 ± 13.5 | **68.8 ± 3.7** | 56.5 ± 3.7 | 82.0 ± 3.3 | 65.9 ± 3.7 | 96.3 ± 1.4 |
| U-Net | 67.1 ± 4.0 | 70.1 ± 3.4 | 71.0 ± 5.9 | 46.7 ± 16.5 | 60.3 ± 5.4 | 50.4 ± 4.4 | 66.6 ± 9.0 | 74.0 ± 5.6 | 86.1 ± 6.1 |
| Attention U-Net | 68.5 ± 3.3 | 70.6 ± 2.1 | 72.6 ± 3.4 | 41.6 ± 13.8 | 57.7 ± 5.3 | 48.8 ± 4.3 | 61.2 ± 7.8 | 78.5 ± 3.4 | 81.5 ± 6.4 |
| ResNet-50 U-Net | **73.4 ± 4.0** | **74.0 ± 3.3** | 74.7 ± 4.4 | 30.1 ± 15.1 | 57.6 ± 6.0 | 49.2 ± 5.3 | 63.0 ± 8.5 | 78.1 ± 3.5 | 76.4 ± 7.0 |

Definitions:
- BUS-BRA has no normal images, so its "all" and "lesion" Dice are the same.
- Detection means the prediction overlaps the lesion.
- Normal-image FP rate is the share of BUSI normal images where any lesion pixel is predicted.

Further per-image observations:
- **BUS-BRA images with Dice < 0.1** (pooled over folds): Swin 6.8%, Swin-MoE 5.6%, U-Net 17.6%, Attention U-Net 22.5%, ResNet-50 U-Net 25.7%.
- **BUS-BRA median predicted/true area ratio:** Swin 1.25, Swin-MoE 1.27, U-Net 1.01, Attention U-Net 0.90, ResNet-50 U-Net 0.96.

## 4. Paired comparisons

These are fold-paired t-tests with n = 5. Holm correction runs over the 10 model pairs within each endpoint. "Wins" counts the folds, out of 5, where the first model is better.

### BUS-BRA lesion Dice

| Pair | Δ (pp) | 95% CI | p | Holm | Wins |
|---|---|---|---|---|---|
| Swin − Swin-MoE | +0.47 | −4.54 to +5.49 | 0.806 | 1.000 | 1 |
| Swin − U-Net | +8.91 | +0.74 to +17.07 | 0.039 | 0.198 | 5 |
| Swin − Attention U-Net | +11.49 | +3.90 to +19.07 | 0.014 | 0.103 | 5 |
| Swin − ResNet-50 U-Net | +11.65 | +4.09 to +19.21 | 0.013 | 0.103 | 5 |
| Swin-MoE − U-Net | +8.43 | +4.44 to +12.43 | 0.004 | **0.039** | 5 |
| Swin-MoE − Attention U-Net | +11.01 | +5.93 to +16.10 | 0.004 | **0.039** | 5 |
| Swin-MoE − ResNet-50 U-Net | +11.18 | +1.46 to +20.89 | 0.033 | 0.198 | 5 |
| U-Net − Attention U-Net | +2.58 | −2.84 to +8.00 | 0.257 | 1.000 | 4 |
| U-Net − ResNet-50 U-Net | +2.74 | −8.89 to +14.38 | 0.549 | 1.000 | 3 |
| Attention U-Net − ResNet-50 U-Net | +0.16 | −11.29 to +11.62 | 0.970 | 1.000 | 3 |

### BUSI test endpoints

**Dice over all images.** Two pairs survive Holm correction:
- ResNet-50 U-Net beats Swin-MoE by 4.67 pp (Holm 0.026, 5/5 folds).
- ResNet-50 U-Net beats Attention U-Net by 4.92 pp (Holm 0.026, 5/5 folds).
- Swin vs ResNet-50 U-Net is −2.73 pp (Holm 0.379).
- Swin vs Swin-MoE is +1.95 pp (Holm 0.740).

**Dice over lesion images.** No pair survives Holm correction (smallest Holm-adjusted p = 0.44).

## 5. Conclusions the evidence supports

1. **Swin-MoE is not better than dense Swin, either in-domain or zero-shot.** The v2.0 sweep had suggested MoE was better and more stable on BUS-BRA. That came from the selection rule: under v2.0, Swin folds 3 and 4 kept checkpoints from epochs 2 and 9. Under v2.1 those folds rose from 43.1 to 69.4 and from 50.0 to 69.6 BUS-BRA Dice, and Swin's fold-to-fold SD fell from 11.6 to 1.8 pp.
2. **Both Swin models beat all three CNNs on BUS-BRA by 8–12 pp, in 5 of 5 folds.** After correction, only Swin-MoE vs U-Net and Swin-MoE vs Attention U-Net are significant. With five folds the result is consistent but underpowered.
   - The CNNs mostly fail by missing lesions: lower recall, lower detection, and 3–4× more near-zero-Dice images. Their precision is actually higher.
   - The transformers over-segment slightly: median area ratio about 1.25.
3. **In-domain, ResNet-50 U-Net is best, but the margins are small.** It also loses the most out of domain: about −16 pp in lesion Dice from BUSI to BUS-BRA, against about −3 pp for Swin. BUSI test rank does not predict BUS-BRA rank (Spearman ρ = 0.27 over 25 runs, p = 0.19).

## 6. Limitations

- **Pretraining is confounded with architecture.** Swin and ResNet-50 U-Net start from ImageNet weights; U-Net and Attention U-Net train from scratch. ResNet-50 U-Net is pretrained and still weak on BUS-BRA, which argues against pretraining being the whole explanation. The control is `configs/protocol_v2/resnet50_unet_scratch.yaml`, which has not been run.
- **v2.1 selection costs specificity on normal images.** v2.1 selection ignores normal images. Compared with v2.0, the normal-image FP rate rose for every model:

  | Model | v2.0 | v2.1 |
  |---|---|---|
  | Swin | 22.7% | 37.1% |
  | Swin-MoE | 35.7% | 42.9% |
  | U-Net | 25.8% | 46.7% |
  | Attention U-Net | 30.3% | 41.6% |
  | ResNet-50 U-Net | 22.0% | 30.1% |

  This must be reported as a separate endpoint.
- **Checkpoint selection is noisy.** Validation lesion Dice does not predict BUS-BRA Dice (ρ = −0.09). Each validation fold has about 60 lesion images.
  - The selection rule alone changed single-run BUS-BRA Dice by as much as +37.2 pp (U-Net fold 4).
  - Mean v2.1 − v2.0 change in BUS-BRA lesion Dice: Swin +10.5, U-Net +16.0, Attention U-Net +3.8, Swin-MoE +1.1, ResNet-50 U-Net +0.7 pp.
- **Some runs may be under-trained.** Five runs reached the 50-epoch cap without early stopping (Swin f1; U-Net f1, f2, f4; Attention U-Net f1). U-Net f4 and Attention U-Net f1 peaked at epoch 48, so the scratch CNNs may be slightly under-trained.
- **One seed per fold.** The fold SDs mix split variance with training noise.
- **Near-duplicates and image-level tests.** The split groups near-duplicates (104 groups, 229 images), but 8 groups mix classes. Image-level tests treat images as independent, which they are not within a group. Use fold-level tests for inference.

## 7. Reproducing this table

The raw outputs are in `protocol_v2_1_runs_results.zip` (not in the repo): one folder per run, each holding `metrics.json`, `run_metadata.json`, `history.csv`, the per-image CSVs and `config_resolved.yaml`. To reproduce:

1. Run `notebooks/Protocol_v2_Kaggle_T4.ipynb` at commit `a79ef0e` or later.
2. Leave the settings at their defaults. It picks up `splits/busi_5fold_v1.json` from the repo.
3. Recompute every number in this report from the per-image CSVs.
