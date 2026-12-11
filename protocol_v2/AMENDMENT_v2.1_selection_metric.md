# Protocol amendment v2.1: checkpoint selection metric

**Status:** applied on 2026-12-12 in `configs/protocol_v2/base.yaml`, with `PROTOCOL_VERSION` 2.1.0. The amendment
itself was committed in `88627a7` before any test-fold or BUS-BRA result was opened.
**Decided:** 2026-12-12, from **validation histories only**. This was written and committed
**before** any BUSI test-fold or BUS-BRA result of the first v2.0 sweep was opened.

## Evidence (validation data only)

Source: the first full v2.0 sweep, 25 runs (5 models × 5 folds, seed 42), commit `e4448cd`,
split sha256 `b8052deaab…`, on a Tesla T4.

The v2.0 selection metric was `img_dice_all`: per-image Dice averaged over **all** validation
images, including 13–16 normal images per fold.

- **Normal images score all-or-nothing.** A normal image scores Dice 1 if the prediction is
  completely empty and 0 if even one pixel is predicted as lesion. Each normal image therefore
  moves the score by about 1/75.
- **That flip dominates the metric.** Per run, the false-positive rate on empty validation
  images ranged from 0 to between 0.59 and 1.00 across epochs. Checkpoint choice and early
  stopping were driven by this flip rather than by lesion segmentation quality.
- **Cost in lesion Dice.** Compared with the epoch of best validation lesion Dice, the chosen
  checkpoint lost on average 0.025 validation lesion Dice, and at most 0.095 (Swin fold 3,
  which selected epoch 2 of 12).
- **Early stopping cut training short.** In 5 of 25 runs, the best lesion-Dice epoch was the
  last epoch before early stopping fired.
- **The loss is uneven across models.** It was largest for Swin (folds 3 and 4) and smallest
  for Swin-MoE and ResNet-50 U-Net. The comparison between architectures is therefore biased.

## Amendment

| Setting | v2.0 | v2.1 |
|---|---|---|
| `training.selection_metric` | `img_dice_all` | `img_dice_lesion` (per-image Dice over validation images that contain a lesion) |

Everything else stays unchanged: patience 10, optimiser, schedule, loss, splits, metrics.

How false positives on normal images are handled after the change:
- they are still measured and reported (`empty_image_fp_rate`, `img_dice_all`) as secondary
  outcomes;
- they no longer decide which checkpoint is kept.

## Consequences for reporting
- The v2.0 sweep (`e4448cd`) is kept and reported as a sensitivity analysis. It is not deleted.
- The primary results come from a v2.1 re-run with identical folds and seeds.
- Every `run_metadata.json` records `selection_metric`, so it is always possible to tell
  which rule a result came from.
