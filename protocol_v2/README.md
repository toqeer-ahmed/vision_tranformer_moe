# Protocol v2

The corrected training and evaluation protocol for BUSI → BUS-BRA lesion segmentation. It
implements roadmap items I-1 to I-5 in `RESEARCH_ROADMAP_AND_PENDING_WORK.md`.

The old pipeline is **not modified**: `datasets/`, `training/`, `evaluation/`, `models/`,
`configs/<phase>/` and the old notebooks are unchanged. Phase 9B–12 results can therefore still be
reproduced with the code that produced them. Protocol v2 imports the model classes and the loss
from the old code and changes nothing else about them.

## What changed and why

| # | Problem found in the audit | Fix | File |
|---|---|---|---|
| 1 | Splits were rebuilt with `random_split` in every session, so the same seed gave different test sets for Swin/MoE, U-Net, Attention U-Net and ResNet-50 U-Net. | One frozen 5-fold split file, stratified by class, with near-duplicate images kept together. Every run checks the dataset on disk against the file's hash. | `splits.py` |
| 2 | 3-class heads on binary masks. The empty class moved validation mIoU by ±0.33, which drove early stopping and checkpoint choice. | 2-class heads. The checkpoint is chosen on per-image validation Dice over lesion images, at native resolution (v2.1; v2.0 used all images, see `AMENDMENT_v2.1_selection_metric.md`). | `models.py`, `train.py` |
| 3 | `glob(stem*)` took only the first mask, and `benign (1)*` also matched `benign (10)_mask.png`. | Exact name matching; all masks of an image are merged with a logical OR. Missing or orphan masks raise an error. | `files.py`, `data.py` |
| 4 | Metrics were pooled over all pixels at 224 px only. | Per-image Dice/IoU/precision/recall, HD95, detection rate and empty-image false-positive rate, plus the pooled metrics. All at native resolution, with a per-image CSV. | `metrics.py`, `evaluate.py` |
| 5 | No record of which code or data a run used. | `run_metadata.json`: git commit and dirty flag, split hash, parameter count, best epoch, environment, wall time. | `provenance.py`, `train.py` |

**Unchanged on purpose:**
- AdamW (lr 1e-4, weight decay 0.05), cosine schedule with T_max 50, batch 16, patience 10, 224 px input, AMP, augmentation.
- The loss: CE + FocalTversky(0.3, 0.7, 1.33) + 0.5·Sobel, where FocalTversky still averages over both classes.
- Architectures, apart from the output layer.

Differences from Phases 9B–12 therefore come from the protocol, not from new tuning.

## How to run (Kaggle, 1× T4)

Use `notebooks/Protocol_v2_Kaggle_T4.ipynb`:

1. **Push the code first.** The notebook clones the repository, so `protocol_v2/`, `configs/protocol_v2/`, `tests/protocol_v2/` and the notebook must be committed and pushed. Set `REPO_REF` to that branch or commit.
2. **Kaggle settings:**
   - Accelerator: GPU T4 (one GPU is used).
   - Internet: On (for the Swin and ResNet-50 weights).
   - Attach BUSI and BUS-BRA.
3. **First session:** the notebook creates `busi_5fold_v1.json`.
   - Download it from the Output tab.
   - Look at the listed near-duplicate groups and check they really are duplicates.
   - Commit the file as `splits/busi_5fold_v1.json`. All later sessions then use and verify this exact file.
4. **Check before the full sweep:** the training loop has **never been executed** (no local training, by design). Start with `MODELS = ["unet"]`, `FOLDS = [0]` and check:
   - `history.csv` looks sane;
   - the BUSI test fold has the expected size;
   - the BUS-BRA per-image CSV has 1,875 rows.
5. **Full sweep:** 5 models × 5 folds × 1 seed. The run is resumable:
   - finished runs are skipped;
   - after a 12-hour session ends, attach that session's output and set `RESUME_FROM`.

Running from a command line instead:

```
python -m protocol_v2.splits --data_dir <BUSI root> --out splits/busi_5fold_v1.json
python -m protocol_v2.train --config configs/protocol_v2/swin_vanilla.yaml --fold 0 --seed 42 \
    --set data.busi_dir=<BUSI root> "external=[{name: busbra, data_dir: <BUS-BRA root>}]"
python -m protocol_v2.evaluate --run_dir outputs/protocol_v2/swin_vanilla/fold0_seed42 \
    --data_dir <other dataset> --tag <name>
python tests/protocol_v2/test_protocol_v2.py -v
```

## Verification status (2026-12-11)

**Verified locally**
- 21 tests pass: `python tests/protocol_v2/test_protocol_v2.py`. They cover:
  - file discovery for the original BUSI layout and the flat BUS-BRA layout;
  - the `benign (1)` / `benign (10)` prefix bug;
  - merging multi-mask images;
  - splits: determinism, full partitioning, duplicates grouped, stratification, tamper detection, overwrite refusal;
  - metric values checked by hand, including empty-mask cases and HD95 of a 3-px shift;
  - scoring at native resolution;
  - config inheritance and the notebook's `--set` overrides;
  - a forward pass of all five models: 2-channel output at 224 px, with parameter counts equal to the old 3-class counts minus one output channel (U-Net 31,037,698; Attention U-Net 31,389,230; ResNet-50 U-Net 32,520,994; Swin 29,290,108; Swin-MoE 81,148,732).
- No model was trained and no weights were downloaded.

**Not verified yet**
- The training loop (`protocol_v2/train.py`, `run()`) has not been run end to end. Its first real execution will be on Kaggle.
- Split creation has only been tested on synthetic images. On real BUSI, the near-duplicate threshold (dHash Hamming distance ≤ 2) may group too few or too many images. The script stops if any group is larger than 2% of the data. Check the printed groups by eye.
- Run time per model on a T4 is unknown; `run_metadata.json` records the wall time.

## Amendments
- **v2.1 (2026-12-12):** checkpoint selection changed from `img_dice_all` to `img_dice_lesion`.
  - Reason: normal images score 0 or 1, and that flip drove selection.
  - The decision was based on validation data only.
  - Details: [AMENDMENT_v2.1_selection_metric.md](AMENDMENT_v2.1_selection_metric.md).
  - The v2.0 sweep (`e4448cd`) is kept as a sensitivity analysis.

## Reporting rules for results from this protocol
- The unit of replication is the **fold** (5 per model); add seeds within folds to measure seed variance.
- Compare models with paired tests across folds. All models share the same folds, so the pairing is real this time.
- The primary endpoints should be fixed **before** looking at results (roadmap I-7). Suggested:
  - BUSI test: per-image Dice over all images.
  - BUS-BRA: per-image Dice over lesion images.
  - Everything else is secondary.
- BUS-BRA is zero-shot only as long as nothing measured on it changes the protocol.
