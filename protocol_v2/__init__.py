"""
Protocol v2: corrected training / evaluation protocol for BUSI -> BUS-BRA segmentation.

Why this package exists (see MASTER_RESEARCH_PROJECT_OVERVIEW.md, Section 9.2):
  * Splits were regenerated from file-system order in every Kaggle session, so models
    trained "with the same seed" saw different BUSI images. -> frozen split files.
  * Heads had 3 outputs while masks are binary; the empty class corrupted validation
    mIoU, early stopping and checkpoint selection. -> 2-class heads, foreground selection.
  * Only the first mask of multi-lesion BUSI images was used. -> union of all masks.
  * Metrics were pixel-pooled at 224 px only. -> per-image Dice/IoU, HD95, native resolution.
  * Runs did not record code / data provenance. -> run_metadata.json.

The legacy pipeline (datasets/medical_dataset.py, training/train_*.py) is left untouched so
that Phase 9B-12 results remain reproducible with the code that produced them.
"""

PROTOCOL_VERSION = "2.1.0"   # 2.1: checkpoint selection on lesion-image Dice
