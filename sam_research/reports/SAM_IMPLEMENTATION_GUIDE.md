# SAM research — implementation guide

## 1. Layout

```
sam_research/
  __init__.py          version; disables albumentations' network version check
  data.py              SegDataset: native-resolution RGB + OR-merged mask, labels, BUS-BRA case IDs
  prompts.py           GT/pred mask -> per-component XYXY boxes, margins, coordinate transforms
  models.py            adapters: BoxFill (reference), SAMv1, MedSAM, SAM2 (2.1), SAM3
  postprocess.py       rule R1 for automatic candidates, SAM 3 instance thresholds, oracle selection
  evaluation.py        per-image metrics (extends protocol_v2.metrics) and aggregation with CIs
  run.py               one model x one condition x one dataset -> masks, per_image.csv, summary, metadata
  box_generator.py     Exp 3: v2.1 checkpoints -> predicted masks + generator's own metrics
  report.py            separate tables per experiment, failure categories, v2.1 baselines recomputed
  stats.py             pre-declared primary analysis (Exp 3 vs generator, Holm, TOST)
  visualization.py     same cases across models (worst / best / median / disagreement)
  configs/models/*.yaml  one file per model (official checkpoint URL, variant)
  notebooks/build_notebook.py -> SAM_Family_Kaggle_T4.ipynb
  tests/test_sam_research.py  31 CPU tests (no weights)
  reports/             the SAM_*.md documents
  results/             local outputs (masks/PNGs git-ignored)
```

Nothing under `protocol_v2/`, `splits/`, `configs/` or earlier results is modified. They are imported only.

## 2. Coordinate and mask conventions (tested)

- Boxes are **XYXY floats in original-image pixels**: x is the column, y is the row, and `x1`/`y1` are exclusive edges. A single pixel at (r, c) has box `[c, r, c+1, r+1]` (`test_single_pixel_box_is_exclusive`, `test_box_orientation_xy_not_rc`).
- **SAM / SAM 2.1:** passed as-is (`predict(box=…)`. Both repositories map original pixels to the 1024 frame internally).
- **MedSAM:** `to_scaled(box, hw, 1024)`, exactly as `box_np / [W, H, W, H] * 1024` in `MedSAM_Inference.py`.
- **SAM 3:** `to_norm_cxcywh` (normalised centre-size, as `add_geometric_prompt` documents). The round-trip is tested.
- Components use 8-connectivity with a minimum of 16 px. Ignored components are counted per image (`n_ignored_components`).
- Predictions are boolean H × W at native size. A shape mismatch with the ground truth raises an error (`image_record`).

## 3. Running locally (CPU only: tests and box-fill references)

```powershell
python -m pytest sam_research/tests -q -p no:cacheprovider
```

```powershell
python -m sam_research.run --model_cfg sam_research/configs/models/boxfill_box.yaml --condition oracle --dataset busi --data_dir datasets/extracted_busi/Dataset_BUSI_with_GT --split_file splits/busi_5fold_v1.json --out sam_research/results/runs_local --no_masks
```

```powershell
python -m sam_research.report --runs sam_research/results/runs_local --out sam_research/results/tables_local --baselines "<path to protocol_v2_1_runs>"
```

SAM-family models are **never** run locally (there is no GPU, and checkpoints are not downloaded locally).

## 4. Running on Kaggle (T4)

1. Make the code available to Kaggle, either way:
   - **push** to GitHub and set `REPO_REF`. This is blocked until the leaked token and SSH key are revoked;
   - **or** upload the repository folder as a *private* Kaggle dataset and set `CODE_DIR`. Exclude `datasets/`, `askpass.bat`, `temp_key` and `.git`.
2. Open `sam_research/notebooks/SAM_Family_Kaggle_T4.ipynb` on Kaggle, with Accelerator GPU T4 x1 and Internet on.
3. Attach BUSI, BUS-BRA and, optionally:
   - `medsam-vit-b` (the user's own download of `medsam_vit_b.pth`);
   - the v2.1 notebook Output with `best_model.pth` (for Exp 3).
4. *SAM 3 only:* add the Kaggle Secret `HF_TOKEN` yourself after Meta grants access on Hugging Face.
5. Run with `MODE = "pilot"`. Read the feasibility table (cell 10), and confirm that no model failed and every peak is below 15 GiB.
6. Set `MODE = "full"` and run. If the 11 h budget stops it, use *Save Version*, then set `RESUME_FROM` to that output and run again.
7. Download `sam_results_full.zip` (CSV/JSON, BUS-BRA figures). `sam_masks_full_PRIVATE.zip` holds the predicted masks: keep it private, because it contains BUSI-derived images.

## 5. Outputs

Each run writes to `<out>/<model>/<condition>/<dataset>/`:
- `run_metadata.json`, containing:
  - model info, config, checkpoint source;
  - condition, ID count;
  - margins, prompts;
  - timing per image (embedding vs prompting), peak GPU memory;
  - git commit, environment, UTC time;
  - summaries;
- `<variant>/per_image.csv`: one row per image (ID, label, patient ID, fold, TP/FP/FN/TN, all metrics, prompt counts);
- `<variant>/summary.json`: the full aggregate with CIs;
- `<variant>/masks/<id>.png`: predicted mask, 0/255, native size.

Variants:
- Exp 1: `margin00`, `margin05`, `margin10`, `margin20`; SAM 3 also has `*_top1_any_score`.
- Exp 2: `amg_rule_r1` and `_oracle_selection_upper_bound/amg_best_by_gt`; SAM 3 has `text_<prompt>_union` and `text_<prompt>_top1`.
- Exp 3: `margin05` on BUSI; `genfold{k}_margin05` on BUS-BRA.

The notebook also records provenance in `code_versions.json` (this repository's commit and each third-party repository's commit) and `checkpoints.json` (sha256 and size of every checkpoint).

## 6. Adding a model

Write an adapter in `models.py` with `set_image`, `predict_box` and/or `candidates`/`text_instances`, and a `supports` set. Register it in `REGISTRY` and add `configs/models/<name>.yaml`. The prompting, evaluation, reporting and tests are shared.

## 7. Known limitations of the implementation

- The SAM-family adapters are written against the official APIs read on 2026-12-12 but **have not yet executed on a GPU**. The pilot is the first real test. The CPU tests use a fake model for the pipeline and check the coordinate maths separately.
- SAM 3 on a T4 (sm_75, no bf16, no TF32) is unverified.
- The SAM 2.1 CUDA post-processing extension is skipped (`SAM2_BUILD_CUDA=0`, an official option), so small holes are not removed.
