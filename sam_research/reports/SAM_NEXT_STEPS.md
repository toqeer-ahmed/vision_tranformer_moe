# SAM research — next steps

In order. "You" = Toqeer. Nothing below has been done unless it says so.

## A. Blocking (only you can do these)

1. ~~Revoke the leaked GitHub token and the SSH key~~ — **done 2026-12-12** (reported by Toqeer). The code is now pushed, and the notebook clones it from GitHub.
2. **MedSAM checkpoint:** download `medsam_vit_b.pth` from the Google Drive folder linked in the MedSAM README. Attach it as a private Kaggle dataset named `medsam-vit-b`.
3. **SAM 3 access:** request access at huggingface.co/facebook/sam3 with your own account. Once it is granted, add a Kaggle Secret `HF_TOKEN`. If access is refused or slow, SAM 3 is reported as NOT RUN. Nothing is substituted for it.
4. **Exp 3 generator:** open the Kaggle notebook version that produced `protocol_v2_1_runs` and check that its Output still holds `swin_vanilla/fold{0-4}_seed42/best_model.pth`. If it does, attach that Output and set `GENERATOR_RUNS`. If it does not, see C2.

## B. Kaggle runs (in this order)

1. ~~Pilot~~ — **done 2026-12-13** (38 min; see `SAM_RESULTS_REPORT.md` §4). Original instructions kept for reference: **Pilot** (`MODE = "pilot"`, about 20–40 min, one T4 session). Send back `sam_results_pilot.zip` and the `feasibility_pilot.csv` it prints. Check that:
   - no model is listed `FAILED` in `run_log_pilot.json`;
   - peak memory is < 15 GiB;
   - the BUS-BRA `patient_id` values are case numbers, not image IDs.
2. **Full matrix — adopted plan (2026-12-13, protocol §10).** Set `MODE = "full"` and `SESSION`. Run each with **Save Version → Save & Run All**, so the Output is kept.
   - **Session 1** (`SESSION = 1`, ~5–6 h): Exp 1 for all models (MedSAM / SAM 3 if attached).
   - **Session 2** (`SESSION = 2`, ~7.5 h): Exp 2 for SAM ViT-H (+ SAM 3 text). Attach session 1's Output; set `RESUME_FROM` to it.
   - **Session 3** (`SESSION = 3`, ~4.5 h + Exp 3): Exp 2 for SAM 2.1-L. Plus Exp 3 for all models if `GENERATOR_RUNS` is set. Attach session 2's Output as `RESUME_FROM`.
   - If a session stops at `TIME_BUDGET_H`, rerun the same `SESSION` with `RESUME_FROM` pointing at it. Finished runs are skipped.
   - Total ≈ 19 T4-hours, within Kaggle's 30 h weekly quota. Exp 2 for SAM ViT-B/L and SAM 2.1 tiny/small/base+ comes from the pilot only (exploratory).
3. Return `sam_results_full.zip`. The results report and the failure analysis are then filled in from the per-image CSVs, and every number is recomputed.

## C. Decisions needed (supervisor)

1. Is BUS-BRA demoted to "development-external", with a never-inspected external set reserved for confirmation (e.g. BUS-UCLM, UDIAT; licences to check)?
2. If the v2.1 checkpoints are gone: either retrain the Swin generator, which costs about 30 GPU-min but will not be bit-identical (unseeded augmentation), and report its own metrics next to v2.1; or drop Exp 3 BUSI and keep Exp 3 BUS-BRA only.
4. **Exp 2 scope (amended 2026-12-13):** confirm that reporting Exp 2 at full size only for SAM ViT-H and SAM 2.1-L (others pilot-only) is acceptable. The alternative is about 32 T4-hours, i.e. more than one week of quota.
3. Fine-tuning scope (protocol amendment required before any training). Feasible on a T4: decoder-only or LoRA fine-tuning of MedSAM / SAM ViT-B / SAM 2.1-small on BUSI training folds, with the same 5-fold split, inner-validation selection and BUS-BRA evaluated once. Full fine-tuning of ViT-H / SAM 2.1-L / SAM 3 is not realistic on a T4.

## D. Analysis after the full results

1. Fill in the results report:
   - the Exp 1, 2 and 3 tables (separately);
   - margin sensitivity;
   - prompt sensitivity (SAM 3);
   - the generator-alone table;
   - the primary analysis (`stats.py`).
2. Fill in the failure analysis:
   - category counts per model;
   - an overlap analysis (are failures shared across models, i.e. hard images, or model-specific?);
   - device-wise BUS-BRA breakdown (`bus_data.csv` has the device);
   - lesion-size strata;
   - benign vs malignant.
3. Make figures: the same 8 BUS-BRA cases across models (worst / disagreement / median). BUSI figures stay private.
4. Update `SAM_SUPERVISOR_PROGRESS_REPORT.md` with measured numbers. No claim of superiority is made without the §7 test.

## E. Later (not in the current protocol)

- MedSAM2, MedSAM-3 (if official checkpoints become available, after a licence check), and point prompts.
- SAM 3.1, if Meta releases an image API.
- A detector (e.g. YOLO-style trained on BUSI training folds) as an alternative Exp 3 box source.
