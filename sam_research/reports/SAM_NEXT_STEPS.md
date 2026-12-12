# SAM research — next steps

In order. "You" = Toqeer. Nothing below has been done unless it says so.

## A. Blocking (only you can do these)

1. **Revoke the leaked GitHub token and the SSH key** (`askpass.bat`, `temp_key`, public via `ba5cb8b`). Until then, do not push. To give Kaggle the code, upload the repository as a *private* Kaggle dataset (without `datasets/`, `.git`, `askpass.bat`, `temp_key`) and set `CODE_DIR`.
2. **MedSAM checkpoint:** download `medsam_vit_b.pth` from the Google Drive folder linked in the MedSAM README. Attach it as a private Kaggle dataset named `medsam-vit-b`.
3. **SAM 3 access:** request access at huggingface.co/facebook/sam3 with your own account. Once it is granted, add a Kaggle Secret `HF_TOKEN`. If access is refused or slow, SAM 3 is reported as NOT RUN. Nothing is substituted for it.
4. **Exp 3 generator:** open the Kaggle notebook version that produced `protocol_v2_1_runs` and check that its Output still holds `swin_vanilla/fold{0-4}_seed42/best_model.pth`. If it does, attach that Output and set `GENERATOR_RUNS`. If it does not, see C2.

## B. Kaggle runs (in this order)

1. **Pilot** (`MODE = "pilot"`, about 20–40 min, one T4 session). Send back `sam_results_pilot.zip` and the `feasibility_pilot.csv` it prints. Check that:
   - no model is listed `FAILED` in `run_log_pilot.json`;
   - peak memory is < 15 GiB;
   - the BUS-BRA `patient_id` values are case numbers, not image IDs.
2. **Full matrix** (`MODE = "full"`). Expect 2–3 sessions; resume with `RESUME_FROM`. Suggested split:
   - session 1: Exp 1 for all models, plus Exp 3;
   - sessions 2–3: Exp 2 AMG (the dominant cost).
3. Return `sam_results_full.zip`. The results report and the failure analysis are then filled in from the per-image CSVs, and every number is recomputed.

## C. Decisions needed (supervisor)

1. Is BUS-BRA demoted to "development-external", with a never-inspected external set reserved for confirmation (e.g. BUS-UCLM, UDIAT; licences to check)?
2. If the v2.1 checkpoints are gone: either retrain the Swin generator, which costs about 30 GPU-min but will not be bit-identical (unseeded augmentation), and report its own metrics next to v2.1; or drop Exp 3 BUSI and keep Exp 3 BUS-BRA only.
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
