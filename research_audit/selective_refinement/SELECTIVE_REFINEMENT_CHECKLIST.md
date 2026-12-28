# Selective refinement v1 — executable follow-up, 28 December 2026

Researcher: Toqeer Ahmed. Supervisor: Dr Khurram Jadoon.

## Evidence preserved
- [x] Reliability ZIP audited: 105 training runs, 3 seeds × 5 folds, 1,989,720 repeated metric rows.
- [x] BUSI → BUS-BRA and reverse transfer completed.
- [x] U-Net, Attention U-Net, ResNet-50 U-Net, DeepLabV3 tested.
- [x] SAM, MedSAM, SAM2.1, SAM3 box prompting tested across prior experiments.
- [x] BrEaST and BUS-UCLM external tests completed; all four cohorts are **previously inspected**.
- [x] Learned hard presence gate tested; it harms lesion detection in external domains.
- [x] Aggregate prior results and full audit preserved beside this checklist. Raw archives, dataset images, aliases/keys and checkpoints stay private on remote storage.

## Fixed exploratory protocol for the next GPU run

**Primary question:** Can a small, validation-only learned selector improve on the simple consistency fallback *without erasing a previously nonempty segmentation mask*?

- [x] Predefine two generators (Swin, DeepLabV3), two frozen refiners (SAM ViT-H, SAM2.1 Hiera-large), all 3 seeds and 5 original BUSI folds. Reuse the exact existing checkpoints and exact target candidate records.
- [x] Implement source validation reconstruction, original archive and checkpoint checksums, split/hash validation, matching source raw confusion counts, validation-only group partitions and a strict smoke gate.
- [x] Predefine primary decision: regularized linear regression of lesion Dice gain (refined minus raw), with seven label-free features: raw component confidence, raw/refined IoU, log area ratio, raw and refined foreground fractions, uncalibrated presence uncertainty and sigmoid score. Ground truth is used only to fit source lesion-quality outcomes and select thresholds on disjoint source validation groups.
- [x] Fit independently for every generator, refiner, seed and fold; no pooled folds/target rows. Hyperparameter ridge=10 fixed. Group-stratified hash partition of inner validation into alternating groups. Small group counts trigger exact consistency fallback. Earlier image checkpoints and presence classifier were selected on the entire inner validation, so this is not a fully independent calibration partition relative to backbone training.
- [x] Fixed policy threshold grid: −1, 0, .01, .02, .04, .08, .15, 2 and exact consistency. Select group-weighted lesion Dice subject to overlap detection no more than 1 pp below consistency and normal >1%-area FP no more than 3 pp higher on *selection groups*. No target tuning. These are exploratory constraints, not clinical safety or noninferiority margins.
- [x] Every refined candidate must pass the original consistency veto; otherwise retain raw. Never create a new empty mask. A raw-empty generator cannot be rescued by this box-only approach.
- [x] Ablations: raw, ungated SAM, consistency-only, prior heuristic gate, prior learned hard presence gate, selective ridge, selective ridge without presence features. Freeze all policies before opening any target score CSVs.
- [x] Review score: max of 1−raw confidence, 1−mask agreement, presence ambiguity, and predicted gain proximity to cutoff. Fixed review flag ≥0.80. This is a heuristic review priority, not calibrated clinical risk. Preserve every prediction and score every image; report retained/flagged subsets only as separate descriptive risk-coverage results. Presence-feature ablation applies to the selector, not the review flag.
- [x] Export comparison, per-seed, per-fold, image outputs, group paired deltas and cluster-bootstrap intervals (conditional on fitted models, not adjusted), overlap sensitivity, descriptive risk-coverage, validation feature records, policy parameters and checksums.
- [x] CPU tests of group isolation, no target-label decision leakage, exact fallback, paired records, mask-preservation and reporting. Actual archived replay checked for all four datasets with fixed fallback and matched the original consistency confusion counts (1,241,940 replay rows including controls). GPU inference **not tested here**.

## Execute on RTX A2000
- [ ] Keep original directory `~/breast_us/reliability_v1/full/` with `RETURN_reliability_full.zip`, `screened_busi.json`, `private_alias_key.txt`, `training/forward/.../best.pt`, history and complete.json. ZIP alone is not sufficient to reconstruct source validation masks.
- [ ] Pull the new repository files without resetting local changes. Open `notebooks/Selective_Refinement_Remote_GPU.ipynb` in your existing Python .venv kernel.
- [ ] Run all cells. Automatically verifies inputs and performs a source-only smoke (one fold, both SAMs) before full. Uses cached verified BUSI (download if absent) and pinned weights. No segmentation/classifier retraining or external inference. Full reconstructs 30 generator validation runs and 2,346 raw validation records, then both refiner candidates and replays 4 cohorts. Runtime depends on GPU/cache; no exact estimate guaranteed.
- [ ] If the source code hash, exact source prediction counts, package version or weights differ from the historical manifest, stop and share the log. Don't bypass the checking to get a score. Optional source-code drift override is only for inspected, documented exploratory use.
- [ ] Download `~/breast_us/selective_refinement_v1/full/RETURN_selective_refinement_full.zip` and send it for the next audit. Leave raw checkpoints and private cache on the GPU machine.
- [ ] Evaluate whether the learned selector improves over consistency, not merely raw. Review performance at every seed, detection, FP, coverage, model-specific failure. Report negative results if no useful gain.

## Before a Q1 submission (still pending)
- [ ] Reconcile historical dirty code/deterministic CUDA warnings and keep exact checkpoint/environment digests.
- [ ] Independent two-reviewer duplicate/label review, patient-level splits where available, public data license checks and foundation pretraining exposure audit.
- [ ] Targeted literature review to establish actual novelty of uncertainty-aware automatic SAM prompting; no novelty assertion yet.
- [ ] Reserve a genuinely new external cohort with normal and lesion cases; verify access/permissions and overlap before collecting any model scores. Current four cohorts are development/exploratory only.
- [ ] Agree endpoint, clinically motivated acceptable detection/FP trade-offs, sample size/power and inference plan with supervisor; reserve confirmatory comparisons.
- [ ] If needed, incorporate stronger multi-domain normal-inclusive development calibration and a well-tuned modern CNN reference; never tune on the reserved test.
- [ ] Freeze final method and test once on untouched cohort; report patient-cluster uncertainty plus training variability, multiple-comparison policy, failure cases and compute latency.
- [ ] Publish reproducible code and permitted artifacts, manuscript, limitations and honest negative results. Do not claim clinical validation, equivalence or Q1 acceptance from exploratory scores.

No new empirical result has been generated by preparing this notebook.
