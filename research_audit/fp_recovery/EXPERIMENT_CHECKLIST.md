# False-positive constrained lesion recovery — frozen experiment checklist
**29 December 2026 — Toqeer Ahmed / Dr Khurram Jadoon**

## Historical evidence (do not overwrite)
- [x] Transformer and MoE comparisons; MoE advantage not established; historical flawed phases superseded.
- [x] CNN baselines (U-Net, Attention U-Net, ResNet-50 U-Net, DeepLabV3).
- [x] BUSI→BUS-BRA and reverse cross-dataset transfer.
- [x] Prior SAM, MedSAM, SAM2.1, SAM3 testing; not every model repeated here.
- [x] Additional cohorts BrEaST, BUS-UCLM, OASBUD, BUSI-WHU.
- [x] Confidence prompting, selective refinement, multidomain calibration, independent two-stage experiment.
- [x] Prior WHU result audit: Swin Dice 68.70→75.53; DeepLabV3 65.47→69.08; incremental constrained two-stage recovery **0.00 pp both**, inactive thresholds 1.01. Old unconditional recovery increases normal FP sharply. Simple uncalibrated confidence outperforms learned risk on WHU Brier.
- [x] Preserve 14 exact prior aggregate payloads with hashes; no patient-level data or checkpoints pushed. See `prior_results/` and accompanying dated audit.

## New fixed protocol (v1)
- [x] Define development domains and archive/checkpoint/source integrity checks; no new source backbone training.
- [x] New 28×28 spatial mask/presence head using frozen pretrained ResNet18 layer2/3. Train 5 source folds × 3 seeds, AdamW 0.001, weight decay 0.01, ≤40 epochs, patience 10, validation loss checkpoint selection. Weighted BCE/Dice and explicit top-5% heat penalty for normal scans. No augmentation or external label training; no claim of bitwise reproducibility.
- [x] Largest heat component ≥0.50, padded 10% box; no forced box. Fixed SAM ViT-H. Heat/SAM consistency ≥0.25 for joint gate. Only recover initially empty raw masks.
- [x] Compare raw, fixed consistency, old unconditional, old frozen and retuned gate, alternate unconditional/gated, direct heatmap, dense SAM unconditional, presence-only, joint gate. No modifications to the prior code or archive.
- [x] Development threshold selection: hash-group 75% / 25% holdout within domain and class composition, fixed grid 0–1 with 1.01 no-action. Objective equal-domain lesion detection gain, tie by Dice then strictness; normal FP >1% image area ≤ consistency +3 pp in every domain, lesion Dice/detection ≥ consistency −1 pp. At least two normal domains with ≥5 groups to permit an active gate. Include all available domain FP constraints even when underpowered.
- [x] Secondary leave-one-development-domain-out policy stress tests. They are **not** unseen source models/hospitals and remain descriptive.
- [x] Measure box IoU, IoU≥0.5, no-proposal on lesions, proposals on normals, Dice, IoU, detection, recall, precision, FP any / >1%, empty masks, recovery counts, per-seed and initial-empty subgroup, paired group-weighted contrasts. The grid exports the recovery-vs-FP trade-off.
- [x] Development go/no-go: joint gate must achieve ≥1 pp equal-domain detection on fixed holdout for *both* generators, each domain ≤3 pp increase in FP and ≤1 pp decreases in lesion Dice/detection, and ≥2 normal domains with ≥5 groups. Engineering feasibility thresholds, not clinically justified margins. No tuning on the holdout or new external cohort.
- [x] Optional new external cohort requires confirmed permission, untouched attestation, genuine patient groups, both normal and lesion labels, overlap exclusion against all six previous cohorts, ≥20 retained groups each, and go/no-go pass. Otherwise stop with a development-only archive. Label-free scoring actions sealed before scoring outcomes. Conditional patient-group bootstrap (also merges suspected duplicate groups); not independent seed uncertainty.
- [x] Resumable private checksum caches; return bundle only aggregate and pseudonymous derived metrics/features plus settings and checksums.
- [x] Local synthetic unit tests; no GPU execution in authoring workspace.
- [ ] Remote smoke actual SAM and head gradients.
- [ ] Complete 15 heads; verify best epochs and sealed candidate caches.
- [ ] Run development holdout and LODO, inspect FP/detection frontier and both simple controls; return ZIP.
- [ ] If eligible AND a fresh authorized cohort provided before smoke, execute locked external evaluation; otherwise record development-only status, never label it an external confirmation.

## Publication gates / supervisor decisions
- [ ] Confirm clinically meaningful FP threshold and detection gain; power calculation for enough independent patients; recruit fresh normal-inclusive cohort. Existing absolute normal FP is high; relative constraint is not clinical safety.
- [ ] Verify WHU patient spreadsheet and OASBUD grouping; independent visual duplicate review and license/pretraining exposure.
- [ ] Benchmark a strong contemporary automatic-prompting method and matched modern CNN; report decoder/pretraining confounds.
- [ ] Profile latency, GPU memory, boundary metrics; subgroup failures by size/device and normal FP. Report uncertainty with dependence accounted for and independent replications.
- [ ] If new gate stays inactive or fails comparator, stop iterating on test sets; treat as a negative result. Consider reliability benchmark/failure-mode paper with SAM consistency as the consistent observed benefit.
- [ ] Systematic current literature novelty check, supervisor review, paper methods/limitations, target Q1 journal scope.
