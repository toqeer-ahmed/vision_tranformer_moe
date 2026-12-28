# Research execution & manuscript checklist (28 Dec 2026)

### Evidence and supervisor commitments
- [x] BUSI → BUS-BRA and BUS-BRA → BUSI transfer evaluated in reliability study; disclose lesion-only reverse source.
- [x] Transformer and CNN baselines: Swin, U-Net family, pretrained ResNet-50 U-Net, DeepLabV3.
- [x] Foundation-model references in prior studies (SAM, MedSAM, SAM2.1, SAM3). Automatically prompted vs oracle results distinguished.
- [x] Four public datasets evaluated (BUSI, BUS-BRA, BrEaST, BUS-UCLM); 5 folds × 3 seeds in reliability study.
- [x] Earlier MoE improvement not reproduced under corrected protocol; preserve negative evidence; no new MoE variant.
- [x] Uncertainty-aware selective refinement audit: all 120 policies and 1,241,940 replay records verified; source selector worse than consistency on all 12 external settings.
- [x] Literature novelty search, candidate dataset review, verified OASBUD author checksum/licence and independent-cohort caveat.
- [x] New group-balanced multi-domain calibration, same-method BUSI-only comparator, fixed-mask quality risk, LODO, separate tentative gate, and non-destructive review implemented.
- [x] Seven CPU tests (including label-free actions, group weights/disjoint partitions, frozen action evaluation and synthetic RF conversion); real saved-archive CPU replay completed.
- [ ] Supervisor agree on primary question, acceptable margins, analysis, OASBUD and normal-rich external data; approve licence.
- [ ] Run existing remote environment smoke; verify historical checkpoint and release hashes. No silent retraining.
- [ ] Screen development cross-pairs; review candidate overlap decisions with two reviewers (score-blind); confirm source/target provenance, possible foundation pretraining exposure.
- [ ] Download OASBUD automatically on remote; test exact real MAT parsing and RF image/ROI geometry, inspect preprocessing before outcomes if adaptation is needed. Any change must be documented and locked before scoring; do not view target scores.
- [ ] Freeze policies and cohort inventory; run fresh OASBUD predictions and locked independent evaluation.
- [ ] Obtain **new normal-inclusive patient-grouped cohort**, validate access, provenance, sample size and masks; confirm independent normal FP/risk and pretraining limitations. OASBUD cannot fill this checkbox.
- [ ] Analyze all paired differences and risk calibration (same mask), conditional group CIs, per-seed, stratified false positives, detection losses and failures; return completed ZIP.
- [ ] Verify clinically meaningful improvement beyond consistency; if not, report negative result. Check strongest direct automatic-prompt and quality estimation comparisons; no leaderboard/SOTA on incompatible protocols.
- [ ] Reproducibility: clean training environment, original duplicate adjudication, source validation of full reruns, checkpoint archiving; profile memory/latency where appropriate.
- [ ] Resolve encoder/decoder/pretraining causal confounds only if pursuing an architectural claim. Do not conflate generator comparison with causal effect.
- [ ] Supervisor-approved literature comparison + manuscript outline (methods, cohort roles, failure analysis, normal prevalence, uncertainty, limitations) and reporting checklist.
- [ ] External normal evidence and replication, figure/table audit and Q1 journal scope fit. Acceptance or novelty not guaranteed.

### Important decision
Current strongest baseline is simple automatic SAM refinement with consistency fallback. Stop repeated threshold exploration of already viewed external datasets. The new method is a calibration/failure-assessment hypothesis, not a proven accuracy gain. If independent evaluation fails, do not invent another purported confirmatory result on the same reserved dataset.

## Remote loader correction — 2026-12-29
- [x] Remote smoke passed; four development releases verified; development LODO policies locked (user console; independent inference did not begin).
- [x] Root cause of v1 exception: 100 lesion records were incorrectly required to have 100 different patient IDs. Publication reports 78 women.
- [x] Implemented v1.1 identity grouping, aggregate-only identity audit and conditional CI guard. All 10 CPU tests passed (including synthetic MAT repeated IDs).
- [ ] Pull v1.1, use new output folder, run smoke and full on the original environment. Confirm previously locked policy seal matches and confirm actual published-ID group count from real MAT conversion.
- [ ] Complete duplicate screen, inference, score and checksum-verified return ZIP. If the published-ID group count differs from 78, review with data authors before any patient-level inferential interpretation. No normal specificity conclusions from OASBUD.

## Ready-to-run notebook recovery — 2026-12-29
- [x] Canonical notebook updated and uniquely named root launcher added (`RUN_Multi_Domain_Validation_v1_1.ipynb`). Old untracked root copies are not overwritten.
- [x] Preflight verifies corrected commit/source, prior policy seal (reported SHA), existing venv and saved checkpoints; runs smoke then full without manual settings, logs stdout/stderr, and checks return ZIP. Uses commit-specific output folder to retain earlier experiments and avoid frozen-plan conflicts.
- [ ] Remote pull / run all; verify actual OASBUD grouping and independent metrics. No new scores generated by this notebook-only update.
