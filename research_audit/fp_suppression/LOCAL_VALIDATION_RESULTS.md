# Local archived-prediction execution and preliminary findings
**29 December 2026 — development-only.** This is a full CPU run from the exact two audited return archives, not a new GPU experiment or independent validation. The code and thresholds were frozen before the execution. Remote rerun is still requested to record the user's environment and Git provenance. Do not change the protocol to improve these already exposed scores.

## Verification
- 10/10 synthetic tests pass.
- Both exact input archive SHA-256 and member hashes verified; all 85,794 archived paired candidates matched the prior screened roster (3,483 unique scans; four previously used domains).
- Prior raw and consistency confusion counts match for all candidate keys.
- Primary holdout has 21,318 model/run/image pairs, distinct from the 64,476 fit/cal pairs. All four LODO policies separately fitted and calibrated excluding their target domain.
- Return ZIP 16 checksum-listed payloads verified and core Dice, any-overlap detection, FP>1% and pixel-conservation calculations independently recomputed from all 1,071,120 exported rows across 10 methods. These are repeated prediction records, not independent patients.
- Local return ZIP SHA-256: `2fb0ef5d802aaf310a832267b35c6c796fe8524329ba13196cc8d4930c960c07`. Local runtime 118.56 s; Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0; source hash `d036885bbccb7d026d9f3da39a9778f8ee72eb33f34a51770ef35f4ebf9d1f1f`. Local scratch was not a Git checkout so commit/dirty are null. The remote notebook uses the existing Python 3.10 environment and may differ numerically; it records exact versions and commit.
- Aggregate snapshots in `local_validation_results/` are exact bytes with matching checksums. Per-image records and full result ZIP remain private; no new medical images or patient identifiers in the repo.

## Primary grouped holdout: joint vs consistency
FP reduction is equal-domain average on supported normal domains BUSI and BUS-UCLM. Worst lesion change is minimum of Dice, overlap detection and IoU>=0.5 detection over all domains; positive FP increase is prohibited in any domain, including tiny BrEaST normal subgroup.

| Generator | Required FP reduction | Observed FP reduction | Worst lesion endpoint change | Worst normal FP increase | Goal |
|---|---:|---:|---:|---:|---|
| Swin-Tiny | >=10 pp | 0.0347 pp | -0.2151 pp | 0 pp | Not met |
| DeepLabV3 | >=10 pp | 0.1003 pp | -0.5499 pp | 0 pp | Not met |

Both learned joint suppression thresholds were **0 (no suppression)**; both selective refinement thresholds were 0.02 predicted Dice gain. The joint arm chose raw on 4,494 Swin and 7,194 DeepLab records; chose existing SAM on 6,165 and 3,465 records, respectively. Zero actions chose empty. Small FP reductions come only from choosing a different existing mask, not from suppressing false positives. The source presence, old box, dense presence, mean presence and learned presence-only comparator all achieved zero FP reduction on holdout; simple confidence reduced Swin FP by 1.635 pp but failed lesion guardrails (worst loss 1.398 pp). DeepLab confidence comparator stayed unchanged. Thus the learned policy did not solve the original normal FP problem.

| Domain | Swin consistency → joint lesion Dice | DeepLab consistency → joint lesion Dice | Swin consistency → joint FP>1% | DeepLab consistency → joint FP>1% |
|---|---:|---:|---:|---:|
| BUSI | 75.64 → 75.96 | 74.75 → 76.74 | 31.16 → 31.16 | 30.43 → 30.43 |
| BUS-BRA | 76.60 → 76.71 | 70.07 → 69.52 | n/a | n/a |
| BrEaST | 63.62 → 63.73 | 51.41 → 51.00 | 0 → 0 | 0 → 0 |
| BUS-UCLM | 67.04 → 67.55 | 67.31 → 67.31 | 65.81 → 65.74 | 60.55 → 60.35 |

Normal BrEaST holdout has **one** group, BUS-UCLM six. The apparent 0% BrEaST large-mask FP is not evidence of high specificity. This is not a clinical endpoint.

LODO exploratory: DeepLab joint reduces FP>1% by 6.86 pp on BUSI (Dice +0.92, lesion any-overlap -0.10) and 3.31 pp on BUS-UCLM (Dice +0.38, detection -0.36). However, only one adequately normal-supported source domain was available for each LODO threshold selection, and DeepLab loses 2.30 pp Dice on BUS-BRA when its gate/refinement is fit without BUS-BRA. Swin joint LODO normal FP does not improve. No claim of robust domain generalization is supported.

## Next decision
- Complete remote rerun for environment provenance if desired, not to chase a better result.
- No more architecture/threshold sweeps on these exposed cohorts as confirmation. The normal-image burden remains unresolved.
- Prioritize fresh patient-linked normal-inclusive data (with supervisor/ethics and data-use approval); compare a strong normal-vs-lesion detector and matched automatic-prompt baseline, with independent validation and clinically informed margins. A detection branch must be validated separately before segmentation suppression.
- In parallel draft the cross-domain reliability and failure-analysis paper with negative findings. A novel lesion-recovery or suppression superiority claim requires materially different evidence. Q1 acceptance is uncertain.
