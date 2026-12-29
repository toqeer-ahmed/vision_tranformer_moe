# Domain-generalizable false-positive suppression and selective lesion refinement — remote reproducibility audit

**29 December 2026 | Toqeer Ahmed | Supervisor: Dr Khurram Jadoon**

## Executive decision

The completed remote experiment confirms the local development-only result: the proposed joint policy does **not** meet its predefined false-positive reduction objective. Both generators choose a zero suppression threshold. The modest changes arise from selecting between already generated masks, not suppressing false-positive masks. Preserve these negative results; do not adjust the thresholds or engineering criteria after observing holdout outcomes. The research opportunity is now a carefully validated analysis of cross-domain reliability and lesion-presence failures, rather than an unsupported new architecture superiority claim.

## 1. Provenance and scope

| Item | Evidence |
|---|---|
| Returned ZIP | `RETURN_fp_suppression_full.zip` |
| SHA-256 | `0565cc942367fdfe4114cfb2f3dc48fab703858de8b95c347212ef1ccd51c0f7` |
| Remote scientific source hash | `d036885bbccb7d026d9f3da39a9778f8ee72eb33f34a51770ef35f4ebf9d1f1f` |
| Remote commit (reported) | `98bd23e41c1109941bb2d0fed6bdf0c2e0895bff`; dirty checkout recorded |
| Remote environment | Python 3.10.12, NumPy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2 |
| Local environment | Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 |
| Run time | Remote 63.22 s; local 118.56 s (not a controlled speed benchmark) |
| Status | `complete_development_only` |
| Independent status | `not_attempted_archive_only_experiment` |
| Engineering success | `development_target_met_both: false` |

The remote and local scientific source hashes match. Each archived payload and locked-policy SHA-256 matches the manifest/checksum records. The four aggregate CSV files (`comparison.csv`, `per_seed.csv`, `paired_contrasts.csv`, and `development_readiness.csv`) match the saved local results **byte for byte**. The learned-policy JSON hashes themselves differ across environments, so do not claim full bitwise identity of weights, per-record scores, or the entire ZIP. The local full per-image ZIP is no longer retained in this workspace; aggregate identity is directly verified. The dirty-checkout flag is a limitation even though the hashed scientific source matches.

### Independent replay checks (completed)

- Verified all 16 checksum-listed payloads, all five locked-policy hashes and the scientific source hash. Verified both exact predecessor ZIPs and their payload hashes.
- Reconstructed the 85,794-key candidate roster using the verified archived-prediction loader, including the parent raw/consistency confusion counts. Independently reconstructed all five group partitions, confirmed no cross-role group overlap, and checked every method's evaluation coverage and recorded grid-selected threshold.
- Independently recalculated archived linear presence/gain scores, the raw/SAM/empty action and selected confusion counts for **all 1,071,120 output rows**. The exported scores and metrics agree within numerical tolerance; all actions, group assignments and integer counts agree exactly.
- Independently recomputed Dice, IoU, recall, precision, detection endpoints, FP endpoints, mask area, all group/seed summary entries, paired differences and conditional linked-group bootstrap intervals. All matched the returned tables (numerical tolerance 1e-10). No need for a repeated GPU run.
- This is a replay of recorded fitted coefficients and selected thresholds (not an independent retraining of the underlying image models or fresh fit of all calibration grid entries); historical patient linkage and physical masks were not reverified.

Both archived predecessor inputs are pinned by SHA-256:
- FP recovery: `f339425186ba4edb69b05873108a6ee40dedddb7bfd88c115982f8cdbde91771`.
- Selective refinement: `dedee87456cdc370546413d86d7addaba5d6fb130160e470b970ea21e1026a09`.
- Prior recovery policy: `6eaa92a6a4a8224ba1a60adee304c013adc455f1839d19a5ad50718dbd168b48`.

The experiment uses only archived Swin-Tiny and DeepLabV3 mask candidates and SAM ViT-H refinements. It is not a new training run, not new segmentation inference, and does not use the GPU. The objective is to learn whether to trust the existing segmentation, refine with SAM, or suppress it to empty. There is no recovery from an initially empty prediction.

## 2. Protocol and evaluation population

| Cohort | Screened images in full roster |
|---|---:|
| BUSI | 779 |
| BUS-BRA | 1,868 |
| BrEaST | 255 |
| BUS-UCLM | 581 |
| Total | 3,483 |

**85,794** candidate image/model/run pairs; the grouped holdout contains **21,318** pairs (857 scans), with 64,476 in fit/calibration. Ten methods are evaluated on the holdout and four leave-one-domain-out (LODO) evaluations: **1,071,120** output records in total. These are overlapping, repeated model predictions, not independently sampled patients. The raw, consistency-accepted SAM, and eight learned/simple gating arms use the same candidate roster. Fit/calibration groups are separate; LODO excludes the target dataset from policy fit/calibration. The upstream generator/checkpoint predictions remain the previously developed archives, not newly trained leave-one-domain-out segmenters.

Presence-score learning uses label-free features at inference (confidence, prior presence/localization scores, mask geometry/agreement). A separate ridge model estimates the Dice gain from selecting an eligible SAM mask. Fit labels are used only to learn the scores. The presence ranking score is not a calibrated disease probability.

Frozen engineering goal: reduce the equal-domain rate of normal scans with predicted lesion area above 1% of the image by **at least 10 percentage points** in both generators; do not increase either normal-image FP endpoint in any domain; constrain lesion Dice, any-overlap detection and IoU≥0.5 detection loss to at most 1 percentage point per domain. At least five linked normal groups in each of two domains are required for the primary holdout objective. These are feasibility thresholds, not medically validated limits.

## 3. Primary holdout results

Comparison against consistency-accepted refinement (positive FP reduction means improvement).

| Generator | Target reduction | Observed reduction | Worst lesion change | Worst normal FP increase | Guardrails | Goal |
|---|---:|---:|---:|---:|---|---|
| Swin-Tiny | ≥10 pp | 0.0347 pp | −0.2151 pp | 0.0000 pp | Pass | Fail |
| DeepLabV3 | ≥10 pp | 0.1003 pp | −0.5499 pp | 0.0000 pp | Pass | Fail |

Both joint policies selected suppression threshold 0 and predicted-gain refinement threshold 0.02. No record was suppressed to empty by either joint policy. The joint policy action counts across holdout records are:

| Generator | Keep raw | Select already eligible SAM | Suppress |
|---|---:|---:|---:|
| Swin-Tiny | 4,494 | 6,165 | 0 |
| DeepLabV3 | 7,194 | 3,465 | 0 |

The normal-image FP effect is negligible, not a successful suppression mechanism. All presence-only comparators produce zero large-mask FP reduction. Swin confidence-only suppression produces 1.635 pp reduction but exceeds the lesion-loss limit (−1.398 pp). DeepLab confidence-only suppression does nothing. No comparator reaches the 10 pp target within the guardrails.

### Per-domain lesion Dice and normal false-positive results

All values in percent, group-weighted; baseline → joint.

| Domain | Swin lesion Dice | DeepLab lesion Dice | Swin normal FP >1% | DeepLab normal FP >1% |
|---|---:|---:|---:|---:|
| BUSI | 75.64 → 75.96 | 74.75 → 76.74 | 31.16 → 31.16 | 30.43 → 30.43 |
| BUS-BRA | 76.61 → 76.71 | 70.06 → 69.51 | N/A | N/A |
| BrEaST | 63.62 → 63.73 | 51.41 → 51.00 | 0 → 0 | 0 → 0 |
| BUS-UCLM | 67.04 → 67.55 | 67.31 → 67.31 | 65.81 → 65.74 | 60.55 → 60.35 |

Only 23 linked normal groups in BUSI, 6 in BUS-UCLM and 1 in BrEaST are present in this holdout. BUS-BRA has no normal images. The apparently zero large-mask FP rate in BrEaST is not evidence of specificity. Any-pixel FP rates remain roughly 45–48% on BUSI and 73% on BUS-UCLM for the joint policies. Rates describe this particular held-out linked-group roster, averaged over repeated predictions, not prospective clinical patient incidence.

### LODO sensitivity

DeepLabV3 joint policy reduces large-mask normal FP by 6.86 pp on BUSI (lesion Dice +0.92 pp, any-overlap detection −0.10 pp) and 3.31 pp on BUS-UCLM (lesion Dice +0.38 pp, any-overlap detection −0.36 pp). When excluding BUS-BRA from policy calibration, DeepLabV3 instead loses 2.30 pp lesion Dice and 1.24 pp IoU≥0.5 detection. Swin joint LODO does not improve normal large-mask FP. This sensitivity is not sufficient to establish domain-generalizable suppression. Only one adequately normal-supported source domain is available for each normal-domain LODO calibration. Neither OASBUD nor BUSI-WHU was evaluated here.

## 4. Meaning for the paper

The research has established a technically reproducible experimental history with negative as well as positive findings. This experiment adds evidence of a normal-versus-lesion detection and segmentation trade-off. It does not establish that a learned suppression score can solve that trade-off, that the combined policy is clinically safe, or that its results are superior to current literature under identical data and training. The holdout and all LODO targets are already exposed development data, and the underlying groups are provisional linkage groups rather than confirmed independent patients. Conditional linked-group bootstrap intervals condition on fixed checkpoints; they do not account for every source of training variation. No new independent validation was undertaken. Physical masks and patient provenance cannot be reverified by this archive-only replay.

**Suggested working direction:** Cross-domain reliability of breast ultrasound segmentation and automatic foundation-model refinement: localization, missed lesions, false-positive burden and the limitations of selective policies. A method superiority thesis requires new, strong evidence rather than renaming an unsuccessful gate. Q1 journal acceptance cannot be guaranteed.

## 5. Updated checklist and supervisor discussion

- [x] Dense transformer/MoE and non-transformer comparisons; bidirectional BUSI/BUS-BRA transfer and multi-domain tests in project history.
- [x] SAM-family, confidence-aware prompting, selective refinement, multi-domain calibration, two-stage failure-aware recovery and FP-constrained localization experiments in prior history.
- [x] New archive-only remote domain-generalizable suppression run completed, checksum and source provenance verified; exact aggregate reproducibility across environments.
- [x] Suppression and refinement policy target evaluated and failed; retain results and present null/negative outcomes.
- [ ] Discuss engineering results and the shift from MoE novelty to generalization/reliability with Dr Khurram Jadoon.
- [ ] Locate a genuinely new, authorized, patient-linked **normal-inclusive B-mode** cohort, with reference annotations, documented patient grouping, duplicate screening, licensing and foundation-model training-contamination checks. Previously exposed BUSI, BUS-BRA, BrEaST, BUS-UCLM, OASBUD and BUSI-WHU cannot be rebranded as untouched validation data.
- [ ] Obtain supervisor/appropriate ethics and data-use approval; determine the clinically motivated FP operating point, a lesion detection non-inferiority margin, and a patient-level sample size/power calculation. Do not use the old engineering margins as clinical guidance.
- [ ] If the supervisor approves, develop a stronger image-level lesion-presence detector on development data and verify discrimination and calibration separately (AUROC, AUPRC, sensitivity/specificity at fixed operating point, reliability curves). Compare simple controls and a strong published automatic-prompting/segmentation baseline. Keep mask localization and independent classification assessments separate.
- [ ] Decide whether any method warrants one locked evaluation on the fresh cohort; preregister data splits, metrics, margins, comparator, analysis, and failure handling before seeing independent outcomes.
- [ ] Report patient-level uncertainty, normal and lesion subgroups, boundary/localization outcomes, missed lesions, computational cost and representative failures. If no method meets the development gate, do not launch unsound independent testing just to find a favorable result.
- [ ] Draft the methods, historical audit, results, negative findings and limitations now; complete current literature review with matched vs contextual comparisons before submission.

**Immediate recommendation:** do not spend more GPU time on thresholds using the same exposed images. Secure the independent cohort, discuss the publication framing, and only then implement a justified stronger presence/localization model. This report is a research audit; no repository changes, retraining, dataset downloads, or independent evaluations have been initiated in this turn.

