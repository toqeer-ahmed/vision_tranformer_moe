# Uncertainty-aware selective refinement — independent results audit
**Researcher:** Toqeer Ahmed | **Supervisor:** Dr Khurram Jadoon  
**Date:** 28 December 2026  
**Evidence:** RETURN_selective_refinement_full.zip, RETURN_reliability_full.zip and the committed selective_refinement implementation.

## Executive decision

The remote run completed. The tested learned selector does not improve on the simple consistency fallback on any of the three previously inspected external datasets, for either generator or either frozen SAM refiner. Both learned variants are worse than consistency on every one of the 36 external generator–refiner–dataset–seed comparisons. They do improve on raw segmentation in all 12 aggregate external settings because automatic SAM refinement itself is useful. This distinction is critical: the added selector has not established incremental novelty or benefit.

The non-destructive policy avoids the dramatic lesion-detection loss of the historical hard presence gate. However, simple consistency already achieves this, and the new policy cannot reduce the number of normal images with any predicted lesion by design. The fixed uncertainty flag identifies many missed-lesion records but misses most large false positives on normal images. Do not present it as a safe or clinically validated review mechanism.

**Recommended decision:** freeze simple consistency as the current accuracy baseline and report the learned policy as a negative result. Stop additional same-cohort threshold tuning. If the supervisor wants a methodological contribution, design a compact normal-inclusive multi-domain quality/uncertainty study on development data, with a genuinely untouched external cohort and a prespecified evaluation plan. Otherwise consider a rigorous comparative domain-shift/failure-mode paper. Q1 acceptance and novelty have not been established.

## 1. Completion and audit scope

- Status: complete_exploratory; recorded full execution = 1,082.77 seconds (18.05 minutes), versus the earlier large reliability workload. No generator retraining or new external segmentation inference took place.
- 30 reused generator checkpoints (Swin-Tiny and DeepLabV3 × 3 seeds × 5 folds); two frozen refiners, original SAM ViT-H and SAM 2.1 Hiera-large.
- 2,346 source validation prediction records per foundation; 120 policies (2 generators × 2 refiners × 15 seed-fold combinations × 2 learned variants). Fitted independently per seed/fold/refiner/generator.
- 88,710 base run/image records across the 4 cohorts; 1,241,940 metric rows after crossing two refiners and seven arms. These are repeated predictions from shared images and models, NOT independent patient observations.
- Returned ZIP SHA-256: `dedee87456cdc370546413d86d7addaba5d6fb130160e470b970ea21e1026a09`. All 14 payload checksums match. Previous archive hash and 22 payload checksums also match.
- Historical checkpoint file hashes (30), grouped split hash and legacy source hash match the earlier manifest. The new executable source hash matches the actual selective_research Python files retrieved from GitHub commit `8c3fd96782d7a058cbba9d1f73329cf78b824ad4`; source-code drift override was false.
- All 120 locked policies reproduced from the source-validation rows using the committed implementation, including coefficients, thresholds, fallback reasons and candidate grid values. Both foundation validation exports use the exact original source raw validation counts and identities.
- The remote checkout reports dirty at start and end; the verified source hashes establish the identity of the hashed executable sources but do not prove that the entire checkout or environment was clean. This audit checks the recorded source and replay values, not the GPU inference or actual checkpoint files. No raw images or pixel masks have been independently rerun.
- All 1,241,940 candidate/control/selected records match the independently replayed archived predictions and reconstructed policies. Independently recalculated segmentation metrics from TP/FP/FN/TN and image/group aggregates; checked source-fold validation/test image and group disjointness; reproduced comparison, per-fold, per-seed, paired group-bootstrap intervals, overlap sensitivity and risk-coverage tables to numerical tolerance (1e-10). All four cohorts passed. This is an audit of the stored counts and replay, not an independent inference run.

## 2. Data and method

| Dataset | Unique images | Lesion images | Normal images | Role |
|---|---:|---:|---:|---|
| BUSI | 780 | 647 | 133 | Source, out-of-fold evaluation |
| BUS-BRA | 1,875 | 1,875 | 0 | Previously inspected external |
| BrEaST | 256 | 252 | 4 | Previously inspected external |
| BUS-UCLM | 670 | 260 | 410 | Previously inspected external |
| Total | 3,581 | 3,034 | 547 | Not independent patient total |

BUSI groups represent screened duplicate groups rather than confirmed patient IDs. BUS-BRA has 1,060 linked lesion groups; BrEaST has 252 lesion cases; BUS-UCLM has 35 lesion groups (37 total retained cases), with unequal frame counts. BrEaST normal inference is severely limited by four images; BUS-BRA normal false-positive rate is undefined because there are no normal images. Earlier overlapping-case sensitivity remains relevant; see section 5. No independent second-stage confirmation exists.

Training source is BUSI. The earlier reverse BUS-BRA → BUSI experiment was completed separately; this follow-up is only the forward direction since the reverse source has no normal images.

The proposed selector predicts the expected improvement in Dice from choosing the SAM-refined mask instead of the raw generator mask. A small ridge regression (fixed penalty 10) uses raw mask confidence, raw/refined agreement IoU, logarithmic area ratio, raw/refined foreground fraction, presence uncertainty and presence score. Its ablation removes the two presence inputs from the selection model. Both variants first require the existing consistency veto and never force a nonempty mask to become empty. If source validation favors exact consistency, it is selected as fallback. The threshold grid is chosen using lesion Dice under source selection-group overlap-detection and normal FP area constraints. This experiment used no external scores to fit the locked policy; external images had already been inspected in previous experiments, so the study is exploratory.

The fixed review flag is a separate heuristic (uncertainty ≥ 0.80) that retains all masks; it flags an image rather than replacing the mask or automatically calling it normal. The flag is not calibrated to clinical risk.

## 3. Main comparison (image-weighted lesion Dice, %)

### Swin + original SAM

| Dataset | Raw Swin | Ungated SAM | Consistency only | Old presence gate + consistency | Learned selector | Learned selector without presence |
|---|---:|---:|---:|---:|---:|---:|
| BUSI | 71.10 | 73.12 | 74.03 | 73.43 | 73.49 | 73.43 |
| BUS-BRA | 70.34 | 75.57 | **75.98** | 62.72 | 74.48 | 74.66 |
| BrEaST | 63.53 | 67.95 | 67.94 | 55.71 | 66.81 | 66.95 |
| BUS-UCLM | 64.56 | 68.24 | **68.31** | 67.91 | 67.62 | 67.83 |

Consistency is not literally the best on every cohort: ungated SAM is 0.01 pp higher on BrEaST. The proposed learned selector remains below both on all external datasets in this Swin/original SAM comparison.

### All generator/refiner combinations: consistency versus learned selector

| Dataset | Generator | Refiner | Consistency | Learned selector | Difference (pp) |
|---|---|---|---:|---:|---:|
| BUSI | Swin | SAM | 74.03 | 73.49 | −0.54 |
| BUSI | Swin | SAM2.1 | 73.36 | 73.11 | −0.25 |
| BUSI | DeepLabV3 | SAM | 73.92 | 76.11 | +2.19 |
| BUSI | DeepLabV3 | SAM2.1 | 75.53 | 76.26 | +0.72 |
| BUS-BRA | Swin | SAM | 75.98 | 74.48 | −1.49 |
| BUS-BRA | Swin | SAM2.1 | 74.90 | 73.30 | −1.60 |
| BUS-BRA | DeepLabV3 | SAM | 69.16 | 66.25 | −2.91 |
| BUS-BRA | DeepLabV3 | SAM2.1 | 68.68 | 66.61 | −2.07 |
| BrEaST | Swin | SAM | 67.94 | 66.81 | −1.12 |
| BrEaST | Swin | SAM2.1 | 66.75 | 65.79 | −0.96 |
| BrEaST | DeepLabV3 | SAM | 58.58 | 56.79 | −1.80 |
| BrEaST | DeepLabV3 | SAM2.1 | 58.04 | 56.91 | −1.13 |
| BUS-UCLM | Swin | SAM | 68.31 | 67.62 | −0.69 |
| BUS-UCLM | Swin | SAM2.1 | 67.63 | 67.14 | −0.49 |
| BUS-UCLM | DeepLabV3 | SAM | 67.53 | 66.66 | −0.87 |
| BUS-UCLM | DeepLabV3 | SAM2.1 | 67.86 | 67.02 | −0.84 |

Differences computed using unrounded values. Both proposed policies are worse than consistency in all 12 external aggregate comparisons and all 36 corresponding seed-level comparisons. The unweighted average of the 12 external setting differences is −1.33 pp for learned ridge and −1.25 pp for the no-presence selector. The latter does not rescue the hypothesis; the small mean difference is not an independent statistical comparison.

DeepLabV3 gains on BUSI relative to consistency, but its raw Dice is 76.21%, so the learned policy largely restores a performance loss introduced by SAM (SAM 76.11%, SAM2.1 76.26%). This is not evidence of a meaningful new in-domain method.

### Swin + SAM seed consistency (external only)

| Dataset | Seed | Raw | Consistency | Learned |
|---|---:|---:|---:|---:|
| BUS-BRA | 42 | 70.70 | 76.55 | 75.04 |
| BUS-BRA | 123 | 69.16 | 74.68 | 74.08 |
| BUS-BRA | 2026 | 71.16 | 76.70 | 74.34 |
| BrEaST | 42 | 63.13 | 67.49 | 66.39 |
| BrEaST | 123 | 64.17 | 68.50 | 67.80 |
| BrEaST | 2026 | 63.28 | 67.82 | 66.25 |
| BUS-UCLM | 42 | 64.67 | 68.57 | 68.19 |
| BUS-UCLM | 123 | 64.72 | 68.54 | 67.83 |
| BUS-UCLM | 2026 | 64.30 | 67.82 | 66.84 |

Group-weighted paired Dice differences for Swin + SAM versus consistency: BUS-BRA −1.462 pp [−1.622, −1.308], BrEaST −1.123 [−1.413, −0.848], BUS-UCLM −0.183 [−0.826, +0.452]. The corresponding group-weighted change on BUSI is −0.661 [−1.153, −0.182]. Across the 12 external settings, all group-weighted estimates are negative, and 10 of 12 conditional cluster intervals exclude zero in the negative direction. These are descriptive intervals conditional on fitted models, not multiplicity-adjusted hypothesis tests and not accounting separately for training-fold/seed dependence. No claim of definitive statistical significance or equivalence is warranted.

## 4. Why the learned method failed

The observed explanation is selection of the wrong candidate, not a training crash or missing predictions.

Among BUS-BRA Swin + original SAM lesion prediction records, 27,268 refinements pass the consistency feasibility check. The learned policy rejects 11,489 (42.1%); 67.1% of those rejected refinements actually improve Dice over raw, and their mean true Dice improvement is +3.66 pp. This explains the overall −1.49 pp loss from the selector. For DeepLabV3 + original SAM, it rejects 83.1% of consistency-eligible BUS-BRA lesion records, and 67.0% of those rejected would improve Dice. On source BUSI, DeepLabV3 refinements often hurt, so favoring raw can help there; this behavior transfers poorly when refinement is more beneficial externally. This is consistent with a change in the distribution of refinement benefit, but does not isolate a causal mechanism.

The per-policy validation fit has only 25–27 lesion groups and the validation threshold selection has 24–26 lesion and 4–6 normal groups. The average threshold selection-set improvement over consistency is +1.02 pp for Swin and +1.71 pp for DeepLabV3 in the ridge variant, achieved on the very data used to choose the threshold. Those apparent improvements do not generalize to the external cohorts. The small validation sets, shared data for historical generator selection, and source/target shift are plausible reasons.

A purely retrospective label-aware oracle which chooses the better of raw/refined only when consistency permits it could improve BUS-BRA Swin + SAM by at most another 1.53 pp relative to consistency (image-weighted lesion Dice for the fixed evaluated candidate pairs). This is an unavailable test-label upper bound under the restricted action set, not a model result or an operating point to tune towards. It suggests the available headroom for a smarter selector on this particular candidate pool is modest.

## 5. Detection, normal false positives and review behavior

### Swin + SAM (all lesion predictions retained in the reported Dice)

| Dataset | Raw overlap detection | Consistency | Hard presence gate + consistency | Learned selector |
|---|---:|---:|---:|---:|
| BUSI | 95.47 | 95.62 | 94.69 | 95.42 |
| BUS-BRA | 96.84 | 96.84 | 79.02 | 96.84 |
| BrEaST | 89.42 | 89.13 | 72.38 | 89.26 |
| BUS-UCLM | 92.64 | 92.49 | 91.92 | 92.49 |

Detection means any overlap of a mask with lesion ground truth, not diagnostic cancer detection. The learned policy avoids the earlier hard-gate failure: its BUS-BRA overlap detection stays 96.84%, versus 79.02% for the old gate. However, the simple consistency policy already attains 96.84%; this is not incremental novelty.

Normal false-positive-any rate is **identical to raw** in all comparisons because selection cannot replace a nonempty raw mask with an empty mask. If raw is empty, no valid box is generated; the consistency veto also prevents recovering missed raw lesions in that case. Refining mask area can affect above-1%-area FP but cannot change FP-any. For Swin + SAM the learned selector's FP-any is 49.37% on BUSI, 58.33% on BrEaST (four normal images), and 68.62% on BUS-UCLM. Above-1%-area FP for BUS-UCLM is 59.59% (consistency 59.53%, raw 58.55%). The policy has not solved false-positive normal segmentation.

### Fixed review threshold 0.80 — Swin + SAM ridge

| Cohort | Lesion predictions flagged | Missed-overlap records flagged | Retained lesion Dice | Flagged lesion Dice |
|---|---:|---:|---:|---:|
| BUSI | 18.8% | 48.3% | 74.63 | 68.54 |
| BUS-BRA | 22.4% | 67.8% | 76.40 | 67.84 |
| BrEaST | 24.7% | 73.4% | 72.12 | 50.67 |
| BUS-UCLM | 19.2% | 52.9% | 69.86 | 58.20 |

The review score enriches for missed-lesion predictions; it is not clinically validated. Retained-only scores describe subsets, not all-cohort performance. Records repeat images across models and folds. Importantly, the same rule misses most normal false positives: on BUS-UCLM it flags 43.1% of normal records but only 16.6% of the above-1%-area false positives. Of the unflagged normal records, **87.31%** have large false positives, versus 22.98% of flagged ones. The analogous fraction of false positives flagged is only 16.3% on BUSI and 15.4% on BrEaST (the latter based on four normal images, not reliable inference). Low uncertainty does not imply a correct normal-image decision. This is especially relevant to any paper that claims reliability or automatic triage.

After excluding overlap-flagged UCLM cases (628 images remain), Swin + SAM raw/consistency/learned Dice = 64.37/67.75/67.15% image-weighted and 63.33/65.10/64.99% group-weighted. The overall conclusion survives the sensitivity analysis. No image-hash screening can establish patient independence by itself.

## 6. Research status and supervisor decisions

- [x] Both transfer directions examined in prior work; this follow-up uses BUSI-to-external.
- [x] CNN/transformer references; SAM, MedSAM, SAM2.1, SAM3 in prior work.
- [x] Four public datasets; 5 folds and 3 seeds; strong CNN reference (DeepLabV3).
- [x] Learned hard confidence gate and non-destructive selective policy tested, with transparent negative results.
- [x] Prespecified source validation policy, held-out validation groups relative to selector fit, paired replay and ablation without presence features.
- [ ] Independently reviewed patient/duplicate grouping and no source-external overlap confirmation.
- [ ] Reproducible clean training environment and deterministic full-training verification.
- [ ] Establish method novelty against literature; current prototype has no demonstrated incremental accuracy or specificity benefit.
- [ ] Reserve a genuinely untouched dataset with lesion and normal scans, patient IDs and sufficient cases for planned inference. All four existing cohorts have already been inspected.
- [ ] Agree primary endpoints, acceptable detection/FP trade-offs and model comparison protocol with supervisor before further development.
- [ ] Lock a final method and evaluate once in the reserved cohort, including patient-cluster/seed-aware estimates, failures, uncertainty and efficiency.
- [ ] Q1 manuscript readiness.

## 7. Recommended next phase, in order

**Do not train another large set of architectures or retune thresholds on these target scores.** Simple consistency is the current strongest practical baseline. The user has already spent considerable GPU time; the next experiment must answer a specific remaining question.

1. **Preserve current evidence and have a supervisor decision meeting.** Present the two distinct negative findings: hard presence gating suppresses real lesions under domain shift; the stricter non-destructive quality selector discards useful refinements and does not improve on consistency. Preserve all results, including failures. Clarify whether a robust benchmarking/failure-mode study or a new method is the desired contribution.
2. **Choose and reserve untouched external data before training or scoring.** Verify license/access, case structure, annotation quality, overlap with all four development datasets and relevant pretraining exposure. Prefer patient-level lesion and normal data. Do not promise a particular new cohort until those conditions are verified. The existing four datasets are exploratory development evidence, not a future confirmatory test set.
3. **Study the actual unresolved problem: normal-inclusive quality and presence under domain shift.** If a new method is required, develop a candidate with source/development domains that include normal scans and model/scan conditions in which refinement helps and hurts. Use out-of-fold or otherwise unseen generator outputs for meta-model learning. Group at patient level, keep entire groups out of quality fitting/calibration, and use held-out development domains rather than repeated per-fold tuning on these now-inspected targets.
4. **Compare a simple locked baseline and one new method.** Baselines: raw Swin, raw DeepLabV3, ungated original SAM, fixed consistency, the prior hard gate and failed selector. If developing a candidate, predict mask quality and normal-vs-lesion false-positive risk explicitly; keep a separate uncertainty flag or abstention endpoint. A non-destructive method cannot reduce FP-any structurally unless a separately justified normal decision or new prompt strategy changes the action space. Do not report missed lesions as successful abstentions. Consider whether a more expressive multi-domain quality model or prompt rescue adds value, but verify novelty from current literature first and avoid unnecessary architecture expansion.
5. **Pre-register and validate.** Fix primary patient-weighted lesion Dice, overlap detection (also IoU≥0.5), normal FP-any/above-area threshold, risk coverage at prespecified coverage and reporting of all images; define margins with supervisor, power/uncertainty and multiplicity plan. Quantify improvement beyond consistency (not just raw) and require detector performance safeguards. Perform exactly one locked independent external evaluation. If it fails, report a negative study instead of inventing superiority.
6. **Paper framing:** possible working title: *When Learned Refinement Selection Fails Across Domains: A Multi-Dataset Study of Automatically Prompted SAM for Breast Ultrasound Segmentation*. This is a possible framing, not proof of novelty or a promised Q1 publication. The strongest current evidence is the repeatable improvement from automatic SAM refinement and the observed calibration/selection and normal-image failure modes. Review the relevant literature and direct benchmark comparability before setting a publication venue.

## 8. Explanation for the supervisor

We tested the proposed non-destructive selective refinement after the hard presence gate failed. The notebook reuses 30 checkpoints and freezes 120 source-validation policies. The new method retains lesion overlap detection (96.84% on BUS-BRA for Swin + SAM) but scores 74.48% Dice compared with 75.98% for simple consistency. Both variants are below consistency on every external architecture/refiner combination and seed, and the uncertainty flag poorly identifies false positives on normal images. This provides good evidence against using the present learned selector as our main contribution. I recommend freezing the simple baseline, verifying a new independent dataset, and designing a focused normal-inclusive reliability study if a new method is needed.

**Limitations of this audit:** the saved candidate metrics, policy parameters and tables were checked against recorded outputs; original medical images, GPU masks and actual model binaries were not independently rerun. The historical training warnings, duplicate screen, prior inspection of all four cohorts, and limited true normal/patient counts remain. No new literature search or independent confirmation was performed. No GitHub files or remote GPU files were changed.
