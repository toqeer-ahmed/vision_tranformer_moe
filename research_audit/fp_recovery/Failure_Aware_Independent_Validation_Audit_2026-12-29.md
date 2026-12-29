# Two-stage failure-aware breast ultrasound segmentation
## Independent BUSI-WHU result audit — 29 December 2026

**Researcher:** Toqeer Ahmed, GIKI  
**Supervisor:** Dr Khurram Jadoon  
**Evidence:** RETURN_failure_aware_full.zip, three preceding return archives, frozen source at commit 0836aae97a8bf32d27db3978c58afa513c978f38, and prior research audit documents.

## Executive verdict

**Execution and numerical integrity passed. The proposed recovery mechanism did not improve over the established consistency refinement.** This is an important negative result, not a failed experiment.

On the newly evaluated BUSI-WHU cohort, Swin-Tiny + SAM consistency improves group-weighted lesion Dice from 68.70% to 75.53% (+6.83 percentage points, pp); DeepLabV3 + SAM improves from 65.47% to 69.08% (+3.62 pp). The proposed two-stage policy produces exactly the same exported outcomes as the consistency baseline: its development-selected localizer gate is 1.01, outside the probability range, for both generators. The recovery mechanism is inactive because every active tested gate breaches the predefined normal-image false-positive budget on at least one development domain.

Unconditional localizer recovery can recover missed-lesion overlap and increases Dice, but its normal-image false-positive cost is large on development data. Branch-specific risk calibration beats the calibrated confidence and pooled learned models in overall Brier score on WHU, but the simple uncalibrated confidence comparator remains better for both generators. Neither primary superiority hypothesis is established as a general method, and patient-level inference is not supported by the current archive.

A cross-domain reliability/failure-mode study is now the stronger defensible paper direction; an improved novel segmentation method requires a materially better recovery-versus-false-positive trade-off and an independent normal-inclusive evaluation.

## 1. Integrity and reproducibility

| Check | Finding |
|---|---|
| Final status | complete_locked_external |
| ZIP integrity | CRC valid; all 20 manifest checksum entries match; no unlisted payload beyond checksums.json |
| Archive SHA-256 | a06a0d6661a706c2df436a6b6ebda0ee21b6543cf4560c4cafaea7dc1f9812d2 |
| Execution checkout | Clean; recorded commit 0836aae97a8bf32d27db3978c58afa513c978f38 |
| Source SHA-256 | b8b9ca5ddbbe73f0b276a647c065e7ae6d786d471891d2e9c5c43e63938d4926; recomputed from inspected local failure-aware, multidomain and selective Python sources |
| Policy seal | bcb6bb0ded041c20ad8a161259020f2f5a2bd8a274294d0c4b028b208c7571b3; exact hash of the exported locked policy and the pre-WHU-download log seal |
| Localizer head seal | 25094e787d506de24c3af7f0ffb7e8ec6cc5f39a0caa8b08becf52d9923d4107; matches localizer_training.json |
| Prior evidence | All three uploaded predecessor archive byte hashes match the plan |
| Reused models | All 45 generator/presence checkpoint hash entries, SAM weight hash and legacy code identifier match the preceding multi-domain manifest |
| Cache migration | 15 heads and 893 completed development recovery bundles; recorded typed CSV-reader repair only |
| GPU and duration | RTX A2000 12GB; completed resumed full-process duration 3,307.22 s (55.12 min), not total cumulative research compute |
| Action seal | Recorded before score calculation by runner; underlying private action-lock CSV is not exported, so hash not independently reproduced here |

An independent audit script (not the experiment scoring implementation) recalculated all per-record Dice, IoU, recall, precision, overlap detection, IoU≥0.5 detection, empty prediction and predicted-area fraction from TP/FP/FN/TN. Confusion counts are nonnegative and conserve lesion and prediction areas. Undefined precision and normal endpoints remain missing. All 166,140 segmentation records and 27,690 risk records have exact composite-key coverage with no duplicates. Recomputed 12 comparison rows, 36 seed rows, 12 initial-empty rows, 16 paired endpoint contrasts, 32 risk summaries, 192 risk–coverage rows and 12 paired Brier contrasts. Maximum per-record disagreement is 1.11e−16; maximum aggregate disagreement is 2.13e−14 (percentage-point scale). Two-stage and consistency confusion counts match on every record. Failure labels match Dice <0.5 on the same proposed masks.

Limits: raw images, reference masks, private candidate bundles, actual checkpoint bytes and private action-lock CSV are not in the result archive. This verifies exported metrics, hashes and internal consistency, not original mask correctness, training replay, or clinical diagnosis. Development outcomes below use returned tables and threshold logs rather than a new full re-scoring of private development pixels.

## 2. New external cohort and method

The pinned author-curated BUSI-WHU release contains 927 B-mode lesion scans (https://huggingface.co/datasets/huangjin520/busi-whu-seg; source DOI 10.17632/k6cpmwybk3.3; recorded CC BY 4.0). All author splits were pooled solely for the external evaluation, never training. The image-hash/correlation screen found 3 within-cohort candidate pairs; four across earlier cohorts (2 BrEaST, 1 BUS-BRA, 1 OASBUD). Four linked groups were excluded, leaving 923 images and 920 linked scan groups (917 singletons, three doublets). No normal scans are included. The screen does not establish patient independence or exclude all re-crops or foundation model training-data overlap. Patient IDs remain unverified, hence no patient-level confidence intervals, significance or independent specificity claim.

Each generator uses 3 seeds × 5 source folds, all reused BUSI-trained checkpoints. There are 15 predictions per scan per generator, 30 generator/fold/seed combinations, 6 paired segmentation arms: 923 × 30 × 6 = 166,140 rows, not 166,140 independent cases.

- **Raw:** original segmentation network (Swin-Tiny or DeepLabV3).
- **Consistency:** original frozen SAM ViT-H refines a predicted lesion box only if its mask agrees with the initial prediction; otherwise keep the initial mask. Empty inputs remain empty.
- **Alternate unconditional / gated:** attempt the other generator's consistency mask for an initially empty result, either always or subject to its confidence threshold.
- **Localizer unconditional:** independently predict a box using a BUSI-trained localizer and prompt SAM even when the raw segmentation was empty.
- **Two-stage:** the same localizer recovery, but gated by the frozen development-selected probability threshold.
- **Failure calibration:** predict Dice <0.5 (lesion) or mask >1% area (normal), comparing simple confidence, calibrated confidence, pooled learner and separate empty/nonempty learner on identical final masks.

The localizer heads use fixed ResNet18 features with separate presence and box outputs, source-only learning, and validation selection. All 15 heads recorded completion; best epoch ranged 1–19. This is not evidence that a larger or longer trained detector would necessarily generalize.

## 3. Independent BUSI-WHU segmentation results

All table values are percentages with equal linked-scan-group weighting, averaging repeated predictions within each image before group aggregation. Precision is conditional on a defined precision (nonempty prediction), so interpret it alongside empty masks and recall.

| Generator | Method | Dice | IoU | Any-overlap detection | Empty predictions |
|---|---|---:|---:|---:|---:|
| Swin | Raw | 68.70 | 57.30 | 92.84 | 4.75 |
| Swin | Consistency | 75.53 | 66.72 | 92.70 | 4.75 |
| Swin | Alternate gated | 75.63 | 66.81 | 92.84 | 4.61 |
| Swin | Alternate unconditional | 76.65 | 67.62 | 94.54 | 2.62 |
| Swin | Localizer unconditional | 76.73 | 67.52 | 97.04 | 0.00 |
| Swin | **Proposed two-stage** | **75.53** | **66.72** | **92.70** | **4.75** |
| DeepLabV3 | Raw | 65.47 | 56.12 | 85.48 | 11.92 |
| DeepLabV3 | Consistency | 69.08 | 61.03 | 85.36 | 11.92 |
| DeepLabV3 | Alternate gated | 69.08 | 61.03 | 85.36 | 11.92 |
| DeepLabV3 | Alternate unconditional | 74.14 | 65.15 | 93.48 | 2.62 |
| DeepLabV3 | Localizer unconditional | 71.94 | 62.93 | 96.26 | 0.00 |
| DeepLabV3 | **Proposed two-stage** | **69.08** | **61.03** | **85.36** | **11.92** |

Primary contrast: two-stage minus consistency = **0.00 pp Dice and 0.00 pp detection for both generators**. This is identical realized outcomes for these checkpoints and policy, not evidence of statistical equivalence in a broader population. Versus raw, the observed Dice gains are +6.83 and +3.62 pp, but any-overlap detection changes are −0.14 and −0.12 pp. Gains arise from improved overlap for existing masks, not finding more lesions. IoU≥0.5 detection improves from 70.65% to 79.64% for Swin and from 67.78% to 72.15% for DeepLabV3. Recall declines slightly while defined precision improves. Both generators' consistency Dice improvement holds in all three seed summaries.

## 4. Why did the new recovery gate do nothing?

The frozen normal-image FP >1% area constraint allowed a maximum +3 pp increase per development domain (plus lesion Dice and detection safeguards). The threshold grid was [0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.01]. For both generators every actual recover-capable localizer threshold violates at least one domain's allowed margin. For instance at 0.95, the Swin localizer increases BrEaST FP by +6.67 pp; DeepLabV3 increases BUSI FP by +4.35 pp and BUS-UCLM by +3.73 pp. The 1.01 no-action threshold is the only eligible localizer choice for both. This selection occurred on development data, before WHU scoring.

All 13,845 proposed records per generator use the consistency action. Of the initially empty raw predictions (664 Swin records spanning 185 scans; 1,652 DeepLab records spanning 308 scans), no proposed record is recovered. These counts are repeated predictions, not patient counts. The unconditional localizer activates in all 664/1,652 records; it overlaps the lesion in 91.27%/91.46% of those records (unweighted) but subset Dice is only 25.53%/24.02%. Overlapping any lesion pixel is generous; many recovered masks do not delineate it accurately. Alternate unconditional produces higher Dice than localizer unconditional for DeepLabV3 overall, demonstrating why a simple cross-model fallback is a necessary comparator.

Development LODO tables further show the trade-off (all values group-weighted, descriptive, from already exposed domains):

| Domain | Generator | Consistency lesion Dice → unconditional localizer | Normal FP >1% consistency → unconditional |
|---|---|---:|---:|
| BUSI | Swin | 75.11 → 75.55 | 35.25 → 85.08 |
| BUSI | DeepLabV3 | 75.01 → 75.49 | 38.86 → 87.85 |
| BUS-UCLM | Swin | 67.32 → 67.89 | 60.36 → 90.28 |
| BUS-UCLM | DeepLabV3 | 64.50 → 65.99 | 58.18 → 87.67 |

Unconditional recovery is therefore an unsafe default to recommend as a screening workflow. WHU cannot reveal false-positive burden in normal scans because none exist. Do not switch to an unconditional gate or relax the margin after seeing WHU results and call it independent confirmation.

## 5. Failure-risk calibration on identical masks

Brier score is the mean squared probability error (lower is better); AUROC measures ranking, not calibration. Results are group-weighted across identical two-stage masks. Failure = lesion Dice <0.5.

| Score | Swin Brier | DeepLabV3 Brier | Swin AUROC | DeepLabV3 AUROC |
|---|---:|---:|---:|---:|
| Simple uncalibrated confidence | **0.06618** | **0.06320** | 0.9300 | 0.9585 |
| Calibrated confidence | 0.10846 | 0.10734 | 0.9300 | 0.9585 |
| Pooled learned risk | 0.09540 | 0.10313 | 0.8886 | 0.9413 |
| Branch-specific (split) learned risk | 0.08424 | 0.09511 | 0.9264 | 0.9253 |

The predeclared split-minus-calibrated Brier contrast is −0.02422 Swin and −0.01223 DeepLabV3; compared with pooled risk it is −0.01116 and −0.00802. But versus the simple uncalibrated baseline Brier is worse by +0.01807 and +0.03191. The initial-empty DeepLab subgroup is worse than calibrated confidence by +0.03445. All initially empty lesion records are failures by definition here, so simple confidence's excellent performance on those records partly reflects that structural fact. The image population is lesion-only; this is not evidence that empty predictions should be treated as errors on genuinely normal ultrasound scans.

At the fixed 0.5 review threshold, split risk yields 88.83% Swin coverage / 7.06% retained failure; calibrated confidence 95.15% / 9.80%. For DeepLabV3, split 82.08% / 9.04% versus calibrated 87.90% / 11.20%. These comparisons trade off coverage and error, so do not claim superiority at an unmatched operating point. Simulated review flags are not completed clinician review.

## 6. Relation to earlier investigations

Group-weighted lesion Dice on the screened development tables and prior OASBUD audit:

| Dataset | Swin raw → consistency | DeepLabV3 raw → consistency | Status |
|---|---:|---:|---|
| BUSI | 71.97 → 75.11 | 77.01 → 75.01 | Source out-of-fold, development |
| BUS-BRA | 70.74 → 76.23 | 65.72 → 69.22 | Previously viewed, development |
| BrEaST | 63.47 → 67.93 | 56.21 → 58.59 | Previously viewed, development |
| BUS-UCLM | 65.65 → 67.32 | 64.33 → 64.50 | Previously viewed, development |
| OASBUD | 32.08 → 34.35 | 25.34 → 26.89 | Earlier independent run; now exposed |
| BUSI-WHU | 68.70 → 75.53 | 65.47 → 69.08 | New locked evaluation for this study; now exposed |

Cohort composition, scan modality and acquisition differ; OASBUD RF-derived images are especially challenging. Do not average these cohorts into a general clinical performance number. The evidence supports repeated descriptive benefits from refining already detected lesions with SAM, while domain shifts and negative-scan false positives remain unsolved. Our earlier MoE comparisons found no established advantage; neither conditional recovery nor increasingly complex risk models has yet produced a clear robust benefit over strong simple alternatives. The CNN/transformer comparisons remain confounded by architecture, decoders and initialization; the reverse direction sometimes favors CNNs.

## 7. Supervisor checklist and Q1 direction

Original supervisor commitments (from the conversation and prior audits, not a formal meeting transcript):

- [x] Evaluate transformer/MoE baselines; preserve negative findings.
- [x] Evaluate CNN architecture baselines (U-Net, Attention U-Net, ResNet-50 U-Net, DeepLabV3).
- [x] BUSI→BUS-BRA and BUS-BRA→BUSI transfer.
- [x] SAM, MedSAM, SAM2.1, SAM3 tests in earlier archive; not all repeated in this final phase.
- [x] Additional publicly available cohorts: BrEaST, BUS-UCLM, OASBUD and BUSI-WHU.
- [x] Multi-seed/fold evaluation, frozen policies and two new external evaluation stages.
- [x] Confidence-aware prompting, selective refinement, multi-domain calibration, two-stage localizer recovery and explicit simple-control comparisons.
- [x] Audit of latest independent metrics and provenance.
- [ ] Independent normal-inclusive evaluation with verified patient groups, adequate sample size and unchanged policy.
- [ ] Resolve patient IDs (especially WHU and OASBUD), mixed-label duplicate review, verify official permissions and foundation pretraining exposure.
- [ ] Stronger direct contemporary method comparison, matched training and inference conditions, boundary metrics and profiler.
- [ ] Address normal-image false-positive burden and localization failures with a development-only design; compare with simpler confidence and alternate generator.
- [ ] Patient/dependence-aware uncertainty and robustness replication.
- [ ] Final systematic literature/novelty review, supervisor-approved contribution and target journal. Q1 publication not guaranteed.

## 8. Recommended next steps, in priority order

1. **Preserve evidence and freeze all historical outputs.** WHU and OASBUD are now exposed; never treat them as fresh confirmatory tests. Complete paper draft skeleton and negative-results narrative.
2. **Acquire data before another large GPU sweep.** Identify an independent lesion-and-normal cohort with authenticated patient grouping, compatible B-mode images/masks, and explicit usage terms. Obtain patient mapping for WHU if released by authors; patient-based reanalysis is valuable but is not a new unseen evaluation. If no qualifying public set exists, seek an authorized hospital cohort via supervisor/ethics approval or narrow the paper to a methodological benchmark with transparent limitations.
3. **Prove recovery can be improved on development only.** Improve presence/localization on grouped BUSI development and evaluate additional domains with normal images. Consider a stronger modern lesion detection or dense proposal baseline, independently evaluated localization IoU, separate presence evidence and uncertainty, and an alternate-generator comparator. Use threshold and cost selection disjoint from fitting; plot the lesion recovery versus normal FP Pareto frontier. Do not simply lower the threshold or increase the model count. A gate that remains inactive is a valid negative finding.
4. **Make a prospective go/no-go decision.** Before looking at new external scores, agree with supervisor on clinically informed acceptable normal FP margin, lesion-detection gain, Dice and boundary endpoints, coverage and dependence-aware uncertainty. Compare one-feature confidence, fixed consistency, alternate fallback, and one strong published automatic-prompting baseline under a common evaluation. If development evidence does not show an improvement beyond simple baselines, stop pursuing a method-superiority claim.
5. **Lock and independently test only the final protocol.** Use a fresh patient-grouped cohort, fixed checkpoint/split/preprocessing and fixed thresholds. Report both normal and lesion endpoints with appropriate intervals, calibration, coverage, small-lesion/device subgroups and latency/memory. No target-informed model selection.
6. **Publication framing.** Recommend a rigorous cross-domain reliability benchmark and failure-mode study; maintain a conditional method contribution only if the independent recovery claim is supported. Update literature against automatic SAM prompting (APG-SAM, SAMUS and related contemporary methods; references are in the prior protocol checklist) rather than claiming the already known detection-to-SAM concept as novel.

Provisional title: *Cross-Domain Reliability of Breast Ultrasound Segmentation: Foundation-Model Refinement, Missed-Lesion Recovery, and Calibration Failure.*

## 9. Suggested explanation for the supervisor

"We completed the frozen two-stage experiment on a new public dataset, BUSI-WHU, with 923 scans after overlap screening. The original Swin and DeepLabV3 masks improved by 6.83 and 3.62 Dice percentage points after consistency-based SAM refinement. But the additional localization branch could not meet the predefined normal-image false-positive constraints in development, so the locked gate selected no recovery. Thus the two-stage method had zero incremental Dice or detection improvement. The branch-specific risk model reduced error relative to two learned calibration controls, but uncalibrated confidence remained stronger. We now have credible multi-domain results and several negative findings; the next important step is an independent normal-inclusive cohort with verified patient linkage and a better localization-versus-false-positive trade-off. This is a serious experimental finding, not a claim of clinical readiness or Q1 acceptance."

No training, external dataset download, threshold change or repository modification was carried out during this audit.
