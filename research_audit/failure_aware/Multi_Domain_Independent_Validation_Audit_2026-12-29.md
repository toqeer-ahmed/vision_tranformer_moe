# Multi-domain calibration and independent OASBUD validation
**Independent result audit — 29 December 2026**  
**Researcher:** Toqeer Ahmed, GIKI | **Supervisor:** Dr Khurram Jadoon  
**Evidence:** RETURN_multidomain_full.zip; preceding selective and reliability return archives; frozen protocol multi-domain v1.1.

## Executive decision

**Execution succeeded; the predefined comparison is favourable descriptively, but the novel learned method has not established superiority.** The four-domain failure-risk model produces substantially lower Brier error than the identical BUSI-only meta-model on the newly evaluated OASBUD cohort: Swin 0.3692 → 0.2297 (−0.1395); DeepLabV3 0.4661 → 0.1405 (−0.3256). However, the existing simple one-minus-confidence score has still lower diagnostic Brier error and higher AUROC for both generators. Learned selection adds only +0.106 and +0.092 percentage points (pp) lesion Dice beyond the consistency fallback. Absolute OASBUD segmentation is weak, with 44–56% of prediction records yielding an empty mask on images known to contain lesions.

OASBUD has 200 images and 100 lesion records; its source paper reports 78 women. The actual release has 99 normalized distinct IDs, and the duplicate screen links them into 98 clusters. Those are **not verified patient counts**. The runner correctly withheld all independent bootstrap intervals. The new cohort is lesion-only, so normal-image false positives, specificity and presence discrimination remain unvalidated on independent data. A positive patient-level or clinical conclusion, statistical significance, superiority to simple confidence, and Q1 readiness are not established. Do not tune on OASBUD now that its outcomes have been inspected.

## 1. Integrity, provenance and completion

| Check | Observed outcome |
|---|---|
| ZIP status | complete_locked_external |
| Recorded execution duration | 670.35 seconds (11.17 minutes) |
| Code commit | 0afb5d270ba8a9ed5473deab433c7aeb8ad879ee |
| ZIP SHA-256 | 476e7170213ad1eb48b0bb5a0bec6c1d0931abeb6a3650b537a5cee50d8a5917 |
| Payload integrity | All 18 listed SHA-256 checksums match; 19 entries including checksum file; no unlisted payload |
| Historical policy | Exact reported v1 seal matches SHA-256 e9ba428ad39be0a69ad963b9c3e0333eee6b11a520fb6d476a77d9529ec513f2; hash recomputed from returned locked policy |
| Parent archives | Both uploaded prior ZIP SHA-256 values match the plan |
| Source hash | Locally recomputed multidomain/selective Python content hash matches plan (da07be2051c28f1d09b0d364de3e1fe04f825c3499edf55f5b66680633c8cc1a) |
| Model provenance | 30 generator checkpoint hashes agree between plan and runtime; 15 additional presence-classifier hashes recorded; NVIDIA RTX A2000 12GB |
| Reused models | BUSI-trained Swin-Tiny and DeepLabV3, 3 seeds × 5 folds each; frozen original SAM ViT-H; 15 presence classifiers. No training was requested in this phase. |
| Checkout status | Manifest reports dirty checkout; source hash matches inspected local implementation; other changed paths/diff not available. Do not claim a clean checkout. |
| Action lock | Manifest records a pre-score action-lock hash; private locked actions not exported, so not independently recomputed |
| Mask/weight evidence | Neither raw scans, masks nor model weights exported; audit verifies exported metrics, not regeneration of predictions or original label accuracy |

### Recalculation scope
An independently written analysis recomputed metrics directly from 84,000 per-record segmentation rows (2 generators × 15 runs × 200 scans × 7 methods × 2 calibration arms) and 12,000 risk rows (2 × 15 × 200 × 2). There are **200 distinct scans, not 84,000 independent observations**. No duplicate composite keys or missing model/seed/fold/scan/method records. Confusion counts are nonnegative and conserve lesion/prediction areas. Empty lesion predictions contribute zero Dice; undefined precision and normal endpoints remain missing. Recomputed all 28 independent comparisons, 84 seed rows, 120 paired contrasts, 4 paired Brier rows, 96 calibration rows, 860 occupied reliability-bin rows and 288 risk-coverage rows. Largest absolute discrepancy was 3.55e−14 (percentage-point aggregate). Fixed-mask failure labels match Dice < 0.5 on identical consistency masks; review flags match the locked 0.5 threshold. Raw and other common comparison methods match exactly between the two calibration arms. All independent intervals correctly absent. The development aggregate findings below are read from the returned tables, not fully regenerated: private screen exclusion identities and source pixels were not exported.

## 2. Cohort identity, domain shift and overlap

- OASBUD author release: https://zenodo.org/records/545928, source paper https://doi.org/10.1002/mp.12538. Official MD5 recorded as e2b770a6ee2f06ebe480ed0962252100. 100 lesion records × two RF scan planes; RF envelope/log-compression and physical-aspect conversion fixed before evaluation. This differs from native B-mode scanner images.
- Source reports 78 women, whereas 99 normalized published-ID groups were obtained (98 IDs with one lesion record, one ID with two). One within-cohort candidate match merges two groups, leaving 98 linked groups with 97 groups of two images and one group of six. All 200 scans retained; zero cross-cohort candidate pairs against BUSI, BUS-BRA, BrEaST and BUS-UCLM under the specified exact pixel/dHash/correlation screen. Screen cannot rule out re-crops, clinically related images or foundation pretraining.
- **Interpretation:** use image-level or provisional linked-group descriptive summaries; do not label them patient-level estimates or calculate patient-cluster intervals without an author-confirmed mapping. Do not infer identities from similar filenames.
- No normal scans are present. Normal specificity, normal-image FP rates and presence AUROC are undefined, not zero.
- Development calibration used 85,794 candidate records after screening: retained BUSI 779 (646 lesion + 133 normal), BUS-BRA 1,868 lesion, BrEaST 255 (251 lesion + 4 normal), BUS-UCLM 581 (238 lesion + 343 normal). Relative to archived rosters exclusions were 1, 7, 1 and 89 images respectively (previous and new overlap flags combined). Domains previously inspected; they are not untouched confirmatory tests.

## 3. Predefined primary endpoint: calibrated segmentation-failure risk

A lesion prediction is a failure when Dice < 0.5; on an explicitly normal scan the predefined failure would be a predicted mask covering >1% of the image. Lower Brier score is better; this is squared error of predicted failure probability, **not** segmentation Dice. Both meta-models see the same consistency mask and same binary outcome. The only comparison factor is fitting calibration on four old domains versus BUSI alone.

| Generator | BUSI-only Brier | Multi-domain Brier | Paired Δ (multi − source) | Relative error reduction | AUROC source → multi |
|---|---:|---:|---:|---:|---:|
| Swin-Tiny | 0.3692 | 0.2297 | −0.1395 | 37.8% | 0.2972 → 0.8271 |
| DeepLabV3 | 0.4661 | 0.1405 | −0.3256 | 69.8% | 0.2111 → 0.9394 |

All values weighted equally by provisional linked group, images within group and model predictions within image. No independent CIs or significance tests; descriptive primary direction holds for both generators. Fixed-mask failure prevalence 58.76% (Swin) and 67.91% (DeepLabV3). Severe source-only miscalibration and reversed ranking under domain shift partly explain the large relative improvement; not a basis for claiming a universal calibrated solution.

### Necessary simple comparator (predefined score in the protocol)

| Fixed-mask score | Swin Brier | Swin ECE | Swin AUROC | DeepLab Brier | DeepLab ECE | DeepLab AUROC |
|---|---:|---:|---:|---:|---:|---:|
| BUSI-only learned risk | 0.3692 | 0.3841 | 0.2972 | 0.4661 | 0.4824 | 0.2111 |
| Multi-domain learned risk | 0.2297 | 0.2725 | 0.8271 | 0.1405 | 0.2701 | 0.9394 |
| Existing uncertainty heuristic | 0.1746 | 0.1608 | 0.8952 | 0.1504 | 0.1407 | 0.9162 |
| One-minus-confidence | **0.0861** | **0.0400** | **0.9530** | **0.0638** | **0.0493** | **0.9776** |

The last two scores are uncalibrated heuristics; treating them as probabilities in Brier/ECE is a diagnostic comparison, not proof of calibration. Their ranking performance is nevertheless directly comparable. Learned risk does not outperform one-minus-confidence on either generator. Do not claim incremental novelty from beating only a weak BUSI-only learner.

**Post-hoc explanatory check, not a new confirmatory hypothesis:** 43.73% of Swin and 55.65% of DeepLabV3 raw predictions (linked-group weighted) are empty. For every empty raw prediction, one-minus-confidence equals 1, which almost trivially flags failures in a lesion-only cohort. When restricting descriptively to raw-nonempty prediction records and reweighting retained groups, learned risk Brier is 0.1597 vs confidence 0.1973 (Swin), and 0.1676 vs 0.2167 (DeepLabV3). AUROC still favours simple confidence slightly (0.868 vs 0.853; 0.861 vs 0.855). This exploratory conditional comparison suggests separate empty-mask/presence and nonempty-mask quality modeling may be worth studying **on development data**, with a clean future external dataset. On normal scans a valid empty mask is not necessarily a failure.

## 4. Segmentation results on OASBUD

Mean lesion scores, provisional linked-group weighting, percent. These are averages of individual checkpoint predictions, not ensemble outputs.

| Generator | Method | Dice | IoU | Any-overlap detection | IoU ≥ 0.5 | Empty prediction |
|---|---|---:|---:|---:|---:|---:|
| Swin | Raw | 32.08 | 25.09 | 51.29 | 28.54 | 43.73 |
| Swin | Ungated SAM | 34.31 | 27.91 | 51.05 | 32.14 | 44.10 |
| Swin | Consistency fallback | 34.35 | 27.94 | 51.33 | 32.18 | 43.73 |
| Swin | Multi-domain selector | **34.45** | **28.04** | 51.33 | 32.65 | 43.73 |
| Swin | Prior presence gate | 16.54 | 13.64 | 23.95 | 16.19 | 74.10 |
| DeepLabV3 | Raw | 25.34 | 20.18 | 41.11 | 23.99 | 55.65 |
| DeepLabV3 | Ungated SAM | 26.88 | 21.97 | 40.87 | 25.95 | 55.99 |
| DeepLabV3 | Consistency fallback | 26.89 | 21.98 | 41.15 | 25.95 | 55.65 |
| DeepLabV3 | Multi-domain selector | **26.98** | **22.07** | 41.11 | 26.29 | 55.65 |
| DeepLabV3 | Prior presence gate | 15.24 | 12.50 | 22.78 | 14.71 | 76.10 |

- Consistency vs raw: +2.265 pp Swin and +1.544 pp DeepLabV3. Selector vs consistency: +0.106 and +0.092 pp. No inferential intervals, and tiny incremental effect. Selector changes Dice in only 118/3,000 Swin and 42/3,000 DeepLabV3 prediction records. Swin selector improves 71 and worsens 47 changed records; CNN improves 24 and worsens 18.
- Full multi-domain gate thresholds both 0, hence exactly same scores as non-destructive selector; not proof that gating improves specificity. Prior hard gate is harmful (suppressed 63.8% and 53.9% of prediction records). It is an explicit stress comparator, not a recommended method.
- Three-seed mean grouped Dice of consistency: Swin 36.76, 34.73, 31.55; DeepLabV3 29.04, 24.67, 26.94. Selector +0.10/+0.11/+0.10 pp Swin; +0.07/+0.05/+0.17 pp CNN. Repeated seeds and folds are not independent patients.
- Swin outperforms DeepLabV3 descriptively here, but encoder/decoder/training differences still confound causal claims.
- Very low Dice is consistent with severe domain shift (raw RF-derived reconstruction and different acquisition), but no causal reconstruction/normalization ablation was run. Box-prompt refinement cannot fix a missing proposal; detection scarcely improves. Prioritize lesion localization and data quality over new refinement selection thresholds.

## 5. Review and risk-coverage

At the frozen failure-risk threshold 0.5 on the **selected** mask (no destructive action), mathematical review analysis is:

| Generator | Retained without review | Failure rate among retained | Fraction of failures flagged |
|---|---:|---:|---:|
| Swin | 86.42% | 57.73% | 14.76% |
| DeepLabV3 | 31.45% | 10.35% | 95.20% |

A high retained proportion is not inherently beneficial: Swin misses most failures; DeepLabV3 achieves lower retained risk by flagging about 69% of cases, a large coverage cost. These are repeated-record group-weighted simulated review flags, not clinical referrals or confirmed human-review outcomes. Compare at common prespecified coverage or risk target, not just one arbitrary threshold. No clinical safety claim.

## 6. Four-domain development stress test (already viewed datasets)

Leave-one-domain-out is meta-calibration stress testing, not new independent backbone training. BUSI-only comparator not reported for held-out BUSI because that would be source-contaminated.

| Held-out development domain | Swin Δ Brier (all) | DeepLabV3 Δ Brier (all) |
|---|---:|---:|
| BUS-BRA | −0.0193 | −0.0583 |
| BrEaST | −0.0128 | −0.0687 |
| BUS-UCLM | **+0.0558** | **+0.0857** |

Multi-domain calibration improves lesion-only Brier for all six generator/domain contrasts, but worsens normal-only Brier for both models on BrEaST (four normal groups only) and BUS-UCLM (29 normal groups; +0.1186 Swin, +0.1897 DeepLab). On normal-rich BUS-UCLM overall benefit reverses. Normal precision/false-positive burden therefore cannot be presumed to improve; the lesion-only independent result cannot settle this weakness. Development segmentation selection is inconsistent: DeepLabV3 BUS-BRA Dice 69.22 → 66.75 vs consistency, whereas Swin 76.23 → 76.40. BUS-UCLM lesion gains small and FP >1% remains about 58–60%. These results are exploratory, not independent tests.

## 7. Supervisor commitments and remaining research checklist

Based on the previously recorded supervisor directions and earlier confidence/selective audits (not a new meeting transcript):

- [x] Transformer baseline and MoE variations evaluated; no reliable mean MoE advantage established.
- [x] CNN comparisons (U-Net, Attention U-Net, ResNet-50 U-Net, DeepLabV3) completed in earlier phases.
- [x] Cross-dataset testing in both directions completed in the preceding reliability experiment (BUSI→BUS-BRA and BUS-BRA→BUSI).
- [x] SAM, MedSAM, SAM 2.1 and SAM 3 tested in previous confidence-aware benchmark.
- [x] More external datasets: BUS-BRA, BrEaST, BUS-UCLM, and newly scored OASBUD.
- [x] Matched multi-seed/fold comparisons and automated reproducible return archives.
- [x] Multi-domain calibration vs BUSI-only comparison; frozen independent OASBUD run.
- [x] Verify returned independent metrics and preserve positive and negative results.
- [ ] Resolve OASBUD patient linkage through author-confirmed mapping; do not guess identities.
- [ ] Secure untouched normal-inclusive external dataset with verified patient IDs, labels, provenance and usage terms.
- [ ] Improve missing-lesion localization and benchmark strong supervised baseline under common evaluation; avoid using OASBUD outcomes for model or threshold design.
- [ ] Test straightforward confidence calibration and separate presence vs nonempty-mask risk on development splits; predefine all baselines/contrasts.
- [ ] Compare at prespecified coverage and normal false-positive margins; obtain supervisor approval, defensible sample/power and dependence-aware analysis.
- [ ] Conduct one genuinely untouched external validation of final chosen method; avoid reusing OASBUD as confirmatory after viewing these results.
- [ ] Resolve reproducibility caveats (retain full source/diff/environment, regenerate representative predictions, verify patient and pretraining provenance).
- [ ] Finalize paper scope, current literature and appropriate Q1 journal fit. Do not claim novelty or acceptance in advance.

## 8. Recommended next experiment and paper positioning

**Stop new MoE variants and additional post-hoc selection on old test domains.** The most useful question is now: how can a system identify segmentation failure and recover missed lesions under ultrasound domain shift while controlling false positives on normal scans?

1. Keep raw Swin/DeepLab, fixed consistency, calibrated confidence (one-feature baseline), existing multi-domain risk, and no-gate comparison fixed. Preserve all previous results; old domains including OASBUD are development/exploratory from now on.
2. Establish a viable new proposal strategy on development only (e.g. a stronger supervised segmentation anchor and a separately trained lesion localizer to generate a prompt when the original mask is empty). Assess lesion detection, normal FP, Dice, precision/recall; no ground-truth prompts for automatic comparison; oracle separately labelled. Test whether RF-specific reconstruction effects instead need a distinct domain study, without selecting the approach on OASBUD.
3. Compare failure modeling explicitly conditional on empty/nonempty output. For the empty-output branch calibrate presence/possible missed lesion; for nonempty masks calibrate quality. Compare against simple calibrated confidence, fixed consistency, and the current full learner. Use patient/group-disjoint development splits. No claim that empty equals failure on normal scans.
4. Secure and pre-register an independent normal-inclusive external cohort before scoring. Plan fixed primary Brier and lesion-detection/normal-FP safeguards, fixed risk–coverage, paired performance intervals using authenticated groups and clear treatment of training uncertainty. Freeze inference code and decision thresholds. If no independent cohort is available, report a benchmarking/failure-mode study with appropriate modest claims rather than pretending an independent clinical validation.
5. Discuss with supervisor whether a rigorous multi-domain generalization and failure-mode study is sufficient for the intended Q1 venue, or whether they require a new method with demonstrable gains beyond robust simple baselines. The current evidence is a substantial research program, not a Q1-ready demonstrated method.

**Provisional working title (not a superiority claim):** *Cross-domain Reliability of Breast Ultrasound Segmentation: Failure Calibration, Foundation-Model Refinement, and the Limits of Transfer.*

## 9. Meeting-ready summary

“We have now tested transformer and CNN segmenters, four SAM-family models, forward/reverse transfer, additional public ultrasound datasets, and a locked multi-domain failure calibration experiment on a newly evaluated OASBUD release. Multi-domain learning improves failure-risk estimation compared with BUSI-only calibration on both generators, but simple confidence remains stronger overall, and the learned refinement adds almost no Dice beyond consistency. OASBUD exposes missed-lesion failures: only around half of lesion predictions overlap the lesion. Patient grouping and independent normal specificity are unresolved, so we are not claiming statistical or clinical superiority. The next work should prioritize better lesion localization, explicit presence/quality risk separation, meaningful baselines, and a truly untouched patient-grouped normal-inclusive cohort.”

**Decision requested from supervisor:** approve the reliability/failure-mode direction; choose whether to prioritize new cohort access or an improved lesion proposal method; agree on fixed primary endpoint and detection/FP margins before any further external evaluation.
