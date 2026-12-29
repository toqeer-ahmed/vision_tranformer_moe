# False-positive constrained lesion recovery and improved localization
## Development experiment audit — 29 December 2026

**Researcher:** Toqeer Ahmed, GIKI  
**Supervisor:** Dr Khurram Jadoon  
**Input:** RETURN_fp_recovery_full.zip, previously returned failure-aware, multidomain, selective-refinement and reliability archives, and the frozen local source.

## Executive verdict

The software completed its intended experiment and correctly returned a development-only result. The spatial localizer is an improvement in proposal selectivity and on some localization endpoints, but it does not establish a useful generalizable improvement in missed-lesion recovery. Both models fail the prespecified minimum detection-gain target of +1 percentage point (pp): Swin +0.0666 pp, DeepLabV3 +0.3772 pp. The worst incremental normal false-positive (FP) changes were +1.4493 and +2.3413 pp, within the +3 pp engineering margin. The gate is active this time, unlike the previous two-stage experiment, but benefits are small. Absolute normal FP rates remain high. No external cohort was supplied and none was evaluated. Even if one had been supplied, the joint gate did not meet the engineering go/no-go criterion.

**Recommendation:** Do not proceed to a fresh independent test of this method or simply relax the thresholds. Preserve the result as a negative/limited-benefit ablation. Focus on original model false positives, missed-lesion localization under domain shift, and a credible fresh patient-linked normal-inclusive cohort. The strongest currently supported paper direction is a cross-domain segmentation reliability and failure-mode benchmark, with a conditional novel method contribution only if subsequently supported.

## 1. Provenance and execution

| Item | Value |
|---|---|
| Status | complete_development_only |
| External status | no_authorized_new_cohort |
| Archive SHA-256 | f339425186ba4edb69b05873108a6ee40dedddb7bfd88c115982f8cdbde91771 |
| Recorded commit | 612929aef990136853977be3da1d20554d1e95a2 |
| Scientific source SHA-256 | 8d273df40dda703f184cdf8d0f6798e447aae3b5e87ed092000d2a50c3e041ab |
| Frozen threshold policy SHA-256 | 6eaa92a6a4a8224ba1a60adee304c013adc455f1839d19a5ad50718dbd168b48 |
| Hardware | NVIDIA RTX A2000 12GB |
| Recorded full-process duration | 2,633.65 s (43.89 min); not cumulative research training time |
| Heads | 15 (3 seeds × 5 source folds); 42,466 trainable parameters each; best epochs 2–27, all stopped below 40 epochs; summed head training 168.38 s |
| Prior inputs | All four exact archive hashes and previous model runtime/checkpoint manifest match |
| Checkout caveat | dirty=true; the recorded scientific package hash matches the inspected source, but the returned artifact does not contain a git status/diff to identify other changes |

The checksummed return archive contains no raw images, masks, checkpoint weights or private alias keys. It is an internal numerical audit, not independent regeneration of the original pixel predictions or authentication of reference masks, patient IDs, training replay, or clinical validity.

Independent re-computation passed: ZIP CRC and all 39 payload hashes; all four predecessor archive hashes; frozen policy bytes; source package hash; all 85,794 candidate keys and exact group-disjoint assignment; all 1,178,232 holdout + LODO segmentation evaluation records (234,498 holdout and 943,734 LODO) with paired coverage, nonnegative confusion counts, and metric recomputation; 25 summary / localization / contrast tables; gate actions replayed from the exported scores; all five policies and threshold grids replayed using the unconditional candidate outcomes and grouping rules. Maximum numerical discrepancy across tested metrics and aggregate values was 4.27e−13 (mixed native and percentage-point scales). LODO counts include the same underlying holdout images already represented in the holdout table, and must not be counted as independent observations.

## 2. What we tested

We froze the ResNet18 feature extractor, using layer 2 / layer 3 spatial features to train a 28×28 lesion heatmap and image-level presence head with 15 source BUSI fold/seed runs. Training used normal hard-negative heat penalties and lesion spatial losses. A thresholded connected heatmap component yields a box, which prompts frozen SAM ViT-H. The new joint gate requires presence and spatial score at least a development-selected threshold, and heatmap/SAM overlap ≥0.25. It may only replace an initially empty raw mask. The comparator is fixed consistency refinement (SAM refinement on existing nonempty masks).

Old frozen direct-box recovery previously selected threshold 1.01 (disabled); study compares this with retuned old, cross-model recovery, direct heatmap, ungated dense recovery and presence-only alternatives. The selected joint gates are 0.90 for Swin and 0.80 for DeepLabV3. Presence-only thresholds are both 1.01. Alternate confidence thresholds are both 0.90. Retuned old-box threshold is 0.95 for Swin and 1.01 for DeepLabV3.

## 3. Development sample and weighting

These four domains had already been exposed in prior research. The holdout is a deterministic group-disjoint partition for *gate selection*, not a new hospital cohort and not a fresh independent test of the source models. BUSI uses source out-of-fold predictions. Repeated predictions are averaged by image and linked group; counts are not independent patient predictions.

| Dataset | Screened scans | Linked groups | Holdout scans | Holdout linked groups | Holdout lesion scans/groups | Holdout normal scans/groups |
|---|---:|---:|---:|---:|---:|---:|
| BUSI | 779 | 605 | 183 | 150 | 158 / 127 | 25 / 23 |
| BUS-BRA | 1,868 | 1,056 | 468 | 264 | 468 / 264 | 0 / 0 |
| BrEaST | 255 | 255 | 63 | 63 | 62 / 62 | 1 / 1 |
| BUS-UCLM | 581 | 32 | 143 | 6 | 72 / 6 | 71 / 6 |
| Total | 3,483 | 1,948 | 857 | 483 | 760 / 459 | 97 / 30 |

BUS-UCLM groups can contain both lesion and normal scans, hence class denominators overlap: the totals of endpoint-specific groups are not an additional set of patients. BUSI groups are provisional duplicates/scan groups rather than authenticated patient identifiers. One normal BrEaST group and six normal BUS-UCLM groups are particularly weak specificity evidence. Group weighting is used to avoid letting repeated predictions or high-volume patients dominate. LODO policy stress tests exclude the target development domain from threshold fitting, not from all source-model training/evaluation history.

## 4. Locked 25% development holdout: comparisons

Values are equal-linked-group weighted percentages on each domain. Dice and detection use lesion scans only; detection means any overlap with truth (not clinical patient detection). FP >1% denotes a predicted mask covering more than 1% of the image on confirmed normal scans. It is not a pixel FP rate, nor a diagnosis metric.

| Dataset | Generator | Raw Dice | Consistency Dice | Joint Dice | Joint detection change (pp) | Consistency→joint FP >1% |
|---|---|---:|---:|---:|---:|---:|
| BUSI | Swin | 72.42 | 75.64 | 75.64 | 0.00 | 31.16→32.61 |
| BUSI | DeepLabV3 | 76.79 | 74.75 | 74.75 | 0.00 | 30.43→30.43 |
| BUS-BRA | Swin | 71.38 | 76.60 | 76.60 | 0.00 | n/a |
| BUS-BRA | DeepLabV3 | 66.83 | 70.07 | 70.18 | +0.32 | n/a |
| BrEaST | Swin | 58.15 | 63.62 | 63.70 | +0.11 | 0.00→0.00 |
| BrEaST | DeepLabV3 | 48.90 | 51.41 | 51.87 | +0.65 | 0.00→0.00 |
| BUS-UCLM | Swin | 63.52 | 67.04 | 67.19 | +0.16 | 65.81→66.09 |
| BUS-UCLM | DeepLabV3 | 66.35 | 67.31 | 67.70 | +0.55 | 60.55→62.89 |

The small zero FP result for BrEaST refers to a single normal group, not perfect specificity. Its any-pixel FP rate for DeepLabV3 rises 33.33→40.00%, even though the >1% endpoint does not change. The constraint only limits incremental large-mask false positives. It does not fix existing false-positive masks: BUS-UCLM has baseline >1% FP 65.81% and 60.55%, and BUSI ~31%. In BUSI, the joint gate added only false-positive normal records for Swin and did not improve lesion detection for either generator.

### Equal-domain lesion detection gain, Dice gain and worst normal-domain FP increase vs consistency (pp)

| Method | Swin detection | Swin Dice | Swin max FP | DeepLab detection | DeepLab Dice | DeepLab max FP |
|---|---:|---:|---:|---:|---:|---:|
| Old box, unrestricted | +3.561 | +0.885 | +55.072 | +8.254 | +2.601 | +60.000 |
| Dense SAM, unrestricted | +1.162 | +0.438 | +26.667 | +2.404 | +0.894 | +26.667 |
| Alternate mask, unrestricted | +1.198 | +0.642 | +15.942 | +6.006 | +3.749 | +13.043 |
| Old frozen gate | 0 | 0 | 0 | 0 | 0 | 0 |
| Retuned old box | +0.263 | +0.076 | +3.727 | 0 | 0 | 0 |
| Alternate gated | +0.122 | +0.072 | +1.449 | +0.271 | +0.230 | 0 |
| Dense presence alone | 0 | 0 | 0 | 0 | 0 | 0 |
| **Dense joint** | **+0.067** | **+0.057** | **+1.449** | **+0.377** | **+0.242** | **+2.341** |

The proposed method passes its descriptive *relative* FP and non-degradation guardrails but fails the primary minimum detection gain ≥1 pp for both generators. Alternate gated is slightly better for Swin and avoids all added >1% FP for DeepLabV3 with very similar Dice gain. The joint gate therefore does not show clear operational value versus the simpler fallback. Unrestricted alternatives do not meet the normal FP budget; their performance is diagnostic only.

Recovered records in the holdout (not unique patients): joint Swin accepts 4 lesion prediction records and 4 normal records; all four lesion records overlap GT and all four normal records have >1% FP. Joint DeepLabV3 accepts 62 lesion records (34 overlap GT) and 30 normal records (27 >1% FP). Alternate gated DeepLabV3 accepts 28 lesion records, all overlap GT, and zero normal records. Counts are repeated predictions and not patient-level effect sizes. Presence-only gating is fully disabled for both.

## 5. Localization accuracy: old box vs dense heatmap box

These group-weighted box IoU percentages are conditional on all lesion records or initially empty raw lesion records, with missing boxes assigned zero IoU. This compares predicted bounding-box overlap to reference bounding-box geometry; it is not segmentation Dice.

| Dataset | All lesions: old→dense | Initially empty Swin: old→dense | Initially empty DeepLab: old→dense |
|---|---:|---:|---:|
| BUSI | 32.66→35.78 | 21.97→3.73 | 28.36→2.42 |
| BUS-BRA | 28.88→17.34 | 23.14→2.99 | 26.75→5.99 |
| BrEaST | 24.80→23.53 | 17.56→7.14 | 20.05→9.53 |
| BUS-UCLM | 20.48→30.86 | 10.24→19.15 | 19.03→24.55 |

Dense localization improves all-lesion mean box IoU on BUSI and BUS-UCLM; its proportion reaching IoU≥0.5 also increases on BUSI (18.59→31.32), BrEaST (14.09→20.11) and BUS-UCLM (8.57→28.55), but decreases on BUS-BRA (17.49→13.35). The key failure is poor localization on already missed lesions in three of four domains. For Swin's missed BUS-BRA lesion records, the new head proposes boxes on 48 of 119 records and the locked joint gate accepts zero. This suggests the localizer and primary segmentation share difficult domain-shift cases; it does not prove a causal mechanism. Normal proposal rates on all normal group-weighted scans fall from 100% to 23.91% BUSI, 66.67% BrEaST, 74.59% BUS-UCLM. Proposal abstention is an improvement over forced box regression; these are not final segmentation FP rates.

## 6. Robustness and limitations

- LODO joint recovery: on held-out development BUS-BRA, detection gain +0.347 pp DeepLab and 0 Swin; BrEaST +1.248 pp DeepLab and +0.106 pp Swin. Holding out BUSI or BUS-UCLM leaves fewer than two normal-support domains with ≥5 normal groups; both gates correctly disable and improvements are zero by design. These folds are policy stress tests, not independent validation.
- Fold/seed repetitions are paired on the same images. No confidence intervals, patient-level significance, equivalence or causal architectural claims are supported by this returned development-only design.
- The group split is disjoint for policy tuning only. Previous source models and public cohorts were already used; this remains exposed development data. Patient grouping and true external FP characterization remain limitations.
- A relative margin of +3 pp and minimum gain of +1 pp are engineering feasibility rules, not validated acceptable clinical trade-offs.
- The reported new localizer uses a single frozen ResNet18 representation and low-resolution heatmaps. More training/complexity is not guaranteed to improve transfer. Missing proposal or gate rejection frequently causes failures, and accepted masks can still miss GT.
- The checkout was dirty; scientific source hash consistency does not demonstrate complete cleanliness. Physical checkpoints, predictions, masks and independent patients cannot be audited from the ZIP.
- No external data were opened now. No further training or Git modification was performed during this audit.

## 7. Updated supervisor and publication checklist

- [x] Transformer and MoE comparison; preserve earlier no-established-gain finding.
- [x] CNN U-Net, Attention U-Net, pretrained CNN and DeepLabV3 baseline comparisons.
- [x] Bidirectional BUSI / BUS-BRA transfer.
- [x] Earlier SAM, MedSAM, SAM 2.1 and SAM 3 evaluation.
- [x] Additional public domains BrEaST, BUS-UCLM, OASBUD, BUSI-WHU and documented overlap screens.
- [x] Confidence prompting, selective refinement, multi-domain calibration, failure-aware recovery.
- [x] New dense localizer / FP-constrained recovery and ablation, 15 heads, completed development assessment.
- [x] Record honest null/limited-benefit outcome (go/no-go failed).
- [ ] Obtain fresh authorized normal-inclusive independent cohort with person/group linkage and sufficient normal and lesion groups.
- [ ] Resolve BUSI duplicate/label ambiguities, WHU/OASBUD grouping; document licenses and foundation model pretraining exposure.
- [ ] Improve initial normal-image FP performance; design development-only mask suppression experiment with explicit lesion recall loss bound. Start by comparing existing presence scores vs simple confidence, and measure how much of the baseline FP burden is avoidable. Use a new predeclared policy, not tuning the old result.
- [ ] If pursuing recovery, prioritize genuine localization of initially missed lesions, compare modern published automatic prompting / detector baseline, and test on grouped development folds. Do not use fresh cohort to choose method or threshold.
- [ ] Reassess scientific relevance of any gains and confidence bounds; compare direct published methods, patient-aware uncertainty, lesion size/device, boundary metrics, compute/memory/latency.
- [ ] Stop architecture expansion unless the new development experiment meets a useful predeclared operating-point criterion. Prepare a manuscript skeleton now.
- [ ] Agree with supervisor on contribution, clinically meaningful margins, fresh cohort recruitment, statistical plan, target journal and authorship. Q1 acceptance is not guaranteed.

## 8. Suggested supervisor summary

"We completed the new false-positive-constrained spatial localization experiment. The dense head proposes fewer unnecessary boxes than the older regressor and improves localization on some datasets. However, the cases we most need to recover are difficult: localization performs worse on initially missed lesions in BUSI, BUS-BRA and BrEaST. The locked joint policy limits additional false positives but improves detection by only 0.07 and 0.38 percentage points for Swin and DeepLabV3, respectively, below the prespecified 1-point target. It does not outperform simple alternatives convincingly, and baseline normal false-positive rates remain high. Consequently, the new recovery method is not ready for independent confirmation. Our next priority is reducing false positives in existing predictions and securing a fresh patient-linked normal-inclusive dataset. We should report the sequence of negative results transparently and frame the project around cross-domain reliability rather than claiming architectural superiority." 
