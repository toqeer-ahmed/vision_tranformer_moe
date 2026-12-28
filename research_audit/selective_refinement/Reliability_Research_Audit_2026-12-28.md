# Breast ultrasound segmentation — completed reliability experiment
**Researcher:** Toqeer Ahmed | **Supervisor:** Dr Khurram Jadoon  
**Date:** 28 December 2026  
**Evidence:** RETURN_reliability_full.zip; comparison with Confidence_Aware_SAM_Research_Audit_2026-12-27.md

## Executive conclusion

The full reliability experiment finished successfully. It contains 105 completed training runs, two directions of cross-dataset transfer, three independent training seeds on fixed grouped folds, three segmentation generators and two frozen foundation models. An independent recomputation confirms the stored comparison metrics. The new result is scientifically useful even though the proposed presence gate fails: automatic SAM box refinement consistently improves Swin's lesion Dice on all three external cohorts, but a hard lesion-presence classifier calibrated only on BUSI dramatically reduces detection and Dice on BUS-BRA and BrEaST. A simpler consistency fallback is the strongest tested Swin variant on BUS-BRA, although its incremental improvement over ungated SAM is small. CNNs are competitive or better in the reverse transfer direction. These are exploratory findings, not a proven architecture advantage, clinical validation, or a confirmed novel method.

## 1. Completion and integrity

- Manifest status: complete. Completed foundations: original SAM ViT-H and SAM 2.1 Hiera-large; no incomplete foundations in this run. MedSAM and SAM 3 were evaluated in the previous experiment, not repeated here.
- All 22 payload SHA-256 checksums match. ZIP SHA-256: `6855b1e9d12175df1f595298f868a670011a91f5177199df293fe7ff54d1d84d`.
- Independently verified 105 unique completed training records, 3,626 epoch records, and all 105 checkpoint selections against the recorded maximum validation selection score. No smoke run is included in full training results. The run uses seeds 42, 123 and 2026.
- Independently checked source-only validation calibration grids for all 45 forward generator runs, including temperature selection, threshold eligibility and final threshold selection. The 45 reverse generator runs contain no presence probabilities.
- Recomputed Dice, IoU, precision, recall, overlap detection and false-positive metrics from stored confusion counts for 1,989,720 rows. Matched image identifiers, cluster identifiers and ground-truth areas across methods; verified repeated coverage and disjoint source validation/test image IDs; tested whether the saved fallback and gated rows match their underlying prediction records. Aggregate comparison, per-seed/sensitivity summary and paired point estimates agreed to a maximum absolute difference of approximately 1.42 × 10⁻¹⁴ percentage points. This is a numerical audit of saved outputs, not a new GPU inference run. The archived confidence interval estimates are reported below as supplied; their bootstrap endpoints were not independently regenerated.
- Recorded code commit: `2b0343e3fe317237ed9ad4f25f41b64ab84282c3`. The working tree was dirty before and after the run; source hash `97dc358aaa4f3bea922b756b36eacd6e0432e00456ae75ef9ab765985b875dd6` was recorded. Do not treat this as a clean reproduction of the commit alone.
- Manifest reports a successful repeat-identical smoke gate, but the full archive's repeat_smoke.json is empty. All 90 segmentation training records also report a nondeterministic CUDA NLL-loss warning under warn-only mode. Short smoke repeatability is not evidence of bitwise reproducibility of all training. Checkpoint hashes are recorded but weight files are not in this ZIP.
- HD95 was disabled; it cannot be reported from this experiment.

### 1.1 Workload and elapsed compute

| Component | Count |
|---|---:|
| BUSI-trained segmentation models | 3 architectures × 5 folds × 3 seeds = 45 |
| BUSI-trained lesion-presence models | 5 folds × 3 seeds = 15 |
| BUS-BRA-trained segmentation models | 3 architectures × 5 folds × 3 seeds = 45 |
| Total training runs | **105** |
| Segmentation base image/model/fold/seed records | 185,040 |
| All prediction-variant rows | 1,989,720 |

Training recorded about 28.24 hours (forward including presence 7.65 h, reverse 20.59 h); generator inference 0.83 h; foundation refinement 3.67 h (SAM 2.48 h, SAM2.1 1.19 h). These recorded stages sum to about 32.74 h, excluding other overheads. More than 24 hours on the RTX A2000 12 GB was therefore expected for this workload; it was not evidence of a stalled job. Peak foundation inference allocated memory was about 5,763 MiB for SAM and 1,477 MiB for SAM2.1. Workload time is not a controlled per-image latency benchmark.

## 2. Data and research protocol

| Dataset | Images | Lesion images | Normal images | Evaluation grouping |
|---|---:|---:|---:|---|
| BUSI | 780 | 647 | 133 | 606 screened duplicate groups, not verified patient IDs |
| BUS-BRA | 1,875 | 1,875 | 0 | 1,064 patients; 1,060 linked patient groups |
| BrEaST | 256 | 252 | 4 | case/linked groups |
| BUS-UCLM | 670 | 260 | 410 | 37 retained cases |
| Total | 3,581 | 3,034 | 547 | Not a total of unique patients |

BUS-UCLM excluded 13 image/mask dimension mismatches from its 683 released images. Two candidate overlaps with the source are flagged. BUSI duplicate groups include eight mixed-class groups and require independent human review. The sensitivity subset excluding overlap-flagged cases contains 628 UCLM images: Swin raw vs SAM consistency-only lesion Dice 64.37% vs 67.75% (group-weighted 63.33% vs 65.10%). This supports the direction of the result but cannot certify absence of leakage. All four datasets have been inspected previously, so none of these results is a new untouched confirmatory test.

**Directions:** forward (train BUSI, evaluate out of fold on BUSI and externally on BUS-BRA, BrEaST, BUS-UCLM); reverse (train BUS-BRA, evaluate out of fold there and externally on BUSI). BUS-BRA contains only lesion images, so no presence gate was fitted in reverse.

The segmentation generators are Swin-T (29.29M parameters), ResNet-50 U-Net (32.52M), and DeepLabV3 (39.63M). Max epochs 50, batch size 8; independent presence model 11.18M, max epochs 25. Pretraining, decoder and architecture differ; this is a comparison of complete pipelines rather than a controlled causal encoder experiment.

## 3. What the methods actually do

1. **Raw:** the trained segmentation model directly predicts the lesion mask.
2. **Ungated SAM:** derive an automatic bounding box from the generator mask and ask a frozen SAM to refine it, without relying on a ground-truth prompt.
3. **Consistency-only:** accept the SAM refinement if it satisfies the agreement rule (mask IoU ≥ 0.25 and refined/raw area ratio 0.25–4); otherwise keep the raw generator prediction. This does not reject the whole image as normal.
4. **Heuristic gate:** use an existing generator-confidence threshold; if it fails, output an empty mask.
5. **Presence gate:** train a separate lesion-presence classifier on the BUSI training fold. Temperature-calibrate and select a threshold on inner validation data, permitting at most a 1 pp lesion Dice and 3 pp overlap-detection reduction relative to the raw prediction in validation. Apply the hard threshold to predictions; below threshold, replace the entire mask with an empty mask. The learned gate measures estimated presence, not mask quality.

All external results here evaluate frozen source-derived policies, not thresholds tuned on the external scores. The policy was examined after results; any newly chosen operating point or policy must be evaluated on a genuinely independent set.

## 4. Forward results — lesion Dice (%)

Image-weighted mean of per-image Dice across evaluated folds/seeds. External scores average predictions from separately fitted models, not the Dice of a fused ensemble mask. pp = percentage points.

| Generator / method | BUSI | BUS-BRA | BrEaST | BUS-UCLM |
|---|---:|---:|---:|---:|
| Swin raw | 71.10 | 70.34 | 63.53 | 64.56 |
| Swin + SAM ungated | 73.12 | 75.57 | 67.95 | 68.24 |
| **Swin + SAM consistency-only** | **74.03** | **75.98** | 67.94 | **68.31** |
| Swin + SAM heuristic consistency | 73.91 | 75.84 | 67.71 | 68.08 |
| Swin + SAM presence consistency | 73.43 | 62.72 | 55.71 | 67.91 |
| Swin + SAM2.1 consistency-only | 73.36 | 74.90 | 66.75 | 67.63 |
| ResNet-50 U-Net raw | 74.23 | 63.71 | 52.88 | 64.46 |
| ResNet-50 U-Net + SAM consistency-only | 72.01 | 66.42 | 53.98 | 64.63 |
| DeepLabV3 raw | **76.21** | 65.65 | 56.22 | 66.38 |
| DeepLabV3 + SAM consistency-only | 73.92 | 69.16 | 58.58 | 67.53 |

**Swin + SAM consistency-only versus Swin raw:** +2.93 pp BUSI, +5.64 pp BUS-BRA, +4.41 pp BrEaST, +3.75 pp BUS-UCLM. The effect holds descriptively for every seed on each of the three external datasets. BUS-BRA raw → refined: seed 42, 70.70 → 76.55; seed 123, 69.16 → 74.68; seed 2026, 71.16 → 76.70.

The simpler ungated SAM explains most of the gain. Consistency-only adds just +0.41 pp BUS-BRA, −0.01 pp BrEaST and +0.07 pp BUS-UCLM over ungated SAM. Thus the evidence is stronger for foundation refinement than for novelty or large gains from the fallback rule itself.

The earlier single-seed confidence experiment found Swin + ungated original SAM Dice of 75.30%, 68.06% and 67.76% on the same three external datasets. Here the corresponding scores are 75.57%, 67.95% and 68.24%, with new training and three seeds. These are broadly consistent observations rather than directly paired improvements from the prior protocol.

### 4.1 Group-weighted change and uncertainty

| Cohort | Swin + SAM consistency − raw (pp) | Recorded 95% cluster-bootstrap interval | Lesion clusters |
|---|---:|---:|---:|
| BUSI | +3.10 | [2.19, 4.06] | 514 (screened image groups) |
| BUS-BRA | +5.47 | [5.04, 5.92] | 1,060 |
| BrEaST | +4.41 | [3.61, 5.22] | 252 |
| BUS-UCLM | +2.07 | [0.54, 3.68] | 35 |

Paired estimates recomputed independently. Intervals are the recorded cluster-bootstrap intervals, conditional on the fitted models and these cohorts. They are not multiplicity-adjusted, do not capture all training uncertainty, and are not confirmatory p-values. Repeated predictions are not independent patients. The smaller patient/group-weighted UCLM effect matters because case image counts are unequal.

## 5. The key negative result: hard presence gating does not generalize

Within the same Swin + original SAM consistency pipeline, compare before and after imposing the new presence classifier's hard gate.

| Cohort | Lesion Dice before → after | Lesion overlap detection before → after | Normal FP-any before → after |
|---|---:|---:|---:|
| BUSI | 74.03 → 73.43 | 95.62 → 94.69 | 49.37 → 24.81 |
| BUS-BRA | 75.98 → 62.72 | 96.84 → 79.02 | Not defined |
| BrEaST | 67.94 → 55.71 | 89.13 → 72.38 | 58.33 → 6.67 (only 4 normal images) |
| BUS-UCLM | 68.31 → 67.91 | 92.49 → 91.92 | 68.62 → 65.32 |

Overlap detection is the percentage of lesion images with any overlap between prediction and reference, not clinical cancer detection or diagnostic sensitivity. Normal FP-any counts any predicted lesion pixel on a normal image; also report a meaningful area threshold (e.g. >1% of image) as a separate endpoint. BUS-BRA has no normal images, so false-positive image rate is undefined.

In simple terms, the presence classifier is like a receptionist who decides whether the segmentation expert is allowed to work. On BUSI it filters many false alarms, but in unfamiliar ultrasound domains it incorrectly stops segmentation for real lesions. A temperature-calibrated source score is not automatically a calibrated target-domain score. The recorded group-weighted BUS-BRA change is −12.23 pp Dice [−13.04, −11.41] and −16.41 pp overlap detection [−17.53, −15.31]. BrEaST group-weighted Dice change is −12.23 pp [−14.27, −10.25]. UCLM group-weighted Dice change is −0.50 pp [−0.86, −0.22] and FP-any −3.70 pp [−4.86, −2.70]. These are observed trade-offs, not a clinical safety certification.

### 5.1 Presence classifier calibration (recorded aggregate probabilities)

| Cohort | Brier score (lower better) | ECE (lower better) | ROC-AUC |
|---|---:|---:|---:|
| BUSI | 0.041 | 0.022 | 0.969 |
| BUS-BRA | 0.174 | 0.312 | Undefined: all lesion |
| BrEaST | 0.180 | 0.318 | 0.994 (4 normals) |
| BUS-UCLM | 0.454 | 0.508 | 0.848 |

The archived calibration summary pools/averages probabilities; the actual gates were applied model by model. AUC measures ranking ability, whereas calibration assesses whether predicted probabilities are trustworthy. The UCLM result demonstrates how acceptable ranking can coexist with very poor calibration. Even the high BrEaST AUC must be interpreted with caution (only four normal cases). The external score distributions are not appropriate data for tuning another claimed zero-shot policy.

## 6. Reverse transfer — BUS-BRA → BUSI

| Generator | BUS-BRA out-of-fold lesion Dice | BUSI external raw lesion Dice | BUSI + SAM consistency Dice | BUSI + SAM2.1 consistency Dice | Raw BUSI normal FP-any |
|---|---:|---:|---:|---:|---:|
| Swin | 86.60 | 67.47 | 68.14 | 68.87 | 99.50 |
| ResNet-50 U-Net | 89.90 | 68.74 | 65.87 | 67.95 | 98.70 |
| DeepLabV3 | 89.88 | **69.61** | 67.28 | 69.29 | 98.75 |

All three generators predict a lesion on almost every BUSI normal image in this direction; the source contains no normal images. At an area threshold greater than 1%, raw normal FP rates remain 97.74%, 93.83% and 91.48%, respectively. This is an important data-distribution limitation. The direction changes the raw model ranking; we cannot claim that Swin or transformers generally outperform CNNs or that adding SAM always helps.

## 7. Progress against the supervisor's requests

| Requirement | Status and evidence |
|---|---|
| Train on BUSI and test on BUS-BRA | Complete across several protocols; latest 3-seed grouped run |
| Train on BUS-BRA and test on BUSI | Complete in this archive for all three generators plus SAM/SAM2.1 refinements |
| Compare non-transformer architectures | Complete: previous U-Net/Attention U-Net and ResNet-50 U-Net; current stronger DeepLabV3 |
| Test SAM, MedSAM, SAM2 family and SAM3 | Complete in 27 Dec archive; current run repeats SAM ViT-H and SAM2.1. SAM3.1 and other medical variants not yet tested |
| Additional public datasets | Complete for BrEaST and BUS-UCLM; both previously inspected, more independent data needed |
| Multiple seeds and grouped folds | Complete for 3 seeds × 5 folds, with caveats about exact deterministic behavior |
| Confidence-aware prompting | Tested both heuristic and trained presence gating, consistency fallback; hard gate does not transfer reliably |
| Establish a reliable novel method | Not complete — the benefit mostly comes from SAM refinement; existing confidence method fails on important cohorts |
| Independent confirmation / Q1-ready evidence | Not complete |

Earlier Phase 9B's MoE stability claim must not be revived: subsequent protocol correction and dependence-aware audit invalidated the stronger claims. Preserve MoE as a historical negative result. The current experiment is evidence about generator/refiner pipelines, not MoE.

## 8. Prioritized next steps (do not launch another full grid now)

### P0 — secure and freeze the evidence, no GPU
- [ ] Preserve returned ZIP, current code diff/source snapshot, environment lock, per-run logs, split and actual trained checkpoints on the remote machine. Do not commit credentials, dataset images, or huge checkpoint files.
- [ ] Freeze current findings as exploratory; retain negative results. Resolve clean Git revision and deterministic implementation warnings; preserve prior protocols and manifests.
- [ ] Resolve candidate duplicate/source-overlap groups with two independent reviewers. Verify licenses, data provenance and potential foundation-model pretraining exposure.
- [ ] Identify and reserve a genuinely untouched patient-level external dataset, ideally including both normal and lesion scans. Check actual access, data rights, annotation quality, cohort sizes and overlap. Do not promise a specific public dataset without checking these conditions.
- [ ] Conduct a targeted literature review of automatic SAM prompting, uncertainty-aware segmentation, selective prediction, breast ultrasound external validation and domain-shift calibration. Assess whether a proposed contribution is actually distinct from published methods.
- [ ] Agree with supervisor on the primary endpoint, detection constraint and clinically motivated false-positive threshold; plan dependence-aware uncertainty, sample size/power, preregistered contrasts and multiplicity handling. Explicitly define any inference about encoder versus decoder.

### P1 — a focused new method (development only)
Hypothesis: under domain shift, an uncertainty-aware selective refinement rule that preserves the raw mask or flags a case for review instead of forcing an empty mask may mitigate the observed loss of lesion overlap while retaining refinement gains. This is an untested hypothesis, not an established contribution.

- [ ] Use existing checkpoints first; no full retraining unless necessary. Use source development splits and, if multi-domain training/calibration is proposed, a separately designated development cohort, never the reserved test cohort.
- [ ] Compare raw Swin and DeepLabV3, ungated SAM, SAM2.1, consistency-only, heuristic gate and presence hard gate as controls.
- [ ] Test a selective-refinement candidate using generator/refiner disagreement and calibrated confidence. When uncertain, keep the raw prediction or flag uncertainty rather than silently removing a lesion. Treat review/abstention rate as a distinct outcome; do not count abstained cases as successful predictions.
- [ ] For specificity, explore a separate normal-vs-lesion decision policy only with normal-inclusive development data; predefine acceptable loss of detection, quantify the trade-off and preserve masks when uncertain. Compare to simple confidence/area controls.
- [ ] Report lesion Dice/IoU, overlap detection and IoU≥0.5, normal FP-any and FP above area threshold, risk-coverage, calibration, per-patient results, runtime and memory. Add boundary metrics such as HD95 only with a clearly specified evaluation rule including empty masks.
- [ ] Freeze one candidate and a modest set of pre-specified baselines after development. If making a causal transformer-vs-CNN claim, run decoder-matched and pretraining-matched controls. Otherwise clearly limit the interpretation to pipeline comparisons.

### P2 — independent confirmation and paper
- [ ] Run the locked candidate and controls once on a reserved external dataset. Estimate patient-clustered effect sizes and account for training-seed/fold dependence; include uncertainty, all missed lesions and false alarms. Avoid tuning after seeing those results.
- [ ] Test a well-tuned strong segmentation anchor under an explicitly comparable protocol (e.g. nnU-Net or a controlled modern CNN), if required for the selected research question; report contextual versus direct literature comparisons.
- [ ] Establish whether the method adds measurable benefit beyond ungated SAM and simple fallback. If not, frame the paper honestly as a generalization and failure-mode study; do not manufacture novelty.
- [ ] Prepare reproducible artifacts, ablation results, limitations, data and code availability, and the manuscript following relevant imaging-AI reporting guidance. Q1 submission is a goal, not a guarantee.

## 9. Suggested paper positioning and supervisor discussion

**Working title (not a claim of validated superiority):** *When Confidence Fails Under Domain Shift: Evaluating Automatic SAM Refinement for Cross-Dataset Breast Ultrasound Segmentation.*

**Research question:** Can automatic foundation-model refinement improve cross-dataset lesion segmentation while avoiding the loss of lesion detection caused by miscalibrated hard confidence gates?

**Meeting summary:** We completed the reverse transfer, added DeepLabV3, evaluated three seeds per fold and tested a learned lesion-presence classifier. Original SAM refinement of Swin masks improved BUS-BRA Dice from 70.34% to 75.98%, with improvements on BrEaST and BUS-UCLM. But the new hard presence gate dropped BUS-BRA Dice to 62.72% and overlap detection to 79.02%. CNNs also lead the raw models when training on BUS-BRA and transferring to BUSI. The next step should be a targeted, leakage-controlled study of selective refinement and confidence under dataset shift, validated on a genuinely independent cohort. I recommend pausing large architecture sweeps and confirming the plan with the supervisor.

**Audit boundaries:** This report uses the provided ZIP and prior audit, not a fresh inference run or a new external literature search. It verifies recorded outputs, not original segmentation masks, actual checkpoint weights, dataset licensing, all provenance claims, training exposure or clinical performance. No remote GPU, dataset files or GitHub repository were changed.
