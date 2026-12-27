# Breast ultrasound segmentation — completed confidence-aware experiment
**Date:** 27 December 2026  
**Researcher:** Toqeer Ahmed | **Supervisor:** Dr Khurram Jadoon  
**Evidence:** RETURN_confidence_full.zip, compared with RETURN_confidence_full_partial.zip

## Executive conclusion
The full four-dataset experiment completed, including SAM 3. Frozen foundation-model refinement of predicted boxes improves the Swin generator's lesion Dice consistently across the three external cohorts with SAM ViT-H, MedSAM and SAM 2.1. The best external image-weighted Dice in this experiment comes from original SAM ViT-H with Swin-generated boxes. SAM 3 is less effective in the tested box-prompt configuration. Confidence gating reduces false alarms but also removes some true lesion predictions, especially with the CNN generator. This is an exploratory multi-dataset result, not a validated clinical method or a demonstrated novel architecture.

## 1. Evidence integrity and coverage
- Full archive SHA-256: 7d4c15b6bb78b16efe034c4f7f976f69a5c6bd15ac14faecaa5ebd49a0563cb3.
- All 12 payload checksums match; the manifest says complete and lists no incomplete models.
- All 502,690 non-SAM3 rows match the partial archive exactly; SAM3 adds 88,710 rows. There are 591,400 total prediction-metric records, not independent images.
- No duplicate composite prediction key; all 20 foundation/method combinations share exactly the same 29,570 generator/image/fold pairs, case IDs and ground-truth areas.
- Dice, IoU, precision and recall recomputed from stored confusion counts agree to floating-point precision; the largest aggregate difference is approximately 1.42e-14 percentage points. Every selected generator checkpoint is the best recorded validation lesion Dice epoch.
- Calibration grid and its selection rule independently reproduced; calibration and test image IDs are disjoint within each BUSI fold. This does not by itself certify patient independence.
- Five BUSI folds, seed 42. The five Swin checkpoints were reused and five ResNet-50 U-Net checkpoints newly trained. External images are evaluated once per source fold; metrics average these scores, not ensemble masks.
- Main code commit 1718e347bd501cb18449bbde375fcd3abeaf0e6b; dirty flag true. The reused Swin training metadata also reports a dirty tree. Retain code hashes/diffs and exact environments before claiming full reproducibility.
- SAM3 records pin source commit 8a0d491a… and checkpoint SHA-256 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e; separate Python 3.12/PyTorch 2.10 CUDA 12.8 bf16 worker. These are recorded provenance, not independently regenerated predictions.

| Dataset | Unique images | Lesion images | Normal images | Recorded cases |
|---|---:|---:|---:|---:|
| BUSI | 780 | 647 | 133 | 780 image IDs (not verified patient IDs) |
| BUS-BRA | 1875 | 1875 | 0 | 1064 |
| BrEaST | 256 | 252 | 4 | 256 |
| BUS-UCLM | 670 | 260 | 410 | 37 |
| Total | 3581 | 3034 | 547 | Not pooled as unique patients |

BUS-UCLM excludes 13 of 683 released images due to image/mask dimension mismatch, including four lesion and nine normal images; one case is lost. Two source/external candidate near-duplicate pairs were flagged. Excluding the affected cases leaves 628 images; on that subset, Swin patient-weighted Dice gains for ungated MedSAM, SAM2.1, SAM and SAM3 are +2.58, +2.72, +1.85 and +0.20 pp respectively. No clinician reviewed the duplicate groups; BUSI has eight mixed-label groups. All external datasets have been inspected previously.

## 2. Main results (image-weighted lesion Dice, %)
Predicted box prompts require no target ground-truth mask. Raw = supervised generator alone; ungated = frozen SAM refines its predicted box; consistency = source-calibrated confidence gate plus fallback to generator when the refiner disagrees. pp = percentage points.

| Generator / method | BUSI | BUS-BRA | BrEaST | BUS-UCLM |
|---|---:|---:|---:|---:|
| Swin raw | 71.22 | 69.41 | 63.37 | 63.74 |
| Swin gate only | 71.06 | 69.07 | 63.05 | 63.46 |
| Swin + SAM | 73.92 | 75.30 | 68.06 | 67.76 |
| Swin + MedSAM | 76.78 | 73.05 | 66.62 | 67.04 |
| Swin + SAM 2.1 | 73.17 | 74.18 | 66.75 | 67.19 |
| Swin + SAM 3 | 67.37 | 67.78 | 63.86 | 64.31 |
| Swin + SAM consistency | 74.38 | 75.25 | 67.75 | 67.62 |
| Swin + MedSAM consistency | 76.64 | 72.68 | 66.26 | 66.70 |
| Swin + SAM 2.1 consistency | 73.97 | 74.18 | 66.51 | 66.88 |
| Swin + SAM 3 consistency | 70.43 | 70.05 | 64.31 | 64.29 |
| ResNet-50 U-Net raw | 73.75 | 58.46 | 51.23 | 62.77 |
| ResNet-50 U-Net gate only | 73.46 | 55.95 | 49.58 | 61.45 |
| ResNet-50 U-Net + SAM | 70.81 | 60.60 | 52.69 | 63.85 |
| ResNet-50 U-Net + MedSAM | 75.96 | 59.32 | 51.91 | 63.81 |
| ResNet-50 U-Net + SAM 2.1 | 72.31 | 59.96 | 52.20 | 64.08 |
| ResNet-50 U-Net + SAM 3 | 67.94 | 56.98 | 51.00 | 62.89 |
| ResNet-50 U-Net + SAM consistency | 71.82 | 58.35 | 50.70 | 62.35 |
| ResNet-50 U-Net + MedSAM consistency | 75.68 | 56.72 | 50.20 | 62.44 |
| ResNet-50 U-Net + SAM 2.1 consistency | 72.91 | 57.56 | 50.37 | 62.57 |
| ResNet-50 U-Net + SAM 3 consistency | 70.99 | 55.69 | 49.41 | 61.54 |

With Swin, SAM ViT-H gives +5.89 pp BUS-BRA, +4.69 pp BrEaST, +4.02 pp BUS-UCLM, compared to raw. ResNet-50 U-Net has higher BUSI raw Dice but weaker BUS-BRA and BrEaST. SAM does not rescue poor initial localization: the CNN gains are smaller. Box and ellipse mask controls perform worse than raw masks on external cohorts, indicating that simply filling prompts is not the explanation. These results cannot isolate a causal encoder effect, as decoders and training histories differ.

### Patient-weighted paired bootstrap (10000 draws, conditional on trained checkpoints)
For Swin ungated SAM vs raw: BUS-BRA +5.76 pp [5.26,6.25], BrEaST +4.70 [3.85,5.56], BUS-UCLM +2.13 [0.23,4.00]. For Swin ungated SAM3 vs raw: BUS-BRA −1.62 [−2.12,−1.13], BrEaST +0.49 [−0.46,1.32], BUS-UCLM +0.06 [−1.32,1.16]. SAM3 consistency fallback gives +0.58 [0.32,0.83] on BUS-BRA relative to raw. These intervals account for patient clustering on the specified cohorts but are unadjusted for multiple comparisons, do not account for training uncertainty, and are exploratory because cohorts were previously inspected.

## 3. Confidence-aware prompting
The generator predicts a mask; a box is extracted; frozen SAM refines the mask. Gating suppresses uncertain predictions. The consistency rule checks mask agreement (IoU at least 0.25) and area ratio between 0.25 and 4; if it rejects the refinement on an accepted case it falls back to the raw mask. Thresholds were selected using BUSI inner validation only, minimizing normal-image false positives subject to at most 1 pp lesion Dice and 3 pp detection loss. Selected thresholds: Swin [0,0,0.7,0,0]; CNN [0,0.7,0.8,0.6,0]. A confidence score is not a calibrated probability.

| BUS-UCLM | Lesion Dice | Any-mask normal FP | Detection |
|---|---:|---:|---:|
| Swin raw | 63.74% | 72.83% | 92.54% |
| Swin gate only | 63.46% | 67.46% | 91.69% |
| Swin + SAM ungated | 67.76% | 72.63% | 92.38% |
| Swin + SAM consistency | 67.62% | 67.46% | 91.69% |
| CNN raw | 62.77% | 49.07% | 83.77% |
| CNN gate only | 61.45% | 35.66% | 80.31% |
| CNN + SAM ungated | 63.85% | 48.98% | 83.92% |
| CNN + SAM consistency | 62.35% | 35.66% | 80.31% |

The Swin+SAM consistency method improves Dice relative to raw by 3.88 pp and drops normal FP by 5.37 pp, but normal FP remains very high. Gate-only CNN BUS-BRA lesion Dice drops by 2.51 pp and detection by 5.30 pp, so source-calibrated constraints do not transfer. On UCLM, Swin+SAM normal FP for masks larger than 1% of image falls from 61.85% to 58.59% with consistency. BUS-BRA contains no normals; BrEaST has only four, so neither supports meaningful specificity claims. Gated empty masks are not clinical abstention.

## 4. SAM3 and compute
SAM3 was tested as a frozen box-prompt refiner; no text-prompt, fine-tuned or SAM3.1 comparison in this archive. With Swin, its BUS-BRA ungated Dice is 67.78% vs 75.30% for original SAM; consistency fallback raises it to 70.05%. Newer architecture does not guarantee better performance in this configuration.

| Foundation model | Recorded workload minutes | Peak allocated GPU memory (GiB, approx.) |
|---|---:|---:|
| SAM ViT-H | 121.10 | 5.60 |
| MedSAM ViT-B | 95.81 | 2.71 |
| SAM2.1 Hiera-large | 42.32 | 1.42 |
| SAM3 | 64.10 | 5.69 |

These are model-specific workload totals including evaluation variants, not single-image latency. SAM3 runs under a separate environment and mixed precision; direct controlled speed comparison requires a harmonized protocol.

## 5. Supervisor checklist (as of this archive)
- [x] BUSI to BUS-BRA external evaluation.
- [x] Transformer and CNN architectures tested (Swin, earlier U-Net/Attention U-Net/ResNet-50 U-Net).
- [x] SAM, MedSAM, SAM2.1 and SAM3 tested.
- [x] Additional public datasets BrEaST and BUS-UCLM evaluated.
- [x] Predicted-box prompting and confidence-aware ablations.
- [x] Reported raw, box/ellipse controls, ungated, gate-only and consistency variants.
- [ ] Reverse BUS-BRA to BUSI source-to-target experiment; report normal-image limitations.
- [ ] Independent duplicate/label review and verified patient grouping where available.
- [ ] Strong CNN comparator (e.g. nnU-Net 2D), plus matched encoder/decoder control.
- [ ] Three or more seeds, clean pinned code and exact reproducibility.
- [ ] Calibrated lesion-presence / uncertainty method with meaningful miss-rate versus false-alarm trade-off.
- [ ] Fully reserved external evaluation cohort(s) never used for model/threshold decisions.
- [ ] Verify foundation-model training exposure, licenses and source manifests.
- [ ] Prespecified statistical analysis, boundary metrics and fair compute profiling.
- [ ] Confirm novelty against the latest literature.

## 6. Suggested Q1-oriented plan
Treat the present data as discovery evidence; do not select thresholds on BUS-BRA, BrEaST or BUS-UCLM after seeing scores. Preserve the ZIP and current protocol. No need for another MoE variant. The scientific hypothesis to test is whether reliable lesion localization and uncertainty-aware refinement improve transfer across hospitals without increasing false alarms or missed lesions.

1. Freeze an independently reviewed group split, a candidate untouched external cohort, a clean repository revision, primary endpoints (patient-level Dice, lesion detection and normal-image FP), clinically motivated error trade-offs, and analysis plan. Confirm supervisor's preferred outcome before training.
2. Compare a strong modern CNN such as nnU-Net 2D to Swin under matched data splits; if making causal encoder claims, use a matched decoder and controlled pretraining, not just a model leaderboard.
3. Train an independent lesion-presence head or classifier on source development data, calibrate confidence there, and test a risk/coverage or detection/FP operating curve. Compare raw, box/ellipse, ungated SAM, gate only, fallback and new method. Include original SAM ViT-H and SAM2.1 as strongest accuracy/efficiency candidates, SAM3 as a reference; select primary method on development data only.
4. Repeat with three or more seeds and test reverse transfer. Measure patient-level and seed-level uncertainty separately, report effect sizes/CIs and multiplicity corrections for planned comparisons. Avoid pooling repeated folds as independent patients.
5. Run one locked confirmatory evaluation on the reserved external dataset; report all failures, false positives, missed lesions and computational cost. Check current literature for comparable protocols and actual novelty. Q1 suitability depends on the strength of the evidence and venue scope, not the number of architectures.

**Suggested working title (provisional):** Confidence-Aware Automatic Prompting for Cross-Dataset Breast Ultrasound Segmentation: A Multi-Cohort Study.

**Supervisor message:** We now have results for all requested SAM versions and CNN comparisons across BUSI, BUS-BRA, BrEaST and BUS-UCLM. Swin-generated prompts with original SAM gave the best image-weighted external Dice, while SAM3 was not superior. Source-calibrated gating reduces false alarms but does not reliably preserve detection across cohorts. I propose focusing the next stage on reliable automatic lesion-presence and refinement with a stronger CNN control, multiple seeds and a locked external validation cohort, rather than further MoE development.

## Audit scope
This audit independently recalculates stored metrics, checks pairing and archive integrity, and verifies calibration and checkpoint selection records. It is not an independent inference rerun from original images/model weights. No files in the archive or GitHub repository were changed. The results are exploratory, and neither clinical deployment nor acceptance in a Q1 journal is established.
