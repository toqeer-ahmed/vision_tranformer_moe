# Master research credibility report

**Project:** breast-ultrasound lesion segmentation, BUSI → BUS-BRA (`toqeer-ahmed/vision_tranformer_moe`, HEAD `1926e30`, local tag `protocol-v2.1`).
**Date:** 2026-12-12.
**Role:** independent pre-submission review. No training, GPU use, downloads, deletions, commits, or changes to code, configs, splits or results.

**Labels**
- **VF:** verified fact (re-derived from artifacts in this audit, or verified on the original source).
- **RNV:** reported but not independently verified here.
- **INT:** interpretation.
- **HYP:** hypothesis.
- **PLAN:** planned work.
- **ME:** missing evidence.

**Companion documents**
- [SUPERVISOR_COMMITMENT_CHECKLIST.md](SUPERVISOR_COMMITMENT_CHECKLIST.md)
- [EXPERIMENT_COMPLETION_MATRIX.md](EXPERIMENT_COMPLETION_MATRIX.md)
- [METHODOLOGY_AND_STATISTICAL_AUDIT.md](METHODOLOGY_AND_STATISTICAL_AUDIT.md)
- [LITERATURE_AND_2026_BENCHMARK_REVIEW.md](LITERATURE_AND_2026_BENCHMARK_REVIEW.md)
- [RESEARCH_CONTRIBUTION_AND_NOVELTY.md](RESEARCH_CONTRIBUTION_AND_NOVELTY.md)
- [PROTOCOL_V3_RECOMMENDATIONS.md](PROTOCOL_V3_RECOMMENDATIONS.md)
- [NEXT_EXPERIMENT_ROADMAP.md](NEXT_EXPERIMENT_ROADMAP.md)
- [SUPERVISOR_MEETING_BRIEF.md](SUPERVISOR_MEETING_BRIEF.md)
- [FINAL_MASTER_CHECKLIST.md](FINAL_MASTER_CHECKLIST.md)

**Evidence:** `evidence/scripts/` (re-verification and duplicate-screen scripts) and `evidence/outputs/` (CSV and JSON).

---

## 1. Sources located

**Requested files that exist (VF):**
- `COMPLETE_RESEARCH_JOURNEY.md` and `PHASE9_FINAL_REPORT.md` (repository root);
- `CORRECTED_PHASE9_RESULTS.md`, `STATISTICAL_ANALYSIS.md`, `OLD_VS_CORRECTED_PHASE9_COMPARISON.md` and `NEXT_RESEARCH_RECOMMENDATIONS.md` (`research_audit/phase9_auxloss_corrected/`);
- `PROTOCOL_V2_1_RESULTS.md` (`results/protocol_v2_1/`);
- `PROTOCOL_V2_1_ADDENDUM.md`, `PROTOCOL_V3_RESEARCH_PLAN.md`, `V2_1_AUDIT_CORRECTIONS.md`, `DECODER_MATCHED_EXPERIMENT_PLAN.md`, `DUPLICATE_GROUPING_AND_SPLIT_PLAN.md` and `DETERMINISTIC_TRAINING_PLAN.md` (`protocol_v3_plan/`).

Also read: `MASTER_RESEARCH_PROJECT_OVERVIEW.md`, `RESEARCH_ROADMAP_AND_PENDING_WORK.md`, `protocol_v2/README.md`, `research_audit/supervisor_requirements_audit/*`, `results/protocol_v2_1/V21_INDEPENDENT_FINAL_AUDIT.md`, all 25 v2.1 run folders, BUS-BRA `bus_data.csv`, and the git log (52 commits).

**Missing (ME):**
- **Supervisor meeting notes or minutes.** None exist in the repository or the chat archive.
- `outputs/PHASE8_SWIN_RESULTS.md`, which is referenced but absent.
- The Phase 9 Exp B log.
- **v2.1 model checkpoints.** The local run archive has no weights, so predictions cannot be regenerated locally.
- Inference-latency and memory logs.

## 2. Research timeline

| Phase | Research question | Architecture | Dataset | Design | Result | Validity | Status |
|---|---|---|---|---|---|---|---|
| 1 (Jul) | Build ViT/MoE framework | ViT-B/16 | CIFAR | 1 run | engineering only | n/a | historical |
| 2–3 (Jul–Aug) | Does MoE-SegFormer work? | SegFormer-B0, MoE | Oxford Pet → BUSI | 1 run | — | preliminary | historical |
| Aug report | Can MoE-SegFormer match SegMoTE (assigned paper)? | SegFormer-MoE vs self-implemented SegMoTE (SAM ViT-B frozen) | BUSI | 1 run | two incompatible result sets in one report (RNV) | **invalid** | superseded |
| Sep 11–19 | Why does naive MoE hurt? (spatial experts, warm init, width) | SegFormer variants D/E/F | BUSI | 1 seed each | wide dense ≥ MoE (61.4 vs 58.2 FG IoU) | preliminary | historical |
| 6 (Sep 19) | Trained on BUS-BRA | SegFormer ×3 | BUS-BRA | image-level split | ≈83% FG IoU | **not external** (patient leakage) | historical |
| 7 (Sep 20) | Zero-shot transfer | SegFormer ×3 | BUSI → BUS-BRA | 1 seed, pooled, 352 px | ≈56–58% FG IoU | preliminary | historical |
| 8 (Sep 22–24) | Generalize to Swin; MoE "reversal" | Swin-T, spatial Swin-MoE | BUSI → BUS-BRA | 1 seed | "reversal puzzle" | **invalid** (metric mix-up) | superseded |
| 9 (Oct) | Standard-MLP Swin-MoE vs Swin | Swin-T / MoE | BUSI → BUS-BRA | 3 seeds | "confirmed" | **invalid** (aux loss not trained) | superseded |
| 9B (Nov) | Same, properly powered | Swin-T / MoE (29.3 M / 81.1 M) | BUSI → BUS-BRA | 10 random 80/10/10 splits | ΔFG IoU +0.35 pp, p = 0.82 (RNV here; VF in earlier audit) | historical: MoE null internally valid, protocol defects | superseded by v2.1 |
| 10–12 (Nov) | CNN baselines | U-Net, Attention U-Net, ResNet-50 U-Net | BUSI → BUS-BRA | 10 seeds, but **different splits from 9B** | all below Swin zero-shot | historical; cross-phase pairing invalid | superseded |
| Closure (Nov 26–27) | Statistical closure, supervisor checklist | — | — | documents | several claims wrong, e.g. "SAM 3 does not exist" | **partly invalidated** | historical |
| v2.0 (Dec 11) | Repaired protocol | 5 models | BUSI 5-fold → BUS-BRA | 25 runs | — | valid; sensitivity analysis only | kept |
| **v2.1 (Dec 12)** | Same, selection on lesion Dice | 5 models | BUSI 5-fold → BUS-BRA | 25 runs, 1 seed | Swin 69.2 / MoE 68.8 vs CNNs 57.6–60.3 BUS-BRA Dice | **valid with caveats** (VF) | **primary** |
| v2.1 audit (Dec 12) | Are v2.1 conclusions supported? | — | — | re-analysis | corrections A1–A14, B1–B7 | VF | committed |
| v3 plan (Dec 12) | Encoder vs decoder vs pretraining vs noise | +A, B (+A′, B′) | + split v2, + 2nd external | 5 × 3 | — | **PLAN** | not started |

## 3. Requirement A: cross-dataset validation

- **Have we trained on BUSI and tested on BUS-BRA? Yes, VF.** Five architectures did so genuinely in v2.1: Swin, Swin-MoE, U-Net, Attention U-Net and ResNet-50 U-Net.
  - **Not done:** every SAM-family model, any decoder-matched model, ResNet-50 from scratch, and any strong modern CNN.
- **Was BUS-BRA excluded from training, selection and tuning? Yes in the code (VF). No at the research-design level (VF).** Its results were seen before later design choices.
- **Preprocessing and mask mapping are consistent (VF, code and v2 tests).**
  - 224 px input; scoring at native resolution.
  - Exact name matching, with multi-mask OR-merge for BUSI. BUS-BRA uses `bus_` ↔ `mask_` pairing; 1,875 rows per run.
- **Leakage**
  - Within BUSI: 11.4% of test images have a near-copy in training.
  - BUSI ↔ BUS-BRA: no near-identical pairs (VF, this audit).
  - Within BUS-BRA: no cross-case copies (VF, screen).
- **Patients**
  - BUSI has no patient IDs.
  - BUS-BRA has 1,064 cases. Patient-level Dice equals image-level Dice to within 0.7 pp (VF).
- **Dataset differences are under-discussed (INT).** BUS-BRA has no normal images, four devices and cropped images.

## 4. Verified results (summary)

The full table is in the methodology audit, §2.

- **Every reported v2.1 value reproduces from the per-image files (VF).**
- **BUS-BRA Dice:**

  | Swin | Swin-MoE | U-Net | Attention U-Net | ResNet-50 U-Net |
  |---|---|---|---|---|
  | 69.2 ± 1.8 | 68.8 ± 3.7 | 60.3 ± 5.4 | 57.7 ± 5.3 | 57.6 ± 6.0 |

- **BUSI lesion Dice** spans 70.1–74.0 across all five models.
- **Parameters:** 29.29 M / 81.15 M / 31.04 M / 31.39 M / 32.52 M (VF).
- **Inference time and GPU memory:** not recorded (ME).

## 5. The MoE question

| Question | Answer | Label |
|---|---|---|
| Does MoE improve segmentation quality? | No detected improvement: BUSI −1.1 pp, BUS-BRA −0.5 pp vs dense Swin | VF |
| Does it improve cross-dataset generalization? | No detected difference. Swin-MoE beat Swin in 4 of 5 folds but by < 2.6 pp; one fold favours Swin by 7.6 pp | VF |
| Does it improve robustness or reduce failures? | Slightly fewer BUS-BRA Dice < 0.1 images (5.6 vs 6.8%) and fewer empty predictions (1.8 vs 3.5%). Not tested; descriptive only | VF, INT |
| Is it consistent across folds? | No | VF |
| Does it justify its cost? | No: 2.77× the parameters, and the implementation runs experts densely, so there is no compute saving | VF (code) |
| Does it beat a parameter-matched dense baseline? | **Unknown.** Never run | ME |
| Is the comparison confounded by capacity? | Yes. A null result at 2.77× capacity does not show that routing is useless; it shows that adding experts this way did not help | INT |
| Are Swin and Swin-MoE equivalent? | **Not established.** TOST at ±3 pp: p = 0.117 naive, 0.202 corrected | VF |

**Recommendation (INT):** keep MoE as a documented **negative result**. Do not redesign it now. Run a capacity-matched dense control only if the supervisor wants the question formally closed.

## 6. Credibility assessment

**What is credible**
- The v2.1 numbers. They are computed correctly, with traceable provenance.
- The **direction** of the Swin-vs-CNN BUS-BRA gap: 5 of 5 folds, about 9–12 pp, and robust to patient-level analysis and to precision and detection definitions.
- The MoE null result. It was replicated across two independent protocols, Phase 9B and v2.1.

**What is not yet credible**
- Any **causal** statement about transformers vs CNNs. Decoder and pretraining are confounded.
- **Statistical significance.** Nothing survives dependence-aware correction.
- **Equivalence** of Swin and Swin-MoE.
- **"Leakage-free" in-domain BUSI numbers.**
- **Absolute competitiveness.** Our 0.692 vs a published 0.809 for the same dataset pair (different protocol).
- **Reproducibility** of individual runs.
- **Any foundation-model claim.** Nothing has been run.

## 7. Protocol v3

See [PROTOCOL_V3_RECOMMENDATIONS.md](PROTOCOL_V3_RECOMMENDATIONS.md).

- **What v3 gets right:** it targets the right confounds and the integrity problems.
- **Changes needed before pre-registration:**
  - add the SAM-family arm;
  - make ConvNeXt-T the primary CNN encoder, which gives an identical decoder;
  - drop the ±3 pp equivalence aim, which is unresolvable (minimum detectable effect about 10–16 pp at 5 folds);
  - add an absolute-accuracy anchor baseline;
  - make an untouched second external set the confirmatory endpoint.

## 8. Final answers

**Would I continue, modify or abandon?**
- **Continue the generalization direction, modify it substantially, and abandon MoE as the central thesis.**

**1. Scientifically credible now:**
- the v2.1 pipeline and numbers;
- the consistent Swin-vs-CNN BUS-BRA gap, as an observation;
- the MoE negative result;
- the corrected statistical reading;
- the data-integrity findings: BUSI duplicates and the BUS-BRA cross-check.

**2. Not yet credible:**
- the cause of the gap;
- significance;
- equivalence;
- leakage-free in-domain results;
- absolute competitiveness;
- run-level reproducibility;
- anything about SAM-family models.

**3. Fulfilled from the supervisor's requirements:**
- **3 of 18 items complete (16.7% strict; 33.3% weighting partial items as ½).**
- Of the four named directions:
  - BUSI → BUS-BRA: done for 5 models;
  - non-transformer models: done;
  - SAM family: **0 of 4**;
  - 2026 comparison: partial.

  See the checklist.

**4. Outstanding:**
- SAM, MedSAM, SAM 2 and SAM 3;
- the second external dataset;
- decoder-matched and pretraining controls;
- split v2;
- deterministic multi-seed training;
- a strong CNN anchor;
- profiling;
- a written contribution.

**5. Strongest potential contribution:**
- A leakage-controlled factorial study of **what drives cross-hospital generalization** (encoder vs decoder vs pretraining), with foundation-model references.
- Novelty: **potential, not established.** No BUS study with this factorial design was found in a limited search.

**6. Five most important next actions:**
1. Revoke the leaked credentials. This is outside the research but blocks any push.
2. Freeze split v2 with two raters, and implement deterministic training (Stage 0).
3. Run MedSAM with box prompts on BUSI and BUS-BRA. It is the cheapest way to start Requirement B.
4. Revise v3 as recommended, then pre-register it.
5. Run the decoder-matched factorial and one strong CNN anchor.

**7. Stop spending time on:**
- new MoE variants;
- SegFormer and SegMoTE re-runs;
- re-mining Phases 8–12;
- architectures added for coverage;
- ±3 pp equivalence claims.

**8. Realistic path to a publishable paper:**
1. **Stage 0 integrity work:** about 1–2 weeks, no GPU.
2. **Essential GPU path:** about 15–25 GPU-h, roughly one Kaggle week.
3. **Analysis:** one pre-registered run of the analysis script.
4. **Write-up:** a generalization study with the MoE result as a secondary negative finding.

A workshop or mid-tier journal submission is plausible **if** the anchor shows the pipeline is competitive. Otherwise the paper must frame its findings as relative to a common recipe.

## 9. Final verdict

| Dimension | Verdict |
|---|---|
| Research credibility | **Moderate.** The numbers are sound; the causal claims are not established |
| Methodological reliability | **Weak.** Measurement is sound (v2.1 fixed the major pipeline defects), but leakage, single seeds, nondeterminism and confounds mean the design cannot yet support its claims |
| Supervisor commitments | **16.7% complete** (3/18 strict); 33.3% weighted. SAM family 0/4 |
| Novelty | **Potential**, not established |
| Publication readiness | **Not ready** (needs major work) |
| Recommended direction | **A generalization and robustness study:** encoder × decoder × pretraining factorial, plus foundation-model references, under a leakage-controlled, pre-registered protocol. MoE becomes a reported negative result |
