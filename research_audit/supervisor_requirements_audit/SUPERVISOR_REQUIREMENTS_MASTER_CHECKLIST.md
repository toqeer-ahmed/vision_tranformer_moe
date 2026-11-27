# Supervisor Requirements Master Checklist & Project Audit

**Audit Date:** November 27, 2026  
**Auditor:** Senior Computer Vision Research Scientist & Project Auditor  
**Workspace:** `D:\Study Material\Research\CV\vision_transformer_research`  
**GitHub Repository:** `https://github.com/toqeer-ahmed/vision_tranformer_moe` (Commit `3221fc5`)  
**Associated Audit Directory:** [research_audit/final_cross_phase_integrity_audit/](file:///D:/Study%20Material/Research/CV/vision_transformer_research/research_audit/final_cross_phase_integrity_audit/)

---

## 1. Audit Framework & Status Definitions

Every requirement discovered across the project history (supervisor meeting records, executive reports, research roadmaps, chat archives, and git commits) is systematically audited below against verified source code, execution logs, and result artifacts.

### Formal Status Definitions:
- **COMPLETED:** Direct implementation, training scripts, configs, execution logs, and verified experimental result files exist.
- **PARTIALLY COMPLETED:** Implementation exists and some evaluation was performed, but important components (such as multi-seed validation, external generalization testing, or standardized metric logging) are missing.
- **IMPLEMENTED BUT NOT EVALUATED:** Code and model architectures exist in the repository, but no execution runs, logs, or results exist.
- **NOT IMPLEMENTED:** No source code, configuration, or execution pipeline exists in the repository.
- **NOT VERIFIED:** Documentation claims results exist, but raw artifacts (logs/CSVs/checkpoints) cannot be verified.
- **NOT APPLICABLE:** Requirement does not apply due to non-existence of external public models or superseded technical constraints.

---

## 2. Master Requirements Checklist

### Section 1: Vision Transformers & Segmentation Backbones

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-01** | ViT Image Classification Baseline | **YES** (Phase 1 Inception) | `models/vit_classifier.py`, `training/train_classifier.py` | Training log & visualizer | CIFAR-10 | 1 | `training/train_classifier.py` logs | **COMPLETED** | Fully completed as initial educational baseline. |
| **REQ-02** | Vanilla SegFormer-B0 Segmentation | **YES** (Phase 2 Inception) | `models/segformer.py`, `training/train_segmentation.py` | Full training logs & metric JSONs | BUSI | 1 | `outputs/ablation_phase2_results/vanilla_segmentation/logs/test_metrics.json` | **COMPLETED** | Single-seed run only; not evaluated on 10 matched seeds. |
| **REQ-03** | SegFormer Zero-Shot Transfer to BUS-BRA | **YES** (Phase 5 Roadmap) | `scripts/evaluate_zero_shot.py` | Metric JSON in zero-shot directory | BUS-BRA | 1 | `outputs/zero_shot_results/zero_shot_metrics.json` (FG IoU $58.19\%$, Dice $73.57\%$) | **COMPLETED** | Single-seed evaluation; not part of 10-seed statistical closure. |
| **REQ-04** | Vanilla Swin-Tiny Segmentation Baseline | **YES** (Phase 8 Architecture Generalization) | `models/swin.py`, `training/train_swin_vanilla.py` | 10 raw run logs & confusion matrices | BUSI & BUS-BRA | 10 | `results/phase9_auxloss_corrected/CORRECTED_PER_SEED_RESULTS.csv` | **COMPLETED** | Fully audited across 10 matched seeds ($57.50\% \pm 4.74\%$). |
| **REQ-05** | Plain ViT (ViT-B/16 / SETR) for Medical Segmentation | **NO** (Discussed in early ViT framing) | None | None | None | 0 | None | **NOT IMPLEMENTED** | Superseded by SegFormer and Swin hierarchical backbones. |

---

### Section 2: Mixture of Experts (MoE) Architecture Experiments

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-06** | SegFormer Linear MoE (Exp D / Random Init) | **YES** (Phase 3 MoE Progression) | `training/train_exp_d.py`, `models/moe/dense_moe_layer.py` | Full training logs, loss curves | BUSI | 1 | `outputs/ablation_phase2_results/moe_segmentation/logs/test_metrics.json` | **COMPLETED** | Documented in `COMPLETE_RESEARCH_JOURNEY.md` (showed random init amnesia). |
| **REQ-07** | SegFormer Warm-Initialized Spatial MoE (Exp E) | **YES** (Discussed in supervisor report) | `training/train_exp_e.py`, `models/moe/experts.py` (`SpatiallyAwareExpert`) | Training logs & zero-shot evaluation | BUSI & BUS-BRA | 1 | `outputs/zero_shot_results/zero_shot_metrics.json` (FG Recall $81.22\%$, Prec $65.04\%$) | **COMPLETED** | Core milestone demonstrating recall-precision shift on SegFormer. |
| **REQ-08** | SegFormer Parameter-Matched Dense Control (WideMixFFN, Exp F) | **NO** (Proposed by researcher) | `training/train_exp_f.py`, `WideMixFFN` module | Full training logs & zero-shot evaluation | BUSI & BUS-BRA | 1 | `outputs/zero_shot_results/zero_shot_metrics.json` (FG IoU $58.45\%$) | **COMPLETED** | Successfully isolated capacity vs routing on SegFormer. |
| **REQ-09** | Swin Transformer Spatial-MoE (Phase 8) | **YES** (Architecture Generalization) | `training/train_swin_moe.py` | Training logs in outputs directory | BUSI & BUS-BRA | 1 | `outputs/swin_generalization_results/` | **COMPLETED** | Discovered the "reversal puzzle" (Swin MoE became conservative). |
| **REQ-10** | Standard-MLP Swin-MoE with Aux-Loss (Phase 9B) | **YES** (Primary Dissertation/Paper Hypothesis) | `models/moe/standard_swin_moe_layer.py`, `training/train_swin_standard_moe.py` | 10 matched seed logs & JSON metrics | BUSI & BUS-BRA | 10 | `results/phase9_auxloss_corrected/CORRECTED_PER_SEED_RESULTS.csv` | **COMPLETED** | Core audited result ($57.85\% \pm 2.15\%$ FG IoU, $79.5\%$ variance reduction). |
| **REQ-11** | Dense Wide-FFN Swin Control (81M parameter dense Swin) | **NO** (Auditor recommendation) | Architecture proposed in `PHASE9B_PARAMETER_AUDIT.md` | None | None | 0 | None | **NOT IMPLEMENTED** | Proposed to isolate capacity confound; not yet trained. |

---

### Section 3: Cross-Dataset Domain Generalization

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-12** | Independent External Cohort Zero-Shot Testing | **YES** (Crucial supervisor requirement) | `scripts/evaluate_zero_shot.py`, multi-model test harness | Evaluated across 1,875 slice images ($1,063$ patients) | BUSI $ightarrow$ BUS-BRA | 10 | `FINAL_VERIFIED_PER_SEED_VALUES.csv` | **COMPLETED** | Verified across 5 models $	imes$ 10 seeds ($50$ full evaluations). |
| **REQ-13** | Strict Zero-Shot Isolation (No BUS-BRA Training/Tuning) | **YES** (Research integrity requirement) | Verification in data loaders and training scripts | Audit confirmation in `FINAL_SOURCE_LEVEL_RECONCILIATION.md` | BUS-BRA | 10 | Audit reports | **COMPLETED** | BUS-BRA was never used for training, validation, or hyperparameter selection. |
| **REQ-14** | In-Domain vs Zero-Shot Transfer Drop Quantification | **YES** (Domain shift analysis) | Recomputed paired transfer difference scripts | Verified in Table 3 of `FINAL_MANUSCRIPT_NUMBERS.md` | BUSI & BUS-BRA | 10 | `FINAL_MANUSCRIPT_NUMBERS.md` | **COMPLETED** | Quantified for all 5 models (Swin: $-2.74\text{ pp}$; U-Net: $-5.27\text{ pp}$). |

---

### Section 4: K-Fold Cross-Validation

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-15** | Standard K-Fold Cross-Validation on BUSI (e.g. 5-Fold) | **Discussed as standard clinical CV validation** | None | None | None | 0 | None | **NOT IMPLEMENTED** | **CRITICAL GAP:** The project used repeated random sub-sampling (80/10/10 across 10 seeds), NOT K-fold cross-validation. Must be clarified to supervisor. |
| **REQ-16** | Patient-Grouped Stratified Folds | **Discussed for leakage prevention** | Random seed generator only (`torch.manual_seed`) | No patient ID metadata grouping in dataloader | BUSI | 10 | None | **PARTIALLY COMPLETED** | Seeds provide 10 independent random splits, but image-level splitting was used rather than patient-ID grouped K-folds. |

---

### Section 5: Segment Anything Model (SAM) and MedSAM

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-17** | SegMoTE Foundation Model Benchmark (SAM + MoTE + PPT) | **YES** (Assigned paper comparison, Aug 2026) | `models/segmote.py`, `models/ppt.py`, `training/train_segmote.py` | Training run logs on BUSI | BUSI | 1 | `BREAST_CANCER_RESEARCH_REPORT.md` (mIoU $65.99\%$, mDice $74.07\%$) | **PARTIALLY COMPLETED** | Completed on BUSI in early phase; never evaluated on BUS-BRA zero-shot, never run on 10 seeds. |
| **REQ-18** | Zero-Shot Meta SAM with Bounding-Box Prompts | **NO** (Discussed in foundation model context) | None | None | None | 0 | None | **NOT IMPLEMENTED** | Interactive bounding-box prompt pipeline not implemented. |
| **REQ-19** | Zero-Shot Meta SAM Automatic Mask Generation (Prompt-Free) | **NO** (Discussed in autonomous CAD context) | None | None | None | 0 | None | **NOT IMPLEMENTED** | AMG pipeline not benchmarked. |
| **REQ-20** | MedSAM (Official Wang et al., 2023 Medical SAM) | **NO** (Auditor recommendation in Phase 9) | None | None | None | 0 | None | **NOT IMPLEMENTED** | 0 code, 0 weights, 0 results in repository. |
| **REQ-21** | MedSAM Fine-Tuning on BUSI | **NO** (Exploratory direction) | None | None | None | 0 | None | **NOT IMPLEMENTED** | Never attempted. |

---

### Section 6: Newer SAM-Family Models

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-22** | SAM 2 (Meta FAIR, July 2024) 2D Ultrasound Evaluation | **NO** (Auditor recommendation) | None | None | None | 0 | None | **NOT IMPLEMENTED** | 0 code, 0 weights in repository. |
| **REQ-23** | SAM 3 Evaluation | **NO** (User query / speculative) | None | None | None | 0 | None | **NOT APPLICABLE** | **Does not exist.** No official public SAM 3 model released by Meta. |

---

### Section 7: Other Medical Image Foundation Models

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-24** | SAM-Med2D / Medical SAM Adapter | **NO** (Literature context) | None | None | None | 0 | None | **NOT IMPLEMENTED** | Never downloaded or benchmarked. |
| **REQ-25** | Medical Segmentation Decathlon / MONAI Foundation Models | **NO** (Literature context) | None | None | None | 0 | None | **NOT IMPLEMENTED** | Never integrated. |

---

### Section 8: Conventional Convolutional Neural Network (CNN) Baselines

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-26** | Canonical Standard U-Net (Ronneberger et al., 2015) | **YES** (Crucial baseline requirement) | `models/unet.py`, `training/train_unet.py` | 10 matched seed logs & JSON metrics | BUSI & BUS-BRA | 10 | `results/phase10_unet/UNET_PER_SEED_RESULTS.csv` | **COMPLETED** | Fully audited across 10 matched seeds ($50.79\% \pm 3.68\%$). |
| **REQ-27** | Attention U-Net (Oktay et al., 2018) | **YES** (Skip-attention baseline) | `models/attention_unet.py`, `training/train_attention_unet.py` | 10 matched seed logs & JSON metrics | BUSI & BUS-BRA | 10 | `results/phase11_attention_unet/ATTENTION_UNET_PER_SEED_RESULTS.csv` | **COMPLETED** | Fully audited across 10 matched seeds ($45.35\% \pm 8.64\%$). |
| **REQ-28** | ImageNet-Pretrained ResNet-50 U-Net (Phase 12) | **YES** (Pretraining confound control) | `models/resnet50_unet.py`, `training/train_resnet50_unet.py` | 10 matched seed logs & JSON metrics | BUSI & BUS-BRA | 10 | `results/phase12_resnet50_unet/RESNET50_UNET_PER_SEED_RESULTS.csv` | **COMPLETED** | Fully audited across 10 matched seeds ($50.36\% \pm 6.98\%$). |
| **REQ-29** | Classical ResUNet (Zhang et al. from scratch) | **NO** (Literature comparison) | None (ResNet-50 U-Net is NOT ResUNet) | None | None | 0 | None | **NOT IMPLEMENTED** | True ResUNet (scratch residual U-Net) was not built. |
| **REQ-30** | DeepLabV3+ with Atrous Spatial Pyramid Pooling | **NO** (Mentioned in early tech stack) | None | None | None | 0 | None | **NOT IMPLEMENTED** | DeepLab architecture was never implemented. |

---

### Section 9: CNN-MoE Hybrid Architectures

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-31** | ConvNeXt-MoE / CNN-MoE Architecture | **NO** (Auditor recommendation in Phase 9) | None | None | None | 0 | None | **NOT IMPLEMENTED** | Proposed in roadmap text; never implemented in code. |

---

### Section 10: Computational Efficiency & Profiling

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-32** | Parameter Count Calculation & Active Ratio | **YES** (Efficiency justification for MoE) | `count_params_phase9.py`, component breakdown in `PHASE9B_PARAMETER_AUDIT.md` | Reconciled for all 5 architectures | Theoretical | N/A | `FINAL_MANUSCRIPT_NUMBERS.md` (Table 4) | **COMPLETED** | Total vs active parameters verified to single-parameter accuracy. |
| **REQ-33** | Measured FLOPs / MACs per Forward Pass | **YES** (Standard efficiency benchmark) | Conceptual ratios cited in text only ($1.5\times$) | No empirical `ptflops`/`fvcore` profiling script | None | 0 | None | **NOT IMPLEMENTED** | Hardware profiling was never executed. |
| **REQ-34** | Peak GPU VRAM Memory Profiling | **YES** (Clinical deployment claim) | Qualitative memory checks during training only | No standardized peak allocation table | None | 0 | None | **NOT IMPLEMENTED** | Standardized memory benchmark table missing. |
| **REQ-35** | Inference Latency / Throughput (ms/image, FPS) | **YES** (Real-time ultrasound claim) | None | None | None | 0 | None | **NOT IMPLEMENTED** | Benchmarking harness on fixed GPU not built. |

---

### Section 11: Statistical Analysis & Multiplicity Control

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-36** | Multi-Seed Matched Pairs Experimental Protocol | **YES** (Publication rigor requirement) | 10 matching seed config suites across all 5 models | Exact seed matching (`42` to `9001`) | BUSI & BUS-BRA | 10 | `FINAL_VERIFIED_PER_SEED_VALUES.csv` | **COMPLETED** | All 5 models share identical 10 random seeds. |
| **REQ-37** | Paired Student's t-test, Wilcoxon, Cohen's dz, 95% CI | **YES** (Biostatistical standard) | `FINAL_VERIFIED_PAIRED_TESTS.csv` recomputed from raw | Verified with 0 calculation error across 378 parameters | BUSI & BUS-BRA | 10 | `FINAL_VERIFIED_PAIRED_TESTS.csv` | **COMPLETED** | Complete statistical closure achieved at commit `3221fc5`. |
| **REQ-38** | Multiplicity Disciplines (Holm-Bonferroni FWER) | **YES** (Multiple comparison control) | Exact step-down formula with monotonicity enforcement | Recomputed for Families A, B, C, D, E | BUSI & BUS-BRA | 10 | `FINAL_MULTIPLICITY_FAMILIES.md` | **COMPLETED** | Full mathematical tables documented and verified. |

---

### Section 12: Literature & Original Paper Comparison

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-39** | Replication / Comparison against SegMoTE Paper | **YES** (Assigned paper, August 2026) | `models/segmote.py` based on paper methodology | BUSI comparative metrics reported | BUSI | 1 | `BREAST_CANCER_RESEARCH_REPORT.md` | **PARTIALLY COMPLETED** | Replicated on BUSI; SegMoTE was not evaluated on BUS-BRA zero-shot. |
| **REQ-40** | Literature Benchmark Matrix of Published SOTA | **YES** (Manuscript context) | Citations present in reports (Ronneberger, Oktay, Liu) | No comprehensive external SOTA table from published literature | BUSI & BUS-BRA | N/A | None | **PARTIALLY COMPLETED** | Individual papers cited, but master literature comparison table is missing. |

---

### Section 13: Architectural Documentation & Visualizations

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-41** | Layer-by-Layer Architecture Descriptions | **YES** (Methodology documentation) | Detailed Markdown architecture reports | Parameter audits in `research_audit/` | N/A | N/A | `FINAL_MANUSCRIPT_NUMBERS.md` | **COMPLETED** | Detailed module breakdowns documented. |
| **REQ-42** | Publication-Ready Architecture Diagrams | **YES** (Manuscript figures) | Mermaid diagrams in Markdown reports | No standalone vector PDF/SVG figures | N/A | N/A | `BREAST_CANCER_RESEARCH_REPORT.md` | **PARTIALLY COMPLETED** | Mermaid diagrams exist; final vector figures (Inkscape/Illustrator) needed. |

---

### Section 14: Manuscript Preparation & Publishing Deliverables

| ID | Requirement | Supervisor explicitly requested? | Implementation evidence | Evaluation evidence | Dataset | Seeds | Result file | Status | Remaining work |
|---|---|:---:|---|---|:---:|:---:|---|:---:|---|
| **REQ-43** | LaTeX Formatted Master Tables | **YES** (Overleaf insertion) | Ready-to-paste `booktabs` LaTeX code blocks | Validated formatting in `FINAL_MANUSCRIPT_NUMBERS.md` | BUSI & BUS-BRA | 10 | `FINAL_MANUSCRIPT_NUMBERS.md` | **COMPLETED** | Tables 1–4 formatted in LaTeX. |
| **REQ-44** | Manuscript Claim Guidance & Evidence Boundaries | **YES** (Peer review defense) | `FINAL_MANUSCRIPT_CLAIM_GUIDANCE.md` | Prohibited phrases & approved statements | N/A | N/A | `FINAL_MANUSCRIPT_CLAIM_GUIDANCE.md` | **COMPLETED** | Strict writing rules established. |
| **REQ-45** | Full Academic Manuscript Narrative Text | **YES** (Final paper submission) | Draft abstract & results sections in guidance doc | Full paper body (Intro, Related Work, Method, Discussion) not compiled | N/A | N/A | Partial in guidance doc | **PARTIALLY COMPLETED** | Full paper narrative remains to be written. |

---

## 3. Numerical Completion Summary

| Category | Total Requirements Audited | Completed | Partially Completed | Implemented But Not Evaluated | Not Implemented | Not Verified | Not Applicable |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1. Vision Transformers & Backbones** | 5 | 4 | 0 | 0 | 1 | 0 | 0 |
| **2. Mixture of Experts Experiments** | 6 | 5 | 0 | 0 | 1 | 0 | 0 |
| **3. Cross-Dataset Generalization** | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| **4. K-Fold Cross-Validation** | 2 | 0 | 1 | 0 | 1 | 0 | 0 |
| **5. SAM & MedSAM** | 5 | 0 | 1 | 0 | 4 | 0 | 0 |
| **6. Newer SAM-Family Models** | 2 | 0 | 0 | 0 | 1 | 0 | 1 |
| **7. Other Medical Foundation Models** | 2 | 0 | 0 | 0 | 2 | 0 | 0 |
| **8. CNN Baseline Architectures** | 5 | 3 | 0 | 0 | 2 | 0 | 0 |
| **9. CNN-MoE Hybrids** | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| **10. Computational Benchmarking** | 4 | 1 | 0 | 0 | 3 | 0 | 0 |
| **11. Statistical Analysis** | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| **12. Literature Benchmarking** | 2 | 0 | 2 | 0 | 0 | 0 | 0 |
| **13. Architecture Documentation** | 2 | 1 | 1 | 0 | 0 | 0 | 0 |
| **14. Manuscript Preparation** | 3 | 2 | 1 | 0 | 0 | 0 | 0 |
| **TOTAL** | **45** | **22 (48.9%)** | **6 (13.3%)** | **0 (0.0%)** | **16 (35.6%)** | **0 (0.0%)** | **1 (2.2%)** |

---

## 4. Auditor Assessment of Completed vs. Missing Core Requirements

1. **What is solidly completed and rock-solid?**
   - The five-model comparative study across 10 matched seeds (Phases 9B, 10, 11, 12) evaluating **Vanilla Swin-Tiny, Standard-MLP Swin-MoE, Standard U-Net, Attention U-Net, and ResNet-50 U-Net** on BUSI training and BUS-BRA zero-shot testing is **100% completed, statistically audited, verified, and closed**.
   - SegFormer MoE ablations (Vanilla, SimpleMLP, SpatiallyAwareExpert, WarmInit, WideMixFFN) are completed and documented.
   - All statistical tests ($df=9$, $t$-tests, Wilcoxon, Cohen's $d_z$, 95% CIs, Holm adjustments) are verified from raw pixel confusion matrices.
2. **What are the most critical unfulfilled supervisor expectations?**
   - **K-Fold Cross-Validation:** The project performed repeated random sub-sampling validation across 10 seeds, NOT K-fold cross-validation.
   - **MedSAM / SAM Benchmarking:** Beyond the early single-run SegMoTE exploration on BUSI, zero-shot MedSAM and SAM were **never** benchmarked on BUS-BRA.
   - **Hardware Profiling:** Empirical FLOPs, latency (ms/image), and peak VRAM allocation were never measured on fixed hardware.
