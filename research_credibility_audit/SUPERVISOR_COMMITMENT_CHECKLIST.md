# Supervisor commitment checklist

Date: 2026-12-12.

**Sources of the requirements**
- **No supervisor meeting notes exist in the repository (MISSING EVIDENCE).** A search of all `.md`, `.docx` and `.pdf` files and of `EXTRACTED_CHAT_HISTORY.md` found no minutes. The chat archive only mentions "my supervisor" as the audience for reports.
- The requirements below come from three places:
  - **(P)** the user's audit request of 2026-12-12, which lists Requirements A–D;
  - **(C)** the chat archive, where SegMoTE was "the paper assigned by the supervisor" (Aug 2026, as cited in `MASTER_RESEARCH_PROJECT_OVERVIEW.md` §3.2);
  - **(R)** earlier repository checklists, whose "supervisor explicitly requested?" column has no cited source.

**Statuses:** COMPLETE · PARTIALLY COMPLETE · NOT STARTED · PLANNED · INVALIDATED · NEEDS SUPERVISOR DECISION · NEEDS VERIFICATION

| No. | Supervisor requirement | Evidence of completion | Current status | Missing work | Recommended action |
|---|---|---|---|---|---|
| 1 | Train on BUSI, test on BUS-BRA (P-A) | v2.1: 25 runs with commit `a79ef0e` and the split hash recorded. 1,875 BUS-BRA rows per run. Selection on the inner BUSI validation fold only (`run_metadata.json`, `history.csv`; re-derived in this audit) | **COMPLETE** for Swin, Swin-MoE, U-Net, Attention U-Net and ResNet-50 U-Net. Not done for any SAM-family model | BUS-BRA is no longer an untouched test set at the research-design level. Dataset-difference discussion (devices, cropping, no normal images) is thin | Treat BUS-BRA as a "previously viewed" external set. Use a second external set (item 16) as the untouched one |
| 2 | Cross-validation (P-A, R) | 5-fold StratifiedGroupKFold, seed 2026, frozen split file (`splits/busi_5fold_v1.json`) | **PARTIALLY COMPLETE** | Grouping too weak: 89/780 test images (11.4%) have a near-copy in training under the stricter rule. One seed per fold | Freeze split v2 after a two-rater visual review (`protocol_v3_plan/DUPLICATE_GROUPING_AND_SPLIT_PLAN.md`) |
| 3 | Transformer architectures | Swin-T and Swin-MoE in v2.1 (VF); SegFormer runs historical (single seed) | **COMPLETE** (as an experiment). The conclusions are confounded | — | — |
| 4 | MoE investigation (R; the project's original question) | Phase 9B (10 seeds, superseded protocol) and v2.1 (5 folds): no detected difference from dense Swin. TOST at ±3 pp fails (p = 0.117 naive, 0.202 corrected) | **PARTIALLY COMPLETE** | Parameter-matched dense Swin (81 M) never trained. No routing analysis in v2.1. Experts run densely, so there is no compute benefit (VF, code) | **NEEDS SUPERVISOR DECISION:** report as a negative result and stop, or run a single capacity-matched control |
| 5 | Original SAM (P-B) | SegMoTE re-implementation uses a frozen SAM ViT-B encoder on BUSI, single run; the report contradicts itself | **NOT STARTED** as a SAM evaluation (SegMoTE does not count) | Box-prompt and automatic-mask zero-shot runs on BUSI and BUS-BRA | Stage 3 of the roadmap |
| 6 | MedSAM (P-B) | none: no code, weights or results | **NOT STARTED** | Zero-shot with box prompts; adapter fine-tuning | **First foundation model to test** |
| 7 | SAM 2 (P-B) | none | **NOT STARTED** | SAM 2.1 tiny or small, box prompt, then fine-tuning | After MedSAM |
| 8 | "SAM version 3" (P-B) | SAM 3 exists (arXiv 2511.16719, 20 Nov 2025; SAM 3.1, 27 Mar 2026). The earlier "does not exist" claim (REQ-23) is **INVALIDATED** | **NOT STARTED** | Confirm which model the supervisor meant. Request checkpoint access. Zero-shot text and box prompts | **NEEDS SUPERVISOR DECISION** on SAM 3 vs MedSAM3 vs MedSAM2 |
| 9 | Non-transformer architectures (P-C) | U-Net, Attention U-Net and ResNet-50 U-Net in v2.1 (VF) | **COMPLETE** | — | — |
| 10 | CNN baselines (P-C) | The three above. Two are from scratch, one is pretrained (IMAGENET1K_V1). Parameters VF. Decoders differ from Swin's | **PARTIALLY COMPLETE** | No strong modern CNN baseline (DeepLabV3+, nnU-Net). The closest published BUSI→BUS-BRA single model reaches Dice 0.809 vs our best 0.692 | Add one strong anchor baseline (roadmap E4) |
| 11 | Decoder-matched comparison (audit-derived) | A and B prototyped on CPU (parameters, shapes). Not trained | **PLANNED** | Training and analysis | Stage 1 of the roadmap, after the Stage 0 gates |
| 12 | Comparison with 2024–2026 research (P-D) | Verified literature table in `LITERATURE_AND_2026_BENCHMARK_REVIEW.md` (this audit) | **PARTIALLY COMPLETE** | No published baseline reproduced under our protocol. Three 2026 papers were unreadable | Reproduce MedSAM and one strong CNN; write the comparison with direct vs contextual labels |
| 13 | Robust statistical evaluation (R) | Corrected tests, TOST, power and sign-flip in this audit and the v2.1 audit | **PARTIALLY COMPLETE** | The committed v2.1 report still shows naive Holm marks. One seed. Nothing pre-registered | Move the addendum into `results/`; pre-register v3 |
| 14 | Duplicate-leakage correction (audit-derived) | Proposed grouping computed (143 groups / 322 images); BUS-BRA and cross-dataset screens clean (this audit) | **PLANNED** | Visual review by two raters; freeze split v2 | Stage 0 |
| 15 | Reproducible deterministic training (audit-derived) | Defects identified: unseeded augmentation; strict mode blocked by bilinear backward and NLLLoss | **PLANNED** | Implementation plus the two-run test on a T4 | Stage 0/1 |
| 16 | Second external dataset (audit-derived; supports P-A) | Candidates identified: BUS-UCLM (683 images, 38 patients, 419 normal), BrEaST (256) | **NOT STARTED** (not downloaded; licence not reviewed) | Download, licence check, freeze manifest | **NEEDS SUPERVISOR DECISION** on which set |
| 17 | Parameter and computational-efficiency comparison (R) | Parameter counts VF for all 5 models; wall time per run VF | **PARTIALLY COMPLETE** | FLOPs, latency (ms/image) and peak GPU memory never measured | Add a fixed-hardware profiling script (about 15 GPU-min on a T4) |
| 18 | Final contribution and publication readiness | No manuscript. The contribution is not yet defined by experiments | **NOT STARTED** | See `RESEARCH_CONTRIBUTION_AND_NOVELTY.md` | **NEEDS SUPERVISOR DECISION** on paper type |

## Completion summary (denominator = 18 items above)

| Status | Count | Items |
|---|---|---|
| COMPLETE | 3 | 1, 3, 9 |
| PARTIALLY COMPLETE | 6 | 2, 4, 10, 12, 13, 17 |
| PLANNED | 3 | 11, 14, 15 |
| NOT STARTED | 6 | 5, 6, 7, 8, 16, 18 |

- **Strict completion: 3 / 18 = 16.7%.**
- **Weighted completion: 33.3%** (partially complete counts as ½: (3 + 3) / 18).
- **On the supervisor's four named directions A–D alone:**
  - A, cross-dataset: complete for 5 models;
  - B, SAM family: 0 of 4 models;
  - C, non-transformer: complete, with confounds;
  - D, 2026 comparison: partial.

The SAM family (items 5–8) is the largest unfulfilled commitment: four models, none started.
