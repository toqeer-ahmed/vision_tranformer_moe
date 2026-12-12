# Final master checklist

Date: 2026-12-12.

**Legend**
- [x] verified complete
- [ ] not completed
- [!] requires correction
- [?] requires a supervisor decision

**Column codes**
- **GPU:** Y = needs a GPU, N = does not.
- **Sup.:** Y = needs supervisor approval, N = does not.

## A. Already completed (evidence-backed)

| | Item | Evidence | GPU | Sup. |
|---|---|---|---|---|
| [x] | v2.1 benchmark: 5 models × 5 folds, BUSI → BUS-BRA | 25 runs, commit `a79ef0e`, split hash matches; all metrics re-derived (max diff 2.2e-16) | — | — |
| [x] | Frozen v1 split committed, used by all v2.1 runs | `splits/busi_5fold_v1.json`, sha256 `2d434d7b…` | — | — |
| [x] | Parameter counts for all 5 models | `run_metadata.json`, matches instantiation | — | — |
| [x] | Corrected statistics (Nadeau–Bengio, TOST, sign-flip, power) | `evidence/outputs/pairwise_stats.csv`, `checks.json` | — | — |
| [x] | BUS-BRA internal and BUSI ↔ BUS-BRA duplicate screen | `evidence/outputs/dup_cross_summary.json` | — | — |
| [x] | Patient-level BUS-BRA analysis (1,064 cases) | `per_run_recomputed.csv` | — | — |
| [x] | Verified 2024–2026 literature table | `LITERATURE_AND_2026_BENCHMARK_REVIEW.md` | — | — |
| [x] | Local tag `protocol-v2.1` on `a79ef0e` (not pushed) | `git tag` | — | — |

## B. Completed but requiring correction

| | Item | Status / evidence | Exact next action | Depends on | Priority | GPU | Sup. |
|---|---|---|---|---|---|---|---|
| [!] | v2.1 report: Holm significance marks, "MoE not better/equivalent", detection definition, precision conditioning | `V2_1_AUDIT_CORRECTIONS.md` A1–A14 | Move `protocol_v3_plan/PROTOCOL_V2_1_ADDENDUM.md` to `results/protocol_v2_1/` and link it from the report header (a reviewed change) | your OK | P0 | N | N |
| [!] | Earlier checklist REQ-23 "SAM 3 does not exist" | SAM 3 exists (arXiv 2511.16719) | Add a correction note in a new file; do not edit the historical file | — | P0 | N | N |
| [!] | "1,063 BUS-BRA patients" in older documents | `bus_data.csv` has 1,064 cases | Note it in the addendum | — | P2 | N | N |
| [!] | BUSI split v1 leaks (11.4% of test images) | `protocol_v3_plan/DUPLICATE_GROUPING_AND_SPLIT_PLAN.md` | Freeze split v2 (C1) | raters | P0 | N | Y (raters) |
| [!] | Training not reproducible (unseeded augmentation) | `DETERMINISTIC_TRAINING_PLAN.md` | Implement the fix (C2) | — | P0 | N | N |
| [!] | Security: a leaked token and SSH key are in public history (`ba5cb8b`) | no secret-scanning alert; revocation unconfirmed | **Revoke both** yourself; then delete the local files | — | **P0** | N | N |

## C. Planned but not executed

| | Item | Exact next action | Depends on | Priority | GPU | Sup. |
|---|---|---|---|---|---|---|
| [ ] | C1 Split v2 | two-rater review of 51 + 44 pairs and 8 class-mixed groups; write `SPLIT_V2_REPORT.md` | raters named | P0 | N | Y |
| [ ] | C2 Deterministic pipeline (`protocol_v3/`) | implement seeded workers and deterministic CE/bilinear; unit tests | — | P0 | N | N |
| [ ] | C3 Decoder-matched models A, B (and A′, B′) | add to `models/` in a new module; tests | C2 | P1 | N | Y (ConvNeXt choice) |
| [ ] | C4 Analysis script, tested on v2.1 outputs | mixed model + corrected t + bootstrap | — | P1 | N | N |
| [ ] | C5 Pre-registration tag | after C1–C4 and the revisions in `PROTOCOL_V3_RECOMMENDATIONS.md` | C1–C4, decisions | P1 | N | Y |
| [ ] | C6 Second external dataset | licence check, download, manifest | your permission | P1 | N | Y |

## D. Supervisor decisions

| | Decision | Why it matters |
|---|---|---|
| [?] | 50 vs 100 epochs | doubles the compute for scratch arms |
| [?] | 3 seeds on one split vs 3 independent splits | which variance component gets measured |
| [?] | ConvNeXt-T as the primary CNN (recommended) vs ResNet-50 only | quality of the encoder isolation |
| [?] | All from-scratch controls or the minimum | +6–10 GPU-h |
| [?] | Smallest meaningful Dice difference (3 pp is unresolvable) | sets the decision rules |
| [?] | Smallest meaningful FP difference and its threshold | FP endpoint validity |
| [?] | Second external dataset (BUS-UCLM / BrEaST / both) | primary endpoint |
| [?] | Two reviewers | split v2 |
| [?] | Keep, close or drop Swin-MoE | 1 GPU-h or zero |
| [?] | Which SAM models; what "SAM version 3" means | Requirement B |
| [?] | Paper framing (generalization study recommended) | the scope of all further work |

## E. Experiments to execute next (ranked)

| Rank | | Experiment | Scientific importance | Supervisor priority | Cost (est.) | GPU | Sup. |
|---|---|---|---|---|---|---|---|
| 1 | [ ] | S1.0 two-run reproducibility gate | gate | — | 0.5 h | Y | N |
| 2 | [ ] | S3.1 MedSAM box-prompt zero-shot (BUSI folds, BUS-BRA) | high | **high (Req. B)** | < 1 h | Y | N |
| 3 | [ ] | S1.1 + S1.2 decoder-matched factorial, 5 × 3 | **highest** | high (Req. C) | 9–14 h | Y | Y |
| 4 | [ ] | S4.1 strong CNN anchor (DeepLabV3+ / nnU-Net) | high | high (Req. C/D) | 3–6 h | Y | N |
| 5 | [ ] | S3.2 / S3.3 SAM 2.1 and SAM 3 zero-shot | moderate | **high (Req. B)** | 2–3 h | Y | Y (SAM 3 meaning) |
| 6 | [ ] | S3.4 automatic-prompt cascade | moderate | moderate | 1 h | Y | N |
| 7 | [ ] | Second external evaluation of all arms | high | high (Req. A) | < 1 h (inference) | Y | Y |

## F. Optional

- [ ] S2.3 from-scratch arms (pretraining factor), 6–10 h.
- [ ] S3.5 adapter fine-tuning of MedSAM or SAM 2.1, 4–8 h.
- [ ] S4.2 capacity-matched dense Swin (closes the MoE question), about 1 h.
- [ ] Training without normal images (literature-matched sensitivity analysis), about 1–2 h.
- [ ] 256 or 384 px resolution sensitivity, best arm only.
- [ ] S2.4 FLOPs, latency and memory profile, about 0.3 h (cheap; recommended).

## G. Discontinue

- [ ] **New MoE architecture variants** (routing types, expert designs): two null results, no mechanism, and a high multiple-comparison cost.
- [ ] **SegFormer and SegMoTE re-runs**: superseded; the SegMoTE re-implementation is not the official code.
- [ ] **Re-analysing Phases 8–12 for new claims**: their protocol is invalid (keep them as history only).
- [ ] **Adding architectures "for coverage"** (Attention U-Net variants, ResUNet, etc.) without a question they answer.
- [ ] **Equivalence claims at ±3 pp**: unattainable with this design.
