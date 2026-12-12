# Experiment completion matrix

Date: 2026-12-12.

**Column key**
- **Impl.:** code exists.
- **Trained:** training outputs exist.
- **Eval BUSI / BUS-BRA:** evaluated on that dataset.
- **Status values:** VALID · VALID-WITH-CAVEATS · PRELIMINARY · SUPERSEDED · INVALIDATED · PLANNED · MISSING.

A plan or a model definition does not count as an experiment.

## A. Historical (pre-protocol v2)

| # | Experiment | Model | Impl. | Trained | Eval BUSI | Eval BUS-BRA | Seeds / splits | Status | Why |
|---|---|---|---|---|---|---|---|---|---|
| H1 | ViT classification | ViT-B/16 | yes | yes | — | — | 1 | n/a | CIFAR teaching baseline, not part of the study |
| H2 | SegFormer vs MoE-SegFormer (Aug) | SegFormer-B0 / MoE | yes | yes | yes | no | 1 | PRELIMINARY | single run |
| H3 | SegMoTE vs MoE-SegFormer (assigned paper) | self-implemented SegMoTE (frozen SAM ViT-B) | yes | yes | yes | **no** | 1 | INVALIDATED as evidence | the report gives two incompatible result sets; not the official code |
| H4 | SegFormer ablations D/E/F | spatial / warm-init MoE, wide dense | yes | yes | yes | no | 1 | PRELIMINARY | single seed; splits may differ per session |
| H5 | Phase 6 SegFormer trained on BUS-BRA | 3 SegFormer variants | yes | yes (on BUS-BRA) | — | in-domain | 1 | INVALIDATED as an external test | trained on BUS-BRA with an image-level split (patient leakage) |
| H6 | Phase 7 SegFormer zero-shot | 3 variants | yes | yes | — | yes | 1 | PRELIMINARY | single seed; pooled metrics; checkpoint provenance only reported |
| H7 | Phase 8 Swin / Swin spatial-MoE | Swin-T, spatial MoE | yes | yes | — | yes | 1 | INVALIDATED | macro vs foreground metric mix-up; 352 px eval of a 224 px model |
| H8 | Phase 9 Standard-MLP Swin-MoE | Swin / Swin-MoE | yes | yes | yes | yes | 3 | SUPERSEDED | aux loss not backpropagated |
| H9 | Phase 9B | Swin / Swin-MoE | yes | yes | yes | yes | 10 random splits | SUPERSEDED (historical evidence) | phantom 3rd class; pooled 224-px metrics; mask glob bug. Swin and MoE shared splits, so the MoE null result is internally valid |
| H10 | Phases 10–12 | U-Net, Attention U-Net, ResNet-50 U-Net | yes | yes | yes | yes | 10 random splits | SUPERSEDED | splits differ from 9B for the same seed; phantom class; ResNet-50 runs truncated |

## B. Protocol v2 (primary)

| # | Experiment | Model | Impl. | Trained | Eval BUSI | Eval BUS-BRA | Seeds / splits | Status | Why |
|---|---|---|---|---|---|---|---|---|---|
| P1 | v2.0 sweep (selection on all-image Dice) | 5 models | yes | yes | yes | yes | 5 folds × 1 | VALID-WITH-CAVEATS (sensitivity only) | its selection rule was amended before results were opened |
| **P2** | **v2.1 sweep** | **Swin, Swin-MoE, U-Net, Attention U-Net, ResNet-50 U-Net** | yes | **yes (25 runs, VF)** | **yes** | **yes** | 5 folds × 1 seed | **VALID-WITH-CAVEATS** | the arithmetic is verified; caveats are leakage (11.4%), one seed, unseeded augmentation, decoder and pretraining confounds, and no significance after correction |
| P3 | ResNet-50 U-Net from scratch | ResNet-50 U-Net | config only | no | no | no | — | MISSING | config exists (`resnet50_unet_scratch.yaml`); never run |

## C. Proposed (protocol v3) — none started

| # | Experiment | Model | Impl. | Status |
|---|---|---|---|---|
| V1 | Decoder swap A | ResNet-50 + Swin single-scale head (28,227,906 parameters) | CPU prototype only | PLANNED |
| V2 | Decoder swap B | Swin + U-Net skip decoder (31,630,748) | CPU prototype only | PLANNED |
| V3 | From-scratch Swin and ResNet-50 controls | — | no | PLANNED |
| V4 | ConvNeXt-T A′ / B′ | 29,589,346 / 31,928,642 | CPU prototype only | PLANNED (optional) |
| V5 | 3 seeds × 5 folds, deterministic | all of the above | no | PLANNED |
| V6 | Second external dataset | — | no | PLANNED |

## D. Missing entirely (no plan document executes them)

| # | Experiment | Supervisor link | Status |
|---|---|---|---|
| M1 | SAM zero-shot (box prompt, automatic mask) | Requirement B | MISSING |
| M2 | MedSAM zero-shot and fine-tuned | Requirement B | MISSING |
| M3 | SAM 2.1 | Requirement B | MISSING |
| M4 | SAM 3 / 3.1 | Requirement B | MISSING |
| M5 | Parameter-matched dense Swin (≈81 M) | MoE question | MISSING |
| M6 | Strong CNN anchor (DeepLabV3+ or nnU-Net) | Requirement C / D | MISSING |
| M7 | FLOPs, latency, peak-memory profile | efficiency | MISSING |
| M8 | Reproduction of a published BUSI→BUS-BRA baseline | Requirement D | MISSING |

**Counts**
- Valid or valid-with-caveats controlled experiments: **1 primary sweep (P2)**, plus P1 as a sensitivity analysis.
- Planned: 6.
- Missing: 9 (M1–M8 plus P3).
- Superseded or invalidated historical experiments: 6 (H3, H5, H7, H8, H9, H10).
