# Supervisor commitments and Q1 research checklist
Updated 2026-12-27. Checked = completed evidence, not just written code.

## Completed (exploratory evidence)
- [x] BUSI → BUS-BRA external evaluation.
- [x] Vanilla Swin and MoE comparison (no established mean gain or equivalence; old stages superseded).
- [x] U-Net, Attention U-Net, ResNet-50 U-Net baselines.
- [x] SAM, MedSAM, SAM 2.1 and SAM 3 frozen automatic predicted-box comparisons.
- [x] Additional public datasets BrEaST and BUS-UCLM.
- [x] Confidence-aware heuristic gating, fallback and geometric ablation.
- [x] Independent recalculation from the completed archive, preservation of prior aggregate results and SHA-256.
- [x] Next experiment code/notebook and CPU synthetic tests (not GPU completion).

## Next notebook — execute on remote GPU; uncompleted until output audit
- [ ] Smoke completed with every selected worker, repeat hashes examined.
- [ ] DeepLabV3-ResNet50 stronger CNN reference (not nnU-Net).
- [ ] Source-only independent lesion-presence classifier and temperature scaling.
- [ ] Compare raw, heuristic, presence-gated and consistency refinement; report missed-lesion/FP trade-off.
- [ ] Repeat fresh training across 5 folds and 3 seeds (forward and reverse).
- [ ] Reverse BUS-BRA → BUSI, grouped by patient/near-duplicate; no reverse presence gate.
- [ ] Verify ZIP, per-image pairing, fold/seed uncertainty, classifier calibration metrics, timing and provenance.
- [ ] Preserve full ZIP privately; commit only approved aggregate findings.

## Before a confirmatory manuscript / Q1 submission
- [ ] Supervisor agree primary hypothesis/endpoints and training budget.
- [ ] Two independent reviewers adjudicate mixed-label BUSI groups, masks and cross-cohort candidates; do not use predictions for adjudication.
- [ ] Verify dataset licenses, patient grouping and foundation pretraining exposure; no unsupported clinical claims.
- [ ] Select genuinely untouched external cohort(s), check public dataset terms/labels, pre-register source-only procedure before inspecting results.
- [ ] Investigate whether observed gap is encoder, decoder, pretraining or recipe: matched decoder and from-scratch controls if making causal architecture claims.
- [ ] Assess stronger nnU-Net or task-optimized reference if shared recipe remains below comparable literature.
- [ ] Add boundary measures with valid spatial calibration if available, controlled speed/memory/FLOPs.
- [ ] Pre-specify confirmatory contrasts, power/uncertainty and multiplicity; no naive independent-fold tests.
- [ ] Verify novelty against current literature; draft manuscript including negative MoE and SAM3 findings.
- [ ] Locked external evaluation once. Report nulls/failures honestly; Q1 acceptance not guaranteed.

See [AUDIT.md](AUDIT.md), [comparison.csv](comparison.csv), [provenance.json](provenance.json) and the new [protocol](../../reliability_research/README.md).
