# Protocol v3: independent recommendations

Date: 2026-12-12.

**Documents audited:** `protocol_v3_plan/` at commit `1926e30`:
- `PROTOCOL_V3_RESEARCH_PLAN.md`;
- `DECODER_MATCHED_EXPERIMENT_PLAN.md`;
- `DUPLICATE_GROUPING_AND_SPLIT_PLAN.md`;
- `DETERMINISTIC_TRAINING_PLAN.md`.

**Verdict:** the direction is sound, but **v3 should be modified before pre-registration.** The plan has three structural gaps:
1. It omits the supervisor's SAM-family commitment.
2. Its ResNet-50 vs Swin-T pairing does not isolate "encoder family".
3. It pre-registers effect thresholds (3 pp) that the design cannot resolve.

## 1. Answers to the audit questions

| # | Question | Finding | Label |
|---|---|---|---|
| 1 | Does the design isolate encoder and decoder effects? | **Partly.** The 2×2 (Swin / ResNet-50 × single-scale / skip) separates "decoder" from "encoder". But "encoder" bundles architecture, pretraining recipe and quality, normalization (LayerNorm vs BatchNorm), and stage widths. ResNet-50's widths (256 to 2048) differ from Swin-T's (96 to 768), so B's and ResNet-50 U-Net's skip decoders cannot be identical: 4.11 M vs 9.01 M parameters | VF (prototype), INT |
| 2 | Are A and B computationally and architecturally comparable? | Parameter counts are close (28.2 M and 31.6 M vs Swin 29.3 M and ResNet-50 U-Net 32.5 M). Activation memory: A 1.70 GB, B 2.68 GB at batch 16 (CPU estimate). Comparable enough, but decoders differ inside the skip arm | VF (CPU prototype) |
| 3 | Is pretraining treated consistently? | Only partly. Both encoders use ImageNet-1K weights, but HF Swin-T and torchvision IMAGENET1K_V1 come from very different training recipes. **ConvNeXt-T** (same recipe family as Swin-T, and the same stage widths, so the decoder is *identical*: 4,110,050 parameters in B and B′) is the cleaner CNN counterpart | VF (prototype counts), INT |
| 4 | Are parameter counts matched closely enough? | Within about 10% across the four Tier-1 arms. Acceptable, but not a capacity control | VF |
| 5 | Are preprocessing and resolution identical? | Yes: 224 px, same augmentation and normalization. 224 px may cap accuracy (see Q13, item 10 in §2) | VF (configs) |
| 6 | Are training budgets identical? | Same maximum epochs and patience. Pretrained and scratch arms converge differently; ResNet-50 U-Net's mean best epoch was 18.6 (minimum 5) in v2.1. Identical budgets are fair, but report convergence | VF, INT |
| 7 | Is model selection fair? | Same rule (validation lesion Dice), chosen on BUSI only. Fair. Selecting on lesion Dice ignores normal-image FPs; acceptable if declared | VF |
| 8 | Are 5 folds × 3 seeds sufficient? | For large effects (≥ 10–13 pp), possibly. **For 3 pp, no** (see §3.3 of the methodology audit). Seeds reduce only run-to-run noise. The Nadeau–Bengio n_test/n_train term does not shrink | VF (calculation), INT |
| 9 | Is the 60-run Tier 1 adequate? | Adequate for the main question **if** the decision rule targets the effect size actually observed (about 10 pp), not 3 pp | INT |
| 10 | Are the primary endpoints appropriate? | P1 = BUS-BRA lesion Dice is reasonable, but **BUS-BRA has been viewed repeatedly**. Make the *untouched* second external set the primary confirmatory endpoint, or pre-declare BUS-BRA as "previously viewed" | VF (history), INT |
| 11 | Are the 3 pp Dice and 10 pp FP thresholds justified? | **No.** They are not anchored to clinical relevance or annotation reliability. BUSI same-scan mask pairs have median IoU 0.837 and 23/156 below 0.5, so annotation noise exceeds 3 pp. FP: about 27 normal images per fold (pooled about 133), so SE ≈ 4 pp per model pooled and 9–10 pp per fold. 10 pp is near the noise floor, and the FP rate depends on the threshold | VF (data), INT |
| 12 | Is the statistical analysis suitable? | Mostly. Corrected t, Holm, cluster bootstrap and variance components are sensible. Add a **linear mixed model on per-image Dice** (random effects: patient within BUS-BRA, fold, seed within fold) as the primary estimator, with the corrected t as a sensitivity check. Pre-declare that "inconclusive" is a reportable outcome | INT |
| 13 | Is the 26–40 GPU-hour estimate realistic? | Plausible. v2.1 measured 4–11 min per run (including evaluation) at ≤ 50 epochs. With a 100-epoch cap, deterministic kernels and 3 seeds, 60 runs ≈ 7–13 GPU-h for Tier 1 (INT). **Unverified until Stage 1 measures the deterministic overhead.** At about 30 GPU-h/week (secondary source), Tiers 1–3 need 1–2 weeks | VF (timing), INT |

## 2. Recommended changes before pre-registration

1. **Add a foundation-model arm (Requirement B).**
   - Stage 3 of the roadmap covers MedSAM (box prompt), SAM 2.1-small and SAM 3/3.1. Fine-tuning is optional.
   - Report oracle-box results separately from fully automatic models.
   - Check each model's training data for BUSI and BUS-BRA before calling any result "zero-shot". SAMUS trained on BUSI (VF).
2. **Make ConvNeXt-T the primary CNN encoder in the factorial.** Keep ResNet-50 as a secondary pair, so the v2.1 numbers stay connected.
   - This makes the skip decoder identical across encoders.
   - It narrows the pretraining-recipe difference.
   - Cost: +30 runs (about +5–7 GPU-h, estimated). If compute is short, run the ConvNeXt pair *instead of* the ResNet-50 A arm, not in addition.
3. **Re-state the decision rules around effect sizes the design can detect.**
   - Primary question: "Does the ≈10 pp Swin–CNN BUS-BRA gap persist when decoders are matched?" Test the main effects of encoder and decoder, and their interaction, with the 90% CI reported.
   - Equivalence claims are permitted only for margins larger than the achieved CI half-width. State in advance that ±3 pp is unattainable.
4. **Primary endpoint.** Either the second external set, untouched and frozen before Stage 2, or BUS-BRA pre-declared as previously viewed. Report both.
5. **Add an absolute-accuracy anchor.**
   - Run one strong published-style baseline (DeepLabV3+ with a pretrained CNN encoder, or nnU-Net 2D) under the v3 protocol.
   - The closest published BUSI→BUS-BRA single model reaches Dice 0.809 vs our 0.692.
   - If the anchor beats every v3 arm by a wide margin, the factorial conclusions must be framed as relative to a common, sub-optimal recipe.
6. **Clarify normal-image handling.**
   - Keep the normal images, which is clinically realistic.
   - Add a pre-declared sensitivity analysis that trains *without* them, matching the literature (one extra arm, Swin only), if compute allows.
   - Report FP at ≥ 2 thresholds (any pixel; > 1% area) and per patient where possible.
7. **Swin-MoE.** Keep it out of the confirmatory family (as the plan already says).
   - If the supervisor wants the MoE question closed, add **one** capacity-matched dense Swin arm (about 81 M parameters, e.g. a widened FFN) at 5 folds × 1 seed.
   - Otherwise report the MoE result as negative and stop.
8. **Pre-register the 51-pair visual review and the 8 class-mixed groups** before any v3 output exists (as planned). Record each rater's decisions separately.
9. **Profiling.** Add FLOPs, latency and peak memory for every arm, measured once on a T4 with batch 1 and 16.
10. **Resolution.** Do not change it in v3, because doing so would confound everything. Note it as a limitation, and consider a 256 or 384 px sensitivity analysis only for the best arm.

## 3. What should stay unchanged

- The frozen-split, provenance and hash-check machinery.
- Native-resolution per-image metrics.
- The rule of selection on BUSI only.
- Blind summarization of test and external metrics until all runs finish.
- The two-run reproducibility gate (R1/R2) before Stage 2.
