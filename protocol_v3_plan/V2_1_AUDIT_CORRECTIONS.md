# Corrections arising from the v2.1 audit and the v3 planning work

Date: 2026-12-12. Status: **list of corrections only.** Neither `results/protocol_v2_1/PROTOCOL_V2_1_RESULTS.md` nor `results/protocol_v2_1/V21_INDEPENDENT_FINAL_AUDIT.md` has been edited. Both are committed (`f73bbbf`, `c3cff75`) and should be amended by an explicit, reviewed change, or superseded by a dated addendum. Nothing here changes a v2.1 number. All 45 table cells were independently reproduced in the audit.

Labels: **[V]** verified, **[V-doc]** stated in official PyTorch documentation but not yet confirmed on the Kaggle GPU, **[R]** recommended wording or action, **[H]** hypothesis.

---

## Part A — Corrections to `PROTOCOL_V2_1_RESULTS.md` (from the audit register)

| # | Report location | Current text (abridged) | Problem and evidence | Corrected wording [R] | Severity |
|---|---|---|---|---|---|
| A1 | §4 table, §5.2 | "Holm" column marks Swin-MoE − U-Net and Swin-MoE − Attention U-Net as significant (0.039); "After correction, only … are significant" | **[V]** A naive fold-paired t-test ignores overlap between training sets. Nadeau–Bengio corrected: smallest Holm-adjusted p = 0.181. Holm across all 30 tests: smallest 0.079. With n = 5, the exact sign-flip minimum p is 0.0625 | "Both Swin models score higher than all three CNNs on BUS-BRA in 5 of 5 folds (+8.4 to +11.7 pp). No comparison is statistically significant after correcting for dependence between folds; the result is consistent but not confirmatory." | Major |
| A2 | §5.1 | "Swin-MoE is not better than dense Swin, either in-domain or zero-shot." | **[V]** On BUS-BRA, Swin-MoE wins 4 of 5 folds; the mean favours Swin by +0.47 pp only because of one fold (+7.6). TOST at ±3 pp fails (p = 0.117). Nadeau–Bengio 90% CI −5.5 to +6.5 pp | "We found no evidence that Swin-MoE differs from dense Swin, in-domain or zero-shot; differences larger than about ±5–6 pp are unlikely, but equivalence within ±3 pp is not shown." | Major |
| A3 | §5.1, §6 | "That came from the selection rule" / "The selection rule alone changed single-run BUS-BRA Dice by as much as +37.2 pp" | **[V]** v2.0 and v2.1 runs differ from epoch 1 in all 25 `history.csv` pairs. A same-epoch pair differs by 8.2 pp. **New (Part B1):** the augmentation RNG was not seeded, so the two sweeps also saw different augmentations | "v2.1 differs from v2.0 in the selection rule and also in the training trajectory: neither augmentation randomness nor GPU kernels were deterministic. The largest changes occurred where v2.0 had selected epochs 2–14, which is consistent with premature selection, but per-run attributions are approximate (same-epoch pairs differ by up to 8 pp)." | Major |
| A4 | §6 bullet "Near-duplicates" | "The split groups near-duplicates (104 groups, 229 images)" | **[V]** Under dHash ≤ 6 or correlation ≥ 0.98, 89 test images (11.4%) still have a same-scan copy in train/val. The 60 closest pairs were confirmed visually. Leaked lesion images scored lower; clean-subset means are 0.3–0.7 pp higher; the model ranking is unchanged | "Near-duplicates were only partly controlled: 89 of 780 test images (11.4%) have a near-identical copy in the same fold's training data under a stricter rule. A clean-subset sensitivity analysis changes mean lesion Dice by +0.3 to +0.7 pp and does not change the ranking." Add the clean-subset table | Major |
| A5 | §6 (missing) | — | **[V]** Swin decodes a single 7 × 7 map with no skip connections; all CNNs are skip U-Nets | Add the limitation: "Encoder family is confounded with decoder design (single-scale head vs multi-scale skip decoder). The comparison is Swin-with-single-scale-head vs CNN-U-Nets, not transformer vs CNN in general." | Major |
| A6 | §3, §5.3, §6 Spearman | "BUSI test rank does not predict BUS-BRA rank (ρ = 0.27)"; "Validation lesion Dice does not predict BUS-BRA Dice (ρ = −0.09)" | **[V]** Pooled ρ mixes models. At model level n = 5 (ρ = −0.10). Within-model BUSI–BUS-BRA ρ ranges +0.3 to +0.9 (n = 5 each) | "ResNet-50 U-Net is best in-domain but worst zero-shot (rank reversal). Pooled over runs we detect no association; within models the association is positive but estimated from 5 runs each." | Moderate |
| A7 | §3 precision column | Precision is shown without its conditioning | **[V]** Precision is averaged only over images with a non-empty prediction. 1.8–22.2% of images are excluded, which favours models that miss more | Footnote, plus pooled precision and common-subset precision (Swin 70.7, Swin-MoE 69.9, U-Net 75.8, Attention U-Net 79.6, ResNet-50 U-Net 78.9) | Moderate |
| A8 | §6 (missing) | — | **[V]** 8 same-scan groups carry conflicting class labels; normal (1) and normal (34) are copies of annotated benign images | Disclose, with the optional sensitivity analysis | Moderate |
| A9 | §3 definitions | "Detection means the prediction overlaps the lesion" | **[V]** That is TP > 0 only. With IoU ≥ 0.5: Swin 70.0, Swin-MoE 67.7, U-Net 59.3, Attention U-Net 57.6, ResNet-50 U-Net 58.7 | Report both definitions | Minor |
| A10 | §5.2 | "3–4× more near-zero-Dice images" | **[V]** The ratios are 2.6–4.6× | "2.6–4.6×" | Minor |
| A11 | §6 FP | "the normal-image FP rate rose for every model" | **[V]** Fold-mean increases are seen in 3–5 of 5 folds; each fold has about 27 normal images (±8–18 pp binomial uncertainty) | "rose on average for every model (in 3 to 5 of 5 folds)" | Minor |
| A12 | §3 area ratio | "median predicted/true area ratio" | **[V]** It is the mean of the per-fold medians | Label it accordingly | Minor |
| A13 | §7 | "To reproduce: run the notebook …" | **[V]** Training is not deterministic. **New:** augmentations are unseeded (Part B1) | Add: "Re-runs will not reproduce individual runs; per-run differences of several pp are expected." | Minor |
| A14 | `configs/protocol_v2/base.yaml` comment, report §1 (implicit) | `deterministic: true` | **[V]** This sets only the cuDNN flags; `torch.use_deterministic_algorithms` is never called, and the augmentation RNG is unseeded | In the report text, say "cuDNN deterministic flags only". Do not edit the frozen config; record this in the addendum | Minor |

---

## Part B — Corrections to my own audit (`V21_INDEPENDENT_FINAL_AUDIT.md`)

The v3 planning work produced new evidence that changes some statements in the audit I wrote.

| # | Audit location | Audit statement | New evidence | Correction [R] | Severity |
|---|---|---|---|---|---|
| B1 | §0, §9, D2 | Run-to-run divergence attributed to GPU nondeterminism ("because only cuDNN was made deterministic") | **[V]** Albumentations 2.0.8 `Compose` uses its own RNG and ignores global seeds; `get_transforms` passes no seed. A CPU check with the real `protocol_v2` code (`evidence/scripts/aug_rng_check.py`): same seed → different augmentations; both workers share one augmentation stream; the stream repeats every epoch | Divergence has at least two causes: unseeded augmentation, which is certain, and GPU kernel nondeterminism, which is plausible but not separately measured. The suggested D2 wording becomes "…because neither the augmentation random state nor the GPU kernels were deterministic…" | Major (changes the stated cause) |
| B2 | §13 next steps, "Determinism" | "`torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, verified by running one fold twice" | **[V-doc]** PyTorch documents that bilinear `interpolate` backward and `NLLLoss` raise errors on CUDA in deterministic mode. Every arm uses cross-entropy, and four of the five use bilinear upsampling with gradients | Not sufficient on its own. Also needed: deterministic replacements for CE and bilinear resize, and per-worker reseeding of the albumentations `Compose`. See `DETERMINISTIC_TRAINING_PLAN.md` | Moderate |
| B3 | §8, §13 "Split" | Strict rule (dHash ≤ 6 or corr ≥ 0.98) presented as the fix | **[V]** Under that rule: 143 groups, 322 images. But 51 ungrouped pairs in the review band (dHash ≤ 10 or corr ≥ 0.95) include obvious same-lesion series, e.g. malignant (3)–(9) and benign (433)/(435)/malignant (145) | The rule is necessary but not sufficient. A recorded two-rater visual merge step is required; see `DUPLICATE_GROUPING_AND_SPLIT_PLAN.md` | Moderate |
| B4 | §8 | Mask consistency inside duplicate groups not examined; published prior evidence not cited | **[V]** Of 156 grouped pairs where both copies are annotated, 23 have mask IoU < 0.5 after resizing; some identical frames have disjoint masks (e.g. benign (236)/(247)). Pawłowska, Karwat and Żołek, *Data in Brief* 48 (2023), report BUSI duplicates and mask discrepancies | Add both to the data-quality section; cite the letter after reading its full text | Moderate |
| B5 | §13 next steps | Power of 3 seeds × 5 folds not quantified | **[V]** From the v2.1 fold SDs, the 80%-power minimum detectable BUS-BRA difference with the Nadeau–Bengio correction is about 16 pp for Swin vs ResNet-50 U-Net and about 10 pp for Swin vs Swin-MoE. The naive figures are 10 and 7 pp. Averaging over seeds reduces only the seed part of the variance | State the power limits in the v3 pre-registration (`PROTOCOL_V3_RESEARCH_PLAN.md` §6.5) | Moderate |
| B6 | Commit message of `c3cff75` | "discrepancy register (D1-D13)" | **[V]** The register has D1–D12 plus one unnumbered row (the decoder confound) | In an addendum, number the decoder confound D13. History is not rewritten | Minor |
| B7 | §10 "Other qualifications" / report header | "Optimiser, schedule, augmentation and loss are kept identical to Phases 9B–12" (`base.yaml`) | **[V]** The code is identical, but the effective augmentation randomness depends on the albumentations version. The Phase 9B–12 environments were not re-checked | Comparability with Phases 9B–12 is "same code, possibly different effective augmentation" | Minor |

---

## Part C — Recommended handling

**[R]**
1. **Write a dated addendum.** Create `results/protocol_v2_1/PROTOCOL_V2_1_ADDENDUM.md` that applies Parts A and B, and link it from the top of the results report. *(Drafted 2026-12-12 as `protocol_v3_plan/PROTOCOL_V2_1_ADDENDUM.md`. Moving it under `results/` and adding the link is left for a separate, reviewed change.)* This keeps the original committed text, which is preferable for traceability over silently rewriting it.
2. **Add the no-training analyses** from the audit to the addendum. They need only the existing per-image CSVs:
   - Nadeau–Bengio tests;
   - the clean-subset table;
   - pooled and common-subset precision;
   - IoU ≥ 0.5 detection;
   - the false-positive area thresholds;
   - descriptive BUS-BRA subgroups.
3. **Keep the roles fixed.** v2.1 stays the primary v2 analysis and v2.0 the sensitivity analysis. Neither is re-run. v3 is a new, separately pre-registered study.
