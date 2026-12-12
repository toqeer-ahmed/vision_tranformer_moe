# Research contribution and novelty

Date: 2026-12-12. Novelty claims rest on the limited literature check in `LITERATURE_AND_2026_BENCHMARK_REVIEW.md`. "Not found" means not found in that search. It does not mean the work does not exist.

## 1. Candidate contributions

| # | Candidate contribution | Type | Novelty | Evidence now | Missing experiments | Feasibility (Kaggle T4) | Publication potential |
|---|---|---|---|---|---|---|---|
| C1 | MoE improves BUS segmentation | architecture / empirical | Low: MoE in Swin FFN blocks exists in medical segmentation (M⁴oE, Swin SMT) | Null in Phase 9B (10 random splits) and v2.1 (5 folds); equivalence not shown | capacity-matched dense Swin; routing analysis | high (1 extra arm) | Low as a positive claim; **moderate as a well-controlled negative result** (short paper or workshop) |
| C2 | MoE improves robustness or cross-dataset generalization | empirical | Low–moderate (no breast-ultrasound segmentation MoE study found) | BUS-BRA: Swin-MoE 68.8 vs Swin 69.2; fewer Dice < 0.1 failures (5.6 vs 6.8%, not tested) | the same as C1, plus a second external set | high | Low unless the capacity control shows something |
| **C3** | **Decoder design, not encoder family, explains the apparent transformer > CNN gap under domain shift** | methodological / systematic benchmark | **Moderate.** No breast-ultrasound study found with an encoder × decoder factorial under external testing | Motivating observation only: Swin with a single-scale head beats skip U-Nets by about 9–12 pp on BUS-BRA in 5/5 folds (not significant after correction) | the 2×2 factorial (A, B), ideally with ConvNeXt-T; seeds; split v2; second external set | high (Tier 1 ≈ 9–13 GPU-h, estimated) | **Moderate–good**, whichever way it comes out, provided absolute accuracy is near the literature |
| C4 | Medical foundation models generalize to breast ultrasound | foundation-model evaluation | Low on its own: SAM, MedSAM and SAM 3 have been benchmarked on BUSI (SAMUS, MedSAM3, Zhang et al.'s Nora) | none in this repo | MedSAM, SAM 2.1 and SAM 3 under our protocol, with oracle-box vs automatic prompts | high for inference; moderate for fine-tuning | Moderate **as part of C3**, not on its own |
| C5 | Behaviour differs on normal vs lesion images | empirical observation | Low–moderate | Normal-image FP 30–47% (any pixel), depends on the threshold; BUS-BRA has no normal images | an external set with normal images (BUS-UCLM: 419 normal frames, 38 patients) | moderate | Useful secondary endpoint |
| C6 | Different FP / FN trade-offs across architectures | empirical observation | Low | Swin: high recall (81%) with lower precision. CNNs: high precision, many empty predictions (11–22% of BUS-BRA images) | same as C3 | high | Secondary finding |
| C7 | Capacity or pretraining explains the differences | methodological | Moderate if done factorially | Not separable now | from-scratch Swin and ResNet-50 arms (Tier 2) | high | Strengthens C3 |
| C8 | A redesigned MoE (e.g. decoder- or scale-level experts) gives a measurable benefit | new architecture | Unknown; needs its own literature review | none | design, implementation, tuning | low–moderate (development cost, multiple-comparison risk) | Speculative. **Not recommended now** |

## 2. Assessment

- **There is no established novelty today (VF from the evidence above).**
  - The original MoE hypothesis returned a null result.
  - The transformer > CNN observation is confounded.
  - None of the supervisor's foundation-model work has started.
- **There is a credible path to a contribution (INT).** C3 asks a sharp question: does decoder design, encoder family or pretraining drive cross-dataset generalization in breast ultrasound? C3 can absorb several secondary findings:
  - C1 as a negative result;
  - C4 as a foundation-model reference;
  - C5 and C6 as error-profile analysis;
  - C7 as the pretraining factor.

  Together they form one coherent story.
- **A precondition is absolute accuracy (INT).** Our best BUS-BRA Dice (0.692) is about 12 pp below the closest published BUSI→BUS-BRA single model (0.809, Zhang et al., different protocol). A reviewer will ask whether architecture effects measured in a weak pipeline generalize. One strong anchor baseline and possibly a higher input resolution are needed before the factorial result carries weight.

## 3. Recommended positioning

**A generalization and robustness study with a systematic, factorial benchmark design.** It is not an architecture-development paper, and not an MoE paper.

Working title (illustrative): *"What drives cross-hospital generalization in breast-ultrasound lesion segmentation? Encoder, decoder, pretraining and foundation models under a leakage-controlled protocol."*

| Paper type | Fit | Reason |
|---|---|---|
| Architecture development | poor | no new architecture that works |
| Comparative benchmark | partial | many benchmarks already exist; needs the factorial angle to stand out |
| **Generalization / robustness study** | **best** | matches the BUSI→BUS-BRA question, the confounds already found, and the external-set plan |
| Foundation-model evaluation | partial | becomes a component of the study |
| Systematic MoE study | weak | one null comparison does not make a systematic study |

Combining "generalization study" with a "foundation-model reference arm" and an "MoE negative result" stays coherent, because all three answer the same question. Adding a new MoE design would not.
