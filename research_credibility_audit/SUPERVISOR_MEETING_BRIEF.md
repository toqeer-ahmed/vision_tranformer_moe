# Supervisor meeting brief: breast-ultrasound segmentation project

Date: 2026-12-12. Prepared from an independent audit; the detailed evidence is in this folder.

## 1. What we have accomplished (verified)

- **A leakage-aware, provenance-tracked benchmark (protocol v2.1).**
  - Five models trained on BUSI with 5-fold cross-validation, one seed per fold, and tested on all 1,875 BUS-BRA images.
  - Models: Swin-T, Swin-T-MoE, U-Net, Attention U-Net and ResNet-50 U-Net.
  - All 25 runs are tied to one code commit and one split file.
  - We re-computed every number from the per-image outputs; they match exactly.
- **Earlier phases (9B–12) were found to be flawed and replaced.** The flaws:
  - the models used different test sets;
  - a phantom third class affected checkpoint choice;
  - a mask-file bug dropped some masks.

  The old results are kept as history.

## 2. What we learned

| Finding | How strong |
|---|---|
| Both Swin models score about 9–12 pp higher Dice on BUS-BRA than all three CNNs (69% vs 58–60%) in 5 of 5 folds | consistent, but **not statistically confirmed** once fold dependence is accounted for |
| The CNNs miss more lesions entirely (11–22% of BUS-BRA images get an empty prediction vs 2–4% for Swin). Swin over-segments (recall 81%, precision 68%) | descriptive |
| In-domain (BUSI), all five models are within about 4 pp; the pretrained ResNet-50 U-Net is highest | no significant differences |
| **MoE did not help.** No detected difference from dense Swin in Phase 9B (10 random splits) or v2.1, at 2.8× the parameters and no compute saving | a robust **negative** result; equivalence not proven |
| Patient-level and image-level BUS-BRA results agree | verified |
| No duplicates between BUSI and BUS-BRA, and none within BUS-BRA, under our image-hash screen | verified (screen only) |

## 3. What was methodologically weak (transparent)

1. **Duplicate leakage.** 11.4% of BUSI test images have a near-identical copy in their fold's training data under a stricter rule. Some duplicate copies carry conflicting class labels or masks.
2. **One training run per fold, and training was not reproducible.** The augmentation randomness was never seeded.
3. **The "transformer vs CNN" gap is confounded.**
   - Swin uses a coarse single-scale head; the CNNs use multi-scale U-Net decoders.
   - Pretraining differs: two CNNs were trained from scratch.
4. **The v2.1 report overstated significance.** Its "Holm-significant" marks come from tests that ignore fold dependence; none survives correction. It also called Swin and Swin-MoE "not different/equivalent", which the data do not establish.
5. **BUS-BRA has been looked at many times** while planning later phases, so it is no longer an untouched test set.
6. **Our absolute accuracy is below the literature.** A 2025 study trained on BUSI reports Dice 0.809 on BUS-BRA with a single model, against our best 0.692. Its protocol differs, but the gap is large.
7. **Power is limited.** With 5 folds, a difference smaller than about 10–16 pp cannot be reliably detected.

## 4. What remains incomplete

- **SAM family: not started.** SAM, MedSAM, SAM 2 and SAM 3 have no code, weights or results.
  - SAM 3 does exist (Meta, Nov 2025; SAM 3.1, Mar 2026). An earlier document wrongly said it did not.
- **Second external dataset:** not started.
- **Decoder-matched controls, from-scratch controls, multi-seed runs and deterministic training:** planned only.
- **A strong modern CNN baseline** (DeepLabV3+ or nnU-Net) is missing.
- **Compute profiling** (FLOPs, latency, memory) was never measured.
- **Comparison with 2024–2026 papers:** a verified table now exists, but no published method has been reproduced under our protocol.

## 5. What we propose next (revised protocol v3)

The core question becomes: **is the Swin advantage on BUS-BRA caused by the transformer encoder, the decoder design, or pretraining?** Proposed answer: a 2 × 2 design that swaps decoders between a transformer and a CNN encoder, with three seeds, a stricter duplicate-free split, exactly reproducible training, and a new external dataset. We add:

- three foundation-model references: MedSAM, SAM 2.1 and SAM 3, run with lesion-box prompts and fully automatically;
- one strong CNN anchor, to check our pipeline is competitive.

**Why this is stronger:**
- it changes one factor at a time;
- every analysis is fixed in advance;
- it covers the supervisor's SAM requirement;
- a null result is still interpretable.

**Cost:** an essential path of about 15–25 Kaggle GPU-hours (estimate).

## 6. Decisions needed from you

1. Training budget: **50 or 100** epochs (patience 10 or 15)?
2. **Three seeds on one split, or three independent splits?**
3. Use **ConvNeXt-T** as the main CNN in the decoder-swap design (cleaner match to Swin), keep ResNet-50, or both?
4. Run **all from-scratch controls** (pretraining factor), or only the minimum?
5. **Smallest Dice difference that matters**: 3 pp (cannot be resolved with this design), 5 pp, or another value with a stated rationale?
6. **Smallest normal-image false-positive difference that matters**, and at which threshold (any pixel, or more than 1% of the image)?
7. **Second external dataset**: BUS-UCLM (has normal images, only 38 patients), BrEaST (256 patients), or both?
8. **Two independent image reviewers** for the duplicate review: who?
9. **Swin-MoE**: report it as a negative result and stop, or run one parameter-matched dense control first?
10. **Which SAM-family models to prioritise**, and does "SAM version 3" mean Meta's SAM 3/3.1, MedSAM3 or MedSAM2?
11. Should the target paper be framed as a **generalization study** (recommended) rather than an MoE or architecture paper?
