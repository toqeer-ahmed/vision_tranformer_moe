# Protocol v3 research plan

**Question:** where does the Swin models' BUS-BRA generalization advantage come from?

Date: 2026-12-12. Status: **draft plan for discussion. Not pre-registered yet, not committed.** Nothing was trained, no GPU was used, no existing code or result was changed, and the frozen v2.1 protocol (`a79ef0e`) and split v1 are untouched.

Companion documents in this folder:
- `DECODER_MATCHED_EXPERIMENT_PLAN.md` (Task 1)
- `DUPLICATE_GROUPING_AND_SPLIT_PLAN.md` (Task 2)
- `DETERMINISTIC_TRAINING_PLAN.md` (Task 3)
- `V2_1_AUDIT_CORRECTIONS.md`
- `evidence/`: scripts and outputs behind every [V] statement

Labels:
- **[V]** verified: repository, local data, v2.1 outputs, or a CPU script in `evidence/`;
- **[V-doc]** official documentation, not yet confirmed on the Kaggle GPU;
- **[R]** recommendation;
- **[H]** hypothesis, to be tested and not assumed.

---

## 1. Objective and the four candidate explanations

The v2.1 observation **[V]**: Swin and Swin-MoE scored 8–12 pp higher than three CNN U-Nets in BUS-BRA lesion Dice, in 5 of 5 folds. This is consistent but not statistically confirmatory. The advantage came mostly from fewer missed lesions.

| # | Candidate explanation | What isolates it in v3 |
|---|---|---|
| E1 | Transformer encoder architecture | Encoder main effect in the 2 × 2 encoder × decoder factorial, with the decoder held fixed |
| E2 | Single-scale vs multi-scale decoder | Decoder main effect in the same factorial (new arms A and B) |
| E3 | ImageNet pretraining | The same architectures trained from random initialisation |
| E4 | Training randomness and data splitting | 3 seeds × 5 folds on a stricter, leakage-controlled split v2; deterministic training; a variance-component analysis; a replication contrast for the v2.1 headline |

**[H]** Any combination of E1–E4 may hold, including none. The plan pre-specifies how each outcome will be read (§6.3) and makes no prediction.

---

## 2. Experimental arms

All arms use the same recipe (§4). "Exists" means the architecture is already implemented and was run in v2.1. **[V]** Parameter counts are from the CPU prototype; the existing ones match the v2.1 `run_metadata.json` exactly.

| Tier | Arm | Encoder / init | Decoder | Params | Code status | Runs (5 folds × 3 seeds) |
|---|---|---|---|---|---|---|
| 1 | `swin_vanilla` | Swin-T / ImageNet | single-scale 7 × 7 head | 29,290,108 | exists | 15 |
| 1 | **A** `resnet50_single_scale` | ResNet-50 / ImageNet | single-scale 7 × 7 head | 28,227,906 | new | 15 |
| 1 | **B** `swin_skip_unet` | Swin-T / ImageNet | multi-scale skip decoder | 31,630,748 | new | 15 |
| 1 | `resnet50_unet` | ResNet-50 / ImageNet | multi-scale skip decoder | 32,520,994 | exists | 15 |
| 2 | `swin_vanilla_scratch` | Swin-T / random | single-scale | 29,290,108 | exists (`pretrained: false`) | 15 |
| 2 | `resnet50_unet_scratch` | ResNet-50 / random | multi-scale | 32,520,994 | config exists | 15 |
| 2+ (optional) | A and B from scratch | random | — | — | new | 30 |
| 3 | `unet`, `attention_unet` | scratch CNN U-Nets (reference) | skip | 31.0M / 31.4M | exist | 30 |
| 4 (optional) | ConvNeXt-T + single-scale (A′); ConvNeXt-T + skip (B′) | ConvNeXt-T / ImageNet | identical to Swin's head / identical to B's decoder | 29.6M / 31.9M | new | 30 |
| — (optional) | `swin_standard_moe` | — | — | 81.1M | exists | 15 |

**[R] Swin-MoE is not a confirmatory arm in v3.** v2.1 already gave a null result for it, and it costs as much as two dense arms. Include it only if the supervisor wants the MoE question replicated.

---

## 3. Data

- **[V] BUSI (development).** 780 images (437 benign, 210 malignant, 133 normal); masks are OR-merged; no patient identifiers.
- **[R] Split.** Use split v2 (`DUPLICATE_GROUPING_AND_SPLIT_PLAN.md`):
  - dHash ≤ 6 or correlation ≥ 0.98, plus a recorded two-rater visual review;
  - the 8 class-mixed groups kept intact, with sensitivities S-a and S-b;
  - `StratifiedGroupKFold`, 5 folds, inner validation 1/8, seed fixed before generation;
  - frozen and committed before any v3 training.
- **[V] BUS-BRA (external, untouched).** 1,875 images, 1,064 patients (`Case`), 4 devices, all with lesions.
- **[R] What "untouched" means for BUS-BRA:**
  - it is used only for the final evaluation of each run's selected checkpoint;
  - no preprocessing, threshold, epoch, architecture or analysis choice may depend on BUS-BRA results;
  - BUS-BRA metadata (pathology, BI-RADS, device) are used only for pre-specified subgroup analyses.
- **[R] Second external dataset (§8).** Acquire, check and freeze it (file-list hash) **before** Stage 2. Evaluate it in the same way. BUS-UCLM is preferred because it includes normal images, which allow external specificity to be measured. BrEaST is second.

---

## 4. Training recipe (identical across arms)

- **[V] Kept from v2.1:**
  - AdamW, lr 1e-4, weight decay 0.05, cosine schedule;
  - batch 16, 224 × 224, AMP;
  - CE + FocalTversky(0.3, 0.7, 1.33) + 0.5 · Sobel loss;
  - the same augmentation list;
  - checkpoint selection on validation `img_dice_lesion`.
- **[R] Why selection stays the same.** v2.1 raised normal-image false positives. Changing the selection metric *because of* that test-set observation would be test-informed tuning. The rule stays; normal-image FP is a key secondary endpoint.
- **[R] New in v3:**
  - deterministic training with seeded augmentation (`DETERMINISTIC_TRAINING_PLAN.md`);
  - per-step loss logging and peak-memory logging.
- **[R] Training budget (supervisor decision):**
  - max 100 epochs, patience 15, T_max 100, for every arm, including the scratch arms;
  - justified by validation evidence only: 5 of 25 v2.1 runs hit the 50-epoch cap, and two peaked at epoch 48;
  - the alternative is to keep 50 / 10.
- **[R] Seeds:** fixed in advance as {1, 2, 3}. The same three seeds are used for every arm and fold.
- **[R] Failed runs** (non-finite loss, crash):
  - with deterministic training, a re-run with the same seed reproduces the failure, so failures are **not** replaced with new seeds;
  - report the number of failed runs per arm;
  - the primary analysis uses completed runs;
  - a sensitivity analysis scores a failed run as Dice 0 on all images.

---

## 5. Stages and gates

| Stage | Content | GPU? | Gate to pass before the next stage |
|---|---|---|---|
| 0 | Supervisor review of this plan, then: visual review and split v2 freeze; implementation of `protocol_v3` package and configs; unit tests; analysis script written and validated on the existing v2.1 outputs; second external dataset frozen; **commit everything** = pre-registration (tag `protocol-v3.0-prereg`) | No | All unit tests pass; pre-registration committed and pushed |
| 1 | Reproducibility tests R1, R2 (`DETERMINISTIC_TRAINING_PLAN.md` §5); peak-memory and timing measurement. No test or external evaluation | Yes (short) | Bit-identical twice-runs; memory fits; compute budget re-estimated from timings |
| 2 | Tier 1 (60 runs) | Yes | All 60 runs complete or failures documented |
| 3 | Tier 2 and Tier 3 (60 runs), then optional Tier 2+ / 4 | Yes | — |
| 4 | Run the pre-registered analysis script once on all outputs; write the report. Anything not in this plan is labelled exploratory | No | — |

**[V] Compute basis.** In v2.1, the 25 runs took 192 GPU-minutes. That is 8.5–15.0 s per epoch, including evaluation: Swin 8.5, ResNet-50 U-Net 8.8, Swin-MoE 12.9, U-Net 13.5, Attention U-Net 15.0.

**[H] Estimate** (assuming about 55 epochs for pretrained arms and up to 100 for scratch arms at the 100-epoch budget, and a deterministic-mode overhead of 1.0–1.5×, to be measured in Stage 1):

| Tier | GPU-hours |
|---|---|
| Tier 1 | 9–13 |
| Tier 2 | 7–11 |
| Tier 3 | 10–16 |
| Tier 4 | 5–7 |

That totals about 26–40 GPU-hours for Tiers 1–3, and about 31–47 with Tier 4. Secondary sources describe Kaggle's GPU quota as about 30 hours per week. Check the account's actual quota. Two runs can share a "T4 × 2" session, one per GPU, if Stage R1 confirms determinism in that setting.

---

## 6. Statistical analysis plan (to be frozen at pre-registration)

### 6.1 Endpoints

All Dice-type metrics are per image at native resolution, as in v2.1.

**Primary endpoint**
- **P1. BUS-BRA lesion Dice:** mean per-image Dice over all 1,875 BUS-BRA images, per run.

**Key secondary endpoints** (confirmatory, with their own multiplicity families)
- **S1. BUSI test lesion Dice:** mean per-image Dice over test images with a lesion.
- **S2. BUSI normal-image false-positive rate:** the share of normal test images with any predicted lesion pixel.

**Other secondary endpoints** (descriptive, with 95% CIs, unadjusted, labelled exploratory)

*Normal-image false-positive metrics, BUSI* (and the second external set if it has normals):
- FP rate at any-pixel (= S2);
- FP rate when the predicted area exceeds 1% of the image;
- FP rate requiring one connected component of at least 0.1% of the image area (8-connectivity);
- mean predicted-area fraction on normal images;
- image-level specificity = 1 − FP rate.

All are computed on raw argmax masks with **no post-processing**.

*Detection metrics, on BUS-BRA and BUSI lesion images:*
- detection (TP > 0): the predicted mask overlaps the GT mask by at least one pixel;
- detection (IoU ≥ 0.5): image-level IoU of the merged masks ≥ 0.5;
- near-zero Dice rate: Dice < 0.1;
- empty-prediction rate;
- lesion-level detection with connected components, for multi-lesion images (exploratory).

*Shape and boundary metrics:*
- IoU, recall and precision, reporting all three versions of precision: pooled, per-image over non-empty predictions (with the excluded count), and common-subset;
- HD95 with the number of images scored, plus a version that assigns the image diagonal to missed images;
- predicted/true area ratio (pooled median);
- BUSI pooled foreground Dice.

*Subgroups* (BUS-BRA, descriptive): pathology, BI-RADS, device. Second external dataset: P1 and S2 equivalents.

### 6.2 Data structure and dependence

**[R]** For every arm a, fold f ∈ {0…4} and seed s ∈ {1, 2, 3}, a run produces one score Y_afs per endpoint. Two kinds of dependence exist:
1. **Training-side.** The five training sets overlap by about 75%. Runs on the same fold share data. Seeds add training noise.
2. **Test-side.**
   - BUS-BRA is one fixed set: every run is scored on the same images, which are clustered by patient (`Case`).
   - BUSI test folds are disjoint, but images are clustered within duplicate groups.

### 6.3 Confirmatory contrasts and decision rules

**[R] Family F1** (primary endpoint P1; 4 contrasts; Holm at α = 0.05):

| Contrast | Definition (cell means over seeds and folds) | Answers |
|---|---|---|
| R: replication | (Swin, SS) − (ResNet-50, MS) | Does the v2.1 headline hold on the new split with 3 seeds? (E4) |
| C_enc: encoder main effect | ½[(Swin, SS) − (R50, SS)] + ½[(Swin, MS) − (R50, MS)] | E1 |
| C_dec: decoder main effect | ½[(Swin, SS) − (Swin, MS)] + ½[(R50, SS) − (R50, MS)] | E2 |
| C_int: interaction | [(Swin, SS) − (Swin, MS)] − [(R50, SS) − (R50, MS)] | Does the decoder effect depend on the encoder? |

Note: R = C_enc + C_dec.

**[R] Family F2** (pretraining, on P1; 3 contrasts; Holm):
- P_swin = (Swin, SS, ImageNet) − (Swin, SS, scratch);
- P_r50 = (R50, MS, ImageNet) − (R50, MS, scratch);
- P_int = P_swin − P_r50.

**[R] Families F3 and F4:** the four F1 contrasts on S1 and on S2. Holm within each endpoint.

**[R] Smallest effect size of interest (SESOI):**

| Endpoint | SESOI |
|---|---|
| P1, S1 (Dice) | ±3 pp |
| S2 (FP rate) | ±10 pp (larger, because each fold has only about 27 normal images) |

**[R] Every confirmatory contrast is classified once, by these rules:**
- **"Effect":** the Holm-adjusted p < 0.05 (§6.4), **and** the sign agrees in at least 4 of 5 fold means, **and** the patient-cluster bootstrap 95% CI (§6.4) excludes 0.
- **"Practically equivalent":** the 90% corrected CI lies within ±SESOI (TOST).
- **"Inconclusive":** anything else.

### 6.4 Methods that account for fold and seed dependence

**[R]**
1. **Training-side uncertainty (main test).**
   - Average the three seeds within each fold, then compute the contrast per fold: c_f, giving 5 values.
   - Apply the Nadeau–Bengio corrected resampled t-test:
     t = c̄ / √[(1/5 + n_test/n_train) · s²_c], with df = 4.
   - n_test/n_train is pre-registered as the BUSI ratio from split v2 (about 0.29). It is also used for BUS-BRA, as a stated heuristic.
   - Report the naive paired t-test alongside, labelled as such.
2. **Test-side uncertainty.**
   - BUS-BRA: patient-cluster bootstrap. Resample `Case` with replacement, B = 5,000, seed fixed. Recompute the contrast on the per-image Dice averaged over all 15 runs of each arm. Report the percentile 95% CI.
   - BUSI S1 and S2: the same, with resampling over split-v2 duplicate groups within folds.
3. **Variance components** (E4; descriptive).
   - For each arm and endpoint, fit Y_fs = μ + u_f + e_fs, with fold random effect u_f and seed residual e_fs, by REML or method of moments.
   - Report σ²_fold, σ²_seed and the share of variance due to the split.
   - Report the same for each F1 contrast.
   - Also report the share of the 45 within-fold seed pairs (3 × 3 per fold × 5 folds) in which each contrast is positive.
4. **Sensitivity model** (exploratory). A linear mixed model on per-image BUS-BRA Dice:
   - fixed effects: encoder × decoder;
   - random intercepts: fold, run (nested within fold), patient, and image (nested within patient);
   - fitted in R `lme4`/`glmmTMB` or a Bayesian equivalent;
   - Dice is bounded and has many zeros, so a beta or zero-inflated model is listed as a further sensitivity analysis.

### 6.5 Power and precision (honest statement)

**[V] Basis:** from the v2.1 fold-level standard deviations at 1 seed, 80% power and two-sided α = 0.05:

| Comparison | Minimum detectable BUS-BRA difference, Nadeau–Bengio | Naive |
|---|---|---|
| Swin vs ResNet-50 U-Net | about 16 pp | about 10 pp |
| Swin vs Swin-MoE | about 10 pp | about 7 pp |
| BUSI lesion Dice, any of these | about 4–7 pp | — |

- **[H] Seed averaging helps only partly.** It shrinks only the seed component of the variance, so the corrected test may stay underpowered for differences below about 8–10 pp on BUS-BRA.
- **[R] What this means for reporting:**
  - inconclusive results are a pre-declared, reportable outcome;
  - effect sizes and CIs are the main deliverable, not p-values;
  - power must not be "rescued" afterwards by changing the analysis.
- **[R] Alternative design to discuss with the supervisor:** 3 *different* 5-fold partitions (repeated cross-validation) instead of 3 seeds on one partition. That gives 15 partly independent training/test splits and allows the corrected repeated-CV test, which has more power. The cost is that split and seed variance become harder to separate. The requested design (one split, 3 seeds) is kept as the default.

### 6.6 Multiplicity strategy

**[R]**
- **Confirmatory claims** come only from F1–F4, with Holm within each family.
- **F1 is the headline family.** F2–F4 are confirmatory-secondary.
- **No adjustment across families.** This is pre-declared; the alternative, Holm over all 15 tests, is reported as a sensitivity analysis.
- **Everything else is exploratory:** all other endpoints, subgroups, Tier 3 and Tier 4 comparisons, and the second external dataset. It is reported with unadjusted CIs and the word "exploratory".

### 6.7 Pre-registered sensitivity analyses

**[R]**
- **S-a:** exclude normal (1) and normal (34), the copies of annotated benign images.
- **S-b:** exclude all members of the 8 class-mixed groups.
- **Failed runs scored as Dice 0** (§4).
- **Holm over all confirmatory tests together.**
- **Per-device BUS-BRA analysis** of F1. The U-Systems stratum (n ≈ 25) is reported descriptively only.
- **If the warn-only determinism fallback is used:** repeat F1 using only runs whose reproducibility was confirmed, where applicable.

---

## 7. Pre-registration and blinding procedure

**[R]**
1. **Commit the frozen inputs before Stage 2,** with an annotated tag:
   - this plan, amended after supervisor review, as `PROTOCOL_V3.md`;
   - split v2 and its report;
   - the `protocol_v3` code and configs;
   - the second-external-dataset manifest;
   - the analysis script.
2. **Write and test the analysis script on the existing v2.1 outputs** (5 arms × 5 folds × 1 seed), so it is debugged before any v3 output exists.
3. **Run the analysis once on v3 outputs.** Any later change is reported as a deviation, with its reason.
4. **Keep the pipeline blind.** Stage-1 tests never run test or external evaluation. During Stages 2–3, nobody inspects or summarises test or external metrics until all runs are complete. The notebook prints only validation metrics; test and external CSVs are written to disk but not summarised.

---

## 8. Literature, additional datasets, comparators (Task 5)

Verification status is given for each item. "Verified" means the bibliographic facts were confirmed in this session from the publisher, PMC, arXiv, Mendeley Data, Zenodo or TCIA listings, through search results. "Not re-verified" means a standard reference whose details should be checked before citing. **No dataset was downloaded.**

### 8.1 Candidate second external datasets

| Dataset | Facts (verified) | Suitability notes [R] |
|---|---|---|
| **BUS-UCLM**: Vallez et al., Mendeley Data, v3, 27 Jan 2025, doi 10.17632/7fvgj4jsp7.3 | 683 images (174 benign, 90 malignant, 419 normal) from 38 patients; Siemens ACUSON S2000; 2022–2023; RGB masks (green benign, red malignant, black background) | **First choice.** Different country and device from BUSI and BUS-BRA. Its 419 normal images give an external specificity endpoint. Only 38 patients, so patient-clustered CIs will be wide. Check the licence and patient IDs. Already used as an external test set after BUSI training in recent preprints (e.g. HyFormer-Net, arXiv 2511.01013) |
| **BrEaST**: Pawłowska et al., *Scientific Data* 2024, doi 10.1038/s41597-024-02984-z | 256 images from 256 patients (154 benign, 98 malignant, 4 normal); Poland, 2019–2022; radiologist annotations; biopsy or follow-up confirmed; multi-lesion masks; TCIA; CC BY 4.0 | **Second choice**, or add it as well. One image per patient, curated by the group that documented BUSI's duplicates |
| **UDIAT Dataset B**: Yap et al., *IEEE JBHI* 22(4):1218–1226, 2018, doi 10.1109/JBHI.2017.2731873 | 163 images (53 malignant, 110 benign); Siemens ACUSON Sequoia; Sabadell, Spain | Small. Access has been by request to the authors; verify the current access terms |
| **BUSIS**: Zhang et al., *Healthcare* 10(4):729, 2022, doi 10.3390/healthcare10040729 | 562 images; annotations by 4 radiologists; authors state availability at cvprip.cs.usu.edu/busbench | Link **not verified as live**; no lesion-type labels (per BUS-Set) |

**[R] Before use, for any dataset:**
- check the licence and terms;
- record the file-list hash;
- define the binarisation (e.g. BUS-UCLM: lesion = any non-black mask pixel);
- check for overlap with BUSI (no common source is known; run the dHash check anyway);
- identify the patient-ID field.

Downloading requires the user's explicit go-ahead.

### 8.2 Recent and relevant research (verified unless noted)

- **BUSI:** Al-Dhabyani et al., *Data in Brief* 28:104863 (online 2019, issue 2020), doi 10.1016/j.dib.2019.104863. Reports 600 patients and 780 images.
- **BUSI data quality:** Pawłowska, Karwat, Żołek, letter to the editor, *Data in Brief* 48 (2023). Reports duplicated images, mask discrepancies between duplicates, and the same lesion in the benign and malignant folders, with a supplementary list (Mendeley Data `k8t3gnx9h6`). *The full text could not be opened here; read it before quoting counts.*
- **BUS-BRA:** Gómez-Flores, Gregorio-Calas, Coelho de Albuquerque Pereira, *Medical Physics* 51:3110–3123, 2024, doi 10.1002/mp.16812.
- **Transformer vs CNN robustness:**
  - Bai et al., "Are Transformers More Robust Than CNNs?", NeurIPS 2021 (arXiv 2111.05464). Earlier comparisons were confounded by training recipes and scale.
  - Pinto, Torr, Dokania, "An Impartial Take to the CNN vs Transformer Robustness Contest", ECCV 2022 (arXiv 2207.11347). ConvNeXt can match or exceed transformers in robustness.
  - Both directly motivate a decoder- and recipe-matched design.
- **ConvNeXt:** Liu et al., "A ConvNet for the 2020s", CVPR 2022. *Not re-verified in this session.*
- **Statistics:**
  - Nadeau & Bengio, "Inference for the generalization error", *Machine Learning* 52:239–281 (2003);
  - Bouckaert & Frank, "Evaluating the replicability of significance tests for comparing learning algorithms", PAKDD 2004.
  - *Neither was re-verified in this session.*
- **Recent BUS cross-dataset preprints** (search hits, not read in full; treat as leads): HyFormer-Net (arXiv 2511.01013; BUSI → BUS-UCLM); PCA preprocessing for cross-dataset generalization (arXiv 2505.23587).

### 8.3 Comparison methods

| Method | Source (verified) | Role [R] |
|---|---|---|
| **nnU-Net (2D)** | Isensee et al., *Nature Methods* 18:203–211, 2021 | Strongest standard CNN baseline. Reviewers will expect it. Run with its own self-configuration on split v2 as an *external-recipe* reference, outside the recipe-matched factorial |
| **TransUNet** | Chen et al., arXiv 2102.04306 (2021) | Hybrid CNN–ViT U-shaped reference (optional) |
| **Swin-Unet** | Cao et al., arXiv 2105.05537; ECCV 2022 Workshops | Pure-Swin U-shaped decoder; conceptually close to arm B (optional) |

### 8.4 Pretrained medical segmentation models

| Model | Source (verified) | Fit for this study [R] |
|---|---|---|
| **MedSAM** | Ma et al., *Nature Communications* 15:654, 2024 | Promptable (box prompt). Comparable only with an automatic prompt source, since GT-derived boxes leak the answer. Exploratory reference only |
| **SAMUS / AutoSAMUS** | Lin et al., arXiv 2309.06824; code github.com/xianlin7/SAMUS | Ultrasound-adapted SAM. The automatic variant avoids prompts. Its US30K training data may include BUSI or BUS-BRA images; **check for overlap before any use** |
| **USFM** | Jiao et al., *Medical Image Analysis* 96:103202, 2024 (arXiv 2401.00153) | Ultrasound-pretrained encoder, with self-supervised pretraining on more than 2M US images. Would add an "ultrasound vs ImageNet pretraining" factor. Weight availability not verified, and the pretraining corpus must be checked for BUSI or BUS-BRA overlap |

**[R]** Foundation models are a separate study. If included, they are exploratory and must pass a data-overlap check against BUSI and BUS-BRA.

---

## 9. Risks and limitations

- **[H] Low power** (§6.5). Inconclusive outcomes are likely for small effects.
- **[V] No patient IDs in BUSI.** Some residual same-patient leakage cannot be excluded.
- **[V] Matching is imperfect with ResNet-50** (head width, skip widths, stride-2 skip, pretraining strength: about 76 vs about 81 ImageNet top-1). The optional ConvNeXt-T pair removes most of this.
- **[R] One shared recipe** may favour some architectures. That is a stated limitation; per-arm tuning would need its own validation-only protocol.
- **[V-doc] Determinism holds only within one GPU type and software stack.**
- **[V] Label and mask noise in BUSI** (`DUPLICATE_GROUPING_AND_SPLIT_PLAN.md` §2.2, §3).

---

## 10. Decisions for the supervisor

1. Training budget: 100 epochs / patience 15 (recommended) or 50 / 10.
2. Include Tier 4 (ConvNeXt-T pair) and Tier 2+ (full 2 × 2 × 2 pretraining)?
3. Smallest effects of interest: 3 pp Dice, 10 pp FP rate?
4. Design: 3 seeds × 1 split (as requested) or 3 repeated splits (§6.5)?
5. Second external dataset: BUS-UCLM, BrEaST, or both? Who checks the licences and downloads?
6. Who are the two raters for the duplicate review?
7. Keep Swin-MoE out of v3?

---

## 11. Plain-language summary (for discussion)

In v2.1 the Swin models segmented lesions in the Brazilian dataset (BUS-BRA) better than the CNNs. But the two families differed in more than one way, so we cannot yet say *why*:
- **How the mask is drawn.** The Swin models draw the final mask from one very coarse 7 × 7 map, while the CNNs use detailed multi-resolution "skip" connections.
- **How the models started.** Some models started from ImageNet weights and some from scratch.
- **Luck and data leakage.** There was one training run per fold, training was not exactly repeatable, and about 11% of the BUSI test images had a near-copy in the training data.

v3 changes one thing at a time:
1. **Swap the encoders but keep the decoders.** Build a CNN that draws masks the coarse Swin way, and a Swin that draws masks the detailed CNN way. If the coarse-drawing CNN suddenly generalises as well as Swin, the advantage came from the coarse decoder, not from the transformer.
2. **Turn pretraining off.** Train the same models from random weights to see how much ImageNet pretraining contributes.
3. **Remove leakage and luck.**
   - A stricter duplicate check, confirmed by two people looking at the images, keeps copies of the same scan out of both training and testing.
   - Training is made exactly repeatable.
   - Each fold is trained with three different seeds, so we can see how much results move by chance.
4. **Decide the analysis in advance,** and test on a second external dataset.
   - The statistics, the main comparisons and the "smallest difference we care about" are written down and committed before any training.
   - Nothing is tuned on the external data.
   - A second hospital dataset is added, so the conclusion does not rest on BUS-BRA alone.
