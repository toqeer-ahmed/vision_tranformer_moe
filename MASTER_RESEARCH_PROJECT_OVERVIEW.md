# MASTER RESEARCH PROJECT OVERVIEW

**Breast-ultrasound lesion segmentation with Vision Transformers, Mixture-of-Experts and CNN baselines**

| Field | Value |
|---|---|
| Repository | `D:\Study Material\Research\CV\vision_transformer_research` (remote: `github.com/toqeer-ahmed/vision_tranformer_moe`) |
| Audit date | 2026-12-11 |
| Code state audited | local `master` @ `6039ce7` (one commit ahead of `origin/master`; `main` = `origin/main` = `3221fc5`) |
| Audit scope | All phase reports, code, configs, notebooks, raw logs (`outputs/`, `results/results_phase*/`), per-seed CSV/JSON results, git history, chat archive (`EXTRACTED_CHAT_HISTORY.md`) |
| What was changed | Nothing. This file and `RESEARCH_ROADMAP_AND_PENDING_WORK.md` are the only new files. No training, no downloads, no git operations. |

### Evidence labels used throughout

| Label | Meaning |
|---|---|
| **VERIFIED** | Re-checked during this audit against code, raw logs (`test_metrics.json`, TensorBoard event files, `*.log`), raw confusion matrices, or by instantiating the model. |
| **REPORTED** | Stated in a repository report or the chat archive, but the underlying raw artifact is not in the repo or was not re-checkable. Short for "REPORTED BUT NOT INDEPENDENTLY VERIFIED". |
| **HYPOTHESIS** | A proposed explanation or expectation that no experiment has tested. |
| **PLANNED** | Proposed in a plan or roadmap; not implemented or not run. |
| **UNKNOWN** | Evidence is missing or contradictory. |

> **Read Section 9 ("Errors and corrections") before using any number from an older report.** This audit found several problems that the earlier audit chain missed. The most important are: the BUSI splits are not the same across phases (9.2-A), the third output class never appears in the labels and corrupts model selection (9.2-B), the Phase 8 "precision–recall reversal" compared two different metric definitions (9.2-C), and the final closure report has wrong in-domain precision and recall values (9.2-D). There is also a security issue (9.2-L).

---

## Table of contents

1. Project overview
2. Research objectives and questions
3. Chronological experimental timeline
4. Datasets and split protocols
5. Architecture descriptions
6. Experiment-by-experiment results
7. Statistical findings
8. Important implementation decisions
9. Errors and corrections discovered during research
10. Verified scientific conclusions
11. Limitations and confounding variables
12. Current project status
13. Outstanding supervisor requirements
14. Proposed next experiments
15. Important file and folder references
16. Git history and latest relevant commits
- Appendix A: How the numbers in this document were verified

---

## 1. Project overview

The project studies **binary lesion segmentation in breast ultrasound** (lesion vs background). Models are trained on **BUSI** (Cairo, 780 images) and evaluated (a) in-domain on a held-out BUSI test split and (b) **zero-shot** on the external **BUS-BRA** dataset (Brazil, 1,875 images).

The original research interest was whether **Mixture-of-Experts (MoE)** layers inside Vision Transformers help segmentation, especially under dataset shift. The work went through these stages:

1. A generic ViT / SegFormer / MoE framework, first on CIFAR and Oxford-IIIT Pet.
2. SegFormer-B0 with MoE on BUSI, compared with a self-implemented SegMoTE (a frozen SAM encoder with MoTE adapters).
3. SegFormer MoE ablations: spatial experts, warm initialisation, and a wide dense control.
4. Single-seed zero-shot BUSI→BUS-BRA tests for SegFormer (Phase 7) and Swin-Tiny (Phase 8).
5. A controlled Swin-Tiny vs Standard-MLP Swin-MoE comparison: 3 seeds (Phase 9), then 10 seeds after the auxiliary-loss bug was fixed (Phase 9B).
6. Conventional CNN baselines with 10 seeds each: Standard U-Net (Phase 10), Attention U-Net (Phase 11), and ImageNet-pretrained ResNet-50 U-Net (Phase 12).
7. A long chain of audit reports (Nov 12 – Nov 27, 2026) that recomputed and harmonised the statistics.

**Where the evidence stands today (VERIFIED from raw results):**

- MoE does **not** change mean zero-shot accuracy compared with the same Swin-Tiny backbone (FG IoU 57.85 vs 57.50 %, p = 0.82).
- The two ImageNet-pretrained Swin models segment BUS-BRA better than the three CNN U-Nets (FG IoU ≈ 57–58 % vs 45–51 %). The gap comes mostly from **recall**: the CNNs under-segment.
- Several confounds still prevent attributing this gap to "Transformers vs CNNs" (Section 11).

---

## 2. Research objectives and questions

### 2.1 Questions as they evolved

| # | Question | Where addressed | Current answer |
|---|---|---|---|
| Q1 | Can an end-to-end MoE-SegFormer match a SAM-based model (SegMoTE) on BUSI with far fewer parameters? | Aug 2026 report | **UNKNOWN / unreliable.** Single run, self-implemented SegMoTE, and the report contradicts itself (Sec. 9.1). |
| Q2 | Do spatially-aware experts and warm initialisation fix MoE degradation in SegFormer? | Ablations B/D/E/F (Sep 2026) | **REPORTED, single seed.** Warm init improved over random init (FG IoU 58.2 vs 50.7 %), but the wide dense control scored higher still (61.4 %). |
| Q3 | Does MoE change behaviour under shift (BUSI→BUS-BRA)? | Phase 7 (SegFormer), Phase 8 (Swin) | **Not established.** Single seed each. The Phase 8 "reversal" compared two different precision/recall definitions (9.2-C). |
| Q4 | Does Standard-MLP Swin-MoE improve zero-shot segmentation over Vanilla Swin-Tiny? | Phase 9 (3 seeds) → Phase 9B (10 seeds) | **No.** ΔFG IoU = +0.35 pp, 95 % CI [−3.09, +3.79], p = 0.82 (VERIFIED). |
| Q5 | Is MoE more reliable across seeds (lower variance)? | Phase 9B | **Suggestive only.** SD 2.15 vs 4.74 pp. Not significant after multiplicity correction, and confounded by 2.77× parameters. |
| Q6 | How do conventional CNNs compare with the Swin models under shift? | Phases 10–12 | All three CNNs have lower zero-shot FG IoU and much lower recall (VERIFIED). The cause is **not isolated** (Sec. 11). |
| Q7 | Does ImageNet pretraining help a CNN under shift? | Phase 12 | **Not answerable from current data.** ResNet-50 U-Net ≈ scratch U-Net (50.36 vs 50.79 %), but its training was cut short by a model-selection artifact (9.2-B), and encoder depth and pretraining change together. |

### 2.2 Central research problem (as it stands now)

Which architectural ingredients make a breast-ultrasound lesion segmenter trained on one hospital's data (BUSI) generalise to another (BUS-BRA)? Specifically, does **conditional routing (MoE)** add anything beyond **backbone choice, pretraining and capacity**?

---

## 3. Chronological experimental timeline

Dates come from git commits, log timestamps and the chat archive. Phases 1–7 **predate the git history**: the first commit `ba5cb8b` (2026-09-22) is already Phase 8. Their provenance is therefore limited to local `outputs/` logs and the chat archive.

### 3.1 Timeline at a glance

| Phase | Dates (2026) | What was done | Seeds | Evidence status |
|---|---|---|---|---|
| 1 | ~Jul | ViT-B/16 classification (CIFAR-10/100) framework | 1 | REPORTED (no logs reviewed) |
| 2–3 | ~Jul–Aug | SegFormer-B0 and MoE-SegFormer (Oxford Pet, then BUSI). Streamlit app | 1 | REPORTED |
| "Phase 1–4" in chat | Aug | MoE-SegFormer (8.07 M) vs self-implemented SegMoTE (SAM ViT-B frozen + MoTE + PPT, 94.2 M) on BUSI | 1 | REPORTED, internally inconsistent |
| Unified comparison | Sep 11 | Vanilla SegFormer-B0 vs shared-expert MoE-SegFormer, BUSI | 1 | VERIFIED raw: FG IoU 60.58 vs 36.51 % |
| Ablation 2 | Sep 12 | Exp B (MLP, no conv) vs Exp D (spatial MoE, random init) | 1 | Exp D VERIFIED (FG IoU 50.66 %); Exp B log not present |
| Ablation 3 | Sep 13 | Exp E (warm-init spatial MoE) | 1 | VERIFIED raw: FG IoU 58.16 % |
| Ablation 4 | Sep 19 | Exp F (wide dense SegFormer control, warm-tiled) | 1 | VERIFIED raw: FG IoU 61.39 % |
| 6 | Sep 19 | SegFormer vanilla / warm-MoE / wide **trained and tested on BUS-BRA** | 1 | VERIFIED raw: FG IoU 82.97 / 83.11 / 83.03 %. **Not zero-shot.** |
| 7 | Sep 20 | **Zero-shot** BUSI→BUS-BRA for the three SegFormer variants (352 px) | 1 | VERIFIED log: FG IoU 58.19 / 56.54 / 58.45 %. Checkpoint provenance REPORTED |
| 8 | Sep 22–24 | Swin-Tiny vanilla, spatial Swin-MoE, "warm" Swin-MoE on Kaggle; zero-shot | 1 | REPORTED (Kaggle output pasted in chat). Local runs are smoke tests |
| Routing plan | Sep 26 | `PHASE9_ROUTING_ANALYSIS_PLAN.md`; research-story docs | — | Plan only |
| 9 | Oct 3–4 | Standard-MLP Swin-MoE (no dwconv) vs vanilla, seeds 42/123/2026 | 3 | REPORTED (Kaggle transcript). Aux loss **not** backpropagated |
| 9 audit | Nov 12 | `research_audit/phase9_final_audit/`: aux-loss bug found; "confirmed" downgraded | — | VERIFIED (code) |
| 9B | Nov 14 fix; Nov 23–24 run | Aux loss repaired; 10 seeds, vanilla vs Standard-MLP MoE | 10 | **VERIFIED** (raw logs, checkpoints, confusion matrices) |
| 10 | Nov 24 run; Nov 25 audit | Canonical U-Net (scratch, 31.04 M) | 10 | **VERIFIED** |
| 11 | Nov 25 run; Nov 26 audit | Attention U-Net (scratch, 31.39 M) | 10 | **VERIFIED** |
| 12 | Nov 26 run + audit | ResNet-50 U-Net (ImageNet-1K V1, 32.52 M) | 10 | **VERIFIED** |
| Closure | Nov 26–27 | Cross-phase integrity audit, multiplicity families, supervisor checklist, roadmap | — | Partly wrong (Sec. 9.2) |

### 3.2 Phase-by-phase detail

#### Phases 1–3 (framework) — REPORTED
1. **Objective:** build a reusable ViT → SegFormer → MoE framework.
2. **Why:** learning scaffold and code base.
3. **Data:** CIFAR-10/100 and Oxford-IIIT Pet, later a generic `images/` + `masks/` medical loader.
4. **Models:** `models/vit_classifier.py`, `models/segformer.py` (SegFormer `nvidia/mit-b0`), `models/moe/*` (noisy top-k gating, router with load-balance loss).
5. **Implementation:** MoE injected by replacing SegFormer Mix-FFN blocks.
6. **Training / evaluation:** not reviewed in detail. No multi-seed protocol.
7. **Conclusions supported:** none scientific; engineering only.
8. **Next:** move to BUSI.

#### "Phase 1–4" in chat: MoE-SegFormer vs SegMoTE on BUSI (Aug 2026) — REPORTED, unreliable
1. **Objective:** compare an end-to-end MoE-SegFormer (`mit-b0`, shared-expert MoE in stages 2–3, 8.07 M) with SegMoTE (frozen `facebook/sam-vit-base` + MoTE + progressive prompt tokens, 94.20 M total / 4.53 M trainable).
2. **Why:** SegMoTE was the paper assigned by the supervisor.
3. **Data:** BUSI only.
4. **Training:** batch size 2, early stopping, Focal-Tversky-based loss (`configs/moe_segmentation.yaml`: 352 px, 2 classes, 40 epochs).
5. **Results (`BREAST_CANCER_RESEARCH_REPORT.md`):** the report gives **two incompatible result sets**. The summary says 65.12 vs 65.99 % mIoU; the comparison table says 79.10 vs 64.10 % mIoU (Sec. 9.1-a).
6. **Problems:** single run. SegMoTE is a re-implementation (`models/segmote.py`, `models/ppt.py`), not the official code. No BUS-BRA evaluation. "Clinical feasibility" language is unsupported.
7. **Conclusions supported:** none quantitative.
8. **Next:** SegFormer MoE ablations.

#### Unified comparison and SegFormer ablations (Sep 11–19) — single seed, BUSI in-domain
| Run | Model | BUSI test FG IoU | Source |
|---|---|---|---|
| Unified (Sep 11) | Vanilla SegFormer-B0 | 60.58 % | `outputs/unified_comparison_results (1)/vanilla_segmentation/logs/test_metrics.json` (VERIFIED) |
| Unified (Sep 11) | Shared-expert MoE-SegFormer | 36.51 % | `.../moe_segmentation/logs/test_metrics.json` (VERIFIED) |
| Exp D (Sep 12) | Spatially-aware MoE, random init | 50.66 % | `outputs/ablation_phase2_results/moe_segmentation/logs/test_metrics.json` (VERIFIED) |
| Exp E (Sep 13) | Spatially-aware MoE, warm init | 58.16 % | `outputs/ablation_phase3_results/...` (VERIFIED) |
| Exp F (Sep 19) | Wide dense SegFormer (warm-tiled) | 61.39 % | `outputs/ablation_phase4_results/...` (VERIFIED) |

- **Why:** the unified run showed naive MoE badly hurting SegFormer. The ablations asked whether the missing 3×3 depthwise convolution (spatial experts, D) and lost pretrained weights (warm init, E) explain this, and whether simple extra width does as well (F).
- **Problems:**
  - One seed each.
  - Each run used a separate session, so the BUSI split may differ between runs (see 9.2-A for why).
  - Each ablation writes into a folder named `moe_segmentation`, so only the last experiment's metrics survive in each folder. Exp B has no local log.
- **Supported (weakly):** warm init > random init for spatial MoE in SegFormer; a width-matched dense model was at least as good as the MoE (single seed).
- **Next:** test under domain shift.

#### Phase 6: SegFormer trained on BUS-BRA (Sep 19) — **NOT zero-shot**
- **What:** vanilla, warm-init MoE and wide control were trained **and** tested on a random 80/10/10 split of BUS-BRA (`outputs/busbra_generalization_results/`).
- **Results (VERIFIED raw):** FG IoU 82.97 % (vanilla), 83.11 % (MoE), 83.03 % (wide). Effectively identical.
- **Problem:** the log says "Strict Patient-Level Independence Expected", but the split is image-level. BUS-BRA has ~1.76 images per patient, so the same patient can appear in train and test.
- **Must never be described as zero-shot or external evaluation.**

#### Phase 7: SegFormer zero-shot BUSI→BUS-BRA (Sep 20)
- **Protocol:** `scripts/evaluate_zero_shot.py`, all 1,875 BUS-BRA images, 352×352, pixels pooled across the dataset, argmax over 2 classes.
- **Checkpoints:** described in chat as BUSI-trained (`busi_checkpoints.zip`). The evaluation log does not record checkpoint paths (**REPORTED**). The scores (~58 %) are far below the BUS-BRA-trained Phase 6 scores (~83 %), which is consistent with BUSI-trained weights.
- **Results (VERIFIED, `outputs/zero_shot_results/zero_shot_metrics.json` and log):**

| Model | FG IoU | FG Dice | FG Precision | FG Recall | Routing entropy |
|---|---|---|---|---|---|
| Vanilla SegFormer | 58.19 % | 73.57 % | 81.88 % | 66.79 % | — |
| Warm-init spatial MoE | 56.54 % | 72.23 % | 65.04 % | 81.22 % | 0.711, experts used 21–27 % each |
| Wide dense control | 58.45 % | 73.77 % | 81.36 % | 67.48 % | — |

- **Supported:** in this single run the SegFormer MoE traded precision for recall, and its IoU was slightly lower. The wide dense control behaved like vanilla, so the shift is specific to that MoE run, not to extra capacity. **Single seed: not a finding until replicated.**

#### Phase 8: Swin-Tiny on Kaggle (Sep 22–24) — REPORTED, methodologically flawed
- **Models:** Vanilla Swin-Tiny (`microsoft/swin-tiny-patch4-window7-224`, 29.29 M); spatial Swin-MoE (`SpatiallyAwareExpert` with 3×3 dwconv, 81.86 M); "warm-init" spatial Swin-MoE.
- **Training:** 224 px, 3-class head, batch size 16, 50 epochs (`configs/swin_segmentation.yaml`).
- **Reported results** (chat line ~38137; the generated `outputs/PHASE8_SWIN_RESULTS.md` is not in the repo):

| Model | BUS-BRA mIoU | mDice | "Precision" | "Recall" |
|---|---|---|---|---|
| Vanilla Swin | 0.7072 | 0.8083 | 0.7849 | 0.8378 |
| Spatial Swin-MoE | 0.6808 | 0.7813 | 0.8530 | 0.7375 |
| Warm Swin-MoE | 0.6399 | 0.7393 | 0.8745 | 0.6832 |

- **Problems (VERIFIED from code):**
  - "Precision" and "Recall" here are `mean_precision` / `mean_recall`, i.e. the average of background and foreground (`Phase8_Swin_MoE_Kaggle.ipynb`, report cell). The SegFormer figures they were compared with are foreground-only. The "reversal puzzle" therefore compares different quantities (9.2-C).
  - Zero-shot evaluation ran at 352 px (`evaluate_zero_shot.py`) on models trained at 224 px.
  - "Warm init" of dwconv experts was impossible, because Swin's FFN has no dwconv to copy (`PHASE9_ROUTING_ANALYSIS_PLAN.md`).
  - "MoE" vs "Warm MoE" were identified by directory sort order.
  - Single seed.
  - Local `outputs/swin_*` folders are smoke tests (FG IoU ≈ 0.99 on 10 synthetic 256 px images). Local `swin_generalization_results` logs show a different, failed evaluation (FG IoU 12.8 %).
- **Supported:** nothing quantitative. The phase did motivate Phase 9 (remove dwconv from Swin experts).

#### Phase 9: Standard-MLP Swin-MoE, 3 seeds (Oct 3–4) — superseded
- **Objective:** remove the dwconv so experts match Swin's native FFN exactly; warm-init all 4 experts from the pretrained FFN.
- **Results (REPORTED, `PHASE9_FINAL_REPORT.md`):** FG IoU 56.08 ± 5.42 (vanilla) vs 58.11 ± 4.86 % (MoE). The report declared "HYPOTHESIS CONFIRMED".
- **Problems:**
  - The auxiliary load-balancing loss was computed but never added to the training loss (VERIFIED in the Nov 12 audit; fixed in `e6a7287`).
  - n = 3 gives no usable statistics.
  - The reported "precision +4.62 pp" became −0.52 pp with 10 seeds.
- **Superseded by Phase 9B. Do not cite.**

#### Phase 9B: 10-seed Vanilla Swin-Tiny vs Standard-MLP Swin-MoE (Nov 23–24) — **VERIFIED**
1. **Objective:** a properly powered test of Q4/Q5 with the auxiliary loss connected.
2. **Data:** BUSI 780 images, 80/10/10 split = 624 / 78 / 78 per seed (split generated from the seed). Zero-shot on all 1,875 BUS-BRA images.
3. **Models:** Vanilla Swin-Tiny (29,290,365 params) vs Standard-MLP Swin-MoE: 12 blocks × 4 experts, top-2, noisy gating, balance coefficient 0.01, warm init (81,148,989 params). Counts VERIFIED by instantiation and in training logs.
4. **Implementation details (VERIFIED):**
   - Aux loss ≈ 0.24 per batch (12 layers × ~0.02) appears in the logs and is backpropagated (`train_swin_standard_moe.py`).
   - Warm init is logged for all 12 blocks.
   - Experts run **densely** over the whole batch whenever any token is routed to them (`standard_swin_moe_layer.py:57-70`). There is no real compute saving.
   - `capacity_factor` is stored but never enforced.
5. **Training (identical for both models):** AdamW (lr 1e-4, wd 0.05), cosine schedule (T_max 50, η_min 1e-6), batch size 16, AMP, up to 50 epochs, early-stopping patience 10 on **3-class** validation mIoU. Loss = CE + Focal-Tversky (α 0.3, β 0.7, γ 1.33) + 0.5 × Sobel boundary loss. Augmentations: flips, rot90, affine, elastic, grid distortion, colour jitter. ImageNet normalisation. 224 px.
6. **Evaluation:** BUS-BRA 224×224 (masks resized with nearest-neighbour), prediction = argmax over 3 classes, then `> 0` gives foreground. Metrics are pooled over all pixels of all images.
7. **Results:** Section 6.2 (all VERIFIED to machine precision).
8. **Statistics:** Section 7.1.
9. **Problems:** phantom 3rd class (9.2-B); capacity confound (2.77×); the variance tests used assume independent samples, which is wrong here (9.2-F); "active parameters 46.64 M" should be 46.60 M and is theoretical only (9.2-G).
10. **Supported conclusion:** no detectable mean difference. The MoE's lower seed-to-seed SD is suggestive only.
11. **Next:** CNN baselines (Phase 10) and a parameter-matched dense Swin control (proposed, never run).

#### Phase 10: Standard U-Net, 10 seeds (Nov 24) — **VERIFIED**
- **Model:** canonical 4-level U-Net, 64 base channels, transposed-conv decoder, 3-class head, **trained from scratch**. 31,037,763 params (VERIFIED by instantiation).
- **Training:** same recipe and seeds as Phase 9B, run in a different Kaggle session (`training/train_unet.py`, `configs/phase10_unet/`).
- **Results:** zero-shot FG IoU 50.79 ± 3.68 %, precision 80.19 %, recall 58.57 %, predicted/GT foreground pixel ratio 0.74.
- **Interpretation:** the scratch CNN under-segments BUS-BRA lesions (high precision, low recall). This is not a "precision win"; it reflects missed lesion area.
- **Problem:** the BUSI split for each seed differs from Phase 9B (9.2-A).

#### Phase 11: Attention U-Net, 10 seeds (Nov 25) — **VERIFIED (implemented, tested, trained, evaluated)**
- **Model:** Oktay-style additive attention gates on all 4 skip connections. 31,389,295 params (VERIFIED). Gates add 351,532 params (REPORTED).
- **Hypothesis (pre-registered in `PHASE11_ATTENTION_UNET_EXPERIMENT_PLAN.md`):** gates would raise recall from 58.6 % to ≥ 70 %. **Not supported:** recall fell to 51.33 ± 11.32 % (n.s. vs U-Net).
- **Results:** zero-shot FG IoU 45.35 ± 8.64 % (lowest of the five models). In-domain FG IoU 56.10 ± 2.53 % (≈ U-Net).
- **Extra analysis:** attention-gate activation histograms (`research_audit/phase11_attention_unet_final/ATTENTION_GATE_ACTIVATION_PROFILES.csv`, `scratch/investigate_attention_gates.py`) — REPORTED.
- **Problems:** split differs from other phases (9.2-A). The supervisor report attributes the Swin advantage to "global self-attention", but Swin uses local windowed attention, and the gap is confounded (9.2-H).

#### Phase 12: ImageNet-pretrained ResNet-50 U-Net, 10 seeds (Nov 26) — **VERIFIED, but confounded**
- **Model:** torchvision ResNet-50 (IMAGENET1K_V1) encoder with a U-Net decoder (bilinear upsampling), no freezing. 32,521,011 params (VERIFIED).
- **Results:**
  - Zero-shot FG IoU 50.36 ± 6.98 %, recall 62.84 %, precision 72.62 %.
  - In-domain FG IoU 59.26 ± 4.35 % (highest among CNNs; n.s. vs U-Net, p = 0.19).
- **Problem (new, VERIFIED from TensorBoard logs):** the phantom-class artifact repeatedly drove validation mIoU down by ~0.33. Early stopping then fired after 17–38 epochs. Example: seed 1001 had best epoch 7, stopped at 17, and has the worst BUS-BRA IoU (36.2 %). Across seeds, training length correlates with BUS-BRA FG IoU (Spearman ρ ≈ 0.64, n = 10, exploratory). The conclusion "ImageNet pretraining does not help the CNN zero-shot" is **not supported** in its current form (9.2-B).

#### Closure audits (Nov 26–27)
- The canonical tables are in `research_audit/final_cross_phase_integrity_audit/`.
- Zero-shot tables are correct.
- The in-domain table, "identical partitions", "planned" multiplicity families, and the "SAM 3 does not exist" statement are wrong or unsupported (Sec. 9.2).

---

## 4. Dataset descriptions and split protocols

### 4.1 Datasets

| Property | BUSI | BUS-BRA |
|---|---|---|
| Origin | Baheya Hospital, Cairo, Egypt (Al-Dhabyani et al., 2020) | Brazil (Gómez-Flores et al., 2024) |
| Images used | 780 (437 benign / 210 malignant / 133 normal; normals have empty masks) | 1,875 (VERIFIED: 94,080,000 px = 1,875 × 224²) |
| Patients | not provided → image-level split only | repo says 1,063; the published description, from memory, may say **1,064** — **UNKNOWN, check against the paper** |
| Labels used | **binary** (mask > 127 → 1) | binary |
| Role | train / val / in-domain test | zero-shot test (Phases 7–12); **training data in Phase 6 only** |
| Ground-truth FG pixels at 224 px | per split | 8,146,649 (identical for all 50 evaluations — VERIFIED) |

> **The BUSI image counts per class** (437/210/133 = 780) follow the public release. `CROSS_DATASET_EVALUATION_AUDIT.md` says 487 benign, which does not add up to 780, so it is a typo. The 780 total matches the split sizes (624/78/78, VERIFIED from test pixel counts). The loader does not log class counts.

### 4.2 Split protocol (all 10-seed phases, `datasets/medical_dataset.py:get_medical_dataloaders`)

- `random_split(full_dataset, [624, 78, 78], generator=torch.Generator().manual_seed(seed))`. The split seed equals the training seed.
- The order of `full_dataset` comes from `glob` over a folder of symlinks built by the notebook's `os.walk` over `/kaggle/input`. This order is **not guaranteed to be the same across Kaggle sessions**.
- **VERIFIED consequence:** for the same seed, the number of ground-truth foreground pixels in the BUSI test split is identical for Swin and Swin-MoE (same session), but **different** for U-Net, Attention U-Net and ResNet-50 U-Net. Example, seed 42: 321,878 / 321,878 / 273,440 / 372,449 / 275,236. The models were trained and tested on **different BUSI subsets**.
- This is **repeated random sub-sampling** (Monte-Carlo cross-validation), not k-fold. It is not patient-grouped and not stratified by benign / malignant / normal.
- Each split has 78 validation and 78 test images. Validation is used for both early stopping and checkpoint selection.

### 4.3 Mask pairing caveats (VERIFIED from code)

- An image is paired with the **first** mask file whose name starts with the image name (`glob(f"{base_name}*")`). BUSI images with several lesion masks (`_mask_1`, `_mask_2`) keep only one of them. **Ground truth is incomplete for those images**, and which mask is kept depends on file-system order.
- BUS-BRA pairing falls back from `bus_XXXX` to `mask_XXXX` names.

### 4.4 What counts as zero-shot in this repo

| Experiment | Did BUS-BRA influence training, selection, thresholds or hyperparameters? | Correct label |
|---|---|---|
| Phase 6 SegFormer | **Yes:** trained on BUS-BRA | In-domain BUS-BRA (image-level split, possible patient leakage) |
| Phase 7 SegFormer | No, assuming BUSI-trained checkpoints (REPORTED) | Zero-shot (single seed) |
| Phase 8 Swin | No (REPORTED) | Zero-shot (single seed, flawed metrics) |
| Phase 9 / 9B / 10 / 11 / 12 | No: training scripts load only `data/medical_dataset` (BUSI); selection on BUSI validation; fixed argmax; no tuning (VERIFIED in code) | **Zero-shot external evaluation** |

**Caveat:** the BUS-BRA results have been viewed many times while deciding the next phase (e.g., choosing Phase 11/12 after seeing Phase 10's BUS-BRA recall). BUS-BRA therefore now works partly as a development set at the research-design level. A fresh external test set would be needed for an untouched estimate (Sec. 11).

---

## 5. Architecture descriptions

### 5.1 Parameter table (10-seed models, 3-class heads)

| Model | Params (total = trainable) | Verified how | Pretraining | Notes |
|---|---|---|---|---|
| Vanilla Swin-Tiny + conv head | **29,290,365** | instantiated + training log | ImageNet-1K (HF `microsoft/swin-tiny-patch4-window7-224`) | Head: Conv3×3 768→256, BN, ReLU, Dropout 0.1, Conv1×1 → 3, bilinear upsampling. Uses only the last (1/32) stage — no multi-scale decoder |
| Standard-MLP Swin-MoE | **81,148,989** | instantiated + training log | ImageNet-1K + warm-init experts | 12 MoE layers × 4 experts (Linear-GELU-Linear, 4× expansion), top-2, noisy gating (W_g + W_noise, no bias: 35,328 params) |
| ↳ "active" params per token | 46,600,125 (theoretical) | arithmetic: 29,290,365 + 17,274,432 + 35,328 | — | Reports say 46.64 M. The code computes all selected experts densely over the whole batch, so no FLOP saving is realised |
| Spatial Swin-MoE (Phase 8) | 81,855,549 | REPORTED (`count_params_phase9.py`), Δ = 706,560 dwconv params checks out arithmetically | — | |
| Standard U-Net | **31,037,763** | instantiated | none | 4 down / 4 up, 64 base channels, transposed convs |
| Attention U-Net | **31,389,295** | instantiated | none | +351,532 attention-gate params |
| ResNet-50 U-Net | **32,521,011** | instantiated (pretrained = False for counting) | ImageNet-1K V1 | Encoder ≈ 23.5 M + decoder |
| SegFormer-B0 MoE (Aug) | 8.07 M | REPORTED | ImageNet | |
| SegMoTE (self-impl.) | 94.20 M (4.53 M trainable) | REPORTED | SAM ViT-B | |

### 5.2 MoE components (`models/moe/`)
- `gating.py`: linear gate plus softplus-scaled Gaussian noise (training only).
- `router.py`: softmax → top-k → renormalise. Load-balance loss = coef × E × Σ f_i P_i.
- `standard_swin_moe_layer.py`: Phase 9/9B layer.
- `experts.py`: `SimpleMLPBlock`, `SpatiallyAwareExpert` (Linear-dwconv3×3-GELU-Linear).
- `dense_moe_layer.py`, `moe_layer.py` (shared expert), `mote_layer.py` (SegMoTE).
- MoE injection into Swin: `models/swin.py:replace_swin_ffn_with_standard_moe`. Replaces `block.intermediate` with the MoE wrapper and `block.output` with Identity. The HF residual is kept.

### 5.3 Routing strategies investigated

| Strategy | Where | Status |
|---|---|---|
| Token-level top-2 noisy gating, 4 experts (all phases) | SegFormer, Swin | Implemented; only Swin 9B has multi-seed evidence |
| Shared expert + routed experts | MoE-SegFormer (Aug) | Single seed |
| Spatial (dwconv) experts | SegFormer Exp D/E, Swin Phase 8 | Single seed |
| Warm-start experts | SegFormer Exp E, Swin 9 / 9B | 9B verified (warm init logged) |
| Image-level, region-level or expert-choice routing | — | **Never implemented** |
| Routing analysis (per-image utilisation, spatial routing maps) | `PHASE9_ROUTING_ANALYSIS_PLAN.md` | **PLANNED, not done** (only Phase 7 global entropy and utilisation exist) |

---

## 6. Experiment-by-experiment results

### 6.1 Early single-seed results (BUSI in-domain unless stated)
See Section 3.2. None of these are statistically interpretable.

### 6.2 Zero-shot BUSI → BUS-BRA, 10 seeds (VERIFIED; matches canonical CSVs to 1e-16)

Seeds: 42, 123, 314, 777, 999, 1001, 2026, 2027, 2718, 9001. Values are mean ± sample SD (ddof = 1), %, pixels pooled over the 1,875 images at 224 px.

| Model | FG IoU | FG Dice | FG Precision | FG Recall | 2-class mIoU | 2-class mDice | Pixel acc. | Pred/GT FG pixels |
|---|---|---|---|---|---|---|---|---|
| Vanilla Swin-Tiny | 57.50 ± 4.74 | 72.91 ± 3.98 | 70.44 ± 6.61 | 76.51 ± 6.79 | 76.10 ± 2.82 | 85.09 ± 2.23 | 95.06 ± 0.98 | 1.101 ± 0.181 |
| Std-MLP Swin-MoE | 57.85 ± 2.15 | 73.28 ± 1.73 | 69.92 ± 4.33 | 77.35 ± 3.73 | 76.30 ± 1.31 | 85.29 ± 0.99 | 95.11 ± 0.50 | 1.112 ± 0.114 |
| Standard U-Net | 50.79 ± 3.68 | 67.29 ± 3.33 | 80.19 ± 4.73 | 58.57 ± 6.49 | 72.82 ± 1.93 | 82.32 ± 1.72 | 95.11 ± 0.28 | 0.736 ± 0.121 |
| Attention U-Net | 45.35 ± 8.64 | 61.93 ± 8.84 | 81.38 ± 4.38 | 51.33 ± 11.32 | 69.91 ± 4.60 | 79.54 ± 4.57 | 94.71 ± 0.61 | 0.638 ± 0.162 |
| ResNet-50 U-Net | 50.36 ± 6.98 | 66.71 ± 6.48 | 72.62 ± 7.13 | 62.84 ± 10.34 | 72.35 ± 3.84 | 81.90 ± 3.42 | 94.65 ± 0.82 | 0.875 ± 0.173 |

Worst seed (FG IoU): Swin 47.33, MoE 54.18, U-Net 42.12, Att-U-Net 28.42, ResNet-50 U-Net 36.22.

Sources:
- `results/phase9_auxloss_corrected/{CORRECTED_PER_SEED_RESULTS.csv, reproducibility_metrics.json}`
- `results/phase10_unet/UNET_PER_SEED_RESULTS.csv`
- `results/phase11_attention_unet/ATTENTION_UNET_PER_SEED_RESULTS.csv`
- `results/phase12_resnet50_unet/RESNET50_UNET_PER_SEED_RESULTS.csv`

### 6.3 In-domain BUSI test, 10 seeds (VERIFIED from 50 raw `test_metrics.json`)

78 test images per seed. **Different images per phase for the same seed** (9.2-A).

| Model | FG IoU | FG Dice | FG Precision | FG Recall | Binary mIoU | 3-class "mIoU" as logged (inflated) |
|---|---|---|---|---|---|---|
| Vanilla Swin-Tiny | 60.24 ± 6.11 | 75.02 ± 4.72 | 75.89 ± 3.24 | 74.48 ± 7.58 | 78.13 ± 3.31 | 85.42 ± 2.21 |
| Std-MLP Swin-MoE | 60.58 ± 5.28 | 75.33 ± 4.10 | 74.92 ± 4.20 | 76.10 ± 6.93 | 78.29 ± 2.80 | 85.53 ± 1.87 |
| Standard U-Net | 56.06 ± 3.88 | 71.77 ± 3.22 | 76.03 ± 4.67 | 68.41 ± 6.12 | 75.78 ± 2.17 | 83.85 ± 1.45 |
| Attention U-Net | 56.10 ± 2.53 | 71.85 ± 2.08 | 77.55 ± 6.20 | 67.56 ± 5.19 | 76.02 ± 1.30 | 84.02 ± 0.87 |
| ResNet-50 U-Net | 59.26 ± 4.35 | 74.34 ± 3.40 | 73.03 ± 4.90 | 76.06 ± 5.19 | 77.65 ± 2.24 | 85.10 ± 1.49 |

- These values match `research_audit/final_cross_phase_integrity_audit/FINAL_VERIFIED_INDOMAIN_RESULTS.csv`.
- They **do not** match Table 2 of `FINAL_STATISTICAL_CLOSURE_REPORT.md` or `FINAL_MANUSCRIPT_NUMBERS.md` for Dice, precision and recall (9.2-D).
- Zero-shot minus in-domain FG IoU (descriptive only; different image sets): Swin −2.74, MoE −2.73, U-Net −5.27, Att-U-Net −10.75, ResNet-50 U-Net −8.91 pp.

### 6.4 Training-length facts (VERIFIED from TensorBoard event files)

| Model | Epochs run (min–max) | Best epoch (min–max) | Epochs where val mIoU was in the "phantom class predicted" regime |
|---|---|---|---|
| Swin | 23–48 | 13–38 | mostly epochs 1–6 |
| Swin-MoE | 22–48 | 12–38 | mostly epochs 1–6 |
| U-Net | 33–50 | 23–50 | up to epoch ~20 |
| Att-U-Net | 32–50 | 22–48 | up to epoch ~18 |
| ResNet-50 U-Net | **17–38** | **7–28** | **frequent throughout** (e.g. seed 1001: 13 of 17 epochs; seed 777: 13 of 20) |

---

## 7. Statistical findings

All tests: n = 10 seeds, two-sided, α = 0.05. Recomputed in this audit with scipy 1.15.3.

### 7.1 Phase 9B — Swin-MoE vs Vanilla Swin (paired by seed; pairing valid: same split, VERIFIED)

| Metric | Δ (MoE − Swin), pp | 95 % CI | paired t (p) | Wilcoxon p | d_z | Seeds won by MoE |
|---|---|---|---|---|---|---|
| FG IoU | +0.35 | [−3.09, +3.79] | 0.232 (0.822) | 0.846 | 0.07 | 6 / 10 |
| FG Dice | +0.37 | [−2.48, +3.22] | (0.775) | 0.846 | 0.09 | 6 / 10 |
| FG Recall | +0.83 | [−3.57, +5.24] | (0.679) | 0.846 | 0.14 | 5 / 10 |
| FG Precision | −0.52 | [−5.32, +4.27] | (0.811) | 0.770 | −0.08 | 4 / 10 |

**Variance:**
- F = 4.87. Two-sided p = 0.027 uncorrected, which the reports cite.
- Brown–Forsythe p = 0.355.
- Shapiro–Wilk rejects normality for Swin (p = 0.007), driven by seeds 123 and 2026.
- Because the samples are **paired**, the correct test is Pitman–Morgan: r = 0.67, p = 0.035 uncorrected.
- None survive correction for the 7-metric family.
- **Conclusion:** no evidence of a mean difference. Evidence of lower variance is weak and confounded by capacity.

### 7.2 Cross-architecture comparisons on zero-shot FG IoU

Two analyses are shown. The paired-by-seed analysis is what the repo reports; it is not well justified across phases because the training splits differ (9.2-A). The Welch unpaired analysis is the more defensible one. Holm correction is applied over **all 10 model pairs**.

| Comparison | Δ FG IoU (pp) | Paired p (Holm-10) | Welch p (Holm-10) | Verdict |
|---|---|---|---|---|
| Swin − U-Net | +6.71 | 0.0071 (0.050) | 0.0025 (0.018) | Significant (Welch); borderline (paired) |
| Swin − Att-U-Net | +12.15 | 0.0007 (0.006) | 0.0016 (0.013) | Significant |
| Swin − ResNet-50 U-Net | +7.14 | 0.040 (0.198) | 0.017 (0.083) | **Not significant after correction** |
| MoE − U-Net | +7.06 | 0.0001 (0.001) | 0.0001 (0.001) | Significant |
| MoE − Att-U-Net | +12.50 | 0.0009 (0.007) | 0.0012 (0.011) | Significant |
| MoE − ResNet-50 U-Net | +7.49 | 0.019 (0.116) | 0.008 (0.048) | Borderline |
| U-Net − Att-U-Net | +5.44 | 0.12 (0.49) | 0.09 (0.37) | n.s. |
| U-Net − ResNet-50 U-Net | +0.43 | 0.87 (1.0) | 0.87 (1.0) | n.s. |
| Att-U-Net − ResNet-50 U-Net | −5.01 | 0.27 (0.80) | 0.17 (0.52) | n.s. |
| MoE − Swin | +0.35 | 0.82 (1.0) | 0.83 (1.0) | n.s. |

- **FG recall:** both Swin models beat all three CNNs (Welch Holm-10 p ≤ 0.016), with differences of +13.7 to +26.0 pp.
- **FG precision:** the scratch U-Nets beat both Swin models (≈ +10 pp; Welch Holm-10 p ≤ 0.011). ResNet-50 U-Net ≈ Swin.
- The repo's "planned family" (m = 6, `MULTIPLICITY_FAMILY_DEFINITIONS.md`) gives Swin vs U-Net p_adj = 0.035 and Swin vs ResNet-50 U-Net p_adj = 0.158. Whichever family is used, the qualitative picture holds: **Swin beats the scratch CNNs; Swin vs the pretrained ResNet-50 U-Net is not significant.**
- The repo describes the m = 6 family as "defined before inspecting Phase 12 results". That cannot be verified: it was first committed in `0d47103`, after the Phase 12 results (`faecbac`). Treat it as post-hoc (9.2-E).

### 7.3 In-domain comparisons
- No pairwise in-domain FG IoU difference survives Holm-10 correction.
- Smallest raw p: MoE − Att-U-Net = 0.063.
- In-domain cross-phase "paired" tests compare **different test images** and should not be presented as paired (9.2-A).
- ResNet-50 vs U-Net: p = 0.19. The report correctly calls this n.s.

---

## 8. Important implementation decisions

| Decision | Where | Consequence |
|---|---|---|
| 3-class output head (BG / benign / malignant intended) with binarised masks | all Swin and CNN configs (`num_classes: 3`); SegFormer used 2 | **Phantom class 2** (9.2-B) |
| Same optimiser, loss, augmentation, epochs and patience for all 10-seed models | configs `phase9_auxloss_corrected`, `phase10_unet`, `phase11_attention_unet`, `phase12_resnet50_unet` | Good for comparability; but no per-architecture tuning (e.g. lr 1e-4 for a pretrained ResNet encoder, no warm-up) |
| Selection on 3-class val mIoU, patience 10 | all trainers | Corrupted by the phantom class |
| Zero-shot mapping `argmax > 0` | notebooks, cell 4 | Fine. No threshold tuning |
| Pixel-pooled (micro) metrics | `SegmentationMetricAccumulator` | Dominated by large lesions. Not comparable to literature that reports per-image mean Dice |
| 224 px evaluation (masks resized) | notebooks | Not native resolution. Boundaries degraded |
| Swin head uses only the final 1/32-scale stage | `models/swin.py` | Weak decoder; Swin-UNet / UPerNet decoders were not tested |
| MoE experts computed densely | `standard_swin_moe_layer.py` | No efficiency claim possible without a sparse dispatch implementation |
| Kaggle notebooks clone `main` at run time | all reproducibility notebooks | The exact commit per run is **not recorded**. Notebooks are committed without outputs |
| Checkpoint `strict=False` loading in Phase 9B evaluation | `Phase9_AuxLoss_Corrected_Reproducibility.ipynb` | Checked: 0 missing / 0 unexpected keys for seed-42 checkpoints (VERIFIED). Harmless |

---

## 9. Errors and corrections discovered during research

### 9.1 Previously discovered and corrected by earlier audits (VERIFIED as corrected)

| # | Issue | Corrected in | Status |
|---|---|---|---|
| a | `BREAST_CANCER_RESEARCH_REPORT.md` gives mIoU 65.12 % vs 65.99 % in the summary but 79.10 % vs 64.10 % in the table | never corrected | **Still present.** Do not cite |
| b | Phase 9 auxiliary loss computed but never backpropagated | `phase9_final_audit`, fixed in `e6a7287` | Corrected |
| c | Phase 9 "HYPOTHESIS CONFIRMED" (n = 3) | Phase 9B audits | Corrected → n.s. |
| d | "79.5 % variance reduction", "guaranteed performance floor" | `PHASE9B_FINAL_VERIFIED_REPORT.md` | Corrected; still repeated in `SUPERVISOR_REQUIREMENTS_MASTER_CHECKLIST.md` REQ-10 |
| e | BUS-BRA cohort size "N = 1,063 images" | `METRIC_AND_AGGREGATION_RECONCILIATION.md` → 1,875 images | Corrected in final docs. Notebooks and older reports still say 1,063 |
| f | Swin vs ResNet-50 U-Net recall p = 0.0083 (a transcription of a mean difference) | closure report → 0.0094 | Corrected (VERIFIED: p = 0.00943) |
| g | Swin vs U-Net t = 4.220 | → 3.467 | Corrected (VERIFIED) |
| h | ResNet-50 in-domain "significant improvement" | → p = 0.194 | Corrected (VERIFIED) |
| i | Attention U-Net in-domain 55.33 % | → 56.10 % | Corrected (VERIFIED) |
| j | Swin-MoE "33.64 M parameters" in Phase 12 text | → 81.15 M | Corrected (VERIFIED) |

### 9.2 New issues found in this audit (not reported before)

**A. BUSI splits differ across phases for the same seed — VERIFIED**
- Evidence: per-seed test-split GT foreground pixel counts from 50 raw `test_metrics.json` (Section 4.2). Swin = MoE, but U-Net ≠ Att-U-Net ≠ ResNet-50 U-Net ≠ Swin.
- Cause: dataset order depends on Kaggle file-listing order, which then feeds `random_split`.
- Effects:
  - In-domain cross-architecture comparisons use different test images.
  - Zero-shot cross-architecture "matched pairs" pair models trained on different data, so pairing has no statistical basis.
  - The statements "identical 80/10/10 partitions" (`FINAL_CROSS_PHASE_INTEGRITY_AUDIT.md`) and "Seeds provide matched pairs across 5 models" (checklist REQ-36) are **false**.
- Mitigation without retraining: use unpaired (Welch / Mann–Whitney) tests across phases (Section 7.2). Conclusions are largely unchanged.
- Fix for future work: save an explicit split file (image IDs per fold) and load it everywhere.

**B. Phantom third class corrupts model selection and in-domain mIoU — VERIFIED**
- Masks are binarised, so class 2 never appears in the targets, yet heads have 3 outputs.
- In the per-class IoU, class 2 scores **1.0 if no pixel is predicted as class 2, and 0 otherwise**. Validation "mIoU" therefore jumps by ±0.33. Example (Swin-MoE seed 42, log): 0.46 → 0.82 → 0.49 across epochs 1–3.
- Effects:
  - **Early stopping and checkpoint choice** depend on whether any validation pixel is predicted as class 2. This hit **ResNet-50 U-Net** hardest. It stopped after 17–38 epochs (other models: 22–50). Its BUS-BRA FG IoU correlates with training length (Spearman ρ ≈ 0.64) and with the fraction of artifact-free epochs (ρ ≈ 0.65). Exploratory, n = 10.
  - Logged in-domain mIoU / mDice (and the macro precision / recall used in Phase 8) are inflated or deflated. Example: Swin in-domain "mIoU" 85.42 % vs true binary 78.13 %.
  - The loss includes a class-2 Focal-Tversky term with no positives, which dilutes the foreground term.
- `CROSS_DATASET_EVALUATION_AUDIT.md` says BUSI was trained with "Normal / Benign / Malignant" classes. This is **incorrect**: the model only ever saw binary labels.
- Fix: `num_classes = 2`, or select on foreground IoU / Dice; then re-run.

**C. Phase 8 "precision–recall reversal" compares different metrics — VERIFIED from code**
- SegFormer (Phase 7) values are foreground precision / recall. Swin (Phase 8) values are `mean_precision` / `mean_recall` (average of background and foreground).
- Phase 8 also evaluated at 352 px a model trained at 224 px.
- The "reversal puzzle" in `COMPLETE_RESEARCH_JOURNEY.md` and `RESEARCH_STORY_ONE_PAGE.md` is **not established**. It should not appear in a manuscript.

**D. Closure-report in-domain table has wrong Dice / precision / recall — VERIFIED**
- `FINAL_STATISTICAL_CLOSURE_REPORT.md` Table 2 and `FINAL_MANUSCRIPT_NUMBERS.md` report, for example:
  - Swin recall 79.34 ± 6.94 and precision 72.05 ± 5.49 %. Raw values are **74.48 ± 7.58** and **75.89 ± 3.24 %**.
  - MoE recall 79.03 % (raw 76.10 %) and precision 72.64 % (raw 74.92 %).
  - Att-U-Net recall 68.32 % (raw 67.56 %) and precision 76.62 % (raw 77.55 %).
  - U-Net SDs are also wrong.
- FG IoU values are correct.
- The repo's own `FINAL_VERIFIED_INDOMAIN_RESULTS.csv` has the right values, so the docs contradict their own source CSV.
- The "Validation Best Dice" column (e.g. 69.76 %) has **UNKNOWN** provenance: the logs record 3-class val mIoU / mDice, not foreground Dice.

**E. "Planned" multiplicity family is post-hoc — VERIFIED from git order**
- The family was defined after all results were known. Report it as post-hoc, and show robustness to the family choice (Section 7.2).

**F. Variance tests assume independence**
- The F-test and Brown–Forsythe treat the paired Swin / MoE samples as independent. Use Pitman–Morgan (p = 0.035 uncorrected) or a bootstrap. The conclusion stays "not established".

**G. Active-parameter figure**
- 46.64 M in the reports; arithmetic gives **46.60 M**.
- More importantly, the implementation runs experts densely, so "active parameters" do not imply lower compute.

**H. Mechanism over-claims**
- "Global self-attention explains the ViT advantage" (`PHASE11_FINAL_SUPERVISOR_REPORT.md`): Swin uses shifted **local windows**, and the Swin / CNN gap is confounded by pretraining, decoder design and capacity.
- "Routing acts as a structural regularizer" (`PHASE9_FINAL_VERIFIED_REPORT.md`).
- Both are **HYPOTHESES**, not findings.

**I. Phase 6 patient leakage**
- The BUS-BRA-trained experiment used an image-level split of a dataset with multiple images per patient. The log claims patient-level independence.

**J. "SAM 3 does not exist" — likely wrong**
- `FOUNDATION_MODEL_AUDIT.md` and checklist REQ-23 say no SAM 3 exists "as of November 2026".
- To the best of my knowledge, Meta released SAM 3 in November 2025, and MedSAM2 appeared in 2025. **UNKNOWN until checked with a current literature search.** Do not repeat the "does not exist" claim.

**K. Data-pipeline caveats**
- Multi-mask BUSI images keep only one mask (Section 4.3).
- Splits are image-level; BUSI is known to contain near-duplicate images, so in-domain leakage is possible.
- Metrics are pixel-pooled at 224 px.

**L. Security issue — urgent, not a research issue**
- `askpass.bat` (contains what looks like a GitHub personal access token) and `temp_key` (an OpenSSH **private** key) are **committed and pushed** to a repository that Kaggle notebooks clone without authentication, i.e. a public repo. They are in history since `ba5cb8b`.
- Revoke the token and the key now. Removing the files from the working tree is not enough; the history also needs rewriting or the repo must be treated as compromised.
- (Values intentionally not reproduced here.)

**M. Repository hygiene**
- `.gitignore` contains a UTF-16-garbled line.
- `datasets/` and `scratch/` are ignored but partly tracked.
- `~$EAST_CANCER_RESEARCH_REPORT.docx` (a Word lock file) and `.gh/bin/gh.exe` are tracked.
- Local `master` has an unpushed commit (`6039ce7`).
- `data/medical_dataset/` contains only 100 synthetic "patient_XXX" images (smoke-test data), not BUSI.

---

## 10. Verified scientific conclusions

The wording below is what the evidence supports today.

1. **MoE vs dense Swin (Phase 9B):** across 10 seeds, a 4-expert top-2 Standard-MLP MoE in all 12 Swin-Tiny blocks gave **no detectable change** in zero-shot BUSI→BUS-BRA foreground IoU (Δ = +0.35 pp, 95 % CI [−3.1, +3.8]) or in-domain BUSI FG IoU (Δ = +0.34 pp). — VERIFIED.
2. **Seed-to-seed spread:** Swin-MoE had a smaller spread (SD 2.15 vs 4.74 pp; no seed below 54 %). This difference is not statistically established and is confounded by a 2.77× parameter increase. — VERIFIED descriptively; causal claim NOT supported.
3. **Transformer vs scratch CNNs (zero-shot):** both ImageNet-pretrained Swin models had higher BUS-BRA FG IoU than the scratch Standard U-Net (+6.7 to +7.1 pp) and the scratch Attention U-Net (+12.2 to +12.5 pp), significant after Holm correction under unpaired tests. — VERIFIED.
4. **Error profile:** the CNNs under-segment on BUS-BRA (predicted / GT foreground pixel ratio 0.64–0.87; recall 51–63 %). The Swin models slightly over-segment (ratio ≈ 1.10; recall ≈ 77 %). Higher CNN precision is a by-product of predicting less foreground. — VERIFIED.
5. **Swin vs ImageNet-pretrained ResNet-50 U-Net:** +7.1 pp FG IoU, **not significant** after multiplicity correction. Recall advantage +13.7 pp is significant under Welch / Holm-10 (p = 0.016) and under the repo's m = 6 family. — VERIFIED.
6. **Attention gates:** no improvement over U-Net in-domain (56.10 vs 56.06 %) and a descriptively lower zero-shot IoU / recall (n.s.). The pre-stated recall hypothesis (≥ 70 %) was not supported. — VERIFIED.
7. **Zero-shot hygiene for Phases 9B–12:** BUS-BRA was not used for training, early stopping, checkpoint selection or thresholds. — VERIFIED in code. (It has been used for research-direction decisions; see Section 11.)

**Not supported (do not claim):**
- MoE improves generalisation or robustness.
- Routing is a regulariser.
- MoE is more efficient (no FLOP or latency data; dense implementation).
- Pretraining does not help CNNs (training truncated by the artifact; depth confound).
- The architecture-dependent "reversal" (9.2-C).
- Any SegMoTE comparison.
- Clinical readiness.

---

## 11. Limitations and confounding variables

| Confound / limitation | Affects | Severity |
|---|---|---|
| **Pretraining:** Swin ImageNet-pretrained vs U-Net / Att-U-Net scratch | Swin vs CNN claims | High (partly addressed by ResNet-50 U-Net, but see next rows) |
| **Phantom-class early stopping** (9.2-B), strongest for ResNet-50 U-Net | Phase 12 and all checkpoint choices | High |
| **Different BUSI splits per phase** (9.2-A) | All cross-phase comparisons; in-domain especially | Medium–High |
| **Capacity:** MoE 81 M vs 29 M; no parameter-matched dense Swin | MoE variance / stability claims | High |
| **Decoder asymmetry:** Swin uses a 1/32-only conv head; U-Nets have full skip decoders | Architecture comparisons | Medium |
| **Single hyperparameter recipe** (lr 1e-4, wd 0.05, cosine, patience 10) for all models | Fairness, especially for the pretrained ResNet | Medium |
| **Only one external dataset**, repeatedly inspected during design | External validity | Medium–High |
| **Metric protocol** (pixel-pooled, 224 px, no per-image Dice, no HD95 / boundary metrics, no image-level detection metrics) | Literature comparability | Medium |
| **Normal BUSI images** (empty masks) in train / test; BUS-BRA has none | Domain-shift interpretation | Low–Medium |
| **Image-level splits, multi-mask GT truncation, possible duplicates** | In-domain estimates | Medium |
| **10 seeds = repeated random sub-sampling, not k-fold**; test n = 78 | Precision of in-domain estimates | Medium |
| **No compute / latency profiling** | Any efficiency claim | High for MoE papers |
| **Kaggle commit per run not recorded** | Reproducibility | Medium |

---

## 12. Current project status

### 12.1 Completed and verified
- Phase 9B: 10-seed Vanilla Swin-Tiny vs Standard-MLP Swin-MoE (aux loss active, warm init, raw logs + checkpoints + confusion matrices; statistics recomputed).
- Phase 10: 10-seed Standard U-Net (raw logs, checkpoints, CSV / JSON).
- Phase 11: 10-seed **Attention U-Net — implemented, unit-tested, trained and evaluated** (not merely planned). 31,389,295 params VERIFIED. Its recall hypothesis was **refuted**.
- Phase 12: 10-seed ImageNet-pretrained ResNet-50 U-Net (raw logs, checkpoints).
- Zero-shot BUS-BRA evaluation of all 50 checkpoints (identical 1,875-image cohort, 8,146,649 GT pixels).
- Parameter counts for all five 10-seed models (by instantiation).
- Fix of the auxiliary-loss bug (code and logs).

### 12.2 Implemented but requiring further verification or repair
- **All 10-seed models:** checkpoint selection affected by the phantom class (re-run with 2-class heads and fixed splits is advisable).
- **Phase 12 conclusions** on pretraining (training truncation).
- **In-domain cross-architecture comparisons** (different splits).
- **Closure-report Table 2 and manuscript-number file** (wrong in-domain P / R / Dice; unknown "Validation Best Dice").
- **SegFormer ablations B/D/E/F, Phase 6, Phase 7:** single seed; Phase 7 checkpoint provenance only REPORTED.
- **Phase 8 Swin single-seed results:** REPORTED only; metric definition flawed.
- **SegMoTE** (`models/segmote.py`): implemented, single BUSI run, contradictory report, no BUS-BRA.
- **Attention-gate activation analysis:** REPORTED (script and CSV exist; not re-run here).
- `app.py` Streamlit dashboard, `inference/predict.py`: exist, not audited.

### 12.3 Planned but not implemented or executed
- Parameter-matched dense Swin (Wide-FFN, ~81 M).
- Routing analysis (per-image utilisation, spatial routing maps, BUSI vs BUS-BRA routing shift).
- k-fold / patient-grouped cross-validation.
- SAM / MedSAM / SAM 2 / SAM 3 / MedSAM2 / SAM-Med2D baselines.
- Additional CNNs: DeepLabV3+, scratch ResUNet, nnU-Net, pretrained-encoder U-Nets (e.g. EfficientNet / ConvNeXt), TransUNet / Swin-UNet.
- CNN-MoE (e.g. ConvNeXt-MoE).
- FLOPs, latency and VRAM profiling.
- Additional external datasets (e.g. UDIAT / Dataset B, OASBUD, BUID, STU, QAMEBI).
- Literature benchmark table.
- Per-image metrics, HD95, calibration.
- 10-seed SegFormer MoE re-run.

---

## 13. Outstanding supervisor requirements

| # | Supervisor requirement | Status | Evidence / gap |
|---|---|---|---|
| 1 | Cross-validation and rigorous BUSI-trained → BUS-BRA-tested evaluation | **PARTIAL** | 10-seed repeated sub-sampling with zero-shot BUS-BRA done. No k-fold, no saved split files, splits not shared across phases, no patient grouping, selection artifact |
| 2 | Additional CNN / non-Transformer baselines | **PARTIAL** | U-Net, Attention U-Net, ResNet-50 U-Net done. DeepLabV3+, nnU-Net, other strong CNN baselines missing |
| 3 | Attention U-Net | **DONE** (needs re-run if the selection bug is fixed) | Phase 11 |
| 4 | Pretrained CNN encoder architectures | **PARTIAL** | ResNet-50 U-Net only, and its training was truncated. No other pretrained encoders; pretraining effect not isolated (no scratch ResNet-50 U-Net) |
| 5 | SAM-family (SAM, MedSAM, newer) | **NOT STARTED** (beyond the early SegMoTE re-implementation) | No code, weights or results |
| 6 | Recent BUS segmentation literature and benchmark comparison | **NOT STARTED** (only individual citations) | Also needs a protocol to make numbers comparable (per-image Dice, native resolution) |
| 7 | More rigorous MoE vs conventional comparison | **PARTIAL** | Swin vs Swin-MoE done. No capacity-matched dense control, no compute profile, no routing analysis, no MoE in a CNN |

---

## 14. Proposed next experiments (summary; detail in `RESEARCH_ROADMAP_AND_PENDING_WORK.md`)

1. **Protocol repair, then a shared k-fold re-run** (immediate):
   - Freeze explicit split files, e.g. 5-fold on BUSI stratified by class, with near-duplicates de-duplicated or grouped.
   - Switch to 2-class heads (or select on foreground Dice).
   - Re-run the five existing models on the same folds.
   - This also makes cross-model pairing valid.
2. **Fair-comparison controls:**
   - Scratch ResNet-50 U-Net (isolates pretraining from depth).
   - Parameter-matched dense Swin (isolates routing from capacity).
   - Optionally a stronger Swin decoder (UPerNet / Swin-UNet style).
3. **Foundation models:** MedSAM / SAM (and SAM 2 / 3, MedSAM2 after a literature check), in two tracks: prompt-free fine-tuned and box-prompted, on the same folds and BUS-BRA.
4. **Strong CNN baselines:** nnU-Net (self-configuring) and DeepLabV3+.
5. **Evaluation upgrade and literature table:** per-image Dice / IoU, HD95, native-resolution evaluation, and a second external dataset.

---

## 15. Important file and folder references

| What | Path |
|---|---|
| Data loading and splits | `datasets/medical_dataset.py` |
| Metrics | `evaluation/metrics.py` (pixel-pooled accumulator) |
| Loss | `evaluation/losses.py` (`CombinedSegmentationLoss`, "focal_tversky" = CE + FT + 0.5·Sobel) |
| Swin + MoE | `models/swin.py`, `models/moe/standard_swin_moe_layer.py`, `models/moe/{gating,router,experts}.py` |
| CNNs | `models/unet.py`, `models/attention_unet.py`, `models/resnet50_unet.py` |
| SegFormer / SegMoTE | `models/segformer.py`, `models/segmote.py`, `models/ppt.py` |
| Trainers | `training/train_swin_vanilla.py`, `train_swin_standard_moe.py`, `train_unet.py`, `train_attention_unet.py`, `train_resnet50_unet.py`; early `train_exp_{b,d,e,f}.py` |
| 10-seed configs | `configs/phase9_auxloss_corrected/`, `configs/phase10_unet/`, `configs/phase11_attention_unet/`, `configs/phase12_resnet50_unet/` |
| Kaggle notebooks | `Phase9_AuxLoss_Corrected_Reproducibility.ipynb`, `Phase10_UNet_Baseline_Reproducibility.ipynb`, `Phase11_Attention_UNet_Reproducibility.ipynb`, `Phase12_ResNet50_UNet_Reproducibility.ipynb` (all without outputs) |
| Canonical zero-shot results | `results/phase9_auxloss_corrected/`, `results/phase10_unet/`, `results/phase11_attention_unet/`, `results/phase12_resnet50_unet/` |
| Raw logs + checkpoints (local, git-ignored) | `outputs/results_phase9_auxloss_corrected/outputs/`, `outputs/results_phase10_unet/outputs/`, `results/results_phase11_attention_unet/outputs/`, `results/results_phase12_resnet50_unet/outputs/` |
| Early raw outputs | `outputs/unified_comparison_results (1)/`, `outputs/ablation_phase{2,3,4}_results/`, `outputs/busbra_generalization_results/` (Phase 6), `outputs/zero_shot_results/` (Phase 7) |
| Audit chain | `research_audit/phase9_final_audit/` → `phase9_auxloss_corrected_final/` → `phase10_unet_final/` → `phase11_attention_unet_final/` → `phase12_resnet50_unet_final/` → `final_cross_phase_integrity_audit/` → `supervisor_requirements_audit/` |
| Canonical CSVs (good) | `research_audit/final_cross_phase_integrity_audit/FINAL_VERIFIED_PER_SEED_VALUES.csv`, `FINAL_VERIFIED_INDOMAIN_RESULTS.csv` |
| Docs with known errors | `BREAST_CANCER_RESEARCH_REPORT.md`, `PHASE9_FINAL_REPORT.md`, `COMPLETE_RESEARCH_JOURNEY.md`, `RESEARCH_STORY_ONE_PAGE.md`, `FINAL_STATISTICAL_CLOSURE_REPORT.md` (Table 2), `FINAL_MANUSCRIPT_NUMBERS.md` (in-domain table), `FOUNDATION_MODEL_AUDIT.md` (SAM 3) |
| Chat archive | `EXTRACTED_CHAT_HISTORY.md` (2.3 MB, git-ignored) |

---

## 16. Git history and latest relevant commits

- 45 commits, 2026-09-22 → 2026-11-27.
- Branches: `master` (local `6039ce7`, **1 commit ahead of `origin/master` = `3221fc5`**) and `main` (= `origin/main` = `3221fc5`). Kaggle notebooks clone `main`.

| Commit | Date | Meaning |
|---|---|---|
| `6039ce7` | 11-27 | Supervisor requirements audit + roadmap (**not pushed**) |
| `3221fc5` | 11-27 | Final acceptance check, wording corrections |
| `bef8e20` | 11-27 | Source-level reconciliation, verified CSV deliverables |
| `0d47103` | 11-26 | Statistical closure + multiplicity families (post-Phase-12) |
| `24b56ec` | 11-26 | Cross-phase integrity audit (claims "identical partitions" — wrong) |
| `faecbac` / `3f97c7b` | 11-26 | Phase 12 ResNet-50 U-Net implementation + audit |
| `fd3c4f5` / `1bb8d88` / `3243994` | 11-25/26 | Phase 11 Attention U-Net implementation, audit, gate analysis |
| `d31a183` / `659087d` / `270d3e5` | 11-24/25 | Phase 10 U-Net implementation + audit; Phase 11 plan |
| `0be7d55` / `e8833e6` | 11-24 | Phase 9B reports |
| `9e42cab` | 11-24 | Compact checkpoints, zero-copy dataset mounting |
| `e6a7287` | 11-14 | **Auxiliary-loss repair** + test suite |
| `ad993b2` … `a527f37` | 10-03/04 | Phase 9 (3-seed) Standard-MLP Swin-MoE |
| `a507eb9` … `ba5cb8b` | 09-22/24 | Phase 8 Swin + Kaggle pipeline fixes (first commit) |

---

## Appendix A: How the numbers in this document were verified

1. **Zero-shot:** foreground / background IoU, Dice, precision, recall, pixel accuracy and pred/GT ratio were recomputed from `class_tp`, `class_fp`, `class_fn` in each `*_reproducibility_metrics.json` (50 runs). Maximum absolute difference from the per-seed CSVs: 1.1e-16. Every run has 94,080,000 pixels and 8,146,649 GT foreground pixels.
2. **In-domain:** recomputed from the 50 raw `logs/test_metrics.json` files (binary view of the 3-class confusion matrix). These match `FINAL_VERIFIED_INDOMAIN_RESULTS.csv` and the per-phase in-domain CSVs exactly.
3. **Training curves:** TensorBoard event files were parsed with a minimal protobuf reader (tensorboard itself failed to import in this environment); `.log` files were also read for Phase 9B.
4. **Parameter counts:** all five models were instantiated locally (CPU, no weights downloaded).
5. **Checkpoint integrity:** the seed-42 Swin and Swin-MoE checkpoints load with 0 missing / unexpected keys, and their epochs match the logs.
6. **Statistics:** scipy 1.15.3 — `ttest_rel`, `wilcoxon`, `ttest_ind(equal_var=False)`, `mannwhitneyu`, `levene`, `shapiro`, and a hand-coded Holm step-down.
7. **Not re-verified:** anything requiring the datasets or GPU (no BUS-BRA / BUSI images locally; no re-inference). Phase 1–8 results beyond the raw files listed above.
