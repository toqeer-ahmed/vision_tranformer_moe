# RESEARCH ROADMAP AND PENDING WORK

**Companion to `MASTER_RESEARCH_PROJECT_OVERVIEW.md`** (audit of 2026-12-11, code at `master` @ `6039ce7`).

This roadmap supersedes the ordering in `research_audit/supervisor_requirements_audit/REMAINING_EXPERIMENTS_ROADMAP.md`. That roadmap assumes the existing 10-seed results are final and that the splits are shared across models. This audit found that neither holds (Master §9.2-A, §9.2-B).

Labels: **PLANNED** (not started), **PARTIAL**, **DONE**. Effort estimates assume Kaggle T4/P100, based on observed run times: Swin ≈ 5 min per seed, U-Nets ≈ 4–13 min per seed.

---

## 0. Guiding principles

1. **Fix the protocol once, then run everything on it.** Every new model must use the same frozen split files, label space, selection metric, evaluation resolution and metric code. Otherwise new results cannot be compared with old ones.
2. **One question per comparison.** Each new model should differ from an existing one in exactly one factor: pretraining, capacity, routing, decoder or encoder family.
3. **BUS-BRA is now partially "used".** It has steered design decisions. Keep it as the main external test, but add a second, untouched external dataset and do not look at it until the final run.
4. **Pre-register before running.** Write down hypotheses, primary endpoint, comparison family and stopping rules, and commit them before training.

---

## 1. Immediate priorities (blockers — do these first)

| ID | Task | Why | Depends on | Effort |
|---|---|---|---|---|
| **I-0** | **Security:** revoke the GitHub token in `askpass.bat`, rotate the SSH key in `temp_key`, remove both from the repo and history (or treat the repo as compromised), and push the cleaned state | Credentials are public in git history | — | 1 h |
| **I-1** | **Freeze split files.** Write `splits/busi_folds.json` listing image IDs per fold. Use 5-fold, stratified by benign / malignant / normal; group near-duplicate images, e.g. by perceptual hash. Load splits from this file instead of `random_split` | Splits currently differ across phases (Master §9.2-A); needed for valid pairing and k-fold | — | ½ day |
| **I-2** | **Fix the label space:** set `num_classes: 2`, or keep 3 but select on foreground IoU / Dice and drop the empty class from the loss | Phantom class corrupts early stopping and checkpoint choice (§9.2-B), especially for ResNet-50 U-Net | — | ½ day |
| **I-3** | **Fix mask loading:** merge all `_mask*` files of a BUSI image with a logical OR | Multi-lesion GT is currently truncated | — | 2 h |
| **I-4** | **Evaluation upgrade:** report per-image Dice / IoU (mean over images) **and** pixel-pooled metrics; HD95; evaluate at native resolution (upsample logits to the original size); add image-level lesion detection rate; record predicted / GT area ratio | Needed for literature comparability and clinical meaning | — | 1 day |
| **I-5** | **Reproducibility metadata:** log the git commit hash, split-file hash, library versions and dataset file counts per run; save notebook outputs | Kaggle runs clone `main` with no commit record | — | 2 h |
| **I-6** | **Correct the documentation:** fix the in-domain table in `FINAL_STATISTICAL_CLOSURE_REPORT.md` and `FINAL_MANUSCRIPT_NUMBERS.md`; retract the "reversal puzzle", "identical partitions", "planned family" and "SAM 3 does not exist" statements; resolve the "Validation Best Dice" provenance | Prevent wrong numbers entering a manuscript | — | ½ day |
| **I-7** | **Pre-registration file:** commit hypotheses, primary endpoint (zero-shot BUS-BRA per-image Dice or FG IoU), comparison families and α *before* the re-run | Avoid another post-hoc multiplicity family | I-1…I-4 | 2 h |

**Unit tests to add with I-1…I-4:**
- The split file is loaded identically in every trainer.
- No target contains labels ≥ `num_classes`.
- A multi-mask union test.
- Metrics on a toy example agree with a reference implementation (e.g. MONAI / medpy).

---

## 2. Experimental validation (re-establish the existing results on the fixed protocol)

| ID | Experiment | Question | Depends on | Effort |
|---|---|---|---|---|
| **V-1** | Re-run **Vanilla Swin-Tiny, Swin-MoE, U-Net, Attention U-Net, ResNet-50 U-Net** on the 5 frozen folds × 2 seeds per fold (= 10 runs per model), with the 2-class fix | Do the current conclusions survive a correct protocol? Mainly: does ResNet-50 U-Net improve once early stopping is no longer broken? | I-1…I-7 | ~1.5 GPU-days |
| **V-2** | Sensitivity check: also report the last-epoch checkpoint and a fixed-epoch checkpoint (no early stopping) | Is the model ranking robust to the selection rule? | V-1 | included in V-1 |
| **V-3** | Bootstrap CIs over images (BUS-BRA) in addition to across seeds / folds | Separate test-set uncertainty from training variance | I-4 | 2 h |

Statistical design for V-1:
- Same folds for all models, so per-fold pairing is valid.
- Primary analysis: a linear mixed model `metric ~ model + (1|fold)`, or paired tests over 10 fold×seed units.
- Holm correction within the pre-registered family.

---

## 3. Architecture implementation (fair-comparison controls and new baselines)

| ID | Model | Isolates | Priority | Depends on | Effort |
|---|---|---|---|---|---|
| **A-1** | **Scratch ResNet-50 U-Net** (same model, `pretrained=False`) | Effect of ImageNet pretraining in a CNN (vs A-0 = existing pretrained ResNet-50 U-Net) | High | I-* | 2 h code + runs |
| **A-2** | **Parameter-matched dense Swin** (Wide-FFN, ~16× expansion ≈ 81 M) **and/or** a compute-matched dense Swin (8× expansion ≈ top-2 compute) | Routing vs capacity in the MoE result | High (central to the MoE question) | I-* | 1 day |
| **A-3** | **Stronger Swin decoder** (UPerNet or a Swin-UNet-style skip decoder) | Whether Swin's advantage or limits come from its 1/32-only head; decoder parity with U-Nets | Medium | I-* | 1–2 days |
| **A-4** | **nnU-Net v2** (2D, default plans, trained on the same folds) | Strongest standard CNN baseline expected by reviewers | High | I-1 | 1–2 days (external framework; needs a fold-file mapping) |
| **A-5** | **DeepLabV3+ (ResNet-50, ImageNet)** | Common BUS baseline; different decoder family | Medium | I-* | ½ day (e.g. `segmentation_models_pytorch`) |
| **A-6** | **Additional pretrained-encoder U-Nets** (e.g. ConvNeXt-T or EfficientNet-B4 encoders) | Modern pretrained CNN vs Swin at similar size; ConvNeXt-T ≈ Swin-T FLOPs | Medium | I-* | ½ day each |
| **A-7** | **Hybrid Transformer baseline** (TransUNet or Swin-UNet) | Literature-standard hybrids | Low–Medium | I-* | 1 day |
| **A-8** | **MoE in a CNN** (e.g. ConvNeXt-T with MoE MLPs) | Is any MoE effect backbone-specific? | Low (only if A-2 shows a routing effect) | A-2 | 2 days |
| **A-9** | **Sparse MoE dispatch** (scatter/gather instead of dense expert evaluation) | Prerequisite for any efficiency claim | Low unless efficiency is claimed | — | 1 day |

---

## 4. Cross-dataset evaluation

| ID | Task | Depends on | Notes |
|---|---|---|---|
| **X-1** | Keep **BUSI → BUS-BRA** as the main zero-shot test, evaluated with the I-4 metrics at native resolution | I-4 | Report n = 1,875 images. Confirm the patient count (1,063 vs 1,064) against the BUS-BRA paper |
| **X-2** | Add **at least one untouched external dataset**, e.g. UDIAT "Dataset B" (163 images, request access), BUID, STU-Hospital, or a public subset of OASBUD. **Do not look at it until the final pre-registered run** | Licences / access | Gives an estimate not contaminated by design decisions |
| **X-3** | Optional reverse direction **BUS-BRA → BUSI**, using patient-grouped BUS-BRA folds (BUS-BRA has patient IDs) | I-1 | Tests whether conclusions are direction-specific |
| **X-4** | Stratified zero-shot analysis: by lesion size quintile, benign vs malignant (BUS-BRA labels), and by device if metadata allows | X-1 | Explains *where* CNNs under-segment |
| **X-5** | Calibration and threshold analysis (ECE; Dice vs threshold curve) **on BUSI validation only**, then applied unchanged to BUS-BRA | I-4 | Must not tune on BUS-BRA |

**Rule:** any experiment that trains, fine-tunes, selects checkpoints, tunes thresholds or sets hyperparameters using BUS-BRA is labelled "BUS-BRA in-domain" or "adapted", **never zero-shot**. Phase 6 is in that category.

---

## 5. Foundation-model experiments

Do a 1-day literature and availability check first (F-0), because the repo's foundation-model audit is outdated (it claims SAM 3 does not exist).

| ID | Task | Track | Depends on | Effort |
|---|---|---|---|---|
| **F-0** | Survey current models and licences: SAM, SAM 2/2.1, SAM 3 (released Nov 2025, to the best of my knowledge — verify), MedSAM, MedSAM2, SAM-Med2D, any ultrasound-specific SAM variants (e.g. BUS-SAM / UltraSAM-type work, verify) | — | — | 1 day |
| **F-1** | **MedSAM and SAM (ViT-B), box-prompted, frozen:** boxes taken from GT masks (oracle upper bound) and from jittered GT boxes | Prompted | I-4, F-0 | 1 day |
| **F-2** | **Fine-tuned MedSAM / SAM decoder with automatic prompts** (prompt-free, e.g. a learned prompt or full-image box), trained on BUSI folds and zero-shot on BUS-BRA | Prompt-free, comparable with Swin / U-Net | I-1…I-4, F-0 | 2–3 days |
| **F-3** | **SAM 2 / SAM 3 / MedSAM2**, if available and licensed, in the F-1 / F-2 protocols | Both | F-0 | 1–2 days |
| **F-4** | Optional: rerun the existing **SegMoTE** re-implementation on the fixed protocol, only if the supervisor still wants that comparison; otherwise retire it | Prompt-free | I-* | 1 day |

**Reporting rule:**
- Prompted results (F-1) use privileged GT information. Report them in a separate table, never as a head-to-head with automatic models.
- Report trainable and total parameters, and inference time.

---

## 6. Statistical analysis

| ID | Task | Depends on |
|---|---|---|
| **S-1** | Pre-registered families: (i) primary — model contrasts on zero-shot per-image Dice; (ii) secondary — recall, precision, HD95; (iii) exploratory — everything else. Holm within each | I-7 |
| **S-2** | Mixed-effects / paired analysis over fold×seed units (valid once splits are shared). Also report Welch or bootstrap as a robustness check | V-1 |
| **S-3** | Image-level bootstrap or permutation tests for zero-shot differences between two models' mean predictions (image as unit) | I-4 |
| **S-4** | Variance and reliability: paired variance test (Pitman–Morgan) or bootstrap of the SD ratio; report worst-fold performance as descriptive only | V-1 |
| **S-5** | Equivalence testing (TOST) for "MoE ≈ dense Swin" with a pre-specified margin (e.g. ±2 pp FG IoU), instead of saying "no difference" | V-1 |
| **S-6** | Power check: with the observed SD of paired differences (~4.8 pp for Swin vs MoE), estimate how many units are needed to detect a 2 pp effect, and plan the seed / fold count accordingly | — |

---

## 7. Literature comparison

| ID | Task | Depends on |
|---|---|---|
| **L-1** | Build a literature table for BUSI and BUS-BRA segmentation (2020–2026): split protocol (random vs k-fold vs official), resolution, per-image vs pooled Dice, inclusion of normal images, external testing | I-4 |
| **L-2** | Only compare numbers that use the same protocol. Otherwise list them as context with a protocol column. BUSI in-domain Dice in the literature is usually per-image, often excludes normal images, and often uses random splits with duplicates, so it is inflated relative to this repo | L-1 |
| **L-3** | Collect published **cross-dataset** BUS results (BUSI ↔ BUS-BRA / UDIAT), which are directly relevant and rarer | L-1 |
| **L-4** | Position the MoE contribution against medical MoE literature (e.g. SegMoTE, MoE adapters for SAM, MoE-in-U-Net papers) | F-0 |

---

## 8. Publication preparation

| ID | Task | Depends on |
|---|---|---|
| **P-1** | Decide the paper's thesis after V-1, A-1, A-2. Possible framings: (a) "Benchmark of Transformer, CNN and foundation models for cross-site breast-ultrasound segmentation, with an MoE analysis", or (b) "MoE does not improve cross-site generalisation once capacity is controlled" (a negative result). Framing (b) needs A-2 and S-5 | V-1, A-1, A-2 |
| **P-2** | Figures: per-image Dice distributions, area-ratio plots, qualitative overlays (best / median / worst), routing maps if relevant | V-1, X-4 |
| **P-3** | Compute table: params, FLOPs, peak VRAM, latency on a fixed GPU (`fvcore` / `ptflops` + `torch.cuda.max_memory_allocated`) | A-9 if MoE efficiency is discussed |
| **P-4** | Reproducibility package: frozen split files, configs, commit hashes, environment file, seeds, scripts that regenerate every table from raw JSON | I-5 |
| **P-5** | Limitations section: single external site (unless X-2), image-level splits, no patient IDs in BUSI, BUS-BRA used during design | — |
| **P-6** | Clean the claim language (Master §10): no "proves", "regularizer", "clinically ready" or "efficient" without evidence | — |

---

## 9. Dependency graph and recommended execution order

```
I-0 (security) ─────────────────────────────────────────────── do now, independent
I-1 splits ─┐
I-2 labels ─┼─► I-7 pre-register ─► V-1 re-run 5 existing models ─► S-1..S-5 stats
I-3 masks ──┤                        │
I-4 metrics ┘                        ├─► A-1 scratch ResNet-50 U-Net   (pretraining)
I-5 metadata                         ├─► A-2 dense / wide Swin          (routing vs capacity)
I-6 doc fixes                        ├─► A-4 nnU-Net, A-5 DeepLabV3+   (strong CNNs)
                                     ├─► A-3 stronger Swin decoder      (decoder parity)
F-0 survey ─► F-1 prompted SAM/MedSAM ─► F-2 fine-tuned MedSAM ─► F-3 newer SAMs
L-1 literature table ─► L-2/L-3 (needs the I-4 metric protocol)
X-2 second external dataset: acquire early, evaluate ONLY in the final run
All ─► P-1 thesis decision ─► P-2..P-6 manuscript
```

### Recommended order

| Step | Work | Rationale |
|---|---|---|
| 1 | I-0, I-6 | No compute; removes risk and wrong numbers immediately |
| 2 | I-1…I-5 + unit tests, then I-7 | Every later result depends on this protocol |
| 3 | **V-1** (5 existing models, fixed protocol) | Re-baselines everything; resolves the Phase 12 truncation question; makes pairing valid. The cheapest high-value step (~1.5 GPU-days) |
| 4 | **A-1** scratch ResNet-50 U-Net + **A-2** dense Swin controls | Each answers a confound named in current conclusions (pretraining; capacity vs routing) |
| 5 | **A-4** nnU-Net + **A-5** DeepLabV3+ | Reviewer-expected baselines; meets supervisor item 2/4 |
| 6 | **F-0 → F-1 → F-2** (MedSAM / SAM) | Meets supervisor item 5; prompted and automatic tracks reported separately |
| 7 | X-1/X-4 analyses, L-1…L-3 literature table | Positioning; uses the new metrics |
| 8 | Final pre-registered run including **X-2** (untouched external set) | Clean generalisation estimate |
| 9 | P-1…P-6 | Manuscript |

### Mapping to the supervisor's seven requests

| Supervisor request | Roadmap items | Current status |
|---|---|---|
| 1. Cross-validation, rigorous BUSI → BUS-BRA | I-1, I-2, I-4, V-1, X-1, X-2, S-* | PARTIAL |
| 2. Additional CNN / non-Transformer baselines | A-4, A-5, A-6 | PARTIAL (3 U-Nets done) |
| 3. Attention U-Net | done in Phase 11; re-run in V-1 | DONE (re-run advised) |
| 4. Pretrained CNN encoders | A-0 (existing), A-1, A-5, A-6 | PARTIAL |
| 5. SAM, MedSAM and newer variants | F-0…F-4 | NOT STARTED |
| 6. Recent BUS literature and benchmarks | L-1…L-4 | NOT STARTED |
| 7. Rigorous MoE vs conventional | A-2, A-8, A-9, S-5, routing analysis | PARTIAL |

---

## 10. What NOT to do next

- Do not train more MoE variants (more experts, other routers) before A-2 shows whether routing matters at all once capacity is matched.
- Do not add new models on the old pipeline (random splits from file order, 3-class head). Their results would not be comparable.
- Do not tune anything on BUS-BRA.
- Do not cite the Phase 8 "reversal", the Phase 9 3-seed "confirmation", the Aug 2026 SegMoTE numbers, or the closure report's in-domain P / R table.
