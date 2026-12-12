# Literature and 2024–2026 benchmark review

Date: 2026-12-12.

**Verification levels.** Each entry is marked:
- **V:** read on the original page (arXiv abstract or HTML, MDPI, GitHub);
- **V-abs:** abstract only;
- **U:** unverified, either because the page was blocked or because only a search snippet was seen.

Numbers are quoted from the original pages. Nothing is reconstructed from memory.

**Comparability.** Almost no published number is a *direct* comparison with ours. Ours is BUSI 5-fold, normal images included, 224 px input, per-image Dice at native resolution, 1,875 BUS-BRA images. The "Direct?" column says how close each protocol is.

---

## 1. SAM-family and medical foundation models (Requirement B)

| Model | Source | Released | Prompts | Automatic (no prompt) | Size | Licence | Fine-tuning code | Ultrasound evidence | Level |
|---|---|---|---|---|---|---|---|---|---|
| SAM | Kirillov et al., [arXiv 2304.02643](https://arxiv.org/abs/2304.02643); [repo](https://github.com/facebookresearch/segment-anything) | 5 Apr 2023 | points, boxes | yes (`SamAutomaticMaskGenerator`) | ViT-B / L / H checkpoints (counts not on page) | Apache-2.0 | not in repo | none stated | V |
| MedSAM | Ma et al., *Nat. Commun.* 15:654 (2024); [repo](https://github.com/bowang-lab/MedSAM) | 2024 | bounding box (CLI `--box`, GUI) | not stated | SAM ViT-B based (RNV) | Apache-2.0 | yes (single- and multi-GPU scripts) | Training-data composition not verified: the Nature page redirected to a login | V (repo); U (paper) |
| SAM 2 / 2.1 | Ravi et al., [arXiv 2408.00714](https://arxiv.org/abs/2408.00714); [repo](https://github.com/facebookresearch/sam2) | 1 Aug 2024 | points, box | yes, "automatic mask generation on images" | Hiera-tiny 38.9 M, small 46 M, base+ 80.8 M, large 224.4 M | Apache-2.0 (code and checkpoints) | yes | none stated | V |
| MedSAM2 | Ma et al., [arXiv 2504.03600](https://arxiv.org/abs/2504.03600); [repo](https://github.com/bowang-lab/MedSAM2) | 4 Apr 2025 | box (RECIST-derived), mask for video | not stated | not stated | Apache-2.0 (code) | yes | echocardiogram video frames used in annotation studies; 2D support not stated | V-abs + repo |
| **SAM 3 / 3.1** | Carion et al., [arXiv 2511.16719](https://arxiv.org/abs/2511.16719); [repo](https://github.com/facebookresearch/sam3) | 20 Nov 2025; SAM 3.1 on 27 Mar 2026 | text (noun phrases), image exemplars, points, boxes, masks | not stated | **848 M** | **SAM License** (custom, dated 19 Nov 2025): royalty-free, no research-only clause; bans reverse engineering and ITAR / military uses; publications must acknowledge use | yes (README_TRAIN) | none stated | V |
| MedSAM3 | Liu et al., [arXiv 2511.19046](https://arxiv.org/abs/2511.19046) | 24 Nov 2025 (v2 14 Sep 2026) | text + visual | — | fine-tuned from SAM 3 | code "will be released" | — | BUSI results reported (below) | V (partly via summary) |
| SAMUS | Lin et al., [arXiv 2309.06824](https://arxiv.org/abs/2309.06824), MICCAI 2024 | 13 Sep 2023 | ultrasound SAM with adapters plus a CNN branch; AutoSAMUS adds automatic prompts | AutoSAMUS | — | — | — | **Trained on US30K, which includes BUSI** | V |

**Corrections to earlier repository documents (VF):**
- **"SAM 3 does not exist" is wrong.** `FOUNDATION_MODEL_AUDIT.md` and checklist REQ-23 say this. SAM 3 was released on 20 Nov 2025 and SAM 3.1 on 27 Mar 2026.
- The supervisor's "SAM version 3" most plausibly means Meta's SAM 3 or 3.1. **Confirm this with the supervisor**: MedSAM3 or MedSAM2 are also possible meanings.

**Practicality on a Kaggle T4 (16 GB)**
- **INT:** SAM ViT-B, MedSAM and SAM 2.1 tiny or small are realistic for both inference and adapter fine-tuning.
- **HYP:** SAM 3 (848 M parameters) should fit for fp16 inference. Full fine-tuning on a T4 is unlikely to fit; this has not been measured.
- **VF:** SAM 3 needs PyTorch ≥ 2.7 and CUDA ≥ 12.6. The Kaggle image used in v2.1 had torch 2.10 / cu128, which meets this.
- **VF:** SAM 3 checkpoints need a Hugging Face access request.

**Contamination risk for external evaluation**
- **VF:** SAMUS trained on BUSI.
- **U:** MedSAM's and MedSAM2's training sets may include public breast-ultrasound data. This has not been verified.
- **Before any foundation model is reported as "zero-shot" on BUSI or BUS-BRA, its training-data list must be checked for both datasets.**

## 2. Breast-ultrasound segmentation: recent work

| Paper | Year / venue | Architecture | Train → test | Protocol | Metric | Reported result | Direct? | Level |
|---|---|---|---|---|---|---|---|---|
| Zhang, Moradi, Saha, "Externally Validated Breast Ultrasound Segmentation via Multi-task Learning with BI-RADS-Consistent Morphological Priors", [arXiv 2511.15968](https://arxiv.org/abs/2511.15968) | arXiv, 2025 (v2 Aug 2026) | EfficientNet-B7 + DeepLabV3+, multi-task, 256 px | 12 directed pairs over BUSI, BrEaST, UDIAT, BUS-BRA | BUSI = 647 images (**normal excluded**); 5-fold StratifiedGroupKFold claimed "patient-level" (method for BUSI not stated) | mean Dice (aggregation unstated) | **BUSI → BUS-BRA: single model 0.809, 5-fold ensemble 0.837.** Same pair, reproduced: USE-MiT 0.790, HA-Net 0.636, Nora (SAM ViT-B) 0.821. Mean over all 12 pairs: 0.764 vs 0.740 single-task baseline | **Closest published comparator: same source and target datasets**, but different BUSI subset, resolution and possibly aggregation | V |
| Schmidt & Overhoff, "PCA for Enhanced Cross-Dataset Generalizability in Breast Ultrasound Tumor Segmentation", [arXiv 2505.23587](https://arxiv.org/abs/2505.23587) | arXiv, 2025 | U-Net (256 px) ± PCA preprocessing | 6 datasets, each tested on the other 5 (includes BUSI and BUS-BRA) | 70/10/20 random split; normal images excluded | Dice, recall | All 30 pairs: Dice 0.59 → 0.64 with PCA, **p = 0.16**. Significant only in a subset selected on the baseline outcome | Contextual | V |
| Diptho et al., "Cross-Dataset Evaluation of the Lightweight YOLO Family for Breast Ultrasound Lesion Segmentation", *NDT* 4(3):28, [doi 10.3390/ndt4030028](https://doi.org/10.3390/ndt4030028) | 2026, MDPI | YOLOv8n / 11n,s / 26n,s instance segmentation | BUS-BRA → BUS-UCLM | patient-grouped 80/10/10; only the 264 lesion frames of BUS-UCLM | matched Dice (IoU ≥ 0.5) vs detection-adjusted Dice | external matched Dice 0.861–0.875, but **detection-adjusted Dice 0.516** (internal 0.755) | Contextual. Its matched-vs-adjusted distinction supports reporting both | V |
| Rahman, "HyFormer-Net", [arXiv 2511.01013](https://arxiv.org/abs/2511.01013) | arXiv, 2025 | EfficientNet-B3 + Swin dual encoder | BUSI (80/10/10, image-level, normals included) → BUS-UCLM | — | Dice | BUSI 0.761 ± 0.072; **zero-shot BUS-UCLM 0.058** | Contextual; venue unresolved and text/tables inconsistent | V |
| Lin et al., SAMUS, [arXiv 2309.06824](https://arxiv.org/abs/2309.06824) | MICCAI 2024 | SAM + adapters + CNN branch | US30K (includes BUSI 7:1:2) | BUSI is **seen** | Dice % | BUSI: SAM 54.01, MedSAM 77.75, SAMUS 84.54 (85.77 in another table: internal inconsistency). Unseen UDIAT: SAM 49.18, MedSAM 61.49, SAMUS 78.06 | Contextual | V |
| Liu et al., MedSAM3, [arXiv 2511.19046](https://arxiv.org/abs/2511.19046) | arXiv, 2025/26 | SAM 3 fine-tuned; MLLM agent | BUSI (80/20 if no official split) | split not described for BUSI | "Dice" | BUSI: U-Net 0.7618, MedSAM 0.7514, **SAM 3 text-only 0**, SAM 3 text+image 0.7110, MedSAM-3 text+image 0.7772, agent 0.8064 | Contextual (in-domain, unclear split) | V (part via summary) |
| Musah et al., Monte Carlo dropout and deep ensembles, [arXiv 2508.17768](https://arxiv.org/abs/2508.17768) | 2025 workshop | nnU-Net ResEnc U-Net | BUSI (full and three de-duplicated variants) → Breast-Lesions-USG | 5-fold | Dice | BUSI 5-fold: full 0.7514 vs de-duplicated 0.7144–0.7211. **OOD: 0.4855** | Contextual. Independently shows that BUSI duplicates inflate in-domain Dice by ~3 pp | V |
| Gómez-Flores et al., BUS-BRA dataset, *Med. Phys.* 51:3110–3123 (2024), doi 10.1002/mp.16812 | 2024 | dataset | — | — | — | 1,875 images, 1,064 patients (counts VF from local `bus_data.csv`) | — | V (local CSV) |
| Al-Dhabyani et al., BUSI dataset, *Data in Brief* 28:104863 (2020) | 2020 | dataset | — | — | — | 780 images | — | V |
| Pawłowska, Karwat, Żołek, letter on BUSI duplicates and mask errors, *Data in Brief* 48 (2023) | 2023 | — | — | — | — | full text blocked (reCAPTCHA) | — | U |
| "From SAM 1 to SAM 3: Benchmarking Zero-Shot Cross-Domain Medical Image Segmentation", *Expert Systems* (2026), [doi 10.1111/exsy.70383](https://onlinelibrary.wiley.com/doi/10.1111/exsy.70383) | 2026 | SAM 1/2/3 | includes BUSI | — | — | snippet: SAM 3 ≈ 49.8% on BUSI | — | **U (HTTP 403)** |
| Scientific Reports 2026, "Boundary-interior ratio…CNN and mamba-based breast ultrasound segmentation" | 2026 | CNN / Mamba | — | — | — | not read | — | **U (login redirect)** |
| CMT-BUSNet, *Diagnostics* 16(8):1203 (2026) | 2026 | hybrid | BUS-BRA → BUSI | 5 models | — | not read | — | U (snippet only) |

## 3. MoE in medical segmentation (novelty check)

| Paper | Year | MoE placement / routing | Data | Ultrasound? | Dense matched control? | Level |
|---|---|---|---|---|---|---|
| Jiang & Shen, M⁴oE, [arXiv 2405.09446](https://arxiv.org/abs/2405.09446) | 2024 | SwinUNet with modality-specific experts plus a gating network | FLARE22, AMOS22, ATLAS23 | no | no | V-abs |
| Płotka et al., Swin SMT, [arXiv 2407.07514](https://arxiv.org/abs/2407.07514) | MICCAI 2024 | Swin UNETR + Soft MoE | TotalSegmentator-V2 CT | no | not stated | V-abs |
| Płotka et al., HoME, [arXiv 2507.06363](https://arxiv.org/abs/2507.06363) | NeurIPS 2025 | hierarchical Soft MoE on Mamba | 3D modalities | no | not stated | V-abs |
| Rezvani et al., MoME, [arXiv 2510.26996](https://arxiv.org/abs/2510.26996) | 2025 | vision-language expert selection | 10 CT datasets | no | not stated | V-abs |

**INT:**
- "MoE in Swin blocks for medical segmentation" is **not novel** as an architecture idea. M⁴oE is close to it.
- A limited search found no MoE study of breast-ultrasound **segmentation** with a capacity-matched dense control under external testing. This is "not found", not "does not exist".
- The search found MoE work for BUS *classification* and *detection*, but only as snippets (U).

## 4. What this means for our results

1. **Our absolute BUSI → BUS-BRA performance is well below the closest published comparator.**
   - Our best BUS-BRA Dice is Swin's 0.692 (per-image, native resolution). Zhang et al. report 0.809 (single model) for the same dataset pair. ResNet-50 U-Net is at 0.576.
   - The protocols differ: normal images excluded, 256 px, EfficientNet-B7 DeepLabV3+, possibly a different Dice aggregation.
   - **INT:** the 12 pp gap is too large to dismiss. It suggests our shared training recipe, the 224 px input or the architectures are under-performing. Architecture rankings from a weak pipeline may not transfer to a strong one.
   - **HYP:** a DeepLabV3+ or nnU-Net-style baseline under our protocol would narrow or reverse the "Swin > CNN" gap.
2. **"Transformer > CNN" is not supported by the literature as a general rule.** One snippet reports U-Net as the best cross-site model across three external sets (U; source not confirmed). Zhang et al.'s best pair model is a CNN.
3. **Foundation-model baselines are standard in this literature.** MedSAM with a box prompt, SAM ViT-B variants and SAM 3 appear in all recent comparisons. Their absence from our work is the largest gap relative to the field.
4. **Duplicate handling matters.** Musah et al. independently show BUSI de-duplication lowers 5-fold Dice by about 3 pp.

## 5. Baselines worth reproducing under our protocol

| Priority | Baseline | Why | Cost | Notes |
|---|---|---|---|---|
| 1 | MedSAM, box prompt (GT-derived box) | Standard medical foundation-model reference; Apache-2.0; small | no training; < 1 GPU-h | A box from the GT is an **oracle prompt**: report it separately from fully automatic models |
| 2 | SAM 2.1 (small), box prompt, then adapter fine-tuning | Newer SAM; Apache-2.0; T4-sized | 1–3 GPU-h | |
| 3 | SAM 3 / 3.1, text + box prompts, zero-shot | The supervisor's "SAM version 3"; MedSAM3 reports text-only Dice 0 on BUSI | ~1 GPU-h inference | Gated access; SAM License |
| 4 | DeepLabV3+ with a pretrained CNN encoder (or nnU-Net 2D) | Strongest published BUSI → BUS-BRA single-model family (0.809); anchors the pipeline's absolute accuracy | 3–6 GPU-h | Shows whether our recipe is competitive |

## Sources

[SAM 3 arXiv](https://arxiv.org/abs/2511.16719) · [SAM 3 repo](https://github.com/facebookresearch/sam3) · [SAM 3 licence](https://github.com/facebookresearch/sam3/blob/main/LICENSE) · [SAM 2 arXiv](https://arxiv.org/abs/2408.00714) · [SAM 2 repo](https://github.com/facebookresearch/sam2) · [SAM arXiv](https://arxiv.org/abs/2304.02643) · [SAM repo](https://github.com/facebookresearch/segment-anything) · [MedSAM repo](https://github.com/bowang-lab/MedSAM) · [MedSAM paper](https://www.nature.com/articles/s41467-024-44824-z) · [MedSAM2 arXiv](https://arxiv.org/abs/2504.03600) · [MedSAM2 repo](https://github.com/bowang-lab/MedSAM2) · [MedSAM3 arXiv](https://arxiv.org/abs/2511.19046) · [SAMUS arXiv](https://arxiv.org/abs/2309.06824) · [Zhang et al.](https://arxiv.org/abs/2511.15968) · [Schmidt & Overhoff](https://arxiv.org/abs/2505.23587) · [Diptho et al.](https://doi.org/10.3390/ndt4030028) · [HyFormer-Net](https://arxiv.org/abs/2511.01013) · [Musah et al.](https://arxiv.org/abs/2508.17768) · [SAM 1→3 benchmark (unread)](https://onlinelibrary.wiley.com/doi/10.1111/exsy.70383) · [Sci Rep 2026 (unread)](https://www.nature.com/articles/s41598-026-68828-5) · [CMT-BUSNet (unread)](https://www.mdpi.com/2075-4418/16/8/1203) · [M⁴oE](https://arxiv.org/abs/2405.09446) · [Swin SMT](https://arxiv.org/abs/2407.07514) · [HoME](https://arxiv.org/abs/2507.06363) · [MoME](https://arxiv.org/abs/2510.26996) · [BUSI article](https://pmc.ncbi.nlm.nih.gov/articles/PMC6906728/)
