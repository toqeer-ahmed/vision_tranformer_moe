# SAM family for breast-ultrasound segmentation — literature review 2024–2026

Date: 2026-12-12. Only sources whose text or abstract was actually read during this project are summarised. Items that could not be opened are listed in §5 and are **not** used as evidence. Numbers are as reported by the authors. **They are not comparable with each other or with ours unless the protocol matches**, and it rarely does (different BUSI subsets, image sizes, Dice aggregation, oracle vs automatic prompts).

## 1. Foundation models (primary sources)

| Work | What matters for this study |
|---|---|
| **SAM**, Kirillov et al., arXiv 2304.02643 (ICCV 2023) | Promptable segmentation (points, box, mask) and an automatic mask generator. Trained on SA-1B (11 M natural images). Medical performance is known to depend strongly on the prompt. |
| **MedSAM**, Ma et al., *Nat. Commun.* 15:654 (2024); repo bowang-lab/MedSAM | SAM ViT-B fully fine-tuned on large-scale medical image–mask pairs. **Box prompt only.** It is the standard "medical SAM" baseline. The paper text was not readable (login redirect), so its training-set composition, including any ultrasound sets that overlap BUSI, is unverified. |
| **SAM 2**, Ravi et al., arXiv 2408.00714; SAM 2.1 checkpoints | Hiera encoder (38.9 M–224.4 M). Image and video. Apache-2.0. Fine-tuning code is released. |
| **SAM 3**, Carion et al., arXiv 2511.16719 (Nov 2025); SAM 3.1 (Mar 2026) | "Promptable concept segmentation": a text noun phrase or exemplar returns all instances. 848 M parameters. SAM License. Gated weights. 3.1 adds video object multiplexing only. |
| **MedSAM2**, arXiv 2504.03600 | 3D/video medical SAM 2 derivative. Apache-2.0 code. Not used here (2D only). |

## 2. SAM-family models evaluated on breast ultrasound

| Work | Setting | Reported BUSI results | Caveats for comparison |
|---|---|---|---|
| **MedSAM-3**, arXiv 2511.19046 (2025) | Text-promptable medical SAM 3 derivative, with an agent variant | U-Net 0.7618; MedSAM 0.7514; **SAM 3 text-only 0**; SAM 3 text + image 0.7110; MedSAM-3 text + image 0.7772; agent 0.8064 | "SAM 3 text-only = 0" is direct evidence that **plain-text SAM 3 may fail on BUSI**. Our Exp 2 tests exactly this with pre-declared prompts. The BUSI subset and split are as defined by the authors. |
| **SAMUS** (ultrasound SAM adaptation, trained on US30K) | Box/point-prompted, ultrasound-adapted | SAM 54.01; MedSAM 77.75; SAMUS 84.54 (BUSI). UDIAT: SAM 49.18, MedSAM 61.49. | **US30K contains BUSI (7:1:2 split)**: contaminated for any BUSI evaluation. It is cited only to show the size of the oracle-prompt gap between SAM and MedSAM. |
| **Zhang, Moradi, Saha**, arXiv 2511.15968 (2025) | Supervised BUSI → BUS-BRA cross-dataset. EfficientNet-B7 + DeepLabV3+. | BUSI→BUS-BRA Dice: single model 0.809, ensemble 0.837. Nora (SAM ViT-B based) reproduced at 0.821. USE-MiT 0.790. HA-Net 0.636. | They used 647 BUSI images (**normals excluded**) at 256 px, and the Dice aggregation is not stated. This is the closest published external-validation comparator to our 69.2 (v2.1 Swin) and shows that our baselines are **well below** the 2025 state of the art for this transfer. |
| **Schmidt & Overhoff**, arXiv 2505.23587 (2025) | Breast-ultrasound segmentation study, identified in the credibility audit's literature search | not re-read for this review | Details not re-verified here, so no numbers are cited. |
| **Diptho et al.**, *NDT* 4(3):28 (2026), doi 10.3390/ndt4030028 | Breast-ultrasound segmentation, identified in the credibility audit's literature search | not re-read for this review | Details not re-verified here, so no numbers are cited. |

## 3. Generalisation and data-quality evidence relevant to BUSI/BUS-BRA

| Work | Finding |
|---|---|
| **Musah et al.**, arXiv 2508.17768 | De-duplicating BUSI lowers Dice by about 3 points. Out-of-distribution Dice about 0.49. This supports our near-duplicate grouping and warns against undeduplicated BUSI numbers. |
| **HyFormer-Net**, arXiv 2511.01013 | Zero-shot transfer to BUS-UCLM: Dice 0.058. Cross-dataset collapse of supervised models is real and large. |

## 4. Mixture-of-experts context (for the project's MoE line)

M4oE (arXiv 2405.09446), Swin SMT (2407.07514), HoME (2507.06363) and MoME (2510.26996) are MoE segmentation and foundation models. **None targets breast-ultrasound lesion segmentation.** This is consistent with the credibility audit's finding that the MoE contribution is at most "potential" and that the v2.1 MoE ≈ Swin.

## 5. What the literature implies for this study

1. **Oracle box prompting inflates SAM-family numbers.** Most SAM-for-ultrasound papers report box- or point-prompted results. Our Exp 1 is labelled as oracle and kept apart from automatic results. The box-fill references quantify how much of the score is the box itself.
2. **Zero-shot automatic SAM is expected to be weak** (MedSAM-3 reports 0 for SAM 3 text-only on BUSI). Exp 2 measures this rather than assuming it. A negative result is a result.
3. **The realistic route is Exp 3** (detector/segmenter → box → SAM). It is the comparison that can honestly be set against supervised baselines.
4. **State of the art for BUSI→BUS-BRA is about 0.81–0.84 Dice** (Zhang et al.), with a different protocol. Our v2.1 baselines (0.58–0.69) are far below it. Any SAM gain must be judged against that gap and not only against our own baselines.
5. **Contamination:** SAMUS (US30K ⊃ BUSI) is unusable for BUSI. MedSAM's training composition is unverified. Both are reported as limitations, not ignored.

## 6. Sources not read (not used as evidence)

- *Expert Systems* (Wiley) exsy.70383: HTTP 403.
- *Scientific Reports* s41598-026-68828-5: login redirect.
- CMT-BUSNet: search snippet only.
- MedSAM *Nature Communications* full text: login redirect (repository read instead).
