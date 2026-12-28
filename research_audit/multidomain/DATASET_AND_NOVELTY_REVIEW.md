# Dataset and novelty review — 28 December 2026

**Project:** Breast-ultrasound segmentation / Toqeer Ahmed, GIKI  
**Purpose:** select a genuinely new external cohort and a testable, modest research hypothesis rather than add another architecture. This is a targeted literature scan, not a systematic review or proof of originality. Paper abstracts/available full text and author data records were checked; none of the cited methods has been reimplemented in this phase.

## Dataset decision

All four previous datasets (BUSI, BUS-BRA, BrEaST and BUS-UCLM) have been inspected in multiple protocols. They are **development only**; use out-of-fold BUSI predictions and frozen external predictions for meta-model learning, not as new confirmation. BUS-UCLM is especially valuable because its release has normal frames, but our retained 670 images represent only 37 patient studies; 410 normal frames are not 410 independent normal patients. BUSI duplicate clusters are not verified patient IDs. Previous hash screening flagged two BUSI/UCLM pairs; the new runner screens every pair of development domains and excludes linked groups.

| Candidate | Public evidence and suitability | Decision |
|---|---|---|
| **OASBUD** (Poland, 2017) | Author Zenodo release: 100 lesions (52 malignant, 48 benign) from 78 women, two orthogonal RF/ROI scans per lesion (200 images); 296.8 MB, MD5 published, CC BY-NC 4.0. RF-to-B-mode conversion is necessary and adds a reconstruction-domain shift. BrEaST was collected 2019–2022, after the OASBUD publication; shared country/research context still warrants duplicate screening and provenance review. All cases have lesions. | **Automatic primary new lesion-only validation**, grouped by published patient ID, further linked by duplicate screen; no normal specificity. Confirm research-use licence. |
| **BUSI_WHU** (Wuhan, China, 2023) | Original Wuhan Renmin Hospital collection 2020–2022, 927 images with lesions and segmentation task; CC BY 4.0. Distinct site, attractive larger practical B-mode comparator, but public landing record does not establish patient-ID availability or exact mask archive schema. | Strong next candidate after obtaining case grouping and validating original file pairing; not silently downloaded from third-party repacks. |
| **BUS_UC** (2023) | 811 lesion images taken from UltrasoundCases.info and annotated for segmentation; CC BY 4.0 on author Mendeley record. Web-source provenance/patient grouping unclear; derivative images may overlap other datasets. | Secondary sensitivity study only after overlap and source-rights review, not a clean independent hospital cohort. |
| **UDIAT** | 163 B-mode lesion images in dataset B; author access page; access conditions and patient mapping need verification. | Request author access; lesion-only backup. |
| **QAMEBI / BUID** | Original article for 232 annotated breast lesions (109 benign, 123 malignant); separate scanner/source. Access and licence details need confirmation at author site. | Secondary B-mode validation if verified. |
| **BUS-Large** | KTH July 2026 dataset record says it harmonizes 21 public datasets; files are restricted and large. Existing cohorts may already be constituents. | Not an independent dataset as a whole; obtain access and origin-level manifest, split by original site, screen duplicates; potentially best long-term route to normal-inclusive evidence if a new constituent has sufficient normal patients. |
| **BUS-UCLM, BrEaST** | Original public data descriptors; UCLM v3 contains 683 images from 38 patients (419 normal), BrEaST 256 patients including 4 normals in our normalized release. | Already used. Cannot be held out now as confirmation. |
| **New normal-inclusive cohort** | No additional openly downloadable 2-D annotated normal + lesion cohort with verified case identifiers and unambiguous independent provenance found in this targeted scan. | **Still required** for confirmatory specificity/normal-risk claims. Request a disjoint hospital cohort, or verify a new BUS-Large constituent. The runner accepts an approved case-level manifest, with explicit normal masks, before scoring. Do not substitute unannotated images. |

Primary sources:
- OASBUD data and checksum/licence: https://zenodo.org/records/545928 ; paper https://doi.org/10.1002/mp.12538 ; RF preprocessing using envelope/log compression https://doi.org/10.3390/app10061900 .
- BUSI_WHU: https://data.mendeley.com/datasets/k6cpmwybk3/1 .
- BUS_UC: https://data.mendeley.com/datasets/3ksd7w7jkx/1 .
- UDIAT and original-source catalogue: https://github.com/NKI-MedTech-AI/breast-ultrasound-openhub ; https://helward.mmu.ac.uk/STAFF/m.yap/dataset.php .
- BUID original article: https://doi.org/10.1016/j.compbiomed.2022.106438 .
- BUS-Large author data record: https://datarepository.kth.se/records/frfd6-ymw69 .
- UCLM: https://data.mendeley.com/datasets/7fvgj4jsp7/3 ; https://doi.org/10.1038/s41597-025-04562-3 .
- BrEaST: https://doi.org/10.1038/s41597-024-02984-z .

## What prior literature already does

| Work | Relevant approach | Implication for this study |
|---|---|---|
| Yin et al., APG-SAM, *Expert Systems with Applications* 2025, https://doi.org/10.1016/j.eswa.2025.127048 | Automated prompt generation and boundary-focused optimization on three BUS datasets. | Automatic SAM boxes and improving borders are not novel by themselves. |
| Musah et al., 2025 preprint, https://arxiv.org/abs/2508.17768 | BUSI duplicate cleanup, Deep Ensembles / MC dropout, cross-domain uncertainty and reliability. | Duplicate screening and out-of-distribution uncertainty analysis are established. |
| Zhang et al., ICCVW 2025, https://doi.org/10.1109/ICCVW69036.2025.00138 | Auto-prompted SAM uncertainty and rectification for organs; quality control. | Uncertainty-aware selective refinement is also not a first. |
| FA-SAM, 2025 preprint, https://arxiv.org/abs/2507.17281 | Automatic prompts with uncertainty modeling and single-source medical domain generalization. | Need compare conceptually and decline unsupported first-ever claims. |
| Zhu et al., AutoPromptSeg, *Computerized Medical Imaging and Graphics* 2026, https://doi.org/10.1016/j.compmedimag.2026.102708 | Automated uncertainty prompts in semi-supervised 3D medical segmentation. | Related but different training regime and anatomical tasks. |
| UC-TTA, IEEE 2026, https://ieeexplore.ieee.org/abstract/document/11691797 | Source-validation uncertainty-calibrated test-time adaptation for cross-dataset BUS. | Most directly relevant for calibration; ours explicitly freezes candidate models and does not adapt on test. |
| Golnari et al., Dec 2026 preprint, https://arxiv.org/abs/2612.15184 | Leave-one-domain-out seven-dataset few-shot BUS study, probabilistic uncertainty and referral. | Multi-domain design and uncertainty-guided review already exist; do not claim those alone. |
| *Uncertainty as risk*, *Medical Image Analysis*, 2026, https://www.sciencedirect.com/science/article/pii/S1361841526003609 | Error-aligned uncertainty calibration for segmentation quality control. | Explicitly establish what the proposed calibrated mask-level risk adds relative to simple probability baselines. |

Also review the foundational source papers for SAM (https://arxiv.org/abs/2304.02643), SAM2 (https://arxiv.org/abs/2408.00714), MedSAM (https://github.com/bowang-lab/MedSAM) and SAM3 (https://arxiv.org/abs/2511.16719). They serve different prompting tasks; no comparison of GT boxes to automatic prompts as if equally automatic. Training-image exposure of foundation models remains unknown from public evidence; independent from this project does not guarantee pretraining non-exposure. No literature metrics are directly compared as identical experiments without matching splits, image/mask processing, and prompts.

## Candidate contribution / falsifiable novelty

**Research question:** Does patient-/domain-balanced learning of candidate mask quality and normal-inclusive failure risk, on multi-domain *development predictions*, provide more dependable out-of-domain **calibrated mask-level failure assessment** than the same model fit exclusively to BUSI, and can it improve automatic mask choice without degrading overlap detection or increasing normal false positives?

The contributed protocol separates automatic segmentation, optional corrective mask selection, presence confidence, destructive suppression and review/referral. The primary calibration comparison scores the **identical fixed consistency mask**, not different selected masks. A second, non-destructive quality selector tests Dice gain against the locked simple heuristic. A separately flagged optional gate tests normal FPs, never disguising erased lesions as reviewed/correct. Split groups into fit, probability calibration and threshold selection before fitting, domain/patient/scan weighting, leave-one-development-domain-out stress tests, then freeze and evaluate at the newly reserved source. Differences from existing work are the combined experimental question and explicit normal-scan failure endpoints; not invention of ridge/logistic/Platt scaling, SAM, uncertainty, or multi-domain validation.

This is a **candidate**, not a claim of method novelty. Existing results are unfavorable for learned selection. If the locked new validation does not show a useful calibration advantage, report the null result; a rigorously executed multi-dataset comparative study may be a better paper. If it does, confirm normal-rich performance externally and compare strong state-of-the-art automatic prompting methods under matched data/compute before Q1 submission. Check precise journal scope and reporting standards (CLAIM / TRIPOD+AI where appropriate) with the supervisor.
