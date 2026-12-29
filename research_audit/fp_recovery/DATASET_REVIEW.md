# Dataset search and independent validation plan — 2026-12-29

## Decision
The immediate experiment uses the four existing, already exposed development releases. No verified, newly untouched, publicly obtainable B-mode segmentation cohort with both normal and lesion images, authenticated patient IDs and confirmed research-use terms was identified in the targeted search. This is a search finding, not proof none exists. Do not recycle previously viewed cohorts as confirmatory tests. No extra corpus is automatically downloaded under ambiguous permissions.

| Dataset | Evidence / fit | Decision |
|---|---|---|
| BUSI | 780 images before duplicate exclusions; benign/malignant/normal; source split and grouping limitations already documented. | Reuse exact screened source folds; train new heads only. |
| BUS-BRA | 1,875 images; lesion-only; published patient structure; previous external results seen. | Development transfer and lesion localization; not a specificity test. |
| BrEaST | 256 images/patients, only 4 normal images in release; prior results seen. [Author paper](https://doi.org/10.1038/s41597-024-02984-z). | Development; very small normal denominator; retain descriptive results. |
| BUS-UCLM | 683 images, 38 patients, 419 normal; [author release](https://doi.org/10.17632/7fvgj4jsp7.3). Previously used. Verify version-specific terms before additional redistribution. | Key development specificity cohort; not fresh independent evidence. |
| OASBUD | [Author release](https://doi.org/10.5281/zenodo.545928), RF lesion ROI data, no normal scans, prior test exposed. | Overlap screening only for an optional new cohort; no new tuning/evaluation. |
| BUSI-WHU | [Author-curated release](https://huggingface.co/datasets/huangjin520/busi-whu-seg), 927 lesion scans; original dataset [DOI](https://doi.org/10.17632/k6cpmwybk3.3). Previous test: 923 after screening. Official release includes patient-info spreadsheet; reconciliation is needed. | Exposed; reconcile patient mapping separately, not a new independent test. |
| BUS-UC | [Dataset](https://doi.org/10.17632/3ksd7w7jkx.1), reported 811 lesion images collected from a teaching archive; no verified normal cohort or patient linkage sufficient for this endpoint. | Do not treat as independent specificity validation. |
| UDIAT | [Original paper](https://doi.org/10.1016/j.ultrasmedbio.2018.05.026), 163 lesion scans, access via author request; not a normal-inclusive cohort. | Not auto-downloaded. |
| BUSC | [Data source](https://doi.org/10.17632/vckdnhtw26.1) / literature describes re-annotated lesion images from Rodrigues; potential overlap and not a documented independent normal-inclusive test. | Do not substitute for prospective dataset. Verify release identity before any use. |
| PRECISE-ABreast | [Challenge](https://precise-abreast.grand-challenge.org/), challenge data includes previously published data and private test cases; challenge participation rules restrict public annotated training data. | Contact organizers about separately permissible new normal-inclusive cohort and patient grouping; do not submit our existing public-data model or download automatically. |
| HiSBreast | [Author paper/data](https://doi.org/10.17632/5c723rpwz2.2), 972 images and text/diagnosis information from Vietnam; public description does not establish reference pixel masks and adequate normal subset for this endpoint. | Ask authors for de-identified patient-linked B-mode masks and normal counts; do not assume absence of a mask means normal. |

Sources obtained from author/dataset pages and literature in this targeted review. Counts describe published releases, not independent denominators for our experiment. Dataset access does not certify clinical truth or permission to redistribute images. Existing public archives use unchanged verified download adapters; raw data stays on the remote machine. 

## Preferred data acquisition
Ask Dr Khurram Jadoon to help obtain an authorized, de-identified B-mode cohort from a new hospital or dataset team. Require patient grouping, lesion masks, authentic normal labels (and explicit all-zero normal masks), acquisition provenance, rights/ethics approval and a verified overlap screen. Obtain both classes; estimate the needed patient sample size with the supervisor based on a prespecified FP margin and expected detection gain. The code uses 20 retained groups of each class only as a minimal feasibility condition, **not** a powered clinical sample size.

## Optional manifest (do not create until authorization is real)
The runner automatically finds `~/breast_us/fp_recovery_independent_manifest.json` if it exists **before the first smoke run**. Do not add or change it after the plan is sealed. Default is development-only. A future fresh cohort can instead be handled by a separately frozen prospective run. Required JSON keys:
- dataset (new safe unique identifier), source, license, cohort_provenance (non-identifying descriptions)
- untouched_attestation: true, patient_ids_confirmed: true, permission_confirmed: true
- csv: relative or absolute path to authorized roster; exact header `image_id,case_id,image_path,mask_path,label`. label is `normal` or `lesion`. Masks must be native-size binary 0/255. IDs must be pseudonymous and group by patient.
All paths and files remain private; only de-identified derived results are packaged. The loader checks mask geometry and class consistency for eligibility; inference/action selection uses no reference pixels. Cross-screen uses images only, not masks. The external code runs only if both generators pass the frozen development holdout go/no-go. No fresh data are currently available in this repo.

## Novelty
Automatic detection-to-SAM prompting is not novel by itself (see [APG-SAM](https://doi.org/10.1016/j.eswa.2025.127048) and [SAMUS](https://arxiv.org/abs/2309.06824)). Recent work on normal-class source confounding in breast ultrasound classification highlights why separately evaluating normal FP under domain shift matters; classification is not evidence that our segmentation method works. A distinct empirical question here is whether a spatial localizer can recover missed masks under a fixed, per-domain normal FP constraint, relative to a prior box regressor and simple alternate-model fallback. A credible advantage requires an untouched normal-inclusive test, uncertainty and stronger published comparators. Do not claim Q1 acceptance, clinical safety, equivalence, or novelty based on the notebook design alone.
