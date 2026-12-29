# Independent detector validation: preparation (not run)

## Why the notebook does not automatically download a new "test" cohort

The already used BUSI, BUS-BRA, BrEaST, BUS-UCLM, OASBUD and BUSI-WHU cannot be used as untouched evidence. Public BUS-UCLM has 683 images but only 38 original patients; the exact screened roster has 581 scans. BrEaST is normal-sparse. BUS-BRA, OASBUD and WHU are lesion-only. The 2026 source-confounding study documents precisely this design problem: [Abdikenov et al. (2026), Information 17(10), 954](https://doi.org/10.3390/info17100954). Relevant original sources: [BUS-UCLM](https://doi.org/10.1038/s41597-025-04562-3), [BrEaST](https://doi.org/10.1038/s41597-024-02984-z), [BUS-BRA](https://doi.org/10.1002/mp.16812). The limited search did not verify a further fresh normal-inclusive patient-linked B-mode cohort with suitable labels, sufficient patient counts and reusable terms. Do not manufacture normal images from benign tumors or empty annotation files; do not mix mirrors or previously seen datasets and label them new.

Request a properly authorized retrospective cohort from a different clinical site or identify a genuinely new public release with sufficient patient IDs and adjudicated lesion-absent images. A documented sample-size/power calculation and approved data-use/research conditions are required. Twenty independent linked groups per class is strictly an engineering lower bound for conditional bootstrap availability, **not** a clinically adequate sample size. Healthy-image selection and healthy-patient selection are different; record sampling design.

## Run development first (no cohort needed)

The default notebook runs smoke and full development. Return the ZIP even if the engineering gate failed. It records the frozen `policy_seal.json` SHA and gate status. Independent evaluation will not be run when the gate fails.

## Private manifest format

On the remote machine create `~/breast_us/independent_lesion_presence/manifest.json` only after approval. Copy the **example** JSON in this directory and complete legitimate details. No placeholders or untrue attestations. The exact `locked_policy_seal_sha256` printed by the notebook binds this assessment to the frozen policies. The CSV path is relative to the manifest; image and mask paths are relative to the CSV (absolute paths also supported). Keep all files outside Git. CSV header:

```csv
image_id,case_id,image_path,mask_path,label
```

Each unique image_id identifies a de-identified B-mode scan, case_id is a stable patient ID spanning all views, label exactly normal or lesion, mask a native-resolution 0/255 PNG. Normal masks must be truly zero, lesion masks truly positive, with independently established reference status. Both classes must be present in enough patients and remaining linked groups *after* overlap screening. Any views of a lesion patient labelled normal still belong to that patient, not a healthy patient.

The code checks all required fields and masks, uses original cached OASBUD and pinned WHU releases only to screen for overlap alongside the full four public cohorts, then excludes whole linked groups with candidate overlap. Original OASBUD research-use terms must be acknowledged; retain previous caches. The screen detects exact grayscale pixels and approximate dHash/correlation matches; not proof against recrops or unseen pretraining exposure. The user must approve and review difficult links before publication. The model consumes only RGB derived from grayscale image pixels. Labels/masks are not inference features. The independent study compares all 8 frozen arms descriptively; fused robust is primary. Patient max score and any-lesion label reflect only included views, not diagnosis. Report sampled prevalence, calibration, patient/group-aware uncertainty and actual source characteristics.

By default the independent ZIP only includes aggregates; set allow_pseudonymous_export true **only** if explicitly allowed. Keep the private scores, identifiers, source files and masks on the secure machine. The new ZIP tests independent *detection* only. Independent segmentation gating with generated masks must be a separate preregistered step if warranted.

If the notebook completes development before the cohort is available, run the final conditional cell after supplying the manifest (or the printed persistent-terminal command with `--stage independent --authorized-manifest ...`). No need to repeat embeddings or training. Never use external labels to alter an existing frozen threshold or select arms.
