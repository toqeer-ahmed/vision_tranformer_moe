# OASBUD dataset identity correction (protocol multi-domain v1.1)

Date: 2026-12-29 (Pakistan time). Correction before independent outcomes. This is not a new calibration method and changes no development fitting, RF conversion, prompt, target metric or threshold.

## Evidence and failure
The user's remote console reported synthetic smoke passed, all four development datasets verified, all four LODO rounds completed, and a sealed policy SHA-256 of `e9ba428ad39be0a69ad963b9c3e0333eee6b11a520fb6d476a77d9529ec513f2`. The author release was downloaded; the loader then stopped at `len(set(published))==100` before independent overlap screening/inference/evaluation. The download was checked by the existing official-MD5 gate; the actual remote MAT contents have not been inspected here. No independent outcome is available.

The original publication reports **100 lesions from 78 women**, with two orthogonal acquisitions per lesion (200 scans). Its field description identifies Id as the patient identifier. Requiring 100 unique IDs therefore incorrectly assumes one distinct patient per lesion record.

Sources: [author publication and field description](https://doi.org/10.1002/mp.12538); [author Zenodo release](https://zenodo.org/records/545928); [dataset description](https://usinoncology.pl/en/databases).

## Corrected grouping
- Each lesion/view retains a unique filename; no lesion is discarded because its patient ID repeats.
- Read explicit published IDs (never substitute lesion index), normalize Unicode, trim outer whitespace and case-fold. No unverified fuzzy alias reconciliation. Missing/malformed IDs fail explicitly.
- Both views and all lesion records bearing the same normalized ID share one pseudonymous group. The image-overlap screen additionally merges linked groups and excludes every group with detected cross-domain overlap.
- Export only group aliases and aggregate counts/histogram, not original IDs.
- Comparing the count with 78 is a consistency check, not proof of patient identity. If it differs, designate grouped results as provisional/descriptive, omit group-bootstrap limits for both paired segmentation and Brier contrasts, and seek author clarification. No new choice of calibration model, threshold, or prompt is permitted based on this cohort.
- No normal-image false-positive or specificity endpoint is estimable in this lesion-only release.

## Recovery / reproducibility
Use the updated notebook in the existing GPU environment, with its new `multidomain_v1_1` output. Preserve v1 files. Reuse the downloaded checksum-validated datasets, weights and saved checkpoints; no model retraining. Redo smoke and development policy replay. By default, if v1's `full/policy_seal.json` exists, require exact equality against the new seal before any independent scoring. New run plan records the grouping version and prior seal hash. No target tuning. If the policy differs, stop.

All 10 CPU unit tests passed locally, including an actual synthetic 100-record MATLAB round trip with repeated IDs and a test withholding CIs on count disagreement. Real OASBUD normalized-ID count, GPU run and final scores remain unverified until the remote run. Expected return: `~/breast_us/multidomain_v1_1/full/RETURN_multidomain_full.zip`.
