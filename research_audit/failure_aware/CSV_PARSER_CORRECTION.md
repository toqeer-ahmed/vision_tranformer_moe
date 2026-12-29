# Recovery-cache native parser correction — 29 December 2026

## Evidence

The recovery log at frozen commit `3cb05f6d0db7edf1458e5f5d4d9fe71071f11548` shows a reproducible SIGSEGV during `pandas.io.parsers.c_parser_wrapper.read` called by `failure_aware_research/localizer.py:177` (`pd.read_csv(d/"localizer.csv")`). The retry made no progress: 15 trained heads and 893 sealed development recovery bundles both before and after the crash. BUSI has finished (779), BUS-BRA has 114 sealed bundles. The independent cohort has not been evaluated. The stack identifies the failing call; it does not establish the underlying native-library/ABI or hardware cause. No GPU OOM was reported.

## Correction and scientific provenance

- Replace only localizer CSV decoding with standard-library CSV parsing plus explicit numeric/string schema, missing-value handling, and identity validation. No data, training, inference, threshold, split, metric, model or study-arm changes. Standard Python float parsing may differ from the native tokenizer by floating-point rounding; no claim of bitwise-identical decoded floats is made. The original bytes are preserved.
- New run folder: `~/breast_us/failure_aware_v1_parserfix`. Original `failure_aware_v1` remains intact. Verify original plan, successful smoke, runtime, source policy stage, all 15 head seals, and every completed development recovery CSV checksum and roster. Import only validated pre-policy caches; incomplete caches are recomputed. No scan is skipped or supplied a fabricated mask. Copy completion markers last. Existing sealed target caches must match their source.
- New smoke/full plan records the new commit, reader ID, original plan/code/runtime/head seal SHA-256 values, counts per development domain and opaque cache inventory SHA-256. Return ZIP includes `cache_migration.json`; the original frozen plan is never rewritten. Independent scoring remains after the newly sealed development policy.
- The corrected notebook is `RUN_Two_Stage_Failure_Aware_Validation_v3.ipynb`. Run all cells once (no concurrent old process). If the corrected GPU run fails, share the new `failure_aware_v1_parserfix/full.log`. No package upgrades or environment changes are needed.

All 11 failure-aware CPU tests passed, including numeric/NaN reader parity, no pandas read_csv use for the tested cache, invalid header, wrong source settings, checksum corruption, existing seal rejection, and repeated cache copying. Remote GPU replay and completion have not yet been verified.
