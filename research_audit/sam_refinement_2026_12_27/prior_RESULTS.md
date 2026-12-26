# Swin and predicted-box refinement

**BUSI grouped development, BUS-BRA historical, BrEaST and BUS-UCLM external**

Scores are percentages. Change is method minus Swin in percentage points. Each image contributes once after averaging its fold predictions. Higher Dice and lower false positive rates are better.

| Dataset | Method | Lesion scans | Dice | Change | IoU | Normal scans | Any FP | FP >1% area |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| busi | swin | 647 | 71.22 | 0.00 | 59.99 | 133 | 49.62 | 36.09 |
| busi | boxfill_box | 647 | 60.79 | -10.43 | 46.46 | 133 | 49.62 | 43.61 |
| busi | boxfill_ellipse | 647 | 68.05 | -3.17 | 55.50 | 133 | 49.62 | 42.11 |
| busi | sam_vit_h | 647 | 73.92 | 2.69 | 64.06 | 133 | 49.62 | 35.34 |
| busi | medsam_vit_b | 647 | 76.78 | 5.56 | 67.92 | 133 | 49.62 | 35.34 |
| busi | sam2.1_hiera_large | 647 | 73.17 | 1.95 | 63.10 | 133 | 49.62 | 38.35 |
| busbra | swin | 1875 | 69.41 | 0.00 | 57.08 | 0 | — | — |
| busbra | boxfill_box | 1875 | 55.96 | -13.45 | 41.07 | 0 | — | — |
| busbra | boxfill_ellipse | 1875 | 64.07 | -5.34 | 50.32 | 0 | — | — |
| busbra | sam_vit_h | 1875 | 75.30 | 5.89 | 65.82 | 0 | — | — |
| busbra | medsam_vit_b | 1875 | 73.05 | 3.64 | 62.15 | 0 | — | — |
| busbra | sam2.1_hiera_large | 1875 | 74.18 | 4.77 | 63.78 | 0 | — | — |
| breast | swin | 252 | 63.37 | 0.00 | 52.24 | 4 | 65.00 | 35.00 |
| breast | boxfill_box | 252 | 54.86 | -8.51 | 41.44 | 4 | 60.00 | 50.00 |
| breast | boxfill_ellipse | 252 | 60.78 | -2.59 | 48.69 | 4 | 60.00 | 45.00 |
| breast | sam_vit_h | 252 | 68.06 | 4.70 | 58.52 | 4 | 60.00 | 40.00 |
| breast | medsam_vit_b | 252 | 66.62 | 3.25 | 56.73 | 4 | 60.00 | 35.00 |
| breast | sam2.1_hiera_large | 252 | 66.75 | 3.38 | 56.77 | 4 | 60.00 | 40.00 |
| bus_uclm | swin | 260 | 63.74 | 0.00 | 52.36 | 410 | 72.83 | 61.37 |
| bus_uclm | boxfill_box | 260 | 54.56 | -9.19 | 41.23 | 410 | 72.63 | 65.66 |
| bus_uclm | boxfill_ellipse | 260 | 60.61 | -3.14 | 48.42 | 410 | 72.63 | 64.39 |
| bus_uclm | sam_vit_h | 260 | 67.76 | 4.01 | 58.09 | 410 | 72.63 | 61.85 |
| bus_uclm | medsam_vit_b | 260 | 67.04 | 3.30 | 56.87 | 410 | 72.15 | 61.12 |
| bus_uclm | sam2.1_hiera_large | 260 | 67.19 | 3.44 | 56.95 | 410 | 72.63 | 62.78 |

## Interpretation

- Lesion scores include missed lesions. The normal endpoint counts images with false positive pixels. A dash means unavailable.
- comparison.csv also weights patients equally after averaging their images. Paired 95% percentile intervals use 5,000 patient resamples, conditional on the trained folds. They omit groups with fewer than ten patients. BUSI has no patient IDs.
- Read the rectangle and ellipse rows alongside SAM. They test what a box alone can do. Ground-truth prompts appear only in separate assisted tables. Their normal-image scores have no diagnostic interpretation.
- BUS-BRA has been examined before. Its legacy statistical file is exploratory. External intervals are descriptive and do not establish significance across multiple comparisons, training seeds or sites.
- BUS-UCLM excludes one study with mismatched dimensions. See manifest.json for the selection rule. The sensitivity CSV, when present, removes whole cases with any flagged BUSI similarity. A flag does not establish duplication.
- Screened BUSI groups require independent human review. Foundation-model training exposure remains unverified. Do not interpret this run as clinical validation.
