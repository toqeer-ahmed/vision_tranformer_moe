# Multi-domain CPU feasibility replay — 28 Dec 2026

This is **new exploratory analysis of the archived predictions**, not a new external cohort or GPU result. Both exact input ZIP SHA-256s and all their member checksums were independently verified; 87,444 paired candidate records remained after removing earlier flagged overlap groups. Reused Swin and DeepLabV3 + original SAM ViT-H outputs. Four held-out-development-domain replays completed. Seven unit tests passed (including synthetic RF conversion and synthetic label-free action freezing/scoring). The CPU test environment differed from the remote historical environment, so the notebook recomputes all policies with remote versions and performs a further cross-development image-screen before freezing; these feasibility values are not the final locked external result.

## Primary calibration feasibility (fixed consistency mask, group-weighted Brier; lower is better)

| Held-out development dataset | Generator | BUSI-only Brier | Other development domains Brier | Δ multi − BUSI |
|---|---|---:|---:|---:|
| BUS-BRA | Swin | 0.1238 | 0.1036 | −0.0202 |
| BUS-BRA | DeepLabV3 | 0.1929 | 0.1348 | −0.0582 |
| BrEaST | Swin | 0.1713 | 0.1520 | −0.0193 |
| BrEaST | DeepLabV3 | 0.2466 | 0.1810 | −0.0656 |
| BUS-UCLM | Swin | 0.2643 | 0.3154 | +0.0512 |
| BUS-UCLM | DeepLabV3 | 0.2404 | 0.3249 | +0.0845 |

In the held-out normal-rich UCLM, Brier improves **on lesion views** (Δ −0.0312 Swin / −0.0483 DeepLabV3) but worsens **on normals** (+0.1076 / +0.1811). This is a major caution: pooling domains is not sufficient for all normal-inclusive shifts. BrEaST's four normal groups also have positive Δ. These observations motivate independent normal-rich patient validation and class-stratified calibration, not a claim of universal improvement. No thresholds altered in response to these values. Bootstrap intervals are conditional on existing fitted generators, not independent training/site variation.

## Secondary mask-choice feasibility (group-weighted lesion Dice %)

| Held-out development cohort | Swin consistency → multi selector | DeepLabV3 consistency → multi selector |
|---|---:|---:|
| BUSI | 75.11 → 75.58 | 75.01 → 76.09 |
| BUS-BRA | 76.24 → 75.98 | 69.23 → 68.10 |
| BrEaST | 67.94 → 67.98 | 58.58 → 58.04 |
| BUS-UCLM | 65.10 → 65.56 | 62.66 → 63.00 |

There is no consistent Dice gain beyond the locked consistency baseline. Retain the prior negative result. This matters for a Q1 paper: the stronger direction is carefully measuring reliability under domain shift, not asserting a new best architecture.

**Pending**: confirm the reserved OASBUD cohort and licence, freeze remote policy and cross-screen, run actual inference and report the predeclared fixed-mask Brier contrast; independently validate normals in a disjoint cohort before claiming normal-specificity benefit. OASBUD contains no normals, so a positive lesion result alone cannot settle the failure found above. Real Zenodo download and GPU inference were not executed locally.
