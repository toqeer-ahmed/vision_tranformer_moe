# Implementation verification (29 December 2026)

- Python source compiled; notebook parsed as valid notebook JSON and all five code cells compiled.
- Ten synthetic CPU tests passed in 39.25 s, covering split-role enforcement, mixed-domain restriction, probability calibration, threshold guardrails, a constant-score no-action fallback, absent classes, unequal group sizes, paired confusion counts, manifest checks, immutable locks/ZIP checks, and all five end-to-end synthetic evaluation scenarios. Synthetic scores are not scientific findings.
- The exact audited parent ZIP was materialized privately and SHA-256 and every member checksum were verified by the new loader. It recovered 3,483 image IDs and 85,794 repeated mask prediction pairs. Actual group roles from the parent were reproduced:

| Evaluation | Fit scans | Calibration scans | Evaluation scans | Adequately mixed fit domains |
|---|---:|---:|---:|---|
| grouped holdout | 1,734 | 892 | 857 | BUSI, BUS-UCLM |
| LODO BUSI | 1,785 | 919 | 779 | BUS-UCLM only |
| LODO BUS-BRA | 1,082 | 533 | 1,868 | BUSI, BUS-UCLM |
| LODO BrEaST | 2,138 | 1,090 | 255 | BUSI, BUS-UCLM |
| LODO BUS-UCLM | 1,933 | 969 | 581 | BUSI only |

Artificial constant scores were supplied to the mask-calibration routine on the real archived calibration pairs (no actual detector fit). The threshold correctly fell back to zero for all five splits. This is a structural check, not an additional efficacy experiment.

Not performed here: actual verified-image extraction, pretrained GPU forward pass, detector training/evaluation on real image embeddings, independent cohort assessment. Local environment has no torch/torchvision or GPU; the remote notebook's synthetic GPU smoke is mandatory. The existing remote venv and data caches are reused. No raw data, private key, actual new weights, medical images or per-image results have been committed.

The severe normal-class source confounding is empirically visible from the archived partitions: on holdout fit, BUSI has 47 normal-linked groups, BUS-UCLM 15, BrEaST 2, BUS-BRA 0. In BUSI LODO only BUS-UCLM qualifies as a mixed training domain; vice versa for BUS-UCLM LODO. A robust loss cannot recover missing sources and cannot substitute for a genuine independent normal-inclusive cohort.
