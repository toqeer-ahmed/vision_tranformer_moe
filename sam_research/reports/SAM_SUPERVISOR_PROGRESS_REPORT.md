# SAM-family study — supervisor progress report

Toqeer Ahmed · 2026-12-12 · status: **implementation complete and tested on CPU. GPU runs not started.**

## 1. What was asked

The request was a systematic evaluation of SAM, MedSAM, SAM 2.1 and SAM 3/3.1 for breast-ultrasound lesion segmentation on BUSI and BUS-BRA. It has three separate experiments: oracle box, automatic, and predicted box. The evaluation must be fair against the protocol v2.1 baselines, with Kaggle T4 only and no fabricated results.

## 2. Done

| Item | Evidence |
|---|---|
| Audit of the existing pipeline; v2.1 baselines verified by recomputation (Swin 69.2 ± 1.8, MoE 68.8 ± 3.7, U-Net 60.3 ± 5.4, AttU 57.7 ± 5.3, R50U 57.6 ± 6.0) | `SAM_RESEARCH_EXISTING_PROJECT_AUDIT.md` |
| Model availability checked against the official repositories | `SAM_MODEL_AVAILABILITY_AND_FEASIBILITY.md` |
| Protocol fixed **before** any SAM run (margins, rule R1, SAM 3 prompts, primary test) | `SAM_EXPERIMENTAL_PROTOCOL.md` |
| `sam_research/` package: four model adapters, prompts, metrics, runner, box generator, reports, statistics, figures | `SAM_IMPLEMENTATION_GUIDE.md` |
| 31 CPU unit tests pass (alignment, box orientation, coordinate transforms, empty masks, metrics = protocol v2, end-to-end pipeline with a fake model) | `sam_research/tests` |
| Box orientation and pairing confirmed on real data: GT-mask boxes match BUS-BRA's own `BBOX` within 1 px for 1,874 of 1,875 images | `results/checks/busbra_bbox_check.json` |
| **Non-learned oracle reference** (filled box / inscribed ellipse), computed on all 2,655 images | `SAM_RESULTS_REPORT.md` §3 |
| Kaggle notebook (pilot → full, resumable, provenance and feasibility logging) | `notebooks/SAM_Family_Kaggle_T4.ipynb` |

## 3. Availability in one line each

- **SAM ViT-B/L/H:** available (Apache-2.0).
- **MedSAM:** available, but the checkpoint is on Google Drive only and must be downloaded manually. It is box-only, so it has no automatic mode.
- **SAM 2.1:** all four sizes available (Apache-2.0).
- **SAM 3:** gated on Hugging Face and needs access. It is runnable on a T4 in principle, but that is unverified.
- **SAM 3.1:** has **no image API** (video only), so it is not evaluated.

## 4. First result (no GPU needed), and why it matters

Filling the **oracle** GT box, with no model at all, gives BUS-BRA lesion Dice **0.82 with a tight box and 0.72 with a 5 % margin**. The ellipse inscribed in the box gives **0.90 and 0.84**. All of these are above every supervised v2.1 baseline (best 0.69), and the ellipse is even above the published supervised BUSI→BUS-BRA result (0.81, a different protocol), because the oracle box already carries the location and size of the lesion. Consequences:
1. A SAM-family model with a GT box **must beat the ellipse reference (0.84 on BUS-BRA at the 5 % margin)**, not 0.69, to show that it adds anything.
2. Oracle-box SAM numbers in the literature are not evidence that SAM beats supervised models.
3. The honest comparison with our baselines is Exp 2 (automatic) and Exp 3 (Swin box → SAM).

## 5. Blockers

1. ~~The leaked GitHub token and SSH key must be revoked before any push.~~ Resolved 2026-12-12: both were revoked and the code is pushed.
2. The MedSAM checkpoint download, SAM 3 Hugging Face access, and recovery of the v2.1 Swin checkpoints from the Kaggle Output (needed for Exp 3).

## 6. Decisions requested

1. Should BUS-BRA become "development-external", with a new, never-inspected external set reserved for confirmation?
2. If the v2.1 checkpoints are lost, should the Swin generator be retrained (not bit-identical), or Exp 3 dropped on BUSI?
3. Fine-tuning scope: decoder-only / LoRA for MedSAM, SAM ViT-B and SAM 2.1-small on BUSI training folds (feasible on a T4) — yes or no? This needs a protocol amendment first.
4. Is per-fold BUSI reporting for zero-shot models acceptable as the comparison format?
5. **Exp 2 scope (amended after the pilot):** Exp 2 at all 7 sizes needs about 32 T4-hours, above the weekly quota. Adopted: full-size Exp 2 for SAM ViT-H and SAM 2.1-L only. The other sizes come from the 20 + 20-image pilot and are labelled exploratory. Acceptable?

## 7. Next

Pilot done 2026-12-13 (38 min, no failures, two bugs fixed; `SAM_RESULTS_REPORT.md` §4). Next: the full matrix in 3 sessions (≈ 19 T4-hours), then results, failure analysis and the primary test (Exp 3 vs Swin alone, 4 models, Holm). **No claim that any SAM model is better than the baselines will be made before that test.**
