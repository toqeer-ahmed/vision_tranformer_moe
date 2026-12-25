"""One row per cohort and method. Repeated predictions are paired within each scan."""

import math
from collections import defaultdict
from statistics import mean

import numpy as np

from sam_research import report


def interval(groups):
    """Equal patient weight, with all repeated views and generators kept together."""
    values = np.array([mean(groups[c]) for c in sorted(groups)])
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(2026)
    means = [rng.choice(values, size=(100, len(values))).mean(1) for _ in range(50)]
    return np.quantile(np.concatenate(means), [0.025, 0.975]).tolist()


def comparison(ds, method, paired, full=True, omit=()):
    # Each tuple contains a fold's validated predictions and generator results.
    grouped = defaultdict(list)
    for pred, ref in paired:
        for key, row in pred.items():
            if row["patient_id"] not in omit:
                grouped[key].append((row, ref[key]))
    data = defaultdict(list)
    patients = defaultdict(lambda: defaultdict(list))
    for pairs in grouped.values():
        row = pairs[0][0]
        metrics = (
            ("dice", "iou", "recall", "detected_iou50", "empty_pred")
            if row["gt_area"]
            else ("fp_any", "fp_gt1pct")
        )
        for key in metrics:
            val = 100 * mean(float(x[key]) for x, _ in pairs)
            delta = 100 * mean(float(x[key]) - float(y[key]) for x, y in pairs)
            data[key].append(val)
            data["delta_" + key].append(delta)
            patients[key][row["patient_id"]].append(val)
            patients["delta_" + key][row["patient_id"]].append(delta)

    def avg(xs):
        return mean(xs) if xs else None

    out = dict(
        dataset=ds,
        model=method,
        images=len(grouped),
        lesion_n=len(data["dice"]),
        normal_n=len(data["fp_any"]),
        lesion_dice_pct=avg(data["dice"]),
        dice_change_pp=avg(data["delta_dice"]),
        lesion_iou_pct=avg(data["iou"]),
        recall_pct=avg(data["recall"]),
        detection_iou50_pct=avg(data["detected_iou50"]),
        missed_empty_pct=avg(data["empty_pred"]),
        normal_fp_pct=avg(data["fp_any"]),
        normal_fp_gt1pct_pct=avg(data["fp_gt1pct"]),
    )
    for metric in ("dice", "fp_any", "fp_gt1pct"):
        key = "case_" + metric
        change = patients["delta_" + metric]
        available = ds != "busi" and bool(change)
        out[key + "_n"] = len(change) if available else None
        out[key + "_pct"] = avg([mean(v) for v in patients[metric].values()]) if available else None
        out[key + "_change_pp"] = avg([mean(v) for v in change.values()]) if available else None
        # No interval for BUSI (unknown patients), the four BrEaST normal cases, or smoke.
        lo, hi = (
            interval(change)
            if available and full and len(change) >= 10 and method != "swin"
            else (None, None)
        )
        out[key + "_change_lo_pp"], out[key + "_change_hi_pp"] = lo, hi
    return out


def write_comparison(out, manifest, comparisons, sensitivity):
    report.write_rows(comparisons, str(out / "comparison.csv"))
    if sensitivity:
        report.write_rows(sensitivity, str(out / "sensitivity_overlap_excluded.csv"))

    def fmt(val):
        return "—" if val is None or not math.isfinite(val) else f"{val:.2f}"

    text = [
        "# Swin and predicted-box refinement",
        "",
        "**" + manifest["scope"] + "**",
        "",
        "Scores are percentages. Change is method minus Swin in percentage points. "
        "Each image contributes once after averaging its fold predictions. Higher Dice and lower false positive rates are better.",
        "",
        "| Dataset | Method | Lesion scans | Dice | Change | IoU | Normal scans | Any FP | FP >1% area |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comparisons:
        text.append(
            f"| {r['dataset']} | {r['model']} | {r['lesion_n']} | {fmt(r['lesion_dice_pct'])} | "
            f"{fmt(r['dice_change_pp'])} | {fmt(r['lesion_iou_pct'])} | {r['normal_n']} | "
            f"{fmt(r['normal_fp_pct'])} | {fmt(r['normal_fp_gt1pct_pct'])} |"
        )
    text.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Lesion scores include missed lesions. The normal endpoint counts images with false positive pixels. A dash means unavailable.",
            "- comparison.csv also weights patients equally after averaging their images. Paired 95% percentile intervals use 5,000 patient resamples, conditional on the trained folds. They omit groups with fewer than ten patients. BUSI has no patient IDs.",
            "- Read the rectangle and ellipse rows alongside SAM. They test what a box alone can do. Ground-truth prompts appear only in separate assisted tables. Their normal-image scores have no diagnostic interpretation.",
            "- BUS-BRA has been examined before. Its legacy statistical file is exploratory. External intervals are descriptive and do not establish significance across multiple comparisons, training seeds or sites.",
            "- BUS-UCLM excludes one study with mismatched dimensions. See manifest.json for the selection rule. The sensitivity CSV, when present, removes whole cases with any flagged BUSI similarity. A flag does not establish duplication.",
            "- Screened BUSI groups require independent human review. Foundation-model training exposure remains unverified. Do not interpret this run as clinical validation.",
            "",
        ]
    )
    (out / "RESULTS.md").write_text("\n".join(text), encoding="utf-8")
