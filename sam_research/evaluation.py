"""One evaluation implementation for every model and prompting condition.

Per-image metrics come from protocol_v2.metrics.per_image_metrics (same conventions as the
v2.1 baselines) and are extended here with specificity, pixel accuracy, IoU>=0.5 detection
and area-thresholded false positives. Empty-mask handling (documented, never silent):

* lesion image, empty prediction : Dice = IoU = 0, recall = 0, precision = NaN, HD95 = NaN
* normal image, empty prediction : Dice = IoU = 1 (correct rejection), FP image = 0
* normal image, any prediction   : Dice = IoU = 0, FP image = 1 (also >1% rule reported)
* HD95 is NaN whenever prediction or ground truth is empty; the count of finite HD95 is reported.
"""

import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from protocol_v2.metrics import per_image_metrics

FP_AREA_FRAC = 0.01  # normal image counts as a ">1% FP" if more than 1% of pixels are predicted


def image_record(pred: np.ndarray, gt: np.ndarray, compute_hd95: bool = True) -> Dict:
    if pred.shape != gt.shape:
        raise ValueError(f"prediction shape {pred.shape} != ground-truth shape {gt.shape}")
    r = per_image_metrics(pred, gt, compute_hd95=compute_hd95)
    n = r["tp"] + r["fp"] + r["fn"] + r["tn"]
    lesion = r["gt_area"] > 0
    r["specificity"] = r["tn"] / (r["tn"] + r["fp"]) if (r["tn"] + r["fp"]) else float("nan")
    r["pixel_accuracy"] = (r["tp"] + r["tn"]) / n
    r["pred_frac"] = r["pred_area"] / n
    r["detected_any"] = float(r["tp"] > 0) if lesion else float("nan")
    r["detected_iou50"] = float(r["iou"] >= 0.5) if lesion else float("nan")
    r["empty_pred"] = float(r["pred_area"] == 0)
    r["fp_any"] = float(r["pred_area"] > 0) if not lesion else float("nan")
    r["fp_gt1pct"] = float(r["pred_frac"] > FP_AREA_FRAC) if not lesion else float("nan")
    return r


def _vals(records, key):
    v = np.array([r[key] for r in records], dtype=float)
    return v[~np.isnan(v)]


def describe(v: np.ndarray) -> Dict[str, float]:
    if v.size == 0:
        return dict(n=0, mean=float("nan"), sd=float("nan"), median=float("nan"), q1=float("nan"), q3=float("nan"))
    return dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std(ddof=1)) if v.size > 1 else float("nan"),
                median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))


def cluster_bootstrap_ci(values: Sequence[float], clusters: Sequence[str], n_boot: int = 2000,
                         alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Percentile CI of the mean, resampling clusters (patients) with replacement.
    For BUSI (no patient IDs) each image is its own cluster."""
    vals = np.asarray(values, dtype=float)
    cl = np.asarray(clusters)
    ok = ~np.isnan(vals)
    vals, cl = vals[ok], cl[ok]
    if vals.size == 0:
        return dict(lo=float("nan"), hi=float("nan"))
    uniq, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=vals)
    cnts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    k = len(uniq)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, k, k)
        stats[b] = sums[idx].sum() / cnts[idx].sum()
    return dict(lo=float(np.quantile(stats, alpha / 2)), hi=float(np.quantile(stats, 1 - alpha / 2)))


LESION_KEYS = ("dice", "iou", "precision", "recall", "specificity", "pixel_accuracy", "hd95",
               "detected_any", "detected_iou50", "empty_pred", "area_ratio")
NORMAL_KEYS = ("fp_any", "fp_gt1pct", "pred_frac", "specificity")


def summarize_records(records: List[Dict], n_boot: int = 2000) -> Dict:
    """Aggregate per-image records. Lesion and normal images are summarised separately;
    nothing is dropped (counts of NaN-producing cases are reported)."""
    lesion = [r for r in records if r["gt_area"] > 0]
    normal = [r for r in records if r["gt_area"] == 0]
    out: Dict = {"n_images": len(records), "n_lesion": len(lesion), "n_normal": len(normal)}
    for key in LESION_KEYS:
        out[f"lesion_{key}"] = describe(_vals(lesion, key))
    out["lesion_precision_n_undefined"] = int(sum(1 for r in lesion if math.isnan(r["precision"])))
    out["lesion_hd95_n_undefined"] = int(sum(1 for r in lesion if math.isnan(r["hd95"])))
    if lesion:
        out["lesion_dice_ci95"] = cluster_bootstrap_ci([r["dice"] for r in lesion],
                                                       [r.get("patient_id", r["id"]) for r in lesion], n_boot)
        # patient-level: mean over a patient's images first
        by_p: Dict[str, List[float]] = {}
        for r in lesion:
            by_p.setdefault(r.get("patient_id", r["id"]), []).append(r["dice"])
        out["patient_level_dice"] = describe(np.array([np.mean(v) for v in by_p.values()]))
        tp = sum(r["tp"] for r in lesion); fp = sum(r["fp"] for r in lesion); fn = sum(r["fn"] for r in lesion)
        out["pooled_lesion_dice"] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
        out["pooled_lesion_precision"] = tp / (tp + fp) if (tp + fp) else float("nan")
    for key in NORMAL_KEYS:
        out[f"normal_{key}"] = describe(_vals(normal, key))
    out["all_dice"] = describe(_vals(records, "dice"))
    return out


def flat_summary(s: Dict) -> Dict[str, float]:
    """One-row view for comparison tables."""
    g = lambda k, f="mean": s.get(k, {}).get(f, float("nan")) if isinstance(s.get(k), dict) else float("nan")
    return {
        "n_lesion": s["n_lesion"], "n_normal": s["n_normal"],
        "dice_mean": g("lesion_dice"), "dice_sd": g("lesion_dice", "sd"), "dice_median": g("lesion_dice", "median"),
        "dice_ci_lo": s.get("lesion_dice_ci95", {}).get("lo", float("nan")),
        "dice_ci_hi": s.get("lesion_dice_ci95", {}).get("hi", float("nan")),
        "iou_mean": g("lesion_iou"), "precision_mean": g("lesion_precision"),
        "precision_n_undefined": s.get("lesion_precision_n_undefined", 0),
        "recall_mean": g("lesion_recall"), "specificity_mean": g("lesion_specificity"),
        "pixel_acc_mean": g("lesion_pixel_accuracy"), "hd95_median": g("lesion_hd95", "median"),
        "hd95_n_undefined": s.get("lesion_hd95_n_undefined", 0),
        "det_any": g("lesion_detected_any"), "det_iou50": g("lesion_detected_iou50"),
        "empty_pred_rate": g("lesion_empty_pred"),
        "patient_dice_mean": g("patient_level_dice"),
        "normal_fp_any": g("normal_fp_any"), "normal_fp_gt1pct": g("normal_fp_gt1pct"),
        "pooled_lesion_dice": s.get("pooled_lesion_dice", float("nan")),
    }
