"""
Binary segmentation metrics for protocol v2, computed at native mask resolution.

Two aggregation levels are reported, because the literature uses both:
  * per-image: metric computed per image, then averaged (the usual "mean Dice");
  * pooled:    TP/FP/FN summed over all pixels of all images, then one metric (what
               Phases 9B-12 reported). Dominated by large lesions.

Conventions for images whose ground truth is empty (BUSI "normal" images):
  * empty GT and empty prediction -> Dice = IoU = 1 (correct rejection);
  * empty GT and non-empty prediction -> Dice = IoU = 0 (false-positive image);
  * precision / recall / HD95 are undefined (NaN) when their denominator is empty.
Summaries report means over ALL images and over LESION images (GT non-empty) separately;
the lesion-image mean is the primary endpoint for BUS-BRA, where every image has a lesion.

HD95 follows the MONAI convention: max of the 95th percentiles of the two directed
surface-distance sets, in pixels of the native image.
"""

import math
from typing import Dict, Iterable, List

import numpy as np
from scipy import ndimage


def _surface(mask: np.ndarray) -> np.ndarray:
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3), bool), border_value=0)
    return mask & ~eroded


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() or not gt.any():
        return float("nan")
    sp, sg = _surface(pred), _surface(gt)
    dist_to_gt = ndimage.distance_transform_edt(~sg)
    dist_to_pred = ndimage.distance_transform_edt(~sp)
    d_pg = dist_to_gt[sp]
    d_gp = dist_to_pred[sg]
    return float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))


def per_image_metrics(pred: np.ndarray, gt: np.ndarray, compute_hd95: bool = True) -> Dict[str, float]:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(pred.size - tp - fp - fn)
    gt_area, pred_area = tp + fn, tp + fp

    if gt_area == 0 and pred_area == 0:
        dice = iou = 1.0
    else:
        dice = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "gt_area": gt_area, "pred_area": pred_area,
        "dice": dice, "iou": iou,
        "precision": tp / pred_area if pred_area else float("nan"),
        "recall": tp / gt_area if gt_area else float("nan"),
        "area_ratio": pred_area / gt_area if gt_area else float("nan"),
        "detected": float(tp > 0) if gt_area else float("nan"),       # lesion hit at all
        "false_positive_image": float(pred_area > 0) if gt_area == 0 else float("nan"),
        "hd95": hd95(pred, gt) if compute_hd95 else float("nan"),
    }


def pooled_metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    def safe(a, b):
        return a / b if b else float("nan")
    fg_iou, fg_dice = safe(tp, tp + fp + fn), safe(2 * tp, 2 * tp + fp + fn)
    bg_iou, bg_dice = safe(tn, tn + fn + fp), safe(2 * tn, 2 * tn + fn + fp)
    return {
        "fg_iou": fg_iou, "fg_dice": fg_dice,
        "fg_precision": safe(tp, tp + fp), "fg_recall": safe(tp, tp + fn),
        "bg_iou": bg_iou, "bg_dice": bg_dice,
        "miou_2class": (fg_iou + bg_iou) / 2, "mdice_2class": (fg_dice + bg_dice) / 2,
        "pixel_accuracy": safe(tp + tn, tp + fp + fn + tn),
        "area_ratio": safe(tp + fp, tp + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _nanmean(values: Iterable[float]) -> float:
    v = [x for x in values if not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def _nanmedian(values: Iterable[float]) -> float:
    v = [x for x in values if not (isinstance(x, float) and math.isnan(x))]
    return float(np.median(v)) if v else float("nan")


def summarize(records: List[Dict]) -> Dict[str, float]:
    """Aggregate a list of per-image records (as returned by ``per_image_metrics``)."""
    lesion = [r for r in records if r["gt_area"] > 0]
    empty = [r for r in records if r["gt_area"] == 0]
    tot = {k: int(sum(r[k] for r in records)) for k in ("tp", "fp", "fn", "tn")}
    out = {"n_images": len(records), "n_lesion_images": len(lesion), "n_empty_images": len(empty)}
    out.update({f"pooled_{k}": v for k, v in pooled_metrics(**tot).items()})
    out.update({
        "img_dice_all": _nanmean(r["dice"] for r in records),
        "img_iou_all": _nanmean(r["iou"] for r in records),
        "img_dice_lesion": _nanmean(r["dice"] for r in lesion),
        "img_iou_lesion": _nanmean(r["iou"] for r in lesion),
        "img_precision_lesion": _nanmean(r["precision"] for r in lesion),
        "img_recall_lesion": _nanmean(r["recall"] for r in lesion),
        "img_area_ratio_median": _nanmedian(r["area_ratio"] for r in lesion),
        "hd95_mean": _nanmean(r["hd95"] for r in lesion),
        "hd95_median": _nanmedian(r["hd95"] for r in lesion),
        # HD95 is undefined for lesion images with an empty prediction; report how many count
        "hd95_n": int(sum(1 for r in lesion if not math.isnan(r["hd95"]))),
        "detection_rate": _nanmean(r["detected"] for r in lesion),
        "empty_image_fp_rate": _nanmean(r["false_positive_image"] for r in empty),
    })
    return out
