"""Mask-only policy. No evaluation labels used by inference."""
import numpy as np
from sam_research.prompts import components, bbox_of, expand_box

THRESHOLDS = (0., .6, .7, .8, .85, .9, .95, .975, .99)
DICE_TOL = .01
DETECTION_TOL = .03
MIN_PIXELS = 16
MARGIN = .05
CONSISTENCY_IOU = .25
AREA_RANGE = (.25, 4.)


def confidence(prob, mask):
    """Maximum component-mean foreground probability, not calibrated lesion probability."""
    if prob.shape != mask.shape or not np.isfinite(prob).all():
        raise ValueError("Bad probability map")
    comps, _ = components(mask, MIN_PIXELS)
    return max((float(prob[c].mean()) for c in comps), default=0.)


def scores(rows, threshold):
    """Simulate gate by changing rejected masks to empty using validation confusion counts."""
    lesion = [r for r in rows if r["gt_area"] > 0]
    normal = [r for r in rows if r["gt_area"] == 0]
    if not lesion or not normal:
        raise ValueError("Calibration requires both lesion and normal images")
    keep = lambda r: r["confidence"] >= threshold
    return dict(threshold=threshold,
                lesion_dice=float(np.mean([r["dice"] if keep(r) else 0. for r in lesion])),
                detection=float(np.mean([r["detected_any"] if keep(r) else 0. for r in lesion])),
                normal_fp=float(np.mean([r["fp_any"] if keep(r) else 0. for r in normal])))


def calibrate(rows):
    """Only inner validation rows allowed by caller; prefer fewer normal FPs with bounded loss."""
    if not rows or any(r["role"] != "validation" for r in rows):
        raise ValueError("Calibration attempted outside inner validation")
    grid = [scores(rows, t) for t in THRESHOLDS]
    base = grid[0]
    for r in grid:
        r["eligible"] = (r["lesion_dice"] >= base["lesion_dice"]-DICE_TOL-1e-12
                         and r["detection"] >= base["detection"]-DETECTION_TOL-1e-12)
    best = min((r for r in grid if r["eligible"]),
               key=lambda r: (r["normal_fp"], -r["lesion_dice"], r["threshold"]))
    return best["threshold"], grid


def gate(raw, score, threshold):
    return raw if score >= threshold else np.zeros_like(raw, dtype=bool)


def agreement(raw, refined):
    """Reject implausible or empty refinement; fallback to original mask, never use GT."""
    inter = np.count_nonzero(raw & refined)
    union = np.count_nonzero(raw | refined)
    iou = inter / union if union else 1.
    ratio = np.count_nonzero(refined) / max(1, np.count_nonzero(raw))
    accept = bool(raw.any() and refined.any() and iou >= CONSISTENCY_IOU
                  and AREA_RANGE[0] <= ratio <= AREA_RANGE[1])
    return accept, iou, ratio


def boxes(raw):
    comps, _ = components(raw, MIN_PIXELS)
    return [expand_box(bbox_of(c), raw.shape, MARGIN) for c in comps]


def variants(raw, refined, score, threshold):
    """Matched ablations; gate rejection is empty prediction, not excluded from scoring."""
    allowed = score >= threshold
    accepts, iou, ratio = agreement(raw, refined)
    empty = np.zeros_like(raw, dtype=bool)
    return {
        "ungated": refined,
        "gated": refined if allowed else empty,
        "consistency": (refined if accepts else raw) if allowed else empty,
    }, dict(gate_pass=int(allowed), consistency_accept=int(accepts),
            mask_agreement_iou=iou, refined_area_ratio=ratio)
