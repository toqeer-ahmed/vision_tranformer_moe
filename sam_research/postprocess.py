"""Turning model outputs into ONE binary lesion mask per image, without ground truth.

Automatic-mask selection rule R1 (pre-declared, untuned; see SAM_EXPERIMENTAL_PROTOCOL.md):
  1. keep candidates whose area is between AREA_MIN and AREA_MAX of the image;
  2. drop candidates whose bounding box touches >= 2 image borders (tissue layers, background);
  3. rank the rest by score (SAM / SAM 2.1: predicted_iou x stability_score) and keep the top-1;
  4. no candidate left -> empty prediction (the image is called lesion-free).

The rule never sees the ground truth. ``best_candidate_by_gt`` is a separate, explicitly
labelled ORACLE-SELECTION upper bound used only for analysis.
"""

from typing import Dict, List, Optional, Sequence

import numpy as np

AREA_MIN = 0.002
AREA_MAX = 0.60
BORDER_PX = 2


def touches_borders(seg: np.ndarray, border_px: int = BORDER_PX) -> int:
    h, w = seg.shape
    rows = np.flatnonzero(seg.any(axis=1))
    cols = np.flatnonzero(seg.any(axis=0))
    if rows.size == 0:
        return 0
    return int(rows[0] < border_px) + int(rows[-1] >= h - border_px) + int(cols[0] < border_px) + int(cols[-1] >= w - border_px)


def filter_candidates(cands: Sequence[Dict], area_min: float = AREA_MIN, area_max: float = AREA_MAX) -> List[Dict]:
    out = []
    for c in cands:
        seg = c["segmentation"]
        frac = seg.mean()
        if not (area_min <= frac <= area_max):
            continue
        if touches_borders(seg) >= 2:
            continue
        out.append(c)
    return out


def select_r1(cands: Sequence[Dict], hw) -> np.ndarray:
    kept = filter_candidates(cands)
    if not kept:
        return np.zeros(hw, bool)
    return max(kept, key=lambda c: c["score"])["segmentation"].astype(bool)


def union_above(instances: Sequence[Dict], threshold: float, hw) -> np.ndarray:
    out = np.zeros(hw, bool)
    for d in instances:
        if d["score"] > threshold:
            out |= d["segmentation"]
    return out


def top1_above(instances: Sequence[Dict], threshold: float, hw) -> np.ndarray:
    if not instances:
        return np.zeros(hw, bool)
    best = max(instances, key=lambda d: d["score"])
    return best["segmentation"].astype(bool) if best["score"] > threshold else np.zeros(hw, bool)


def union_masks(masks: Sequence[np.ndarray], hw) -> np.ndarray:
    out = np.zeros(hw, bool)
    for m in masks:
        out |= m.astype(bool)
    return out


def best_candidate_by_gt(cands: Sequence[Dict], gt: np.ndarray) -> Optional[np.ndarray]:
    """ORACLE-SELECTION upper bound (uses ground truth). Never used for a reported automatic result."""
    if not cands or not gt.any():
        return None
    g = gt.astype(bool)
    def iou(s):
        inter = np.logical_and(s, g).sum()
        return inter / (np.logical_or(s, g).sum() or 1)
    return max(cands, key=lambda c: iou(c["segmentation"]))["segmentation"].astype(bool)
