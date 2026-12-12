"""Box prompts and coordinate transforms.

Conventions (all boxes are float XYXY in ORIGINAL image pixels, x = column, y = row,
x1/y1 exclusive pixel edges, i.e. a single pixel at (r, c) has box [c, r, c+1, r+1]):

* ``boxes_from_mask``   one box per 8-connected component with area >= ``min_area`` px.
                        Used for ORACLE prompts (from ground truth) and for PREDICTED
                        prompts (from a separate model's predicted mask). Never both.
* ``expand_box``        adds a margin of ``margin_frac`` x box width/height on every side
                        (plus ``margin_px``), clipped to the image.
* ``to_scaled``         maps a box to a square model frame (e.g. MedSAM 1024 x 1024).
* ``to_norm_cxcywh``    maps to normalised [cx, cy, w, h] in [0, 1] (SAM 3 geometric prompt).
"""

from typing import List, Tuple

import numpy as np
from scipy import ndimage

Box = Tuple[float, float, float, float]
_EIGHT = np.ones((3, 3), dtype=bool)


def components(mask: np.ndarray, min_area: int = 16) -> Tuple[List[np.ndarray], int]:
    """Boolean masks of 8-connected components with area >= min_area, and the number of
    smaller components that were ignored (reported, never silent)."""
    lab, n = ndimage.label(mask.astype(bool), structure=_EIGHT)
    keep, ignored = [], 0
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() >= min_area:
            keep.append(comp)
        else:
            ignored += 1
    return keep, ignored


def bbox_of(mask: np.ndarray) -> Box:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        raise ValueError("bbox_of called on an empty mask")
    return float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)


def expand_box(box: Box, hw: Tuple[int, int], margin_frac: float = 0.0, margin_px: float = 0.0) -> Box:
    h, w = hw
    x0, y0, x1, y1 = box
    mx = margin_frac * (x1 - x0) + margin_px
    my = margin_frac * (y1 - y0) + margin_px
    return (max(0.0, x0 - mx), max(0.0, y0 - my), min(float(w), x1 + mx), min(float(h), y1 + my))


def boxes_from_mask(mask: np.ndarray, margin_frac: float = 0.0, margin_px: float = 0.0,
                    min_area: int = 16) -> Tuple[List[Box], int]:
    comps, ignored = components(mask, min_area)
    hw = mask.shape[:2]
    return [expand_box(bbox_of(c), hw, margin_frac, margin_px) for c in comps], ignored


def to_scaled(box: Box, hw: Tuple[int, int], size: int = 1024) -> Box:
    h, w = hw
    x0, y0, x1, y1 = box
    return x0 / w * size, y0 / h * size, x1 / w * size, y1 / h * size


def to_norm_cxcywh(box: Box, hw: Tuple[int, int]) -> Tuple[float, float, float, float]:
    h, w = hw
    x0, y0, x1, y1 = box
    return ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)


def from_norm_cxcywh(b, hw: Tuple[int, int]) -> Box:
    h, w = hw
    cx, cy, bw, bh = b
    return ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)


def box_iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
