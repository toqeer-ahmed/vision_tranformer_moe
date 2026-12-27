"""Source-only calibration and fixed paired ablations (no target labels)."""
import numpy as np
from confidence_research.policy import calibrate, agreement

TEMPERATURES = (.25, .5, .75, 1., 1.5, 2., 3., 5., 10.)
P_THRESHOLDS = (0., .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99)
DICE_TOL = .01
DET_TOL = .03


def presence_prob(logits, temperature):
    return 1. / (1. + np.exp(-np.clip(np.asarray(logits, dtype=float) / temperature, -60., 60.)))


def fit_temperature(rows):
    if not rows or any(r["role"] != "validation" for r in rows):
        raise ValueError("Calibration is source-validation only")
    y = np.asarray([int(r["gt_area"] > 0) for r in rows])
    z = np.asarray([r["presence_logit"] for r in rows], float)
    if len(np.unique(y)) != 2 or not np.isfinite(z).all():
        raise ValueError("Presence calibration needs finite logits and both classes")
    grid = [{"temperature": t, "nll": float(np.mean(np.logaddexp(0., z/t)-y*z/t))} for t in TEMPERATURES]
    return min(grid, key=lambda x: (x["nll"], abs(x["temperature"]-1.)))["temperature"], grid


def fit_gates(rows, temperature):
    if not rows or any(r["role"] != "validation" for r in rows):
        raise ValueError("Gates may only use source validation rows")
    old_threshold, old_grid = calibrate(rows)
    y = np.asarray([r["gt_area"] > 0 for r in rows])
    p = presence_prob([r["presence_logit"] for r in rows], temperature)
    d = np.asarray([r["dice"] for r in rows])[y]
    det = np.asarray([r["detected_any"] for r in rows])[y]
    fp = np.asarray([r["fp_any"] for r in rows])[~y]
    grid = []
    for t in P_THRESHOLDS:
        kept = p >= t
        dice, detection, normal_fp = (d*kept[y]).mean(), (det*kept[y]).mean(), (fp*kept[~y]).mean()
        grid.append(dict(threshold=t, lesion_dice=float(dice), detection=float(detection),
                         normal_fp=float(normal_fp),
                         eligible=bool(dice >= d.mean()-DICE_TOL-1e-12 and detection >= det.mean()-DET_TOL-1e-12)))
    best = min((r for r in grid if r["eligible"]), key=lambda x: (x["normal_fp"], -x["lesion_dice"], x["threshold"]))
    return old_threshold, old_grid, best["threshold"], grid


def base_masks(raw, entry):
    out = {"raw": raw}
    if entry["direction"] == "forward":
        empty = np.zeros_like(raw, bool)
        out.update(heuristic_gate=raw if entry["confidence"] >= entry["heuristic_threshold"] else empty,
                   presence_gate=raw if entry["presence_prob"] >= entry["presence_threshold"] else empty)
    return out


def refinement_masks(raw, refined, entry):
    accepted, iou, ratio = agreement(raw, refined)
    fallback = refined if accepted else raw
    out = {"ungated": refined, "consistency_only": fallback}
    if entry["direction"] == "forward":
        empty = np.zeros_like(raw, bool)
        old = entry["confidence"] >= entry["heuristic_threshold"]
        new = entry["presence_prob"] >= entry["presence_threshold"]
        out.update(heuristic_consistency=fallback if old else empty,
                   presence_ungated=refined if new else empty,
                   presence_consistency=fallback if new else empty)
    return out, dict(consistency_accept=int(accepted), mask_agreement_iou=iou, refined_area_ratio=ratio)


def methods(direction, foundations):
    pairs = {("none", "raw")}
    if direction == "forward":
        pairs |= {("none", x) for x in ("heuristic_gate", "presence_gate")}
    for m in foundations:
        pairs |= {(m, x) for x in ("ungated", "consistency_only")}
        if direction == "forward":
            pairs |= {(m, x) for x in ("heuristic_consistency", "presence_ungated", "presence_consistency")}
    return pairs
