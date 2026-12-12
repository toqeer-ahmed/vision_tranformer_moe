"""Collect SAM-family results into SEPARATE tables per experiment, recomputed from per_image.csv.

    python -m sam_research.report --runs <out root> --out <dir> [--baselines <v2.1 runs dir>]

Outputs (one file per experiment; experiments are never pooled into one leaderboard):
  exp1_oracle_<dataset>.csv       Oracle-prompted segmentation performance (GT boxes)
  exp2_automatic_<dataset>.csv    Automatic segmentation (no ground truth at inference)
  exp3_predicted_<dataset>.csv    Predicted-box prompting (box generator -> SAM)
  oracle_selection_<dataset>.csv  GT-selected automatic candidate (analysis only, upper bound)
  baselines_v21.csv               v2.1 supervised baselines recomputed from their per-image CSVs
  failure_cases_<...>.csv         per-image failure categories (see SAM_FAILURE_ANALYSIS.md)

BUSI rows carry a per-fold breakdown (fold = test fold of the frozen v1 split) so that
zero-shot numbers can be laid next to the 5-fold supervised numbers. For BUS-BRA, v2.1
baselines are mean +- SD over the 5 fold models; a zero-shot model has ONE prediction per
image, so its SD column is the between-image SD and the two are not the same quantity.
"""

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np

from sam_research.evaluation import flat_summary, summarize_records

NUM = {"tp", "fp", "fn", "tn", "gt_area", "pred_area", "dice", "iou", "precision", "recall", "area_ratio",
       "detected", "false_positive_image", "hd95", "specificity", "pixel_accuracy", "pred_frac",
       "detected_any", "detected_iou50", "empty_pred", "fp_any", "fp_gt1pct"}


def load_records(path: str) -> List[Dict]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in NUM & set(r):
                r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
            for k in ("tp", "fp", "fn", "tn", "gt_area", "pred_area"):
                if k in r:
                    r[k] = int(r[k])
            out.append(r)
    return out


def failure_category(r: Dict) -> str:
    if r["gt_area"] == 0:
        return "normal_correct_reject" if r["pred_area"] == 0 else ("normal_fp_large" if r["fp_gt1pct"] == 1 else "normal_fp_small")
    if r["pred_area"] == 0:
        return "lesion_missed_empty"
    if r["tp"] == 0:
        return "lesion_missed_wrong_region"
    if r["dice"] >= 0.8:
        return "good"
    ar = r["pred_area"] / r["gt_area"]
    if ar > 1.5:
        return "over_segmentation"
    if ar < 0.67:
        return "under_segmentation"
    return "boundary_error"


def write_rows(rows: List[Dict], path: str) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def per_fold(recs: List[Dict]) -> Dict[str, float]:
    by = defaultdict(list)
    for r in recs:
        if r.get("fold", "") != "":
            by[str(r["fold"])].append(r)
    if len(by) < 2:
        return {}
    d = [np.nanmean([x["dice"] for x in v if x["gt_area"] > 0]) for _, v in sorted(by.items())]
    out = {f"fold{k}_dice": float(x) for k, x in zip(sorted(by), d)}
    out.update(fold_dice_mean=float(np.mean(d)), fold_dice_sd=float(np.std(d, ddof=1)))
    return out


def collect(runs: str, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    tables = defaultdict(list)
    fails = []
    for path in sorted(glob.glob(os.path.join(runs, "**", "per_image.csv"), recursive=True)):
        rel = os.path.relpath(os.path.dirname(path), runs).replace("\\", "/").split("/")
        oracle_sel = "_oracle_selection_upper_bound" in rel
        parts = [p for p in rel if p != "_oracle_selection_upper_bound"]
        if len(parts) < 4:
            continue
        model, cond, dataset, variant = parts[0], parts[1], parts[2], "/".join(parts[3:])
        recs = load_records(path)
        row = {"model": model, "condition": cond, "dataset": dataset, "variant": variant,
               **flat_summary(summarize_records(recs)), **per_fold(recs)}
        exp = ("oracle_selection" if oracle_sel else
               {"oracle": "exp1_oracle", "auto": "exp2_automatic", "predicted": "exp3_predicted"}[cond])
        tables[f"{exp}_{dataset}"].append(row)
        for r in recs:
            fails.append({"model": model, "condition": cond + ("_oracle_selection" if oracle_sel else ""),
                          "dataset": dataset, "variant": variant, "id": r["id"], "label": r.get("label", ""),
                          "dice": r["dice"], "gt_area": r["gt_area"], "pred_area": r["pred_area"],
                          "category": failure_category(r)})
    for name, rows in tables.items():
        write_rows(rows, os.path.join(out, f"{name}.csv"))
    write_rows(fails, os.path.join(out, "failure_cases_all.csv"))
    counts = defaultdict(lambda: defaultdict(int))
    for f in fails:
        counts[(f["model"], f["condition"], f["dataset"], f["variant"])][f["category"]] += 1
    write_rows([{"model": k[0], "condition": k[1], "dataset": k[2], "variant": k[3], **v} for k, v in counts.items()],
               os.path.join(out, "failure_category_counts.csv"))
    print({k: len(v) for k, v in tables.items()})


def strata(runs: str, out: str, busbra_meta: str = None) -> None:
    """Lesion Dice by stratum: BUS-BRA device / pathology / BI-RADS; both datasets: class and
    lesion-size tertile (cut points from GROUND-TRUTH area fraction only, per dataset)."""
    meta = {}
    if busbra_meta:
        with open(busbra_meta, newline="", encoding="utf-8") as f:
            meta = {r["ID"]: r for r in csv.DictReader(f)}
    rows = []
    for path in sorted(glob.glob(os.path.join(runs, "**", "per_image.csv"), recursive=True)):
        rel = os.path.relpath(os.path.dirname(path), runs).replace("\\", "/").split("/")
        if len(rel) < 4 or "_oracle_selection_upper_bound" in rel:
            continue
        model, cond, dataset, variant = rel[0], rel[1], rel[2], "/".join(rel[3:])
        recs = [r for r in load_records(path) if r["gt_area"] > 0]
        if not recs:
            continue
        frac = np.array([r["gt_area"] / (r["tp"] + r["fp"] + r["fn"] + r["tn"]) for r in recs])
        cuts = np.quantile(frac, [1 / 3, 2 / 3])
        groups = defaultdict(list)
        for r, fr in zip(recs, frac):
            size = "small" if fr <= cuts[0] else ("medium" if fr <= cuts[1] else "large")
            groups[("size", size)].append(r["dice"])
            groups[("class", r.get("label", ""))].append(r["dice"])
            m = meta.get(r["id"])
            if m:
                groups[("device", m["Device"].split("@")[0].strip())].append(r["dice"])
                groups[("pathology", m["Pathology"])].append(r["dice"])
                groups[("birads", m["BIRADS"])].append(r["dice"])
        for (kind, val), d in sorted(groups.items()):
            rows.append({"model": model, "condition": cond, "dataset": dataset, "variant": variant,
                         "stratum": kind, "value": val, "n": len(d), "dice_mean": float(np.mean(d)),
                         "dice_median": float(np.median(d))})
    write_rows(rows, os.path.join(out, "strata_lesion_dice.csv"))


def baselines(v21_dir: str, out: str) -> None:
    """Recompute v2.1 numbers from saved per-image CSVs (never from reported tables):
    mean +- SD over the 5 fold models of lesion Dice (BUS-BRA, BUSI test fold) and BUSI
    normal-image FP rates (any pixel, > 1 % of pixels)."""
    rows = []
    for mdir in sorted(d for d in glob.glob(os.path.join(v21_dir, "*")) if os.path.isdir(d)):
        acc = defaultdict(list)
        for run in sorted(glob.glob(os.path.join(mdir, "fold*_seed42"))):
            for tag, fname in (("busbra", "busbra_per_image.csv"), ("busi_test", "busi_test_per_image.csv")):
                pth = os.path.join(run, fname)
                if not os.path.exists(pth):
                    continue
                recs = load_records(pth)
                acc[f"{tag}_lesion_dice"].append(np.nanmean([r["dice"] for r in recs if r["gt_area"] > 0]))
                acc[f"{tag}_det_iou50"].append(np.nanmean([float(r["iou"] >= 0.5) for r in recs if r["gt_area"] > 0]))
                normal = [r for r in recs if r["gt_area"] == 0]
                if normal:
                    acc[f"{tag}_normal_fp_any"].append(np.mean([r["pred_area"] > 0 for r in normal]))
                    acc[f"{tag}_normal_fp_gt1pct"].append(np.mean(
                        [r["pred_area"] / (r["tp"] + r["fp"] + r["fn"] + r["tn"]) > 0.01 for r in normal]))
        if acc:
            row = {"model": os.path.basename(mdir), "n_folds": len(acc["busbra_lesion_dice"])}
            for k, v in acc.items():
                row[f"{k}_mean"] = float(np.mean(v))
                row[f"{k}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else math.nan
            rows.append(row)
    write_rows(rows, os.path.join(out, "baselines_v21.csv"))
    for r in rows:
        print(r["model"], {k: round(v, 4) for k, v in r.items() if k.endswith("_mean")})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--baselines", default=None)
    p.add_argument("--busbra_meta", default=None, help="BUS-BRA bus_data.csv for device/pathology strata")
    a = p.parse_args(argv)
    collect(a.runs, a.out)
    strata(a.runs, a.out, a.busbra_meta)
    if a.baselines:
        baselines(a.baselines, a.out)


if __name__ == "__main__":
    main()
