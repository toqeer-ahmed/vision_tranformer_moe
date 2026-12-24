"""Pre-declared primary analysis (SAM_EXPERIMENTAL_PROTOCOL.md §7).

On BUS-BRA, for each primary model M and generator fold k:
  d_i = Dice(Exp 3: generator_k box -> M)_i - Dice(generator_k alone)_i    (paired, same image)
The case-cluster bootstrap gives a 95 % CI and a two-sided p for mean(d). Then:
  * mean over folds of the fold means, fold sign consistency;
  * Holm adjustment over the primary models (on the per-model p from the pooled-over-folds
    bootstrap, which resamples cases jointly across folds);
  * TOST against the +-2 Dice-point equivalence margin.

    python -m sam_research.stats --runs <sam runs root> --generator <generator_masks dir> --out <dir>
"""

import argparse
import csv
import json
import os
from typing import Dict, List, Sequence

import numpy as np

PRIMARY = ("sam_vit_h", "medsam_vit_b", "sam2.1_hiera_large", "sam3")
EQUIV_MARGIN = 0.02


def _read(path: str) -> Dict[str, Dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    index = {r["id"]: r for r in rows}
    if not index or len(index) != len(rows) or "" in index:
        raise ValueError(f"Missing or duplicate image IDs in {path}")
    return index


def paired_cluster_bootstrap(diff_by_case: Dict[str, List[float]], n_boot: int = 5000, seed: int = 0) -> Dict:
    cases = sorted(diff_by_case)
    sums = np.array([np.sum(diff_by_case[c]) for c in cases])
    cnts = np.array([len(diff_by_case[c]) for c in cases])
    mean = sums.sum() / cnts.sum()
    rng = np.random.default_rng(seed)
    k = len(cases)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, k, k)
        boot[b] = sums[idx].sum() / cnts[idx].sum()
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    # TOST: both one-sided tests at alpha=.05 -> 90 % CI inside (-m, +m)
    lo90, hi90 = np.quantile(boot, [0.05, 0.95])
    return {"mean_diff": float(mean), "ci95_lo": float(np.quantile(boot, 0.025)), "ci95_hi": float(np.quantile(boot, 0.975)),
            "p_two_sided": float(min(1.0, max(p, 1.0 / n_boot))), "tost_equivalent": bool(lo90 > -EQUIV_MARGIN and hi90 < EQUIV_MARGIN),
            "n_cases": k, "n_images": int(cnts.sum())}


def holm(ps: Sequence[float]) -> List[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def analyse(runs: str, generator: str, models=PRIMARY, folds=range(5)) -> List[Dict]:
    rows = []
    for m in models:
        per_fold, pooled = [], {}
        ok = True
        for k in folds:
            sam_p = os.path.join(runs, m, "predicted", "busbra", f"genfold{k}_margin05", "per_image.csv")
            gen_p = os.path.join(generator, "busbra", f"fold{k}_generator_per_image.csv")
            if not (os.path.exists(sam_p) and os.path.exists(gen_p)):
                ok = False
                break
            s, g = _read(sam_p), _read(gen_p)
            if set(s) != set(g):
                raise ValueError(f"{m} fold {k}: image sets differ between SAM and generator")
            by_case: Dict[str, List[float]] = {}
            for i in s:
                case = s[i]["patient_id"]
                if not case.strip() or case != g[i].get("patient_id", case):
                    raise ValueError(f"{m} fold {k}: missing or conflicting patient ID for {i}")
                d = float(s[i]["dice"]) - float(g[i]["dice"])
                if not np.isfinite(d):
                    raise ValueError(f"{m} fold {k}: nonfinite paired difference for {i}")
                by_case.setdefault(s[i]["patient_id"], []).append(d)
                pooled.setdefault(s[i]["patient_id"], []).append(d)
            r = paired_cluster_bootstrap(by_case, seed=k)
            per_fold.append(r)
        if not ok:
            rows.append({"model": m, "status": "NOT RUN (missing Exp 3 or generator outputs)"})
            continue
        overall = paired_cluster_bootstrap(pooled, seed=99)
        means = [r["mean_diff"] for r in per_fold]
        sign = int(np.sign(np.mean(means)))
        rows.append({"model": m, "status": "ok", "mean_diff_over_folds": float(np.mean(means)),
                     "sd_diff_over_folds": float(np.std(means, ddof=1)),
                     "folds_same_sign": int(sum(1 for x in means if np.sign(x) == sign)),
                     **{f"fold{k}_diff": x for k, x in zip(folds, means)},
                     **{f"pooled_{k}": v for k, v in overall.items()}})
    # Preserve the declared family even when weights are unavailable. Untested
    # slots count as p=1 for adjustment only. They never receive a reported p.
    adjusted = holm([r.get("pooled_p_two_sided", 1.0) for r in rows])
    for r, a in zip(rows, adjusted):
        if r["status"] != "ok":
            continue
        r["p_holm"] = a
        r["claim_difference"] = bool(a < 0.05 and r["folds_same_sign"] >= 4)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--generator", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rows = analyse(a.runs, a.generator)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "primary_exp3_vs_generator.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
