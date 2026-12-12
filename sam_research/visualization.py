"""Side-by-side visual comparison of the SAME cases across models and conditions.

    python -m sam_research.visualization --runs <out root> --dataset busbra --data_dir <BUS-BRA> \
        --variants sam/oracle/busbra/margin05 medsam/oracle/busbra/margin05 ... \
        --select worst --n 12 --out figures/busbra_oracle_worst.png

Case selection is deterministic and declared: ``worst`` / ``best`` / ``median`` by the mean
Dice over the listed variants, ``disagree`` by the spread between variants, or ``ids``.
Contours: ground truth green, prediction red, prompt box (oracle) yellow.

LICENCE: BUSI images may not be redistributed (protocol_v3_plan/LICENCE_REVIEW.md). Figures
that contain BUSI pixels stay local (git-ignored); only BUS-BRA figures may be shared, with
the BUS-BRA citation.
"""

import argparse
import csv
import os
from typing import Dict, List

import numpy as np


def read_per_image(path: str) -> Dict[str, Dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def pick_cases(tables: List[Dict[str, Dict]], how: str, n: int, ids=None) -> List[str]:
    common = sorted(set.intersection(*[set(t) for t in tables]))
    lesion = [i for i in common if float(tables[0][i]["gt_area"]) > 0]
    if how == "ids":
        return list(ids)
    d = np.array([[float(t[i]["dice"]) for t in tables] for i in lesion])
    if how == "disagree":
        order = np.argsort(-(d.max(1) - d.min(1)), kind="stable")
    else:
        m = d.mean(1)
        order = np.argsort(m, kind="stable")
        if how == "best":
            order = order[::-1]
        elif how == "median":
            mid = len(order) // 2
            order = order[max(0, mid - n // 2):]
    return [lesion[j] for j in order[:n]]


def contour(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    m = mask.astype(bool)
    return m & ~ndimage.binary_erosion(m, iterations=2)


def figure(cases, variants, runs_root, ds, out_path, max_side=320):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    by_id = {s.sample_id: s for s in ds.samples}
    rows, cols = len(cases), len(variants) + 1
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.2 * rows), squeeze=False)
    for r, cid in enumerate(cases):
        item = ds.load(by_id[cid])
        img = item.image.copy()
        for c in range(cols):
            ax = axes[r][c]
            canvas = img.copy()
            gtc = contour(item.mask)
            canvas[gtc] = (0, 255, 0)
            title = cid if c == 0 else variants[c - 1].replace("/", "\n", 1)
            if c > 0:
                mpath = os.path.join(runs_root, variants[c - 1], "masks", f"{cid}.png")
                if os.path.exists(mpath):
                    with Image.open(mpath) as im:
                        pred = np.asarray(im.convert("L")) > 127
                    canvas[contour(pred)] = (255, 0, 0)
                    inter = np.logical_and(pred, item.mask).sum()
                    den = pred.sum() + item.mask.sum()
                    title += f"\nDice {2 * inter / den if den else 1:.2f}"
                else:
                    title += "\n(missing)"
            ax.imshow(canvas)
            ax.set_title(title, fontsize=6)
            ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv=None):
    from sam_research.data import SegDataset
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--variants", nargs="+", required=True, help="paths relative to --runs, e.g. sam/oracle/busbra/margin05")
    p.add_argument("--select", default="worst", choices=["worst", "best", "median", "disagree", "ids"])
    p.add_argument("--ids", nargs="*")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    tables = [read_per_image(os.path.join(a.runs, v, "per_image.csv")) for v in a.variants]
    cases = pick_cases(tables, a.select, a.n, a.ids)
    figure(cases, a.variants, a.runs, SegDataset(a.dataset, a.data_dir), a.out)
    print("cases:", cases)


if __name__ == "__main__":
    main()
