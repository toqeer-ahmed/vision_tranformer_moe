"""Independent check of box orientation / alignment against BUS-BRA's own BBOX annotation.

BUS-BRA's bus_data.csv has a BBOX column [x, y, w, h]. If our GT-mask boxes (XYXY, x = column)
agree with it, the image/mask pairing and the box orientation are confirmed on real data.

    python -I -m sam_research.check_busbra_boxes <BUS-BRA dir> <out.json>
"""

import csv
import json
import os
import sys

import numpy as np


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    from sam_research.data import SegDataset, busbra_cases
    from sam_research.prompts import bbox_of, box_iou, boxes_from_mask
    data_dir, out = argv[0], argv[1]
    csv_path = next(os.path.join(r, "bus_data.csv") for r, _, f in os.walk(data_dir) if "bus_data.csv" in f)
    with open(csv_path, newline="", encoding="utf-8") as f:
        meta = {r["ID"]: r for r in csv.DictReader(f)}
    ds = SegDataset("busbra", data_dir)
    rows, ious = [], []
    for s in ds.samples:
        it = ds.load(s)
        m = meta[s.sample_id]
        h, w = it.mask.shape
        x, y, bw, bh = json.loads(m["BBOX"])
        ref = (x, y, x + bw, y + bh)
        ours = bbox_of(it.mask > 0)
        swapped = (ours[1], ours[0], ours[3], ours[2])
        iou = box_iou(ours, ref)
        ious.append((iou, box_iou(swapped, ref)))
        edge = max(abs(a - b) for a, b in zip(ours, ref))
        size_match = (int(m["Width"]), int(m["Height"])) == (w, h)
        if edge > 1 or not size_match:
            rows.append({"id": s.sample_id, "image_wh": [w, h], "csv_wh": [int(m["Width"]), int(m["Height"])],
                         "gt_mask_box_xyxy": ours, "csv_box_xyxy": ref, "max_edge_diff_px": edge,
                         "n_components_ge16": len(boxes_from_mask(it.mask, min_area=16)[0])})
    a = np.array(ious)
    res = {"n": len(ds), "n_within_1px_all_edges": int(len(ds) - sum(1 for r in rows if r["max_edge_diff_px"] > 1)),
           "median_iou": float(np.median(a[:, 0])), "median_iou_if_xy_swapped": float(np.median(a[:, 1])),
           "n_csv_size_mismatch": int(sum(1 for r in rows if r["image_wh"] != r["csv_wh"])),
           "n_cases": len(set(busbra_cases(data_dir).values())), "exceptions": rows}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "exceptions"}, indent=1))


if __name__ == "__main__":
    main()
