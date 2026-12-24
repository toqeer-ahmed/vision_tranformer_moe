"""Experiment 3 box generator: write predicted masks of a protocol-v2 model, and score them.

The generator is a protocol-v2 segmentation network (default: the v2.1 Swin configuration)
trained per fold on BUSI TRAINING data only. For each fold k this script writes, at native
resolution, the predicted masks for
  * the BUSI test images of fold k   -> <out>/busi/fold{k}/<id>.png
  * every BUS-BRA image              -> <out>/busbra/fold{k}/<id>.png
and the generator's OWN metrics (mask level and box level) so that Exp 3 can separate
"box generator error" from "SAM refinement error".

    python -m sam_research.box_generator --runs_root <protocol_v2 output>/swin_vanilla \
        --busi_dir <BUSI> --busbra_dir <BUS-BRA> --split_file splits/busi_5fold_v1.json --out <dir>

No ground truth is used to make the masks; ground truth is used only to score them.
"""

import argparse
import csv
import json
import os
from typing import Dict, List

import numpy as np


def box_level(pred: np.ndarray, gt: np.ndarray, min_area: int = 16) -> Dict:
    """Box-detection quality of the boxes SAM will receive (from pred) vs GT component boxes."""
    from sam_research.prompts import box_iou, boxes_from_mask
    pb, _ = boxes_from_mask(pred, min_area=min_area)
    gb, _ = boxes_from_mask(gt, min_area=1)
    best = [max([box_iou(g, p) for p in pb], default=0.0) for g in gb]
    return {
        "n_pred_boxes": len(pb), "n_gt_boxes": len(gb),
        "box_best_iou_mean": float(np.mean(best)) if best else float("nan"),
        "box_hit_iou50": float(np.mean([b >= 0.5 for b in best])) if best else float("nan"),
        "box_fp_boxes": int(sum(1 for p in pb if max([box_iou(p, g) for g in gb], default=0.0) < 0.1)),
    }


def write_masks(model, samples, img_size, device, out_dir, folds_of=None, num_workers=2) -> List[Dict]:
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from protocol_v2.evaluate import make_eval_loader
    from sam_research.evaluation import image_record

    os.makedirs(out_dir, exist_ok=True)
    loader = make_eval_loader(samples, img_size, 16, num_workers)
    recs = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(batch["image"].to(device))
            logits = logits.float()
            for i, gt in enumerate(batch["mask"]):
                up = F.interpolate(logits[i:i + 1], size=gt.shape, mode="bilinear", align_corners=False)
                pred = (up.argmax(dim=1)[0] == 1).cpu().numpy()      # identical to protocol_v2.evaluate
                Image.fromarray(pred.astype(np.uint8) * 255).save(os.path.join(out_dir, f"{batch['id'][i]}.png"))
                r = image_record(pred, gt > 0)
                r.update(box_level(pred, gt > 0))
                r.update(id=batch["id"][i], label=batch["label"][i])
                recs.append(r)
    return recs


def save_csv(recs, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)


def main(argv=None):
    import torch
    import yaml
    from protocol_v2.files import discover_samples
    from protocol_v2.models import build_model
    from protocol_v2.splits import load_split, select_fold
    from sam_research.evaluation import flat_summary, summarize_records

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs_root", required=True, help="folder with fold{k}_seed{s}/best_model.pth")
    p.add_argument("--busi_dir", required=True)
    p.add_argument("--busbra_dir", default=None)
    p.add_argument("--split_file", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split(a.split_file)
    busi = discover_samples(a.busi_dir)
    busbra = discover_samples(a.busbra_dir) if a.busbra_dir else []
    report = {}
    for k in a.folds:
        run_dir = os.path.join(a.runs_root, f"fold{k}_seed{a.seed}")
        with open(os.path.join(run_dir, "config_resolved.yaml"), encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        mcfg = dict(cfg["model"]); mcfg["pretrained"] = False
        moe = dict(cfg.get("moe") or {}); moe["warm_init"] = False
        model = build_model(mcfg, moe)
        state = torch.load(os.path.join(run_dir, "best_model.pth"), map_location="cpu")
        model.load_state_dict(state["state_dict"], strict=True)
        model.to(device)
        img_size = int(cfg["data"]["img_size"])
        test = select_fold(split, k, busi)["test"]
        r1 = write_masks(model, test, img_size, device, os.path.join(a.out, "busi", f"fold{k}"))
        save_csv(r1, os.path.join(a.out, "busi", f"fold{k}_generator_per_image.csv"))
        report[f"busi_fold{k}"] = flat_summary(summarize_records(r1))
        if busbra:
            r2 = write_masks(model, busbra, img_size, device, os.path.join(a.out, "busbra", f"fold{k}"))
            save_csv(r2, os.path.join(a.out, "busbra", f"fold{k}_generator_per_image.csv"))
            report[f"busbra_fold{k}"] = flat_summary(summarize_records(r2))
        print(k, {kk: round(v, 4) if isinstance(v, float) else v for kk, v in report[f"busi_fold{k}"].items()
                  if kk in ("dice_mean", "det_iou50", "normal_fp_gt1pct")}, flush=True)
    with open(os.path.join(a.out, "generator_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
