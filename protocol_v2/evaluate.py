"""
Native-resolution evaluation for protocol v2.

Network input is resized to ``img_size``; the logits are bilinearly upsampled to each
image's original size before the argmax, and scored against the original mask.

Standalone use (score a saved checkpoint on an external dataset, e.g. BUS-BRA):

    python -m protocol_v2.evaluate --run_dir outputs/protocol_v2/swin_vanilla/fold0_seed42 \
        --data_dir data/busbra_dataset --tag busbra
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from protocol_v2.data import EvalDataset, eval_collate, get_transforms
from protocol_v2.files import Sample, discover_samples
from protocol_v2.metrics import per_image_metrics, summarize


def make_eval_loader(samples: Sequence[Sample], img_size: int, batch_size: int,
                     num_workers: int) -> DataLoader:
    _, eval_tf = get_transforms(img_size)
    return DataLoader(EvalDataset(samples, eval_tf), batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, collate_fn=eval_collate,
                      pin_memory=torch.cuda.is_available())


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device,
             compute_hd95: bool = True, use_amp: bool = True,
             max_batches: Optional[int] = None) -> Tuple[Dict, List[Dict]]:
    model.eval()
    records: List[Dict] = []
    amp = use_amp and device.type == "cuda"
    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
        logits = logits.float()
        for i, gt in enumerate(batch["mask"]):
            up = F.interpolate(logits[i:i + 1], size=gt.shape, mode="bilinear", align_corners=False)
            pred = (up.argmax(dim=1)[0] == 1).cpu().numpy()
            rec = per_image_metrics(pred, gt > 0, compute_hd95=compute_hd95)
            rec["id"] = batch["id"][i]
            rec["label"] = batch["label"][i]
            records.append(rec)
    return summarize(records), records


def save_records(records: List[Dict], path: str) -> None:
    cols = ["id", "label", "gt_area", "pred_area", "dice", "iou", "precision", "recall",
            "area_ratio", "hd95", "detected", "false_positive_image", "tp", "fp", "fn", "tn"]
    pd.DataFrame(records)[cols].to_csv(path, index=False)


def main(argv: Optional[Sequence[str]] = None) -> None:
    from protocol_v2.models import build_model

    p = argparse.ArgumentParser(description="Evaluate a protocol-v2 checkpoint on a dataset.")
    p.add_argument("--run_dir", required=True, help="Run folder with config_resolved.yaml and best_model.pth")
    p.add_argument("--data_dir", required=True, help="Dataset folder with images/ and masks/")
    p.add_argument("--tag", required=True, help="Name used in the output files, e.g. busbra")
    p.add_argument("--checkpoint", default="best_model.pth")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--no_hd95", action="store_true")
    a = p.parse_args(argv)

    with open(os.path.join(a.run_dir, "config_resolved.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = dict(cfg["model"])
    model_cfg["pretrained"] = False                 # weights come from the checkpoint
    moe_cfg = dict(cfg.get("moe") or {})
    moe_cfg["warm_init"] = False
    model = build_model(model_cfg, moe_cfg)
    state = torch.load(os.path.join(a.run_dir, a.checkpoint), map_location="cpu")
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=True)
    model.to(device)

    samples = discover_samples(a.data_dir)
    loader = make_eval_loader(samples, cfg["data"]["img_size"], a.batch_size, a.num_workers)
    summary, records = evaluate(model, loader, device, compute_hd95=not a.no_hd95)
    with open(os.path.join(a.run_dir, f"{a.tag}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": a.checkpoint, "data_dir": a.data_dir, **summary}, f, indent=2)
    save_records(records, os.path.join(a.run_dir, f"{a.tag}_per_image.csv"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
