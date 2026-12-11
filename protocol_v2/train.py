"""
Unified protocol-v2 trainer for all five architectures.

    python -m protocol_v2.train --config configs/protocol_v2/swin_vanilla.yaml --fold 0 --seed 42

What it does
  1. Loads the frozen split file and checks the dataset on disk against it.
  2. Trains a 2-class model with the same optimiser / schedule / augmentation / loss as
     Phases 9B-12 (so differences come from the protocol, not from new tuning).
  3. Selects the checkpoint on a binary validation metric (default since v2.1: per-image Dice
     over validation images that contain a lesion, native resolution). No empty class can move
     this metric, and neither can the all-or-nothing score of normal images (see
     protocol_v2/AMENDMENT_v2.1_selection_metric.md).
  4. Evaluates the selected checkpoint on the BUSI test fold and on each external dataset
     listed under ``external`` - all at native resolution, with per-image CSVs.
  5. Writes run_metadata.json (git commit + dirty flag, split hash, env, timings).

External datasets are used ONLY after training finishes, by the selected checkpoint.
Nothing computed on them feeds back into training or selection.
"""

import argparse
import copy
import csv
import json
import os
import random
import shutil
import time
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from protocol_v2 import PROTOCOL_VERSION
from protocol_v2.data import TrainDataset, get_transforms
from protocol_v2.evaluate import evaluate, make_eval_loader, save_records
from protocol_v2.files import discover_samples, summarize_samples
from protocol_v2.models import build_model, count_parameters
from protocol_v2.provenance import environment_info, git_info, now_utc
from protocol_v2.splits import load_split, select_fold, split_sha256

SELECTION_METRICS = ("img_dice_all", "img_dice_lesion", "pooled_fg_dice", "pooled_fg_iou")


# ----------------------------------------------------------------------------- helpers
def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def _worker_init(worker_id: int) -> None:
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def deep_update(base: Dict, override: Dict) -> Dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str) -> Dict:
    """YAML config with optional ``base: <relative path>`` inheritance."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = deep_update(load_config(os.path.join(os.path.dirname(path), base)), cfg)
    return cfg


def apply_overrides(cfg: Dict, items: Sequence[str]) -> Dict:
    """Apply ``a.b.c=<yaml value>`` overrides (values are parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"Override must look like key=value, got '{item}'")
        node = cfg
        *path, leaf = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def build_loss(name: str):
    from evaluation.losses import CombinedSegmentationLoss
    if name not in ("focal_tversky", "combined", "dice"):
        raise ValueError(f"Unknown loss '{name}'")
    # "focal_tversky" = CE + FocalTversky(0.3, 0.7, 1.33) + 0.5 * Sobel boundary (as Phases 9B-12)
    return CombinedSegmentationLoss(loss_type=name, dice_weight=1.0)


def _fmt(x: float) -> str:
    return "nan" if x != x else f"{x:.4f}"


# ----------------------------------------------------------------------------- training
def run(cfg: Dict, fold: int, seed: int, out_root: str, overwrite: bool = False,
        smoke: Optional[Dict] = None) -> str:
    smoke = smoke or {}
    t0 = time.time()
    started = now_utc()
    data_cfg, train_cfg, model_cfg = cfg["data"], cfg["training"], cfg["model"]
    arch = model_cfg["architecture"]
    run_dir = os.path.join(out_root, cfg.get("experiment", arch), f"fold{fold}_seed{seed}")
    if os.path.exists(os.path.join(run_dir, "run_metadata.json")) and not overwrite:
        raise SystemExit(f"{run_dir} already holds a finished run; pass --overwrite to replace it.")
    if os.path.isdir(run_dir) and overwrite:
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)

    set_seed(seed, train_cfg.get("deterministic", True))
    device = torch.device(smoke.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    # ---- data
    split = load_split(data_cfg["split_file"])
    samples = discover_samples(data_cfg["busi_dir"])
    parts = select_fold(split, fold, samples)
    img_size = int(data_cfg.get("img_size", 224))
    train_tf, _ = get_transforms(img_size)
    gen = torch.Generator().manual_seed(seed)
    workers = int(train_cfg.get("num_workers", 2))
    train_loader = DataLoader(
        TrainDataset(parts["train"], train_tf), batch_size=int(train_cfg["batch_size"]),
        shuffle=True, num_workers=workers, worker_init_fn=_worker_init, generator=gen,
        pin_memory=device.type == "cuda", drop_last=False)
    val_loader = make_eval_loader(parts["val"], img_size, int(train_cfg["batch_size"]), workers)
    test_loader = make_eval_loader(parts["test"], img_size, int(train_cfg["batch_size"]), workers)

    # ---- model
    model = build_model(model_cfg, cfg.get("moe")).to(device)
    n_total, n_train = count_parameters(model)
    criterion = build_loss(train_cfg.get("loss", "focal_tversky")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["learning_rate"]),
                                  weight_decay=float(train_cfg["weight_decay"]))
    epochs = int(smoke.get("epochs") or train_cfg["num_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(train_cfg["num_epochs"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    has_aux = hasattr(model, "get_aux_loss") and arch == "swin_standard_moe"

    sel_metric = train_cfg.get("selection_metric", "img_dice_lesion")
    if sel_metric not in SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {SELECTION_METRICS}")
    patience = int(train_cfg["early_stopping_patience"])
    min_epochs = int(train_cfg.get("min_epochs", 0))
    limit = smoke.get("limit_batches")

    resolved = copy.deepcopy(cfg)
    resolved["run"] = {"fold": fold, "seed": seed}
    with open(os.path.join(run_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    print(f"[protocol_v2] {arch} fold {fold} seed {seed} on {device}: "
          f"train {len(parts['train'])} / val {len(parts['val'])} / test {len(parts['test'])}, "
          f"{n_total:,} params")

    history, best, best_epoch, bad_epochs = [], -1.0, 0, 0
    ckpt_path = os.path.join(run_dir, "best_model.pth")
    for epoch in range(1, epochs + 1):
        model.train()
        seg_sum = aux_sum = 0.0
        n_seen = 0
        for b_idx, (images, targets) in enumerate(train_loader):
            if limit is not None and b_idx >= limit:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                seg_loss = criterion(logits, targets)
                aux_loss = model.get_aux_loss() if has_aux else torch.zeros((), device=device)
                loss = seg_loss + aux_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {b_idx}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            bs = images.size(0)
            seg_sum += seg_loss.item() * bs
            aux_sum += float(aux_loss.item()) * bs
            n_seen += bs
        scheduler.step()

        val_summary, _ = evaluate(model, val_loader, device, compute_hd95=False,
                                  use_amp=use_amp, max_batches=limit)
        score = val_summary[sel_metric]
        improved = score > best
        if improved:
            best, best_epoch, bad_epochs = score, epoch, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "selection_metric": sel_metric, "selection_value": score}, ckpt_path)
        elif epoch > min_epochs:
            bad_epochs += 1

        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "train_seg_loss": seg_sum / max(n_seen, 1), "train_aux_loss": aux_sum / max(n_seen, 1),
               **{f"val_{k}": val_summary[k] for k in
                  ("img_dice_all", "img_dice_lesion", "pooled_fg_dice", "pooled_fg_iou",
                   "detection_rate", "empty_image_fp_rate")},
               "selected": int(improved)}
        history.append(row)
        print(f"  epoch {epoch:3d}  seg {row['train_seg_loss']:.4f}  aux {row['train_aux_loss']:.4f}  "
              f"val {sel_metric} {_fmt(score)}{'  *' if improved else ''}")
        if bad_epochs >= patience:
            print(f"  early stop: no improvement for {patience} epochs (best epoch {best_epoch})")
            break

    with open(os.path.join(run_dir, "history.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    # ---- final evaluation of the selected checkpoint
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["state_dict"])
    results = {}
    test_summary, test_records = evaluate(model, test_loader, device, use_amp=use_amp,
                                          max_batches=limit)
    save_records(test_records, os.path.join(run_dir, "busi_test_per_image.csv"))
    results["busi_test"] = test_summary

    for ext in cfg.get("external", []) or []:
        ext_samples = discover_samples(ext["data_dir"])
        loader = make_eval_loader(ext_samples, img_size, int(train_cfg["batch_size"]), workers)
        summary, records = evaluate(model, loader, device, use_amp=use_amp, max_batches=limit)
        save_records(records, os.path.join(run_dir, f"{ext['name']}_per_image.csv"))
        results[ext["name"]] = {**summary, "dataset_summary": summarize_samples(ext_samples)}

    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "experiment": cfg.get("experiment", arch), "architecture": arch, "fold": fold, "seed": seed,
        "split_file": data_cfg["split_file"], "split_sha256": split_sha256(data_cfg["split_file"]),
        "split_file_list_sha256": split["file_list_sha256"],
        "n_train": len(parts["train"]), "n_val": len(parts["val"]), "n_test": len(parts["test"]),
        "parameters_total": n_total, "parameters_trainable": n_train,
        "selection_metric": sel_metric, "best_epoch": best_epoch, "best_val_score": best,
        "epochs_run": len(history), "early_stopped": len(history) < epochs,
        "smoke_test": bool(smoke), "smoke_options": smoke or None,
        "device": str(device), "amp": use_amp,
        "git": git_info(), "environment": environment_info(),
        "started_utc": started, "finished_utc": now_utc(), "wall_time_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(run_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    t = results["busi_test"]
    print(f"[protocol_v2] done in {metadata['wall_time_s']} s. BUSI test: img Dice(all) "
          f"{_fmt(t['img_dice_all'])}, img Dice(lesion) {_fmt(t['img_dice_lesion'])}, "
          f"pooled FG IoU {_fmt(t['pooled_fg_iou'])}")
    for name, r in results.items():
        if name != "busi_test":
            print(f"  {name}: img Dice(lesion) {_fmt(r['img_dice_lesion'])}, "
                  f"pooled FG IoU {_fmt(r['pooled_fg_iou'])}, HD95 median {_fmt(r['hd95_median'])}")
    return run_dir


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Protocol-v2 training run (one fold, one seed).")
    p.add_argument("--config", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out_root", default="outputs/protocol_v2")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="Override config values, e.g. data.busi_dir=/kaggle/input/busi")
    g = p.add_argument_group("smoke test (never use for reported results)")
    g.add_argument("--smoke_epochs", type=int)
    g.add_argument("--smoke_limit_batches", type=int)
    g.add_argument("--smoke_device")
    a = p.parse_args(argv)

    cfg = apply_overrides(load_config(a.config), a.set)

    smoke = {k: v for k, v in {"epochs": a.smoke_epochs, "limit_batches": a.smoke_limit_batches,
                               "device": a.smoke_device}.items() if v is not None}
    run(cfg, a.fold, a.seed, a.out_root, a.overwrite, smoke)


if __name__ == "__main__":
    main()
