"""Run one SAM-family model under one prompting condition on one dataset.

    python -m sam_research.run --model_cfg sam_research/configs/models/medsam_vit_b.yaml \
        --condition oracle --dataset busi --data_dir <BUSI root> --out outputs/sam_research \
        [--split_file splits/busi_5fold_v1.json] [--limit 20] [--pred_mask_dir <dir>]

Conditions (never mixed in one table):
  oracle     boxes from the GROUND-TRUTH mask (one per component), several margins.
             Normal images get no prompt and are reported as not applicable.
  auto       no ground truth: SAM / SAM 2.1 automatic masks + rule R1; SAM 3 text prompts.
  predicted  boxes from a separate model's predicted masks (--pred_mask_dir, the
             box_generator output for this dataset: fold{k}/<id>.png); no ground truth.

Outputs under <out>/<model>/<condition>/<dataset>/<variant>/:
  masks/<id>.png (0/255), per_image.csv, summary.json; and run_metadata.json one level up.
"""

import argparse
import csv
import json
import os
import time
from typing import Dict, List

import numpy as np
import yaml
from PIL import Image

from sam_research import SAM_RESEARCH_VERSION
from sam_research.data import SegDataset, busi_fold_map
from sam_research.evaluation import flat_summary, image_record, summarize_records
from sam_research.postprocess import best_candidate_by_gt, select_r1, top1_above, union_above, union_masks
from sam_research.prompts import boxes_from_mask

PRIMARY_MARGIN = 0.05
ORACLE_MARGINS = (0.0, 0.05, 0.10, 0.20)
MIN_COMPONENT_AREA = 16
DEFAULT_TEXT_PROMPTS = ("breast lesion", "breast tumor", "mass")


def margin_tag(m: float) -> str:
    return f"margin{int(round(m * 100)):02d}"


class Writer:
    def __init__(self, root: str, save_masks: bool):
        self.root, self.save_masks = root, save_masks
        self.records: Dict[str, List[Dict]] = {}

    def add(self, variant: str, item, pred: np.ndarray, extra: Dict):
        rec = image_record(pred, item.mask > 0)
        rec.update(id=item.sample_id, label=item.label, patient_id=item.patient_id, **extra)
        self.records.setdefault(variant, []).append(rec)
        if self.save_masks:
            d = os.path.join(self.root, variant, "masks")
            os.makedirs(d, exist_ok=True)
            Image.fromarray(pred.astype(np.uint8) * 255).save(os.path.join(d, f"{item.sample_id}.png"))

    def flush(self) -> Dict[str, Dict]:
        out = {}
        for variant, recs in self.records.items():
            d = os.path.join(self.root, variant)
            os.makedirs(d, exist_ok=True)
            keys = list(recs[0].keys())
            with open(os.path.join(d, "per_image.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(recs)
            s = summarize_records(recs)
            with open(os.path.join(d, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(s, f, indent=2)
            out[variant] = flat_summary(s)
        return out


def load_pred_mask(pred_dir: str, sample_id: str, hw) -> np.ndarray:
    p = os.path.join(pred_dir, f"{sample_id}.png")
    if not os.path.exists(p):
        raise FileNotFoundError(f"predicted mask missing for {sample_id}: {p}")
    with Image.open(p) as im:
        m = np.asarray(im.convert("L")) > 127
    if m.shape != tuple(hw):
        raise ValueError(f"predicted mask {m.shape} != image {hw} for {sample_id}")
    return m


def run(args) -> Dict:
    import torch
    from sam_research.models import build
    from protocol_v2.provenance import environment_info, git_info, now_utc

    with open(args.model_cfg, encoding="utf-8") as f:
        mcfg = yaml.safe_load(f)
    ids = None
    if args.ids_file:
        with open(args.ids_file, encoding="utf-8") as f:
            ids = [l.strip() for l in f if l.strip()]
    ds = SegDataset(args.dataset, args.data_dir, ids)
    if args.limit:
        ds.samples = ds.samples[: args.limit]
    folds = busi_fold_map(args.split_file, args.data_dir) if (args.split_file and args.dataset == "busi") else {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(mcfg, device)
    cond = args.condition
    if cond == "oracle" or cond == "predicted":
        if "box" not in model.supports:
            raise SystemExit(f"{model.name} does not support box prompts")
    if cond == "auto" and not ({"auto", "text"} & model.supports):
        raise SystemExit(f"{model.name}: automatic condition UNSUPPORTED (box-only model); not run")

    root = os.path.join(args.out, mcfg["name"], cond, args.dataset)
    wr = Writer(root, not args.no_masks)
    oracle_sel = Writer(os.path.join(root, "_oracle_selection_upper_bound"), False) if cond == "auto" else None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start, t_embed, t_prompt, n_prompts_total = time.time(), 0.0, 0.0, 0
    text_prompts = tuple(args.text_prompts) if args.text_prompts else DEFAULT_TEXT_PROMPTS
    for k, item in enumerate(ds):
        hw = item.mask.shape
        extra = {"fold": folds.get(item.sample_id, "")}
        t0 = time.time(); model.set_image(item.image); t_embed += time.time() - t0
        t1 = time.time()
        if cond == "oracle":
            if not item.mask.any():
                for m in ORACLE_MARGINS:                      # not applicable: no lesion to box
                    wr.add(margin_tag(m), item, np.zeros(hw, bool), {**extra, "n_prompts": 0, "n_ignored_components": 0, "oracle_na": 1})
            else:
                for m in ORACLE_MARGINS:
                    boxes, ign = boxes_from_mask(item.mask, margin_frac=m, min_area=MIN_COMPONENT_AREA)
                    if mcfg["family"] == "sam3":
                        inst = [model.box_instances(b) for b in boxes]
                        native = union_masks([top1_above(i, model.NATIVE_THRESHOLD, hw) for i in inst], hw)
                        top1 = union_masks([top1_above(i, -1.0, hw) for i in inst], hw)
                        wr.add(margin_tag(m), item, native, {**extra, "n_prompts": len(boxes), "n_ignored_components": ign, "oracle_na": 0})
                        wr.add(margin_tag(m) + "_top1_any_score", item, top1, {**extra, "n_prompts": len(boxes), "n_ignored_components": ign, "oracle_na": 0})
                    else:
                        pred = union_masks([model.predict_box(b) for b in boxes], hw)
                        wr.add(margin_tag(m), item, pred, {**extra, "n_prompts": len(boxes), "n_ignored_components": ign, "oracle_na": 0})
                    n_prompts_total += len(boxes)
        elif cond == "predicted":
            # BUSI: the generator of the image's own test fold (never trained on it).
            # External cohorts: all five fold generators, one variant each, on one image embedding.
            gen_folds = [extra["fold"]] if args.dataset == "busi" else list(range(5))
            for gk in gen_folds:
                pm = load_pred_mask(os.path.join(args.pred_mask_dir, f"fold{gk}"), item.sample_id, hw)
                boxes, ign = boxes_from_mask(pm, margin_frac=PRIMARY_MARGIN, min_area=MIN_COMPONENT_AREA)
                if mcfg["family"] == "sam3":
                    pred = union_masks([top1_above(model.box_instances(b), model.NATIVE_THRESHOLD, hw) for b in boxes], hw)
                else:
                    pred = union_masks([model.predict_box(b) for b in boxes], hw)
                n_prompts_total += len(boxes)
                tag = margin_tag(PRIMARY_MARGIN) if args.dataset == "busi" else f"genfold{gk}_{margin_tag(PRIMARY_MARGIN)}"
                wr.add(tag, item, pred, {**extra, "generator_fold": gk, "n_prompts": len(boxes), "n_ignored_components": ign})
        else:  # auto
            if mcfg["family"] == "sam3":
                for p in text_prompts:
                    inst = model.text_instances(p)
                    tag = "text_" + p.replace(" ", "_")
                    wr.add(tag + "_union", item, union_above(inst, model.NATIVE_THRESHOLD, hw), {**extra, "n_instances": len(inst)})
                    wr.add(tag + "_top1", item, top1_above(inst, model.NATIVE_THRESHOLD, hw), {**extra, "n_instances": len(inst)})
            else:
                cands = model.candidates()
                wr.add("amg_rule_r1", item, select_r1(cands, hw), {**extra, "n_candidates": len(cands)})
                ub = best_candidate_by_gt(cands, item.mask)
                if ub is None and item.mask.any():      # no candidates: the upper bound is an empty mask, not a skipped image
                    ub = np.zeros(hw, bool)
                if ub is not None:
                    oracle_sel.add("amg_best_by_gt", item, ub, {**extra, "n_candidates": len(cands)})
        t_prompt += time.time() - t1
        if args.progress and (k + 1) % args.progress == 0:
            print(f"[{mcfg['name']}/{cond}/{args.dataset}] {k + 1}/{len(ds)} images", flush=True)

    summaries = wr.flush()
    if oracle_sel is not None and oracle_sel.records:
        summaries.update({f"ORACLE_SELECTION::{k}": v for k, v in oracle_sel.flush().items()})
    n = len(ds)
    meta = {
        "sam_research_version": SAM_RESEARCH_VERSION, "model": model.info(), "model_cfg": mcfg,
        "condition": cond, "dataset": args.dataset, "data_dir": args.data_dir, "n_images": n,
        "image_ids_sha_hint": f"{n} ids, first={ds.ids()[:1]}, last={ds.ids()[-1:]}",
        "split_file": args.split_file, "pred_mask_dir": args.pred_mask_dir,
        "oracle_margins": ORACLE_MARGINS if cond == "oracle" else None, "primary_margin": PRIMARY_MARGIN,
        "min_component_area": MIN_COMPONENT_AREA, "text_prompts": text_prompts if cond == "auto" else None,
        "limit": args.limit, "device": device,
        "timing_s": {"total": round(time.time() - t_start, 2), "embed_per_image": t_embed / max(n, 1),
                     "prompting_per_image": t_prompt / max(n, 1), "n_prompts": n_prompts_total},
        "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if device == "cuda" else None,
        "git": git_info(), "environment": environment_info(), "finished_utc": now_utc(),
        "summaries": summaries,
    }
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_cfg", required=True)
    p.add_argument("--condition", required=True, choices=["oracle", "auto", "predicted"])
    p.add_argument("--dataset", required=True, choices=["busi", "busbra", "breast", "bus_uclm", "external"])
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", default="outputs/sam_research")
    p.add_argument("--split_file", default=None)
    p.add_argument("--ids_file", default=None)
    p.add_argument("--pred_mask_dir", default=None)
    p.add_argument("--text_prompts", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no_masks", action="store_true")
    p.add_argument("--quiet_summary", action="store_true")
    p.add_argument("--progress", type=int, default=100)
    a = p.parse_args(argv)
    if a.condition == "predicted" and not a.pred_mask_dir:
        p.error("--pred_mask_dir is required for the predicted condition")
    if a.condition == "predicted" and a.dataset == "busi" and not a.split_file:
        p.error("--split_file is required for predicted/busi (each image uses its own test-fold generator)")
    meta = run(a)
    if a.quiet_summary:
        print(f"Finished {a.dataset} in {meta['timing_s']['total']} seconds", flush=True)
        return
    print(json.dumps({"timing_s": meta["timing_s"], "peak_gpu_mem_mb": meta["peak_gpu_mem_mb"],
                      "summaries": meta["summaries"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
