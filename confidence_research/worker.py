"""One foundation-model worker, isolated from the generator training environment."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from contextlib import nullcontext
import time

import numpy as np
from PIL import Image
from sam_research.evaluation import image_record
from sam_research.models import build
from .policy import boxes, variants

SAM3_SOURCE = "8a0d491a3db545df8ef4a72893a01dbb5de8a33d"


def digest(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2),encoding="utf8")
    tmp.replace(path)


def csv_out(path, rows):
    if not rows:
        raise ValueError("No prediction rows")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def load_native(image_path, masks):
    with Image.open(image_path) as im:
        image = np.array(im.convert("RGB"))
    gt = np.zeros(image.shape[:2], bool)
    for p in masks:
        with Image.open(p) as im:
            im = im.convert("L")
            if im.size != (gt.shape[1], gt.shape[0]):
                im = im.resize((gt.shape[1],gt.shape[0]), Image.Resampling.NEAREST)
            gt |= np.asarray(im) > 127
    return image, gt


def record(mask, gt, entry, method, name, extras=None, hd95=False):
    return dict(dataset=entry["dataset"], image=entry["image"], case=entry["case"],
                overlap_flagged_case=entry["overlap_flagged_case"], generator=entry["generator"],
                seed=entry["seed"], fold=entry["fold"], method=method, foundation=name,
                confidence=entry["confidence"], threshold=entry["threshold"],
                **(extras or {}), **image_record(mask, gt, compute_hd95=hd95))


def refine_image(model, image, raw_masks):
    """Embed an image once, cache exact prompts across generators/folds; no labels."""
    all_boxes = [boxes(raw) for raw in raw_masks]
    if any(all_boxes):
        model.set_image(image)
    cache = {}
    outputs = []
    for raw, prompts in zip(raw_masks, all_boxes):
        out = np.zeros_like(raw, bool)
        for box in prompts:
            if box not in cache:
                mask = np.asarray(model.predict_box(box), dtype=bool)
                if mask.shape != raw.shape:
                    raise ValueError("Foundation mask resolution mismatch")
                cache[box] = mask
            out |= cache[box]
        outputs.append(out)
    return outputs


def sam3_checkpoint(cfg, offline=False):
    from huggingface_hub import hf_hub_download
    # Existing local official weights are accepted only when explicitly supplied.
    if not cfg.get("checkpoint"):
        cfg["checkpoint"] = hf_hub_download("facebook/sam3", filename="sam3.pt",
                                             local_files_only=offline)
    return cfg


def run(plan_path, name, out, offline=False):
    import torch
    plan = json.loads(plan_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(plan["models"][name])
    device = "cpu" if name.startswith("boxfill") else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Foundation worker needs CUDA")
    if name == "sam3":
        cfg = sam3_checkpoint(cfg, offline)
    weight = digest(Path(cfg["checkpoint"])) if cfg.get("checkpoint") else None
    package = {"sam3":"sam3", "sam_vit_h":"segment-anything",
               "medsam_vit_b":"segment-anything","sam2.1_hiera_large":"SAM-2"}.get(name)
    version = None
    if package:
        dist = importlib.metadata.distribution(package)
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        revision = direct.get("vcs_info",{}).get("commit_id")
        version = dict(version=dist.version, source_commit=revision,
                       archive_sha=direct.get("archive_info",{}).get("hash"))
        if name=="sam3" and revision != SAM3_SOURCE:
            raise RuntimeError("SAM 3 source must match the pinned official Git revision")
    identity = dict(plan_sha=plan["plan_sha"], model=name, weight_sha256=weight,
                    package=version, torch=torch.__version__, python=os.sys.version.split()[0],
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                    autocast="bf16" if name=="sam3" else "none")
    lock = out/"worker_plan.json"
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise RuntimeError("Foundation weights, code or worker environment changed; use new output")
    dump(lock, identity)
    model = None
    for ds, jobs in plan["jobs"].items():
        path = out/f"{ds}.csv"
        marker = out/f"{ds}.json"
        n = sum(len(j["entries"]) for j in jobs)*3
        if marker.exists() and path.exists():
            previous = json.loads(marker.read_text())
            if previous["sha256"] == digest(path) and previous["rows"] == n:
                print("Reuse", name, ds, flush=True)
                continue
            raise RuntimeError("Worker results damaged; move this task aside before retry")
        if model is None:
            model = build(cfg, device)
        start = time.perf_counter()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rows = []
        for i, job in enumerate(jobs):
            image, gt = load_native(job["image_path"], job["mask_paths"])
            raw = []
            for e in job["entries"]:
                with Image.open(e["raw_path"]) as im:
                    raw.append(np.asarray(im.convert("L")) > 127)
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if name=="sam3" else nullcontext()
            with torch.inference_mode(), ctx:
                refined = refine_image(model, image, raw)
            for e, r, pred in zip(job["entries"], raw, refined):
                masks, extra = variants(r, pred, e["confidence"], e["threshold"])
                for method, mask in masks.items():
                    rows.append(record(mask,gt,e,method,name,extra,plan["hd95"]))
            if (i+1)%100==0:
                print(name, ds, i+1, "/", len(jobs), flush=True)
        if device=="cuda":
            torch.cuda.synchronize()
        if len(rows)!=n:
            raise RuntimeError("Incomplete foundation rows")
        csv_out(path, rows)
        dump(marker,dict(rows=n,sha256=digest(path),seconds=time.perf_counter()-start,
                         peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else 0))
        print("Saved",name,ds,n,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--offline",action="store_true")
    a=p.parse_args()
    run(a.plan,a.model,a.out,a.offline)

if __name__=="__main__":
    main()
