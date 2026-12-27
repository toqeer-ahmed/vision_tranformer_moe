"""Isolated foundation-model worker; same predicted boxes for paired ablations."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from confidence_research.worker import digest, dump, csv_out, load_native, refine_image, sam3_checkpoint, SAM3_SOURCE
from sam_research.models import build
from sam_research.evaluation import image_record
from .policy import refinement_masks
from contextlib import nullcontext
from importlib.metadata import distribution


def run(task, out, name, offline):
    plan = json.loads(task.read_text())
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(plan["models"][name])
    if name == "sam3":
        cfg = sam3_checkpoint(cfg, offline)
    weight_sha = digest(Path(cfg["checkpoint"])) if cfg.get("checkpoint") else None
    package = {"sam_vit_h":"segment-anything", "sam2.1_hiera_large":"SAM-2", "sam3":"sam3",
               "medsam_vit_b":"segment-anything"}.get(name)
    pkg = None
    if package:
        dist = distribution(package)
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        pkg = dict(version=dist.version, source=direct.get("vcs_info",{}).get("commit_id"),
                   archive_hash=direct.get("archive_info",{}).get("hash"))
        if name == "sam3" and pkg["source"] != SAM3_SOURCE:
            raise RuntimeError("SAM3 source differs from previously pinned version")
    device = "cpu" if name.startswith("boxfill") else "cuda"
    ident = dict(plan=plan["signature"], name=name, weight_sha256=weight_sha, package=pkg,
                 torch=torch.__version__, python=os.sys.version.split()[0], device=device,
                 gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                 autocast="bf16" if name=="sam3" else "none")
    lock = out/"worker.json"
    if lock.exists() and json.loads(lock.read_text()) != ident:
        raise RuntimeError("Foundation worker changed; use a new output root")
    dump(lock, ident)
    model = None
    for ds, jobs in plan["jobs"].items():
        path, marker = out/(ds+".csv"), out/(ds+".json")
        n = sum(5 if e["direction"]=="forward" else 2 for job in jobs for e in job["entries"])
        if marker.exists():
            meta = json.loads(marker.read_text())
            if meta["rows"] != n or digest(path) != meta["sha256"]:
                raise RuntimeError("Damaged worker evidence")
            continue
        if model is None:
            model = build(cfg, device)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        count = 0
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf8") as stream:
            writer = None
            for i,job in enumerate(jobs):
                image, gt = load_native(job["image_path"], job["mask_paths"])
                raw = []
                for e in job["entries"]:
                    with Image.open(e["raw_path"]) as im:
                        raw.append(np.asarray(im.convert("L"))>127)
                with torch.inference_mode(), (torch.autocast("cuda", dtype=torch.bfloat16) if name=="sam3" else nullcontext()):
                    refined = refine_image(model, image, raw)
                for e, r, pred in zip(job["entries"], raw, refined):
                    masks, info = refinement_masks(r, pred, e)
                    for method, mask in masks.items():
                        row = {k:v for k,v in e.items() if k!="raw_path"}
                        record = dict(**row, foundation=name, method=method, **info,
                                      **image_record(mask, gt, plan["hd95"]))
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(record))
                            writer.writeheader()
                        writer.writerow(record)
                        count += 1
                if (i+1)%100 == 0:
                    print(name, ds, i+1, "/",len(jobs),flush=True)
        if device=="cuda":
            torch.cuda.synchronize()
        if count!=n:
            raise RuntimeError("Incomplete refinement arm")
        tmp.replace(path)
        dump(marker,dict(rows=n,sha256=digest(path),seconds=time.perf_counter()-start,
                         peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else 0))
        print("Saved",name,ds,n,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--task",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--offline",action="store_true")
    a=p.parse_args()
    run(a.task,a.out,a.name,a.offline)
