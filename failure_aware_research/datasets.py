"""Pinned BUSI-WHU B-mode benchmark, used only as a new external cohort."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .policy import require
from selective_research.run import digest

REPO_ID="huangjin520/busi-whu-seg"
REVISION="f5951a0a1c56590d2d2e0c4c56363196c308e1f9"
EXT={".bmp",".png",".jpg",".jpeg",".tif",".tiff"}

def paired(root):
    pairs=[]
    for split in ("train","validation","test"):
        images=root/split/"images";masks=root/split/"masks"
        require(images.is_dir() and masks.is_dir(),"Unexpected pinned WHU layout: "+split)
        ims=sorted(p for p in images.iterdir() if p.suffix.lower() in EXT)
        ms=[p for p in masks.iterdir() if p.suffix.lower() in EXT]
        index={p.stem:p for p in ms}
        require(len(index)==len(ms),"Duplicated WHU mask stem")
        used=set()
        for im in ims:
            key=im.stem+"_mask"
            require(key in index,"Missing exact WHU mask: "+im.name)
            used.add(key);pairs.append((split+"/"+im.stem,im,index[key]))
        require(used==set(index) and len(ims)>0,"Extra/missing masks in "+split)
    require(len({k for k,*_ in pairs})==len(pairs),"Duplicate WHU sample ID")
    return pairs

def prepare(cache,root,online):
    from huggingface_hub import snapshot_download
    from protocol_v2.files import Sample
    dest=cache/("busi_whu_"+REVISION[:12])
    print("Fetching pinned author-curated WHU data",REVISION,flush=True)
    snap=Path(snapshot_download(repo_id=REPO_ID,repo_type="dataset",revision=REVISION,
       allow_patterns=["*/images/*","*/masks/*","*/metadata.csv","README.md"],
       local_dir=str(dest),token=False,local_files_only=not online,max_workers=8))
    pairs=paired(snap)
    require(len(pairs)==927,"Unexpected WHU image count; no silently dropped scans")
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    samples=[];groups={};inventory=[]
    for i,(k,im,ma) in enumerate(pairs):
        with Image.open(im) as x,Image.open(ma) as y:
            a=np.asarray(y.convert("L"))
            require(x.size==y.size and a.any() and np.isin(a,[0,1,255]).all(),"Bad WHU mask: "+k)
        name=f"whu_{i:04d}";out=root/(name+"_mask.png")
        Image.fromarray((a>0).astype(np.uint8)*255).save(out)
        samples.append(Sample(name,str(im),[str(out)],"lesion"));groups[name]=name
        inventory.append([k,digest(im),digest(ma)])
    return samples,groups,dict(dataset="busi_whu",source="https://huggingface.co/datasets/"+REPO_ID,
        revision=REVISION,official_doi="10.17632/k6cpmwybk3.3",license="CC BY 4.0 (author release)",images=len(samples),normal_images=0,
        content_sha256=hashlib.sha256(json.dumps(inventory).encode()).hexdigest(),
        grouping_status="scan IDs only; duplicate-linked components, patient mapping unverified",
        group_bootstrap_allowed=False,independent_normal_endpoint=False,
        caveat="Independence conditional on overlap screen and unknown foundation pretraining; no patient-level inference.")
