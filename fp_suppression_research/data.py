"""Pinned, pseudonymous paired predicted-mask candidates; no GPU or image access."""
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

FP_SHA="f339425186ba4edb69b05873108a6ee40dedddb7bfd88c115982f8cdbde91771"
SELECTIVE_SHA="dedee87456cdc370546413d86d7addaba5d6fb130160e470b970ea21e1026a09"
DOMAINS=("busi","busbra","breast","bus_uclm")
GENERATORS=("swin_vanilla","deeplabv3")
KEY=["dataset","generator","seed","fold","image"]
CONFUSION=["tp","fp","fn","tn"]
METRICS=["dice","iou","recall","precision","detected_any","detected_iou50","fp_any","fp_gt1pct","empty_pred","pred_area","pred_frac",*CONFUSION]
COUNTS={"busi":779,"busbra":1868,"breast":255,"bus_uclm":581}

def require(ok,msg):
    if not ok:raise ValueError(msg)

def sha_file(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else stream_sha(f)

def stream_sha(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(2**20),b""):h.update(chunk)
    return h.hexdigest()

def verify(path,expected):
    require(sha_file(path)==expected,"Input archive hash mismatch: "+str(path))
    z=zipfile.ZipFile(path)
    try:
        names=z.namelist();checks=json.loads(z.read("checksums.json"))
        require(len(names)==len(set(names)) and set(names)==set(checks)|{"checksums.json"},"Unexpected ZIP members")
        for n,h in checks.items():
            with z.open(n) as f:require(stream_sha(f)==h,"Payload checksum mismatch: "+n)
        return z
    except BaseException:
        z.close();raise

def load(fp,sel):
    """Inner join onto exact audited 85,794-key roster; no silent filtering."""
    mf=json.loads(fp.read("manifest.json"))
    ms=json.loads(sel.read("manifest.json"))
    require(mf["status"]=="complete_development_only" and ms["status"]=="complete_exploratory","Unexpected previous status")
    require(mf["plan"]["prior_archive_sha256"]["selective"]==SELECTIVE_SHA,"Wrong selective parent")
    require(hashlib.sha256(fp.read("locked_fp_policy.json")).hexdigest()==mf["policy_sha256"],"Prior policy seal mismatch")
    F=pd.read_csv(fp.open("development_candidate_features.csv"),dtype={"image":str,"cluster":str})
    require(len(F)==85794 and not F.duplicated(KEY).any(),"Prior roster differs")
    require(F.groupby(["dataset","image"]).cluster.nunique().eq(1).all(),"Inconsistent groups")
    require(F.groupby(["dataset","cluster"]).partition.nunique().eq(1).all(),"Partition leakage")
    require(set(F.partition)=={"select","holdout"},"Unknown partition")
    require(set(F.dataset)==set(DOMAINS) and set(F.generator)==set(GENERATORS),"Wrong cohort/model roster")
    parts=[]
    cols=KEY+["foundation","method","gt_area","cluster","overlap_flagged_case","confidence","presence_logit","mask_agreement_iou","refined_area_ratio","consistency_accept",*METRICS]
    for ds in DOMAINS:
        f=F[F.dataset.eq(ds)].copy()
        require(f.image.nunique()==COUNTS[ds],"Wrong image count")
        keep=[]
        for x in pd.read_csv(sel.open("per_image_"+ds+".csv"),usecols=cols,dtype={"image":str,"cluster":str},chunksize=50000):
            x=x[x.foundation.eq("sam_vit_h")&x.method.isin(["raw","ungated"])]
            keep.append(x.merge(f[KEY],on=KEY,validate="many_to_one"))
        x=pd.concat(keep,ignore_index=True)
        require(not x.duplicated(KEY+["method"]).any(),"Duplicate source candidates")
        common=["gt_area","cluster","overlap_flagged_case"]
        r=x[x.method.eq("raw")][KEY+common+["confidence","presence_logit",*METRICS]].rename(columns={m:"raw_"+m for m in METRICS})
        s=x[x.method.eq("ungated")][KEY+common+["mask_agreement_iou","refined_area_ratio","consistency_accept",*METRICS]].rename(columns={m:"ref_"+m for m in METRICS}|{k:k+"_ref_check" for k in common})
        q=f.merge(r,on=KEY,validate="one_to_one",suffixes=("","_raw_check")).merge(s,on=KEY,validate="one_to_one")
        require(len(q)==len(f)==len(r)==len(s),"Missing source paired candidates")
        for k in ["gt_area","cluster"]:
            require(q[k].eq(q[k+"_raw_check"]).all() and q[k].eq(q[k+"_ref_check"]).all(),"Label/group mismatch")
        require(q.overlap_flagged_case.eq(0).all() and q.overlap_flagged_case_ref_check.eq(0).all(),"Overlapping group retained")
        require(q.raw_pred_area.eq(0).eq(q.initial_empty).all(),"Initial mask changed")
        require(q.consistency_accept.isin([0,1]).all(),"Invalid consistency flag")
        for p in ("raw_","ref_"):
            require(q[[p+k for k in CONFUSION]].ge(0).all().all(),"Negative confusion count")
            require((q[p+"tp"]+q[p+"fn"]).eq(q.gt_area).all() and (q[p+"tp"]+q[p+"fp"]).eq(q[p+"pred_area"]).all(),"Confusion mismatch")
        n=q["raw_tp"]+q["raw_fp"]+q["raw_fn"]+q["raw_tn"]
        require(n.gt(0).all() and n.eq(sum(q["ref_"+k] for k in CONFUSION)).all(),"Image geometry mismatch")
        q["pixels"]=n
        q["eligible"]=q.consistency_accept.eq(1)&q.raw_pred_area.gt(0)&q.ref_pred_area.gt(0)
        for m in METRICS:q["base_"+m]=np.where(q.eligible,q["ref_"+m],q["raw_"+m])
        # Reproduce prior raw/consistency confusion counts on precisely the screened roster.
        seen=[]
        for a in pd.read_csv(fp.open("development_lodo_"+ds+"_per_image.csv"),usecols=KEY+["method",*CONFUSION],dtype={"image":str},chunksize=100000):
            seen.append(a[a.method.isin(["raw","consistency"])])
        old=pd.concat(seen,ignore_index=True)
        for m,p in [("raw","raw_"),("consistency","base_")]:
            v=old[old.method.eq(m)].merge(q[KEY+[p+k for k in CONFUSION]],on=KEY,validate="one_to_one")
            require(len(v)==len(q),"Prior baseline coverage changed")
            for k in CONFUSION:require(v[k].eq(v[p+k]).all(),"Prior baseline drift "+k)
        parts.append(q)
        print("Verified screened paired candidates:",ds,len(q),flush=True)
    q=pd.concat(parts,ignore_index=True)
    # Validate label-free inputs separately. Some old candidate quality columns are
    # label-derived; never use them for fitting/inference features.
    good=["confidence","presence_logit","new_presence","old_presence","alternate_confidence","spatial_score","mask_agreement_iou","refined_area_ratio","raw_pred_frac","ref_pred_frac"]
    require(np.isfinite(q[good].to_numpy(float)).all(),"Nonfinite archived feature")
    for col in ["confidence","new_presence","old_presence","alternate_confidence","spatial_score","mask_agreement_iou","raw_pred_frac","ref_pred_frac"]:
        require(q[col].between(0,1).all(),"Invalid probability/fraction "+col)
    require(len(q)==85794 and not q.duplicated(KEY).any(),"Roster changed")
    return q,mf
