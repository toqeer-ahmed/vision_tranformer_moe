"""GPU validation reconstruction + paired replay of the completed reliability study.

No training of image models and no target inference. Fit each policy on its own
source validation split BEFORE reading target prediction tables. Private inputs
remain outside Git. Results are exploratory, not independent confirmation.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import argparse
import fcntl
import gc
import hashlib
import json
import sys
import tempfile
import time
import zipfile
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from .policy import (KEYS, METRICS, pair, fit_policy, decision, candidate, require)

REPO = Path(__file__).resolve().parents[1]
PRIOR_SHA = "6855b1e9d12175df1f595298f868a670011a91f5177199df293fe7ff54d1d84d"
DATASETS = {"busi":(780,647), "busbra":(1875,1875), "breast":(256,252), "bus_uclm":(670,260)}
GENERATORS = ("swin_vanilla","deeplabv3")
FOUNDATIONS = ("sam_vit_h","sam2.1_hiera_large")
SEEDS = (42,123,2026)
POLICIES = ("selective_ridge","selective_no_presence")
BASES = ("raw","ungated","consistency_only","heuristic_consistency","presence_consistency")
ENDPOINTS = ("dice","iou","recall","precision","detected_any","detected_iou50","empty_pred","fp_any","fp_gt1pct")

def digest(path):
    with open(path,"rb") as f: return stream_digest(f)

def stream_digest(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()

def dump(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False))
    tmp.replace(path)

def csv_out(path,df):
    tmp=path.with_suffix(".tmp")
    df.to_csv(tmp,index=False)
    tmp.replace(path)

def archive_inputs(z):
    checks=json.loads(z.read("checksums.json"))
    require(set(z.namelist())==set(checks)|{"checksums.json"},"Unexpected ZIP entries")
    for n,sha in checks.items():
        with z.open(n) as f: require(stream_digest(f)==sha, "Archive member hash mismatch: "+n)
    m=json.loads(z.read("manifest.json"))
    require(m["status"]=="complete" and m["seeds"]==list(SEEDS) and
            set(FOUNDATIONS)<=set(m["completed_foundations"]), "Expected completed reliability archive")
    require(set(GENERATORS)<=set(m["settings"]["generators"]),"Missing generator")
    records=json.loads(z.read("training_provenance.json"))
    meta={(r["generator"],r["seed"],r["fold"]):r for r in records if r["direction"]=="forward"}
    val=pd.read_csv(z.open("validation_scores.csv"))
    val=val[(val.direction=="forward") & val.generator.isin(GENERATORS)].copy()
    require(val.role.eq("validation").all() and not val.duplicated(KEYS).any(),"Invalid validation table")
    return m,meta,val

def verify_checkpoint(prior, run, meta):
    g,s,f=run
    folder=prior/"training"/"forward"/g/f"fold{f}_seed{s}"
    marker=folder/"complete.json"
    require(marker.is_file(),"Missing saved checkpoint folder: "+str(folder)+
            ". Restore the prior run from remote storage; no automatic retraining.")
    row=json.loads(marker.read_text())
    require(not row["smoke"] and row["files"]==meta["files"], "Checkpoint identity differs from returned archive")
    for n in ("best.pt","history.csv"):
        require((folder/n).is_file() and digest(folder/n)==meta["files"][n],"Damaged/missing "+str(folder/n))
    return folder

def check_cache(root):
    m=root/"complete.json"
    if not m.is_file(): return False
    meta=json.loads(m.read_text())
    require(all((root/n).is_file() and digest(root/n)==h for n,h in meta["files"].items()),
            "Damaged cache: "+str(root)+"; use a new output folder")
    return True

def build_validation(root, prior, runs, manifest, meta, val, cache, weights, online, batch):
    # Heavy imports only here; policy/replay unit tests need no torch.
    import torch
    from protocol_v2.files import discover_samples
    from protocol_v2.splits import file_list_sha256
    from sam_research.public_data import fetch
    from sam_research.public_split import validate
    from sam_research.remote_gpu import swin_init, config_for, files_digest
    from confidence_research.run import alias, resnet_init
    from confidence_research.worker import load_native, refine_image
    from reliability_research.training import load_trained, segment_predictions
    from confidence_research.policy import agreement
    from sam_research.models import build
    from sam_research.evaluation import image_record
    require(torch.cuda.is_available(),"CUDA required for source-validation reconstruction")
    # Generator replay uses the original training runtime flags. The isolated
    # original SAM worker used fresh-process defaults; restore those for refinement.
    default_flags=(torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark,
                   torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                   torch.are_deterministic_algorithms_enabled(),
                   torch.is_deterministic_algorithms_warn_only_enabled())
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    sp=prior/"screened_busi.json"
    require(sp.is_file() and digest(sp)==manifest["source_split_sha256"],"Original screened BUSI split missing/changed")
    salt=(prior/"private_alias_key.txt").read_text()
    split=json.loads(sp.read_text())
    members={r["id"]:r["group"] for r in split["samples"]}
    validate(split["folds"],members)
    folders={r:verify_checkpoint(prior,r,meta[r]) for r in runs}
    init={"swin_vanilla":swin_init(weights,online)}
    if any(g=="deeplabv3" for g,_,_ in runs):
        init["deeplabv3"]=resnet_init(weights,online)
    for g,p in init.items():
        h=digest(p) if p.is_file() else files_digest(sorted(x for x in p.iterdir() if x.is_file()))
        require(h==manifest["initial_weights"][g],"Initialization differs: "+g)
    configs={}
    for name in FOUNDATIONS:
        cfg,h=config_for(name,weights,online)
        require(h==manifest["foundation_weights"][name],"Foundation weights differ: "+name)
        dist=distribution({"sam_vit_h":"segment-anything","sam2.1_hiera_large":"SAM-2"}[name])
        direct=json.loads(dist.read_text("direct_url.json") or "{}")
        pkg=dict(version=dist.version,source=direct.get("vcs_info",{}).get("commit_id"),
                 archive_hash=direct.get("archive_info",{}).get("hash"))
        old=manifest["worker_provenance"][name]
        require(pkg==old["package"] and str(torch.__version__)==old["torch"] and
                torch.cuda.get_device_name(0)==old["gpu"],
                "Foundation package / torch differs from prior evidence: "+name)
        configs[name]=cfg
    raw_tables=[]
    job_list={}
    with tempfile.TemporaryDirectory(dir=root,prefix="busi-") as tmp:
        source=Path(tmp)/"release"
        info=fetch("busi",cache,source,online)
        require(info["files_sha256"]==manifest["cohort_provenance"]["releases"]["busi"]["files_sha256"],
                "BUSI release differs")
        samples=discover_samples(source)
        lookup={s.sample_id:s for s in samples}
        require(len(samples)==780 and set(lookup)==set(members) and
                file_list_sha256(samples)==split["file_list_sha256"],"BUSI does not match frozen split")
        for g,s,f in runs:
            folder=root/"validation_raw"/g/f"fold{f}_seed{s}"
            folder.mkdir(parents=True,exist_ok=True)
            ids=split["folds"][f]["val"]
            expected=val[(val.generator==g)&(val.seed==s)&(val.fold==f)].set_index("image")
            aliases={alias(salt,"busi","image",key):key for key in ids}
            require(set(aliases)==set(expected.index),"Original validation IDs/salt differ")
            if not check_cache(folder):
                model=load_trained(g,init[g],folders[(g,s,f)])
                rows=[]
                for key,gt,raw,conf in segment_predictions(model,[lookup[k] for k in ids],batch):
                    ident=alias(salt,"busi","image",key)
                    rec=image_record(raw,gt,False)
                    prev=expected.loc[ident]
                    require(all(rec[x]==prev[x] for x in ("tp","fp","fn","tn","gt_area","pred_area")),
                            "Source replay mismatch in "+g+f"/{s}/{f}; investigate checkpoint/runtime")
                    require(np.isclose(conf,prev.confidence,atol=1e-5,rtol=1e-5),
                            "Source replay confidence drift; investigate runtime")
                    path=folder/(ident+".png")
                    Image.fromarray(raw.astype(np.uint8)*255).save(path)
                    rows.append(dict(generator=g,seed=s,fold=f,image=ident,
                          cluster=alias(salt,"busi","cluster",members[key]),overlap_flagged_case=0,
                          confidence=float(prev.confidence),presence_logit=float(prev.presence_logit),**rec))
                require(len(rows)==len(ids),"Incomplete source prediction")
                csv_out(folder/"raw.csv",pd.DataFrame(rows))
                dump(folder/"complete.json",{"files":{p.name:digest(p) for p in
                     [folder/"raw.csv",*sorted(folder.glob("*.png"))]}})
                del model;gc.collect();torch.cuda.empty_cache()
            raw=pd.read_csv(folder/"raw.csv")
            require(set(raw.image)==set(aliases),"Incomplete cached validation inputs")
            raw_tables.append(raw)
            # Use only validation images. Reuse each SAM image embedding across runs.
            for row in raw.to_dict("records"):
                key=aliases[row["image"]]
                job_list.setdefault(key,[]).append((row,folder/(row["image"]+".png")))
            print("Validation raw",g,s,f,len(raw),flush=True)
        all_raw=pd.concat(raw_tables,ignore_index=True)
        (torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark,
         torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)=default_flags[:4]
        torch.use_deterministic_algorithms(default_flags[4],warn_only=default_flags[5])
        validation={}
        for name,cfg in configs.items():
            dest=root/"validation_foundation"/name
            dest.mkdir(parents=True,exist_ok=True)
            if not check_cache(dest):
                torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter()
                refiner=build(cfg,"cuda")
                rows=[]
                for i,(key,jobs) in enumerate(sorted(job_list.items())):
                    sample=lookup[key]
                    image,gt=load_native(sample.image_path,sample.mask_paths)
                    raw_masks=[]
                    for _,path in jobs:
                        with Image.open(path) as im: raw_masks.append(np.asarray(im.convert("L"))>127)
                    with torch.inference_mode(): refined=refine_image(refiner,image,raw_masks)
                    for (row,_),raw,ref in zip(jobs,raw_masks,refined):
                        accept,iou,ratio=agreement(raw,ref)
                        rows.append(dict(**{k:row[k] for k in KEYS+["cluster","overlap_flagged_case"]},
                              consistency_accept=int(accept),mask_agreement_iou=iou,refined_area_ratio=ratio,
                              **image_record(ref,gt,False)))
                    if (i+1)%100==0: print("Validation refine",name,i+1,len(job_list),flush=True)
                require(len(rows)==len(all_raw),"Incomplete validation refinement")
                torch.cuda.synchronize()
                csv_out(dest/"ref.csv",pd.DataFrame(rows))
                dump(dest/"complete.json",dict(files={"ref.csv":digest(dest/"ref.csv")},
                    seconds=time.perf_counter()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20))
                del refiner;gc.collect();torch.cuda.empty_cache()
            q=pair(all_raw,pd.read_csv(dest/"ref.csv"))
            q["role"]="validation"
            validation[name]=q
    return validation

def summarize(df,keys):
    rows=[]
    for key,g in df.groupby(keys,sort=True,dropna=False):
        r=dict(zip(keys,key if isinstance(key,tuple) else [key]))
        r.update(images=int(g.image.nunique()),records=len(g),
                 lesion_images=int(g.loc[g.gt_area.gt(0),"image"].nunique()),
                 normal_images=int(g.loc[g.gt_area.eq(0),"image"].nunique()))
        for col in ENDPOINTS:
            t=g[g.gt_area.eq(0)] if col.startswith("fp_") else g[g.gt_area.gt(0)]
            t=t.dropna(subset=[col])
            r[col+"_pct"]=100*t[col].mean() if len(t) else np.nan
            r[col+"_cluster_pct"]=100*t.groupby("image")[col].mean().rename("value").to_frame().join(
                t[["image","cluster"]].drop_duplicates().set_index("image")).groupby("cluster").value.mean().mean() if len(t) else np.nan
            r[col+"_clusters"]=int(t.cluster.nunique())
        if "review_flag" in g:
            r["review_pct"]=100*g.review_flag.mean()
            r["use_ref_pct"]=100*g.use_ref.mean()
        rows.append(r)
    return pd.DataFrame(rows)

def export_candidate(q,p,kind):
    take,score,uncertain,flag=decision(q,p)
    cols=KEYS+["gt_area","cluster","overlap_flagged_case","confidence","presence_logit",
               "mask_agreement_iou","refined_area_ratio","consistency_accept"]
    r=q[cols].copy()
    for k in METRICS: r[k]=candidate(q,take,k)
    r["method"],r["use_ref"],r["predicted_dice_gain"]=kind,take.astype(int),score
    r["uncertainty"],r["review_flag"]=uncertain,flag.astype(int)
    require(not ((r.pred_area==0)&(q.raw_pred_area>0)).any(),"Policy erased a nonempty prediction")
    return r

def replay(z,policies,runs,dataset):
    """Called only AFTER policies are frozen; no fitting or threshold search here."""
    # Stream selected columns and methods, avoiding reading all 2M rows into RAM.
    use=KEYS+["dataset","foundation","method","gt_area","cluster","overlap_flagged_case",
        "confidence","presence_logit","mask_agreement_iou","refined_area_ratio","consistency_accept",*METRICS]
    parts=[]
    for chunk in pd.read_csv(z.open("per_image_forward_"+dataset+".csv"),usecols=use,chunksize=75000):
        chunk=chunk[chunk.generator.isin(GENERATORS)]
        keep=((chunk.foundation=="none")&chunk.method.eq("raw")) | (
               chunk.foundation.isin(FOUNDATIONS)&chunk.method.isin(BASES[1:]))
        parts.append(chunk.loc[keep])
    src=pd.concat(parts,ignore_index=True)
    require(not src.duplicated(KEYS+["foundation","method"]).any(),"Duplicate replay rows")
    raw=src[(src.foundation=="none")&src.method.eq("raw")]
    n,les=DATASETS[dataset]
    for g in GENERATORS:
        for seed in SEEDS:
            x=raw[(raw.generator==g)&(raw.seed==seed)]
            require(x.image.nunique()==n and x.loc[x.gt_area.gt(0),"image"].nunique()==les,
                    "Incomplete target image coverage")
            require(x.groupby("image").size().eq(1 if dataset=="busi" else 5).all(),
                    "Incorrect fold repetition")
    out=[]
    for name in FOUNDATIONS:
        ref=src[(src.foundation==name)&src.method.eq("ungated")]
        q=pair(raw,ref)
        # Retain exactly the archived raw/ungated/gated controls for each foundation.
        for method in BASES:
            x=raw if method=="raw" else src[(src.foundation==name)&src.method.eq(method)]
            require(len(x)==len(q),"Missing control: "+method)
            actual=set(map(tuple,x[KEYS].to_numpy()))
            require(actual==set(map(tuple,q[KEYS].to_numpy())),"Control pairing differs")
            y=x.copy();y["foundation"]=name
            out.append(y)
        for g,s,f in runs:
            x=q[(q.generator==g)&(q.seed==s)&(q.fold==f)]
            require(len(x)>0,"Missing replay fold")
            for kind in POLICIES:
                p=policies[(name,g,s,f,kind)]
                r=export_candidate(x,p,kind)
                r["foundation"]=name;r["dataset"]=dataset
                out.append(r)
    return pd.concat(out,ignore_index=True)

def paired(df,dataset):
    """Patient/group-mean paired contrasts. Bootstrap is conditional on fitted models."""
    rows=[]
    rng=np.random.default_rng(5091)
    for (g,f),allg in df.groupby(["generator","foundation"]):
        for kind in POLICIES:
            a=allg[allg.method==kind].set_index(KEYS)
            for ctrl in ("raw","ungated","consistency_only","presence_consistency"):
                b=allg[allg.method==ctrl].set_index(KEYS)
                require(a.index.is_unique and b.index.is_unique and len(a)==len(b) and a.index.isin(b.index).all(),"Unpaired contrast")
                b=b.reindex(a.index)
                for ep in ("dice","detected_any","fp_gt1pct","fp_any"):
                    z=(a[ep]-b[ep]).where(a.gt_area.eq(0) if ep.startswith("fp_") else a.gt_area.gt(0))
                    d=pd.DataFrame({"delta":z,"cluster":a.cluster}).dropna()
                    d=d.reset_index().groupby(["image","cluster"]).delta.mean().groupby("cluster").mean().to_numpy()
                    count=len(d)
                    ds=np.nan;lo=np.nan;hi=np.nan
                    if count: ds=d.mean()*100
                    if count>=10:
                        boot=d[rng.integers(0,count,size=(2000,count))].mean(1)*100
                        lo,hi=np.quantile(boot,[.025,.975])
                    rows.append(dict(dataset=dataset,generator=g,foundation=f,method=kind,reference=ctrl,
                                     endpoint=ep,n_clusters=count,delta_pp=ds,lo_pp=lo,hi_pp=hi))
    return pd.DataFrame(rows)

def risk_curve(df,dataset):
    rows=[]
    for (g,f,k),x in df[df.method.isin(POLICIES)].groupby(["generator","foundation","method"]):
        for t in (.25,.5,.75,.8,.9,1.01):
            keep=x.uncertainty<t
            for label,sub in (("lesion",x.gt_area.gt(0)),("normal",x.gt_area.eq(0))):
                for retained in (True,False):
                    q=x[sub & (keep if retained else ~keep)]
                    denom=int(sub.sum())
                    rows.append(dict(dataset=dataset,generator=g,foundation=f,method=k,threshold=t,
                         population=label,retained=retained,n=len(q),total=denom,
                         coverage=len(q)/denom if denom else np.nan,
                         dice_pct=100*q.dice.mean() if label=="lesion" else np.nan,
                         detection_pct=100*q.detected_any.mean() if label=="lesion" else np.nan,
                         fp_gt1pct_pct=100*q.fp_gt1pct.mean() if label=="normal" else np.nan))
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("prior","archive","cache","weights","output"):p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--mode",choices=("smoke","full"),required=True)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--download",action="store_true")
    p.add_argument("--allow-source-code-drift",action="store_true",help="Exploratory only; after reviewing drift")
    a=p.parse_args()
    for x in ("prior","archive","cache","weights","output"):
        setattr(a,x,getattr(a,x).expanduser().resolve())
    require(a.archive.is_file(),"Missing prior RETURN_reliability_full.zip: "+str(a.archive))
    require(digest(a.archive)==PRIOR_SHA,"Archive differs from independently audited ZIP")
    require(a.prior.is_dir(),"Missing prior experiment directory")
    require(not a.output.is_relative_to(REPO) and not a.output.is_relative_to(a.prior),
            "Use a new output directory outside repo and prior results")
    require(a.batch_size>0,"Invalid batch size")
    root=a.output/a.mode;root.mkdir(parents=True,exist_ok=True,mode=0o700)
    lock=(root/".lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.cache.mkdir(parents=True,exist_ok=True);a.weights.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        m,meta,val=archive_inputs(z)
        import torch
        from reliability_research.run import code_hash
        from protocol_v2.provenance import git_info
        current=code_hash()
        require(current==m["settings"]["code_sha256"] or a.allow_source_code_drift,
                "Historical source hash differs. Inspect prior dirty checkout; only explicit override allows exploratory replay.")
        runs=[(g,s,f) for g in GENERATORS for s in SEEDS for f in range(5)]
        if a.mode=="smoke":runs=runs[:1]
        # Source checkpoint and source alias/split identity frozen before cache or policy fit.
        gi=git_info()
        plan=dict(prior_zip_sha256=PRIOR_SHA,prior_commit=m["commit"],prior_code_sha256=m["settings"]["code_sha256"],
            current_legacy_code_sha256=current,git={k:gi[k] for k in ("commit","branch","dirty")},allow_source_code_drift=a.allow_source_code_drift,
            new_code_sha256=hashlib.sha256("".join(digest(x) for x in sorted(Path(__file__).parent.glob("*.py"))).encode()).hexdigest(),
            source_split_sha256=m["source_split_sha256"],runs=[list(x) for x in runs],foundations=list(FOUNDATIONS),
            batch=a.batch_size,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,python=sys.version.split()[0],gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            mode=a.mode,checkpoint_hashes={f"{g}/{s}/{f}":meta[(g,s,f)]["files"]["best.pt"] for g,s,f in runs},
            interpretation="Exploratory replay of previously inspected cohorts; not independent confirmation.")
        pf=root/"plan.json"
        if pf.exists():
            saved=json.loads(pf.read_text())
            # Notebook output alone may change dirty status; executable content
            # is separately hashed and cannot change on resume.
            test=dict(plan,git=dict(plan["git"],dirty=saved["git"]["dirty"]))
            require(saved==test,"Frozen plan changed; use a new output directory")
            plan=saved
        else:dump(pf,plan)
        if a.mode=="full":
            smoke=a.output/"smoke/manifest.json"
            require(smoke.is_file(),"Run smoke in the same OUTPUT first")
            sm=json.loads(smoke.read_text())
            require(sm["status"]=="smoke_passed" and all(sm["plan"][k]==plan[k] for k in
                ("prior_zip_sha256","current_legacy_code_sha256","new_code_sha256","batch","torch","gpu",
                 "source_split_sha256","allow_source_code_drift","foundations","numpy","pandas","python")),
                "Smoke plan mismatch; use new output and rerun smoke")
        t=time.perf_counter()
        validation=build_validation(root,a.prior,runs,m,meta,val,a.cache,a.weights,a.download,a.batch_size)
        policies={};exports=[]
        for name,q in validation.items():
            for g,s,f in runs:
                x=q[(q.generator==g)&(q.seed==s)&(q.fold==f)]
                require(len(x)>0,"Missing source-policy rows")
                for kind in POLICIES:
                    pol=fit_policy(x,use_presence=kind=="selective_ridge")
                    policies[(name,g,s,f,kind)]=pol
                    exports.append(dict(foundation=name,generator=g,seed=s,fold=f,method=kind,**pol))
        dump(root/"locked_policies.json",exports)
        if a.mode=="smoke":
            dump(root/"manifest.json",dict(status="smoke_passed",plan=plan,policies=len(exports),
                                          seconds=time.perf_counter()-t))
            print("SMOKE PASSED: no external scoring; run full now.",flush=True)
            return
        out=root/"return";out.mkdir(exist_ok=True)
        # Export source policy-development metrics (hashed IDs only) and locked models.
        for name,q in validation.items():csv_out(out/("source_validation_"+name+".csv"),q)
        dump(out/"locked_policies.json",exports)
        summaries=[];seed_summaries=[];fold_summaries=[];contrasts=[];curves=[];sensitivity=[]
        for dataset in DATASETS:
            print("Locked external replay",dataset,flush=True)
            d=replay(z,policies,runs,dataset)
            csv_out(out/("per_image_"+dataset+".csv"),d)
            cols=["dataset","generator","foundation","method"]
            summaries.append(summarize(d,cols));seed_summaries.append(summarize(d,cols+["seed"]))
            fold_summaries.append(summarize(d,cols+["seed","fold"]))
            sensitivity.append(summarize(d[d.overlap_flagged_case.eq(0)],cols))
            contrasts.append(paired(d,dataset));curves.append(risk_curve(d,dataset))
            del d;gc.collect()
        for n,frames in (("comparison",summaries),("per_seed",seed_summaries),("per_fold",fold_summaries),("paired_contrasts",contrasts),
                         ("risk_coverage_descriptive",curves),("overlap_sensitivity",sensitivity)):
            csv_out(out/(n+".csv"),pd.concat(frames,ignore_index=True))
        dump(out/"manifest.json",dict(status="complete_exploratory",plan=plan,policies=len(exports),
                 elapsed_seconds=time.perf_counter()-t,dirty_at_end=git_info()["dirty"],policy_sha256=digest(out/"locked_policies.json"),
                 validation_caches={n:json.loads((root/"validation_foundation"/n/"complete.json").read_text()) for n in FOUNDATIONS},
                 note="No fresh external model inference; matched exact previously archived candidates. Conditional cluster intervals; no p-values. Review flags never delete predictions."))
        dump(out/"checksums.json",{f.name:digest(f) for f in sorted(out.iterdir()) if f.name!="checksums.json"})
        dest=root/"RETURN_selective_refinement_full.zip"
        tmp=dest.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as result:
            for f in sorted(out.iterdir()):result.write(f,f.name)
        tmp.replace(dest)
        print("RETURN ZIP:",dest,"SHA256:",digest(dest),flush=True)

if __name__=="__main__":main()
