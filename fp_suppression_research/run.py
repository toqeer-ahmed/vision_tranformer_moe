"""Run the locked archive-only developmental experiment. No GPU, data download, or external scoring."""
import os
# Keep linear algebra predictable and avoid CPU oversubscription in repeated grids.
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
import zipfile
import numpy as np
import pandas as pd
import sklearn
from . import data,policy,report

ROOT=Path(__file__).resolve().parents[1]

def dump(p,v):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(p)

def frame(p,v):
    tmp=p.with_suffix(p.suffix+".tmp");v.to_csv(tmp,index=False);tmp.replace(p)

def source_hash():
    h=hashlib.sha256()
    for p in sorted(Path(__file__).parent.rglob("*.py")):
        h.update(str(p.relative_to(ROOT)).encode()+b"\0"+p.read_bytes()+b"\0")
    return h.hexdigest()

def git_info():
    try:
        return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,stderr=subprocess.DEVNULL,text=True).strip(),
            dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True)))
    except (OSError,subprocess.CalledProcessError):return dict(commit=None,dirty=None)

def locate(base,name,expected):
    candidates=[base/"fp_recovery_v1/full"/name,base/"selective_refinement_v1/full"/name,base/name,
                Path.home()/"Downloads"/name]
    for p in candidates:
        if p.is_file() and data.sha_file(p)==expected:return p
    for root in (base,Path.home()/"Downloads"):
        if not root.is_dir():continue
        for p in sorted(root.glob("*/full/"+name)):
            if p.is_file() and data.sha_file(p)==expected:return p
        for p in sorted(root.glob(Path(name).stem+"*.zip")):
            if p.is_file() and data.sha_file(p)==expected:return p
    raise FileNotFoundError("Restore the exact audited "+name+" (sha256 "+expected+"), not a partial or renamed unrelated file.")

def scenarios(q):
    # Primary uses exact already-viewed 25% prior group holdout.
    yield "holdout",q[q.partition.eq("select")],q[q.partition.eq("holdout")],2
    # Leave-one-domain-out tests meta-policy transfer only. At least one adequately
    # supported normal domain is required; record weak support when two unavailable.
    for ds in data.DOMAINS:yield "lodo_"+ds,q[q.dataset.ne(ds)],q[q.dataset.eq(ds)],1

def fit_evaluate(q,out):
    all_summary=[];all_seed=[];all_pairs=[];readiness=None;partitions=[]
    for tag,dev,test,minnorm in scenarios(q):
        print("Policy experiment",tag,"candidate records",len(dev),len(test),flush=True)
        dev=dev.copy();test=test.copy();dev["partition_role"]=policy.inner_partition(dev,tag);test["partition_role"]="evaluate"
        cols=["dataset","cluster"]
        sets=[set(map(tuple,x[cols].drop_duplicates().to_numpy())) for x in (dev[dev.partition_role.eq("fit")],dev[dev.partition_role.eq("calibrate")],test)]
        data.require(not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]),"Group partition leak")
        partitions.append(pd.concat([dev[cols+["partition_role"]],test[cols+["partition_role"]]]).drop_duplicates().assign(evaluation=tag))
        bundle={}
        for g in data.GENERATORS:
            fit=dev[dev.generator.eq(g)&dev.partition_role.eq("fit")];cal=dev[dev.generator.eq(g)&dev.partition_role.eq("calibrate")]
            print("Fitting",g,len(fit),"threshold calibration",len(cal),flush=True)
            models=policy.fit_models(fit)
            bundle[g]=policy.fit_policy(cal,models,minnorm)
        # Freeze the complete policy before reading evaluation OUTCOMES.
        policy_file=out/(tag+"_locked_policy.json")
        dump(policy_file,bundle)
        lock=data.sha_file(policy_file)
        d=report.score(test,bundle,tag)
        data.require(data.sha_file(policy_file)==lock,"Policy modified while scoring")
        frame(out/(tag+"_per_image.csv"),d)
        s=report.summary(d,["dataset","generator","method"]).assign(evaluation=tag)
        se=report.summary(d,["dataset","generator","method","seed"]).assign(evaluation=tag)
        p=report.paired(d).assign(evaluation=tag)
        all_summary.append(s);all_seed.append(se);all_pairs.append(p)
        if tag=="holdout":
            readiness=report.readiness(p)
            frame(out/"development_readiness.csv",readiness)
            print(readiness[readiness.method.eq("joint")].to_string(index=False),flush=True)
    frame(out/"comparison.csv",pd.concat(all_summary,ignore_index=True));frame(out/"per_seed.csv",pd.concat(all_seed,ignore_index=True))
    frame(out/"paired_contrasts.csv",pd.concat(all_pairs,ignore_index=True));frame(out/"group_partitions.csv",pd.concat(partitions,ignore_index=True))
    return readiness

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base",type=Path,default=Path.home()/"breast_us")
    ap.add_argument("--fp-archive",type=Path);ap.add_argument("--selective-archive",type=Path)
    ap.add_argument("--output",type=Path)
    a=ap.parse_args();t=time.perf_counter();base=a.base.expanduser().resolve()
    root=(a.output or base/"fp_suppression_v1/full").expanduser().resolve()
    data.require(not root.is_relative_to(ROOT),"Results must stay outside the code repository")
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    lock=(root/".lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fp=a.fp_archive or locate(base,"RETURN_fp_recovery_full.zip",data.FP_SHA)
    sel=a.selective_archive or locate(base,"RETURN_selective_refinement_full.zip",data.SELECTIVE_SHA)
    plan=dict(study="fp-suppression-v1",source_sha256=source_hash(),prior_fp_sha256=data.FP_SHA,prior_selective_sha256=data.SELECTIVE_SHA,
        git=git_info(),versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),
        suppression_grid=list(policy.SUP_GRID),refinement_grid=list(policy.REF_GRID),lesion_loss_pp=1.,normal_fp_increase_pp=0.,
        target_fp_reduction_pp=10.,role="exploratory development only, already exposed domains; no independent data access")
    plan_path=root/"plan.json"
    if plan_path.exists():data.require(json.loads(plan_path.read_text())==plan,"Frozen run plan changed. Keep old outputs; use a new directory.")
    else:dump(plan_path,plan)
    archive=root/"RETURN_fp_suppression_full.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            cs=json.loads(z.read("checksums.json"))
            data.require(z.testzip() is None and set(z.namelist())==set(cs)|{"checksums.json"},"Completed ZIP corrupt")
            for n,h in cs.items():
                with z.open(n) as f:data.require(data.stream_sha(f)==h,"Completed ZIP checksum")
        print("Existing complete archive:",archive,flush=True);return
    out=root/"return";out.mkdir(mode=0o700,exist_ok=True)
    print("Verifying both exact audited archives",flush=True)
    with data.verify(fp,data.FP_SHA) as z,data.verify(sel,data.SELECTIVE_SHA) as s:q,prior=data.load(z,s)
    print("Input roster verified:",len(q),"prediction pairs,",q.groupby("dataset").image.nunique().to_dict(),flush=True)
    readiness=fit_evaluate(q,out)
    # Explicitly no actual new cohort and no clinical claim. This target only decides
    # whether the candidate merits an independently designed future experiment.
    joint=readiness[readiness.method.eq("joint")]
    dump(out/"manifest.json",dict(status="complete_development_only",plan=plan,prior_policy_sha256=prior["policy_sha256"],
        candidate_records=len(q),screened_images=q.groupby("dataset").image.nunique().to_dict(),
        locked_policy_sha256={p.name:data.sha_file(p) for p in sorted(out.glob("*_locked_policy.json"))},
        development_target_met_both=bool(len(joint)==2 and joint.development_target_met.all()),
        independent_status="not_attempted_archive_only_experiment",elapsed_seconds=time.perf_counter()-t,
        caveats="No masks generated or retrained; retrospective policy replay on exposed data. True normals and lesions from reference annotations only for fit/calibration/evaluation, never inference scoring. Prior grouping provisional; conditional group bootstrap is not a clinical inference. FP margin and target engineering only."))
    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!="checksums.json")
    dump(out/"checksums.json",{p.name:data.sha_file(p) for p in files})
    tmp=archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in [*files,out/"checksums.json"]:z.write(p,p.name)
    tmp.replace(archive)
    print("RETURN ZIP:",archive,flush=True)

if __name__=="__main__":main()
