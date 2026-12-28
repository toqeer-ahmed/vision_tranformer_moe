"""Remote runner. CPU replay -> synthetic GPU smoke -> locked external inference.
Run all stages from repository root. No image-model retraining, no test adaptation.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE","1")
import argparse
import fcntl
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from PIL import __version__ as pillow_version
from selective_research.run import dump,digest,csv_out
from selective_research.policy import require
from .development import (verify_archive,load_inputs,candidates,develop,SELECTIVE_SHA,RELIABILITY_SHA,RUNS)
from .datasets import fetch,convert_oasbud,load_authorized,MD5,CONVERSION,GROUPING

REPO=Path(__file__).resolve().parents[1]
def code_hash():
    files=sorted(list(Path(__file__).parent.rglob("*.py"))+list((REPO/"selective_research").rglob("*.py")))
    return hashlib.sha256("".join(str(p.relative_to(REPO))+":"+digest(p)+"\n"
        for p in files if "__pycache__" not in p.parts).encode()).hexdigest()
def stable(path,obj):
    if path.exists():require(json.loads(path.read_text())==obj,"Frozen plan changed: "+str(path))
    else:dump(path,obj)
def archive(out,root,status):
    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!="checksums.json")
    dump(out/"checksums.json",{p.name:digest(p) for p in files})
    dest=root/("RETURN_multidomain_"+status+".zip");tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in [*files,out/"checksums.json"]:z.write(p,p.name)
    tmp.replace(dest)
    print("RETURN ZIP:",dest,flush=True)
    return dest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["develop","smoke","full"],required=True)
    for n in ("selective-archive","reliability-archive","prior","cache","weights","output"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--authorized-manifest",type=Path,default=None,
                   help="Optional separate approved, independent normal-inclusive cohort. See manifest instructions.")
    p.add_argument("--previous-policy-seal",type=Path,default=None,
                   help="Optional v1 policy seal; must match the recalibrated policy before OASBUD scoring.")
    p.add_argument("--download",action="store_true")
    p.add_argument("--accept-oasbud-research-license",action="store_true",
                   help="Confirm non-commercial research usage under author release CC BY-NC 4.0 license")
    p.add_argument("--batch-size",type=int,default=8)
    a=p.parse_args()
    for n in ("selective_archive","reliability_archive","prior","cache","weights","output","authorized_manifest","previous_policy_seal"):
        if getattr(a,n) is not None:setattr(a,n,getattr(a,n).expanduser().resolve())
    require(a.batch_size>0 and a.output!=a.prior and not a.output.is_relative_to(a.prior)
            and not a.output.is_relative_to(REPO),"Choose separate output outside repo and prior experiment")
    if a.stage=="full":require(a.accept_oasbud_research_license,"Review OASBUD CC BY-NC 4.0, then set ACCEPT_OASBUD_RESEARCH_LICENSE=True")
    root=a.output/a.stage;root.mkdir(parents=True,exist_ok=True,mode=0o700)
    lk=(root/".lock").open("a");fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    t=time.perf_counter()
    with verify_archive(a.selective_archive,SELECTIVE_SHA) as sel, verify_archive(a.reliability_archive,RELIABILITY_SHA) as rel:
        sm,rm,prior,cal,meta=load_inputs(sel,rel)
        plan=dict(code_sha256=code_hash(),selective_sha256=SELECTIVE_SHA,reliability_sha256=RELIABILITY_SHA,
            commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
            numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pillow=pillow_version,python=sys.version.split()[0],batch=a.batch_size,
            study="multidomain-v1.1",oasbud_md5=MD5,conversion=CONVERSION,oasbud_grouping=GROUPING,
            previous_policy_seal_sha256=digest(a.previous_policy_seal) if a.previous_policy_seal else None,
            authorized_manifest_sha256=digest(a.authorized_manifest) if a.authorized_manifest else None,
            checkpoint_hashes=sm["plan"]["checkpoint_hashes"],runs=[list(r) for r in RUNS],
            independent_label_use="No independent labels for fitting, choice, prompting, calibration or threshold selection.")
        # Stage-specific plan cannot silently be modified on resume.
        stable(root/"plan.json",plan)
        out=root/"return";out.mkdir(exist_ok=True,mode=0o700)
        if a.stage=="develop":
            q=candidates(sel);b=develop(q,prior,cal,out)
            dump(out/"manifest.json",dict(status="development_only",plan=plan,
                note="CPU feasibility; old flagged overlaps excluded, additional cross-development scan screen not performed",
                elapsed_seconds=time.perf_counter()-t))
            archive(out,root,"development");return
        from .independent import runtime,smoke,prep_development,screen_independent,inference,evaluate
        init,cfg,folders,rt=runtime(rm,a.weights,a.download,a.prior,meta)
        if a.stage=="smoke":
            smoke(init,cfg,folders,a.batch_size)
            dump(root/"manifest.json",dict(status="smoke_passed",plan=plan,runtime=rt,elapsed_seconds=time.perf_counter()-t,
                note="Synthetic RGB and box only; no independent cohort downloaded or scored"))
            print("SMOKE PASSED. Run full in same output.",flush=True);return
        sm_path=a.output/"smoke"/"manifest.json"
        require(sm_path.is_file(),"Run stage smoke before full")
        mf=json.loads(sm_path.read_text())
        require(mf["status"]=="smoke_passed" and mf["plan"]==plan and mf["runtime"]==rt,
                "Smoke identity/config mismatch; run smoke with identical settings in fresh output")
        # Retain reproducibility details and only export aggregate screen counts.
        with tempfile.TemporaryDirectory(dir=root,prefix="dev-release-") as temp:
            feats,exclude,notes,rosters=prep_development(a.cache,Path(temp),root,a.download,rm,a.prior)
        q=candidates(sel,exclude,rosters)
        # Fit locks before independent cohort download or reading its manifest CSV.
        # Recompute in a temporary directory so a failed resume never overwrites a frozen policy.
        with tempfile.TemporaryDirectory(dir=root,prefix="policy-") as temp:
            tmp=Path(temp)
            b=develop(q,prior,cal,tmp)
            lockfile=tmp/"locked_multidomain_policy.json"
            seal=dict(sha256=digest(lockfile),development_cross_screen=notes)
            if a.previous_policy_seal:
                require(json.loads(a.previous_policy_seal.read_text())==seal,
                        "v1 sealed policy differs; stop before independent scoring")
                print("Previous policy seal matches exactly",flush=True)
            stable(root/"policy_seal.json",seal)
            import shutil
            for file in tmp.iterdir():
                dest=out/file.name
                if dest.exists():
                    require(digest(dest)==digest(file),"Previously sealed development output differs")
                else:shutil.copyfile(file,dest)
        lockfile=out/"locked_multidomain_policy.json"
        del q
        print("POLICIES LOCKED",digest(lockfile),flush=True)
        private=root/"private";private.mkdir(exist_ok=True,mode=0o700)
        samples,groups,meta_o=convert_oasbud(fetch(a.cache,a.download),private/"oasbud_release")
        print("OASBUD identity audit:",json.dumps({k:meta_o[k] for k in
            ("lesion_records","images","source_reported_patients","published_id_groups",
             "lesion_records_per_id_histogram","grouping_status")}),flush=True)
        if not meta_o["group_bootstrap_allowed"]:
            print("WARNING: Published-ID count differs from source; OASBUD grouped estimates descriptive only; CIs withheld.",flush=True)
        cohorts=[(samples,groups,meta_o)]
        if a.authorized_manifest:
            v=load_authorized(a.authorized_manifest)
            require(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",v[2]["dataset"]) is not None,"Invalid cohort name")
            cohorts.append(v)
        # All cohorts and exclusion rules frozen before new scores. For multiple
        # new cohorts, screen each against the others and all development images.
        from sam_research.public_split import features
        cf={d["dataset"]:features(s) for s,g,d in cohorts}
        prepared=[];screen={}
        for s,g,d in cohorts:
            name=d["dataset"]
            keep,cl,n,_=screen_independent(s,g,feats,{k:v for k,v in cf.items() if k!=name})
            screen[name]={"release":d,"screen":n}
            prepared.append((name,keep,cl,d.get("group_bootstrap_allowed",True)))
        stable(root/"cohort_seal.json",screen)
        # No model inference on overlap-flagged groups. Save all scores only after
        # every new cohort and both locked calibration arms have been evaluated.
        tables={};all_d=[];all_r=[]
        for name,s,g,allow_bootstrap in prepared:
            dest=private/name;dest.mkdir(exist_ok=True)
            target,lookup,raw,ref=inference(name,s,g,dest,init,cfg,folders,a.batch_size)
            tbs,d,r=evaluate(target,lookup,raw,ref,
                              {"multidomain":b["all_development"],"busi_only":b["busi_only"]},prior,cal,dest,
                              allow_group_bootstrap=allow_bootstrap)
            for k,v in tbs.items():tables.setdefault(k,[]).append(v)
            all_d.append(d);all_r.append(r)
        for k,v in tables.items():csv_out(out/("independent_"+k+".csv"),pd.concat(v,ignore_index=True))
        csv_out(out/"independent_per_image.csv",pd.concat(all_d,ignore_index=True))
        csv_out(out/"independent_risk_per_image.csv",pd.concat(all_r,ignore_index=True))
        scored_cohorts={}
        for d in all_d:
            x=d[d.evaluation.eq("multidomain") & d.method.eq("raw")].drop_duplicates("image")
            scored_cohorts[str(x.dataset.iloc[0])]=dict(images=int(x.image.nunique()),groups=int(x.cluster.nunique()),
                lesion_images=int(x.gt_area.gt(0).sum()),normal_images=int(x.gt_area.eq(0).sum()))
        dump(out/"manifest.json",dict(status="complete_locked_external",plan=plan,runtime=rt,scored_cohorts=scored_cohorts,
            policy_sha256=digest(lockfile),cohorts=screen,development_cross_screen=notes,
            locked_action_sha256={name:json.loads((private/name/"locked_actions.json").read_text())["sha256"] for name,_,_,_ in prepared},
            elapsed_seconds=time.perf_counter()-t,dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=REPO,text=True)),
            interpretation="New lesion-only independent cohort (normal specificity not estimable unless authorized external cohort has normals); screen not proof of independence or pretraining non-exposure. Conditional group bootstrap only where grouping is supported (otherwise descriptive and intervals withheld), not clinical performance. No tuning after test.",
            outputs="No scan images, masks, checkpoints, patient IDs or access token exported; per-image aliases are run-local."))
        archive(out,root,"full")
if __name__=="__main__":main()
