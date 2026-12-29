"""False-positive constrained lesion recovery; development first, independent only if authorized."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE","1")
import argparse
import fcntl
import gc
import hashlib
import json
import re
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from . import dense,policy,analysis

FAIL_SHA="a06a0d6661a706c2df436a6b6ebda0ee21b6543cf4560c4cafaea7dc1f9812d2"
FAIL_CODE="b8b9ca5ddbbe73f0b276a647c065e7ae6d786d471891d2e9c5c43e63938d4926"
FAIL_POLICY="bcb6bb0ded041c20ad8a161259020f2f5a2bd8a274294d0c4b028b208c7571b3"
REPO=Path(__file__).resolve().parents[1]
SEEDS=(42,123,2026)
DOMAINS=("busi","busbra","breast","bus_uclm")

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def load_json(path):return json.loads(path.read_text())

def locate(base,prior,corrected):
    from failure_aware_research.provenance import resolve_archive,MULTI_SHA
    from multidomain_research.development import SELECTIVE_SHA,RELIABILITY_SHA
    roots=(base,Path.home()/"Downloads",REPO)
    return {
        "failure":resolve_archive(corrected/"RETURN_failure_aware_full.zip",roots,FAIL_SHA),
        "selective":resolve_archive(base/"selective_refinement_v1/full/RETURN_selective_refinement_full.zip",roots,SELECTIVE_SHA),
        "reliability":resolve_archive(prior/"RETURN_reliability_full.zip",roots,RELIABILITY_SHA),
        "multidomain":resolve_archive(base/"multidomain_v1/full/RETURN_multidomain_full.zip",roots,MULTI_SHA)}

def code_hash(old):
    from selective_research.run import digest
    files=sorted(Path(__file__).parent.rglob("*.py"))
    return hashlib.sha256((old+"".join(str(p.relative_to(REPO))+":"+digest(p)+"\n" for p in files)).encode()).hexdigest()

def prior_localizer(root,q):
    """Strict read of old scored caches; never run old SAM again on development."""
    from multidomain_research.independent import valid_cache
    from failure_aware_research.cache_reader import read_localizer
    parts=[]
    for ds,x in q.groupby("dataset"):
        for k in sorted(x.image.unique()):
            d=root/ds/k
            require(valid_cache(d),"Missing sealed old localizer bundle: "+str(d))
            r=read_localizer(d/"localizer.csv",True)
            require(r.dataset.eq(ds).all() and r.image.eq(k).all(),"Wrong prior cache key")
            parts.append(r)
    r=pd.concat(parts,ignore_index=True)
    require(not r.duplicated(policy.LKEYS).any(),"Duplicate prior localizer")
    expected=q[policy.LKEYS].drop_duplicates()
    require(len(r)==len(expected) and len(expected.merge(r,on=policy.LKEYS,validate="one_to_one"))==len(expected),"Missing prior recovery records")
    return r.rename(columns={k:"old_"+k.removeprefix("loc_") for k in r if k.startswith("loc_")}).rename(columns={"old_probability":"old_presence"})

def combine_old(spatial,old):
    # Prior old candidate masks and confidence are exact stored values; old box
    # localization is a re-inference from the hash-checked original box head.
    keep=[k for k in old if k not in policy.LKEYS]
    x=spatial.drop(columns=[k for k in keep if k in spatial]).merge(old,on=policy.LKEYS,validate="one_to_one",indicator=True)
    require(len(x)==len(spatial)==len(old) and x._merge.eq("both").all(),"Old candidate mismatch")
    return x.drop(columns="_merge")

def bundle(q,old_policy):
    return {g:policy.fit(q[q.generator.eq(g)],old_policy[g]["loc_threshold"]) for g in policy.GENERATORS}

def write_tables(out,tag,d,q,allow=False):
    from selective_research.run import csv_out
    for k,t in analysis.tables(d,q,allow).items():csv_out(out/(tag+"_"+k+".csv"),t)

def candidate_features(q):
    # Pseudonymous, image-level scores only. No coordinates, pixels, file paths or case IDs.
    cols=policy.KEYS+["cluster","gt_area","initial_empty","old_presence","new_presence","spatial_score",
        "heat_agreement","alternate_confidence","old_pred_area","dense_pred_area","heat_pred_area",
        "alternate_pred_area","box_iou","old_box_iou"]
    if "partition" in q:cols.append("partition")
    r=q[cols].copy();r["dense_box_present"]=q.box.notna();r["old_box_present"]=q.old_box.notna()
    return r

def readiness(d):
    """Provisional development engineering target, not a clinical safety test."""
    p=analysis.paired(d);p=p[p.method.eq("dense_joint")];results={}
    for g,x in p.groupby("generator"):
        fp=x[x.endpoint.eq("fp_gt1pct")]
        dice=x[x.endpoint.eq("dice")]
        det=x[x.endpoint.eq("detected_any")]
        ok=len(fp[fp.groups.ge(5)])>=2 and (fp.delta_pp<=3+1e-9).all() and (dice.delta_pp>=-1-1e-9).all() and (det.delta_pp>=-1-1e-9).all() and det.delta_pp.mean()>=1
        results[g]=dict(development_target_met=bool(ok),equal_domain_detection_gain_pp=float(det.delta_pp.mean()),
            worst_normal_fp_change_pp=float(fp.delta_pp.max()) if len(fp) else None,
            criterion=">=1 pp equal-domain detection gain; each domain <=3 pp FP increase, <=1 pp Dice/detection loss; >=2 domains with >=5 normal groups; descriptive")
    return results

def score_base(q,lookup,raw,ref):
    """Recompute independent segmentation outcomes only after label-free lock."""
    from failure_aware_research.localizer import gt_mask
    from multidomain_research.independent import load_mask
    from sam_research.evaluation import image_record
    result=[]
    for key,x in q.groupby("image"):
        truth=gt_mask(lookup[key])
        for r in x.to_dict("records"):
            k=(r["generator"],r["seed"],r["fold"],r["image"])
            r["gt_area"]=int(truth.sum())
            for name,paths in [("raw",raw),("ref",ref)]:
                m=image_record(load_mask(paths[k]),truth,False)
                require(m["pred_area"]==r[name+"_pred_area"],"Independent raw/ref drift")
                r.update({name+"_"+u:m[u] for u in policy.METRICS})
            result.append(r)
    return pd.DataFrame(result)

def independent(a,root,out,plan,pol,spatial_heads,old,trunk,init,cfg,folders,devfeats,previous,mm):
    from multidomain_research.datasets import load_authorized,fetch,convert_oasbud
    from multidomain_research.independent import screen_independent,inference
    from failure_aware_research.datasets import prepare
    from sam_research.public_split import features
    from selective_research.run import csv_out,digest
    from multidomain_research.run import stable
    if not a.authorized_manifest:return {},None
    # Verify cohort eligibility, then screen every previously exposed dataset.
    require(digest(a.authorized_manifest)==plan["authorized_manifest_sha256"],"Independent manifest changed")
    manifest=load_json(a.authorized_manifest)
    require(manifest.get("permission_confirmed") is True,"Explicit research permission required")
    name=manifest.get("dataset","")
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",name) is not None and name.lower() not in (*DOMAINS,"oasbud","busi_whu","whu","bus_uc","bus-uc","breast-usg","breast_lesions_usg"),"Reserved or invalid cohort name")
    samples,groups,release=load_authorized(a.authorized_manifest)
    require(any(s.label=="normal" for s in samples) and any(s.label=="lesion" for s in samples),"Normal-inclusive new cohort required")
    with tempfile.TemporaryDirectory(dir=root/"private",prefix="screen-") as tmp:
        tmp=Path(tmp)
        o,_,om=convert_oasbud(fetch(a.cache,False),tmp/"oasbud")
        require(om["archive_sha256"]==mm["cohorts"]["oasbud"]["release"]["archive_sha256"],"Prior OASBUD release changed")
        w,_,wm=prepare(a.cache,tmp/"whu",False)
        require(wm["content_sha256"]==previous["cohorts"]["busi_whu"]["release"]["content_sha256"],"Prior WHU release changed")
        refs={**devfeats,"oasbud":features(o),"busi_whu":features(w)}
        keep,cl,screen,_=screen_independent(samples,groups,refs)
    require(len({cl[s.sample_id] for s in keep if s.label=="normal"})>=20 and len({cl[s.sample_id] for s in keep if s.label=="lesion"})>=20,
            "Fewer than 20 retained groups per class; stop independent evaluation. Acquire additional data.")
    stable(root/"cohort_seal.json",dict(release=release,screen=screen))
    dest=root/"private"/name
    q,lookup,raw,ref=inference(name,keep,cl,dest,init,cfg,folders,a.batch_size)
    props,paths=dense.proposals(name,q,lookup,trunk,spatial_heads,old,cfg,dest/"spatial",a.batch_size,True)
    f=policy.lock(policy.enrich(q,props),pol)
    # Export anonymized locked decisions (no reference outcomes) and verify replay.
    lock_file=out/"independent_locked_actions.csv"
    if lock_file.exists():
        pd.testing.assert_frame_equal(pd.read_csv(lock_file,dtype={"image":str}),f)
    else:csv_out(lock_file,f)
    stable(root/"action_seal.json",dict(sha256=digest(lock_file),records=len(f)))
    y=score_base(q,lookup,raw,ref)
    p=dense.score_proposals(props,paths,lookup,("heat","dense","old"))
    e=policy.enrich(y,p,True);pd.testing.assert_frame_equal(policy.lock(e,pol),f)
    d=policy.score(e,pol);write_tables(out,"independent",d,e,True)
    csv_out(out/"independent_per_image.csv",d)
    csv_out(out/"independent_candidate_features.csv",candidate_features(e))
    return dict(release=release,screen=screen),dict(images=len(keep),groups=len(set(cl.values())),normal_images=sum(s.label=="normal" for s in keep),lesion_images=sum(s.label=="lesion" for s in keep))

def archive(out,root):
    from selective_research.run import digest,dump
    fs=sorted(p for p in out.iterdir() if p.is_file() and p.name!="checksums.json")
    dump(out/"checksums.json",{p.name:digest(p) for p in fs})
    dest=root/"RETURN_fp_recovery_full.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in [*fs,out/"checksums.json"]:z.write(p,p.name)
    tmp.replace(dest)
    print("RETURN ZIP:",dest,flush=True)

def main():
    from selective_research.run import digest,dump,csv_out
    from multidomain_research.development import verify_archive,load_inputs,candidates,SELECTIVE_SHA,RELIABILITY_SHA
    from failure_aware_research.provenance import MULTI_SHA,load_multidomain
    from failure_aware_research.run import code_hash as previous_code,development_inputs
    from multidomain_research.run import stable
    from multidomain_research.independent import runtime,smoke
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--stage",choices=("smoke","full"),required=True)
    p.add_argument("--download",action="store_true")
    p.add_argument("--authorized-manifest",type=Path)
    p.add_argument("--batch-size",type=int,default=8)
    a=p.parse_args();a.base=a.base.expanduser().resolve()
    require(1<=a.batch_size<=8,"RTX A2000 batch limit")
    a.cache=a.base/"public_archives";a.weights=a.base/"weights";a.prior=a.base/"reliability_v1/full"
    corrected=a.base/"failure_aware_v1_parserfix/full"
    require(a.base.is_dir() and not a.base.is_relative_to(REPO),"Use existing private research base outside repo")
    outbase=a.base/"fp_recovery_v1";outbase.mkdir(mode=0o700,exist_ok=True)
    root=outbase/a.stage;root.mkdir(mode=0o700,exist_ok=True)
    f=(outbase/".lock").open("a");fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    t=time.perf_counter()
    if a.authorized_manifest:a.authorized_manifest=a.authorized_manifest.expanduser().resolve()
    paths=locate(a.base,a.prior,corrected)
    require(previous_code()==FAIL_CODE,"Previous scientific source changed; do not modify frozen packages")
    with verify_archive(paths["failure"],FAIL_SHA) as fail, verify_archive(paths["selective"],SELECTIVE_SHA) as sel, verify_archive(paths["reliability"],RELIABILITY_SHA) as rel:
        previous=json.loads(fail.read("manifest.json"));old_policy=json.loads(fail.read("locked_two_stage_policy.json"))
        heads_meta=json.loads(fail.read("localizer_training.json"))
        require(previous["status"]=="complete_locked_external" and previous["policy_seal"]["policy_sha256"]==FAIL_POLICY,"Wrong prior failure-aware result")
        require(load_json(corrected/"plan.json")==previous["plan"] and load_json(corrected/"policy_seal.json")==previous["policy_seal"],"Original corrected cache plan or policy changed")
        mm,old_count,evidence=load_multidomain(paths["multidomain"])
        sm,rm,_,_,meta=load_inputs(sel,rel)
        init,cfg,folders,rt=runtime(rm,a.weights,a.download,a.prior,meta)
        require(rt==previous["runtime"],"Original inference runtime differs")
        import scipy
        plan=dict(study="fp-recovery-v1",code_sha256=code_hash(FAIL_CODE),commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
                  prior_archive_sha256={k:digest(v) for k,v in paths.items()},previous_policy=FAIL_POLICY,batch=a.batch_size,epochs=40,
                  seeds=list(SEEDS),grid=list(policy.GRID),heat_threshold=dense.HEAT_THRESHOLD,agreement=policy.AGREEMENT,fp_margin=policy.FP_MARGIN,
                  scipy=scipy.__version__,external_go_rule="both generators meet predeclared development holdout engineering target; otherwise do not open new cohort",authorized_manifest_sha256=digest(a.authorized_manifest) if a.authorized_manifest else None,
                  recipe="frozen ResNet18 L2/L3 spatial head; source BUSI folds only; 75/25 development group holdout and development LODO; no external fitting")
        stable(outbase/"plan.json",plan);stable(outbase/"runtime.json",rt)
        old=dense.old_heads(corrected/"private/heads",heads_meta)
        trunk=dense.make_trunk(init["presence"])
        if a.stage=="smoke":
            smoke(init,cfg,folders,a.batch_size)
            from multidomain_research.independent import flags
            flags(torch,True);m=dense.make_head().cuda()
            with torch.no_grad():aa,bb,_=trunk(torch.zeros((2,3,224,224),device="cuda"))
            z,pr=m(aa,bb);target=torch.zeros_like(z);target[0,8:16,8:16]=1
            loss=dense.loss_fn(z,pr,target,.5);loss.backward()
            require(z.shape==(2,28,28) and pr.shape==(2,) and torch.isfinite(loss).item(),"Actual dense head smoke failed")
            require(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in m.parameters()),"No head gradients")
            stable(root/"manifest.json",dict(status="smoke_passed",plan=plan))
            print("SMOKE PASSED — no cohort evaluation.",flush=True);return
        require(load_json(outbase/"smoke/manifest.json")==dict(status="smoke_passed",plan=plan),"Run matching smoke first")
        private=root/"private";private.mkdir(mode=0o700,exist_ok=True);out=root/"return";out.mkdir(mode=0o700,exist_ok=True)
        dest=root/"RETURN_fp_recovery_full.zip"
        if dest.exists():
            print("Already complete:",dest,flush=True);return
        with tempfile.TemporaryDirectory(dir=private,prefix="dev-") as tmp:
            samples,lookup,devfeats,exclude,notes=development_inputs(a,Path(tmp),root,rm,mm)
            q=candidates(sel,exclude,{ds:set(v) for ds,v in lookup.items()})
            require(len(q)==old_count==85794 and set(q.dataset)==set(DOMAINS),"Development roster changed")
            folds=load_json(a.prior/"screened_busi.json")["folds"]
            source={s.sample_id:s for s in samples["busi"]}
            require(len(folds)==5 and sorted(k for f in folds for k in f["test"])==sorted(source),"Source OOF roster changed")
            heads,train_meta=dense.train_heads(trunk,source,folds,SEEDS,private/"heads",a.batch_size)
            stable(out/"localizer_training.json",train_meta)
            old_rows=prior_localizer(corrected/"private/dev_candidates",q)
            pieces=[]
            for ds in DOMAINS:
                x=q[q.dataset.eq(ds)].reset_index(drop=True)
                props,masks=dense.proposals(ds,x,{k:lookup[ds][k] for k in x.image.unique()},trunk,heads,old,cfg,private/"spatial"/ds,a.batch_size)
                scored=dense.score_proposals(props,masks,lookup[ds])
                scored=combine_old(scored,old_rows[old_rows.dataset.eq(ds)])
                pieces.append(policy.enrich(x,scored,True))
                print("Development spatial scoring complete",ds,len(x),flush=True)
            q=pd.concat(pieces,ignore_index=True);del pieces,old_rows
            part=policy.partition(q);q["partition"]=part
            csv_out(out/"development_candidate_features.csv",candidate_features(q))
            train=q[q.partition.eq("select")];hold=q[q.partition.eq("holdout")];require(len(train)>0 and len(hold)>0,"Empty development holdout")
            pol=bundle(train,old_policy)
            stable(out/"locked_fp_policy.json",pol)
            # Final policy is selected on fixed 75% groups, not retuned on holdout.
            d=policy.score(hold,pol);write_tables(out,"development_holdout",d,hold)
            csv_out(out/"development_holdout_per_image.csv",d)
            decision=readiness(d);stable(out/"development_readiness.json",decision);del d
            for ds in DOMAINS:
                local=bundle(q[q.dataset.ne(ds)],old_policy)
                stable(out/("lodo_policy_"+ds+".json"),local)
                x=q[q.dataset.eq(ds)];d=policy.score(x,local);write_tables(out,"development_lodo_"+ds,d,x)
                csv_out(out/("development_lodo_"+ds+"_per_image.csv"),d);del d
            print("FINAL POLICY LOCKED",digest(out/"locked_fp_policy.json"),flush=True)
            del q,train,hold,samples,lookup;gc.collect()
        eligible=all(v["development_target_met"] for v in decision.values()) and set(decision)==set(policy.GENERATORS)
        if a.authorized_manifest and eligible:
            cohort,counts=independent(a,root,out,plan,pol,heads,old,trunk,init,cfg,folders,devfeats,previous,mm)
            external_status="evaluated_after_development_gate"
        else:
            cohort,counts={},None
            external_status="no_authorized_new_cohort" if not a.authorized_manifest else "development_go_no_go_failed_new_cohort_not_opened"
            print("Independent validation not run:",external_status,flush=True)
        status="complete_locked_external" if counts else "complete_development_only"
        dump(out/"manifest.json",dict(status=status,plan=plan,runtime=rt,prior_failure_sha256=FAIL_SHA,
            policy_sha256=digest(out/"locked_fp_policy.json"),development_cross_screen=notes,development_readiness=decision,
            cohort=cohort,independent_counts=counts,external_status=external_status,action_seal=load_json(root/"action_seal.json") if counts else None,
            elapsed_seconds=time.perf_counter()-t,dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=REPO,text=True)),
            caveats="Development cohorts already exposed; LODO tests gates not unseen training hospitals. Prior BUSI grouping provisional. Relative normal FP constraint is not clinical safety. External results conditional on authenticated patient groups/overlap screen. No inference of normals from negative masks. No novel superiority or Q1 claim. No raw images, masks, patient IDs, weights or keys in ZIP."))
        archive(out,root)
if __name__=="__main__":main()
