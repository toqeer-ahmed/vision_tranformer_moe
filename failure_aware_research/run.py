"""Two-stage failure-aware segmentation, followed by locked new-cohort inference."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE","1")
import argparse, fcntl, gc, hashlib, json, re, subprocess, sys, tempfile, time, zipfile
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from PIL import __version__ as pillow_version
from selective_research.run import digest,dump,csv_out
from multidomain_research.run import stable,code_hash as old_code_hash
from multidomain_research.development import verify_archive,load_inputs,candidates,SELECTIVE_SHA,RELIABILITY_SHA,SEEDS
from multidomain_research.policy import DOMAINS
from .policy import GENERATORS,fit,enriched,require
from . import localizer,analysis,datasets,migration
from .cache_reader import READER_ID

REPO=Path(__file__).resolve().parents[1]
from .provenance import MULTI_SHA,load_multidomain

def code_hash():
    return hashlib.sha256((old_code_hash()+"".join(str(p.relative_to(REPO))+":"+digest(p)+"\n"
        for p in sorted(Path(__file__).parent.rglob("*.py")))).encode()).hexdigest()

def archive(out,root):
    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!="checksums.json")
    dump(out/"checksums.json",{p.name:digest(p) for p in files})
    dest=root/"RETURN_failure_aware_full.zip";tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in [*files,out/"checksums.json"]:z.write(p,p.name)
    tmp.replace(dest)
    print("RETURN ZIP:",dest,flush=True)

def development_inputs(a,work,root,rm,multi):
    from sam_research.remote_gpu import public_inputs
    from sam_research.public_split import features,candidate_pairs
    from confidence_research.run import alias
    _,samples,_,_,_,_,provenance=public_inputs(a.cache,work,root,False,True,a.download)
    for ds in DOMAINS:
        require(provenance["releases"][ds]["files_sha256"]==rm["cohort_provenance"]["releases"][ds]["files_sha256"],"Development data changed "+ds)
    salt=(a.prior/"private_alias_key.txt").read_text()
    lookup={ds:{alias(salt,ds,"image",s.sample_id):s for s in v} for ds,v in samples.items()}
    feats={ds:features(v) for ds,v in samples.items()}
    exclusions={ds:set() for ds in samples};notes={}
    for x,y in combinations(sorted(samples),2):
        matches=set(candidate_pairs(feats[x],feats[y]))
        hashes={}
        for j,h in enumerate(feats[y][0]):hashes.setdefault(h,[]).append(j)
        matches|={(i,j) for i,h in enumerate(feats[x][0]) for j in hashes.get(h,[])}
        notes[x+"__"+y]=len(matches)
        for i,j in matches:
            for ds,z in ((x,i),(y,j)):exclusions[ds].add(alias(salt,ds,"image",samples[ds][z].sample_id))
    require(notes==multi["development_cross_screen"],"Old cross-cohort screen cannot reproduce")
    return samples,lookup,feats,exclusions,notes

def models(q):
    return {g:fit(q[q.generator.eq(g)]) for g in GENERATORS}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("smoke","full"),required=True)
    p.add_argument("--multidomain-archive",type=Path,help="Optional exact audited ZIP; pinned aggregate provenance used if omitted")
    for n in ("selective-archive","reliability-archive","prior","cache","weights","output"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--authorized-manifest",type=Path)
    p.add_argument("--resume-parser-fix-from",type=Path,help="Import only sealed development caches from the original interrupted run")
    p.add_argument("--download",action="store_true")
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--epochs",type=int,default=40)
    a=p.parse_args()
    for n,v in vars(a).items():
        if isinstance(v,Path):setattr(a,n,v.expanduser().resolve())
    require(1<=a.batch_size<=16 and a.epochs==40,"Frozen full recipe: 40 epochs, batch 1–16")
    require(not a.output.is_relative_to(REPO) and not a.output.is_relative_to(a.prior),"Output must be a separate location outside repo")
    root=a.output/a.stage;root.mkdir(parents=True,exist_ok=True,mode=0o700)
    lk=(root/".lock").open("a");fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    origin_lock=None
    if a.resume_parser_fix_from:
        origin=a.resume_parser_fix_from
        require(not a.output.is_relative_to(origin) and not origin.is_relative_to(a.output),"Migration must use a separate output directory")
        require((origin/"full/plan.json").is_file(),"Missing interrupted source plan")
        origin_lock=(origin/"full/.lock").open("r+")
        fcntl.flock(origin_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    t=time.perf_counter()
    mm,old_count,multi_evidence=load_multidomain(a.multidomain_archive)
    with verify_archive(a.selective_archive,SELECTIVE_SHA) as sel, verify_archive(a.reliability_archive,RELIABILITY_SHA) as rel:
        sm,rm,_,_,meta=load_inputs(sel,rel)
        plan=dict(study="failure-aware-v1",code_sha256=code_hash(),commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
            archives=dict(multidomain=MULTI_SHA,selective=SELECTIVE_SHA,reliability=RELIABILITY_SHA),prior_policy_sha256=mm["policy_sha256"],multidomain_evidence=multi_evidence,
            python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pillow=pillow_version,
            batch=a.batch_size,epochs=a.epochs,seeds=list(SEEDS),whu_revision=datasets.REVISION,
            authorized_manifest_sha256=digest(a.authorized_manifest) if a.authorized_manifest else None,
            endpoints="Primary: two_stage minus consistency lesion Dice and detection; split minus calibrated confidence Brier on identical masks. FP >1% separately. No threshold tuning on independent cohorts.")
        plan["csv_reader"]=READER_ID
        migration_data=None
        if a.resume_parser_fix_from:
            summary,old_runtime,bundles,items=migration.inspect(a.resume_parser_fix_from,plan)
            migration_data=(summary,old_runtime,bundles,items)
            plan["cache_migration"]=summary
            print("Verified original cache migration:",json.dumps(summary,sort_keys=True),flush=True)
        stable(root/"plan.json",plan)
        from multidomain_research.independent import runtime,smoke,flags,screen_independent,inference
        import torch
        init,cfg,folders,rt=runtime(rm,a.weights,a.download,a.prior,meta)
        if migration_data is not None:
            require(migration_data[1]==rt,"Corrected runtime differs from original")
        stable(root/"runtime.json",rt)
        if a.stage=="smoke":
            smoke(init,cfg,folders,a.batch_size)
            flags(torch,True)
            trunk=localizer.build_trunk(init["presence"]);head=localizer.build_head().cuda()
            with torch.no_grad():f=trunk(torch.zeros((2,3,224,224),device="cuda")).clone()
            loss=head(f).square().mean();loss.backward();require(torch.isfinite(loss).item(),"Head smoke failed")
            del trunk,head,f,loss;gc.collect();torch.cuda.empty_cache()
            dump(root/"manifest.json",dict(status="smoke_passed",plan=plan,runtime=rt))
            print("SMOKE PASSED. No independent scans evaluated.",flush=True);return
        mf=a.output/"smoke"/"manifest.json"
        require(mf.is_file(),"Run smoke first")
        require(json.loads(mf.read_text())==dict(status="smoke_passed",plan=plan,runtime=rt),"Smoke identity differs")
        private=root/"private";private.mkdir(exist_ok=True,mode=0o700)
        out=root/"return";out.mkdir(exist_ok=True,mode=0o700)
        if migration_data is not None:
            summary,_,bundles,items=migration_data
            migration.transfer(a.resume_parser_fix_from,root,bundles,items)
            stable(root/"head_seal.json",migration.read(a.resume_parser_fix_from/"full/head_seal.json"))
            stable(out/"cache_migration.json",summary)
        with tempfile.TemporaryDirectory(dir=private,prefix="dev-") as tmp:
            samples,lookup,feats,exclude,notes=development_inputs(a,Path(tmp),root,rm,mm)
            q=candidates(sel,exclude,{ds:set(v) for ds,v in lookup.items()})
            require(len(q)==old_count and len(q)==85794,"Old roster mismatch")
            native={s.sample_id:s for s in samples["busi"]}
            folds=json.loads((a.prior/"screened_busi.json").read_text())["folds"]
            require(len(folds)==5 and sorted(k for f in folds for k in f["test"])==sorted(native),"Original source split changed")
            flags(torch,True)
            trunk=localizer.build_trunk(init["presence"])
            keys,ff=localizer.encode(trunk,native,a.batch_size)
            heads,headmeta=localizer.train_heads(private/"heads",ff,keys,native,folds,SEEDS,a.epochs,a.batch_size)
            stable(root/"head_seal.json",headmeta);del ff
            parts=[]
            for ds in DOMAINS:
                x=q[q.dataset.eq(ds)].reset_index(drop=True)
                print("Development recovery",ds,len(x),flush=True)
                loc,_=localizer.candidates(ds,x,{k:lookup[ds][k] for k in x.image.unique()},trunk,heads,cfg,private/"dev_candidates"/ds,a.batch_size,True)
                parts.append(enriched(x,loc,True))
            q=pd.concat(parts,ignore_index=True)
            del parts,samples,lookup,native
            # Meta-policy LODO is descriptive: all four datasets already viewed.
            tab={}
            for ds in DOMAINS:
                p=models(q[q.dataset.ne(ds)])
                d,r=analysis.score_all(q[q.dataset.eq(ds)],p)
                for k,v in analysis.tables(d,r).items():tab.setdefault(k,[]).append(v)
                print("Development LODO completed",ds,flush=True)
            for k,v in tab.items():csv_out(out/("development_"+k+".csv"),pd.concat(v,ignore_index=True))
            p=models(q)
            stable(out/"locked_two_stage_policy.json",p)
            stable(root/"policy_seal.json",{"policy_sha256":digest(out/"locked_two_stage_policy.json"),"head_seal_sha256":digest(root/"head_seal.json"),"development_cross_screen":notes})
            del q
        print("POLICIES LOCKED",digest(out/"locked_two_stage_policy.json"),flush=True)
        # Only after lock, download/prepare the new public release and optional authorized release.
        # OASBUD already exposed: used only as an additional overlap-screen reference, never scored again.
        from multidomain_research.datasets import fetch,convert_oasbud,load_authorized
        from sam_research.public_split import features
        require((a.cache/"OASBUD_v1.mat").is_file(),"Previous OASBUD archive required for overlap screen")
        s,g,om=convert_oasbud(fetch(a.cache,False),private/"oasbud_screen")
        require(om["archive_sha256"]==mm["cohorts"]["oasbud"]["release"]["archive_sha256"],"OASBUD screen source changed")
        feats["oasbud"]=features(s);del s,g
        cohorts=[datasets.prepare(a.cache,private/"whu_masks",a.download)]
        if a.authorized_manifest:
            c=load_authorized(a.authorized_manifest)
            require(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",c[2]["dataset"]) and c[2]["dataset"]!="busi_whu","Invalid cohort name")
            require(any(x.label=="normal" for x in c[0]) and any(x.label=="lesion" for x in c[0]),"Optional cohort must include both labels")
            c[2]["group_bootstrap_allowed"]=True;cohorts.append(c)
        cf={m["dataset"]:features(s) for s,g,m in cohorts};prepared=[];screen={}
        for s,g,m in cohorts:
            name=m["dataset"];keep,cl,report,_=screen_independent(s,g,feats,{k:v for k,v in cf.items() if k!=name})
            screen[name]=dict(release=m,screen=report)
            prepared.append((name,keep,cl,m.get("group_bootstrap_allowed",False)))
        stable(root/"cohort_seal.json",screen)
        # Freeze all label-free actions before evaluating outcomes, including optional cohorts.
        actions={};todo=[]
        for name,s,g,allow in prepared:
            dest=private/name
            x,look,raw,ref=inference(name,s,g,dest,init,cfg,folders,a.batch_size)
            loc,recovery=localizer.candidates(name,x,look,trunk,heads,cfg,dest/"recovery",a.batch_size,False)
            lock=analysis.lock(enriched(x,loc),p)
            f=dest/"failure_actions.csv";h=dest/"failure_actions.json"
            if h.exists():
                require(f.is_file() and digest(f)==json.loads(h.read_text())["sha256"],"Actions cache corrupt")
                pd.testing.assert_frame_equal(pd.read_csv(f),lock,check_exact=False,rtol=1e-12,atol=1e-12)
            else:csv_out(f,lock);dump(h,dict(sha256=digest(f),rows=len(lock)))
            actions[name]=digest(f);todo.append((name,allow,x,loc,look,raw,ref,recovery,lock))
        stable(root/"action_seal.json",actions)
        tab={};dscores=[];rscores=[];counts={}
        for name,allow,x,loc,look,raw,ref,recovery,lock in todo:
            y=analysis.evaluate(x,loc,look,raw,ref,recovery)
            pd.testing.assert_frame_equal(analysis.lock(y,p),lock,check_exact=False,rtol=1e-12,atol=1e-12)
            d,r=analysis.score_all(y,p)
            for k,v in analysis.tables(d,r,allow).items():tab.setdefault(k,[]).append(v)
            dscores.append(d);rscores.append(r)
            v=d[d.method.eq("raw")].drop_duplicates("image")
            counts[name]=dict(images=len(v),groups=int(v.cluster.nunique()),lesion_images=int(v.gt_area.gt(0).sum()),normal_images=int(v.gt_area.eq(0).sum()))
        for k,v in tab.items():csv_out(out/("independent_"+k+".csv"),pd.concat(v,ignore_index=True))
        csv_out(out/"independent_per_image.csv",pd.concat(dscores,ignore_index=True))
        csv_out(out/"independent_risk_per_image.csv",pd.concat(rscores,ignore_index=True))
        dump(out/"localizer_training.json",headmeta)
        dump(out/"manifest.json",dict(status="complete_locked_external",plan=plan,runtime=rt,scored_cohorts=counts,cohorts=screen,
            policy_seal=json.loads((root/"policy_seal.json").read_text()),action_sha256=actions,
            elapsed_seconds=time.perf_counter()-t,dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=REPO,text=True)),
            caveats="WHU is lesion-only; scan-group summaries not patient estimates; no independent CIs without verified patient identifiers. New cohort untouched by this project conditional on overlap and training-data uncertainty. Development LODO not independent. No test tuning, clinical validation or equivalence claim.",
            outputs="No raw images, masks, weights or patient identifiers in return ZIP."))
        archive(out,root)
if __name__=="__main__":main()
