"""Reproducible GPU embedding extraction, development training, separately locked independent detector evaluation."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE","1")
import argparse,fcntl,hashlib,json,platform,subprocess,tempfile,time,zipfile,secrets
from pathlib import Path
import numpy as np
import pandas as pd
import scipy,sklearn
from PIL import Image
from . import data,model,evaluation as ev
from .data import require,sha_file,ID
REPO=Path(__file__).resolve().parents[1]

def dump(p,v):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)
def stable(p,v):
    if p.exists():require(json.loads(p.read_text())==v,"Frozen identity changed: "+str(p)+"; preserve outputs and use new directory")
    else:dump(p,v)
def csv(p,v):
    tmp=p.with_suffix(p.suffix+".tmp");v.to_csv(tmp,index=False);tmp.replace(p)
def source_hash():
    # Pin our code plus reused complete preprocessing/screening code.
    h=hashlib.sha256()
    own=sorted(Path(__file__).parent.rglob("*.py"))
    legacy=[REPO/p for p in ("sam_research/remote_gpu.py","sam_research/public_data.py","sam_research/public_split.py",
        "protocol_v2/data.py","protocol_v2/files.py","protocol_v2/splits.py","confidence_research/run.py",
        "fp_suppression_research/data.py","multidomain_research/independent.py","multidomain_research/datasets.py","failure_aware_research/datasets.py")]
    for p in sorted(own+legacy):h.update(str(p.relative_to(REPO)).encode()+b"\0"+p.read_bytes()+b"\0")
    return h.hexdigest()
def package(out,dest):
    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!="checksums.json")
    dump(out/"checksums.json",{p.name:sha_file(p) for p in files})
    tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in [*files,out/"checksums.json"]:z.write(p,p.name)
    tmp.replace(dest);print("RETURN ZIP:",dest,flush=True)
def check_zip(path):
    with zipfile.ZipFile(path) as z:
        checks=json.loads(z.read("checksums.json"))
        require(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(checks)|{"checksums.json"},"Archive members changed")
        for n,h in checks.items():
            with z.open(n) as f:
                hh=hashlib.sha256()
                for b in iter(lambda:f.read(2**20),b""):hh.update(b)
                require(hh.hexdigest()==h,"Result ZIP corrupted")

def identity(a,weight_hash):
    import torch,torchvision,transformers
    require(torch.cuda.is_available(),"Use the existing CUDA-enabled venv")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=REPO,text=True))
    # Notebook metadata and generated user files may be dirty. Source hash is the executable identity.
    return dict(study="lesion-presence-v1",code_sha256=source_hash(),archive_sha256=data.ARCHIVE_SHA,
       release_hashes=data.RELEASES,weights=weight_hash,batch=a.batch_size,git_commit=commit,
       versions=dict(python=platform.python_version(),torch=str(torch.__version__),torchvision=str(torchvision.__version__),
                     transformers=transformers.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
       gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,preprocess="L8 grayscale full frame 224 square resize, ImageNet norm, flip-averaged embeddings",
       arms={k:list(v) for k,v in model.ARMS.items()},primary=model.PRIMARY,ridge=model.RIDGE,dro_tau=model.DRO_TAU,grid=ev.GRID,sensitivity_floor=ev.SENS,
       lesion_loss=ev.LOSS,fp_target=ev.FP_TARGET,min_linked_groups=model.MIN_GROUPS,
       independent_gate="holdout: both generators primary mask target met AND >=.99 sensitivity at locked detector threshold in every lesion domain; LODO BUSI and BUS-UCLM no >1 pp lesion endpoint drop across either generator. Independent detection only; no new masks.",
       caveat="All public development cohorts previously exposed. Source hash and model weights fixed; report git dirtiness separately.")

def cache_embeddings(root,paths,v,wp,plan):
    # Source release + ordered aliased roster + image bytes + encoder settings.
    fp=dict(plan=plan,rows=len(v),ordered_sha=hashlib.sha256(v[ID].to_csv(index=False).encode()).hexdigest(),
            images_sha=hashlib.sha256("".join(sha_file(p) for p in paths).encode()).hexdigest())
    stable(root/"embedding_plan.json",fp)
    p=root/"embeddings.npz";seal=root/"embedding_seal.json"
    if seal.exists():
        require(p.is_file() and sha_file(p)==json.loads(seal.read_text())["sha256"],"Embedding cache damaged")
        with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in ("cnn","swin")}
    x=data.extract(paths,wp,plan["batch"])
    tmp=root/"embeddings.tmp.npz";np.savez_compressed(tmp,**x);tmp.replace(p)
    dump(seal,{"sha256":sha_file(p)})
    return x

def develop(v,roles,scenarios,union,arrays,out):
    # Fit every policy before scoring held-out outcomes. No winner selection.
    bundles={}
    fit_features={name:data.expanded(arrays,name) for name in ("cnn","swin","fused")}
    for tag in data.TAGS:
        role=roles[tag]
        i=np.flatnonzero(role=="fit");j=np.flatnonzero(role=="calibrate")
        fit=v.iloc[i].assign(role="fit");cal=v.iloc[j].assign(role="calibrate")
        min_domains=2 if tag=="holdout" else 1
        bundle={}
        for name,(encoder,mode) in model.ARMS.items():
            x=fit_features[encoder]
            head=model.fit_head(x[i],fit,mode)
            z=model.logits(x[j],head);c=model.fit_calibration(z,cal)
            score=model.probability(z,c)
            detector=ev.classifier_threshold(cal,score,min_domains)
            gate=ev.mask_calibration(union,cal,score,min_domains)
            bundle[name]=dict(encoder=encoder,head=head,calibration=c,detector=detector,mask=gate)
            print("Locked",tag,name,"fit domains",head["fit_domains"],"det",detector["threshold"],"mask",gate["threshold"],flush=True)
        stable(out/(tag+"_locked_policy.json"),bundle);bundles[tag]=bundle
    locks={tag:sha_file(out/(tag+"_locked_policy.json")) for tag in data.TAGS}
    stable(out/"policy_seal.json",locks)
    c=[];b=[];ci=[];d=[];mm=[];md=[];ready=[];old=[]
    for tag in data.TAGS:
        ix=np.flatnonzero(roles[tag]=="evaluate");test=v.iloc[ix].reset_index(drop=True)
        bundle=bundles[tag]
        # Scores use pixels alone, never mask/reference/metadata.
        p=model.predict(arrays,bundle,ix)
        a,f,g,h=ev.score_report(test,p,bundle,tag)
        c.append(a);b.append(f);ci.append(g);d.append(h)
        masks,detail=ev.mask_score(scenarios[tag],test,p,bundle,tag)
        mm.append(masks);md.append(detail);ready.append(ev.readiness(masks,tag,model.PRIMARY))
        # Prior learned presence score comparison, ranking only, no probabilities.
        # Average repetitions per image, not independent checkpoint votes.
        prev=scenarios[tag].query("method == 'consistency'").groupby(ID,as_index=False).presence_rank_score.mean()
        x=test.merge(prev,on=ID,validate="one_to_one")
        require(len(x)==len(test),"Old rank pairing drift")
        for ds,y in x.groupby("dataset"):
            r,_=ev.metrics(y,y.presence_rank_score.to_numpy(),.5)
            old.append(dict(evaluation=tag,dataset=ds,images=len(y),auroc=r["auroc"],auprc=r["auprc"],
                            caveat="Previous joint mask-derived ranking averaged over model/seed/fold; not independent image detector or calibrated probability"))
        require(sha_file(out/(tag+"_locked_policy.json"))==locks[tag],"Policy modified during evaluation")
    C=pd.concat(c,ignore_index=True);R=pd.concat(ready,ignore_index=True);M=pd.concat(mm,ignore_index=True)
    for name,frame in [("detector_metrics",C),("reliability_bins",pd.concat(b)),("conditional_intervals",pd.concat(ci)),
        ("per_image_detector",pd.concat(d)),("mask_comparison",M),("primary_mask_per_record",pd.concat(md)),
        ("development_readiness",R),("previous_rank_control",pd.DataFrame(old))]:csv(out/(name+".csv"),frame)
    h=R[R.evaluation.eq("holdout")]
    det=C[(C.evaluation=="holdout")&(C.arm==model.PRIMARY)&(C.operating_point=="calibrated_locked")]
    transfer=R[R.evaluation.isin(["lodo_busi","lodo_bus_uclm"])]
    gate=bool(len(h)==2 and h.target_met.all() and len(det)==4 and det.sensitivity.ge(ev.SENS-1e-10).all() and
        len(transfer)==4 and transfer.worst_lesion_delta_pp.ge(-100*ev.LOSS-1e-8).all())
    print(R.to_string(index=False),flush=True)
    print("Independent engineering gate:",gate,flush=True)
    return gate,locks

def fresh_manifest(path):
    m=json.loads(path.read_text())
    for k in ("dataset","source","license","cohort_provenance","approved_by","csv","reference_standard","sampling_design","power_rationale","pretraining_overlap_review"):
        require(isinstance(m.get(k),str) and m[k].strip(),"Missing independent approval field: "+k)
    for k in ("untouched_attestation","patient_ids_confirmed","normal_reference_verified","data_use_approved","research_only"):
        require(m.get(k) is True,"Independent approval required: "+k)
    forbidden=("busi","busbra","bus-bra","breast","bus_uclm","bus-uclm","oasbud","busi_whu","busi-whu","whu")
    # Dataset aliases cannot prove independence; attestation and overlap screen are separately required.
    normalized="".join(c for c in m["dataset"].casefold() if c.isalnum())
    require(normalized not in {"".join(c for c in f if c.isalnum()) for f in forbidden},"Previously exposed cohort cannot be independent")
    for k in ("minimum_normal_patients","minimum_lesion_patients"):
        require(type(m.get(k)) is int and m[k]>=20,"Set prespecified patient counts >=20 with power rationale")
    return m

def independent(a,root,out,wp,plan,v,paths,samples):
    # Invoked only after immutable development archive and explicit independent manifest.
    manifest_path=a.authorized_manifest
    require(manifest_path is not None and manifest_path.is_file(),"No authorized independent manifest")
    m=fresh_manifest(manifest_path)
    # Bind approval to the exact locked development policies. No adaptive threshold.
    locks=json.loads((out/"policy_seal.json").read_text())
    seal=sha_file(out/"policy_seal.json")
    require(m.get("locked_policy_seal_sha256")==seal,"Manifest must attest to frozen policy seal "+seal)
    for tag,h in locks.items():require(sha_file(out/(tag+"_locked_policy.json"))==h,"Changed locked policy")
    bundle=json.loads((out/"holdout_locked_policy.json").read_text())
    from multidomain_research.datasets import load_authorized,fetch,convert_oasbud
    from failure_aware_research.datasets import prepare as prepare_whu
    from multidomain_research.independent import screen_independent
    from sam_research.public_split import features
    external,patient,metadata=load_authorized(manifest_path)
    # Prior exposed OASBUD/WHU caches must be available for overlap screening; do not
    # download or score a previously viewed cohort and call it independent.
    priv=root/"independent_private";priv.mkdir(exist_ok=True,mode=0o700)
    with tempfile.TemporaryDirectory(dir=priv) as temp:
        tmp=Path(temp)
        require(m.get("oasbud_prior_research_license_accepted") is True,"Confirm prior OASBUD research-use terms for overlap screening")
        o,_,_=convert_oasbud(fetch(a.cache,False),tmp/"oasbud")
        w,_,_=prepare_whu(a.cache,tmp/"whu",False)
        f={ds:features(s) for ds,s in samples.items()}
        kept,linked,screen,_=screen_independent(external,patient,f,{"oasbud":features(o),"busi_whu":features(w)})
    # No case identifiers or file paths in returned data.
    saltfile=priv/"alias_key.txt"
    if not saltfile.exists():saltfile.write_text(secrets.token_hex(32));saltfile.chmod(0o600)
    salt=saltfile.read_text()
    q=pd.DataFrame([dict(dataset="independent",image=data.alias(salt,"independent","image",s.sample_id),
        cluster=data.alias(salt,"independent","linked",linked[s.sample_id]),
        patient=data.alias(salt,"independent","patient",patient[s.sample_id]),y=int(s.label=="lesion")) for s in kept])
    new_paths=[Path(s.image_path) for s in kept]
    patients=q.groupby("patient").agg(y=("y","max"),cluster=("cluster","first"))
    require(q.groupby("patient").cluster.nunique().eq(1).all(),"One patient spans linked groups")
    for label,k in [(0,"minimum_normal_patients"),(1,"minimum_lesion_patients")]:
        z=patients[patients.y==label]
        require(len(z)>=m[k] and z.cluster.nunique()>=m[k],"Insufficient screened independent patients/linked groups for "+k)
    stable(priv/"independent_plan.json",dict(manifest_sha256=sha_file(manifest_path),cohort_sha256=metadata["content_sha256"],lock=seal,screen=screen,plan=plan))
    arr=cache_embeddings(priv,new_paths,q,wp,plan)
    pred=model.predict(arr,bundle,np.arange(len(q)))
    metrics,bins,intervals,detail=ev.score_report(q,pred,bundle,"independent")
    # Patient-level score = maximum over included views, label = any lesion.
    pmetrics=[];pbins=[];pints=[];pdetail=[]
    for arm,(raw,cal) in pred.items():
        patient_q=q.assign(raw=raw,p=cal).groupby(["dataset","patient","cluster"],as_index=False).agg(y=("y","max"),raw=("raw","max"),p=("p","max")).rename(columns={"patient":"image"})
        r,b,i,d=ev.score_report(patient_q,{arm:(patient_q.raw.to_numpy(),patient_q.p.to_numpy())},bundle,"independent",level="patient_max_view_group_weighted")
        pmetrics.append(r);pbins.append(b);pints.append(i);pdetail.append(d)
    dst=root/"independent_return";dst.mkdir(exist_ok=True,mode=0o700)
    for n,z in [("detector_metrics",pd.concat([metrics,*pmetrics])),("reliability_bins",pd.concat([bins,*pbins])),("conditional_intervals",pd.concat([intervals,*pints]))]:csv(dst/(n+".csv"),z)
    # Export pseudo-ID rows only if explicitly approved (still keep all locally).
    csv(priv/"per_image_detector.csv",detail);csv(priv/"per_patient_detector.csv",pd.concat(pdetail))
    if m.get("allow_pseudonymous_export") is True:
        csv(dst/"per_image_detector.csv",detail);csv(dst/"per_patient_detector.csv",pd.concat(pdetail))
    dump(dst/"manifest.json",dict(status="complete_independent_detector_only",development_policy_sha256=seal,cohort_sha256=metadata["content_sha256"],
        manifest_sha256=sha_file(manifest_path),reference_and_permission_attested=True,screen=screen,images=len(q),
        patients=len(patients),normal_patients=int(patients.y.eq(0).sum()),lesion_patients=int(patients.y.eq(1).sum()),
        limitations="Conditional linked group uncertainty; patient score maximum over included views. No independent segmentation masks produced, no clinical safety assertion, public pretraining overlap cannot be ruled out."))
    package(dst,root/"RETURN_lesion_presence_independent.zip")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","full","independent"],required=True)
    p.add_argument("--base",type=Path,default=Path.home()/"breast_us")
    for n in ("archive","cache","weights","prior","output","authorized-manifest"):p.add_argument("--"+n,type=Path)
    p.add_argument("--batch-size",type=int,default=8);p.add_argument("--download",action="store_true")
    a=p.parse_args()
    for n,default in [("cache","public_archives"),("weights","weights"),("prior","reliability_v1/full"),("output","lesion_presence_v1")]:
        setattr(a,n,(getattr(a,n) or a.base/default).expanduser().resolve())
    require(1<=a.batch_size<=16,"Batch size must be 1-16")
    root=a.output;require(not root.is_relative_to(REPO) and not root.is_relative_to(a.prior),"Output must be separate, outside repository and prior study")
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    fd=(root/".lock").open("a");fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    wp0,wp1,wh=data.weight_paths(a.weights,a.download);wp=(wp0,wp1)
    plan=identity(a,wh);stable(root/"plan.json",plan)
    smoke=root/"smoke.json"
    if a.stage=="smoke":
        if smoke.exists():require(json.loads(smoke.read_text())["plan"]==plan,"Smoke mismatch");print("Existing smoke passed");return
        rng=np.random.default_rng(42);images=[Image.fromarray(rng.integers(0,256,(96,128),dtype=np.uint8)) for _ in range(2)]
        x=data.extract(images,wp,a.batch_size)
        dump(smoke,dict(status="smoke_passed",plan=plan,shape={k:list(v.shape) for k,v in x.items()}))
        print("SMOKE PASSED. No ultrasound dataset evaluated.",flush=True);return
    require(smoke.is_file() and json.loads(smoke.read_text())["plan"]==plan,"Run identical smoke first")
    archive=a.archive or data.locate(a.base)
    out=root/"return";out.mkdir(exist_ok=True,mode=0o700)
    ret=root/"RETURN_lesion_presence_full.zip"
    if a.stage=="full" and ret.exists():
        check_zip(ret);print("Existing completed archive:",ret,flush=True);return
    if a.stage=="independent":
        require(ret.is_file(),"Finish development before independent")
        check_zip(ret)
        m=json.loads((out/"manifest.json").read_text())
        require(m["development_gate_passed"] is True,"Development gate failed; do not access independent outcomes")
        require(m["plan"]==plan,"Development identity mismatch")
        with zipfile.ZipFile(ret) as z:
            require(json.loads(z.read("manifest.json"))==m and z.read("policy_seal.json")== (out/"policy_seal.json").read_bytes(),"Development seal mismatch")
        if (root/"RETURN_lesion_presence_independent.zip").exists():
            dest=root/"RETURN_lesion_presence_independent.zip"
            check_zip(dest)
            require(a.authorized_manifest is not None and a.authorized_manifest.is_file(),"Supply the original approved manifest")
            with zipfile.ZipFile(dest) as z:
                saved=json.loads(z.read("manifest.json"))
                require(saved["manifest_sha256"]==sha_file(a.authorized_manifest) and saved["development_policy_sha256"]==sha_file(out/"policy_seal.json"),"Independent cohort/lock changed; preserve the original independent result")
            print("Existing completed independent ZIP");return
    t=time.perf_counter()
    v,roles,scenarios,union,prior=data.archive_inputs(archive)
    private=root/"private";private.mkdir(exist_ok=True,mode=0o700)
    with tempfile.TemporaryDirectory(dir=private,prefix="releases-") as temp:
        paths,samples,provenance=data.prepare_releases(a.cache,Path(temp),private,a.prior,a.download,v)
        if a.stage=="independent":
            independent(a,root,out,wp,plan,v,paths,samples);return
        arrays=cache_embeddings(private,paths,v,wp,plan)
    gate,locks=develop(v,roles,scenarios,union,arrays,out)
    gp=pd.concat([v[ID+["cluster","y"]].assign(evaluation=tag,role=role) for tag,role in roles.items()],ignore_index=True)
    csv(out/"group_partitions.csv",gp)
    dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=REPO,text=True))
    dump(out/"manifest.json",dict(status="complete_development_only",plan=plan,dirty=dirty,prior_candidate_records=prior["candidate_records"],
         development_gate_passed=gate,independent_status="not_attempted_requires_separate_approved_manifest_and_passing_gate",policy_sha256=locks,
         release_counts=data.COUNTS,elapsed_seconds=time.perf_counter()-t))
    package(out,ret)
    print("Frozen policy seal SHA-256:",sha_file(out/"policy_seal.json"),flush=True)

if __name__=="__main__":main()
