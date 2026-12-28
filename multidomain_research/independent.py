"""Frozen independent inference. Mask files are never read by prediction/actions.
Private images, candidate masks and identities remain outside Git and return ZIP.
"""
import gc
import hashlib
import json
import secrets
from pathlib import Path
from itertools import combinations
from importlib.metadata import distribution
import numpy as np
import pandas as pd
from PIL import Image
from selective_research.policy import KEYS,pair,require
from selective_research.run import digest,dump,csv_out,verify_checkpoint
from .datasets import fetch,convert_oasbud,load_authorized
from .development import RUNS,GENERATORS,SEEDS
from .analysis import choices,score,summaries,contrasts,calibration,paired_brier

def prep_development(cache,work,root,online,rm,prior):
    from sam_research.remote_gpu import public_inputs
    from sam_research.public_split import features,candidate_pairs
    from confidence_research.run import alias
    _,samples,cases,_,_,_,provenance=public_inputs(cache,work,root,False,True,online)
    for ds in samples:
        require(provenance["releases"][ds]["files_sha256"]==
                rm["cohort_provenance"]["releases"][ds]["files_sha256"],"Development release mismatch "+ds)
    salt=(prior/"private_alias_key.txt").read_text()
    devfeats={ds:features(v) for ds,v in samples.items()}
    exclusions={ds:set() for ds in samples};notes={}
    for a,b in combinations(sorted(samples),2):
        matches=set(candidate_pairs(devfeats[a],devfeats[b]))
        # Exact pixels also excluded even if the approximate screen changes.
        hashes={}
        for j,h in enumerate(devfeats[b][0]):hashes.setdefault(h,[]).append(j)
        matches|={(i,j) for i,h in enumerate(devfeats[a][0]) for j in hashes.get(h,[])}
        notes[a+"__"+b]=len(matches)
        for i,j in matches:
            exclusions[a].add(alias(salt,a,"image",samples[a][i].sample_id))
            exclusions[b].add(alias(salt,b,"image",samples[b][j].sample_id))
    rosters={ds:{alias(salt,ds,"image",s.sample_id) for s in vals} for ds,vals in samples.items()}
    return devfeats,exclusions,notes,rosters

def screen_independent(samples,groups,devfeats,other=None):
    from sam_research.public_split import features,candidate_pairs,components
    f=features(samples)
    pairs=set(candidate_pairs(f,f,same=True))
    hashes={}
    for j,h in enumerate(f[0]):hashes.setdefault(h,[]).append(j)
    pairs|={(ids[0],j) for ids in hashes.values() for j in ids[1:]}
    buckets={}
    for i,s in enumerate(samples):buckets.setdefault(groups[s.sample_id],[]).append(i)
    linked=components(len(samples),list(pairs)+[(ids[0],i) for ids in buckets.values() for i in ids[1:]])
    excluded=set();notes={}
    for ds,b in {**devfeats,**(other or {})}.items():
        matches=set(candidate_pairs(f,b))
        hmap={}
        for j,h in enumerate(b[0]):hmap.setdefault(h,[]).append(j)
        matches|={(i,j) for i,h in enumerate(f[0]) for j in hmap.get(h,[])}
        notes[ds]=len(matches);excluded.update(linked[i] for i,j in matches)
    kept=[s for s,k in zip(samples,linked) if k not in excluded]
    cl={s.sample_id:str(k) for s,k in zip(samples,linked) if k not in excluded}
    require(len(kept)>0,"All new cases flagged as potential overlaps")
    return kept,cl,dict(original_images=len(samples),retained_images=len(kept),
        original_case_groups=len(buckets),linked_groups=len(set(linked)),
        retained_groups=len(set(cl.values())),excluded_linked_groups=len(excluded),
        within_cohort_candidate_pairs=len(pairs),cross_cohort_candidate_pairs=notes,
        screen="Exact grayscale pixels OR dHash <=6 OR 64x64 r>=0.98; merge duplicate groups, exclude entire linked group",
        caveat="Not proof of patient independence; cannot rule out recrops or foundation pretraining"),f

def runtime(rm,weights,online,prior,meta):
    import torch,torchvision,albumentations
    from sam_research.remote_gpu import swin_init,config_for,files_digest
    from reliability_research.run import code_hash,presence_init
    from confidence_research.run import resnet_init
    require(torch.cuda.is_available(),"CUDA unavailable")
    require(code_hash()==rm["settings"]["code_sha256"],"Legacy executable source changed")
    require((prior/"screened_busi.json").is_file() and digest(prior/"screened_busi.json")==rm["source_split_sha256"],"Original frozen split changed/missing")
    require((prior/"private_alias_key.txt").is_file(),"Missing prior alias key for cross-cohort screen")
    old=rm["settings"]["environment"]
    for name,v in [("torch",str(torch.__version__)),("torchvision",str(torchvision.__version__)),
                   ("albumentations",albumentations.__version__),("numpy",np.__version__)]:
        require(v==old[name],"Previous environment differs: "+name+" "+v+" vs "+old[name])
    init={"swin_vanilla":swin_init(weights,online),"deeplabv3":resnet_init(weights,online),
          "presence":presence_init(weights,online)}
    for g,p in init.items():
        h=digest(p) if p.is_file() else files_digest(sorted(x for x in p.iterdir() if x.is_file()))
        require(h==rm["initial_weights"][g],"Initialization changed "+g)
    cfg,h=config_for("sam_vit_h",weights,online)
    require(h==rm["foundation_weights"]["sam_vit_h"],"SAM weight changed")
    dist=distribution("segment-anything")
    direct=json.loads(dist.read_text("direct_url.json") or "{}")
    package=dict(version=dist.version,source=direct.get("vcs_info",{}).get("commit_id"),
                 archive_hash=direct.get("archive_info",{}).get("hash"))
    require(package==rm["worker_provenance"]["sam_vit_h"]["package"],"SAM package differs")
    require(torch.cuda.get_device_name(0)==rm["worker_provenance"]["sam_vit_h"]["gpu"],"GPU differs from archived policy features")
    # Verify ALL saved checkpoint bytes; training is never silently triggered.
    folders={run:verify_checkpoint(prior,run,meta[run]) for run in RUNS+
             [("presence",s,f) for s in SEEDS for f in range(5)]}
    return init,cfg,folders,dict(torch=str(torch.__version__),torchvision=str(torchvision.__version__),
        numpy=np.__version__,pandas=pd.__version__,gpu=torch.cuda.get_device_name(0),
        legacy_code_sha256=code_hash(),sam_package=package,weights=rm["foundation_weights"]["sam_vit_h"],
        checkpoints={f"{g}/{s}/{f}":meta[(g,s,f)]["files"]["best.pt"] for g,s,f in folders})

def flags(torch,replay):
    torch.backends.cudnn.deterministic=replay
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=not replay
    torch.use_deterministic_algorithms(replay,warn_only=True)

def predict(model,images,batch,presence=False):
    """Input list of (id, RGB ndarray), never a mask or annotation."""
    import torch
    import torch.nn.functional as F
    from protocol_v2.data import get_transforms
    from confidence_research.policy import confidence
    _,tf=get_transforms(224)
    with torch.inference_mode():
        for i in range(0,len(images),batch):
            subset=images[i:i+batch]
            x=torch.stack([tf(image=im)["image"] for _,im in subset]).cuda()
            with torch.autocast("cuda",enabled=not presence):
                out=model(x)
            for j,(key,im) in enumerate(subset):
                if presence:
                    yield key,float(out[j].flatten()[0].float().cpu())
                else:
                    up=F.interpolate(out[j:j+1].float(),size=im.shape[:2],mode="bilinear",align_corners=False)
                    mask=(up.argmax(1)[0]==1).cpu().numpy()
                    prob=up.softmax(1)[0,1].cpu().numpy()
                    yield key,mask,confidence(prob,mask)

def smoke(init,cfg,folders,batch):
    import torch
    from reliability_research.training import load_trained
    from confidence_research.worker import refine_image
    from sam_research.models import build
    rng=np.random.default_rng(142)
    images=[("synthetic",rng.integers(0,256,size=(96,128,3),dtype=np.uint8))]
    flags(torch,True)
    for g in (*GENERATORS,"presence"):
        m=load_trained(g,init[g],folders[(g,42,0)])
        r=list(predict(m,images,batch,presence=(g=="presence")))
        require(len(r)==1,"Synthetic smoke failed")
        del m;gc.collect();torch.cuda.empty_cache()
    flags(torch,False)
    m=build(cfg,"cuda")
    raw=np.zeros((96,128),bool);raw[30:45,35:58]=True
    with torch.inference_mode():r=refine_image(m,images[0][1],[raw])
    require(len(r)==1 and r[0].shape==raw.shape,"Synthetic SAM smoke failed")
    del m;gc.collect();torch.cuda.empty_cache()

def mask_file(path,mask):
    Image.fromarray(mask.astype(np.uint8)*255).save(path)
def load_mask(path):
    with Image.open(path) as im:return np.array(im.convert("L"))>127
def load_rgb(path):
    with Image.open(path) as im:return np.array(im.convert("RGB"))

def valid_cache(root):
    p=root/"complete.json"
    if not p.exists():return False
    m=json.loads(p.read_text())
    require(all((root/n).is_file() and digest(root/n)==h for n,h in m["files"].items()),"Damaged cache "+str(root))
    return True
def seal(root,files):
    dump(root/"complete.json",dict(files={str(p.relative_to(root)):digest(p) for p in files}))

def inference(ds,samples,groups,root,init,cfg,folders,batch):
    from reliability_research.training import load_trained
    from confidence_research.worker import refine_image
    from confidence_research.policy import agreement
    from sam_research.models import build
    import torch
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    saltfile=root/"private_alias_key.txt"
    if not saltfile.exists():saltfile.write_text(secrets.token_hex(32))
    salt=saltfile.read_text()
    def alias(kind,key):return hashlib.sha256((salt+"|"+ds+"|"+kind+"|"+str(key)).encode()).hexdigest()[:24]
    lookup={alias("image",s.sample_id):s for s in samples}
    clusters={k:alias("cluster",groups[s.sample_id]) for k,s in lookup.items()}
    images=[(k,load_rgb(s.image_path)) for k,s in sorted(lookup.items())]
    # Freeze image bytes/groups. On resume an edited image cannot reuse predictions.
    inventory={k:{"sha256":digest(Path(s.image_path)),"cluster":clusters[k]} for k,s in lookup.items()}
    fp=root/"image_inventory.json"
    if fp.exists():require(json.loads(fp.read_text())==inventory,"Cohort image identity changed")
    else:dump(fp,inventory)
    flags(torch,True)
    allrows=[];jobs={}
    for seed in SEEDS:
        for fold in range(5):
            pres=root/"presence"/f"{seed}_{fold}";pres.mkdir(parents=True,exist_ok=True)
            if not valid_cache(pres):
                m=load_trained("presence",init["presence"],folders[("presence",seed,fold)])
                z=dict(predict(m,images,batch,True));dump(pres/"logits.json",z);seal(pres,[pres/"logits.json"])
                del m;gc.collect();torch.cuda.empty_cache()
            z=json.loads((pres/"logits.json").read_text())
            require(set(z)==set(lookup),"Incomplete presence logits")
            for g in GENERATORS:
                d=root/"raw"/g/f"{seed}_{fold}";d.mkdir(parents=True,exist_ok=True)
                if not valid_cache(d):
                    m=load_trained(g,init[g],folders[(g,seed,fold)])
                    rows=[]
                    for key,mask,c in predict(m,images,batch):
                        path=d/(key+".png");mask_file(path,mask)
                        rows.append(dict(dataset=ds,generator=g,seed=seed,fold=fold,image=key,
                            cluster=clusters[key],overlap_flagged_case=0,confidence=c,presence_logit=z[key],
                            raw_pred_area=int(mask.sum()),raw_pred_frac=float(mask.mean())))
                    csv_out(d/"features.csv",pd.DataFrame(rows));seal(d,[d/"features.csv",*sorted(d.glob("*.png"))])
                    del m;gc.collect();torch.cuda.empty_cache()
                a=pd.read_csv(d/"features.csv")
                require(len(a)==len(samples) and set(a.image)==set(lookup),"Incomplete raw predictions")
                for r in a.to_dict("records"):
                    jobs.setdefault(r["image"],[]).append((r,d/(r["image"]+".png")))
                allrows.append(a)
                print("Independent raw",ds,g,seed,fold,len(a),flush=True)
    flags(torch,False)
    # Image embedding reused across all 30 model/seed/fold prompt sets.
    m=None;refrows=[];refpaths={};rawpaths={}
    for i,(key,im) in enumerate(images):
        folder=root/"refined"/key;folder.mkdir(parents=True,exist_ok=True)
        if not valid_cache(folder):
            if m is None:m=build(cfg,"cuda")
            raw=[load_mask(p) for _,p in jobs[key]]
            with torch.inference_mode():refined=refine_image(m,im,raw)
            rows=[];files=[]
            for (r,p),ra,re in zip(jobs[key],raw,refined):
                name=f'{r["generator"]}_{r["seed"]}_{r["fold"]}.png'
                dest=folder/name;mask_file(dest,re);files.append(dest)
                accept,ag,ratio=agreement(ra,re)
                rows.append(dict(**r,ref_pred_area=int(re.sum()),ref_pred_frac=float(re.mean()),
                     consistency_accept=int(accept),mask_agreement_iou=ag,refined_area_ratio=ratio))
            csv_out(folder/"features.csv",pd.DataFrame(rows));seal(folder,[folder/"features.csv",*files])
        a=pd.read_csv(folder/"features.csv");require(len(a)==len(RUNS),"Incomplete refinement")
        refrows.append(a)
        for r,p in jobs[key]:
            k=(r["generator"],r["seed"],r["fold"],key)
            rawpaths[k]=p;refpaths[k]=folder/f'{r["generator"]}_{r["seed"]}_{r["fold"]}.png'
        if (i+1)%10==0:print("Independent SAM",ds,i+1,len(images),flush=True)
    if m is not None:del m;gc.collect();torch.cuda.empty_cache()
    q=pd.concat(refrows,ignore_index=True)
    require(len(q)==len(samples)*len(RUNS) and not q.duplicated(KEYS).any(),"Incomplete target inference")
    csv_out(root/"label_free_features.csv",q)
    return q,lookup,rawpaths,refpaths

def evaluate(q,lookup,rawpaths,refpaths,bundles,prior,cal,root,allow_group_bootstrap=True):
    from sam_research.evaluation import image_record
    # All actions for both model families and both calibration arms are computed
    # and hashed BEFORE ground-truth masks are opened in this evaluation function.
    plans={};frames=[]
    for arm,models in bundles.items():
        for g in GENERATORS:
            x=q[q.generator.eq(g)].reset_index(drop=True)
            cs,a,u,p=choices(x,models[g],prior,cal)
            plans[(arm,g)]=(x,cs,a,u,p)
            f=x[KEYS].copy();f["arm"]=arm
            for method,(take,suppress) in cs.items():
                f[method+"_ref"]=take;f[method+"_suppress"]=suppress
            f["risk"]=a["risk"];f["consistency_risk"]=a["consistency_risk"];f["presence"]=a["presence"];f["review"]=a["review"]
            frames.append(f)
    locked=pd.concat(frames,ignore_index=True);f=root/"locked_actions.csv";h=root/"locked_actions.json"
    if h.exists():
        require(f.exists() and digest(f)==json.loads(h.read_text())["sha256"],"Locked actions damaged")
        old=pd.read_csv(f)
        pd.testing.assert_frame_equal(old,locked,check_exact=False,rtol=1e-12,atol=1e-12)
    else:
        csv_out(f,locked);dump(h,dict(sha256=digest(f),rows=len(locked)))
    # First outcome access: validate union mask geometry, then recompute metrics.
    gt={}
    for key,s in lookup.items():
        mask=np.zeros(load_rgb(s.image_path).shape[:2],bool)
        for path in s.mask_paths:
            a=load_mask(path);require(a.shape==mask.shape,"Independent mask shape mismatch");mask|=a
        gt[key]=mask
    raw=[];ref=[]
    for r in q.to_dict("records"):
        k=tuple(r[x] for x in KEYS);a=load_mask(rawpaths[k]);b=load_mask(refpaths[k]);truth=gt[r["image"]]
        common={x:r[x] for x in KEYS+["cluster","overlap_flagged_case","confidence","presence_logit"]}
        raw.append(dict(**common,**image_record(a,truth,False)))
        ref.append(dict(**common,**{x:r[x] for x in ("consistency_accept","mask_agreement_iou","refined_area_ratio")},
                        **image_record(b,truth,False)))
    p=pair(pd.DataFrame(raw),pd.DataFrame(ref));p["dataset"]=q.dataset.iloc[0]
    reports={};all_d=[];all_r=[]
    for (arm,g),(x,cs,a,u,oldp) in plans.items():
        y=p[p.generator.eq(g)].set_index(KEYS).loc[list(map(tuple,x[KEYS].to_numpy()))].reset_index()
        # Full join preserves the frozen ordering; assert feature equality.
        require(np.array_equal(y[KEYS].to_numpy(),x[KEYS].to_numpy()),"Action replay alignment")
        for col in ("raw_pred_area","raw_pred_frac","ref_pred_area","ref_pred_frac","presence_logit","confidence","consistency_accept","mask_agreement_iou","refined_area_ratio"):
            require(np.allclose(y[col],x[col],rtol=1e-12,atol=1e-12),"Candidate feature drift: "+col)
        d,r=score(y,cs,a,u,oldp);d["evaluation"]=arm;r["evaluation"]=arm
        all_d.append(d);all_r.append(r)
    d=pd.concat(all_d,ignore_index=True);r=pd.concat(all_r,ignore_index=True)
    for arm in bundles:
        x=d[d.evaluation.eq(arm)];y=r[r.evaluation.eq(arm)]
        su,se=summaries(x);co=contrasts(x,allow_group_bootstrap=allow_group_bootstrap);ca,rc,bi=calibration(y)
        for k,v in {"comparison":su,"per_seed":se,"paired_contrasts":co,"calibration":ca,
                    "risk_coverage":rc,"reliability_bins":bi}.items():
            v["evaluation"]=arm;reports.setdefault(k,[]).append(v)
    primary=paired_brier(r[r.evaluation.eq("multidomain")],r[r.evaluation.eq("busi_only")],
                         allow_group_bootstrap=allow_group_bootstrap)
    primary["evaluation"]="multidomain_vs_busi_only"
    reports["paired_brier"]=[primary]
    tables={k:pd.concat(v,ignore_index=True) for k,v in reports.items()}
    for frame in tables.values():frame["group_bootstrap_allowed"]=allow_group_bootstrap
    return tables,d,r
