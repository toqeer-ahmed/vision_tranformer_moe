"""Independent BUSI-trained box localizer using a frozen ImageNet ResNet18 trunk."""
import hashlib, json, time
from pathlib import Path
import numpy as np
from PIL import Image
from .policy import require, LOC_KEYS
from .cache_reader import read_localizer

def box_target(mask):
    yy,xx=np.where(mask); h,w=mask.shape
    if not len(xx):return np.zeros(5,np.float32)
    x0,x1=xx.min()/w,(xx.max()+1)/w
    y0,y1=yy.min()/h,(yy.max()+1)/h
    return np.array([1,(x0+x1)/2,(y0+y1)/2,x1-x0,y1-y0],np.float32)

def pixel_box(box,h,w):
    cx,cy,bw,bh=map(float,box)
    if not np.isfinite([cx,cy,bw,bh]).all():raise ValueError("Nonfinite box")
    # Fixed 10% margin each side, clipped to image; no target data or annotation.
    x0=max(0,min(w-1,int(np.floor((cx-.6*bw)*w))))
    y0=max(0,min(h-1,int(np.floor((cy-.6*bh)*h))))
    x1=max(0,min(w-1,int(np.ceil((cx+.6*bw)*w))-1))
    y1=max(0,min(h-1,int(np.ceil((cy+.6*bh)*h))-1))
    return (x0,y0,x1,y1) if x1-x0>=2 and y1-y0>=2 else None

def build_trunk(weight):
    import torch
    from torchvision.models import resnet18
    from torch import nn
    model=resnet18(weights=None)
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return nn.Sequential(*list(model.children())[:-2]).cuda().eval().requires_grad_(False)

def build_head():
    import torch.nn as nn
    return nn.Sequential(nn.Conv2d(512,32,1),nn.GELU(),nn.Flatten(),
                         nn.Linear(32*7*7,128),nn.GELU(),nn.Linear(128,5))

def encode(trunk,lookup,batch):
    import torch
    from protocol_v2.data import get_transforms
    _,tf=get_transforms(224)
    keys=sorted(lookup); feats=[]
    with torch.inference_mode():
        for i in range(0,len(keys),batch):
            arr=[]
            for k in keys[i:i+batch]:
                with Image.open(lookup[k].image_path) as im:arr.append(tf(image=np.asarray(im.convert("RGB")))["image"])
            y=trunk(torch.stack(arr).cuda()).float().cpu()
            # clone outside inference mode below before backward through a head
            feats.append(y)
    return keys,torch.cat(feats).clone()

def gt_mask(sample):
    from protocol_v2.data import load_mask_union
    with Image.open(sample.image_path) as im:shape=(im.height,im.width)
    return load_mask_union(sample.mask_paths,shape)>0

def train_heads(root,features,keys,samples,folds,seeds,epochs,batch,smoke=False):
    import torch
    import pandas as pd
    import torch.nn.functional as F
    from selective_research.run import digest,dump,csv_out
    root.mkdir(parents=True,exist_ok=True)
    pos={k:i for i,k in enumerate(keys)}
    # Features from frozen trunk; only original source train/val labels used in head fitting.
    y=torch.tensor(np.stack([box_target(gt_mask(samples[k])) for k in keys]),device="cuda")
    x=features.cuda()
    heads={};metadata={}
    for fold in folds:
        f=fold["fold"]
        train=torch.tensor([pos[k] for k in fold["train"]],device="cuda")
        val=torch.tensor([pos[k] for k in fold["val"]],device="cuda")
        require(not set(fold["train"])&set(fold["val"]) and not (set(fold["train"])|set(fold["val"]))&set(fold["test"]),"Source split leakage")
        for seed in seeds:
            folder=root/f"fold{f}_seed{seed}";folder.mkdir(exist_ok=True)
            ck=folder/"best.pt";marker=folder/"complete.json"
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            head=build_head().cuda()
            if marker.exists():
                meta=json.loads(marker.read_text())
                require(meta["seed"]==seed and meta["fold"]==f and meta["epochs_limit"]==epochs and meta["smoke"]==smoke and
                    all((folder/n).is_file() and digest(folder/n)==h for n,h in meta["files"].items()),"Damaged/incompatible head cache")
            else:
                opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=.01)
                gen=torch.Generator().manual_seed(seed);history=[];best=float("inf");bad=0;start=time.perf_counter()
                def loss(z,t):
                    p=t[:,0]>0
                    out=F.binary_cross_entropy_with_logits(z[:,0],t[:,0])
                    if p.any():out=out+5*F.smooth_l1_loss(z[p,1:].sigmoid(),t[p,1:])
                    return out
                for ep in range(1,epochs+1):
                    head.train();total=0.;n=0
                    for ids in train[torch.randperm(len(train),generator=gen).to(train.device)].split(batch):
                        opt.zero_grad(set_to_none=True)
                        l=loss(head(x[ids]),y[ids]);require(torch.isfinite(l).item(),"Nonfinite head loss")
                        l.backward();opt.step();total+=l.item()*len(ids);n+=len(ids)
                        if smoke:break
                    head.eval()
                    with torch.no_grad():vl=float(loss(head(x[val]),y[val]).item())
                    improved=vl<best-1e-8
                    if improved:
                        best=vl;best_epoch=ep;bad=0
                        tmp=ck.with_suffix(".tmp");torch.save(head.state_dict(),tmp);tmp.replace(ck)
                    else:bad+=1
                    history.append(dict(epoch=ep,train_loss=total/n,validation_loss=vl))
                    if bad>=10:break
                csv_out(folder/"history.csv",pd.DataFrame(history))
                meta=dict(seed=seed,fold=f,epochs_limit=epochs,smoke=smoke,best_epoch=best_epoch,
                    best_val_loss=best,epochs=len(history),seconds=time.perf_counter()-start,
                    train_count=len(train),val_count=len(val),files={n:digest(folder/n) for n in ("best.pt","history.csv")})
                dump(marker,meta)
            head.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True))
            heads[(seed,f)]=head.eval();metadata[f"{seed}/{f}"]=meta
            print("Localizer head",seed,f,"best epoch",meta["best_epoch"],flush=True)
    del x,y
    return heads,metadata

def candidates(ds,q,lookup,trunk,heads,sam_cfg,root,batch,scored):
    """Return shared head predictions. For evaluation, no masks are touched until action lock.
    Only run SAM proposal prompts when at least one generator's raw prediction is empty.
    """
    import pandas as pd
    import torch
    from sam_research.models import build
    from sam_research.evaluation import image_record
    from multidomain_research.independent import flags,mask_file,valid_cache,seal
    from selective_research.run import csv_out
    root.mkdir(parents=True,exist_ok=True)
    needed=q.groupby(["seed","fold","image"]).raw_pred_area.min().eq(0)
    flags(torch,True)
    keys,features=encode(trunk,lookup,batch);rowmap=q[["seed","fold","image"]].drop_duplicates()
    index={k:i for i,k in enumerate(keys)}
    vals={}
    with torch.inference_mode():
        for (s,f),r in rowmap.groupby(["seed","fold"]):
            require((s,f) in heads,"Missing matching localizer head")
            ids=r.image.tolist()
            # one batched head per checkpoint
            for chunk in range(0,len(ids),batch*4):
                batch_ids=ids[chunk:chunk+batch*4]
                z=heads[s,f](features[[index[k] for k in batch_ids]].cuda()).sigmoid().cpu().numpy()
                for k,v in zip(batch_ids,z):vals[s,f,k]=v
    jobs={}
    for (s,f,k),v in vals.items():jobs.setdefault(k,[]).append((s,f,v))
    rows=[];paths={};model=None
    flags(torch,False)
    for i,k in enumerate(sorted(jobs)):
        # Cached per-scan files+features only; full run identity sealed by parent.
        d=root/k;d.mkdir(exist_ok=True)
        if not valid_cache(d):
            with Image.open(lookup[k].image_path) as im:rgb=np.asarray(im.convert("RGB"))
            h,w=rgb.shape[:2];cache={};rs=[];files=[]
            gt=gt_mask(lookup[k]) if scored else None
            planned=[]
            for s,f,v in sorted(jobs[k],key=lambda z:z[:2]):
                box=pixel_box(v[1:],h,w) if bool(needed.loc[(s,f,k)]) else None
                planned.append((s,f,float(v[0]),box))
            if any(b is not None for _,_,_,b in planned):
                if model is None:model=build(sam_cfg,"cuda")
                with torch.inference_mode():model.set_image(rgb)
            for s,f,p,box in planned:
                ma=np.zeros((h,w),bool)
                if box is not None:
                    if box not in cache:
                        with torch.inference_mode():cache[box]=np.asarray(model.predict_box(box),bool)
                    ma=cache[box];require(ma.shape==(h,w),"Localizer SAM geometry mismatch")
                row=dict(dataset=ds,seed=s,fold=f,image=k,loc_probability=p,
                         loc_pred_area=int(ma.sum()),loc_pred_frac=float(ma.mean()))
                if scored:
                    from selective_research.policy import METRICS
                    m=image_record(ma,gt,False);row.update({"loc_"+u:m[u] for u in METRICS})
                # Inference mask needed later only if it is a recovery candidate.
                elif ma.any():
                    out=d/f"{s}_{f}.png";mask_file(out,ma);files.append(out)
                rs.append(row)
            csv_out(d/"localizer.csv",pd.DataFrame(rs));seal(d,[d/"localizer.csv",*files])
        r=read_localizer(d/"localizer.csv",scored)
        require(len(r)==len(jobs[k]) and r.dataset.eq(ds).all() and r.image.eq(k).all()
                and set(zip(r.seed,r.fold))=={(s,f) for s,f,_ in jobs[k]},
                "Incomplete or mismatched localizer cache")
        rows.append(r)
        if not scored:
            for z in r.itertuples():
                if z.loc_pred_area>0:
                    path=d/f"{z.seed}_{z.fold}.png";require(path.is_file(),"Missing recovery mask")
                    paths[(z.seed,z.fold,k)]=path
        if (i+1)%100==0:print("Recovery candidates",ds,i+1,len(jobs),flush=True)
    if model is not None:
        del model
        import gc
        gc.collect();torch.cuda.empty_cache()
    require(len(rows)>0,"No candidates")
    loc=pd.concat(rows,ignore_index=True)
    require(not loc.duplicated(LOC_KEYS).any() and len(loc)==len(rowmap),"Localizer roster mismatch")
    return loc,paths
