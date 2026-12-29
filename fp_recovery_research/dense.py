"""Spatial localizer: frozen ResNet18 layer2/layer3, train a mask/presence head only."""
import gc
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label

SIZE=28
HEAT_THRESHOLD=.50
MARGIN=.10

def require(ok,msg):
    if not ok:raise ValueError(msg)

def proposal(heat,h,w):
    """Largest connected component at fixed threshold; no GT, no forced box."""
    heat=np.asarray(heat,dtype=float)
    require(heat.shape==(SIZE,SIZE) and np.isfinite(heat).all() and ((heat>=0)&(heat<=1)).all(),"Invalid heatmap")
    ids,n=label(heat>=HEAT_THRESHOLD)
    blank=np.zeros((h,w),bool)
    if n==0:return blank,None,0.
    sizes=np.bincount(ids.ravel());sizes[0]=0
    component=ids==int(np.argmax(sizes))
    ma=np.asarray(Image.fromarray(component.astype(np.uint8)*255).resize((w,h),Image.Resampling.NEAREST))>0
    yy,xx=np.where(ma)
    if not len(xx):return blank,None,0.
    a,b,c,d=int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())
    dx=(c-a+1)*MARGIN;dy=(d-b+1)*MARGIN
    box=(max(0,int(np.floor(a-dx))),max(0,int(np.floor(b-dy))),
         min(w-1,int(np.ceil(c+dx))),min(h-1,int(np.ceil(d+dy))))
    if box[2]-box[0]<2 or box[3]-box[1]<2:return ma,None,float(heat[component].mean())
    return ma,box,float(heat[component].mean())

def box_iou(box,truth):
    """Inclusive native pixel boxes; empty/missing proposal gets zero."""
    if box is None:return 0.
    ys,xs=np.where(truth)
    require(len(xs)>0,"Box IoU only on lesions")
    a,b,c,d=box;x0,y0,x1,y1=int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())
    inter=max(0,min(c,x1)-max(a,x0)+1)*max(0,min(d,y1)-max(b,y0)+1)
    return inter/((c-a+1)*(d-b+1)+(x1-x0+1)*(y1-y0+1)-inter)

def overlap(a,b):
    u=np.logical_or(a,b).sum()
    return float(np.logical_and(a,b).sum()/u) if u else 0.

def make_trunk(weight):
    import torch
    from torchvision.models import resnet18
    from torch import nn
    net=resnet18(weights=None)
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.start=nn.Sequential(net.conv1,net.bn1,net.relu,net.maxpool,net.layer1)
            self.l2=net.layer2;self.l3=net.layer3;self.l4=net.layer4
        def forward(self,x):
            a=self.l2(self.start(x));b=self.l3(a);c=self.l4(b)
            return a,b,c
    return Trunk().cuda().eval().requires_grad_(False)

def make_head():
    import torch
    from torch import nn
    import torch.nn.functional as F
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.a=nn.Sequential(nn.Conv2d(128,32,1),nn.GroupNorm(8,32),nn.GELU())
            self.b=nn.Sequential(nn.Conv2d(256,32,1),nn.GroupNorm(8,32),nn.GELU())
            self.fuse=nn.Sequential(nn.Conv2d(64,32,3,padding=1),nn.GroupNorm(8,32),nn.GELU(),
                                    nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(8,32),nn.GELU())
            self.mask=nn.Conv2d(32,1,1)
            self.presence=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        def forward(self,a,b):
            x=self.fuse(torch.cat([self.a(a),F.interpolate(self.b(b),size=a.shape[-2:],mode="nearest")],1))
            p=self.presence(torch.cat([x.mean((2,3)),x.amax((2,3))],1))[:,0]
            return self.mask(x)[:,0],p
    return Head()

def loss_fn(mask_logit,presence_logit,target,positive_fraction):
    import torch
    import torch.nn.functional as F
    target=target.float();pos=target.flatten(1).amax(1)>0
    pm=mask_logit.sigmoid();bce=F.binary_cross_entropy_with_logits(mask_logit,target,reduction="none")
    npos=target.sum((1,2));nneg=(1-target).sum((1,2))
    fg=(bce*target).sum((1,2))/npos.clamp_min(1)
    bg=(bce*(1-target)).sum((1,2))/nneg.clamp_min(1)
    dice=1-(2*(pm*target).sum((1,2))+1e-6)/(pm.sum((1,2))+npos+1e-6)
    # Explicit hard-negative term: penalize top 5% anomalously bright lesion heatmap responses on normals.
    top=pm.flatten(1).topk(max(1,SIZE*SIZE//20),dim=1).values.mean(1)
    spatial=torch.where(pos,.5*(fg+bg)+dice,bg+top)
    cls=F.binary_cross_entropy_with_logits(presence_logit,pos.float(),reduction="none")
    balance=torch.where(pos,.5/positive_fraction,.5/(1-positive_fraction))
    return ((spatial+cls)*balance).mean()

def read_rgb(sample):
    with Image.open(sample.image_path) as im:return np.asarray(im.convert("RGB"))

def target_mask(sample):
    from failure_aware_research.localizer import gt_mask
    import torch
    import torch.nn.functional as F
    y=torch.from_numpy(gt_mask(sample).astype(np.float32))
    return F.adaptive_max_pool2d(y[None,None],(SIZE,SIZE))[0,0]

def extract(trunk,lookup,keys,batch):
    import torch
    from protocol_v2.data import get_transforms
    from multidomain_research.independent import flags
    _,tf=get_transforms(224)
    with torch.inference_mode():
        for i in range(0,len(keys),batch):
            ids=keys[i:i+batch]
            rgb=[read_rgb(lookup[k]) for k in ids]
            ts=torch.stack([tf(image=x)["image"] for x in rgb]).cuda()
            flags(torch,True)
            a,b,c=trunk(ts)
            yield ids,rgb,a,b,c

def source_features(trunk,lookup,batch):
    import torch
    keys=sorted(lookup);aa=[];bb=[]
    for _,_,a,b,_ in extract(trunk,lookup,keys,batch):
        aa.append(a.half().cpu());bb.append(b.half().cpu())
    return keys,torch.cat(aa).clone(),torch.cat(bb).clone(),torch.stack([target_mask(lookup[k]) for k in keys])

def train_heads(trunk,lookup,folds,seeds,root,batch,epochs=40):
    import torch
    import pandas as pd
    from selective_research.run import digest,dump,csv_out
    from multidomain_research.independent import valid_cache,seal,flags
    flags(torch,True)
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    keys,a,b,y=source_features(trunk,lookup,batch);index={k:i for i,k in enumerate(keys)}
    heads={};info={}
    for fold in folds:
        f=fold["fold"]
        t,v,s=map(lambda k:set(fold[k]),("train","val","test"))
        require(not (t&v or t&s or v&s) and t|v|s==set(keys),"Original source split mismatch")
        tr=torch.tensor([index[k] for k in fold["train"]]);va=torch.tensor([index[k] for k in fold["val"]])
        frac=float((y[tr].flatten(1).amax(1)>0).float().mean())
        require(0<frac<1,"Training fold needs normals and lesions")
        for seed in seeds:
            d=root/f"fold{f}_seed{seed}";d.mkdir(exist_ok=True)
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=make_head().cuda();ck=d/"best.pt";met=d/"meta.json"
            if not valid_cache(d):
                opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
                gen=torch.Generator().manual_seed(seed)
                hist=[];best=float("inf");bad=0;start=time.perf_counter()
                def loss(ids):
                    z,p=model(a[ids].float().cuda(),b[ids].float().cuda())
                    return loss_fn(z,p,y[ids].cuda(),frac)
                for ep in range(1,epochs+1):
                    model.train();total=0.
                    for ids in tr[torch.randperm(len(tr),generator=gen)].split(batch):
                        opt.zero_grad(set_to_none=True);l=loss(ids)
                        require(torch.isfinite(l).item(),"Nonfinite localizer loss")
                        l.backward();opt.step();total+=l.item()*len(ids)
                    model.eval()
                    with torch.no_grad():vl=sum(loss(ids).item()*len(ids) for ids in va.split(batch))/len(va)
                    require(np.isfinite(vl),"Nonfinite validation loss")
                    if vl<best-1e-8:
                        best=vl;best_ep=ep;bad=0
                        tmp=ck.with_suffix(".tmp");torch.save(model.state_dict(),tmp);tmp.replace(ck)
                    else:bad+=1
                    hist.append(dict(epoch=ep,train_loss=total/len(tr),validation_loss=vl))
                    if bad>=10:break
                csv_out(d/"history.csv",pd.DataFrame(hist))
                dump(met,dict(seed=seed,fold=f,best_epoch=best_ep,best_loss=best,epochs=len(hist),
                              epochs_limit=epochs,train_count=len(tr),val_count=len(va),seconds=time.perf_counter()-start,
                              parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=digest(ck)))
                seal(d,[ck,met,d/"history.csv"])
            meta=json.loads(met.read_text())
            require(meta["seed"]==seed and meta["fold"]==f and meta["epochs_limit"]==epochs and meta["checkpoint_sha256"]==digest(ck),"Wrong head cache")
            model.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True))
            heads[seed,f]=model.eval();info[f"{seed}/{f}"]=meta
            print("Spatial head",seed,f,"best epoch",meta["best_epoch"],flush=True)
    del a,b,y
    gc.collect();torch.cuda.empty_cache()
    return heads,info

def old_heads(root,meta):
    """Reuse exactly the previous 15 trained box heads, never silently retrain."""
    import torch
    from selective_research.run import digest
    from failure_aware_research.localizer import build_head
    heads={}
    for k,r in meta.items():
        s,f=map(int,k.split("/"))
        folder=root/f"fold{f}_seed{s}"
        for n,h in r["files"].items():
            require((folder/n).is_file() and digest(folder/n)==h,"Previous localizer cache missing or changed")
        m=build_head().cuda();m.load_state_dict(torch.load(folder/"best.pt",map_location="cpu",weights_only=True))
        heads[s,f]=m.eval()
    require(len(heads)==15,"Expected 15 prior localizer heads")
    return heads

def proposals(ds,q,lookup,trunk,heads,old,sam_cfg,root,batch,compare_old_sam=False):
    """Label-free per-image caches; old box predicted on same frozen trunk.
    SAM is prompted solely when any generator's raw result is empty.
    """
    import torch
    import pandas as pd
    from sam_research.models import build
    from multidomain_research.independent import flags,valid_cache,seal,mask_file
    from failure_aware_research.localizer import pixel_box
    from selective_research.run import dump
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    jobs={}
    for (s,f,k),x in q.groupby(["seed","fold","image"],sort=True):
        jobs.setdefault(k,[]).append((int(s),int(f),bool(x.raw_pred_area.eq(0).any())))
    rows=[];paths={};model=None
    keys=sorted(jobs)
    def read(k):
        d=root/k
        a=json.loads((d/"rows.json").read_text())
        require({(r["seed"],r["fold"]) for r in a}=={(s,f) for s,f,_ in jobs[k]} and len(a)==len(jobs[k]) and
                all(r["dataset"]==ds and r["image"]==k for r in a),"Candidate cache roster mismatch")
        for r in a:
            for name in ("heat","dense","old"):
                n=r[name+"_pred_area"]
                p=d/f'{r["seed"]}_{r["fold"]}_{name}.png'
                if n:
                    require(p.is_file(),"Missing candidate mask");paths[(r["seed"],r["fold"],k,name)]=p
        rows.extend(a)
    pending=[]
    for k in keys:
        if valid_cache(root/k):read(k)
        else:pending.append(k)
    # No accumulated feature arrays for external cohorts: streaming small batches.
    for ids,rgbs,a,b,c in extract(trunk,lookup,pending,batch):
        flags(torch,True)
        with torch.inference_mode():
            need=sorted({(s,f) for k in ids for s,f,_ in jobs[k]})
            vals={}
            for sf in need:
                logits,p=heads[sf](a.half().float(),b.half().float());ob=old[sf](c).sigmoid().cpu().numpy()
                vals[sf]=(logits.sigmoid().cpu().numpy(),p.sigmoid().cpu().numpy(),ob)
        flags(torch,False)
        for j,k in enumerate(ids):
            d=root/k;d.mkdir(exist_ok=True)
            rgb=rgbs[j];h,w=rgb.shape[:2];planned=[];files=[];records=[];cache={}
            for s,f,empty in jobs[k]:
                heat,pr,ob=vals[s,f]
                ma,box,peak=proposal(heat[j],h,w)
                old_box=pixel_box(ob[j,1:],h,w)
                planned.append((s,f,empty,ma,box,peak,float(pr[j]),old_box,float(ob[j,0])))
            if any(empty and (box is not None or compare_old_sam and ob is not None) for _,_,empty,_,box,_,_,ob,_ in planned):
                if model is None:model=build(sam_cfg,"cuda")
                with torch.inference_mode():model.set_image(rgb)
            def predict(box):
                if box is None:return np.zeros((h,w),bool)
                if box not in cache:
                    with torch.inference_mode():cache[box]=np.asarray(model.predict_box(box),bool)
                require(cache[box].shape==(h,w),"SAM geometry mismatch")
                return cache[box]
            for s,f,empty,ma,box,peak,p,ob,op in planned:
                dense=predict(box) if empty else np.zeros((h,w),bool)
                om=predict(ob) if empty and compare_old_sam else np.zeros((h,w),bool)
                agree=overlap(ma,dense)
                record=dict(dataset=ds,seed=s,fold=f,image=k,new_presence=p,spatial_score=peak,
                            heat_agreement=agree,box=list(box) if box else None,old_box=list(ob) if ob else None,
                            old_presence=op)
                for name,mask in (("heat",ma if empty else np.zeros_like(ma)),("dense",dense),("old",om)):
                    record[name+"_pred_area"]=int(mask.sum());record[name+"_pred_frac"]=float(mask.mean())
                    if mask.any():
                        dest=d/f"{s}_{f}_{name}.png";mask_file(dest,mask);files.append(dest)
                records.append(record)
            dump(d/"rows.json",records);seal(d,[d/"rows.json",*files]);read(k)
        if len(rows)%1000<len(ids)*15:print("Spatial proposals",ds,len(rows),sum(map(len,jobs.values())),flush=True)
    if model is not None:del model;gc.collect();torch.cuda.empty_cache()
    r=pd.DataFrame(rows)
    require(len(r)==sum(map(len,jobs.values())) and not r.duplicated(["dataset","seed","fold","image"]).any(),"Candidate coverage")
    return r,paths

def score_proposals(rows,paths,lookup,names=("heat","dense")):
    import pandas as pd
    from failure_aware_research.localizer import gt_mask
    from multidomain_research.independent import load_mask
    from sam_research.evaluation import image_record
    from selective_research.policy import METRICS
    out=[]
    for k,x in rows.groupby("image"):
        truth=gt_mask(lookup[k]);les=bool(truth.any())
        for r in x.to_dict("records"):
            r["box_iou"]=box_iou(r["box"],truth) if les else np.nan
            r["old_box_iou"]=box_iou(r["old_box"],truth) if les else np.nan
            for name in names:
                p=paths.get((r["seed"],r["fold"],k,name))
                ma=load_mask(p) if p else np.zeros_like(truth)
                m=image_record(ma,truth,False)
                require(m["pred_area"]==r[name+"_pred_area"],"Candidate mask drift")
                r.update({name+"_"+u:m[u] for u in METRICS})
            out.append(r)
    return pd.DataFrame(out)
