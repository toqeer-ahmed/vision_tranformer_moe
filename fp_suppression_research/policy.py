"""Calibrate policies only on disjoint development groups.
A label-free action chooses raw, previously eligible SAM, or empty. No new masks.
"""
import hashlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from .data import require, CONFUSION

FEATURES=("confidence","presence","old_presence","new_presence","spatial_score","alternate_confidence","mask_agreement_iou","log_refined_ratio","raw_pred_frac","ref_pred_frac","base_frac")
SUP_GRID=tuple(round(i*.05,2) for i in range(20))+(0.99,1.01)
REF_GRID=(-1e6,-.10,-.05,-.02,0.,.02,.05,.10,1e6)
METHODS=("raw","consistency","confidence_suppress","source_presence_suppress","box_presence_suppress","dense_presence_suppress","mean_presence_suppress","learned_presence_suppress","selective_refine","joint")
SCORE_COL={"confidence_suppress":"confidence","source_presence_suppress":"presence","box_presence_suppress":"old_presence","dense_presence_suppress":"new_presence","mean_presence_suppress":"mean_presence","learned_presence_suppress":"learned","joint":"learned"}
# All lesion endpoints are guarded against >1 pp loss relative to consistency.
ENDPOINTS=("dice","detected_any","detected_iou50","fp_gt1pct","fp_any")
LES=("dice","detected_any","detected_iou50")
NORM=("fp_gt1pct","fp_any")
TOL=.01
TARGET_FP_REDUCTION=.10
EPS=1e-10

def feature_frame(q):
    # No reference-derived outcomes, label, group, ID, domain or box IoU in inputs.
    p=1/(1+np.exp(-np.clip(q.presence_logit.to_numpy(float),-30,30)))
    x=pd.DataFrame({"confidence":q.confidence.to_numpy(float),"presence":p,
        "old_presence":q.old_presence.to_numpy(float),"new_presence":q.new_presence.to_numpy(float),
        "spatial_score":q.spatial_score.to_numpy(float),"alternate_confidence":q.alternate_confidence.to_numpy(float),
        "mask_agreement_iou":q.mask_agreement_iou.to_numpy(float),"log_refined_ratio":np.log(np.clip(q.refined_area_ratio.to_numpy(float),.01,100.)),
        "raw_pred_frac":q.raw_pred_frac.to_numpy(float),"ref_pred_frac":q.ref_pred_frac.to_numpy(float),
        "base_frac":np.where(q.eligible,q.ref_pred_frac,q.raw_pred_frac)},index=q.index)
    require(np.isfinite(x.to_numpy()).all(),"Bad label-free feature")
    return x[list(FEATURES)]

def inner_partition(q,tag):
    """Group-disjoint fit/cal; deterministic class-composition-stratified hash."""
    group=q.assign(lesion=q.gt_area.gt(0)).groupby(["dataset","cluster"]).lesion.agg(["min","max"]).reset_index()
    lookup={}
    for (ds,lo,hi),x in group.groupby(["dataset","min","max"]):
        ids=sorted(x.cluster,key=lambda v:hashlib.sha256(("fp-suppression-v1|"+tag+"|"+ds+"|"+str(v)).encode()).digest())
        # At least one fit and one calibration group for strata of size >=2.
        count=max(1,len(ids)//3) if len(ids)>=2 else 0
        for i,v in enumerate(ids):lookup[ds,v]="calibrate" if i<count else "fit"
    return pd.Series([lookup[d,c] for d,c in zip(q.dataset,q.cluster)],index=q.index)

def group_weight(x):
    """Mean across runs per image, images per linked group; each group equal."""
    n=x.groupby(["cluster","image"]).image.transform("size").to_numpy(float)
    k=x.groupby("cluster").image.transform("nunique").to_numpy(float)
    w=1/(n*k);return w/w.sum()

def train_weight(x,balanced=False):
    w=np.zeros(len(x));x=x.reset_index(drop=True)
    if balanced:
        for _,c in x.groupby(x.gt_area.gt(0)):
            domains=c.dataset.nunique()
            for _,d in c.groupby("dataset"):w[d.index]=group_weight(d)/domains/2
    else:
        for _,d in x.groupby("dataset"):w[d.index]=group_weight(d)/x.dataset.nunique()
    return w/w.sum()*len(x)

def standardize(a,w):
    mu=np.average(a,weights=w,axis=0)
    sd=np.sqrt(np.average((a-mu)**2,weights=w,axis=0));sd=np.where(sd<1e-8,1.,sd)
    return mu,sd

def fit_models(q):
    require(q.partition_role.eq("fit").all(),"Fit-only groups required")
    require(q.generator.nunique()==1,"Fit one generator at a time")
    p=q[q.raw_pred_area.gt(0)].copy()
    support=p.groupby(p.gt_area.gt(0)).cluster.nunique()
    require(len(support)==2 and support.min()>=2,"Insufficient fit groups by class")
    x=feature_frame(p).to_numpy();y=p.gt_area.gt(0).to_numpy(int);w=train_weight(p,True)
    mu,sd=standardize(x,w)
    model=LogisticRegression(C=1.0,solver="lbfgs",max_iter=500,random_state=42)
    model.fit((x-mu)/sd,y,sample_weight=w)
    require(model.n_iter_.max()<500,"Presence fit did not converge")
    t=q[q.gt_area.gt(0)&q.eligible].copy()
    require(len(t)>0 and t.cluster.nunique()>=2,"Insufficient eligible fit lesion groups")
    a=feature_frame(t).to_numpy();v=(t.ref_dice-t.raw_dice).to_numpy(float);wt=train_weight(t)
    gm,gs=standardize(a,wt);ridge=Ridge(alpha=10.)
    ridge.fit((a-gm)/gs,v,sample_weight=wt)
    return dict(features=list(FEATURES),
        presence=dict(mean=mu.tolist(),scale=sd.tolist(),coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),fit_records=len(p),fit_groups=int(p.cluster.nunique())),
        gain=dict(mean=gm.tolist(),scale=gs.tolist(),coef=ridge.coef_.tolist(),intercept=float(ridge.intercept_),fit_records=len(t),fit_groups=int(t.cluster.nunique())),
        caveat="Class-balanced presence ranking score; not calibrated disease probability. Ridge predicts raw-to-eligible-SAM lesion Dice change.")

def predict(q,models):
    x=feature_frame(q)
    a=x.to_numpy()
    def linear(k):
        m=models[k];return ((a-np.array(m["mean"]))/np.array(m["scale"]))@np.array(m["coef"])+m["intercept"]
    x["learned"]=1/(1+np.exp(-np.clip(linear("presence"),-40,40)))
    x["gain"]=linear("gain")
    x["mean_presence"]=(x.presence+x.new_presence)/2
    return x

def action(q,s,method,sup=0.,ref=-1e6):
    # Decision uses candidate sizes/eligible flags, prediction scores only.
    if method=="raw":return np.zeros(len(q),np.int8)
    take=q.eligible.to_numpy(bool)
    if method in ("selective_refine","joint"):take=take & s.gain.ge(ref).to_numpy()
    a=take.astype(np.int8)
    if method in SCORE_COL:
        suppress=q.raw_pred_area.gt(0).to_numpy() & s[SCORE_COL[method]].lt(sup).to_numpy()
        a[suppress]=2
    return a # 0 raw, 1 preexisting SAM, 2 empty

def outcomes(q,a):
    d={k:np.where(a==1,q["ref_"+k],q["raw_"+k]).astype(np.int64) for k in CONFUSION}
    empty=a==2
    d["fn"][empty]=q.gt_area.to_numpy()[empty];d["tn"][empty]=q.pixels.to_numpy()[empty]-d["fn"][empty]
    d["tp"][empty]=0;d["fp"][empty]=0
    tp,fp,fn,tn=(d[k] for k in CONFUSION);gt=tp+fn;pred=tp+fp;les=gt>0
    require(np.array_equal(gt,q.gt_area.to_numpy()) and np.array_equal(gt+fp+tn,q.pixels.to_numpy()),"Output geometry")
    def div(a,b,fill=np.nan):
        return np.divide(a,b,out=np.full(len(q),fill,float),where=b!=0)
    frac=pred/q.pixels.to_numpy()
    d.update(dice=div(2*tp,gt+pred,1.),iou=div(tp,tp+fp+fn,1.),recall=div(tp,gt),precision=div(tp,pred),
        detected_any=np.where(les,tp>0,np.nan),detected_iou50=np.where(les,div(tp,tp+fp+fn,1.)>=.5,np.nan),
        fp_any=np.where(~les,pred>0,np.nan),fp_gt1pct=np.where(~les,frac>.01,np.nan),empty_pred=pred==0,
        pred_area=pred,pred_frac=frac)
    return d

class Calibration:
    """Group-weighted endpoint arrays; no outcome leakage into actions."""
    def __init__(self,q):
        self.q=q.reset_index(drop=True)
        self.blocks=[]
        for ds,x in self.q.groupby("dataset"):
            for m in ENDPOINTS:
                y=x[x.gt_area.gt(0) if m in LES else x.gt_area.eq(0)]
                if len(y):self.blocks.append((ds,m,y.index.to_numpy(),group_weight(y),int(y.cluster.nunique())))
        self.norm_supported=sorted(ds for ds,k,i,w,n in self.blocks if k=="fp_gt1pct" and n>=5)
        self.lesion_domains=sorted(ds for ds,k,i,w,n in self.blocks if k=="dice")
        self.base=self.eval(self.q.eligible.to_numpy(np.int8))
    def eval(self,a):
        # Direct metric mixing, equivalent to empty confusion construction.
        vals={}
        for m in ENDPOINTS:
            empty=np.where(self.q.gt_area.gt(0),0.,1.) if m=="dice" else np.zeros(len(a))
            vals[m]=np.where(a==2,empty,np.where(a==1,self.q["ref_"+m],self.q["raw_"+m]))
        return {ds+"|"+m:float(w@vals[m][i]) for ds,m,i,w,n in self.blocks}
    def compare(self,v):
        delta={k:v[k]-x for k,x in self.base.items()}
        guard=all(d>=-TOL-EPS if k.split("|")[1] in LES else d<=EPS for k,d in delta.items())
        fp=-np.mean([delta[d+"|fp_gt1pct"] for d in self.norm_supported]) if self.norm_supported else 0.
        dice=np.mean([delta[d+"|dice"] for d in self.lesion_domains])
        return bool(guard),float(fp),float(dice),delta

def fit_policy(q,models,min_normal_domains):
    require(q.partition_role.eq("calibrate").all(),"Calibration-only groups required")
    require(q.generator.nunique()==1,"Calibrate one generator at a time")
    q=q.reset_index(drop=True);s=predict(q,models);c=Calibration(q)
    support=len(c.norm_supported)>=min_normal_domains and len(c.lesion_domains)>=2
    out={"models":models,"normal_support_domains":c.norm_supported,"minimum_normal_domains":min_normal_domains,
        "lesion_domains":c.lesion_domains,"support_met":bool(support),
        "calibration_groups":{ds+"|"+m:n for ds,m,i,w,n in c.blocks},"base":c.base,"methods":{}}
    for method in METHODS:
        if method in ("raw","consistency"):
            out["methods"][method]={"sup":0.,"ref":-1e6};continue
        supgrid=SUP_GRID if method in SCORE_COL else (0.,)
        refgrid=REF_GRID if method in ("selective_refine","joint") else (-1e6,)
        grid=[]
        for sup in supgrid:
            for ref in refgrid:
                a=action(q,s,method,sup,ref);v=c.eval(a);guard,fp,dice,delta=c.compare(v)
                is_base=sup==0. and ref==-1e6
                eligible=is_base or (support and guard)
                grid.append(dict(sup=sup,ref=ref,eligible=bool(eligible),constraints_met=guard,fp_reduction=fp,dice_gain=dice,
                    suppressed=int((a==2).sum()),refined=int((a==1).sum()),delta=delta))
        # Suppression/joint: maximize group-weighted equal-domain FP reduction,
        # then Dice; refinement alone: maximize Dice, then FP reduction.
        def rank(r):
            objectives=(r["dice_gain"],r["fp_reduction"]) if method=="selective_refine" else (r["fp_reduction"],r["dice_gain"])
            return (*[round(v,12) for v in objectives],-r["suppressed"],-r["sup"],-r["ref"])
        best=max((r for r in grid if r["eligible"]),key=rank)
        out["methods"][method]={"sup":best["sup"],"ref":best["ref"],"grid":grid}
    return out
