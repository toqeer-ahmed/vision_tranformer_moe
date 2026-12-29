"""Separate classification, calibration and paired mask-suppression endpoints."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from .data import ID,KEY,GENERATORS,require
from .model import weights,MIN_GROUPS
GRID=np.linspace(0,1,201).tolist()
SENS=.99
LOSS=.01
FP_TARGET=.10
LES=("dice","detected_any","detected_iou50")
NORM=("fp_any","fp_gt1pct")
ENDPOINTS=LES+NORM

def classifier_threshold(v,score,min_domains):
    require(v.role.eq("calibrate").all(),"Threshold selection on non-calibration data")
    cells=[]
    for (ds,y),x in v.assign(score=score).groupby(["dataset","y"]):
        a=weights(x);cells.append((ds,int(y),x.score.to_numpy(),a/a.sum(),int(x.cluster.nunique())))
    supported=[ds for ds,y,p,w,n in cells if y==0 and n>=MIN_GROUPS]
    enough=len(supported)>=min_domains and sum(y==1 for ds,y,p,w,n in cells)>=2
    grid=[]
    for t in GRID:
        se={ds:float(w@(p>=t)) for ds,y,p,w,n in cells if y==1}
        sp={ds:float(w@(p<t)) for ds,y,p,w,n in cells if y==0}
        ok=all(x>=SENS-1e-10 for x in se.values())
        specificity=float(np.mean([sp[ds] for ds in supported])) if supported else 0.
        grid.append(dict(threshold=t,sensitivity=se,specificity=sp,mean_supported_specificity=specificity,admissible=(t==0 or enough and ok)))
    best=max((r for r in grid if r["admissible"]),key=lambda r:(round(r["mean_supported_specificity"],12),-r["threshold"]))
    return {"threshold":best["threshold"],"support_met":bool(enough),"supported_normal_domains":supported,"grid":grid}

def metrics(v,score,threshold):
    y=v.y.to_numpy(int);p=np.asarray(score)
    require(len(y)==len(p) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Invalid scores")
    w=weights(v);w=w/w.sum()
    out={"images":len(v),"linked_groups":v.cluster.nunique(),"normal_groups":v[v.y.eq(0)].cluster.nunique(),"lesion_groups":v[v.y.eq(1)].cluster.nunique(),
         "sampled_lesion_prevalence":float(w@y),"predicted_positive_rate":float(w@(p>=threshold)),
         "brier":float(w@((p-y)**2)),"nll":float(-w@(y*np.log(np.clip(p,1e-9,1))+(1-y)*np.log(np.clip(1-p,1e-9,1))))}
    for label,k in [(1,"sensitivity"),(0,"specificity")]:
        m=y==label
        ww=weights(v[m]);correct=p[m]>=threshold if label else p[m]<threshold
        out[k]=float(ww@correct/ww.sum()) if m.any() else np.nan
    out["auroc"]=float(roc_auc_score(y,p,sample_weight=w)) if len(set(y))==2 else np.nan
    out["auprc"]=float(average_precision_score(y,p,sample_weight=w)) if len(set(y))==2 else np.nan
    out["balanced_accuracy"]=(out["sensitivity"]+out["specificity"])/2
    bins=np.minimum((p*10).astype(int),9);ece=0.;rows=[]
    for i in range(10):
        m=bins==i
        if m.any():
            mass=w[m].sum();pbar=w[m]@p[m]/mass;ybar=w[m]@y[m]/mass
            ece+=mass*abs(pbar-ybar)
            rows.append(dict(bin=i,count=int(m.sum()),weight=float(mass),mean_probability=float(pbar),observed_rate=float(ybar)))
    out["ece10"]=float(ece)
    return out,rows

def group_values(d,k):
    return d.dropna(subset=[k]).groupby(["cluster","image"])[k].mean().groupby("cluster").mean()

def bootstrap_mean(v):
    v=np.asarray(v,float)
    if len(v)<20:return (np.nan,np.nan)
    rng=np.random.default_rng(2026)
    # Conditional group intervals, not training variance or population uncertainty.
    return tuple(np.quantile(v[rng.integers(0,len(v),(1500,len(v)))].mean(1),[.025,.975]))

def score_report(v,pred,bundle,tag,level="image_group_weighted"):
    rows=[];bins=[];intervals=[];detail=[]
    for name,(raw,p) in pred.items():
        h=bundle[name];threshold=h["detector"]["threshold"]
        v2=v.assign(raw=raw,p=p)
        for ds,x in v2.groupby("dataset"):
            for score_name,sc,t in (("uncalibrated_0.5","raw",.5),("calibrated_0.5","p",.5),("calibrated_locked","p",threshold),("calibrated_mask_threshold","p",h["mask"]["threshold"])):
                r,b=metrics(x,x[sc].to_numpy(),t)
                k=dict(evaluation=tag,dataset=ds,arm=name,operating_point=score_name,threshold=t,level=level)
                rows.append({**k,**r})
                bins.extend([{**k,**i} for i in b])
                for label,endpoint in [(1,"sensitivity"),(0,"specificity")]:
                    q=x[x.y==label].copy()
                    q["correct"]=q[sc].ge(t) if label else q[sc].lt(t)
                    vals=group_values(q,"correct");lo,hi=bootstrap_mean(vals)
                    intervals.append({**k,"endpoint":endpoint,"groups":len(vals),"group_equal_estimate":vals.mean(),"conditional_ci_low":lo,"conditional_ci_high":hi})
        detail.append(v[ID+["cluster","y"]].assign(evaluation=tag,arm=name,raw_score=raw,calibrated_score=p,threshold=threshold,mask_threshold=h["mask"]["threshold"]))
    return [pd.DataFrame(x) if not isinstance(x,pd.DataFrame) else x for x in (rows,bins,intervals,pd.concat(detail,ignore_index=True))]

def mask_calibration(base,vs,score,min_domains):
    require(vs.role.eq("calibrate").all(),"Mask gate threshold must use calibration-only images")
    q=base.merge(vs[ID].assign(score=score),on=ID,validate="many_to_one")
    require(len(q)>0 and set(q.generator)==set(GENERATORS),"Missing calibration prediction pairs")
    cells=[]
    for (ds,g),x in q.groupby(["dataset","generator"]):
        for k in ENDPOINTS:
            y=x[x.gt_area.gt(0) if k in LES else x.gt_area.eq(0)].dropna(subset=[k])
            if len(y):
                # Mean across run records per image, images within linked group,
                # then linked groups. Suppression zeros all lesion endpoints and FP.
                n=y.groupby(["cluster","image"]).image.transform("size").to_numpy(float)
                count=y.groupby("cluster").image.transform("nunique").to_numpy(float)
                w=1/(n*count);w/=w.sum()
                cells.append((ds,g,k,y.score.to_numpy(),w*y[k].to_numpy(),int(y.cluster.nunique())))
    support=sorted(set(ds for ds,g,k,p,w,n in cells if k=="fp_gt1pct" and n>=MIN_GROUPS and all(any(a==ds and b==gg and c==k and z>=MIN_GROUPS for a,b,c,_,_,z in cells) for gg in GENERATORS)))
    enough=len(support)>=min_domains and len({ds for ds,g,k,p,w,n in cells if k=="dice"})>=2
    grid=[]
    for t in GRID:
        # Delta relative to exact archived consistency (all changes nonpositive).
        delta={(ds,g,k):-float(w[p<t].sum()) for ds,g,k,p,w,n in cells}
        ok=all(d>=-LOSS-1e-10 if k in LES else d<=1e-10 for (_,_,k),d in delta.items())
        reduction={g:float(-np.mean([delta[ds,g,"fp_gt1pct"] for ds in support])) if support else 0. for g in GENERATORS}
        grid.append(dict(threshold=t,eligible=(t==0 or enough and ok),worst_lesion_delta=min(d for (_,_,k),d in delta.items() if k in LES),
                         fp_reduction=reduction,delta={"|".join(k):v for k,v in delta.items()}))
    best=max((r for r in grid if r["eligible"]),key=lambda r:(round(min(r["fp_reduction"].values()),12),round(np.mean(list(r["fp_reduction"].values())),12),-r["threshold"]))
    return dict(threshold=best["threshold"],support_met=bool(enough),supported_normal_domains=support,grid=grid)

def mask_score(d,v,score,bundle,tag):
    """Recompute confusion counts and paired metrics; new gate only suppresses existing consistency masks."""
    base=d[d.method.eq("consistency")].copy()
    rows=[];details=[]
    alternatives={k:d[d.method.eq(k)].copy() for k in ("raw","consistency","joint")}
    for name,(_,p) in score.items():
        q=base.merge(v[ID].assign(score=p),on=ID,validate="many_to_one")
        require(len(q)==len(base),"Missing prediction pairs")
        drop=q.score.lt(bundle[name]["mask"]["threshold"])
        q["suppressed"]=drop & (q.tp+q.fp).gt(0)
        q.loc[drop,"tp"]=0;q.loc[drop,"fp"]=0
        q.loc[drop,"fn"]=q.loc[drop,"gt_area"];q.loc[drop,"tn"]=q.loc[drop,"pixels"]-q.loc[drop,"gt_area"]
        tp,fp,fn,tn=[q[k].to_numpy() for k in ("tp","fp","fn","tn")]
        les=q.gt_area.to_numpy()>0;pred=tp+fp
        def div(a,b):return np.divide(a,b,out=np.ones(len(q),float),where=b!=0)
        q["dice"]=div(2*tp,2*tp+fp+fn);q["iou"]=div(tp,tp+fp+fn)
        q["detected_any"]=np.where(les,tp>0,np.nan);q["detected_iou50"]=np.where(les,q.iou>=.5,np.nan)
        q["fp_any"]=np.where(~les,pred>0,np.nan);q["fp_gt1pct"]=np.where(~les,pred/q.pixels.to_numpy()>.01,np.nan)
        require((q.tp+q.fn).eq(q.gt_area).all() and (q.tp+q.fp+q.fn+q.tn).eq(q.pixels).all(),"Mask geometry changed")
        alternatives[name]=q
        if name=="fused_robust":details.append(q[KEY+["cluster","gt_area","pixels","score","suppressed","tp","fp","fn","tn",*ENDPOINTS]].assign(evaluation=tag,arm=name))
    for (ds,g),b in base.groupby(["dataset","generator"]):
        b=b.set_index(KEY).sort_index()
        for arm,z in alternatives.items():
            x=z[z.dataset.eq(ds)&z.generator.eq(g)].set_index(KEY).sort_index()
            require(b.index.equals(x.index),"Masks unpaired")
            q=x.reset_index()
            for k in ENDPOINTS:
                q["delta"]=x[k].to_numpy()-b[k].to_numpy()
                # Endpoint NaNs exclude non-applicable targets. Dice is lesion only.
                e=q[q.gt_area.gt(0) if k in LES else q.gt_area.eq(0)]
                vals=group_values(e,k);delta=group_values(e,"delta")
                if not len(vals):continue
                lo,hi=bootstrap_mean(delta)
                rows.append(dict(evaluation=tag,dataset=ds,generator=g,arm=arm,endpoint=k,groups=len(vals),value_pct=vals.mean()*100,delta_pp=delta.mean()*100,
                                 conditional_ci_low_pp=lo*100,conditional_ci_high_pp=hi*100,
                                 suppressed_records=int(q.suppressed.sum()) if "suppressed" in q else np.nan))
    return pd.DataFrame(rows),pd.concat(details,ignore_index=True)

def readiness(mask,tag,primary):
    rows=[]
    for g,x in mask[mask.arm.eq(primary)].groupby("generator"):
        fp=x[x.endpoint.eq("fp_gt1pct")];support=fp[fp.groups.ge(MIN_GROUPS)]
        les=x[x.endpoint.isin(LES)];norm=x[x.endpoint.isin(NORM)]
        need=2 if tag=="holdout" else 1
        guard=bool(len(support)>=need and (les.delta_pp>=-100*LOSS-1e-8).all() and (norm.delta_pp<=1e-8).all())
        r=float(-support.delta_pp.mean()) if len(support) else np.nan
        rows.append(dict(evaluation=tag,generator=g,normal_domains=len(support),fp_reduction_pp=r,worst_lesion_delta_pp=float(les.delta_pp.min()),guardrails_met=guard,target_met=bool(guard and r>=100*FP_TARGET-1e-8)))
    return pd.DataFrame(rows)
