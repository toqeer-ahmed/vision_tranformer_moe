"""Group-weighted paired descriptive evaluation; no test-set model selection."""
import numpy as np
import pandas as pd
from .data import KEY,require
from .policy import METHODS,ENDPOINTS,LES,NORM,TOL,TARGET_FP_REDUCTION,group_weight,predict,action,outcomes

def score(q,bundle,tag):
    rows=[]
    for g,x in q.groupby("generator"):
        x=x.reset_index(drop=True);p=bundle[g];s=predict(x,p["models"])
        for method in METHODS:
            t=p["methods"][method];a=action(x,s,method,t["sup"],t["ref"])
            d=x[KEY+["cluster","gt_area","pixels","initial_empty"]].copy()
            d["evaluation"]=tag;d["method"]=method;d["action"]=a
            d["suppressed"]=a==2;d["refined"]=a==1
            d["presence_rank_score"]=s.learned;d["predicted_dice_gain"]=s.gain
            for k,v in outcomes(x,a).items():d[k]=v
            rows.append(d)
    return pd.concat(rows,ignore_index=True)

def group_values(q,k):
    return q.dropna(subset=[k]).groupby(["cluster","image"])[k].mean().groupby("cluster").mean()

def summary(d,keys):
    rows=[]
    for ks,x in d.groupby(keys,sort=True):
        r=dict(zip(keys,ks));r.update(images=x.image.nunique(),records=len(x),groups=x.cluster.nunique())
        endpoints=(*LES,"iou","recall","precision","empty_pred",*NORM,"suppressed_lesions","suppressed_normals","refined")
        for k in endpoints:
            if k in ("suppressed_lesions","suppressed_normals"):
                y=x[x.gt_area.gt(0) if k=="suppressed_lesions" else x.gt_area.eq(0)];v=group_values(y,"suppressed")
            elif k=="refined":v=group_values(x,k)
            else:
                y=x[x.gt_area.eq(0) if k in NORM else x.gt_area.gt(0)];v=group_values(y,k)
            r[k+"_pct"]=float(v.mean()*100) if len(v) else np.nan;r[k+"_groups"]=len(v)
        rows.append(r)
    return pd.DataFrame(rows)

def paired(d):
    rows=[]
    for (ds,g),x in d.groupby(["dataset","generator"]):
        a=x[x.method.eq("consistency")].set_index(KEY).sort_index()
        for method,y in x.groupby("method"):
            y=y.set_index(KEY).sort_index();require(y.index.equals(a.index),"Unpaired outcomes")
            for e in ENDPOINTS:
                z=a[a.gt_area.gt(0) if e in LES else a.gt_area.eq(0)].copy()
                z["delta"]=y[e]-a[e]
                v=group_values(z.reset_index(),"delta").to_numpy()
                if not len(v):continue
                # Descriptive conditional group bootstrap only on domains having
                # >=20 linked groups; not independent patients/training seeds.
                lo=hi=np.nan
                if len(v)>=20:
                    rng=np.random.default_rng(2026)
                    draws=rng.integers(0,len(v),size=(1500,len(v)))
                    lo,hi=np.quantile(v[draws].mean(1),[.025,.975])
                rows.append(dict(dataset=ds,generator=g,method=method,endpoint=e,groups=len(v),
                    delta_pp=float(v.mean()*100),conditional_ci95_low_pp=lo*100,conditional_ci95_high_pp=hi*100,
                    ci_type="descriptive_fixed_checkpoint_linked_group" if len(v)>=20 else "withheld_lt20_groups"))
    return pd.DataFrame(rows)

def readiness(contrasts):
    rows=[]
    for (g,m),x in contrasts.groupby(["generator","method"]):
        fp=x[x.endpoint.eq("fp_gt1pct")];normal=fp[fp.groups.ge(5)]
        les=x[x.endpoint.isin(LES)];both=x[x.endpoint.isin(NORM)]
        met=bool(len(normal)>=2 and (les.delta_pp>=-TOL*100-1e-8).all() and (both.delta_pp<=1e-8).all())
        reduction=float(-normal.delta_pp.mean()) if len(normal) else None
        rows.append(dict(generator=g,method=m,normal_support_domains=len(normal),mean_supported_fp_reduction_pp=reduction,
            worst_lesion_delta_pp=float(les.delta_pp.min()),worst_normal_fp_delta_pp=float(both.delta_pp.max()) if len(both) else None,
            guardrails_met=met,development_target_met=bool(met and reduction is not None and reduction>=TARGET_FP_REDUCTION*100-1e-8)))
    return pd.DataFrame(rows)
