"""Paired descriptive development summaries and optional conditional patient intervals."""
import numpy as np
import pandas as pd
from .policy import KEYS,weights,require

END=("dice","iou","recall","precision","detected_any","detected_iou50","empty_pred","fp_any","fp_gt1pct","recovered")

def summary(d,keys):
    rows=[]
    for ks,x in d.groupby(keys,sort=True):
        r=dict(zip(keys,ks));r.update(images=x.image.nunique(),records=len(x),groups=x.cluster.nunique())
        for k in END:
            if k=="recovered":z=x
            else:z=x[x.gt_area.eq(0) if k.startswith("fp_") else x.gt_area.gt(0)]
            z=z.dropna(subset=[k])
            r[k+"_pct"]=100*float(weights(z)@z[k].to_numpy(float)) if len(z) else np.nan
            r[k+"_groups"]=z.cluster.nunique()
        rows.append(r)
    return pd.DataFrame(rows)

def paired(d,ci=False):
    rows=[]
    for (ds,g),x in d.groupby(["dataset","generator"]):
        a=x[x.method.eq("consistency")].set_index(KEYS).sort_index()
        for meth,y in x.groupby("method"):
            y=y.set_index(KEYS).sort_index();require(y.index.equals(a.index),"Unpaired records")
            for name,les in (("dice",True),("detected_any",True),("fp_gt1pct",False)):
                v=(y[name]-a[name]).loc[a.gt_area.gt(0).eq(les)]
                s=a.loc[v.index].assign(delta=v).groupby(["cluster",pd.Grouper(level="image")]).delta.mean().groupby("cluster").mean().to_numpy()
                if not len(s):continue
                lo=hi=np.nan
                if ci and len(s)>=20:
                    rng=np.random.default_rng(2026);b=np.array([rng.choice(s,len(s),replace=True).mean() for _ in range(2000)])
                    lo,hi=np.quantile(b,[.025,.975])
                rows.append(dict(dataset=ds,generator=g,method=meth,contrast="minus_consistency",endpoint=name,
                    groups=len(s),delta_pp=100*s.mean(),ci95_low_pp=100*lo,ci95_high_pp=100*hi,conditional_ci=bool(ci and len(s)>=20)))
    return pd.DataFrame(rows)

def localization(q):
    r=[]
    for (ds,g),x in q.groupby(["dataset","generator"]):
        for pop,y in (("all",x),("initial_empty",x[x.initial_empty])):
            for model,col in (("old_box","old_box_iou"),("dense_heatmap_box","box_iou")):
                z=y[y.gt_area.gt(0)].dropna(subset=[col]);n=y[y.gt_area.eq(0)]
                boxname="old_box" if model=="old_box" else "box"
                prop=n[boxname].notna().astype(float)
                w=weights(z)
                r.append(dict(dataset=ds,generator=g,population=pop,localizer=model,
                    lesion_groups=z.cluster.nunique(),normal_groups=n.cluster.nunique(),
                    box_iou_pct=100*float(w@z[col]) if len(z) else np.nan,
                    box_iou50_pct=100*float(w@z[col].ge(.5)) if len(z) else np.nan,
                    normal_proposal_pct=100*float(weights(n)@prop) if len(n) else np.nan))
    return pd.DataFrame(r)

def tables(d,q,ci=False):
    return {"comparison":summary(d,["dataset","generator","method"]),
            "per_seed":summary(d,["dataset","generator","method","seed"]),
            "initial_empty":summary(d[d.initial_empty],["dataset","generator","method"]),
            "contrasts":paired(d,ci),"localization":localization(q)}
