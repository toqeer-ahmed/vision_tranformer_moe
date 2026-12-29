"""Descriptive, paired endpoints. Conditional CIs only with confirmed patient IDs."""
import numpy as np
import pandas as pd
from selective_research.run import summarize
from .policy import KEYS, LOC_KEYS, METHODS, GENERATORS, score, mask_actions, risks, enriched, require,risk_summary
from selective_research.policy import METRICS

def score_all(q,policies):
    rows=[];risk=[]
    for g in GENERATORS:
        d,r=score(q[q.generator.eq(g)].reset_index(drop=True),policies[g]);rows.append(d);risk.append(r)
    return pd.concat(rows,ignore_index=True),pd.concat(risk,ignore_index=True)

def lock(q,p):
    frames=[]
    for g in GENERATORS:
        x=q[q.generator.eq(g)].reset_index(drop=True);a=mask_actions(x,p[g]);f=x[KEYS].copy()
        for k,v in a.items():f[k]=v
        for k,v in risks(x,a["two_stage"],p[g]).items():f[k]=v
        frames.append(f)
    return pd.concat(frames,ignore_index=True)

def evaluate(q,loc,lookup,raw,ref,recovery):
    from sam_research.evaluation import image_record
    from multidomain_research.independent import load_mask
    from .localizer import gt_mask
    # First evaluation-mask access by model analysis occurs after lock.
    gt={k:gt_mask(s) for k,s in lookup.items()}
    annotated=[]
    for row in q.to_dict("records"):
        k=(row["generator"],row["seed"],row["fold"],row["image"]);truth=gt[row["image"]]
        row["gt_area"]=int(truth.sum())
        for tag,paths in (("raw_",raw),("ref_",ref)):
            m=image_record(load_mask(paths[k]),truth,False)
            require(row[tag+"pred_area"]==m["pred_area"] and abs(row[tag+"pred_frac"]-m["pred_frac"])<1e-12,"Prediction drift")
            row.update({tag+x:m[x] for x in METRICS})
        annotated.append(row)
    locrows=[]
    for row in loc.to_dict("records"):
        k=(row["seed"],row["fold"],row["image"]);truth=gt[row["image"]]
        m=image_record(load_mask(recovery[k]) if k in recovery else np.zeros_like(truth),truth,False)
        require(m["pred_area"]==row["loc_pred_area"] and abs(m["pred_frac"]-row["loc_pred_frac"])<1e-12,"Recovery drift")
        row.update({"loc_"+x:m[x] for x in METRICS});locrows.append(row)
    return enriched(pd.DataFrame(annotated),pd.DataFrame(locrows),True)

def paired(q,allow=False):
    rows=[]
    for (ds,g),x in q.groupby(["dataset","generator"]):
        a=x[x.method.eq("two_stage")]
        for meth in ("raw","consistency","alternate_gated","localizer_unconditional"):
            b=x[x.method.eq(meth)]
            for name,les in (("dice",True),("detected_any",True),("fp_gt1pct",False)):
                aa=a[a.gt_area.gt(0).eq(les)];bb=b[b.gt_area.gt(0).eq(les)]
                y=aa.merge(bb,on=KEYS+["cluster"],validate="one_to_one",suffixes=("_a","_b"))
                require(len(y)==len(aa)==len(bb),"Unpaired outcomes")
                if not len(y):continue
                y["delta"]=y[name+"_a"]-y[name+"_b"]
                v=y.groupby(["cluster","image"]).delta.mean().groupby("cluster").mean().to_numpy()
                lo=hi=np.nan
                if allow and len(v)>=10:
                    rng=np.random.default_rng(2026)
                    draws=np.array([rng.choice(v,len(v),replace=True).mean() for _ in range(2000)])
                    lo,hi=np.quantile(draws,[.025,.975])
                rows.append(dict(dataset=ds,generator=g,contrast="two_stage_minus_"+meth,endpoint=name,
                    groups=len(v),delta_pp=100*v.mean(),ci95_low_pp=100*lo,ci95_high_pp=100*hi,
                    conditional_patient_ci=bool(allow and len(v)>=10)))
    return pd.DataFrame(rows)

def risk_pairs(r,allow=False):
    rows=[]
    for (ds,g),q in r.groupby(["dataset","generator"]):
        for pop,x in (("all",q),("initial_empty",q[q.initial_empty]),("initial_nonempty",q[~q.initial_empty])):
            if not len(x):continue
            for b in ("confidence_calibrated","pooled"):
                v=x.assign(delta=(x.split-x.failure)**2-(x[b]-x.failure)**2).groupby(["cluster","image"]).delta.mean().groupby("cluster").mean().to_numpy()
                lo=hi=np.nan
                if allow and len(v)>=10:
                    rng=np.random.default_rng(2026)
                    l=np.array([rng.choice(v,len(v),replace=True).mean() for _ in range(2000)])
                    lo,hi=np.quantile(l,[.025,.975])
                rows.append(dict(dataset=ds,generator=g,population=pop,contrast="split_minus_"+b,
                    groups=len(v),brier_delta=v.mean(),ci95_low=lo,ci95_high=hi,
                    conditional_patient_ci=bool(allow and len(v)>=10)))
    return pd.DataFrame(rows)

def tables(d,r,allow=False):
    a,b=risk_summary(r)
    keys=["dataset","generator","method"]
    recovery=summarize(d[d.initial_empty],keys)
    return {"comparison":summarize(d,keys),"per_seed":summarize(d,keys+["seed"]),
      "initial_empty_comparison":recovery,"paired_contrasts":paired(d,allow),"risk":a,"risk_coverage":b,
      "paired_brier":risk_pairs(r,allow)}
