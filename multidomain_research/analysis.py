"""All-cohort outcomes, group-weighted calibration and paired conditional intervals."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score
from selective_research.policy import KEYS,METRICS,eligible,candidate,decision
from selective_research.run import summarize
from .policy import weights,actions,risk_event,risk_features,prob
METHODS=("raw","ungated","consistency_only","prior_source_selector","prior_presence_gate",
         "multidomain_select","multidomain_gate")
ENDPOINTS=("dice","detected_any","detected_iou50","fp_any","fp_gt1pct")

def choices(q,bundle,prior,cal):
    """No label accesses. Every arm's action is fixed before any scoring."""
    zeros=np.zeros(len(q),bool); ones=~zeros
    e=eligible(q);a=actions(q,bundle)
    a["consistency_risk"]=prob(risk_features(q,e),bundle["risk"])
    take0=zeros.copy();gate0=zeros.copy();unc0=np.zeros(len(q));oldp=np.zeros(len(q))
    for keys, idx in q.groupby(["generator","seed","fold"]).indices.items():
        pol=prior[keys];old=cal[keys]
        sel,_,u,_=decision(q.iloc[idx],pol)
        take0[idx]=sel;unc0[idx]=u
        oldp[idx]=expit(q.iloc[idx].presence_logit.to_numpy()/old["temperature"])
        gate0[idx]=oldp[idx]<old["presence_threshold"]
    return {"raw":(zeros,zeros),"ungated":(ones,zeros),"consistency_only":(e,zeros),
            "prior_source_selector":(take0,zeros),"prior_presence_gate":(e,gate0),
            "multidomain_select":(a["take"],zeros),"multidomain_gate":(a["take"],a["suppress"])},a,unc0,oldp

def score(q, results, a, unc0, oldp):
    out=[]
    for method,(take,suppress) in results.items():
        r=q[["dataset",*KEYS,"cluster","gt_area","overlap_flagged_case"]].copy()
        n=(q.raw_tp+q.raw_fp+q.raw_fn+q.raw_tn).to_numpy()
        for k in METRICS:
            vals=candidate(q,take,k)
            if k in ("tp","fp","pred_area","pred_frac"): vals=np.where(suppress,0,vals)
            elif k=="fn": vals=np.where(suppress,q.gt_area,vals)
            elif k=="tn": vals=np.where(suppress,n-q.gt_area,vals)
            elif k in ("dice","iou"): vals=np.where(suppress,(q.gt_area==0).astype(float),vals)
            elif k in ("recall","detected_any","detected_iou50"): vals=np.where(suppress,np.where(q.gt_area>0,0,np.nan),vals)
            elif k=="precision": vals=np.where(suppress,np.nan,vals)
            elif k in ("fp_any","fp_gt1pct"): vals=np.where(suppress,np.where(q.gt_area==0,0,np.nan),vals)
            elif k=="empty_pred": vals=np.where(suppress,1,vals)
            r[k]=vals
        r["method"]=method;r["selected_ref"]=take;r["suppressed"]=suppress
        r["foundation"]="sam_vit_h"
        out.append(r)
    # Calibrated failure risk for the non-destructive selected mask. Compare the
    # label-free scores on exactly that error definition, not on different masks.
    risk=q[["dataset",*KEYS,"cluster","gt_area"]].copy()
    risk["failure"]=risk_event(q,a["take"]);risk["lesion"]=q.gt_area.gt(0).astype(int)
    risk["risk_probability"]=a["risk"];risk["presence_probability"]=a["presence"]
    risk["uncalibrated_presence"]=expit(q.presence_logit.to_numpy())
    risk["prior_source_presence"]=oldp
    risk["uncertainty_heuristic"]=unc0
    risk["one_minus_confidence"]=1-q.confidence
    risk["review"]=a["review"]
    risk["consistency_failure"]=risk_event(q,eligible(q))
    risk["consistency_risk_probability"]=a["consistency_risk"]
    risk["selected_dice"]=candidate(q,a["take"],"dice")
    risk["selected_detection"]=candidate(q,a["take"],"detected_any")
    risk["selected_fp_gt1pct"]=candidate(q,a["take"],"fp_gt1pct")
    return pd.concat(out,ignore_index=True),risk

def summaries(d):
    return summarize(d,["dataset","generator","foundation","method"]),summarize(d,["dataset","generator","foundation","method","seed"])

def contrasts(d,allow_group_bootstrap=True):
    rows=[];rng=np.random.default_rng(17012)
    for (ds,g),s in d.groupby(["dataset","generator"]):
        b=s[s.method.eq("consistency_only")].set_index(KEYS)
        for m in METHODS:
            if m=="consistency_only":continue
            a=s[s.method.eq(m)].set_index(KEYS)
            if not (a.index.is_unique and b.index.is_unique and len(a)==len(b) and a.index.isin(b.index).all()):
                raise ValueError("Unpaired test records")
            z=b.reindex(a.index)
            for e in ENDPOINTS:
                vals=(a[e]-z[e]).where(a.gt_area.eq(0) if e.startswith("fp") else a.gt_area.gt(0))
                x=pd.DataFrame({"v":vals,"cluster":a.cluster}).dropna().reset_index()
                v=x.groupby(["cluster","image"]).v.mean().groupby("cluster").mean().to_numpy()
                lo=hi=est=np.nan
                if len(v):est=float(v.mean()*100)
                if allow_group_bootstrap and len(v)>=10:
                    boot=v[rng.integers(0,len(v),size=(2000,len(v)))].mean(1)*100
                    lo,hi=np.quantile(boot,[.025,.975])
                rows.append(dict(dataset=ds,generator=g,method=m,reference="consistency_only",endpoint=e,
                                 delta_pp=est,lo_pp=lo,hi_pp=hi,n_groups=len(v)))
    return pd.DataFrame(rows)

def calibration(d):
    all_tables=[]
    for scope in ("fixed_consistency","selected"):
        x=d.copy()
        if scope=="fixed_consistency":
            x["failure"]=x.consistency_failure
            x["risk_probability"]=x.consistency_risk_probability
        tables=_calibration(x)
        for t in tables:t["mask_scope"]=scope
        all_tables.append(tables)
    return tuple(pd.concat([v[i] for v in all_tables],ignore_index=True) for i in range(3))

def _calibration(d):
    rows=[];curves=[];bins=[]
    for (ds,g),x in d.groupby(["dataset","generator"]):
        for population,q in (("all",x),("lesion",x[x.lesion.eq(1)]),("normal",x[x.lesion.eq(0)])):
            if not len(q):continue
            w=weights(q)
            for endpoint,col in (("failure","risk_probability"),("failure","uncertainty_heuristic"),
                 ("failure","one_minus_confidence"),("lesion","presence_probability"),
                 ("lesion","uncalibrated_presence"),("lesion","prior_source_presence")):
                y=q[endpoint].to_numpy();p=np.clip(q[col].to_numpy(),1e-7,1-1e-7)
                brier=float(np.dot(w,(p-y)**2));logloss=float(-np.dot(w,y*np.log(p)+(1-y)*np.log1p(-p)))
                ece=0.
                for j in range(10):
                    m=(p>=j/10)&(p<=(j+1)/10 if j==9 else p<(j+1)/10)
                    if not m.any():continue
                    mass=w[m].sum();pred=np.average(p[m],weights=w[m]);actual=np.average(y[m],weights=w[m])
                    ece+=mass*abs(pred-actual)
                    bins.append(dict(dataset=ds,generator=g,population=population,endpoint=endpoint,score=col,bin=j,
                                      mass=mass,predicted=pred,observed=actual))
                discr=len(np.unique(y))==2
                rows.append(dict(dataset=ds,generator=g,population=population,endpoint=endpoint,score=col,
                    groups=q.cluster.nunique(),prevalence=np.dot(w,y),brier=brier,logloss=logloss,ece=ece,
                    auroc=roc_auc_score(y,p,sample_weight=w) if discr else np.nan,
                    auprc=average_precision_score(y,p,sample_weight=w) if discr else np.nan,
                    # Heuristic scores are not probability estimates. Their Brier/ECE are diagnostic only.
                    calibrated_score=col in ("risk_probability","presence_probability","prior_source_presence")))
            for col in ("risk_probability","uncertainty_heuristic","one_minus_confidence"):
                for t in (.2,.4,.5,.6,.8,1.01):
                    keep=q[col].to_numpy()<t;bad=q.failure.to_numpy()
                    mass=w[keep].sum();badmass=np.dot(w,bad)
                    curves.append(dict(dataset=ds,generator=g,population=population,score=col,threshold=t,
                        coverage=mass,failure_retained=np.dot(w[keep],bad[keep])/mass if mass else np.nan,
                        failure_flagged=np.dot(w[~keep],bad[~keep])/badmass if badmass else np.nan,
                        all_failure=badmass))
    return pd.DataFrame(rows),pd.DataFrame(curves),pd.DataFrame(bins)

def paired_brier(r_multi,r_source,allow_group_bootstrap=True):
    """Primary contrast on the IDENTICAL consistency-mask error event.
    Delta < 0 favors multi-domain; percentile group bootstrap conditional on fits.
    """
    rows=[];rng=np.random.default_rng(281226)
    keys=["dataset",*KEYS]
    a=r_multi.set_index(keys);b=r_source.set_index(keys)
    if not(a.index.is_unique and b.index.is_unique and len(a)==len(b) and a.index.isin(b.index).all()):
        raise ValueError("Unpaired fixed-mask risks")
    b=b.reindex(a.index)
    if not (a.consistency_failure.equals(b.consistency_failure) and a.cluster.equals(b.cluster)):
        raise ValueError("Fixed-mask outcome/group differs")
    d=a.reset_index()[keys+["cluster","gt_area"]].copy()
    y=a.consistency_failure.to_numpy();d["delta"]=(a.consistency_risk_probability.to_numpy()-y)**2-(b.consistency_risk_probability.to_numpy()-y)**2
    for (ds,g),x in d.groupby(["dataset","generator"]):
        for pop,q in (("all",x),("lesion",x[x.gt_area.gt(0)]),("normal",x[x.gt_area.eq(0)])):
            if not len(q):continue
            v=q.groupby(["cluster","image"]).delta.mean().groupby("cluster").mean().to_numpy()
            lo=hi=np.nan
            if allow_group_bootstrap and len(v)>=10:
                boot=v[rng.integers(0,len(v),size=(2000,len(v)))].mean(1)
                lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(dataset=ds,generator=g,population=pop,mask_scope="fixed_consistency",
                contrast="multidomain_minus_busi_only",delta_brier=float(v.mean()),lo=lo,hi=hi,n_groups=len(v)))
    return pd.DataFrame(rows)
