"""Label-free recovery/risk actions with separate development-only fitting.
A nonempty source mask cannot be replaced by the recovery stage.
"""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score
from multidomain_research.policy import partition, weights, fit_prob, prob
from selective_research.policy import eligible, METRICS

KEYS = ["dataset","generator","seed","fold","image"]
LOC_KEYS = ["dataset","seed","fold","image"]
GENERATORS = ("swin_vanilla","deeplabv3")
GRID = (0.,.25,.5,.75,.9,.95,1.01)
METHODS = ("raw","consistency","alternate_unconditional","alternate_gated",
           "localizer_unconditional","two_stage")
EPS=1e-7

def require(x,msg):
    if not x: raise ValueError(msg)

def enriched(base,loc,scored=False):
    """Enrich from paired raw/ref and shared localizer outputs. No outcomes required."""
    q=base.reset_index(drop=True).copy()
    require(not q.duplicated(KEYS).any() and set(q.generator)==set(GENERATORS),"Bad generator roster")
    require(not loc.duplicated(LOC_KEYS).any(),"Duplicate localizer rows")
    q["base_take"]=eligible(q)
    for k in ("pred_area","pred_frac"):
        q["base_"+k]=np.where(q.base_take,q["ref_"+k],q["raw_"+k])
    q["empty"]=q.raw_pred_area.eq(0)
    require(q.loc[q["empty"],"base_pred_area"].eq(0).all(),"Consistency altered an empty mask")
    extra=["base_pred_area","base_pred_frac","confidence"]
    if scored:
        for k in METRICS:
            q["base_"+k]=np.where(q.base_take,q["ref_"+k],q["raw_"+k])
        extra=list(dict.fromkeys(extra+["base_"+k for k in METRICS]))
    alt=q[KEYS+extra].copy()
    alt["generator"]=alt.generator.map(dict(zip(GENERATORS,GENERATORS[::-1])))
    alt=alt.rename(columns={k:"alt_"+k.removeprefix("base_") for k in extra})
    q=q.merge(alt,on=KEYS,how="left",validate="one_to_one",indicator=True)
    require(q._merge.eq("both").all(),"Unpaired alternate candidate")
    q=q.drop(columns="_merge").merge(loc,on=LOC_KEYS,how="left",validate="many_to_one",indicator=True)
    require(q._merge.eq("both").all(),"Missing localizer prediction")
    return q.drop(columns="_merge")

def mask_actions(q, policy):
    """0=keep consistency, 1=localizer+SAM, 2=alternate generator consistency, 3=raw."""
    e=q["empty"].to_numpy(bool)
    loc=e&q.loc_pred_area.gt(0).to_numpy()
    alt=e&q.alt_pred_area.gt(0).to_numpy()
    zeros=np.zeros(len(q),np.int8)
    return {"raw":zeros+3,"consistency":zeros.copy(),
            "alternate_unconditional":np.where(alt,2,0).astype(np.int8),
            "alternate_gated":np.where(alt&q.alt_confidence.ge(policy["alt_threshold"]).to_numpy(),2,0).astype(np.int8),
            "localizer_unconditional":np.where(loc,1,0).astype(np.int8),
            "two_stage":np.where(loc&q.loc_probability.ge(policy["loc_threshold"]).to_numpy(),1,0).astype(np.int8)}

def metric(q,action,k):
    return np.select([action==1,action==2,action==3],
                     [q["loc_"+k],q["alt_"+k],q["raw_"+k]],default=q["base_"+k])

def failures(q,action):
    return np.where(q.gt_area.gt(0),metric(q,action,"dice")<.5,
                    metric(q,action,"fp_gt1pct")>0).astype(int)

def group_mean(q,v):
    s=q[["cluster","image"]].copy();s["value"]=v
    return float(s.dropna(subset=["value"]).groupby(["cluster","image"]).value.mean().groupby("cluster").mean().mean())

def domain_endpoints(q,action):
    ans={}
    for ds,x in q.groupby("dataset"):
        a=action[q.index.get_indexer(x.index)]
        out={}
        for k,les in [("dice",True),("detected_any",True),("fp_gt1pct",False),("fp_any",False)]:
            m=x.gt_area.gt(0).to_numpy()==les
            if m.any():out[k]=group_mean(x.loc[m],metric(x,a,k)[m]);out[k+"_groups"]=int(x.loc[m,"cluster"].nunique())
        ans[ds]=out
    return ans

def threshold(q,kind):
    # q is only the preassigned threshold-selection partition. Same budget for both recovery arms.
    require(q.role.eq("development").all(),"Threshold fit on non-development cohort")
    base=domain_endpoints(q,np.zeros(len(q),np.int8))
    enough=sum(o.get("fp_gt1pct_groups",0)>=5 for o in base.values())>=2
    rows=[]
    for t in GRID:
        policy={"loc_threshold":t,"alt_threshold":t}
        a=mask_actions(q,policy)["two_stage" if kind=="loc" else "alternate_gated"]
        cur=domain_endpoints(q,a)
        # All available normal domains constrained, including small ones. No-action always eligible.
        ok=t==1.01 or (enough and all(
            c.get("dice",0)>=b.get("dice",0)-.01-1e-12
            and c.get("detected_any",0)>=b.get("detected_any",0)-.01-1e-12
            and c.get("fp_gt1pct",0)<=b.get("fp_gt1pct",0)+.03+1e-12
            for d,b in base.items() for c in [cur[d]]))
        value=float(np.mean([c["dice"] for c in cur.values() if "dice" in c]))
        rows.append(dict(threshold=t,eligible=bool(ok),mean_dice=value,domains=cur))
    best=max((r for r in rows if r["eligible"]),key=lambda r:(r["mean_dice"],r["threshold"]))
    return best["threshold"],rows,enough

def features(q,a,branch):
    # All inputs are image-model predictions, never labels or GT geometry.
    selected_frac=np.select([a==1,a==2,a==3],[q.loc_pred_frac,q.alt_pred_frac,q.raw_pred_frac],default=q.base_pred_frac)
    common=np.column_stack([q.confidence,q.loc_probability,q.alt_confidence,
                           expit(q.presence_logit.clip(-50,50)),q.base_pred_frac,
                           q.mask_agreement_iou,selected_frac,(a==1).astype(float)])
    conf=np.where(a==1,q.loc_probability,q.confidence)
    if branch=="confidence":return (1-conf)[:,None]
    if branch=="pooled":return np.column_stack([common,q["empty"].astype(float)])
    return common

def fit_risk(q,a,part):
    y=failures(q,a)
    models={}
    for tag in ("confidence","pooled","empty","nonempty"):
        branch=np.ones(len(q),bool) if tag in ("confidence","pooled") else q["empty"].to_numpy()==(tag=="empty")
        fit=branch&part.eq("fit").to_numpy(); cal=branch&part.eq("calibrate").to_numpy()
        if not fit.any() or not cal.any():
            require(tag in ("empty","nonempty"),"Missing fit/calibration groups")
            models[tag]=None;continue
        x=features(q,a,tag)
        models[tag]=fit_prob(x[fit],y[fit],weights(q.loc[fit]),x[cal],y[cal],weights(q.loc[cal]))
    return models

def fit(q):
    require(q.role.eq("development").all() and q.generator.nunique()==1,"Fit only on development, one generator")
    require(q.overlap_flagged_case.eq(0).all() and not q.duplicated(KEYS).any(),"Bad fit records")
    q=q.reset_index(drop=True)
    part=partition(q)
    sel=q.loc[part.eq("select")].reset_index(drop=True)
    t,tgrid,ok=threshold(sel,"loc");u,ugrid,_=threshold(sel,"alt")
    p={"loc_threshold":t,"alt_threshold":u,"localizer_grid":tgrid,"alternate_grid":ugrid,
       "normal_selection_eligible":ok,"partition_group_counts":{str(k):int(v) for k,v in
       q.assign(part=part).drop_duplicates(["dataset","cluster"]).part.value_counts().items()}}
    a=mask_actions(q,p)["two_stage"]
    p["risk"]=fit_risk(q,a,part)
    return p

def risks(q,a,p):
    """All three probability arms score the identical two-stage mask."""
    m=p["risk"]
    pooled=prob(features(q,a,"pooled"),m["pooled"])
    simple=prob(features(q,a,"confidence"),m["confidence"])
    split=pooled.copy()
    for tag in ("empty","nonempty"):
        b=q["empty"].to_numpy()==(tag=="empty")
        if b.any() and m[tag] is not None:split[b]=prob(features(q,a,tag)[b],m[tag])
    return dict(confidence_calibrated=simple,pooled=pooled,split=split)

def score(q,p):
    acts=mask_actions(q,p);rs=[]
    for name,a in acts.items():
        r=q[KEYS+["cluster","gt_area","overlap_flagged_case"]].copy()
        for k in METRICS:r[k]=metric(q,a,k)
        r["method"]=name;r["foundation"]="sam_vit_h"
        r["initial_empty"]=q["empty"];r["recovered"]=((a==1)|(a==2));r["action"]=a
        rs.append(r)
    a=acts["two_stage"]
    rr=q[KEYS+["cluster","gt_area"]].copy()
    rr["initial_empty"]=q["empty"];rr["failure"]=failures(q,a)
    for k,v in risks(q,a,p).items():rr[k]=v
    rr["uncalibrated_confidence"]=1-np.where(a==1,q.loc_probability,q.confidence)
    return pd.concat(rs,ignore_index=True),rr

def risk_summary(r):
    rows=[];coverage=[]
    for (ds,g),x in r.groupby(["dataset","generator"]):
        for pop,q in [("all",x),("lesion",x[x.gt_area.gt(0)]),("normal",x[x.gt_area.eq(0)]),
                      ("initial_empty",x[x.initial_empty]),("initial_nonempty",x[~x.initial_empty])]:
            if not len(q):continue
            w=weights(q);y=q.failure.to_numpy()
            for tag in ("confidence_calibrated","pooled","split","uncalibrated_confidence"):
                p=np.clip(q[tag].to_numpy(),EPS,1-EPS)
                ece=sum(abs(np.dot(w[b],p[b])-np.dot(w[b],y[b])) for j in range(10)
                        for b in [(p>=j/10)&(p<(j+1)/10)])
                rows.append(dict(dataset=ds,generator=g,population=pop,score=tag,images=q.image.nunique(),
                   groups=q.cluster.nunique(),failure=np.dot(w,y),brier=np.dot(w,(p-y)**2),
                   logloss=-np.dot(w,y*np.log(p)+(1-y)*np.log1p(-p)),ece=ece,
                   auroc=roc_auc_score(y,p,sample_weight=w) if len(np.unique(y))>1 else np.nan,
                   auprc=average_precision_score(y,p,sample_weight=w) if len(np.unique(y))>1 else np.nan))
                for t in (.2,.4,.5,.6,.8,1.01):
                    keep=p<t; mass=w[keep].sum();bad=np.dot(w,y)
                    coverage.append(dict(dataset=ds,generator=g,population=pop,score=tag,threshold=t,
                        coverage=mass,failure_retained=np.dot(w[keep],y[keep])/mass if mass else np.nan,
                        failure_flagged=np.dot(w[~keep],y[~keep])/bad if bad else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(coverage)
