"""Development-only, domain/group-balanced calibration. No target labels in action().
The final policy uses a fixed feature family, regularization and threshold grid.
All three development partitions are disjoint at the supplied group level.
"""
import hashlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from selective_research.policy import features, eligible, candidate, require

DOMAINS = ("busi", "busbra", "breast", "bus_uclm")
GAIN_GRID = (-.05, 0., .01, .02, .04, .08, .15, 2.)
GATE_GRID = (0., .01, .025, .05, .10, .15, .20, .30, .40, .50)
DICE_TOL, DET_TOL, FP_TOL = .01, .01, .03
REVIEW = .5
RISK_DICE = .5
# Equal total weight per domain, per group within domain, per image within group,
# and per repeated model prediction within image. Normal/lesion subpopulations
# are NOT artificially balanced when calibrating probabilities.
def weights(q):
    require(len(q)>0, "No calibration rows")
    keys = ["dataset","cluster","image"]
    n = q.groupby(keys).image.transform("size").to_numpy(float)
    k = q.groupby(keys[:2]).image.transform("nunique").to_numpy(float)
    c = q.groupby("dataset").cluster.transform("nunique").to_numpy(float)
    w = 1/(n*k*c)
    return w/w.sum()

def partition(q):
    require(q.role.eq("development").all(), "Only development rows can fit")
    # Stratify entire groups by their presence composition. Never use outcome quality.
    labels = q.assign(lesion=q.gt_area.gt(0)).groupby(["dataset","cluster"]).lesion.agg(["min","max"])
    mapping={}
    for (ds,lo,hi), g in labels.reset_index().groupby(["dataset","min","max"]):
        ids=sorted(g.cluster, key=lambda c:hashlib.sha256(("multi-v1|"+ds+"|"+str(c)).encode()).digest())
        for i,c in enumerate(ids):
            # Cycle 2 fit, 1 probability-calibration, 1 threshold-selection.
            mapping[(ds,c)]=("fit","fit","calibrate","select")[i%4]
    p=pd.Series([mapping[k] for k in zip(q.dataset,q.cluster)],index=q.index)
    require(set(p)=={"fit","calibrate","select"}, "Inadequate group partitions")
    return p

def standard(x,w):
    mean=np.average(x,axis=0,weights=w)
    scale=np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(1e-6)
    return mean,scale

def fit_linear(x,y,w,logistic=False):
    x=np.asarray(x,float);y=np.asarray(y,float);w=np.asarray(w,float)
    mean,scale=standard(x,w)
    if logistic and len(np.unique(y))<2:
        return dict(mean=mean.tolist(),scale=scale.tolist(),coef=[0.]*x.shape[1],
                    intercept=float(logit(np.clip(np.average(y,weights=w),1e-5,1-1e-5))),constant=True)
    # Fixed regularization on total effective weight = 100 weighted observations.
    model=(LogisticRegression(C=.2,solver="lbfgs",max_iter=1000,random_state=0)
           if logistic else Ridge(alpha=10.))
    model.fit((x-mean)/scale,y,sample_weight=w/w.sum()*100)
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=np.asarray(model.coef_).reshape(-1).tolist(),
                intercept=float(np.asarray(model.intercept_).reshape(-1)[0]),constant=False)

def linear(x,model):
    return (np.asarray(x)-np.array(model["mean"]))/np.array(model["scale"])@np.array(model["coef"])+model["intercept"]

def fit_prob(x,y,w,xc,yc,wc):
    base=fit_linear(x,y,w,True)
    if len(np.unique(yc))<2:
        return {"base":base,"platt":None}
    platt=fit_linear(linear(xc,base)[:,None],yc,wc,True)
    return {"base":base,"platt":platt}

def prob(x,model):
    z=linear(x,model["base"])
    if model["platt"] is not None:
        z=linear(z[:,None],model["platt"])
    return expit(z)

def risk_features(q,take):
    x=features(q)
    frac=np.where(take,q.ref_pred_frac,q.raw_pred_frac)
    return np.column_stack([x,take.astype(float),frac])

def risk_event(q,take):
    return np.where(q.gt_area.gt(0),candidate(q,take,"dice")<RISK_DICE,
                    candidate(q,take,"fp_gt1pct")>0).astype(int)

def domain_scores(q,take,suppress=None):
    if suppress is None: suppress=np.zeros(len(q),bool)
    cols={"dice":True,"detected_any":True,"fp_gt1pct":False}
    result={}
    for ds in q.dataset.unique():
        out={}
        for k,les in cols.items():
            m=(q.dataset==ds)&(q.gt_area.gt(0)==les)
            if m.any():
                d=q.loc[m,["cluster","image"]].copy()
                d["v"]=np.where(suppress,0,candidate(q,take,k))[m.to_numpy()]
                out[k]=float(d.groupby(["cluster","image"]).v.mean().groupby("cluster").mean().mean())
                out[k+"_n"]=int(d.cluster.nunique())
        result[ds]=out
    return result

def admissible(point,base,fp=True):
    return all(all(v[k]>=b[k]-tol-1e-12 for k,tol in
                   (("dice",DICE_TOL),("detected_any",DET_TOL)) if k in b)
               and (not fp or "fp_gt1pct" not in b or v["fp_gt1pct"]<=b["fp_gt1pct"]+FP_TOL+1e-12)
               for ds,b in base.items() for v in [point[ds]])

def average(scores,key):
    vals=[r[key] for r in scores.values() if key in r]
    return float(np.mean(vals)) if vals else None

def choose(q,bundle):
    e=eligible(q)
    s=linear(features(q),bundle["gain"])
    t=bundle["gain_threshold"]
    take=e if t is None else e&(s>=t)
    p=prob(features(q),bundle["presence"])
    risk=prob(risk_features(q,take),bundle["risk"])
    suppress=p<bundle["gate_threshold"]
    return take,p,risk,suppress

def fit_bundle(q):
    require(q.role.eq("development").all() and set(q.dataset)<=set(DOMAINS),
            "Refuse target/independent rows")
    require(q.generator.nunique()==1 and not q.duplicated(["dataset","generator","seed","fold","image"]).any(),
            "Invalid development records")
    require(q.overlap_flagged_case.eq(0).all(),"Remove overlap-flagged cases")
    p=partition(q)
    a,b,c=[q.loc[p.eq(k)] for k in ("fit","calibrate","select")]
    # Preserve group identities in each partition and record aggregate counts only.
    nums={k:{ds:dict(groups=int(t.cluster.nunique()),lesion_groups=int(t.loc[t.gt_area.gt(0),"cluster"].nunique()),
                    normal_groups=int(t.loc[t.gt_area.eq(0),"cluster"].nunique())) for ds,t in x.groupby("dataset")}
          for k,x in zip(("fit","calibrate","select"),(a,b,c))}
    la=a[a.gt_area.gt(0)]
    gain=fit_linear(features(la),la.ref_dice-la.raw_dice,weights(la))
    presence=fit_prob(features(a),a.gt_area.gt(0),weights(a),features(b),b.gt_area.gt(0),weights(b))
    def risk_data(d):
        # Calibrate quality of the two possible actions, using both candidates equally.
        t0=np.zeros(len(d),bool);t1=np.ones(len(d),bool)
        return np.vstack([risk_features(d,t0),risk_features(d,t1)]),np.r_[risk_event(d,t0),risk_event(d,t1)],np.tile(weights(d)/2,2)
    risk=fit_prob(*risk_data(a),*risk_data(b))
    e=eligible(c);s=linear(features(c),gain)
    baseline=domain_scores(c,e)
    grid=[]
    for t in (None,*GAIN_GRID):
        take=e if t is None else e&(s>=t)
        scores=domain_scores(c,take)
        grid.append(dict(threshold=t,scores=scores,eligible=bool(admissible(scores,baseline)),
                         dice=average(scores,"dice")))
    best=max((g for g in grid if g["eligible"]),key=lambda g:(g["dice"],g["threshold"] is None))
    t=best["threshold"]
    take=e if t is None else e&(s>=t)
    selected=domain_scores(c,take)
    p=prob(features(c),presence)
    # Gating is a separate, explicitly destructive secondary ablation.
    # Need >=2 normal domains with >=5 selection groups for any nonzero gate.
    can_gate=sum(v.get("fp_gt1pct_n",0)>=5 for v in selected.values())>=2
    gate_grid=[]
    for gt in GATE_GRID:
        scores=domain_scores(c,take,p<gt)
        ok=gt==0 or (can_gate and admissible(scores,baseline) and admissible(scores,selected))
        gate_grid.append(dict(threshold=gt,scores=scores,eligible=bool(ok),fp=average(scores,"fp_gt1pct")))
    chosen=min((g for g in gate_grid if g["eligible"]),
               key=lambda g:(g["fp"] if g["fp"] is not None else 1,g["threshold"]))
    return dict(gain=gain,presence=presence,risk=risk,gain_threshold=t,
                gate_threshold=chosen["threshold"],normal_gate_eligible=can_gate,
                partitions=nums,gain_grid=grid,gate_grid=gate_grid)

def actions(q,bundle):
    """Only calls label-free features, no outcomes. Review NEVER erases a prediction."""
    take,p,risk,suppress=choose(q,bundle)
    return {"take":take,"presence":p,"risk":risk,"suppress":suppress,"review":risk>=REVIEW}
