"""Fixed, source-validation-only selective-refinement policy.

A decision chooses one existing candidate mask; never forces an empty mask.
Feature construction is label-free. Outcomes are used only by fit_policy and evaluation.
"""
import hashlib
import numpy as np
import pandas as pd

KEYS = ["generator", "seed", "fold", "image"]
METRICS = ("dice", "iou", "recall", "precision", "detected_any", "detected_iou50",
           "fp_any", "fp_gt1pct", "empty_pred", "tp", "fp", "fn", "tn",
           "pred_area", "pred_frac")
FEATURES = ("confidence", "agreement", "log_area_ratio", "raw_frac",
            "ref_frac", "presence_uncertainty", "presence_score")
THRESHOLDS = (-1., 0., .01, .02, .04, .08, .15, 2.)
RIDGE = 10.
DET_TOL = .01
FP_TOL = .03
REVIEW_THRESHOLD = .80

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def pair(raw, ref):
    """Join candidates by run/image, with exact paired GT and geometry checks."""
    require(not raw.duplicated(KEYS).any() and not ref.duplicated(KEYS).any(),
            "Duplicate candidate keys")
    keep = KEYS + ["gt_area", "cluster", "overlap_flagged_case", "confidence",
                   "presence_logit", *METRICS]
    left = raw[keep].rename(columns={m: "raw_"+m for m in METRICS})
    right = ref[KEYS+["gt_area", "cluster", "overlap_flagged_case",
                     "mask_agreement_iou", "refined_area_ratio", "consistency_accept", *METRICS]]
    right = right.rename(columns={m: "ref_"+m for m in METRICS})
    q = left.merge(right, on=KEYS, how="outer", validate="one_to_one", indicator=True,
                   suffixes=("", "_check"))
    require(q["_merge"].eq("both").all(), "Missing paired candidate")
    for k in ("gt_area","cluster","overlap_flagged_case"):
        require(q[k].equals(q[k+"_check"]), "Candidate mismatch: "+k)
        q.drop(columns=k+"_check", inplace=True)
    q.drop(columns="_merge", inplace=True)
    for p in ("raw_", "ref_"):
        require((q[p+"tp"]+q[p+"fn"]==q.gt_area).all()
                and (q[p+"tp"]+q[p+"fp"]==q[p+"pred_area"]).all(), "Invalid mask counts")
    n = lambda p: sum(q[p+m] for m in ("tp","fp","fn","tn"))
    require((n("raw_")==n("ref_")).all() and (n("raw_")>0).all(), "Image geometry differs")
    require(q.consistency_accept.isin([0,1]).all(), "Missing consistency decision")
    return q

def features(q):
    """No GT / Dice / confusion-derived TP/FP used; only candidate properties."""
    z = np.clip(q.presence_logit.to_numpy(float), -30, 30)
    p = 1/(1+np.exp(-z))
    x = np.column_stack([q.confidence, q.mask_agreement_iou,
                        np.log(np.clip(q.refined_area_ratio, .01, 100.)),
                        q.raw_pred_frac, q.ref_pred_frac, 2*np.minimum(p,1-p),p])
    require(np.isfinite(x).all(), "Missing or invalid label-free feature")
    require(((x[:,0:2]>=0)&(x[:,0:2]<=1)).all(), "Invalid confidence/agreement")
    return x

def group_partition(q):
    """Fixed hash ordering, all same-cluster items stay together.
    Stratification uses source-validation labels only, not quality outcomes.
    Mixed groups count as lesion groups. No seed/threshold search.
    """
    labels = q.groupby("cluster").gt_area.max().gt(0)
    fit = set()
    for label in (False, True):
        groups = sorted(labels[labels==label].index,
                        key=lambda c: hashlib.sha256(("selective-v1|"+str(c)).encode()).digest())
        fit.update(groups[::2])
    mask = q.cluster.isin(fit).to_numpy()
    return mask, ~mask

def gmean(q, values, lesion):
    m = (q.gt_area.to_numpy()>0)==lesion
    if not m.any(): return None
    return float(pd.Series(np.asarray(values)[m]).groupby(q.cluster.to_numpy()[m]).mean().mean())

def candidate(q, take, key):
    return np.where(take, q["ref_"+key].to_numpy(), q["raw_"+key].to_numpy())

def eligible(q):
    # Retain raw if empty prompt/refinement, implausible ratio or disagreement.
    return (q.consistency_accept.to_numpy()==1)&(q.raw_pred_area.to_numpy()>0)&(q.ref_pred_area.to_numpy()>0)

def gain(q, policy):
    x = features(q)
    if policy["fallback"]:
        return np.zeros(len(q))
    return (x-np.array(policy["mean"])) / np.array(policy["scale"]) @ np.array(policy["coef"]) + policy["intercept"]

def decision(q, policy):
    s = gain(q, policy)
    take = eligible(q) & ((s>=policy["threshold"]) if not policy["fallback"] else True)
    # Fixed, explicitly heuristic uncertainty score, NOT a calibrated clinical risk.
    x = features(q)
    ambiguity = (np.maximum(0,1-np.abs(s-policy["threshold"])/.05)
                 if not policy["fallback"] and 0<=policy["threshold"]<=.15 else np.zeros(len(q)))
    uncertainty = np.maximum.reduce([1-x[:,0], 1-x[:,1], x[:,5], ambiguity])
    return take, s, uncertainty, uncertainty>=REVIEW_THRESHOLD

def fit_policy(q, use_presence=True):
    require(len(q)>0 and "role" in q and q.role.eq("validation").all(),
            "Policy fit may only consume source-validation rows")
    require(len(q[["generator","seed","fold"]].drop_duplicates())==1,
            "Never pool other folds/seeds for policy fitting")
    fit, select = group_partition(q)
    a, b = q.loc[fit], q.loc[select]
    fa = a.gt_area.gt(0)
    nums = dict(fit_groups=int(a.cluster.nunique()), select_groups=int(b.cluster.nunique()),
                fit_lesion_groups=int(a.loc[fa,"cluster"].nunique()),
                select_lesion_groups=int(b.loc[b.gt_area.gt(0),"cluster"].nunique()),
                select_normal_groups=int(b.loc[b.gt_area.eq(0),"cluster"].nunique()))
    out = dict(fallback=True, threshold=-1., use_presence=use_presence, grid=[], **nums)
    if min(nums["fit_lesion_groups"],nums["select_lesion_groups"])<12 or nums["select_normal_groups"]<3:
        return {**out,"reason":"too_few_validation_groups"}
    # Quality-difference regression, only annotated lesion groups. Ridge shrinks the
    # small per-fold fit; features are fixed a priori. No CV hyperparameter tuning.
    train = a.loc[fa]
    x = features(train)
    mu, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    x = (x-mu)/scale
    if not use_presence: x[:,5:]=0
    y = (train.ref_dice-train.raw_dice).to_numpy()
    w = 1/train.groupby("cluster").cluster.transform("size").to_numpy(float)
    ym = float(np.average(y,weights=w))
    xm = np.average(x,axis=0,weights=w)
    xc = x-xm
    coef = np.linalg.solve(xc.T@(w[:,None]*xc)+RIDGE*np.eye(x.shape[1]), xc.T@(w*(y-ym)))
    policy = {**out,"fallback":False,"mean":mu.tolist(),"scale":scale.tolist(),
              "coef":coef.tolist(),"intercept":float(ym-xm@coef),"reason":"fitted"}
    e = eligible(b); s = gain(b,policy)
    base_det = gmean(b,candidate(b,e,"detected_any"),True)
    base_fp = gmean(b,candidate(b,e,"fp_gt1pct"),False)
    for t in THRESHOLDS:
        take = e & (s>=t)
        d = gmean(b,candidate(b,take,"dice"),True)
        det = gmean(b,candidate(b,take,"detected_any"),True)
        fp = gmean(b,candidate(b,take,"fp_gt1pct"),False)
        ok = det>=base_det-DET_TOL-1e-12 and fp<=base_fp+FP_TOL+1e-12
        policy["grid"].append(dict(threshold=t,dice=d,detection=det,fp_gt1pct=fp,eligible=bool(ok)))
    # Include *exact* consistency as a fallback independent of regression range.
    policy["grid"].append(dict(threshold=None,dice=gmean(b,candidate(b,e,"dice"),True),
                               detection=base_det,fp_gt1pct=base_fp,eligible=True))
    best=min((v for v in policy["grid"] if v["eligible"]),
             key=lambda v:(-v["dice"],v["fp_gt1pct"],v["threshold"] is not None,
                           v["threshold"] if v["threshold"] is not None else -2))
    if best["threshold"] is None:
        policy.update(fallback=True,reason="consistency_selected_on_validation",threshold=-1.)
    else:
        policy["threshold"]=best["threshold"]
    return policy
