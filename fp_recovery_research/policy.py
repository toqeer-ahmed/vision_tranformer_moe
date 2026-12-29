"""Development-only threshold selection; candidate actions require no outcomes."""
import hashlib
import numpy as np
import pandas as pd

KEYS=["dataset","generator","seed","fold","image"]
LKEYS=["dataset","seed","fold","image"]
GENERATORS=("swin_vanilla","deeplabv3")
METRICS=("dice","iou","recall","precision","detected_any","detected_iou50","fp_any","fp_gt1pct",
         "empty_pred","tp","fp","fn","tn","pred_area","pred_frac")
GRID=(0.,.10,.20,.30,.40,.50,.60,.70,.80,.90,.95,1.01)
AGREEMENT=.25
FP_MARGIN=.03
DICE_TOL=.01
DET_TOL=.01
GATES=("old_gated","alternate_gated","dense_presence","dense_joint")
METHODS=("raw","consistency","old_unconditional","old_frozen","old_gated","alternate_unconditional",
         "alternate_gated","heat_unconditional","dense_unconditional","dense_presence","dense_joint")
SOURCE={"old_unconditional":"old","old_frozen":"old","old_gated":"old","alternate_unconditional":"alternate",
        "alternate_gated":"alternate","heat_unconditional":"heat","dense_unconditional":"dense",
        "dense_presence":"dense","dense_joint":"dense"}

def require(ok,msg):
    if not ok:raise ValueError(msg)

def enrich(base,proposals,scored=False):
    q=base.copy()
    require(not q.duplicated(KEYS).any() and not proposals.duplicated(LKEYS).any(),"Duplicate candidate key")
    q["initial_empty"]=q.raw_pred_area.eq(0)
    take=q.consistency_accept.eq(1)&q.raw_pred_area.gt(0)&q.ref_pred_area.gt(0)
    fields=METRICS if scored else ("pred_area","pred_frac")
    for k in fields:q["base_"+k]=np.where(take,q["ref_"+k],q["raw_"+k])
    require(q.loc[q.initial_empty,"base_pred_area"].eq(0).all(),"Consistency revived empty prediction")
    alt=q[KEYS+["confidence"]+["base_"+k for k in fields]].copy()
    alt["generator"]=alt.generator.map(dict(zip(GENERATORS,GENERATORS[::-1])))
    alt=alt.rename(columns={c:"alternate_"+c.removeprefix("base_") for c in alt.columns if c not in KEYS})
    n=len(q)
    q=q.merge(alt,on=KEYS,validate="one_to_one",indicator=True)
    require(len(q)==n and q._merge.eq("both").all(),"Alternate pairing failed")
    q=q.drop(columns="_merge").merge(proposals,on=LKEYS,validate="many_to_one",indicator=True)
    require(len(q)==n and q._merge.eq("both").all(),"Proposal pairing failed")
    q=q.drop(columns="_merge")
    if scored:
        for src in ("old","dense","heat","alternate","base","raw"):
            require((q[src+"_tp"]+q[src+"_fn"]==q.gt_area).all() and
                    (q[src+"_tp"]+q[src+"_fp"]==q[src+"_pred_area"]).all(),"Outcome area mismatch "+src)
    return q.reset_index(drop=True)

def eligibility(q,method):
    src=SOURCE[method]
    ok=q.initial_empty.to_numpy(bool)&q[src+"_pred_area"].gt(0).to_numpy()
    if method=="dense_joint":ok &= q.heat_agreement.ge(AGREEMENT).to_numpy()
    return ok

def confidence(q,method):
    if method in ("old_gated","old_frozen"):v=q.old_presence
    elif method=="alternate_gated":v=q.alternate_confidence
    elif method=="dense_presence":v=q.new_presence
    elif method=="dense_joint":v=np.minimum(q.new_presence,q.spatial_score)
    else:raise KeyError(method)
    a=np.asarray(v,float)
    require(np.isfinite(a).all() and ((a>=0)&(a<=1)).all(),"Invalid gate feature")
    return a

def action(q,method,policy):
    if method in ("raw","consistency"):return np.zeros(len(q),bool)
    ok=eligibility(q,method)
    if method in GATES or method=="old_frozen":
        ok &= confidence(q,method)>=policy[method]
    return ok

def values(q,method,act,metric):
    if method=="raw":return q["raw_"+metric].to_numpy()
    if method=="consistency":return q["base_"+metric].to_numpy()
    return np.where(act,q[SOURCE[method]+"_"+metric],q["base_"+metric])

def weights(q):
    if not len(q):return np.array([],float)
    n=q.groupby(["cluster","image"]).image.transform("size").to_numpy(float)
    k=q.groupby("cluster").image.transform("nunique").to_numpy(float)
    w=1/(n*k);return w/w.sum()

def prepare(q):
    blocks=[]
    for ds,x in q.groupby("dataset"):
        i=x.index.to_numpy()
        les=x.gt_area.gt(0).to_numpy();norm=~les
        for m,ok in (("dice",les),("detected_any",les),("fp_gt1pct",norm)):
            if not ok.any():continue
            y=x.iloc[np.flatnonzero(ok)]
            blocks.append((ds,m,i[ok],weights(y),int(y.cluster.nunique())))
    return blocks

def endpoints(q,method,act,blocks):
    result={}
    for ds,k,indices,w,n in blocks:
        v=values(q,method,act,k)[indices]
        require(np.isfinite(v).all(),"Undefined primary outcome")
        result.setdefault(ds,{})[k]=float(w@v)
        result[ds][k+"_groups"]=n
    return result

def fit(q,old_frozen):
    require(len(q)>0 and q.role.eq("development").all() and q.generator.nunique()==1,"Fit only on a development partition for one generator")
    require(q.overlap_flagged_case.eq(0).all(),"Overlap-excluded rows required")
    q=q.reset_index(drop=True)
    blocks=prepare(q)
    base=endpoints(q,"consistency",None,blocks)
    enough=sum(x.get("fp_gt1pct_groups",0)>=5 for x in base.values())>=2
    result={"old_frozen":float(old_frozen),"normal_support":bool(enough),"grid":{}}
    for method in GATES:
        scores=[]
        for t in GRID:
            act=action(q,method,{method:t})
            cur=endpoints(q,method,act,blocks)
            ok=t==1.01 or (enough and all(
                cur[ds].get("dice",0)>=x.get("dice",0)-DICE_TOL-1e-12 and
                cur[ds].get("detected_any",0)>=x.get("detected_any",0)-DET_TOL-1e-12 and
                cur[ds].get("fp_gt1pct",0)<=x.get("fp_gt1pct",0)+FP_MARGIN+1e-12 for ds,x in base.items()))
            d=[c["detected_any"]-base[ds]["detected_any"] for ds,c in cur.items() if "detected_any" in c]
            a=[c["dice"]-base[ds]["dice"] for ds,c in cur.items() if "dice" in c]
            scores.append(dict(threshold=t,eligible=bool(ok),mean_detection_gain=float(np.mean(d)),
                               mean_dice_gain=float(np.mean(a)),recover_records=int(act.sum()),domains=cur))
        # Predeclared objective: maximize detection first, then Dice; strictest threshold breaks ties.
        result[method]=max((r for r in scores if r["eligible"]),key=lambda r:(r["mean_detection_gain"],r["mean_dice_gain"],r["threshold"]))["threshold"]
        result["grid"][method]=scores
    return result

def partition(q):
    """75/25 fixed group-stratified development holdout, no tuning against it."""
    lab=q.assign(lesion=q.gt_area.gt(0)).groupby(["dataset","cluster"]).lesion.agg(["min","max"])
    dest={}
    for (ds,lo,hi),x in lab.reset_index().groupby(["dataset","min","max"]):
        ids=sorted(x.cluster,key=lambda c:hashlib.sha256(("fp-recovery-v1|"+ds+"|"+str(c)).encode()).digest())
        for i,c in enumerate(ids):dest[ds,c]="holdout" if i%4==3 else "select"
    return pd.Series([dest[a,b] for a,b in zip(q.dataset,q.cluster)],index=q.index)

def lock(q,policies):
    # Only model outputs are used. No gt_area, quality metric or role required.
    out=[]
    for g,x in q.groupby("generator"):
        a=x[KEYS].copy()
        for method in METHODS:a[method]=action(x,method,policies[g])
        out.append(a)
    return pd.concat(out,ignore_index=True).sort_values(KEYS).reset_index(drop=True)

def score(q,policies):
    rows=[]
    for g,x in q.groupby("generator"):
        for method in METHODS:
            act=action(x,method,policies[g])
            y=x[KEYS+["cluster","gt_area","initial_empty"]].copy()
            y["method"]=method;y["recovered"]=act
            for k in METRICS:y[k]=values(x,method,act,k)
            rows.append(y)
    return pd.concat(rows,ignore_index=True)
