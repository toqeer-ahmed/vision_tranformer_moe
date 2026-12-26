"""Paired image/patient summaries; no claims of generalization from repeated folds."""
import numpy as np
import pandas as pd

KEY = ["dataset","generator","seed","fold","image"]
METRICS = ["dice","iou","recall","precision","detected_any","detected_iou50","empty_pred","fp_any","fp_gt1pct"]


def validate_and_combine(paths, expected):
    frames = [pd.read_csv(p, dtype={"image":str,"case":str}) for p in paths]
    if not frames:
        raise ValueError("Missing result CSVs")
    a = pd.concat(frames,ignore_index=True)
    if a.duplicated(KEY+["foundation","method"]).any():
        raise ValueError("Duplicate model predictions")
    base = a[(a.foundation=="none") & (a.method=="raw")].set_index(KEY).sort_index()
    if len(base)!=expected:
        raise ValueError("Incomplete baseline rows")
    for _,part in a.groupby(["foundation","method"]):
        q=part.set_index(KEY).sort_index()
        if not q.index.equals(base.index):
            raise ValueError("Incomplete or unmatched arm")
        for field in ["gt_area","case","overlap_flagged_case"]:
            if not q[field].equals(base[field]):
                raise ValueError("Ground truth or pairing changed")
    if not np.allclose(a.tp+a.fn,a.gt_area) or not np.allclose(a.tp+a.fp,a.pred_area):
        raise ValueError("Confusion counts disagree")
    denom=2*a.tp+a.fp+a.fn
    dice=np.where(denom>0,2*a.tp/denom,1.)
    if not np.allclose(dice,a.dice,atol=1e-12):
        raise ValueError("Dice mismatch")
    return a


def ci(delta):
    v=np.asarray(delta,dtype=float)
    if len(v)<10:
        return np.nan,np.nan
    rng=np.random.default_rng(2026)
    boot=np.concatenate([rng.choice(v,(100,len(v)),replace=True).mean(1) for _ in range(50)])
    return np.quantile(boot,[.025,.975])*100


def summarize(a, sensitivity=False, intervals=True):
    if sensitivity:
        a=a[a.overlap_flagged_case==0]
    order=["dataset","generator","foundation","method"]
    # Average repeated *scores* within image; NOT an ensemble mask.
    grouped=a.groupby(order+["image","case","gt_area"],as_index=False)[METRICS].mean()
    rows=[]
    for keys,part in grouped.groupby(order):
        ds,gen,foundation,method=keys
        ref=grouped[(grouped.dataset==ds)&(grouped.generator==gen)&
                    (grouped.foundation=="none")&(grouped.method=="raw")].set_index("image")
        r=part.set_index("image")
        if set(ref.index)!=set(r.index):
            raise ValueError("Summary pairing failed")
        ref=ref.loc[r.index]
        les=r.gt_area>0
        out=dict(zip(order,keys))
        out.update(images=len(r),lesion_n=int(les.sum()),normal_n=int((~les).sum()))
        for k in METRICS:
            sub=~les if k.startswith("fp_") else les
            values=r.loc[sub,k]
            delta=values-ref.loc[sub,k]
            out[k+"_pct"]=100*values.mean()
            out[k+"_change_pp"]=100*delta.mean()
            if k in ("dice","fp_any","fp_gt1pct","detected_any"):
                case_val=values.groupby(r.loc[sub,"case"]).mean()
                case_delta=delta.groupby(r.loc[sub,"case"]).mean()
                if ds=="busi":
                    out[k+"_case_n"]=np.nan
                    out[k+"_case_pct"]=np.nan
                    lo=hi=cv=np.nan
                else:
                    out[k+"_case_n"]=len(case_val)
                    out[k+"_case_pct"]=100*case_val.mean()
                    cv=100*case_delta.mean()
                    lo,hi=ci(case_delta) if intervals and (foundation!="none" or method!="raw") else (np.nan,np.nan)
                out[k+"_case_change_pp"]=cv
                out[k+"_lo_pp"],out[k+"_hi_pp"]=lo,hi
        rows.append(out)
    return pd.DataFrame(rows)


def report_table(df):
    cols=["dataset","generator","foundation","method","dice_pct","dice_change_pp",
          "detected_any_pct","fp_any_pct","fp_gt1pct_pct"]
    lines=["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|"]
    for _,r in df.iterrows():
        v=[r[k] if isinstance(r[k],str) else ("—" if pd.isna(r[k]) else f"{r[k]:.2f}") for k in cols]
        lines.append("| "+" | ".join(v)+" |")
    return "\n".join(lines)


def write_analysis(out,a,smoke):
    summary=summarize(a,intervals=not smoke)
    summary.to_csv(out/"comparison.csv",index=False)
    summarize(a,sensitivity=True,intervals=not smoke).to_csv(out/"overlap_sensitivity.csv",index=False)
    per_seed=[]
    for seed, part in a.groupby("seed"):
        per_seed.append(summarize(part,intervals=False).assign(seed=seed))
    pd.concat(per_seed,ignore_index=True).to_csv(out/"per_seed.csv",index=False)
    l=a[a.gt_area>0];n=a[a.gt_area==0]
    fields=["dataset","generator","foundation","method","seed","fold"]
    pd.concat([l.groupby(fields)[["dice","iou","recall","detected_any","empty_pred"]].mean(),
               n.groupby(fields)[["fp_any","fp_gt1pct"]].mean()],axis=1).reset_index().to_csv(out/"per_fold.csv",index=False)
    return summary
