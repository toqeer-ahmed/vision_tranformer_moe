"""Independent paired scoring; conditional cluster intervals and separate seed summaries."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from confidence_research.analysis import ci
from .policy import methods, P_THRESHOLDS

KEY=["generator","seed","fold","image"]
METRICS=["dice","iou","precision","recall","detected_any","detected_iou50","empty_pred","fp_any","fp_gt1pct","hd95"]
PRIMARY=["dice","detected_any","fp_any","fp_gt1pct"]


def verify(a, direction, dataset, gens, seeds, foundations, expected, smoke):
    if a.duplicated(KEY+["foundation","method"]).any():
        raise ValueError("Duplicate metric keys")
    ref=a[(a.foundation=="none")&(a.method=="raw")].set_index(KEY).sort_index()
    if set(zip(a.foundation,a.method))!=methods(direction,foundations):
        raise ValueError("Missing ablation")
    if set(ref.index.get_level_values("generator"))!=set(gens) or set(ref.index.get_level_values("seed"))!=set(seeds):
        raise ValueError("Missing generator or seed")
    for _,p in a.groupby(["foundation","method"]):
        q=p.set_index(KEY).sort_index()
        if not q.index.equals(ref.index):
            raise ValueError("Unpaired arm")
        for col in ("case","cluster","gt_area","overlap_flagged_case"):
            if not q[col].equals(ref[col]):
                raise ValueError("Ground truth or patient pairing changed")
    across = None
    for (g,s),q in ref.reset_index().groupby(["generator","seed"]):
        same = q.set_index(["fold","image"])[["gt_area","case","cluster"]].sort_index()
        if across is None:
            across = same
        elif not across.equals(same):
            raise ValueError("Model/seed evaluation sets differ")
        n=1 if smoke else 5
        if set(q.fold)!=set(range(n)):
            raise ValueError("Fold coverage")
        if not smoke:
            source="busi" if direction=="forward" else "busbra"
            repeat=1 if dataset==source else 5
            img=q.drop_duplicates("image")
            if len(img)!=expected[0] or (img.gt_area>0).sum()!=expected[1]:
                raise ValueError("Cohort coverage or lesion count changed")
            if not q.groupby("image").size().eq(repeat).all():
                raise ValueError("Repeated-image count invalid")
    if not np.array_equal(a.tp+a.fn,a.gt_area) or not np.array_equal(a.tp+a.fp,a.pred_area):
        raise ValueError("Invalid confusion counts")
    denom=2*a.tp+a.fp+a.fn
    with np.errstate(divide="ignore",invalid="ignore"):
        calc=np.where(denom>0,2*a.tp/denom,1.)
    if not np.allclose(calc,a.dice,atol=1e-12):
        raise ValueError("Dice inconsistent with confusion counts")
    return ref.reset_index()


def metric_scope(p,key):
    return p[p.gt_area==0] if key.startswith("fp_") else p[p.gt_area>0]


def bootstrap_diff(q,r,key,intervals):
    aa=metric_scope(q,key).set_index("image")
    bb=metric_scope(r,key).set_index("image")
    if not aa.index.is_unique or not bb.index.is_unique or set(aa.index)!=set(bb.index):
        raise ValueError("Summary pairing failure")
    d=(aa[key]-bb.loc[aa.index,key]).groupby(aa.cluster).mean().dropna()
    lo,hi=ci(d) if intervals else (np.nan,np.nan)
    return dict(endpoint=key,n_clusters=len(d),delta_pp=100*d.mean(),lo_pp=lo,hi_pp=hi)


def summarize(a, intervals, sensitivity=False):
    if sensitivity:
        a=a[a.overlap_flagged_case==0]
    cols=["generator","foundation","method"]
    img=a.groupby(cols+["image","cluster","gt_area"],as_index=False)[METRICS].mean()
    scores=[]; contrasts=[]
    for gen,g in img.groupby("generator"):
        raw=g[(g.foundation=="none")&(g.method=="raw")]
        for (foundation,method),q in g.groupby(["foundation","method"]):
            info=dict(generator=gen,foundation=foundation,method=method,images=len(q),
                      lesion_n=int((q.gt_area>0).sum()),normal_n=int((q.gt_area==0).sum()))
            for k in METRICS:
                x=metric_scope(q,k)
                factor=1 if k=="hd95" else 100
                info[k+("_px" if k=="hd95" else "_pct")]=factor*x[k].mean()
                info[k+"_defined_images"]=int(x[k].notna().sum())
                info[k+"_cluster_mean"]=factor*x.groupby("cluster")[k].mean().mean()
                info[k+"_cluster_n"]=int(x.groupby("cluster")[k].mean().notna().sum())
            scores.append(info)
            # All methods vs raw, primary mechanism comparisons vs own ungated or old gate.
            comps=[("none","raw")]
            if method=="presence_gate":
                comps.append(("none","heuristic_gate"))
            if method=="presence_consistency":
                comps.extend([(foundation,"ungated"),(foundation,"consistency_only"),(foundation,"heuristic_consistency")])
            for f,m in comps:
                if (foundation,method)==(f,m):
                    continue
                r=g[(g.foundation==f)&(g.method==m)]
                if r.empty:
                    continue
                for k in PRIMARY:
                    contrasts.append(dict(generator=gen,foundation=foundation,method=method,
                                          reference_foundation=f,reference_method=m,
                                          **bootstrap_diff(q,r,k,intervals)))
    return pd.DataFrame(scores),pd.DataFrame(contrasts)


def classification(raw):
    # Presence head shared across generators, never multiply its sample count.
    z=raw.dropna(subset=["presence_prob"]).copy()
    if z.empty:
        return [],[]
    cols=["seed","fold","image"]
    if z.groupby(cols).presence_prob.nunique().max()!=1:
        raise ValueError("Shared presence predictions disagree")
    z=z.drop_duplicates(cols)
    rows=[]
    for seed,g in list(z.groupby("seed"))+[("all",z)]:
        # Average repeated probabilities within image before aggregate reporting.
        q=g.groupby(["image","gt_area"],as_index=False).presence_prob.mean()
        y=(q.gt_area>0).to_numpy(int)
        p=q.presence_prob.to_numpy()
        brier=float(np.mean((p-y)**2))
        nll=float(-np.mean(y*np.log(np.clip(p,1e-9,1))+(1-y)*np.log(np.clip(1-p,1e-9,1))))
        bins=np.minimum(np.floor(p*10).astype(int),9)
        ece=sum((bins==k).mean()*abs(p[bins==k].mean()-y[bins==k].mean()) for k in range(10) if (bins==k).any())
        rows.append(dict(seed=seed,images=len(q),lesion_n=int(y.sum()),brier=brier,nll=nll,ece_10=ece,
                         roc_auc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,
                         average_precision=average_precision_score(y,p) if len(np.unique(y))==2 else np.nan))
    # Descriptive target operating curves; prohibited for target threshold selection.
    curves=[]
    for gen,q in raw.groupby("generator"):
        for t in P_THRESHOLDS:
            keep=q.presence_prob>=t
            r=q.assign(mask_dice=q.dice*keep,mask_det=q.detected_any*keep,mask_fp=q.fp_any*keep,
                       retained=keep.astype(float)).groupby(["image","gt_area"],as_index=False)[["mask_dice","mask_det","mask_fp","retained"]].mean()
            les=r.gt_area>0
            curves.append(dict(generator=gen,threshold=t,lesion_dice_pct=100*r.loc[les,"mask_dice"].mean(),
                               detection_pct=100*r.loc[les,"mask_det"].mean(),normal_fp_pct=100*r.loc[~les,"mask_fp"].mean(),
                               review_flag_pct=100*(1-r.retained.mean())))
    return rows,curves


def analyze(export,base_paths,worker_paths,directions,gens,seeds,foundations,expected,smoke):
    metrics=[];sens=[];effects=[];seed_rows=[];fold_rows=[];class_rows=[];curves=[];counts={}
    for direction in directions:
        datasets=sorted({ds for d,ds,p in base_paths if d==direction})
        for dataset in datasets:
            chunks=[pd.read_csv(p,dtype={"image":str,"case":str,"cluster":str}) for d,ds,p in base_paths if (d,ds)==(direction,dataset)]
            for ds,p in worker_paths:
                if ds==dataset:
                    # Read only this direction (forward and reverse can share one image).
                    for part in pd.read_csv(p,chunksize=100000,dtype={"image":str,"case":str,"cluster":str}):
                        q=part[part.direction==direction]
                        if len(q):
                            chunks.append(q)
            a=pd.concat(chunks,ignore_index=True)
            del chunks
            base=verify(a,direction,dataset,gens,seeds,foundations,expected[dataset],smoke)
            counts[direction+"/"+dataset]=len(a)
            ids=dict(direction=direction,dataset=dataset,
                     cluster_unit="BUSI screened duplicate group, not patient" if dataset=="busi" else "patient or linked patient group")
            a.to_csv(export/("per_image_"+direction+"_"+dataset+".csv"),index=False)
            s,c=summarize(a,not smoke)
            metrics.append(s.assign(**ids));effects.append(c.assign(**ids))
            ss,_=summarize(a,False,True)
            sens.append(ss.assign(**ids))
            for seed,p in a.groupby("seed"):
                s,_=summarize(p,False)
                seed_rows.append(s.assign(seed=seed,**ids))
            fcols=["generator","foundation","method","seed","fold"]
            f=pd.concat([a[a.gt_area>0].groupby(fcols)[["dice","iou","recall","detected_any","detected_iou50","empty_pred","hd95"]].mean(),
                         a[a.gt_area==0].groupby(fcols)[["fp_any","fp_gt1pct"]].mean()],axis=1).reset_index()
            fold_rows.append(f.assign(**ids))
            if direction=="forward":
                x,y=classification(base)
                class_rows.extend(dict(**r,**ids) for r in x)
                curves.extend(dict(**r,**ids) for r in y)
            del a,base
    summary=pd.concat(metrics,ignore_index=True)
    summary.to_csv(export/"comparison.csv",index=False)
    pd.concat(effects,ignore_index=True).to_csv(export/"paired_contrasts.csv",index=False)
    pd.concat(sens,ignore_index=True).to_csv(export/"overlap_sensitivity.csv",index=False)
    pd.concat(seed_rows,ignore_index=True).to_csv(export/"per_seed.csv",index=False)
    pd.concat(fold_rows,ignore_index=True).to_csv(export/"per_fold.csv",index=False)
    pd.DataFrame(class_rows).to_csv(export/"presence_calibration_metrics.csv",index=False)
    pd.DataFrame(curves).to_csv(export/"descriptive_operating_curves_DO_NOT_TUNE.csv",index=False)
    show=summary[summary.method.isin(["raw","ungated","presence_consistency"])][["direction","dataset","generator","foundation","method","dice_pct","detected_any_pct","fp_any_pct"]]
    header="| "+" | ".join(show.columns)+" |\n|"+"|".join(["---"]*len(show.columns))+"|"
    lines=[]
    for row in show.itertuples(index=False,name=None):
        lines.append("| "+" | ".join(str(v) if isinstance(v,str) else ("—" if pd.isna(v) else f"{v:.2f}") for v in row)+" |")
    (export/"RESULTS.md").write_text("# "+("SMOKE ONLY" if smoke else "Exploratory reliability study")+"\n\n"
        "All inspected cohorts remain exploratory. No ensemble masks. Fold/seed scores averaged within image; paired cluster intervals conditional on trained models, not multiple-comparison adjusted. "
        "BUSI uses screened groups, not verified patients. No reverse presence gate (lesion-only source). HD95 is native pixels and undefined for empty masks. Target operating curves are descriptive only.\n\n"+header+"\n"+"\n".join(lines)+"\n")
    return {"rows_by_direction_dataset":counts,"total_rows":sum(counts.values())}
