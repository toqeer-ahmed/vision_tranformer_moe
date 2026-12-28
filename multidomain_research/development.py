"""Recompute development candidates from the exact returned selective archive."""
import hashlib
import json
import zipfile
from pathlib import Path
import pandas as pd
from selective_research.policy import KEYS,METRICS,pair,require
from selective_research.run import digest,stream_digest,dump,csv_out
from .policy import DOMAINS,fit_bundle
from .analysis import choices,score,summaries,contrasts,calibration,paired_brier

SELECTIVE_SHA="dedee87456cdc370546413d86d7addaba5d6fb130160e470b970ea21e1026a09"
RELIABILITY_SHA="6855b1e9d12175df1f595298f868a670011a91f5177199df293fe7ff54d1d84d"
GENERATORS=("swin_vanilla","deeplabv3")
SEEDS=(42,123,2026)
RUNS=[(g,s,f) for g in GENERATORS for s in SEEDS for f in range(5)]
COUNTS={"busi":780,"busbra":1875,"breast":256,"bus_uclm":670}

def verify_archive(path,expected):
    require(path.is_file(),"Missing audited archive "+str(path))
    require(digest(path)==expected,"Wrong archive hash: "+str(path))
    z=zipfile.ZipFile(path)
    cs=json.loads(z.read("checksums.json"))
    require(set(z.namelist())==set(cs)|{"checksums.json"},"Unexpected ZIP members")
    for n,h in cs.items():
        with z.open(n) as f: require(stream_digest(f)==h,"Bad archive payload "+n)
    return z

def load_inputs(sel,rel):
    sm=json.loads(sel.read("manifest.json"));rm=json.loads(rel.read("manifest.json"))
    require(sm["status"]=="complete_exploratory" and rm["status"]=="complete","Wrong prior status")
    require(sm["plan"]["prior_zip_sha256"]==RELIABILITY_SHA,"Wrong parent archive")
    prior={(r["generator"],r["seed"],r["fold"]):r for r in json.loads(sel.read("locked_policies.json"))
           if r["foundation"]=="sam_vit_h" and r["method"]=="selective_ridge"}
    cal={(r["generator"],r["seed"],r["fold"]):r for r in json.loads(rel.read("calibration.json"))
         if r["direction"]=="forward" and r["generator"] in GENERATORS}
    meta={(r["generator"],r["seed"],r["fold"]):r for r in json.loads(rel.read("training_provenance.json"))
          if r["direction"]=="forward"}
    require(set(prior)==set(RUNS)==set(cal) and set(RUNS)<=set(meta),"Incomplete previous runs")
    return sm,rm,prior,cal,meta

def candidates(sel,exclude=None,rosters=None):
    """Only archived OOF BUSI and prior external candidates; all are development.
    Exclude previously flagged overlap cases plus any conservatively screened new
    cross-development overlaps supplied by the GPU experiment.
    """
    cols=KEYS+["dataset","foundation","method","gt_area","cluster","overlap_flagged_case",
          "confidence","presence_logit","mask_agreement_iou","refined_area_ratio","consistency_accept",*METRICS]
    parts=[]
    for ds in DOMAINS:
        keep=[]
        for x in pd.read_csv(sel.open("per_image_"+ds+".csv"),usecols=cols,chunksize=50000):
            keep.append(x[x.foundation.eq("sam_vit_h")&x.method.isin(["raw","ungated"])])
        x=pd.concat(keep,ignore_index=True)
        q=pair(x[x.method.eq("raw")],x[x.method.eq("ungated")])
        require(len(q)==COUNTS[ds]*len(GENERATORS)*len(SEEDS)*(1 if ds=="busi" else 5),"Candidate coverage differs")
        require(q.image.nunique()==COUNTS[ds],"Incomplete image roster")
        if rosters is not None:require(set(q.image)==rosters[ds],"Archived image aliases differ from public release or prior alias key: "+ds)
        require(q.groupby(["generator","seed","image"]).size().eq(1 if ds=="busi" else 5).all(),"Bad fold coverage")
        q["dataset"]=ds;q["role"]="development"
        q=q[q.overlap_flagged_case.eq(0)].copy()
        if exclude:
            groups=set(q.loc[q.image.isin(exclude.get(ds,set())),"cluster"])
            q=q[~q.cluster.isin(groups)].copy()
        parts.append(q)
    return pd.concat(parts,ignore_index=True)

def reports(q,models,prior,cal,tag):
    rs=[];zs=[]
    for g in GENERATORS:
        x=q[q.generator.eq(g)].reset_index(drop=True)
        cs,a,u,p=choices(x,models[g],prior,cal)
        d,r=score(x,cs,a,u,p);rs.append(d);zs.append(r)
    d=pd.concat(rs,ignore_index=True);risk=pd.concat(zs,ignore_index=True)
    su,se=summaries(d);co=contrasts(d);ca,rc,bi=calibration(risk)
    tables={"comparison":su,"per_seed":se,"paired_contrasts":co,"calibration":ca,
            "risk_coverage":rc,"reliability_bins":bi}
    for x in tables.values():x["evaluation"]=tag
    return tables,d,risk

def develop(q,prior,cal,out,run_lodo=True):
    models={g:fit_bundle(q[q.generator.eq(g)]) for g in GENERATORS}
    source={g:fit_bundle(q[(q.generator.eq(g))&q.dataset.eq("busi")]) for g in GENERATORS}
    # LODO is a descriptive meta-policy stress test of cohorts previously viewed;
    # BUSI checkpoints still trained on parts of BUSI. No claim of untouched sites.
    splits={}
    tables={}
    if run_lodo:
        for ds in DOMAINS:
            print("Development LODO:",ds,flush=True)
            train=q[q.dataset.ne(ds)];test=q[q.dataset.eq(ds)]
            model={g:fit_bundle(train[train.generator.eq(g)]) for g in GENERATORS}
            splits[ds]=model
            t,_,risk=reports(test,model,prior,cal,"lodo_development")
            for k,v in t.items():tables.setdefault(k,[]).append(v)
            if ds!="busi":
                t,_,risk_source=reports(test,source,prior,cal,"busi_only_meta_model")
                pair=paired_brier(risk,risk_source);pair["evaluation"]="lodo_vs_busi_only"
                tables.setdefault("paired_brier",[]).append(pair)
                for k,v in t.items():tables[k].append(v)
        for k,v in tables.items():csv_out(out/("development_"+k+".csv"),pd.concat(v,ignore_index=True))
    bundle={"all_development":models,"busi_only":source,"lodo":splits,
            "data_roles":"All 4 prior domains are development only",
            "candidate_records":len(q),"excluded_images":{ds:COUNTS[ds]-q[q.dataset.eq(ds)].image.nunique() for ds in DOMAINS}}
    dump(out/"locked_multidomain_policy.json",bundle)
    return bundle
