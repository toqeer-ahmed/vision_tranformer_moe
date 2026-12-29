"""Deterministic frozen-embedding logistic heads, independent of target outcomes."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from .data import require,expanded

# Prespecified primary: fused robust. No winner selection on holdout.
ARMS={"cnn_pool_all":("cnn","pooled"),"swin_pool_all":("swin","pooled"),
      "fused_pool_all":("fused","pooled"),"fused_mixed":("fused","mixed"),
      "fused_balanced":("fused","balanced"),"cnn_robust":("cnn","robust"),
      "swin_robust":("swin","robust"),"fused_robust":("fused","robust")}
PRIMARY="fused_robust"
RIDGE=.01
DRO_TAU=.15
MIN_GROUPS=5

def weights(v):
    # Equal total group mass, not frame/patient count; each input row is one scan.
    n=v.groupby(["dataset","cluster"]).image.transform("size").to_numpy(float)
    return 1/n
def groups(v):
    return v.groupby(["dataset","y"]).cluster.nunique().unstack(fill_value=0).reindex(columns=[0,1],fill_value=0)
def mixed_domains(v):
    s=groups(v)
    return sorted(s.index[(s[0]>=MIN_GROUPS)&(s[1]>=MIN_GROUPS)])
def cell_weights(v,balanced):
    if not balanced:
        w=weights(v);return w/w.sum()
    w=np.zeros(len(v))
    v=v.reset_index(drop=True)
    for _,g in v.groupby(["dataset","y"]):
        a=weights(g);w[g.index]=a/a.sum()
    return w/w.sum()
def fit_head(x,v,mode):
    require(v.role.eq("fit").all(),"Training on non-fit data")
    avail=mixed_domains(v)
    ix=np.ones(len(v),bool) if mode=="pooled" else v.dataset.isin(avail).to_numpy()
    v=v[ix].reset_index(drop=True);x=np.asarray(x[ix],dtype=np.float64)
    require(len(v)>0 and v.y.nunique()==2,"Insufficient fit classes; no silent target adaptation")
    y=v.y.to_numpy(float)
    w=cell_weights(v,mode in ("balanced","robust"))
    mu=np.average(x,axis=0,weights=w)
    # Featurewise standardization fit-only; scale floor avoids amplifying constants.
    sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),1e-3)
    a=np.clip((x-mu)/sd,-8,8)/np.sqrt(x.shape[1])
    cells=[]
    for _,c in v.groupby(["dataset","y"]):
        b=weights(c);cells.append((c.index.to_numpy(),b/b.sum()))
    def fun(t):
        z=a@t[:-1]+t[-1]
        loss=np.logaddexp(0,z)-y*z
        diff=expit(z)-y
        if mode=="robust":
            vals=np.array([q@loss[i] for i,q in cells])
            alpha=np.exp(vals/DRO_TAU-logsumexp(vals/DRO_TAU))
            ww=np.zeros(len(v))
            for e,(i,q) in zip(alpha,cells):ww[i]=e*q
            risk=DRO_TAU*(logsumexp(vals/DRO_TAU)-np.log(len(cells)))
        else:ww=w;risk=w@loss
        return float(risk+RIDGE/2*np.dot(t[:-1],t[:-1])),np.r_[a.T@(ww*diff)+RIDGE*t[:-1],ww@diff]
    result=minimize(fun,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",options={"maxiter":500,"ftol":1e-12,"gtol":1e-7})
    require(result.success and np.isfinite(result.x).all(),"Head fit failed "+str(result.message))
    return dict(mean=mu.tolist(),scale=sd.tolist(),coef=result.x[:-1].tolist(),intercept=float(result.x[-1]),mode=mode,fit_records=len(v),fit_domains=sorted(v.dataset.unique()),mixed_domains=avail,
                fit_group_counts={str(d):{str(c):int(n) for c,n in r.items()} for d,r in groups(v).iterrows()},iterations=int(result.nit),objective=float(result.fun))
def logits(x,h):
    a=np.clip((np.asarray(x,dtype=np.float64)-h["mean"])/h["scale"],-8,8)/np.sqrt(len(h["coef"]))
    return a@np.array(h["coef"])+h["intercept"]

def fit_calibration(z,v):
    require(v.role.eq("calibrate").all(),"Calibration on non-calibration data")
    # Equal-domain group-weighted calibration under the sampled cohort mix, not a
    # population prevalence estimate. Monotone positive Platt slope.
    y=v.y.to_numpy(float)
    require(v.y.nunique()==2,"Calibration requires both classes")
    w=np.zeros(len(v));v=v.reset_index(drop=True)
    for _,g in v.groupby("dataset"):
        q=weights(g);w[g.index]=q/q.sum()
    w/=w.sum()
    def f(p):
        z1=p[0]*z+p[1];d=expit(z1)-y
        return float(w@(np.logaddexp(0,z1)-y*z1)+.001*((p[0]-1)**2+p[1]**2)),np.array([w@(d*z)+.002*(p[0]-1),w@d+.002*p[1]])
    r=minimize(f,np.array([1.,0.]),jac=True,method="L-BFGS-B",bounds=[(.01,20.),(-20.,20.)])
    require(r.success and np.isfinite(r.x).all(),"Platt fit failed")
    return dict(slope=float(r.x[0]),intercept=float(r.x[1]),records=len(v),domains=int(v.dataset.nunique()))
def probability(z,c):return expit(c["slope"]*z+c["intercept"])
def predict(arrays,bundle,indices):
    result={}
    for name,h in bundle.items():
        a=expanded(arrays,h["encoder"])[indices]
        z=logits(a,h["head"])
        result[name]=(expit(z),probability(z,h["calibration"]))
    return result
