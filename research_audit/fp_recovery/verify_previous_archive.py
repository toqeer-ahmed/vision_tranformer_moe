import zipfile,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import argparse
parser=argparse.ArgumentParser(description='Verify prior returned archive metrics and parent hashes')
parser.add_argument('--archive-directory',type=Path,required=True)
args=parser.parse_args()
z=zipfile.ZipFile(args.archive_directory/'RETURN_failure_aware_full.zip')
h=lambda x:hashlib.sha256(x).hexdigest()
manifest=json.loads(z.read('manifest.json'))
checks=json.loads(z.read('checksums.json'))
assert z.testzip() is None
assert set(z.namelist())==set(checks)|{'checksums.json'}
assert all(h(z.read(k))==v for k,v in checks.items())
assert checks['locked_two_stage_policy.json']==manifest['policy_seal']['policy_sha256']
assert checks['localizer_training.json']==manifest['policy_seal']['head_seal_sha256']
for k in ['multidomain','reliability','selective']:
 assert h((args.archive_directory/f'RETURN_{k if k!="selective" else "selective_refinement"}_full.zip').read_bytes())==manifest['plan']['archives'][k]
r=lambda n:pd.read_csv(z.open(n+'.csv'))
d=r('independent_per_image'); q=r('independent_risk_per_image')
keys=['dataset','generator','seed','fold','image']
assert len(d)==166140 and len(q)==27690
assert not d.duplicated(keys+['method']).any() and not q.duplicated(keys).any()
assert d.groupby(['generator','seed','fold','method']).image.nunique().eq(923).all()
assert len(d.groupby(['generator','seed','fold','method']))==180
assert len(q.groupby(['generator','seed','fold']))==30
assert q.groupby(['generator','seed','fold']).image.nunique().eq(923).all()
assert d.groupby('image').cluster.nunique().eq(1).all() and d.cluster.nunique()==920
assert (d.overlap_flagged_case==0).all() and (d.gt_area>0).all()
assert d[['tp','fp','fn','tn']].ge(0).all().all()
assert (d.tp+d.fn==d.gt_area).all() and (d.tp+d.fp==d.pred_area).all()
assert d.groupby('image').gt_area.nunique().eq(1).all()
d['n']=d.tp+d.fp+d.fn+d.tn
assert d.groupby('image').n.nunique().eq(1).all()
metrics={'dice':2*d.tp/(2*d.tp+d.fp+d.fn),'iou':d.tp/(d.tp+d.fp+d.fn),'recall':d.tp/d.gt_area,'precision':d.tp/d.pred_area,'detected_any':(d.tp>0).astype(float),'detected_iou50':(d.tp/(d.tp+d.fp+d.fn)>=.5).astype(float),'empty_pred':(d.pred_area==0).astype(float),'pred_frac':d.pred_area/d.n}
maxerr={}
for k,v in metrics.items():
 np.testing.assert_allclose(d[k],v,atol=1e-12,rtol=0,equal_nan=True)
 maxerr[k]=float(np.nanmax(abs(d[k]-v)))
 d[k]=v
assert d.fp_any.isna().all() and d.fp_gt1pct.isna().all()
raw=d[d.method.eq('raw')].set_index(keys).sort_index()
base=d[d.method.eq('consistency')].set_index(keys).sort_index()
two=d[d.method.eq('two_stage')].set_index(keys).sort_index()
assert (raw.pred_area.eq(0)==raw.initial_empty).all()
for m,x in d.groupby('method'):
 y=x.set_index(keys).sort_index()
 assert (y.initial_empty==raw.initial_empty).all()
 if m not in ['raw','consistency']:
  assert (y.loc[~raw.initial_empty,['tp','fp','fn','tn']]==base.loc[~raw.initial_empty,['tp','fp','fn','tn']]).all().all()
 assert (y.recovered==y.action.isin([1,2])).all()
assert (two[['tp','fp','fn','tn']]==base[['tp','fp','fn','tn']]).all().all() and two.action.eq(0).all()
qq=q.set_index(keys).sort_index()
assert (qq.initial_empty==two.initial_empty).all() and (qq.failure==two.dice.lt(.5)).all()
assert qq[['confidence_calibrated','pooled','split','uncalibrated_confidence']].ge(0).all().all() and qq[['confidence_calibrated','pooled','split','uncalibrated_confidence']].le(1).all().all()
def check(name, rows, key):
 a=pd.DataFrame(rows).sort_values(key).reset_index(drop=True)
 b=r(name).sort_values(key).reset_index(drop=True)
 assert len(a)==len(b)
 mx=0
 for c in a:
  if pd.api.types.is_numeric_dtype(a[c]):
   np.testing.assert_allclose(a[c],b[c],rtol=0,atol=1e-10,equal_nan=True)
   v=abs(a[c].astype(float)-b[c].astype(float)).dropna()
   if len(v):mx=max(mx,v.max())
  else:assert a[c].equals(b[c]), (name,c)
 print(name,len(a),'max_error',mx)
def summarize(x,cols):
 out=[]
 for k,s in x.groupby(cols):
  rec=dict(zip(cols,k));rec.update(images=s.image.nunique(),records=len(s),lesion_images=s.image.nunique(),normal_images=0)
  for m in list(metrics)[:-1]+['fp_any','fp_gt1pct']:
   v=s.dropna(subset=[m])
   rec.update({m+'_pct':100*v[m].mean(),m+'_cluster_pct':100*v.groupby(['cluster','image'])[m].mean().groupby('cluster').mean().mean(),m+'_clusters':v.cluster.nunique()})
  out.append(rec)
 return out
basecols=['dataset','generator','method']
check('independent_comparison',summarize(d,basecols),basecols)
check('independent_per_seed',summarize(d,basecols+['seed']),basecols+['seed'])
check('independent_initial_empty_comparison',summarize(d[d.initial_empty],basecols),basecols)
def grouped(s,v):
 return s.assign(v=v).groupby(['cluster','image']).v.mean().groupby('cluster').mean()
prs=[]
for (ds,g),s in d.groupby(['dataset','generator']):
 a=s[s.method.eq('two_stage')].set_index(keys).sort_index()
 for m in ['raw','consistency','alternate_gated','localizer_unconditional']:
  b=s[s.method.eq(m)].set_index(keys).sort_index()
  for k in ['dice','detected_any']:
   v=grouped(a,a[k]-b[k])
   prs.append(dict(dataset=ds,generator=g,contrast='two_stage_minus_'+m,endpoint=k,groups=len(v),delta_pp=100*v.mean(),ci95_low_pp=np.nan,ci95_high_pp=np.nan,conditional_patient_ci=False))
check('independent_paired_contrasts',prs,['dataset','generator','contrast','endpoint'])
risk=[];cov=[];pair=[]
for (ds,g),s in q.groupby(['dataset','generator']):
 for pop,x in [('all',s),('lesion',s),('initial_empty',s[s.initial_empty]),('initial_nonempty',s[~s.initial_empty])]:
  counts=x.groupby(['cluster','image']).image.transform('size')
  imgs=x.groupby('cluster').image.transform('nunique')
  w=1/(counts*imgs*x.cluster.nunique());w=w/w.sum();y=x.failure
  for k in ['confidence_calibrated','pooled','split','uncalibrated_confidence']:
   p=x[k].clip(1e-7,1-1e-7)
   brier=np.dot(w,(p-y)**2);ll=-np.dot(w,y*np.log(p)+(1-y)*np.log1p(-p))
   ece=sum(abs(np.dot(w[b],p[b]-y[b])) for j in range(10) for b in [(p>=j/10)&(p<(j+1)/10)])
   auroc=roc_auc_score(y,p,sample_weight=w) if y.nunique()>1 else np.nan
   auprc=average_precision_score(y,p,sample_weight=w) if y.nunique()>1 else np.nan
   risk.append(dict(dataset=ds,generator=g,population=pop,score=k,images=x.image.nunique(),groups=x.cluster.nunique(),failure=np.dot(w,y),brier=brier,logloss=ll,ece=ece,auroc=auroc,auprc=auprc))
   for t in [.2,.4,.5,.6,.8,1.01]:
    b=p<t;mass=w[b].sum();bad=np.dot(w,y)
    cov.append(dict(dataset=ds,generator=g,population=pop,score=k,threshold=t,coverage=mass,failure_retained=np.dot(w[b],y[b])/mass if mass else np.nan,failure_flagged=np.dot(w[~b],y[~b])/bad if bad else np.nan))
  if pop!='lesion':
   for b in ['confidence_calibrated','pooled']:
    v=grouped(x,(x.split-y)**2-(x[b]-y)**2)
    pair.append(dict(dataset=ds,generator=g,population=pop,contrast='split_minus_'+b,groups=len(v),brier_delta=v.mean(),ci95_low=np.nan,ci95_high=np.nan,conditional_patient_ci=False))
check('independent_risk',risk,['dataset','generator','population','score'])
check('independent_risk_coverage',cov,['dataset','generator','population','score','threshold'])
check('independent_paired_brier',pair,['dataset','generator','population','contrast'])
print('All row checks passed. Max per-record error:',max(maxerr.values()))
print('Cluster sizes:',d[['image','cluster']].drop_duplicates().groupby('cluster').size().value_counts().to_dict())
print('Actions:',d.groupby(['generator','method','action']).size().to_string())
