import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from multidomain_research.policy import (partition,weights,fit_bundle,actions,eligible,risk_event,
                                         domain_scores,admissible)
from multidomain_research.datasets import reconstruct,MD5,convert_oasbud,oasbud_groups,published_patient_id
from multidomain_research.analysis import choices,score,calibration,contrasts,paired_brier

def fixture():
    rows=[]
    rng=np.random.default_rng(12)
    for ds in ("busi","bus_uclm","busbra"):
        for i in range(40):
            les=(i%2==0 or ds=="busbra")
            for j in range(2):
                a=float(.3+.5*rng.random())
                raw=60 if les or i%3==0 else 0
                ref=70 if raw else 0
                rr=dict(dataset=ds,cluster=f"c{i}",image=f"i{i}",seed=42,fold=j,
                    generator="swin_vanilla",role="development",overlap_flagged_case=0,gt_area=100 if les else 0,
                    confidence=a,mask_agreement_iou=.6 if raw else 1,refined_area_ratio=ref/max(raw,1),
                    consistency_accept=int(raw>0),presence_logit=float(2.5 if les else -1)+rng.normal())
                for prefix,area in (("raw_",raw),("ref_",ref)):
                    tp=round(area*(.6+.3*rng.random())) if les else 0
                    fp=area-tp;fn=rr["gt_area"]-tp;tn=1000-tp-fp-fn
                    iou=tp/(tp+fp+fn) if tp+fp+fn else 1.
                    rr.update({prefix+k:v for k,v in dict(tp=tp,fp=fp,fn=fn,tn=tn,pred_area=area,
                        pred_frac=area/1000,dice=2*iou/(1+iou),iou=iou,recall=tp/100 if les else np.nan,
                        precision=tp/area if area else np.nan,detected_any=float(tp>0) if les else np.nan,
                        detected_iou50=float(iou>=.5) if les else np.nan,empty_pred=float(area==0),
                        fp_any=float(area>0) if not les else np.nan,fp_gt1pct=float(area>10) if not les else np.nan).items()})
                rows.append(rr)
    return pd.DataFrame(rows)

class MultiTests(unittest.TestCase):
    def test_weight_and_group_split(self):
        q=fixture();p=partition(q);q["part"]=p
        self.assertTrue(q.groupby(["dataset","cluster"]).part.nunique().eq(1).all())
        w=weights(q);self.assertAlmostEqual(w.sum(),1)
        self.assertTrue(np.allclose(pd.Series(w).groupby(q.dataset).sum(),1/3))
        # Doubling repeated model records in one group cannot increase its weight.
        t=pd.concat([q,q[q.cluster.eq("c1")]],ignore_index=True)
        self.assertTrue(np.allclose(pd.Series(weights(t)).groupby(t.dataset).sum(),1/3))
    def test_label_free_actions(self):
        q=fixture();b=fit_bundle(q);a=actions(q,b)
        stripped=q.drop(columns=[k for k in q if k=="gt_area" or k.endswith(("_dice","_fp","_fn","_tp","_tn","_detected_any","_fp_gt1pct"))])
        c=actions(stripped,b)
        for k in a:np.testing.assert_array_equal(a[k],c[k])
        self.assertTrue(np.all(~a["take"]|eligible(q)))
        self.assertTrue(np.all((a["risk"]>=0)&(a["risk"]<=1)))
    def test_reject_independent_and_duplicates(self):
        q=fixture()
        with self.assertRaises(ValueError):fit_bundle(q.assign(role="independent"))
        with self.assertRaises(ValueError):fit_bundle(pd.concat([q,q.iloc[:1]]))
        with self.assertRaises(ValueError):fit_bundle(q.assign(overlap_flagged_case=1))
    def test_all_gate_and_selector_grids_have_safe_fallback(self):
        q=fixture();b=fit_bundle(q)
        self.assertTrue(b["gain_grid"][0]["eligible"])
        self.assertTrue(b["gate_grid"][0]["eligible"])
        self.assertEqual(b["gate_grid"][0]["threshold"],0)
        self.assertTrue(next(x["eligible"] for x in b["gain_grid"] if x["threshold"]==b["gain_threshold"]))
        self.assertTrue(next(x["eligible"] for x in b["gate_grid"] if x["threshold"]==b["gate_threshold"]))
    def test_scoring_and_risk(self):
        q=fixture();q=q[q.dataset.eq("busi")].reset_index(drop=True)
        b=fit_bundle(q)
        prior={("swin_vanilla",42,f):dict(fallback=True,threshold=-1.) for f in range(2)}
        cal={("swin_vanilla",42,f):dict(temperature=1.,presence_threshold=.2) for f in range(2)}
        c,a,u,p=choices(q,b,prior,cal);d,r=score(q,c,a,u,p)
        self.assertEqual(len(d),7*len(q))
        self.assertEqual(len(r),len(q))
        self.assertTrue(((d.tp+d.fn)==d.gt_area).all())
        self.assertTrue(((d.tp+d.fp)==d.pred_area).all())
        self.assertTrue((d.tp+d.fp+d.fn+d.tn==1000).all())
        t,curves,bins=calibration(r)
        self.assertEqual(set(t.mask_scope),{"fixed_consistency","selected"})
        self.assertTrue(t.brier.between(0,1).all())
        self.assertTrue(len(contrasts(d))>0)
    def test_independent_frozen_actions_and_scoring(self):
        from multidomain_research.independent import evaluate,mask_file
        from protocol_v2.files import Sample
        from PIL import Image
        q0=fixture();b=fit_bundle(q0)
        gens=("swin_vanilla","deeplabv3")
        bundles={"multidomain":{g:b for g in gens},"busi_only":{g:b for g in gens}}
        prior={(g,42,0):dict(fallback=True,threshold=-1.) for g in gens}
        cal={(g,42,0):dict(temperature=1.,presence_threshold=.2) for g in gens}
        with TemporaryDirectory() as t:
            root=Path(t);lookup={};raw={};ref={};rows=[]
            for i in range(4):
                key=f"new{i}"
                im=root/(key+".png");gt=root/(key+"_mask.png")
                Image.fromarray(np.ones((30,30),dtype=np.uint8)*100).save(im)
                m=np.zeros((30,30),bool)
                if i%2==0:m[8:18,8:18]=True
                mask_file(gt,m)
                lookup[key]=Sample(key,str(im),[str(gt)])
                for g in gens:
                    a=np.zeros((30,30),bool);a[8:15,8:15]=True
                    r=np.zeros_like(a);r[8:17,8:17]=True
                    k=(g,42,0,key);raw[k]=root/(g+key+"_r.png");ref[k]=root/(g+key+"_s.png")
                    mask_file(raw[k],a);mask_file(ref[k],r)
                    rows.append(dict(dataset="new",generator=g,seed=42,fold=0,image=key,cluster=key,
                         overlap_flagged_case=0,confidence=.8,presence_logit=.5,raw_pred_area=int(a.sum()),
                         raw_pred_frac=a.mean(),ref_pred_area=int(r.sum()),ref_pred_frac=r.mean(),
                         consistency_accept=1,mask_agreement_iou=a.sum()/r.sum(),refined_area_ratio=r.sum()/a.sum()))
            q=pd.DataFrame(rows)
            result,d,r=evaluate(q,lookup,raw,ref,bundles,prior,cal,root)
            self.assertEqual(len(d),2*7*len(q))
            self.assertTrue((root/"locked_actions.json").exists())
            result2,d2,r2=evaluate(q,lookup,raw,ref,bundles,prior,cal,root)
            pd.testing.assert_frame_equal(d,d2)
            self.assertEqual(set(result["calibration"].mask_scope),{"selected","fixed_consistency"})
    def test_matlab_repeated_patient_ids(self):
        from scipy.io import savemat
        rf=np.sin(np.arange(128)[:,None]*.4)*np.linspace(.2,1,16)[None,:]
        roi=np.ones(rf.shape,dtype=np.uint8)
        records=np.empty((1,100),dtype=[(k,object) for k in ("id","rf1","roi1","rf2","roi2")])
        for i in range(100):
            pid=f"Subject_{i%78:03d}" if i<78 else f" subject_{i%78:03d} "
            records[0,i]=(pid,rf,roi,rf,roi)
        with TemporaryDirectory() as t:
            path=Path(t)/"synthetic.mat";savemat(path,{"data":records})
            samples,groups,meta=convert_oasbud(path,Path(t)/"converted")
            self.assertEqual(len(samples),200)
            self.assertEqual(len({s.sample_id for s in samples}),200)
            self.assertEqual(len(set(groups.values())),78)
            self.assertEqual(groups["case000_view1"],groups["case000_view2"])
            self.assertEqual(groups["case000_view1"],groups["case078_view2"])
            self.assertNotEqual(groups["case000_view1"],groups["case001_view1"])
            self.assertEqual(meta["lesion_records_per_id_histogram"],{"1":56,"2":22})
            self.assertTrue(meta["group_bootstrap_allowed"])
            self.assertNotIn("Subject_",json.dumps(meta))
    def test_id_count_mismatch_and_missing_id(self):
        from types import SimpleNamespace
        cases=[SimpleNamespace(id=f"Subject_{i%80}") for i in range(100)]
        aliases,meta=oasbud_groups(cases)
        self.assertEqual(len(set(aliases)),80)
        self.assertFalse(meta["group_bootstrap_allowed"])
        self.assertEqual(meta["source_reported_patients"],78)
        for bad in (None," ",np.nan,np.array(["first","second"]),[]):
            with self.assertRaises(ValueError):published_patient_id(bad)
        self.assertEqual(published_patient_id(np.array(list(" ABC "))),"abc")
        self.assertEqual(published_patient_id(b"ABC"),"abc")
    def test_no_bootstrap_when_grouping_unverified(self):
        q=fixture();q=q[q.dataset.eq("busi")].reset_index(drop=True)
        b=fit_bundle(q)
        prior={("swin_vanilla",42,f):dict(fallback=True,threshold=-1.) for f in range(2)}
        cal={("swin_vanilla",42,f):dict(temperature=1.,presence_threshold=.2) for f in range(2)}
        c,a,u,p=choices(q,b,prior,cal);d,r=score(q,c,a,u,p)
        yes=contrasts(d);no=contrasts(d,allow_group_bootstrap=False)
        self.assertTrue(yes.lo_pp.notna().any())
        self.assertTrue(no[["lo_pp","hi_pp"]].isna().all().all())
        np.testing.assert_allclose(yes.delta_pp,no.delta_pp,equal_nan=True)
        yes=paired_brier(r,r);no=paired_brier(r,r,allow_group_bootstrap=False)
        self.assertTrue(yes.lo.notna().any())
        self.assertTrue(no[["lo","hi"]].isna().all().all())
        np.testing.assert_allclose(yes.delta_brier,no.delta_brier)
    def test_rf_reconstruction(self):
        rf=np.sin(np.arange(128)[:,None]*.4)*np.linspace(.2,1,16)[None,:]
        img=reconstruct(rf)
        self.assertEqual(img.width,16)
        self.assertTrue(np.asarray(img).dtype==np.uint8)
        self.assertTrue(np.asarray(img).max()>0)
        with self.assertRaises(ValueError):reconstruct(np.zeros((8,8)))
if __name__=="__main__":unittest.main()
