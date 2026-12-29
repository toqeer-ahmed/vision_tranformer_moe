import unittest
import numpy as np
import pandas as pd
from fp_suppression_research import policy as p

def fixture():
    rows=[]
    for ds in ("busi","bus_uclm"):
        for i in range(18):
            les=i>=6
            for seed in (42,123):
                raw=(20,5,5,70) if les else (0,15,0,85)
                ref=(22,4,3,71) if les else (0,10,0,90)
                r=dict(dataset=ds,generator="swin_vanilla",seed=seed,fold=0,image=f"{ds}-{i}",cluster=f"{ds}-g{i}",
                    gt_area=25 if les else 0,pixels=100,initial_empty=False,eligible=True,confidence=.9 if les else .15,
                    presence_logit=2 if les else -2,new_presence=.8 if les else .2,old_presence=.8 if les else .3,
                    spatial_score=.8 if les else .2,alternate_confidence=.8 if les else .2,mask_agreement_iou=.7,
                    refined_area_ratio=.9,raw_pred_area=raw[0]+raw[1],ref_pred_area=ref[0]+ref[1],
                    raw_pred_frac=(raw[0]+raw[1])/100,ref_pred_frac=(ref[0]+ref[1])/100,partition_role="fit")
                for tag,vals in [("raw",raw),("ref",ref)]:
                    tp,fp,fn,tn=vals
                    r.update({tag+"_"+k:v for k,v in zip(("tp","fp","fn","tn"),vals)})
                    r[tag+"_dice"]=2*tp/(2*tp+fp+fn);r[tag+"_detected_any"]=float(tp>0) if les else np.nan
                    r[tag+"_detected_iou50"]=float(tp/(tp+fp+fn)>=.5) if les else np.nan
                    r[tag+"_fp_any"]=float(fp>0) if not les else np.nan
                    r[tag+"_fp_gt1pct"]=float(fp/100>.01) if not les else np.nan
                rows.append(r)
    return pd.DataFrame(rows)

class TestPolicy(unittest.TestCase):
    def test_partition_disjoint(self):
        q=fixture();r=p.inner_partition(q,"holdout")
        a=q.assign(role=r).groupby(["dataset","cluster"]).role.nunique()
        self.assertTrue(a.eq(1).all());self.assertEqual(set(r),{"fit","calibrate"})
        self.assertTrue(r.equals(p.inner_partition(q,"holdout")))
    def test_label_free_features(self):
        q=fixture();x=p.feature_frame(q)
        y=q.copy();y["gt_area"]=999;y["raw_tp"]=999;y["ref_dice"]=-99;y["cluster"]="wrong"
        pd.testing.assert_frame_equal(x,p.feature_frame(y))
    def test_label_free_action(self):
        q=fixture();m=p.fit_models(q);s=p.predict(q,m)
        a=p.action(q,s,"joint",.5,0.)
        y=q.drop(columns=["gt_area","raw_tp","ref_dice","cluster"])
        np.testing.assert_array_equal(a,p.action(y,p.predict(y,m),"joint",.5,0.))
    def test_fit_role(self):
        q=fixture().assign(partition_role="evaluate")
        with self.assertRaises(ValueError):p.fit_models(q)
    def test_calibration_role(self):
        q=fixture();m=p.fit_models(q)
        with self.assertRaises(ValueError):p.fit_policy(q,m,2)
    def test_empty_geometry(self):
        q=fixture();a=np.full(len(q),2);o=p.outcomes(q,a)
        self.assertTrue((o["tp"]==0).all());self.assertTrue((o["fp"]==0).all())
        self.assertTrue(np.array_equal(o["fn"],q.gt_area));self.assertTrue(np.array_equal(o["tn"],q.pixels-q.gt_area))
        self.assertTrue((o["dice"][q.gt_area.eq(0)]==1).all())
        self.assertTrue((o["dice"][q.gt_area.gt(0)]==0).all())
    def test_no_suppress_empty(self):
        q=fixture();m=p.fit_models(q);s=p.predict(q,m);q.loc[0,"raw_pred_area"]=0;q.loc[0,"eligible"]=False
        self.assertEqual(p.action(q,s,"joint",1.01,-1e6)[0],0)
    def test_consistency_fallback_and_guardrails(self):
        q=fixture();m=p.fit_models(q);q=q.assign(partition_role="calibrate");b=p.fit_policy(q,m,2)
        self.assertTrue(b["support_met"])
        s=p.predict(q,m);t=b["methods"]["joint"]
        c=p.Calibration(q);v=c.eval(p.action(q,s,"joint",t["sup"],t["ref"]));guard,fp,_,_=c.compare(v)
        self.assertTrue(guard);self.assertGreater(fp,.9)
        for a in ("confidence_suppress","joint"):
            self.assertFalse(next(x for x in b["methods"][a]["grid"] if x["sup"]==1.01 and x["ref"]==-1e6)["eligible"])
        b2=p.fit_policy(q,m,3);self.assertFalse(b2["support_met"]);self.assertEqual(b2["methods"]["joint"]["sup"],0.)
    def test_group_weight_repeated_records(self):
        q=fixture();g=q[q.dataset.eq("busi")].copy();w=p.group_weight(g)
        a=g.assign(w=w).groupby("cluster").w.sum()
        np.testing.assert_allclose(a,1/18)
    def test_refine_ineligible(self):
        q=fixture();m=p.fit_models(q);q["eligible"]=False;s=p.predict(q,m)
        self.assertTrue((p.action(q,s,"selective_refine",0.,-1e6)==0).all())
if __name__=="__main__":unittest.main()
