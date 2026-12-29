import unittest
import numpy as np
import pandas as pd
from fp_recovery_research import dense,policy,analysis

def metrics(pred,lesion):
    # 100-pixel fixture, exact 10-pixel lesion when present.
    gt=10 if lesion else 0
    tp=min(pred,gt);fp=pred-tp;fn=gt-tp;tn=100-tp-fp-fn
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,pred_area=pred,pred_frac=pred/100,
      dice=2*tp/(pred+gt) if pred+gt else 1.,iou=tp/(pred+gt-tp) if pred+gt else 1.,
      recall=tp/gt if gt else np.nan,precision=tp/pred if pred else np.nan,
      detected_any=float(tp>0) if gt else np.nan,detected_iou50=float(tp/(pred+gt-tp)>=.5) if gt else np.nan,
      fp_any=float(pred>0) if not gt else np.nan,fp_gt1pct=float(pred>1) if not gt else np.nan,empty_pred=float(pred==0))

def fixture():
    base=[];p=[]
    for ds in ("busi","bus_uclm","busbra"):
        for i in range(20):
            lesion=i>=10 or ds=="busbra"
            # All raw empty except first positive; normals are strong negative candidates.
            pred=10 if i==15 else 0
            key=str(i)
            for g in policy.GENERATORS:
                row=dict(dataset=ds,generator=g,seed=42,fold=0,image=key,cluster=key,gt_area=10 if lesion else 0,
                         confidence=.8 if pred else 0.,consistency_accept=1 if pred else 0,overlap_flagged_case=0,role="development")
                for n in ("raw","ref"):row.update({n+"_"+k:v for k,v in metrics(pred,lesion).items()})
                base.append(row)
            record=dict(dataset=ds,seed=42,fold=0,image=key,new_presence=.9 if lesion else .2,
                spatial_score=.9,heat_agreement=.8,old_presence=.9,box=[1,2,3,4],old_box=[1,2,3,4],
                box_iou=.8 if lesion else np.nan,old_box_iou=.3 if lesion else np.nan)
            for n in ("old","heat","dense"):record.update({n+"_"+k:v for k,v in metrics(10,lesion).items()})
            p.append(record)
    return pd.DataFrame(base),pd.DataFrame(p)

class TestRecovery(unittest.TestCase):
    def test_geometry(self):
        a=np.zeros((28,28));m,b,p=dense.proposal(a,56,84);self.assertFalse(m.any());self.assertIsNone(b)
        a[2:7,5:10]=.8;a[25,25]=.99
        m,b,p=dense.proposal(a,56,84);self.assertEqual(m.sum(),150);self.assertTrue(0<=b[0]<b[2]<84)
        self.assertAlmostEqual(p,.8);self.assertGreater(dense.box_iou(b,m),.5)
        self.assertEqual(dense.box_iou(None,m),0)
    def test_false_positive_gate(self):
        a,p=fixture();q=policy.enrich(a,p,True);x=q[q.generator.eq("swin_vanilla")]
        pol=policy.fit(x,1.01)
        self.assertEqual(pol["old_gated"],1.01)
        self.assertLess(pol["dense_joint"],1.01)
        act=policy.action(x,"dense_joint",pol)
        self.assertTrue(act.any());self.assertFalse(act[x.gt_area.eq(0)].any());self.assertFalse(act[~x.initial_empty].any())
        d=policy.score(q,{g:pol for g in policy.GENERATORS})
        s=analysis.tables(d,q)
        self.assertTrue(len(s["contrasts"])>0)
        gains=s["contrasts"].query("method=='dense_joint' and endpoint=='detected_any'").delta_pp
        self.assertTrue((gains>0).all())
    def test_no_normals_no_gate(self):
        a,p=fixture();q=policy.enrich(a,p,True);x=q[(q.generator=="swin_vanilla")&(q.dataset=="busbra")]
        self.assertEqual(policy.fit(x,1.01)["dense_joint"],1.01)
    def test_no_external_fit(self):
        a,p=fixture();q=policy.enrich(a,p,True);q["role"]="independent"
        with self.assertRaises(ValueError):policy.fit(q[q.generator.eq("swin_vanilla")],1.01)
    def test_label_free_lock(self):
        a,p=fixture();q=policy.enrich(a,p,True)
        pol={g:policy.fit(q[q.generator.eq(g)],1.01) for g in policy.GENERATORS}
        keep=[*policy.KEYS,"confidence","raw_pred_area","raw_pred_frac","ref_pred_area","ref_pred_frac","consistency_accept"]
        pr=[*policy.LKEYS,"old_pred_area","old_pred_frac","dense_pred_area","dense_pred_frac","heat_pred_area","heat_pred_frac","old_presence","new_presence","spatial_score","heat_agreement"]
        pd.testing.assert_frame_equal(policy.lock(q,pol),policy.lock(policy.enrich(a[keep],p[pr]),pol))
    def test_partition_disjoint(self):
        a,p=fixture();q=policy.enrich(a,p,True);q["partition"]=policy.partition(q)
        self.assertTrue(q.groupby(["dataset","cluster"]).partition.nunique().eq(1).all())
        self.assertEqual(set(q.partition),{"select","holdout"})
    def test_pairing_missing(self):
        a,p=fixture()
        with self.assertRaises(ValueError):policy.enrich(a,p.iloc[1:],True)
    def test_heat_agreement(self):
        a,p=fixture();q=policy.enrich(a,p,True);q["heat_agreement"]=.01
        self.assertFalse(policy.action(q,"dense_joint",{"dense_joint":0.}).any())
    def test_conditional_intervals(self):
        a,p=fixture();q=policy.enrich(a,p,True);pol={g:policy.fit(q[q.generator.eq(g)],1.01) for g in policy.GENERATORS}
        d=policy.score(q,pol)
        self.assertFalse(analysis.paired(d,False).conditional_ci.any())
        t=analysis.paired(d,True);self.assertTrue(t[t.groups.ge(20)].conditional_ci.all());self.assertFalse(t[t.groups.lt(20)].conditional_ci.any())
if __name__=="__main__":unittest.main()
