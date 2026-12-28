import unittest
import numpy as np
import pandas as pd
from selective_research.policy import (fit_policy, decision, group_partition, features,
                                       pair, METRICS, KEYS)
from selective_research.run import export_candidate, summarize, paired, risk_curve

def fixture():
    # All are synthetic. Groups have repeated images and correlated outcomes.
    rows=[]
    for i in range(64):
        lesion=i<48
        raw=dict(gt_area=100 if lesion else 0,cluster=f"g{i//2}",image=f"i{i}",generator="swin_vanilla",
                 seed=42,fold=0,overlap_flagged_case=0,confidence=.5+i/160,
                 presence_logit=float(2 if lesion else -2))
        # Predicted foreground area 80 (including false positive normals)
        a=50 if lesion else 0
        b=min(80,a+20) if lesion else 0
        for p,tp,pred in (("raw",a,80),("ref",b,80)):
            gt=raw["gt_area"]; fp=pred-tp;fn=gt-tp;tn=1000-gt-fp
            values=dict(tp=tp,fp=fp,fn=fn,tn=tn,pred_area=pred,pred_frac=pred/1000,
                   dice=2*tp/(gt+pred),iou=tp/(gt+pred-tp),recall=tp/gt if gt else np.nan,
                   precision=tp/pred,detected_any=float(tp>0) if lesion else np.nan,
                   detected_iou50=float(tp/(gt+pred-tp)>=.5) if lesion else np.nan,
                   empty_pred=0.,fp_any=np.nan if lesion else 1.,fp_gt1pct=np.nan if lesion else 1.)
            raw.update({p+"_"+k:v for k,v in values.items()})
        raw.update(mask_agreement_iou=.6,refined_area_ratio=1.,consistency_accept=1,role="validation")
        rows.append(raw)
    return pd.DataFrame(rows)

class TestSelective(unittest.TestCase):
    def test_validation_only(self):
        q=fixture();q.loc[0,"role"]="test"
        with self.assertRaises(ValueError):fit_policy(q)
    def test_no_pooling(self):
        q=fixture();q.loc[0,"fold"]=1
        with self.assertRaises(ValueError):fit_policy(q)
    def test_group_isolation(self):
        q=fixture();a,b=group_partition(q)
        self.assertFalse(set(q[a].cluster)&set(q[b].cluster))
        self.assertTrue((a|b).all())
    def test_target_label_invariance(self):
        q=fixture();p=fit_policy(q);a=decision(q,p)
        q["gt_area"]=0
        q["raw_dice"]=.99;q["ref_dice"]=0
        q["raw_tp"]=0;q["raw_fp"]=100
        b=decision(q,p)
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    def test_no_empty_erasure(self):
        q=fixture();p=fit_policy(q)
        q.loc[0,"ref_pred_area"]=0;q.loc[0,"consistency_accept"]=0
        r=export_candidate(q,p,"selective_ridge")
        self.assertEqual(r.loc[0,"pred_area"],80)
        self.assertEqual(r.loc[0,"use_ref"],0)
        self.assertEqual(len(r),len(q))
    def test_small_groups_fallback(self):
        q=fixture().iloc[:6];p=fit_policy(q)
        self.assertTrue(p["fallback"])
        np.testing.assert_array_equal(decision(q,p)[0],np.ones(len(q),bool))
    def test_presence_ablation(self):
        p=fit_policy(fixture(),False)
        if "coef" in p:self.assertEqual(p["coef"][5:],[0.,0.])
    def test_pair_guards(self):
        q=fixture()
        def unpack(prefix):
            a=q[KEYS+["gt_area","cluster","overlap_flagged_case","confidence","presence_logit",
                "mask_agreement_iou","refined_area_ratio","consistency_accept"]+[prefix+m for m in METRICS]].copy()
            return a.rename(columns={prefix+m:m for m in METRICS})
        raw,ref=unpack("raw_"),unpack("ref_")
        self.assertEqual(len(pair(raw,ref)),len(q))
        with self.assertRaises(ValueError):pair(raw,ref.iloc[:-1])
        with self.assertRaises(ValueError):pair(raw,pd.concat([ref,ref.iloc[:1]]))
    def test_review_retains_all_predictions(self):
        q=fixture();p=fit_policy(q)
        a=export_candidate(q,p,"selective_ridge").assign(dataset="busi",foundation="sam_vit_h")
        self.assertEqual(len(a),len(q));self.assertTrue(a.review_flag.isin([0,1]).all())
        c=risk_curve(a,"busi")
        for _,z in c.groupby(["threshold","population"]):
            self.assertEqual(z.n.sum(),z.total.iloc[0])
        s=summarize(a,["dataset","generator","foundation","method"])
        self.assertEqual(s.records.iloc[0],len(q))
if __name__=="__main__":unittest.main()
