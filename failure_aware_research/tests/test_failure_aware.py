import json, tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sam_research.evaluation import image_record
from failure_aware_research.localizer import box_target,pixel_box
from failure_aware_research.policy import enriched,fit,score,mask_actions,risks,METHODS,GENERATORS,KEYS
from failure_aware_research.analysis import lock,tables
from failure_aware_research.datasets import paired

def fixture():
    base=[];loc=[]
    for ds in ("busi","busbra","breast","bus_uclm"):
        for i in range(48):
            name=f"image{i}";truth=np.zeros((16,16),bool)
            if i%2:truth[3:9,4:11]=True
            rec=truth.copy() if i%2 else np.zeros_like(truth)
            if not i%2 and i%8==0:rec[3:9,4:11]=True
            l=image_record(rec,truth,False)
            loc.append(dict(dataset=ds,seed=42,fold=0,image=name,loc_probability=.96 if i%2 else .07,
                            **{"loc_"+k:l[k] for k in ("dice","iou","precision","recall","detected_any","detected_iou50","fp_any","fp_gt1pct","empty_pred","tp","fp","fn","tn","pred_area","pred_frac")}))
            for j,g in enumerate(GENERATORS):
                pred=truth.copy() if i%4==(1+2*j) else np.zeros_like(truth)
                r=image_record(pred,truth,False)
                r={k:v for k,v in r.items() if k in ("dice","iou","precision","recall","detected_any","detected_iou50","fp_any","fp_gt1pct","empty_pred","tp","fp","fn","tn","pred_area","pred_frac")}
                base.append(dict(dataset=ds,generator=g,seed=42,fold=0,image=name,cluster=name,role="development",
                    gt_area=int(truth.sum()),overlap_flagged_case=0,confidence=.8 if pred.any() else .1,
                    presence_logit=2 if i%2 else -2,mask_agreement_iou=1.,consistency_accept=int(pred.any()),
                    **{"raw_"+k:v for k,v in r.items()},**{"ref_"+k:v for k,v in r.items()}))
    return pd.DataFrame(base),pd.DataFrame(loc)

class Tests(unittest.TestCase):
    def test_box(self):
        x=np.zeros((30,50),bool);x[7:20,9:30]=True
        t=box_target(x);self.assertEqual(t[0],1);a,b,c,d=pixel_box(t[1:],30,50)
        self.assertLessEqual(a,9);self.assertGreaterEqual(c,29);self.assertLessEqual(b,7);self.assertGreaterEqual(d,19)
        self.assertEqual(box_target(np.zeros_like(x)).sum(),0)
    def test_policy(self):
        x,l=fixture();q=enriched(x,l,True);p={g:fit(q[q.generator==g]) for g in GENERATORS}
        self.assertTrue(all(v["loc_threshold"]<1.01 for v in p.values()))
        for g in GENERATORS:
            y=q[q.generator==g].reset_index(drop=True)
            a=mask_actions(y,p[g]);self.assertEqual(set(a),set(METHODS))
            self.assertFalse(np.any(a["two_stage"][~y["empty"]]!=0))
            d,r=score(y,p[g]);self.assertTrue(len(d)==len(y)*len(METHODS))
            self.assertTrue(r.split.between(0,1).all())
            self.assertTrue(len(tables(d,r)["paired_contrasts"])>0)
        s=x.drop(columns=[c for c in x if (c.startswith(("raw_","ref_")) and not c.endswith(("pred_area","pred_frac"))) or c=="gt_area"])
        ll=l[[c for c in l if c in ("dataset","seed","fold","image","loc_probability","loc_pred_area","loc_pred_frac")]]
        pd.testing.assert_frame_equal(lock(q,p),lock(enriched(s,ll),p))
        self.assertRaises(ValueError,fit,q[q.generator==GENERATORS[0]].assign(role="independent"))
    def test_pairing(self):
        x,l=fixture()
        self.assertRaises(ValueError,enriched,x,l.iloc[:-1])
    def test_fp_budget_no_normals(self):
        x,l=fixture();q=enriched(x,l,True)
        q=q[q.gt_area.gt(0)&q.generator.eq(GENERATORS[0])]
        p=fit(q);self.assertEqual(p["loc_threshold"],1.01)
    def test_whu_pairing(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            for d in ["train","validation","test"]:
                for kind in ["images","masks"]:(p/d/kind).mkdir(parents=True)
                Image.new("L",(4,4)).save(p/d/"images"/"benign_0001.bmp")
                Image.new("L",(4,4),255).save(p/d/"masks"/"benign_0001_mask.bmp")
            self.assertEqual(len(paired(p)),3)
            (p/"test/masks/benign_0001_mask.bmp").unlink()
            self.assertRaises(ValueError,paired,p)

if __name__=="__main__":unittest.main()
