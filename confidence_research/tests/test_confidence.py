import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from confidence_research.policy import confidence, calibrate, agreement, gate, variants
from confidence_research.worker import refine_image, record, csv_out, load_native
from confidence_research.analysis import validate_and_combine, summarize, write_analysis
from PIL import Image


def mask():
    a=np.zeros((12,12),bool)
    a[2:8,2:8]=True
    return a


class Fake:
    def __init__(self):
        self.embeds=0
        self.prompts=0
    def set_image(self, image):
        self.embeds+=1
    def predict_box(self, box):
        self.prompts+=1
        return mask()


class TestPolicy(unittest.TestCase):
    def test_confidence_component(self):
        m=mask()
        m[11,11]=True
        p=np.full(m.shape,.7);p[11,11]=.99
        self.assertAlmostEqual(confidence(p,m),.7)
        self.assertEqual(confidence(p,np.zeros_like(m)),0.)
    def test_validation_selection(self):
        records=[
            dict(role="validation",gt_area=10,confidence=.95,dice=.8,detected_any=1),
            dict(role="validation",gt_area=0,confidence=.65,fp_any=1),
            dict(role="validation",gt_area=0,confidence=.0,fp_any=0)]
        threshold,grid=calibrate(records)
        self.assertEqual(threshold,.7)
        self.assertTrue(grid[0]["eligible"])
        records[0]["role"]="external"
        with self.assertRaises(ValueError):calibrate(records)
    def test_validation_no_false_gain(self):
        rows=[dict(role="validation",gt_area=10,confidence=.7,dice=.8,detected_any=1),
              dict(role="validation",gt_area=0,confidence=.8,fp_any=1)]
        t,_=calibrate(rows)
        self.assertEqual(t,0)
    def test_same_mask_consistent(self):
        m=mask()
        self.assertTrue(agreement(m,m)[0])
        self.assertFalse(agreement(m,np.zeros_like(m))[0])
    def test_policy_ablation(self):
        m=mask();empty=np.zeros_like(m)
        a,_=variants(m,empty,.9,.8)
        np.testing.assert_array_equal(a["consistency"],m)
        self.assertFalse(a["ungated"].any())
        a,_=variants(m,m,.7,.8)
        self.assertFalse(a["gated"].any())
        self.assertFalse(a["consistency"].any())
        self.assertTrue(a["ungated"].any())
        self.assertFalse(gate(m,.7,.8).any())
    def test_prompt_reuse(self):
        f=Fake();m=mask();empty=np.zeros_like(m)
        a=refine_image(f,np.zeros((12,12,3),np.uint8),[m,m,empty])
        self.assertEqual((f.embeds,f.prompts),(1,1))
        np.testing.assert_array_equal(a[0],m)
        np.testing.assert_array_equal(a[1],m)
        self.assertFalse(a[2].any())
        z=Fake();refine_image(z,np.zeros((12,12,3),np.uint8),[empty])
        self.assertEqual(z.embeds,0)
    def test_native_union(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);m=mask()
            Image.fromarray(np.zeros((12,12,3),np.uint8)).save(d/"img.png")
            Image.fromarray(m.astype(np.uint8)*255).save(d/"mask.png")
            img,gt=load_native(d/"img.png",[d/"mask.png"])
            self.assertEqual(img.shape,(12,12,3))
            np.testing.assert_array_equal(gt,m)


class TestAnalysis(unittest.TestCase):
    def rows(self):
        ms=mask();empty=np.zeros_like(ms)
        a=[];b=[]
        for gen in ["swin_vanilla","resnet50_unet"]:
            for fold in [0,1]:
                for i in range(12):
                    gt=ms if i<10 else empty
                    raw=ms
                    entry=dict(dataset="breast",generator=gen,seed=42,fold=fold,image=str(i),
                               case=str(i),overlap_flagged_case=int(i==0),confidence=.9 if i<10 else .6,threshold=.7)
                    a.extend([record(raw,gt,entry,"raw","none"),
                              record(gate(raw,entry["confidence"],.7),gt,entry,"gate_only","none")])
                    refined=refine_image(Fake(),np.zeros((12,12,3),np.uint8),[raw])[0]
                    results,extra=variants(raw,refined,entry["confidence"],.7)
                    b.extend(record(v,gt,entry,k,"fake",extra) for k,v in results.items())
        return a,b
    def test_pipeline(self):
        a,b=self.rows()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            csv_out(d/"a.csv",a);csv_out(d/"b.csv",b)
            all_rows=validate_and_combine([d/"a.csv",d/"b.csv"],48)
            q=write_analysis(d,all_rows,False)
            self.assertEqual(len(q),10)
            raw=q[q.method=="raw"]
            self.assertTrue((raw.fp_any_pct==100).all())
            g=q[q.method=="consistency"]
            self.assertTrue((g.fp_any_pct==0).all())
            self.assertTrue((g.dice_pct==100).all())
            self.assertEqual(summarize(all_rows,True).images.unique().tolist(),[11])
    def test_reject_missing_pairs(self):
        a,b=self.rows()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            csv_out(d/"a.csv",a);csv_out(d/"b.csv",b[:-1])
            with self.assertRaises(ValueError):validate_and_combine([d/"a.csv",d/"b.csv"],48)
    def test_reject_bad_confusion(self):
        a,b=self.rows()
        a[0]["tp"]+=1
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            csv_out(d/"a.csv",a);csv_out(d/"b.csv",b)
            with self.assertRaises(ValueError):validate_and_combine([d/"a.csv",d/"b.csv"],48)


if __name__=="__main__":
    unittest.main()
