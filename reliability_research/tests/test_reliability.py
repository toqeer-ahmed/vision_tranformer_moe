import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from reliability_research.policy import fit_temperature, fit_gates, base_masks, refinement_masks, methods
from reliability_research.summary import verify, analyze, classification
from reliability_research.data import group_folds
from sam_research.evaluation import image_record


def examples():
    rows=[]
    for i,(lesion,z) in enumerate([(True,3.),(True,2.),(False,-3.),(False,-2.)]):
        rows.append(dict(role="validation",gt_area=int(lesion),presence_logit=z,confidence=.9,
                         dice=1. if lesion else 0.,detected_any=1. if lesion else np.nan,
                         fp_any=np.nan if lesion else 1.))
    return rows


def synthetic(direction, dataset):
    out=[]
    for gen in ["a","b"]:
        for i in range(4):
            gt=np.zeros((4,4),bool)
            if i<2:gt[1:3,1:3]=True
            raw=np.zeros_like(gt); raw[1:3,1:3]=True
            e=dict(direction=direction,dataset=dataset,generator=gen,seed=42,fold=0,
                   image="i"+str(i),case="c"+str(i),cluster="c"+str(i),overlap_flagged_case=0,
                   confidence=.8,heuristic_threshold=.7,presence_threshold=.5,presence_prob=.9 if i<2 else .1)
            for method,m in base_masks(raw,e).items():
                out.append(dict(**e,foundation="none",method=method,**image_record(m,gt,False)))
            masks,_=refinement_masks(raw,raw,e)
            for method,m in masks.items():
                out.append(dict(**e,foundation="sam",method=method,**image_record(m,gt,False)))
    return pd.DataFrame(out)


class ReliabilityTests(unittest.TestCase):
    def test_calibration_rejects_test(self):
        r=examples();r[0]["role"]="test"
        with self.assertRaises(ValueError):fit_temperature(r)
        with self.assertRaises(ValueError):fit_gates(r,1.)

    def test_temperature_and_gate(self):
        r=examples();t,grid=fit_temperature(r)
        self.assertEqual(t,min(grid,key=lambda q:q["nll"])["temperature"])
        old,_,new,g=fit_gates(r,t)
        self.assertEqual(old,0.)
        self.assertGreater(new,0.)
        chosen=next(x for x in g if x["threshold"]==new)
        self.assertTrue(chosen["eligible"])
        self.assertEqual(chosen["normal_fp"],0.)
        self.assertEqual(chosen["detection"],1.)

    def test_reverse_does_not_gate(self):
        r=np.ones((4,4),bool)
        e={"direction":"reverse"}
        self.assertEqual(set(base_masks(r,e)),{"raw"})
        self.assertEqual(set(refinement_masks(r,r,e)[0]),{"ungated","consistency_only"})

    def test_consistency_fallback(self):
        r=np.ones((4,4),bool);m=np.zeros_like(r)
        e=dict(direction="forward",confidence=.8,heuristic_threshold=.7,presence_prob=.9,presence_threshold=.5)
        masks,info=refinement_masks(r,m,e)
        self.assertTrue(masks["presence_consistency"].all())
        self.assertEqual(info["consistency_accept"],0)
        e["presence_prob"]=.1
        self.assertFalse(refinement_masks(r,m,e)[0]["presence_consistency"].any())

    def test_grouped_reverse(self):
        s=[SimpleNamespace(sample_id=str(i)) for i in range(40)]
        cases={str(i):i//2 for i in range(40)}
        result=group_folds(s,cases,[(0,2)],outer=5,inner=4)
        self.assertEqual(result["groups"]["0"],result["groups"]["3"])
        for f in result["folds"]:
            sets=[{result["groups"][k] for k in f[x]} for x in ("train","val","test")]
            self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])

    def test_pairing_and_confusion(self):
        a=synthetic("forward","busi")
        args=("forward","busi",["a","b"],[42],["sam"],(4,2),True)
        verify(a,*args)
        with self.assertRaises(ValueError):verify(a.iloc[:-1],*args)
        a.loc[0,"dice"]=.3
        with self.assertRaises(ValueError):verify(a,*args)

    def test_summary_and_per_image_export(self):
        with tempfile.TemporaryDirectory() as path:
            p=Path(path)
            base=[];worker=[]
            for direction in ("forward","reverse"):
                a=synthetic(direction,"busi")
                b=p/(direction+".csv");a[a.foundation=="none"].to_csv(b,index=False);base.append((direction,"busi",b))
                worker.append(a[a.foundation=="sam"])
            out=p/"sam.csv";pd.concat(worker).to_csv(out,index=False)
            export=p/"export";export.mkdir()
            stats=analyze(export,base,[("busi",out)],["forward","reverse"],["a","b"],[42],["sam"],{"busi":(4,2)},True)
            self.assertEqual(stats["total_rows"],sum(len(synthetic(d,"busi")) for d in ("forward","reverse")))
            q=pd.read_csv(export/"comparison.csv")
            self.assertEqual(q[(q.direction=="forward")&(q.method=="presence_gate")].fp_any_pct.max(),0)
            self.assertEqual(q[(q.direction=="reverse")&(q.method=="raw")].fp_any_pct.max(),100)


if __name__=="__main__":unittest.main()
