import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from failure_aware_research.cache_reader import read_localizer,READER_ID
from failure_aware_research import migration
from selective_research.run import digest,dump,csv_out
from selective_research.policy import METRICS
from sam_research.evaluation import image_record

def sample_rows(ds,alias):
    result=[]
    for seed in (42,123,2026):
        for fold in ([1] if ds=="busi" else range(5)):
            truth=np.zeros((3,4),bool);mask=truth.copy()
            truth[1,1]=True
            m=image_record(mask,truth,False)
            row=dict(dataset=ds,seed=seed,fold=fold,image=alias,loc_probability=.12345678912345678,
                     loc_pred_area=int(mask.sum()),loc_pred_frac=float(mask.mean()))
            row.update({"loc_"+k:m[k] for k in METRICS})
            result.append(row)
    return pd.DataFrame(result)

def source_fixture(base):
    origin=base/"old";root=origin/"full";root.mkdir(parents=True)
    old=dict(study="failure-aware-v1",commit=migration.ORIGIN_COMMIT,code_sha256="old",epochs=40,batch=8)
    rt={"gpu":"test"};dump(root/"plan.json",old);dump(root/"runtime.json",rt)
    (origin/"smoke").mkdir();dump(origin/"smoke/manifest.json",dict(status="smoke_passed",plan=old,runtime=rt))
    seal={}
    for seed in (42,123,2026):
        for f in range(5):
            d=root/"private/heads"/f"fold{f}_seed{seed}";d.mkdir(parents=True)
            (d/"best.pt").write_bytes(b"test");(d/"history.csv").write_text("epoch\n1\n")
            meta=dict(seed=seed,fold=f,epochs_limit=40,smoke=False,files={x:digest(d/x) for x in ("best.pt","history.csv")})
            dump(d/"complete.json",meta);seal[f"{seed}/{f}"]=meta
    dump(root/"head_seal.json",seal)
    alias="0123456789abcdef01234567";d=root/"private/dev_candidates/busbra"/alias;d.mkdir(parents=True)
    csv_out(d/"localizer.csv",sample_rows("busbra",alias));dump(d/"complete.json",{"files":{"localizer.csv":digest(d/"localizer.csv")}})
    new=dict(old,commit="new",code_sha256="new",csv_reader=READER_ID)
    return origin,new,d

class CacheTests(unittest.TestCase):
    def test_reader_preserves_missing_and_numeric_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"localizer.csv";csv_out(p,sample_rows("busbra","0123456789abcdef01234567"))
            old=pd.read_csv(p)
            with patch("pandas.read_csv",side_effect=AssertionError("native parser must not run")):
                actual=read_localizer(p,True)
            pd.testing.assert_frame_equal(old,actual,check_exact=False,rtol=1e-14,atol=1e-15)
            self.assertTrue(actual.loc_precision.isna().all())
            p.write_text("broken,header\n0,1\n")
            with self.assertRaises(ValueError):read_localizer(p,True)
    def test_migration_verifies_and_reuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);origin,plan,d=source_fixture(base)
            before=digest(d/"localizer.csv")
            summary,rt,bundles,items=migration.inspect(origin,plan)
            self.assertEqual(summary["heads"],15)
            self.assertEqual(summary["development_recovery"]["busbra"],1)
            target=base/"new";target.mkdir()
            migration.transfer(origin,target,bundles,items)
            migration.transfer(origin,target,bundles,items)
            self.assertEqual(digest(d/"localizer.csv"),before)
            self.assertEqual(digest(target/"private"/d.relative_to(origin/"full/private")/"localizer.csv"),before)
            # Corruption or changed settings must stop migration.
            with self.assertRaises(ValueError):migration.inspect(origin,dict(plan,batch=4))
            (d/"localizer.csv").write_text("corrupt")
            with self.assertRaises(ValueError):migration.inspect(origin,plan)
    def test_reject_origin_with_policy_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            origin,plan,_=source_fixture(Path(tmp))
            (origin/"full/policy_seal.json").write_text("{}")
            with self.assertRaises(ValueError):migration.inspect(origin,plan)

if __name__=="__main__":unittest.main()
