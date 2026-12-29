import tempfile,unittest,json
from pathlib import Path
import numpy as np
import pandas as pd
from lesion_presence_research import model,evaluation as e,data
from lesion_presence_research.run import develop,stable,fresh_manifest,package,check_zip

def fixture():
    # Two normal-rich domains, one sparse-normal domain, one lesion-only.
    rng=np.random.default_rng(13);records=[];x=[]
    for ds in data.DOMAINS:
        for role in ("fit","calibrate","evaluate"):
            for y in (0,1):
                n=0 if ds=="busbra" and y==0 else (2 if ds=="breast" and y==0 else 12)
                for i in range(n):
                    k=f"{ds}_{role}_{y}_{i}"
                    records.append(dict(dataset=ds,image=k,cluster=k,y=y,gt_area=20*y,pixels=100,role=role))
                    x.append([2*y-1+rng.normal(0,.15),rng.normal(0,.1),rng.normal(0,.1)])
    v=pd.DataFrame(records);x=np.asarray(x)
    rows=[]
    for r in v.itertuples():
        for gen in data.GENERATORS:
            tp=16*r.y;fp=4 if r.y else 8;fn=r.gt_area-tp;tn=100-tp-fp-fn
            for m in data.METHODS:
                rows.append(dict(dataset=r.dataset,image=r.image,cluster=r.cluster,generator=gen,fold=0,seed=42,
                    gt_area=r.gt_area,pixels=100,method=m,tp=tp,fp=fp,fn=fn,tn=tn,dice=2*tp/(2*tp+fp+fn),
                    iou=tp/(tp+fp+fn),detected_any=1. if r.y else np.nan,detected_iou50=1. if r.y else np.nan,
                    fp_any=np.nan if r.y else 1.,fp_gt1pct=np.nan if r.y else 1.,presence_rank_score=.2+.6*r.y))
    d=pd.DataFrame(rows)
    return v,dict(cnn=x,swin=x.copy()),d

class Tests(unittest.TestCase):
    def test_role_rejected(self):
        v,a,d=fixture()
        with self.assertRaises(ValueError):model.fit_head(a["cnn"],v,"robust")
        with self.assertRaises(ValueError):e.classifier_threshold(v,np.zeros(len(v)),2)

    def test_domain_confounds(self):
        v,a,d=fixture();fit=v.role.eq("fit")
        h=model.fit_head(a["cnn"][fit],v[fit],"robust")
        self.assertEqual(h["fit_domains"],["bus_uclm","busi"])
        self.assertFalse("busbra" in h["fit_domains"])
        cal=v.role.eq("calibrate")
        z=model.logits(a["cnn"][cal],h)
        c=model.fit_calibration(z,v[cal]);p=model.probability(z,c)
        self.assertGreater(c["slope"],0);self.assertTrue(np.all((p>=0)&(p<=1)))
        self.assertTrue(e.classifier_threshold(v[cal],p,2)["support_met"])

    def test_gate_perfect_scores(self):
        v,a,d=fixture();cal=v[v.role.eq("calibrate")]
        s=.05+.90*cal.y.to_numpy()
        b=d[d.method.eq("consistency")]
        g=e.mask_calibration(b,cal,s,2)
        self.assertTrue(.05<g["threshold"]<=.95)
        self.assertEqual(g["supported_normal_domains"],["bus_uclm","busi"])
        self.assertTrue(e.classifier_threshold(cal,s,2)["threshold"]>.05)

    def test_gate_fallback(self):
        v,a,d=fixture();cal=v[v.role.eq("calibrate")]
        s=.5*np.ones(len(cal))
        b=d[d.method.eq("consistency")]
        self.assertEqual(e.mask_calibration(b,cal,s,2)["threshold"],0)
        self.assertEqual(e.classifier_threshold(cal,s,2)["threshold"],0)

    def test_true_normal_missing_not_zero(self):
        v,a,d=fixture();v=v[v.dataset.eq("busbra")]
        r,b=e.metrics(v,np.ones(len(v))*.8,.5)
        self.assertTrue(np.isnan(r["auroc"]) and np.isnan(r["specificity"]))
        self.assertEqual(r["sensitivity"],1)

    def test_same_group_unequal_frames(self):
        v=pd.DataFrame(dict(dataset=["x"]*4,image=["a","b","c","d"],cluster=["p","p","p","q"],y=[0,0,0,0]))
        r,_=e.metrics(v,[.1,.1,.1,.9],.5)
        self.assertAlmostEqual(r["specificity"],.5)

    def test_archive_masks_and_gate(self):
        v,a,d=fixture();test=v[v.role.eq("evaluate")].reset_index(drop=True)
        p=.05+.90*test.y.to_numpy();score={model.PRIMARY:(p,p)}
        bundle={model.PRIMARY:{"mask":{"threshold":.5}}}
        out,records=e.mask_score(d.merge(test[data.ID],on=data.ID),test,score,bundle,"holdout")
        q=e.readiness(out,"holdout",model.PRIMARY)
        self.assertTrue(q.target_met.all())
        self.assertTrue(records[records.gt_area.eq(0)].fp.eq(0).all())
        self.assertTrue(records[records.gt_area.gt(0)].tp.eq(16).all())

    def test_external_manifest_guards(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"m.json";p.write_text("{}")
            with self.assertRaises(ValueError):fresh_manifest(p)
            m={k:"x" for k in ("dataset","source","license","cohort_provenance","approved_by","csv","reference_standard","sampling_design","power_rationale","pretraining_overlap_review")}
            m.update({k:True for k in ("untouched_attestation","patient_ids_confirmed","normal_reference_verified","data_use_approved","research_only")})
            m.update(minimum_normal_patients=20,minimum_lesion_patients=20,dataset="BUSI-WHU")
            p.write_text(json.dumps(m))
            with self.assertRaises(ValueError):fresh_manifest(p)
            m["dataset"]="new_unique";p.write_text(json.dumps(m));self.assertEqual(fresh_manifest(p)["dataset"],"new_unique")

    def test_lock_and_zip(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);folder=p/"return";folder.mkdir()
            stable(folder/"a.json",{"x":1})
            with self.assertRaises(ValueError):stable(folder/"a.json",{"x":2})
            archive=p/"test.zip";package(folder,archive);check_zip(archive)

    def test_full_synthetic_pipeline(self):
        v,a,d=fixture()
        roles={"holdout":v.role.to_numpy()}
        for ds in data.DOMAINS:
            roles["lodo_"+ds]=np.where(v.dataset.eq(ds),"evaluate",np.where(v.role.eq("evaluate"),"fit",v.role))
        s={tag:d.merge(v[np.asarray(role)=="evaluate"][data.ID],on=data.ID,validate="many_to_one") for tag,role in roles.items()}
        u=d[d.method.eq("consistency")]
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);gate,locks=develop(v,roles,s,u,a,out)
            self.assertEqual(set(locks),set(data.TAGS))
            m=pd.read_csv(out/"detector_metrics.csv")
            self.assertEqual(set(m.arm),set(model.ARMS))
            self.assertTrue((out/"primary_mask_per_record.csv").is_file())
            self.assertIsInstance(gate,bool)

if __name__=="__main__":unittest.main()
