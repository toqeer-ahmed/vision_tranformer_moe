"""CPU unit tests for sam_research. No model weights, no GPU, no network.

    python -m pytest sam_research/tests -q
"""

import csv
import json
import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import numpy as np
from PIL import Image

from sam_research import data as sdata
from sam_research import evaluation as ev
from sam_research import postprocess as pp
from sam_research import prompts as pr


def _write_busi(root):
    """Synthetic raw-BUSI tree: one benign with two masks, one malignant, one normal."""
    for c in ("benign", "malignant", "normal"):
        os.makedirs(os.path.join(root, c), exist_ok=True)
    rng = np.random.default_rng(0)
    def save(path, arr):
        Image.fromarray(arr).save(path)
    img = lambda h, w: (rng.integers(0, 255, (h, w), dtype=np.uint8))
    # benign (1): 60x80 image, two masks that must be OR-merged
    save(os.path.join(root, "benign", "benign (1).png"), img(60, 80))
    m1 = np.zeros((60, 80), np.uint8); m1[10:20, 10:30] = 255
    m2 = np.zeros((60, 80), np.uint8); m2[40:50, 50:70] = 255
    save(os.path.join(root, "benign", "benign (1)_mask.png"), m1)
    save(os.path.join(root, "benign", "benign (1)_mask_1.png"), m2)
    # malignant (1): 50x50, one rectangle
    save(os.path.join(root, "malignant", "malignant (1).png"), img(50, 50))
    m = np.zeros((50, 50), np.uint8); m[5:25, 20:40] = 255
    save(os.path.join(root, "malignant", "malignant (1)_mask.png"), m)
    # normal (1): empty mask
    save(os.path.join(root, "normal", "normal (1).png"), img(40, 40))
    save(os.path.join(root, "normal", "normal (1)_mask.png"), np.zeros((40, 40), np.uint8))


def _write_busbra(root):
    os.makedirs(os.path.join(root, "images")); os.makedirs(os.path.join(root, "masks"))   # flat layout, as the notebook builds it (lower case: Linux is case-sensitive)
    for sid, case in (("0001-l", 1), ("0001-r", 1), ("0002-l", 2)):
        Image.fromarray(np.full((30, 40), 100, np.uint8)).save(os.path.join(root, "images", f"bus_{sid}.png"))
        m = np.zeros((30, 40), np.uint8); m[5:15, 5:20] = 255
        Image.fromarray(m).save(os.path.join(root, "masks", f"mask_{sid}.png"))
    with open(os.path.join(root, "bus_data.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["ID", "Case", "BBOX"])
        for sid, case in (("0001-l", 1), ("0001-r", 1), ("0002-l", 2)):
            w.writerow([f"bus_{sid}", case, "[5,5,15,10]"])


class TestPrompts(unittest.TestCase):
    def test_single_pixel_box_is_exclusive(self):
        m = np.zeros((10, 10), bool); m[3, 7] = True
        self.assertEqual(pr.bbox_of(m), (7.0, 3.0, 8.0, 4.0))          # x0, y0, x1, y1

    def test_box_orientation_xy_not_rc(self):
        m = np.zeros((20, 50), bool); m[2:5, 30:45] = True              # rows 2-4, cols 30-44
        self.assertEqual(pr.bbox_of(m), (30.0, 2.0, 45.0, 5.0))

    def test_components_and_small_ignored(self):
        m = np.zeros((40, 40), bool); m[0:10, 0:10] = True; m[20:30, 20:30] = True; m[35, 35] = True
        boxes, ignored = pr.boxes_from_mask(m, min_area=16)
        self.assertEqual(len(boxes), 2); self.assertEqual(ignored, 1)

    def test_diagonal_touching_is_one_component(self):
        m = np.zeros((10, 10), bool); m[2:5, 2:5] = True; m[5:8, 5:8] = True
        self.assertEqual(len(pr.boxes_from_mask(m, min_area=1)[0]), 1)  # 8-connectivity

    def test_margin_and_clipping(self):
        b = pr.expand_box((10, 10, 30, 20), (25, 35), margin_frac=0.5)
        self.assertEqual(b, (0.0, 5.0, 35.0, 25.0))
        self.assertEqual(pr.expand_box((10, 10, 30, 20), (100, 100), margin_px=2), (8, 8, 32, 22))

    def test_empty_mask_gives_no_boxes(self):
        self.assertEqual(pr.boxes_from_mask(np.zeros((5, 5), bool))[0], [])
        with self.assertRaises(ValueError):
            pr.bbox_of(np.zeros((5, 5), bool))

    def test_coordinate_transforms(self):
        hw = (300, 600)
        b = (60.0, 30.0, 300.0, 150.0)
        self.assertEqual(pr.to_scaled(b, hw, 1024), (102.4, 102.4, 512.0, 512.0))
        n = pr.to_norm_cxcywh(b, hw)
        self.assertTrue(all(0 <= v <= 1 for v in n))
        np.testing.assert_allclose(pr.from_norm_cxcywh(n, hw), b)

    def test_box_iou(self):
        self.assertAlmostEqual(pr.box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(pr.box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)
        self.assertEqual(pr.box_iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)


class TestMetrics(unittest.TestCase):
    def test_perfect_and_shapes(self):
        g = np.zeros((20, 20), bool); g[5:10, 5:10] = True
        r = ev.image_record(g.copy(), g)
        self.assertEqual(r["dice"], 1.0); self.assertEqual(r["detected_iou50"], 1.0); self.assertEqual(r["hd95"], 0.0)
        with self.assertRaises(ValueError):
            ev.image_record(np.zeros((20, 21), bool), g)

    def test_lesion_missed(self):
        g = np.zeros((20, 20), bool); g[5:10, 5:10] = True
        r = ev.image_record(np.zeros_like(g), g)
        self.assertEqual(r["dice"], 0.0); self.assertEqual(r["recall"], 0.0)
        self.assertTrue(math.isnan(r["precision"])); self.assertTrue(math.isnan(r["hd95"]))
        self.assertEqual(r["empty_pred"], 1.0); self.assertEqual(r["detected_any"], 0.0)
        self.assertTrue(math.isnan(r["fp_any"]))

    def test_normal_image_rules(self):
        g = np.zeros((100, 100), bool)
        ok = ev.image_record(np.zeros_like(g), g)
        self.assertEqual(ok["dice"], 1.0); self.assertEqual(ok["fp_any"], 0.0); self.assertEqual(ok["fp_gt1pct"], 0.0)
        small = np.zeros_like(g); small[0:5, 0:10] = True                # 0.5 % of pixels
        r = ev.image_record(small, g)
        self.assertEqual(r["dice"], 0.0); self.assertEqual(r["fp_any"], 1.0); self.assertEqual(r["fp_gt1pct"], 0.0)
        big = np.zeros_like(g); big[0:20, 0:10] = True                   # 2 %
        self.assertEqual(ev.image_record(big, g)["fp_gt1pct"], 1.0)
        self.assertTrue(math.isnan(r["detected_iou50"]))

    def test_specificity_and_pixel_accuracy(self):
        g = np.zeros((10, 10), bool); g[0:5, 0:5] = True                 # 25 px
        p = np.zeros_like(g); p[0:5, 0:6] = True                         # 5 FP px
        r = ev.image_record(p, g)
        self.assertAlmostEqual(r["specificity"], 70 / 75)
        self.assertAlmostEqual(r["pixel_accuracy"], 95 / 100)

    def test_iou50_threshold(self):
        g = np.zeros((10, 10), bool); g[0:10, 0:4] = True                # 40 px
        p = np.zeros_like(g); p[0:10, 0:2] = True                        # IoU 0.5 exactly
        self.assertEqual(ev.image_record(p, g)["detected_iou50"], 1.0)
        p2 = np.zeros_like(g); p2[0:9, 0:2] = True
        self.assertEqual(ev.image_record(p2, g)["detected_iou50"], 0.0)

    def test_summary_separates_lesion_and_normal_and_patient_level(self):
        g = np.zeros((10, 10), bool); g[0:5, 0:5] = True
        recs = []
        for i, (pid, pred) in enumerate([("a", g), ("a", np.zeros_like(g)), ("b", g)]):
            r = ev.image_record(pred, g); r.update(id=str(i), patient_id=pid); recs.append(r)
        r = ev.image_record(np.zeros_like(g), np.zeros_like(g)); r.update(id="n", patient_id="n"); recs.append(r)
        s = ev.summarize_records(recs, n_boot=200)
        self.assertEqual((s["n_lesion"], s["n_normal"]), (3, 1))
        self.assertAlmostEqual(s["lesion_dice"]["mean"], 2 / 3)
        self.assertAlmostEqual(s["patient_level_dice"]["mean"], (0.5 + 1.0) / 2)
        self.assertEqual(s["normal_fp_any"]["mean"], 0.0)
        self.assertEqual(s["lesion_hd95_n_undefined"], 1)
        lo, hi = s["lesion_dice_ci95"]["lo"], s["lesion_dice_ci95"]["hi"]
        self.assertTrue(0 <= lo <= 2 / 3 <= hi <= 1)

    def test_bootstrap_deterministic(self):
        v = list(np.linspace(0, 1, 50)); c = [str(i // 2) for i in range(50)]
        self.assertEqual(ev.cluster_bootstrap_ci(v, c, 300, seed=1), ev.cluster_bootstrap_ci(v, c, 300, seed=1))

    def test_consistent_with_protocol_v2(self):
        from protocol_v2.metrics import per_image_metrics
        rng = np.random.default_rng(3)
        g = rng.random((30, 30)) > 0.7; p = rng.random((30, 30)) > 0.6
        a, b = ev.image_record(p, g), per_image_metrics(p, g)
        for k in b:
            self.assertTrue(a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k])), k)


class TestPostprocess(unittest.TestCase):
    def _cand(self, m, s):
        return {"segmentation": m, "score": s}

    def test_rule_r1(self):
        hw = (100, 100)
        whole = np.ones(hw, bool)                                       # too large
        tissue = np.zeros(hw, bool); tissue[0:20, :] = True             # touches 3 borders
        lesion = np.zeros(hw, bool); lesion[40:60, 40:60] = True
        tiny = np.zeros(hw, bool); tiny[5, 5] = True                    # too small
        out = pp.select_r1([self._cand(whole, .99), self._cand(tissue, .98), self._cand(lesion, .5), self._cand(tiny, .97)], hw)
        np.testing.assert_array_equal(out, lesion)
        self.assertFalse(pp.select_r1([self._cand(whole, .9)], hw).any())
        self.assertFalse(pp.select_r1([], hw).any())

    def test_oracle_selection_uses_gt_and_is_separate(self):
        hw = (50, 50)
        a = np.zeros(hw, bool); a[0:10, 0:10] = True
        b = np.zeros(hw, bool); b[30:40, 30:40] = True
        np.testing.assert_array_equal(pp.best_candidate_by_gt([self._cand(a, .9), self._cand(b, .1)], b), b)
        self.assertIsNone(pp.best_candidate_by_gt([self._cand(a, .9)], np.zeros(hw, bool)))

    def test_thresholded_instances(self):
        hw = (10, 10)
        a = np.zeros(hw, bool); a[0:3, 0:3] = True
        b = np.zeros(hw, bool); b[5:8, 5:8] = True
        inst = [self._cand(a, .7), self._cand(b, .3)]
        np.testing.assert_array_equal(pp.union_above(inst, .5, hw), a)
        self.assertFalse(pp.top1_above(inst, .8, hw).any())
        np.testing.assert_array_equal(pp.top1_above(inst, -1, hw), a)


class TestData(unittest.TestCase):
    def test_busi_alignment_or_merge_and_labels(self):
        with tempfile.TemporaryDirectory() as d:
            _write_busi(d)
            ds = sdata.SegDataset("busi", d)
            items = {it.sample_id: it for it in ds}
            self.assertEqual(sorted(items), ["benign (1)", "malignant (1)", "normal (1)"])
            b = items["benign (1)"]
            self.assertEqual(b.image.shape, (60, 80, 3)); self.assertEqual(b.mask.shape, (60, 80))
            self.assertEqual(int(b.mask.sum()), 200 + 200)              # both masks merged
            self.assertEqual(b.label, "benign"); self.assertEqual(items["normal (1)"].label, "normal")
            self.assertFalse(items["normal (1)"].mask.any())
            self.assertEqual(b.patient_id, "benign (1)")

    def test_busbra_case_ids(self):
        with tempfile.TemporaryDirectory() as d:
            _write_busbra(d)
            items = list(sdata.SegDataset("busbra", d))
            self.assertEqual([i.sample_id for i in items], ["bus_0001-l", "bus_0001-r", "bus_0002-l"])
            self.assertEqual([i.patient_id for i in items], ["1", "1", "2"])
            self.assertTrue(all(i.label == "lesion" for i in items))

    def test_missing_ids_raise(self):
        with tempfile.TemporaryDirectory() as d:
            _write_busi(d)
            with self.assertRaises(KeyError):
                sdata.SegDataset("busi", d, ids=["benign (99)"])

    def test_preprocessing_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            _write_busi(d)
            ds = sdata.SegDataset("busi", d)
            a, b = ds.load(ds.samples[0]), ds.load(ds.samples[0])
            np.testing.assert_array_equal(a.image, b.image); np.testing.assert_array_equal(a.mask, b.mask)
            self.assertEqual(a.image.dtype, np.uint8)
            np.testing.assert_array_equal(a.image[..., 0], a.image[..., 2])  # grayscale -> 3 equal channels


class FakeBoxModel:
    """Returns the prompt box filled (so a rectangular lesion with margin 0 gives Dice 1)."""
    name = "fake"; supports = frozenset({"box", "auto"})
    def __init__(self, *a, **k): self.hw = None; self.calls = 0
    def set_image(self, image): self.hw = image.shape[:2]
    def predict_box(self, box):
        self.calls += 1
        m = np.zeros(self.hw, bool); x0, y0, x1, y1 = [int(round(v)) for v in box]; m[y0:y1, x0:x1] = True
        return m
    def candidates(self):
        m = np.zeros(self.hw, bool); h, w = self.hw; m[h // 4: h // 2, w // 4: w // 2] = True
        return [{"segmentation": m, "score": 0.9}, {"segmentation": np.ones(self.hw, bool), "score": 0.99}]
    def info(self): return {"name": "fake"}


class TestStats(unittest.TestCase):
    def test_holm(self):
        from sam_research.stats import holm
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_paired_bootstrap_zero_and_shift(self):
        from sam_research.stats import paired_cluster_bootstrap
        rng = np.random.default_rng(0)
        null = {str(c): list(rng.normal(0, 0.05, 2)) for c in range(300)}
        r = paired_cluster_bootstrap(null, n_boot=1000)
        self.assertTrue(r["ci95_lo"] < 0 < r["ci95_hi"]); self.assertTrue(r["tost_equivalent"])
        shift = {c: [x + 0.1 for x in v] for c, v in null.items()}
        r2 = paired_cluster_bootstrap(shift, n_boot=1000)
        self.assertLess(r2["p_two_sided"], 0.01); self.assertFalse(r2["tost_equivalent"])


class TestReport(unittest.TestCase):
    def test_baselines_recomputed_from_per_image(self):
        from sam_research.report import baselines
        keys = ["id", "label", "gt_area", "pred_area", "dice", "iou", "tp", "fp", "fn", "tn"]
        with tempfile.TemporaryDirectory() as d:
            for k, dice in enumerate((0.6, 0.8)):
                run = os.path.join(d, "v21", "swin_vanilla", f"fold{k}_seed42"); os.makedirs(run)
                for fname, rows in (("busbra_per_image.csv", [["a", "x", 10, 10, dice, dice, 5, 5, 5, 85]]),
                                    ("busi_test_per_image.csv", [["n", "normal", 0, 2, 0.0, 0.0, 0, 2, 0, 98],
                                                                 ["l", "benign", 10, 10, dice, 0.5, 5, 5, 5, 85]])):
                    with open(os.path.join(run, fname), "w", newline="") as f:
                        w = csv.writer(f); w.writerow(keys); w.writerows(rows)
            baselines(os.path.join(d, "v21"), d)
            with open(os.path.join(d, "baselines_v21.csv")) as f:
                r = next(csv.DictReader(f))
            self.assertAlmostEqual(float(r["busbra_lesion_dice_mean"]), 0.7)
            self.assertAlmostEqual(float(r["busbra_lesion_dice_sd"]), np.std([0.6, 0.8], ddof=1))
            self.assertAlmostEqual(float(r["busi_test_normal_fp_any_mean"]), 1.0)
            self.assertAlmostEqual(float(r["busi_test_normal_fp_gt1pct_mean"]), 1.0)   # 2 % of pixels

    def test_failure_categories(self):
        from sam_research.report import failure_category
        base = dict(tp=0, fp=0, fn=10, tn=90, gt_area=10, pred_area=0, dice=0.0, fp_gt1pct=float("nan"))
        self.assertEqual(failure_category(base), "lesion_missed_empty")
        self.assertEqual(failure_category({**base, "fp": 5, "pred_area": 5}), "lesion_missed_wrong_region")
        self.assertEqual(failure_category({**base, "tp": 10, "fn": 0, "fp": 10, "pred_area": 20, "dice": 0.67}), "over_segmentation")
        self.assertEqual(failure_category({**base, "tp": 5, "fn": 5, "pred_area": 5, "dice": 0.67}), "under_segmentation")
        self.assertEqual(failure_category({**base, "tp": 9, "fn": 1, "fp": 1, "pred_area": 10, "dice": 0.9}), "good")


class TestRunner(unittest.TestCase):
    def _args(self, d, cond, dataset, data_dir, **kw):
        cfg = os.path.join(d, "fake.yaml")
        with open(cfg, "w") as f:
            f.write("name: fake\nfamily: fake\n")
        base = dict(model_cfg=cfg, condition=cond, dataset=dataset, data_dir=data_dir, out=os.path.join(d, "out"),
                    split_file=None, ids_file=None, pred_mask_dir=None, text_prompts=None, limit=0,
                    no_masks=False, progress=0)
        base.update(kw)
        return SimpleNamespace(**base)

    def setUp(self):
        import sam_research.models as M
        self._orig = M.build
        M.build = lambda cfg, device="cpu": FakeBoxModel()

    def tearDown(self):
        import sam_research.models as M
        M.build = self._orig

    def test_oracle_end_to_end(self):
        from sam_research.run import run
        with tempfile.TemporaryDirectory() as d:
            busi = os.path.join(d, "busi"); _write_busi(busi)
            meta = run(self._args(d, "oracle", "busi", busi))
            s0 = meta["summaries"]["margin00"]
            self.assertAlmostEqual(s0["dice_mean"], 1.0)                   # rectangles, filled boxes
            self.assertEqual(s0["n_normal"], 1)
            self.assertLess(meta["summaries"]["margin20"]["dice_mean"], 1.0)
            root = os.path.join(d, "out", "fake", "oracle", "busi")
            with open(os.path.join(root, "margin00", "per_image.csv")) as f:
                rows = {r["id"]: r for r in csv.DictReader(f)}
            self.assertEqual(rows["benign (1)"]["n_prompts"], "2")         # one box per component
            self.assertEqual(rows["normal (1)"]["oracle_na"], "1")
            self.assertTrue(os.path.exists(os.path.join(root, "margin00", "masks", "benign (1).png")))
            with Image.open(os.path.join(root, "margin00", "masks", "benign (1).png")) as im:
                self.assertEqual(im.size, (80, 60))                        # native resolution (W, H)
            self.assertTrue(os.path.exists(os.path.join(root, "run_metadata.json")))

    def test_auto_never_uses_gt_for_reported_variant(self):
        from sam_research.run import run
        with tempfile.TemporaryDirectory() as d:
            busi = os.path.join(d, "busi"); _write_busi(busi)
            meta = run(self._args(d, "auto", "busi", busi))
            self.assertIn("amg_rule_r1", meta["summaries"])
            self.assertIn("ORACLE_SELECTION::amg_best_by_gt", meta["summaries"])
            # the normal image gets the R1 candidate -> counted as a false positive, not dropped
            self.assertEqual(meta["summaries"]["amg_rule_r1"]["normal_fp_any"], 1.0)

    def test_upper_bound_keeps_images_without_candidates(self):
        # a model that proposes nothing must score 0 on every lesion image, not drop them
        from sam_research.run import run
        import sam_research.models as sm
        class NoCands(FakeBoxModel):
            def candidates(self): return []
        orig = sm.build
        sm.build = lambda cfg, device="cuda": NoCands()
        try:
            with tempfile.TemporaryDirectory() as d:
                busi = os.path.join(d, "busi"); _write_busi(busi)
                meta = run(self._args(d, "auto", "busi", busi))
                ub = meta["summaries"]["ORACLE_SELECTION::amg_best_by_gt"]
                self.assertEqual(ub["n_lesion"], meta["summaries"]["amg_rule_r1"]["n_lesion"])
                self.assertEqual(ub["dice_mean"], 0.0)
        finally:
            sm.build = orig

    def test_predicted_busbra_uses_all_generators(self):
        from sam_research.run import run
        with tempfile.TemporaryDirectory() as d:
            bb = os.path.join(d, "bb"); _write_busbra(bb)
            pm = os.path.join(d, "pred")
            for k in range(5):
                os.makedirs(os.path.join(pm, f"fold{k}"))
                for sid in ("0001-l", "0001-r", "0002-l"):
                    m = np.zeros((30, 40), np.uint8)
                    if k != 4:
                        m[5:15, 5:20] = 255                                 # generator 4 predicts nothing
                    Image.fromarray(m).save(os.path.join(pm, f"fold{k}", f"bus_{sid}.png"))
            meta = run(self._args(d, "predicted", "busbra", bb, pred_mask_dir=pm))
            self.assertEqual(len([k for k in meta["summaries"] if k.startswith("genfold")]), 5)
            self.assertAlmostEqual(meta["summaries"]["genfold0_margin05"]["recall_mean"], 1.0)
            self.assertEqual(meta["summaries"]["genfold4_margin05"]["empty_pred_rate"], 1.0)

    def test_report_collects_separate_tables(self):
        from sam_research.run import run
        from sam_research.report import collect
        with tempfile.TemporaryDirectory() as d:
            busi = os.path.join(d, "busi"); _write_busi(busi)
            run(self._args(d, "oracle", "busi", busi)); run(self._args(d, "auto", "busi", busi))
            collect(os.path.join(d, "out"), os.path.join(d, "rep"))
            files = sorted(os.listdir(os.path.join(d, "rep")))
            self.assertIn("exp1_oracle_busi.csv", files); self.assertIn("exp2_automatic_busi.csv", files)
            self.assertIn("oracle_selection_busi.csv", files)
            with open(os.path.join(d, "rep", "exp2_automatic_busi.csv")) as f:
                self.assertEqual([r["variant"] for r in csv.DictReader(f)], ["amg_rule_r1"])


if __name__ == "__main__":
    unittest.main()
