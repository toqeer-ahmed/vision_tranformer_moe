"""
Protocol-v2 tests. None of them trains a model: they check file discovery, split files,
mask merging, metrics, evaluation plumbing and model output shapes (forward pass only).

    python tests/protocol_v2/test_protocol_v2.py -v
"""

import os
import shutil
import sys
import tempfile
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")            # never download weights in tests
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from protocol_v2.data import EvalDataset, TrainDataset, get_transforms, load_mask_union
from protocol_v2.evaluate import evaluate, make_eval_loader
from protocol_v2.files import discover_samples, summarize_samples
from protocol_v2.metrics import hd95, per_image_metrics, pooled_metrics, summarize
from protocol_v2.splits import build_split, load_split, select_fold, verify_split
from protocol_v2.train import apply_overrides, load_config
from synthetic import make_busbra_flat, make_busi_raw


class _TmpData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="pv2_")
        cls.busi = os.path.join(cls.tmp, "Dataset_BUSI_with_GT")
        cls.info = make_busi_raw(cls.busi)
        cls.busbra = os.path.join(cls.tmp, "busbra")
        make_busbra_flat(cls.busbra)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


# ----------------------------------------------------------------------------- files
class TestDiscovery(_TmpData):
    def test_raw_busi_layout(self):
        s = discover_samples(self.busi)
        self.assertEqual(len(s), 14 + 2 + 8 + 6)
        self.assertEqual([x.sample_id for x in s], sorted(x.sample_id for x in s))
        self.assertEqual(summarize_samples(s)["class_counts"],
                         {"benign": 16, "malignant": 8, "normal": 6})

    def test_all_masks_kept(self):
        by_id = {x.sample_id: x for x in discover_samples(self.busi)}
        for stem in self.info["multi_mask"]:
            self.assertEqual(len(by_id[stem].mask_paths), 2, stem)

    def test_no_prefix_collision(self):
        # legacy glob("benign (1)*") also matched "benign (10)_mask.png", "benign (11)_mask.png"
        by_id = {x.sample_id: x for x in discover_samples(self.busi)}
        names = [os.path.basename(p) for p in by_id["benign (1)"].mask_paths]
        self.assertEqual(names, ["benign (1)_mask.png"])

    def test_busbra_flat_layout(self):
        s = discover_samples(self.busbra)
        self.assertEqual(len(s), 6)
        self.assertTrue(all(len(x.mask_paths) == 1 for x in s))
        self.assertTrue(os.path.basename(s[0].mask_paths[0]).startswith("mask_"))

    def test_missing_and_orphan_masks_fail(self):
        d = os.path.join(self.tmp, "broken")
        make_busbra_flat(d, n=3)
        os.remove(os.path.join(d, "masks", "mask_0002-r.png"))
        with self.assertRaises(ValueError):
            discover_samples(d)
        self.assertEqual(len(discover_samples(d, allow_missing_masks=True)), 2)
        Image.fromarray(np.zeros((8, 8), np.uint8)).save(os.path.join(d, "masks", "mask_9999-l.png"))
        with self.assertRaises(ValueError):
            discover_samples(d, allow_missing_masks=True)


# ----------------------------------------------------------------------------- splits
class TestSplits(_TmpData):
    def _split(self, **kw):
        return build_split(self.busi, n_folds=3, n_inner=4, seed=7, **kw)

    def test_partition_and_determinism(self):
        a, b = self._split(), self._split()
        self.assertEqual(a["folds"], b["folds"])
        ids = {x["id"] for x in a["samples"]}
        tests = [set(f["test"]) for f in a["folds"]]
        self.assertEqual(set().union(*tests), ids)                     # every image tested once
        self.assertEqual(sum(len(t) for t in tests), len(ids))
        for f in a["folds"]:
            tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
            self.assertFalse(tr & va or tr & te or va & te)
            self.assertEqual(tr | va | te, ids)
            self.assertGreater(len(va), 0)

    def test_duplicates_stay_together(self):
        split = self._split()
        self.assertGreaterEqual(split["n_duplicate_groups"], len(self.info["duplicates"]))
        for src, dst in self.info["duplicates"]:
            for f in split["folds"]:
                for part in ("train", "val", "test"):
                    self.assertEqual(src in f[part], dst in f[part], (src, dst, part))

    def test_stratification(self):
        split = self._split()
        cls = {x["id"]: x["class"] for x in split["samples"]}
        for f in split["folds"]:
            labels = {cls[i] for i in f["test"]}
            self.assertEqual(labels, {"benign", "malignant", "normal"})

    def test_verify_detects_changed_dataset(self):
        split = self._split()
        samples = discover_samples(self.busi)
        verify_split(split, samples)
        parts = select_fold(split, 1, samples)
        self.assertEqual(sum(len(v) for v in parts.values()), len(samples))
        with self.assertRaises(ValueError):
            verify_split(split, samples[:-1])
        samples[0].mask_paths = samples[0].mask_paths + ["extra_mask.png"]
        with self.assertRaises(ValueError):
            verify_split(split, samples)

    def test_cli_round_trip_and_refuses_overwrite(self):
        from protocol_v2.splits import main
        out = os.path.join(self.tmp, "splits", "s.json")
        main(["--data_dir", self.busi, "--out", out, "--n_folds", "3", "--n_inner", "4"])
        self.assertEqual(len(load_split(out)["folds"]), 3)
        with self.assertRaises(SystemExit):
            main(["--data_dir", self.busi, "--out", out])


# ----------------------------------------------------------------------------- data
class TestData(_TmpData):
    def test_mask_union_is_binary_or(self):
        by_id = {x.sample_id: x for x in discover_samples(self.busi)}
        s = by_id[self.info["multi_mask"][0]]
        with Image.open(s.image_path) as im:
            hw = (im.height, im.width)
        union = load_mask_union(s.mask_paths, hw)
        single = [load_mask_union([p], hw) for p in s.mask_paths]
        self.assertTrue(set(np.unique(union)) <= {0, 1})
        np.testing.assert_array_equal(union, np.maximum(*single))
        self.assertGreater(union.sum(), max(m.sum() for m in single))

    def test_train_and_eval_items(self):
        samples = discover_samples(self.busi)
        tr, ev = get_transforms(64)
        img, mask = TrainDataset(samples, tr)[0]
        self.assertEqual(tuple(img.shape), (3, 64, 64))
        self.assertEqual(mask.dtype, torch.long)
        self.assertLessEqual(int(mask.max()), 1)
        item = EvalDataset(samples, ev)[0]
        with Image.open(samples[0].image_path) as im:
            self.assertEqual(item["mask"].shape, (im.height, im.width))   # native resolution
        self.assertEqual(tuple(item["image"].shape), (3, 64, 64))


# ----------------------------------------------------------------------------- metrics
class TestMetrics(unittest.TestCase):
    def test_known_values(self):
        gt = np.zeros((10, 10), bool); gt[2:6, 2:6] = True              # 16 px
        pr = np.zeros((10, 10), bool); pr[2:6, 2:4] = True              # 8 px, all inside
        m = per_image_metrics(pr, gt)
        self.assertAlmostEqual(m["dice"], 2 * 8 / (16 + 8))
        self.assertAlmostEqual(m["iou"], 8 / 16)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertEqual(m["tp"] + m["fp"] + m["fn"] + m["tn"], 100)

    def test_empty_cases(self):
        z = np.zeros((5, 5), bool)
        one = z.copy(); one[0, 0] = True
        both = per_image_metrics(z, z)
        self.assertEqual((both["dice"], both["iou"]), (1.0, 1.0))
        self.assertTrue(np.isnan(both["hd95"]) and np.isnan(both["recall"]))
        fp_img = per_image_metrics(one, z)
        self.assertEqual((fp_img["dice"], fp_img["false_positive_image"]), (0.0, 1.0))
        miss = per_image_metrics(z, one)
        self.assertEqual((miss["dice"], miss["detected"]), (0.0, 0.0))

    def test_hd95_shift(self):
        gt = np.zeros((40, 40), bool); gt[10:20, 10:20] = True
        self.assertEqual(hd95(gt, gt), 0.0)
        self.assertAlmostEqual(hd95(np.roll(gt, 3, axis=1), gt), 3.0)

    def test_summary_pooled_matches_manual(self):
        rng = np.random.default_rng(0)
        recs, tot = [], np.zeros(4, int)
        for _ in range(5):
            gt, pr = rng.random((20, 20)) > 0.7, rng.random((20, 20)) > 0.6
            r = per_image_metrics(pr, gt, compute_hd95=False)
            recs.append(r)
            tot += [r["tp"], r["fp"], r["fn"], r["tn"]]
        s = summarize(recs)
        tp, fp, fn, tn = tot
        self.assertAlmostEqual(s["pooled_fg_iou"], tp / (tp + fp + fn))
        self.assertAlmostEqual(s["pooled_fg_dice"], 2 * tp / (2 * tp + fp + fn))
        self.assertAlmostEqual(s["img_dice_all"], np.mean([r["dice"] for r in recs]))
        self.assertAlmostEqual(pooled_metrics(*tot)["pixel_accuracy"], (tp + tn) / tot.sum())


# ----------------------------------------------------------------------------- evaluation
class _ConstantModel(nn.Module):
    """Predicts foreground everywhere (forward only; nothing is trained)."""
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, _, h, w = x.shape
        logits = torch.zeros(b, 2, h, w)
        logits[:, 1] = 1.0
        return logits + self.dummy


class TestEvaluate(_TmpData):
    def test_native_resolution_scoring(self):
        samples = discover_samples(self.busbra)
        loader = make_eval_loader(samples, 32, batch_size=4, num_workers=0)
        summary, recs = evaluate(_ConstantModel(), loader, torch.device("cpu"), use_amp=False)
        self.assertEqual(len(recs), len(samples))
        for r, s in zip(recs, samples):
            with Image.open(s.image_path) as im:
                self.assertEqual(r["tp"] + r["fp"] + r["fn"] + r["tn"], im.width * im.height)
            self.assertEqual(r["recall"], 1.0)
        self.assertEqual(summary["detection_rate"], 1.0)


# ----------------------------------------------------------------------------- config + models
class TestConfigs(unittest.TestCase):
    CFG_DIR = os.path.join(ROOT, "configs", "protocol_v2")

    def test_all_configs_resolve(self):
        for name in ("swin_vanilla", "swin_standard_moe", "unet", "attention_unet",
                     "resnet50_unet", "resnet50_unet_scratch"):
            cfg = load_config(os.path.join(self.CFG_DIR, f"{name}.yaml"))
            self.assertEqual(cfg["training"]["learning_rate"], 1e-4)
            self.assertEqual(cfg["training"]["selection_metric"], "img_dice_lesion")   # v2.1
            self.assertNotIn("num_classes", cfg["model"])
            self.assertEqual(cfg["experiment"], name)


    def test_overrides_as_used_by_kaggle_notebook(self):
        cfg = load_config(os.path.join(self.CFG_DIR, "unet.yaml"))
        out = apply_overrides(cfg, [
            "data.busi_dir='/kaggle/input/x y/Dataset_BUSI_with_GT'",
            "data.split_file='/kaggle/working/splits/busi_5fold_v1.json'",
            "external=[{name: busbra, data_dir: '/kaggle/working/data/busbra'}]",
        ])
        self.assertEqual(out["data"]["busi_dir"], "/kaggle/input/x y/Dataset_BUSI_with_GT")
        self.assertEqual(out["external"], [{"name": "busbra", "data_dir": "/kaggle/working/data/busbra"}])
        self.assertEqual(out["data"]["img_size"], 224)
        self.assertEqual(cfg["data"]["busi_dir"], "data/busi_raw")      # original untouched
        with self.assertRaises(ValueError):
            apply_overrides(cfg, ["no_equals_sign"])


class TestModels(unittest.TestCase):
    """Forward pass only, random weights, no optimiser. Expected counts = legacy 3-class
    counts minus the one removed output channel of the final layer."""
    EXPECTED = {
        "unet": 31_037_763 - 65,              # 1x1 conv 64 -> 1 channel removed
        "attention_unet": 31_389_295 - 65,
        "resnet50_unet": 32_521_011 - 17,     # 1x1 conv 16 -> 1 channel removed
        "swin_vanilla": 29_290_365 - 257,     # 1x1 conv 256 -> 1 channel removed
        "swin_standard_moe": 81_148_989 - 257,
    }

    def test_two_class_outputs_and_parameter_counts(self):
        from protocol_v2.models import build_model, count_parameters
        moe = {"num_experts": 4, "top_k": 2, "noisy_gating": True,
               "balance_loss_coef": 0.01, "warm_init": True}
        x = torch.randn(1, 3, 224, 224)
        for arch, expected in self.EXPECTED.items():
            with self.subTest(arch=arch):
                model = build_model({"architecture": arch, "pretrained": False}, moe).eval()
                with torch.no_grad():
                    y = model(x)
                self.assertEqual(tuple(y.shape), (1, 2, 224, 224))
                self.assertEqual(count_parameters(model)[0], expected)

    def test_rejects_three_classes(self):
        from protocol_v2.models import build_model
        with self.assertRaises(ValueError):
            build_model({"architecture": "unet", "num_classes": 3})


if __name__ == "__main__":
    unittest.main()
