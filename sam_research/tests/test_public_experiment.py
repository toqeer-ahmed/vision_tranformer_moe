"""Offline invariants for the public-cohort notebook."""

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from protocol_v2.files import Sample
from sam_research import public_data, public_split
from sam_research.cohort_comparison import comparison
from sam_research.evaluation import image_record
from sam_research.remote_gpu import SPLIT, tasks_for
from sam_research.remote_results import training_history
from sam_research.tests.test_remote_gpu import row


class PublicTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_sha256_without_newer_python_helper(self):
        data = b"ultrasound" * 200000
        path = self.root / "example.bin"
        path.write_bytes(data)
        self.assertEqual(public_data.sha256(path), hashlib.sha256(data).hexdigest())

    def test_training_history_checks_first_best(self):
        folder = self.root / "replacement/swin_vanilla/fold0_seed42"
        folder.mkdir(parents=True)
        (folder / "history.csv").write_text(
            "epoch,lr,train_seg_loss,val_img_dice_all,val_img_dice_lesion,val_empty_image_fp_rate,private\n"
            "1,.001,.2,.3,.4,nan,private\n2,.001,.1,.5,.4,.6,private\n"
        )
        rows = training_history(self.root, [{"fold": 0, "best_epoch": 1}])
        self.assertEqual([r["best_epoch"] for r in rows], [1, 0])
        self.assertNotIn("private", rows[0])
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            training_history(self.root, [{"fold": 0, "best_epoch": 2}])

    def test_masks(self):
        mask = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 0]]], dtype=np.uint8)
        np.testing.assert_array_equal(public_data.uclm_mask(mask), [[255, 255, 0]])
        for color in [(255, 255, 0), (0, 0, 1), (1, 0, 0)]:
            mask[0, 0] = color
            with self.assertRaises(ValueError):
                public_data.uclm_mask(mask)

    def test_release_folders_and_bad_members(self):
        self.assertEqual(public_data.select("busbra", "a/Images/bus_1.png"), "images/bus_1.png")
        self.assertIsNone(public_data.select("busbra", "a/BIRADS/4/bus_1.png"))
        self.assertIsNone(public_data.select("bus_uclm", "a/normal/a.png"))
        for key in ["/images/b.png", "../images/a.png", r"temp\..\images\a.png"]:
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                public_data.select("busbra", key)
        archive = self.root / "bad.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("one/Images/image.png", b"one")
            z.writestr("two/images/image.png", b"two")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            public_data.unpack("busbra", archive, self.root / "out")

    def test_cache_checks_payload_and_falls_back(self):
        payload = b"test"
        expected = hashlib.sha256(
            ("benign/a.png:" + hashlib.sha256(payload).hexdigest() + "\n").encode()
        ).hexdigest()

        def fake_fetch(url, dest):
            with zipfile.ZipFile(dest, "w") as z:
                z.writestr("wrapper/benign/a.png", payload if url == "second" else b"changed")

        with (
            patch.dict(public_data.EXPECTED, busi=expected),
            patch.dict(public_data.URLS, busi=("first", "second")),
            patch.object(public_data, "download", side_effect=fake_fetch) as get,
            patch("time.sleep"),
        ):
            info = public_data.fetch("busi", self.root, self.root / "fresh")
            self.assertEqual(info["url"], "second")
            self.assertEqual(info, public_data.fetch("busi", self.root, self.root / "again", False))
            self.assertEqual(get.call_count, 2)
            (self.root / "busi-1.zip").write_bytes(b"truncated")
            with self.assertRaisesRegex(RuntimeError, "No verified"):
                public_data.fetch("busi", self.root, self.root / "never", False)
            self.assertFalse((self.root / "never").exists())

    def test_group_rules_and_fold_coverage(self):
        self.assertEqual(public_split.components(4, [(2, 3), (0, 2)]), [0, 1, 0, 0])
        sig = [b"x", b"y", b"z"]
        x = (sig, [0, 63, 2**64 - 1], np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]))
        self.assertEqual(list(public_split.candidate_pairs(x, x, True)), [(0, 1), (0, 2)])
        fold = dict(train=["a"], val=["b"], test=["c"])
        with self.assertRaisesRegex(ValueError, "leakage"):
            public_split.validate([fold], {"a": 0, "b": 1, "c": 0})
        with self.assertRaisesRegex(ValueError, "rotation"):
            public_split.validate([fold], {"a": 0, "b": 1, "c": 2})

    def test_frozen_index_and_task_plan(self):
        v1 = json.loads(SPLIT.read_text())
        index = json.loads(public_split.INDEX.read_text())
        self.assertEqual(v1["file_list_sha256"], index["file_list_sha256"])
        samples = [Sample(s["id"], "unused") for s in v1["samples"]]
        with patch.object(public_split, "file_list_sha256", return_value=index["file_list_sha256"]):
            folds = public_split.frozen_folds(samples)
        public_split.validate(folds, {s.sample_id: i for i, s in enumerate(samples)})
        self.assertEqual([len(f["test"]) for f in folds], [156] * 5)
        tasks = list(tasks_for(["medsam_vit_b"], True, True, tuple(public_data.URLS)))
        self.assertEqual(len(set(tasks)), 24)
        self.assertIn(("medsam_vit_b", "predicted", "breast"), tasks)
        self.assertNotIn(("medsam_vit_b", "auto", "bus_uclm"), tasks)

    def test_no_pseudoreplication_or_normal_dice_inflation(self):
        base = {i: row(i, case) for i, case in [("a", "x"), ("b", "x"), ("c", "y")]}
        empty = np.zeros((12, 12), bool)
        one = empty.copy()
        one[0, 0] = True
        base["d"] = dict(image_record(empty, empty), patient_id="z")
        pred = dict(
            base,
            a=row("a", "x", missed=True),
            b=row("b", "x", missed=True),
            d=dict(image_record(one, empty), patient_id="z"),
        )
        rows = [(pred, base), (base, base)] * 2
        c = comparison("bus_uclm", "medsam_vit_b", rows)
        self.assertEqual((c["images"], c["lesion_n"], c["case_dice_n"]), (4, 3, 2))
        self.assertAlmostEqual(c["dice_change_pp"], -100 / 3)
        self.assertAlmostEqual(c["case_dice_change_pp"], -25)
        self.assertEqual((c["normal_fp_pct"], c["normal_fp_gt1pct_pct"]), (50, 0))
        self.assertIsNone(c["case_dice_change_lo_pp"])
        self.assertEqual(comparison("bus_uclm", "sam", rows, omit={"x"})["images"], 2)
        self.assertIsNone(comparison("busi", "sam", rows)["case_dice_n"])
