"""No network, model weights, real scans or CUDA needed."""

import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sam_research import remote_gpu as gpu
from sam_research import remote_results as results
from sam_research import report, stats
from sam_research.evaluation import image_record


def row(i, patient, fold=0, missed=False):
    gt = np.ones((6, 7), bool)
    pred = np.zeros_like(gt) if missed else gt.copy()
    return dict(image_record(pred, gt), id=i, patient_id=patient, generator_fold=fold)


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    report.write_rows(rows, str(path))


class RemoteTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def test_incomplete_swin_is_not_silently_retrained(self):
        with self.assertRaisesRegex(ValueError, "Missing Swin"):
            gpu.recovered_folders(self.dir)

    def test_weights_and_split(self):
        self.assertEqual(gpu.digest(gpu.SPLIT), gpu.SPLIT_SHA)
        with self.assertRaisesRegex(ValueError, "Missing"):
            gpu.config_for("medsam_vit_b", self.dir, False)
        (self.dir / "sam_vit_h_4b8939.pth").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "differs"):
            gpu.config_for("sam_vit_h", self.dir, False)

    def test_bad_cases(self):
        p = self.dir / "bus_data.csv"
        for value in ["ID,Case\na,\n", "ID,Case\na,1\na,1\n"]:
            p.write_text(value)
            with self.assertRaisesRegex(ValueError, "Case"):
                gpu.prepare_busbra(self.dir, self.dir / "flat")

    def test_score_validations(self):
        p = self.dir / "rows.csv"
        r = row("scan1", "abc")
        save(p, [r, r])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            results.checked_rows(p, {"scan1": "abc"})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            stats._read(p)
        save(p, [r])
        with self.assertRaisesRegex(ValueError, "case"):
            results.checked_rows(p, {"scan1": "other"})
        with self.assertRaisesRegex(ValueError, "fold"):
            results.checked_rows(p, {"scan1": "abc"}, {"scan1": 1})
        save(p, [dict(r, dice=0.73)])
        with self.assertRaisesRegex(ValueError, "Dice"):
            results.checked_rows(p, {"scan1": "abc"})

    def test_pairing_is_image_and_case_aware(self):
        g = {i: row(i, case) for i, case in [("a", "p"), ("b", "p"), ("c", "q")]}
        s = dict(g, a=row("a", "p", missed=True), b=row("b", "p", missed=True))
        d = results.paired_summary(s, g)
        self.assertAlmostEqual(d["mean_delta_pp"], -200 / 3)
        self.assertAlmostEqual(d["case_mean_delta_pp"], -50)
        self.assertEqual((d["better"], d["worse"], d["tied"]), (0, 2, 1))

    def test_missing_comparisons_preserve_four_slots(self):
        g = self.dir / "generator"
        save(g / "busbra/fold0_generator_per_image.csv", [row("a", "p")])
        save(self.dir / "sam_vit_h/predicted/busbra/genfold0_margin05/per_image.csv", [row("a", "p")])
        save(g / "busbra/fold1_generator_per_image.csv", [row("a", "p", 1)])
        save(self.dir / "sam_vit_h/predicted/busbra/genfold1_margin05/per_image.csv", [row("a", "p", 1)])
        with patch.object(
            stats, "paired_cluster_bootstrap", return_value={"mean_diff": 0.01, "p_two_sided": 0.02}
        ):
            table = stats.analyse(self.dir, g, folds=range(2))
        self.assertAlmostEqual(table[0]["p_holm"], 0.08)
        self.assertEqual(len(table), 4)
        self.assertNotIn("p_holm", table[1])

    def test_bundle_rejects_incomplete_jobs_and_omits_private_material(self):
        manifest = {"mode": "smoke", "source": "retrained", "models": ["sam_vit_h"]}
        folds = {f"raw_scan{k}": k for k in range(5)}
        cases = {"busi": {i: i for i in folds}, "busbra": {"raw_scan_x": "raw_case"}}
        tasks = list(gpu.tasks_for(manifest["models"], False, False))
        rows = [row(i, i, k) for i, k in folds.items()]
        for k in range(5):
            for ds in cases:
                save(
                    self.dir / "generator" / ds / f"fold{k}_generator_per_image.csv",
                    [rows[k]] if ds == "busi" else [row("raw_scan_x", "raw_case", k)],
                )
        for name, mode, ds in tasks:
            d = self.dir / "runs" / name / mode / ds
            if ds == "busi":
                save(d / "margin05/per_image.csv", rows)
            else:
                for k in range(5):
                    save(d / f"genfold{k}_margin05/per_image.csv", [row("raw_scan_x", "raw_case", k)])
            (d / "run_metadata.json").write_text(
                json.dumps(
                    {
                        "n_images": len(cases[ds]),
                        "timing_s": {"total": 3},
                        "peak_gpu_mem_mb": 30,
                        "data_dir": "/private/secret",
                    }
                )
            )
        (self.dir / "secret.png").write_bytes(b"private")
        out = results.finish(self.dir, manifest, cases, folds, tasks)
        with zipfile.ZipFile(out) as z:
            self.assertNotIn("primary_exp3_vs_generator.json", z.namelist())
            for name in z.namelist():
                self.assertTrue(name.endswith((".csv", ".json")))
                payload = z.read(name)
                for label in (b"raw_scan", b"raw_case", b"/private/secret"):
                    self.assertNotIn(label, payload)
            parsed = list(csv.DictReader(z.read("paired_busbra_swin_0.csv").decode().splitlines()))
            self.assertEqual(len(parsed), 1)
        (self.dir / "runs/sam_vit_h/predicted/busbra/genfold3_margin05/per_image.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            results.finish(self.dir, manifest, cases, folds, tasks)

    def test_sam3_secondary_oracle_excludes_only_normals(self):
        cases = {"lesion": "a", "normal": "b"}
        for m in ("00", "05", "10", "20"):
            save(self.dir / f"margin{m}/per_image.csv", [row("lesion", "a"), row("normal", "b")])
            save(self.dir / f"margin{m}_top1_any_score/per_image.csv", [row("lesion", "a")])
        results.validate_side_outputs(self.dir, "sam3", "oracle", cases, {"lesion"})
        (self.dir / "margin20/per_image.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            results.validate_side_outputs(self.dir, "sam3", "oracle", cases, {"lesion"})

    def test_recovery_checks_metadata_and_smoke_flag(self):
        import yaml

        cfg = {
            "run": {"fold": 1, "seed": 42},
            "model": {"architecture": "swin_vanilla"},
            "data": {"img_size": 224},
            "training": {"selection_metric": "img_dice_lesion"},
        }
        (self.dir / "config_resolved.yaml").write_text(yaml.safe_dump(cfg))
        with self.assertRaisesRegex(ValueError, "Wrong fold"):
            gpu.validate_fold(self.dir, 0)
        meta = {
            "split_sha256": gpu.SPLIT_SHA,
            "fold": 1,
            "seed": 42,
            "architecture": "swin_vanilla",
            "smoke_test": True,
        }
        (self.dir / "run_metadata.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "metadata"):
            gpu.validate_fold(self.dir, 1)
        self.assertEqual(gpu.validate_fold(self.dir, 1, smoke=True)[1]["seed"], 42)
