"""Strict coverage checks and an allowlisted return bundle for remote Experiment 3."""

import csv
import hashlib
import json
import math
import os
import secrets
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

from sam_research import report, stats
from sam_research.evaluation import flat_summary, summarize_records
from sam_research.run import DEFAULT_TEXT_PROMPTS, ORACLE_MARGINS, margin_tag

CONTROLS = ("boxfill_box", "boxfill_ellipse")
FOLDS = range(5)
DATASETS = ("busi", "busbra")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def checked_rows(path, cases, folds=None):
    """Check actual coverage against inputs, not just equality between output files."""
    rows = report.load_records(str(path))
    by_id = {r["id"]: r for r in rows}
    require(
        len(by_id) == len(rows) and by_id.keys() == cases.keys() and rows,
        f"{path}: missing, unexpected or duplicate image IDs",
    )
    for key, r in by_id.items():
        require(r["patient_id"] == cases[key] and cases[key].strip(), f"{path}: invalid case mapping")
        if folds is not None:
            require(int(r["generator_fold"]) == folds[key], f"{path}: wrong generator fold")
        tp, fp, fn, tn = (r[k] for k in ("tp", "fp", "fn", "tn"))
        require(
            min(tp, fp, fn, tn) >= 0
            and tp + fp + fn + tn > 0
            and tp + fn == r["gt_area"]
            and tp + fp == r["pred_area"],
            f"{path}: bad counts",
        )
        den = 2 * tp + fp + fn
        expected = 2 * tp / den if den else 1.0
        require(math.isclose(expected, r["dice"], abs_tol=1e-12, rel_tol=0), f"{path}: Dice mismatch")
    return by_id


def paired_summary(pred, base):
    require(pred.keys() == base.keys(), "Unpaired records")
    diffs = []
    cases = defaultdict(list)
    for i, row in pred.items():
        ref = base[i]
        require(
            row["patient_id"] == ref["patient_id"]
            and row["gt_area"] == ref["gt_area"]
            and row["tn"] + row["fp"] == ref["tn"] + ref["fp"],
            "Reference masks differ",
        )
        if row["gt_area"]:
            d = row["dice"] - ref["dice"]
            diffs.append(d)
            cases[row["patient_id"]].append(d)
    require(diffs, "Missing lesion images")
    return {
        "mean_delta_pp": 100 * statistics.mean(diffs),
        "case_mean_delta_pp": 100 * statistics.mean(map(statistics.mean, cases.values())),
        "better": sum(d > 0 for d in diffs),
        "worse": sum(d < 0 for d in diffs),
        "tied": diffs.count(0.0),
        "n_lesion": len(diffs),
    }


def _aliases(root):
    # Private, random per-run key. Never serialize this key into the returned archive.
    path = root / ".alias_key"
    if not path.exists():
        with path.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(secrets.token_bytes(32))
    key = path.read_bytes()

    def alias(ds, kind, value):
        return hashlib.blake2b(f"{ds}/{kind}/{value}".encode(), key=key, digest_size=12).hexdigest()

    return alias


def validate_side_outputs(folder, model, condition, cases, lesion_ids):
    if condition == "oracle":
        variants = {margin_tag(m) for m in ORACLE_MARGINS}
        if model == "sam3":
            variants.update({tag + "_top1_any_score" for tag in variants})
    elif model == "sam3":
        variants = {
            "text_" + t.replace(" ", "_") + suffix
            for t in DEFAULT_TEXT_PROMPTS
            for suffix in ("_union", "_top1")
        }
    else:
        variants = {"amg_rule_r1"}
    for tag in variants:
        # The SAM 3 secondary analysis has no row when there is no oracle box.
        expected = {k: cases[k] for k in lesion_ids} if tag.endswith("_top1_any_score") else cases
        checked_rows(folder / tag / "per_image.csv", expected)


def training_history(root, generators):
    """Export only numeric columns and verify first-maximum checkpoint selection."""
    history = []
    for gen in generators:
        k = gen["fold"]
        path = root / "replacement" / "swin_vanilla" / f"fold{k}_seed42" / "history.csv"
        fields = (
            "lr",
            "train_seg_loss",
            "val_img_dice_all",
            "val_img_dice_lesion",
            "val_empty_image_fp_rate",
        )
        with path.open(newline="", encoding="utf-8") as f:
            rows = [
                {"fold": k, "epoch": int(r["epoch"]), **{key: float(r[key]) for key in fields}}
                for r in csv.DictReader(f)
            ]
        require(
            rows and [r["epoch"] for r in rows] == list(range(1, len(rows) + 1)),
            f"Missing or unordered training epochs in fold {k}",
        )
        require(all(math.isfinite(r["val_img_dice_lesion"]) for r in rows), "Nonfinite selection score")
        best = max(rows, key=lambda r: r["val_img_dice_lesion"])["epoch"]
        require(best == gen["best_epoch"], f"Wrong validation checkpoint in fold {k}")
        history.extend({**r, "best_epoch": int(r["epoch"] == best)} for r in rows)
    return history


def finish(root, manifest, cases, busi_folds, tasks):
    """Build a fresh ZIP only after validating ALL requested rows, including controls."""
    import tempfile

    from sam_research.cohort_comparison import comparison, write_comparison

    comparisons, sensitivity = [], []
    flagged = defaultdict(set)
    if "releases" in manifest:
        require(
            set(cases) == set(manifest["releases"]) == {"busi", "busbra", "breast", "bus_uclm"},
            "Missing cohort",
        )
        for ds, _, key in json.loads((root / "private_overlap_candidates.json").read_text()):
            if key in cases[ds]:
                flagged[ds].add(cases[ds][key])

    alias = _aliases(root)
    scores, deltas, timing = [], [], []
    lesions = {}
    models = [*CONTROLS, *manifest["models"]]
    generator = root / "generator"
    runs = root / "runs"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp)

        def record(dataset, model, fold, rows):
            values = list(rows.values())
            summary = flat_summary(summarize_records(values))
            scores.append(dict(dataset=dataset, model=model, fold=fold, **summary))
            safe = []
            for row in values:
                fields = report.NUM | {
                    "n_pred_boxes",
                    "n_gt_boxes",
                    "box_best_iou_mean",
                    "box_hit_iou50",
                    "box_fp_boxes",
                    "n_prompts",
                    "n_ignored_components",
                }
                item = {k: row[k] for k in sorted(fields) if k in row}
                item.update(
                    image=alias(dataset, "image", row["id"]),
                    case=alias(dataset, "case", row["patient_id"]),
                    generator_fold=row["generator_fold"],
                    overlap_flagged_case=int(row["patient_id"] in flagged[dataset]),
                )
                safe.append(item)
            # Stable ordering by pseudonym, separate from source dataset order.
            report.write_rows(
                sorted(safe, key=lambda r: r["image"]), str(out / f"paired_{dataset}_{model}_{fold}.csv")
            )

        for ds in cases:
            gen = {}
            paired = defaultdict(list)
            for k in FOLDS:
                subset = {i: v for i, v in cases[ds].items() if ds != "busi" or busi_folds[i] == k}
                path = generator / ds / f"fold{k}_generator_per_image.csv"
                g = checked_rows(path, subset, dict.fromkeys(subset, k))
                if ds == "busi":
                    gen.setdefault("oof", {}).update(g)
                else:
                    gen[k] = g
            for fold, base in gen.items():
                require(base.keys() == cases[ds].keys(), "Incomplete generator coverage")
                if ds == "busbra":
                    require(all(r["gt_area"] > 0 for r in base.values()), "Unexpected empty BUS-BRA target")
                elif manifest["mode"] == "full":
                    n = sum(r["gt_area"] > 0 for r in base.values())
                    counts = {"busi": (647, 780), "breast": (252, 256), "bus_uclm": (260, 670)}
                    require((n, len(base)) == counts[ds], f"Unexpected {ds} lesion or normal count")
                ids = {i for i, row in base.items() if row["gt_area"]}
                require(lesions.setdefault(ds, ids) == ids, "Fold ground truth disagrees")
                record(ds, "swin", fold, base)
                paired["swin"].append((base, base))
                variant = "margin05" if ds == "busi" else f"genfold{fold}_margin05"
                folds = busi_folds if ds == "busi" else dict.fromkeys(base, fold)
                for name in models:
                    path = runs / name / "predicted" / ds / variant / "per_image.csv"
                    rows = checked_rows(path, cases[ds], folds)
                    record(ds, name, fold, rows)
                    paired[name].append((rows, base))
                    refs = {"swin": base}
                    if name not in CONTROLS:
                        refs.update({control: paired[control][-1][0] for control in CONTROLS})
                    for ref_name, ref in refs.items():
                        deltas.append(
                            dict(
                                dataset=ds,
                                model=name,
                                fold=fold,
                                reference=ref_name,
                                **paired_summary(rows, ref),
                            )
                        )

            if "releases" in manifest:
                for method, pairs in paired.items():
                    full = manifest["mode"] == "full"
                    comparisons.append(comparison(ds, method, pairs, full))
                    if flagged[ds] and full:
                        sensitivity.append(comparison(ds, method, pairs, full, flagged[ds]))
        if comparisons:
            write_comparison(out, manifest, comparisons, sensitivity)
            if manifest["source"] == "retrained" and "generators" in manifest:
                report.write_rows(
                    training_history(root, manifest["generators"]), str(out / "training_history.csv")
                )

        for model, condition, ds in tasks:
            folder = runs / model / condition / ds
            meta = json.loads((folder / "run_metadata.json").read_text())
            require(meta["n_images"] == len(cases[ds]), f"Wrong coverage in {folder}")
            timing.append(
                {
                    "dataset": ds,
                    "model": model,
                    "condition": condition,
                    "seconds": meta["timing_s"]["total"],
                    "peak_allocated_mb": meta["peak_gpu_mem_mb"],
                }
            )
            if condition != "predicted":
                validate_side_outputs(folder, model, condition, cases[ds], lesions[ds])

        # The legacy report also writes unredacted failure IDs. Keep those files private.
        details = root / "private_tables"
        details.mkdir(exist_ok=True)
        report.collect(str(runs), str(details))
        for prefix, cond in (("exp1_oracle", "oracle"), ("exp2_automatic", "auto")):
            for ds in cases:
                if any(c == cond and d == ds for _, c, d in tasks):
                    path = details / f"{prefix}_{ds}.csv"
                    (out / path.name).write_bytes(path.read_bytes())

        report.write_rows(scores, str(out / "scores.csv"))
        report.write_rows(deltas, str(out / "paired_changes.csv"))
        report.write_rows(timing, str(out / "timing.csv"))
        if manifest["mode"] == "full":
            result = stats.analyse(str(runs), str(generator))
            done = {r["model"] for r in result if r["status"] == "ok"}
            require(done == set(manifest["models"]), "Missing or unexpected primary analysis arm")
            write_json(out / "primary_exp3_vs_generator.json", result)
        write_json(out / "manifest.json", manifest)
        if comparisons:
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
            write_json(out / "checksums.json", hashes)
        archive = root / f"RETURN_{manifest['mode']}_{manifest['source']}.zip"
        staged = archive.with_suffix(".partial")
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                z.write(p, p.name)
        with zipfile.ZipFile(staged) as z:
            require(z.testzip() is None, "ZIP integrity check failed")
        staged.replace(archive)
    return archive
