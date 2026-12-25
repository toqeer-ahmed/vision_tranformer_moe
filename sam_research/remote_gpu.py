"""Linux GPU runner for the remote notebook. One process per SAM arm and dataset."""

import argparse
import csv
import gc
import hashlib
import http.client
import importlib.metadata as packages
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import torch
import yaml

from protocol_v2 import train
from protocol_v2.files import discover_samples
from protocol_v2.provenance import environment_info, git_info
from protocol_v2.splits import load_split, verify_split
from sam_research import box_generator, stats
from sam_research.remote_results import (
    CONTROLS,
    DATASETS,
    FOLDS,
    finish,
    require,
    write_json,
)

REPO = Path(__file__).resolve().parents[1]
SPLIT = REPO / "splits/busi_5fold_v1.json"
SPLIT_SHA = "2d434d7b91d63520853595b61830d924d4f132cbf93ad502de6e4fcdbefd05a1"
CFG = REPO / "sam_research/configs/models"
PILOT = REPO / "sam_research/results/kaggle_pilot_2026-12-13"
BASE = REPO / "configs/protocol_v2/swin_vanilla.yaml"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def files_digest(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(f"{p.name}:{digest(p)}\n".encode())
    return h.hexdigest()


def prepare_busbra(source, target):
    """Normalize nested BUS-BRA layouts without copying or changing any source file."""
    require(source.is_dir(), f"Missing BUS-BRA directory: {source}")
    candidates = list(source.rglob("bus_data.csv"))
    require(len(candidates) == 1, "Point BUS-BRA to a single release with bus_data.csv")
    meta = candidates[0]
    with meta.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    cases = {row["ID"]: row["Case"].strip() for row in rows}
    require(
        bool(rows)
        and len(cases) == len(rows)
        and all(v and v.lower() not in {"nan", "none", "null"} for v in cases.values()),
        "Duplicate IDs or missing Case",
    )
    for name in ("images", "masks"):
        (target / name).mkdir(parents=True)
    for p in sorted(source.rglob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
            continue
        sub = "images" if p.name.startswith("bus_") else "masks" if p.name.startswith("mask_") else None
        if sub:
            link = target / sub / p.name
            if link.exists():
                require(digest(link) == digest(p), f"Conflicting files for {p.name}")
            else:
                link.symlink_to(p.resolve())
    # Normalize a possible UTF-8 BOM and whitespace before the existing loader reads it.
    with (target / "bus_data.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**row, "Case": cases[row["ID"]]} for row in rows)
    require(
        {s.sample_id for s in discover_samples(target)} == cases.keys(),
        "BUS-BRA file IDs and bus_data.csv ID column disagree",
    )
    return cases


def datasets(busi, busbra, layout, smoke):
    require(digest(SPLIT) == SPLIT_SHA, "Frozen v1 split hash mismatch")
    split = load_split(SPLIT)
    samples = discover_samples(busi)
    verify_split(split, samples)
    require(
        len(samples) == 780 and sum(len(s.mask_paths) for s in samples) == 798,
        "Expected BUSI with 780 images and 798 masks",
    )
    case_map = prepare_busbra(busbra, layout)
    require(
        len(case_map) == 1875 and len(set(case_map.values())) == 1064,
        "Expected 1875 BUS-BRA images from 1064 cases",
    )
    external = discover_samples(layout)
    folds = {i: f["fold"] for f in split["folds"] for i in f["test"]}
    require(len(folds) == 780 and set(folds.values()) == set(FOLDS), "BUSI coverage mismatch")
    fingerprint = files_digest(Path(p) for s in samples + external for p in (s.image_path, *s.mask_paths))
    if smoke:
        # One held-out example of each BUSI class per generator, and five external images.
        samples = [
            next(s for s in samples if folds[s.sample_id] == k and s.label == label)
            for k in FOLDS
            for label in ("benign", "malignant", "normal")
        ]
        external = external[::375]
    cases = {
        "busi": {s.sample_id: s.sample_id for s in samples},
        "busbra": {s.sample_id: case_map[s.sample_id] for s in external},
    }
    return {"busi": samples, "busbra": external}, cases, folds, fingerprint


MEDSAM_SHA = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
MEDSAM_URL = "https://zenodo.org/records/10689643/files/medsam_vit_b.pth?download=1"
MEDSAM_MIRROR = "https://api.kaggle.com/v1/datasets/download/vinuchandrang/medsam-weights"


def fetch_weights(model, urls, dest, expected_sha):
    # Checkpoint bytes must match before torch or a model library can see the path.
    errors = []
    for url in urls:
        print("Fetching weights:", model, url, flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
                tmp = Path(folder) / "download"
                with urllib.request.urlopen(url, timeout=150) as stream, tmp.open("wb") as f:
                    require(stream.geturl().startswith("https://"), "Insecure redirect")
                    for block in iter(lambda: stream.read(2**20), b""):
                        require(f.tell() + len(block) < 3 * 2**30, "Oversized download")
                        f.write(block)
                if url == MEDSAM_MIRROR:
                    member = "medsam_vit_b.pth"
                    with zipfile.ZipFile(tmp) as z:
                        require(z.getinfo(member).file_size == 375049145, "Unexpected MedSAM mirror")
                        with z.open(member) as src, (Path(folder) / member).open("wb") as out:
                            shutil.copyfileobj(src, out)
                    tmp = Path(folder) / member
                require(digest(tmp) == expected_sha, "Checkpoint SHA-256 mismatch")
                tmp.replace(dest)
                return
        except (OSError, http.client.HTTPException, ValueError, zipfile.BadZipFile, KeyError) as e:
            errors.append(str(e))
    raise RuntimeError(f"Cannot obtain verified weights for {model}. Check access and rerun. {errors}")


SWIN_REVISION = "d00d478bfaf1f417d34a1186673ad4b4be264c51"
SWIN_FILES = {
    "config.json": "b99b2d1d80b05ff592979047b4a34fb459dd53b82c8036bae1c2a9d1ea2c5ed3",
    "model.safetensors": "a941acf68a76b365d67738d6c6dce4f0db3ea5224b7cff856d3f8f3753502d29",
}


def swin_init(cache, download):
    target = cache / "swin-t"
    target.mkdir(exist_ok=True)
    base = "https://huggingface.co/microsoft/swin-tiny-patch4-window7-224/resolve/"
    for name, checksum in SWIN_FILES.items():
        dest = target / name
        if not dest.exists() and download:
            fetch_weights(
                "swin", [base + rev + "/" + name for rev in (SWIN_REVISION, "main")], dest, checksum
            )
        require(dest.is_file() and digest(dest) == checksum, f"Missing or changed Swin file: {dest}")
    return target


def config_for(model, cache, download):
    cfg = yaml.safe_load((CFG / (model + ".yaml")).read_text())
    require(cfg["name"] == model, "Unexpected model config")
    if model in CONTROLS:
        return cfg, None
    pilot = json.loads((PILOT / "checkpoints.json").read_text()).get(model)
    dest = cache / (Path(cfg["checkpoint"]).name if cfg["checkpoint"] else "sam3.pt")
    expected, urls = None, []
    if model == "medsam_vit_b":
        cfg["checkpoint_url"] = MEDSAM_URL
        expected, urls = MEDSAM_SHA, [MEDSAM_URL, MEDSAM_MIRROR]
    elif pilot:
        require(cfg["checkpoint_url"].startswith("https://dl.fbaipublicfiles.com/"), "Unofficial URL")
        expected, urls = pilot["sha256"], [cfg["checkpoint_url"]] * 2
    if not dest.exists() and download and urls:
        fetch_weights(model, urls, dest, expected)
    require(
        dest.is_file(), f"Missing {dest}. Supply official weights or remove the optional arm before starting."
    )
    sha = digest(dest)
    if expected:
        require(sha == expected, f"{model} differs from pinned weights")
    cfg["checkpoint"] = str(dest)
    return cfg, sha


def recovered_folders(parent):
    found = [parent / f"fold{k}_seed42" for k in FOLDS]
    missing = [
        str(d / name)
        for d in found
        for name in ("config_resolved.yaml", "best_model.pth")
        if not (d / name).is_file()
    ]
    require(
        not missing,
        "Missing Swin files. Check the folder or use retrain. First missing: " + str(missing[:2]),
    )
    return found


def validate_fold(folder, k, smoke=False, split=None):
    cfg = yaml.safe_load((folder / "config_resolved.yaml").read_text())
    require(
        cfg["run"]["fold"] == k
        and cfg["run"]["seed"] == 42
        and cfg["model"]["architecture"] == "swin_vanilla"
        and cfg["data"]["img_size"] == 224
        and cfg["training"]["selection_metric"] == "img_dice_lesion",
        f"Wrong fold, seed, backbone, resolution or selection metric at {folder}",
    )
    meta_path = folder / "run_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else None
    if meta is not None:
        require(
            meta["split_sha256"] == (digest(split) if split else SPLIT_SHA)
            and meta["fold"] == k
            and meta["seed"] == 42
            and meta["architecture"] == "swin_vanilla"
            and bool(meta["smoke_test"]) == smoke,
            f"Unexpected training metadata at {folder}",
        )
    return cfg, meta


def train_replacement(root, busi, k, smoke, pretrained, split=None):
    """Use a seeded, single-process augmentation stream without editing frozen v2.1."""
    out = root / "replacement"
    fold = out / "swin_vanilla" / f"fold{k}_seed42"
    if (fold / "run_metadata.json").exists():
        validate_fold(fold, k, smoke, split)
        return fold
    cfg = train.load_config(str(BASE))
    cfg["data"].update(busi_dir=str(busi), split_file=str(split or SPLIT))
    cfg["external"] = []  # external predictions come from the reloaded generator below
    cfg["training"]["num_workers"] = 0
    if pretrained:
        cfg["model"]["backbone"] = str(pretrained)
    original = train.get_transforms

    def seeded(size):
        tf, val = original(size)
        tf.set_random_seed(42)
        return tf, val

    try:
        train.get_transforms = seeded
        train.run(cfg, k, 42, str(out), smoke={"epochs": 1, "limit_batches": 1} if smoke else None)
    finally:
        train.get_transforms = original
    return fold


def generate(root, folder, k, samples, cases, folds, device, smoke_train, split=None):
    cfg, meta = validate_fold(folder, k, smoke_train, split)
    ckpt = folder / "best_model.pth"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    require(state["selection_metric"] == "img_dice_lesion", "Wrong checkpoint selection metric")
    if meta:
        require(state["epoch"] == meta["best_epoch"], "Checkpoint epoch mismatch")
    info = {
        "fold": k,
        "checkpoint_sha256": digest(ckpt),
        "best_epoch": state["epoch"],
        "config_sha256": digest(folder / "config_resolved.yaml"),
        "metadata_checked": bool(meta),
        "training_commit": meta.get("git", {}).get("commit") if meta else None,
        "training_seconds": meta.get("wall_time_s") if meta else None,
        "archived_csv_delta": {},
    }
    model = train.build_model({**cfg["model"], "pretrained": False})
    model.load_state_dict(state["state_dict"], strict=True)
    model.to(device)
    del state
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ds in samples:
        subset = [s for s in samples[ds] if ds != "busi" or folds[s.sample_id] == k]
        target = root / "generator" / ds
        rows = box_generator.write_masks(model, subset, 224, device, str(target / f"fold{k}"), num_workers=0)
        for row in rows:
            row.update(patient_id=cases[ds][row["id"]], generator_fold=k)
        box_generator.save_csv(rows, target / f"fold{k}_generator_per_image.csv")
        previous = folder / ("busi_test_per_image.csv" if ds == "busi" else "busbra_per_image.csv")
        if ds in DATASETS and previous.exists() and not smoke_train:
            with previous.open(newline="", encoding="utf-8") as f:
                old = list(csv.DictReader(f))
            lookup = {r["id"]: float(r["dice"]) for r in old}
            require(
                len(lookup) == len(old) and {r["id"] for r in rows} <= lookup.keys(),
                f"Mismatch with archived IDs at {previous}",
            )
            info["archived_csv_delta"][ds] = max(abs(r["dice"] - lookup[r["id"]]) for r in rows)
    info["generation_seconds"] = time.perf_counter() - start
    info["peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return info


def tasks_for(models, oracle, automatic, cohorts=DATASETS):
    for model in (*CONTROLS, *models):
        for ds in cohorts:
            yield model, "predicted", ds
            if oracle:
                yield model, "oracle", ds
            if automatic and model in ("sam_vit_h", "sam2.1_hiera_large", "sam3"):
                yield model, "auto", ds


def run_task(root, dirs, task, save_masks, split=None):
    name, cond, ds = task
    out = root / "runs"
    folder = out / name / cond / ds
    completed = folder / "run_metadata.json"
    if completed.exists():
        try:
            previous = json.loads(completed.read_text())
        except json.JSONDecodeError:
            previous = {}
        if previous.get("n_images") and all(
            (folder / tag / "per_image.csv").exists()
            for tag in previous.get("summaries", {})
            if not tag.startswith("ORACLE_SELECTION::")
        ):
            print("Resume verified plan:", name, cond, ds, flush=True)
            return
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "sam_research.run",
        "--model_cfg",
        str(root / (name + ".yaml")),
        "--condition",
        cond,
        "--dataset",
        ds,
        "--data_dir",
        str(dirs[ds]),
        "--split_file",
        str(split or SPLIT),
        "--out",
        str(out),
        "--ids_file",
        str(root / (ds + ".txt")),
        "--quiet_summary",
        "--progress",
        "100",
    ]
    if cond == "predicted":
        cmd.extend(["--pred_mask_dir", str(root / "generator" / ds)])
    if not save_masks:
        cmd.append("--no_masks")
    subprocess.run(cmd, check=True, cwd=REPO)
    require(completed.exists(), f"Missing completion record at {folder}")


def versions():
    result = {}
    for name in (
        "segment-anything",
        "SAM-2",
        "sam3",
        "albumentations",
        "torch",
        "torchvision",
        "transformers",
        "scipy",
        "numpy",
        "scikit-image",
        "pandas",
        "scikit-learn",
        "pillow",
    ):
        try:
            dist = packages.distribution(name)
        except packages.PackageNotFoundError:
            continue
        info = json.loads(dist.read_text("direct_url.json") or "{}")
        result[name] = [dist.version, info.get("vcs_info", {}).get("commit_id")]
    return result


def signature():
    files = [BASE, BASE.with_name("base.yaml"), REPO / "models/swin.py", REPO / "evaluation/losses.py"]
    for path, pattern in (
        ("protocol_v2", "*.py"),
        ("sam_research", "*.py"),
        ("sam_research/configs/models", "*.yaml"),
        ("sam_research/configs", "busi_screened_folds.json"),
    ):
        files.extend(sorted((REPO / path).glob(pattern)))
    return files_digest(files)


def public_inputs(cache, work, root, smoke, recovered, online):
    from sam_research.public_data import prepare
    from sam_research.public_split import screen

    dirs, releases, extra = prepare(cache, work, online)
    layout = work / "busbra"
    samples, cases, folds, fingerprint = datasets(dirs["busi"], dirs["busbra"], layout, False)
    dirs["busbra"] = layout
    for ds, (lookup, _) in extra.items():
        samples[ds] = discover_samples(dirs[ds])
        cases[ds] = lookup
        require({s.sample_id for s in samples[ds]} == lookup.keys(), f"Bad pairing for {ds}")
    print("Screening scan overlap before training", flush=True)
    screened, notes = screen(samples, root, recovered)
    split = screened or SPLIT
    if screened:
        folds = {i: f["fold"] for f in load_split(screened)["folds"] for i in f["test"]}
    if smoke:
        samples["busi"] = [
            next(s for s in samples["busi"] if folds[s.sample_id] == k and s.label == label)
            for k in FOLDS
            for label in ("benign", "malignant", "normal")
        ]
        samples["busbra"] = samples["busbra"][::375]
        for ds, (_, normals) in extra.items():
            scans = samples[ds]
            samples[ds] = [s for s in scans if s.sample_id not in normals][:3] + [
                s for s in scans if s.sample_id in normals
            ][:2]
        for ds, scans in samples.items():
            cases[ds] = {s.sample_id: cases[ds][s.sample_id] for s in scans}
    for ds in samples:
        releases[ds]["evaluation_images"] = len(cases[ds])
        if ds != "busi":
            releases[ds]["evaluation_cases"] = len(set(cases[ds].values()))
    return dirs, samples, cases, folds, fingerprint, split, {"releases": releases, "screen": notes}


def run(args, device):
    require(
        args.models and set(args.models) <= set(stats.PRIMARY) and len(set(args.models)) == len(args.models),
        "Select at least one unique primary SAM arm",
    )
    from copy import copy

    args = copy(args)
    smoke = args.mode == "smoke"
    train.set_seed(42)  # Set cuDNN flags before building the resume identity, even on the first call.
    recovered = recovered_folders(args.swin) if args.swin else None
    source = "recovered" if recovered else "retrained"
    require(not args.pretrained or not recovered, "Supply SWIN_INIT only for replacement training")
    root = args.output / f"{args.mode}_{source}"
    public = getattr(args, "public_cache", None)
    for path in () if public else (args.busi, args.busbra):
        require(path.is_dir(), f"Missing dataset directory {path}")
        require(not root.is_relative_to(path), "Output must be outside both source datasets")
    require(root != REPO and not REPO.is_relative_to(root), "Select a separate output folder")
    root.mkdir(parents=True, exist_ok=True)
    args.weights.mkdir(parents=True, exist_ok=True)
    print(
        f"Mode={args.mode}  Swin={source}  output={root}  free={shutil.disk_usage(root).free / 2**30:.1f} GiB",
        flush=True,
    )
    if recovered:
        for k, folder in enumerate(recovered):
            validate_fold(folder, k)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        if public:
            dirs, samples, cases, folds, fingerprint, split, cohort_info = public_inputs(
                public, Path(tmp), root, smoke, bool(recovered), args.download
            )
        else:
            samples, cases, folds, fingerprint = datasets(args.busi, args.busbra, Path(tmp) / "busbra", smoke)
            dirs = {"busi": args.busi, "busbra": Path(tmp) / "busbra"}
            split, cohort_info = SPLIT, {}
        print("Verified evaluation sets", {d: len(v) for d, v in cases.items()}, flush=True)
        task_list = list(tasks_for(args.models, args.oracle, args.automatic, tuple(cases)))
        configs, weights = {}, {}
        if public and not recovered and not args.pretrained:
            args.pretrained = swin_init(args.weights, args.download)
            cohort_info["swin_revision"] = SWIN_REVISION
        for name in (*CONTROLS, *args.models):
            configs[name], weights[name] = config_for(name, args.weights, args.download)
        if recovered:
            weights["generators"] = [
                files_digest([f / "best_model.pth", f / "config_resolved.yaml"]) for f in recovered
            ]
        elif args.pretrained:
            require(args.pretrained.is_dir(), "Local Swin pretrained directory missing")
            weights["swin_initial"] = files_digest(
                sorted(p for p in args.pretrained.iterdir() if p.is_file())
            )
        git = git_info()
        identity = {
            "mode": args.mode,
            "source": source,
            "models": args.models,
            "oracle": args.oracle,
            "automatic": args.automatic,
            "save_masks": args.save_masks,
            "split_sha256": digest(split),
            "split_policy": "screened BUSI, pending human review" if split != SPLIT else "historical BUSI v1",
            **cohort_info,
            "data_sha256": fingerprint,
            "cases_sha256": digest(dirs["busbra"] / "bus_data.csv"),
            "code_sha256": signature(),
            "package_versions": versions(),
            "weights": weights,
            "environment": environment_info(),
            "cuda_runtime": torch.version.cuda,
            "seed": 42,
            "unavailable": [x for x in stats.PRIMARY if x not in args.models],
            "scope": "SMOKE ONLY"
            if smoke
            else (
                "BUSI grouped development, BUS-BRA historical, BrEaST and BUS-UCLM external"
                if split != SPLIT
                else "development-external, frozen BUSI v1 with known near copies"
            ),
            "margin_fraction": 0.05,
            "min_component_pixels": 16,
            "holm_family_size": 4,
        }
        lock = root / "plan.json"
        if lock.exists():
            require(
                json.loads(lock.read_text()) == identity,
                "Data, models, environment or code changed. Use a fresh OUTPUT path to avoid mixing runs.",
            )
        else:
            require(
                not (root / "runs").exists()
                and not (root / "generator").exists()
                and not (root / "replacement").exists(),
                "Missing plan in a used directory",
            )
            write_json(lock, identity)
        for ds in cases:
            (root / f"{ds}.txt").write_text("\n".join(cases[ds]) + "\n", encoding="utf-8")
        for name, cfg in configs.items():
            (root / f"{name}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

        manifest = dict(identity, git_commit=git["commit"], dirty=git["dirty"], generators=[])
        for k in FOLDS:
            folder = (
                recovered[k]
                if recovered
                else train_replacement(root, dirs["busi"], k, smoke, args.pretrained, split)
            )
            marker = root / f"generated_fold{k}.json"
            if marker.exists():
                info = json.loads(marker.read_text())
                require(
                    info["checkpoint_sha256"] == digest(folder / "best_model.pth"),
                    "Generator changed since previous run",
                )
            else:
                print(f"Generating masks for fold {k} / 4", flush=True)
                info = generate(
                    root, folder, k, samples, cases, folds, device, smoke and not recovered, split
                )
                write_json(marker, info)
            manifest["generators"].append(info)
            gc.collect()
            torch.cuda.empty_cache()

        for n, task in enumerate(task_list, 1):
            print(f"Task {n}/{len(task_list)}", *task, flush=True)
            run_task(root, dirs, task, args.save_masks, split)
        return finish(root, manifest, cases, folds, task_list)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("busi", "busbra", "weights", "output", "swin", "pretrained", "public_cache"):
        p.add_argument(
            "--" + name,
            type=lambda s: Path(s).expanduser().resolve(),
            required=name in ("weights", "output"),
        )
    p.add_argument("--mode", choices=["smoke", "full"], required=True)
    p.add_argument("--models", nargs="+", choices=stats.PRIMARY, required=True)
    for flag in ("download", "save_masks", "automatic", "oracle", "retrain"):
        p.add_argument("--" + flag, action="store_true")
    args = p.parse_args()
    if args.public_cache:
        require(not args.busi and not args.busbra, "Choose public cache or local data")
    else:
        require(args.busi and args.busbra, "Set --public_cache or both --busi and --busbra")
    require(bool(args.swin) != args.retrain, "Choose --swin <five-fold folder> OR --retrain")
    require(torch.cuda.is_available(), "This entry point needs a CUDA-enabled PyTorch environment")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    if "sam_vit_h" in args.models or "medsam_vit_b" in args.models:
        import segment_anything  # noqa: F401
    if "sam2.1_hiera_large" in args.models:
        from sam2.build_sam import build_sam2  # noqa: F401
    if "sam3" in args.models:
        from sam3.model_builder import build_sam3_image_model  # noqa: F401
    archive = run(args, torch.device("cuda"))
    print("Completed. Private return bundle:", archive, flush=True)


if __name__ == "__main__":
    main()
