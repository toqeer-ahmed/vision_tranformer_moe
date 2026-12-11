"""
Frozen, stratified, duplicate-grouped k-fold splits.

Create the split file ONCE (it only needs the images, no GPU), commit it, and make every
training run load it:

    python -m protocol_v2.splits --data_dir data/medical_dataset --out splits/busi_5fold_v1.json

Design
  * Outer split: StratifiedGroupKFold(n_folds) -> each image is in exactly one test fold.
  * Inner split: from the remaining folds, one StratifiedGroupKFold(n_inner) slice is the
    validation set (default 1/8 of the training pool ~= 10 % of all images).
  * Stratification by BUSI class (benign / malignant / normal) taken from the file name.
  * Groups: near-duplicate images (difference-hash Hamming distance <= ``max_hamming``)
    are kept in the same partition, so a duplicate cannot be in both train and test.
  * Inputs are sorted by id before anything random happens, so the result depends only on
    the set of file names, the image contents and ``seed`` - never on file-system order.
"""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from protocol_v2.files import Sample, discover_samples, summarize_samples

SPLIT_FORMAT_VERSION = 1


# ----------------------------------------------------------------------------- hashing
def dhash(image_path: str, hash_size: int = 8) -> int:
    """64-bit difference hash of a grayscale, resized image."""
    with Image.open(image_path) as im:
        small = im.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    px = np.asarray(small, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def group_near_duplicates(samples: Sequence[Sample], max_hamming: int = 2) -> List[int]:
    """
    Union-find over all pairs with dHash distance <= max_hamming.
    Returns one integer group id per sample (same order as ``samples``).
    ``max_hamming < 0`` disables grouping (every image its own group).
    """
    n = len(samples)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if max_hamming >= 0:
        hashes = [dhash(s.image_path) for s in samples]
        for i in range(n):
            for j in range(i + 1, n):
                if _hamming(hashes[i], hashes[j]) <= max_hamming:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[max(ri, rj)] = min(ri, rj)

    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return [remap[r] for r in roots]


# ----------------------------------------------------------------------------- folds
def make_folds(
    samples: Sequence[Sample],
    groups: Sequence[int],
    n_folds: int = 5,
    n_inner: int = 8,
    seed: int = 2026,
) -> List[Dict[str, List[str]]]:
    ids = np.array([s.sample_id for s in samples])
    order = np.argsort(ids)                         # never trust caller order
    ids = ids[order]
    y = np.array([samples[i].label for i in order])
    g = np.array([groups[i] for i in order])

    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for k, (pool_idx, test_idx) in enumerate(outer.split(ids, y, g)):
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + 1 + k)
        tr_rel, va_rel = next(inner.split(ids[pool_idx], y[pool_idx], g[pool_idx]))
        folds.append({
            "fold": k,
            "train": sorted(ids[pool_idx][tr_rel].tolist()),
            "val": sorted(ids[pool_idx][va_rel].tolist()),
            "test": sorted(ids[test_idx].tolist()),
        })
    return folds


def file_list_sha256(samples: Sequence[Sample]) -> str:
    payload = "\n".join(
        f"{s.sample_id}|{'|'.join(os.path.basename(m) for m in s.mask_paths)}"
        for s in sorted(samples, key=lambda s: s.sample_id)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_split(
    data_dir: str,
    n_folds: int = 5,
    n_inner: int = 8,
    seed: int = 2026,
    max_hamming: int = 2,
    max_group_fraction: float = 0.02,
    dataset_name: str = "BUSI",
) -> Dict:
    samples = discover_samples(data_dir)
    groups = group_near_duplicates(samples, max_hamming=max_hamming)

    sizes = np.bincount(groups)
    largest = int(sizes.max())
    if largest > max(2, max_group_fraction * len(samples)):
        members = [s.sample_id for s, gid in zip(samples, groups) if sizes[gid] == largest][:10]
        raise ValueError(
            f"Near-duplicate grouping produced a group of {largest} images "
            f"(> {max_group_fraction:.0%} of the data), e.g. {members}. "
            f"Lower --max_hamming or raise --max_group_fraction after inspecting them."
        )

    folds = make_folds(samples, groups, n_folds=n_folds, n_inner=n_inner, seed=seed)
    dup_groups = [
        sorted(s.sample_id for s, gid in zip(samples, groups) if gid == g)
        for g in range(len(sizes)) if sizes[g] > 1
    ]
    return {
        "format_version": SPLIT_FORMAT_VERSION,
        "dataset": dataset_name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": {
            "n_folds": n_folds, "n_inner": n_inner, "seed": seed,
            "max_hamming": max_hamming, "hash": "dhash-8x8",
        },
        "file_list_sha256": file_list_sha256(samples),
        "summary": summarize_samples(samples),
        "n_duplicate_groups": len(dup_groups),
        "duplicate_groups": dup_groups,
        "samples": [{**s.to_dict(), "group": int(gid)} for s, gid in zip(samples, groups)],
        "folds": folds,
    }


# ----------------------------------------------------------------------------- loading
def split_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_split(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        split = json.load(f)
    if split.get("format_version") != SPLIT_FORMAT_VERSION:
        raise ValueError(f"Unsupported split format in {path}: {split.get('format_version')}")
    return split


def verify_split(split: Dict, samples: Sequence[Sample]) -> None:
    """Fail loudly if the dataset on disk is not the dataset the split was made from."""
    on_disk = {s.sample_id for s in samples}
    in_split = {s["id"] for s in split["samples"]}
    if on_disk != in_split:
        only_disk = sorted(on_disk - in_split)[:5]
        only_split = sorted(in_split - on_disk)[:5]
        raise ValueError(
            "Dataset on disk does not match the split file "
            f"(only on disk: {only_disk}; only in split: {only_split})."
        )
    actual = file_list_sha256(samples)
    if actual != split["file_list_sha256"]:
        raise ValueError(
            "Image/mask file list differs from the one the split was built on "
            f"(expected {split['file_list_sha256'][:12]}, got {actual[:12]}). "
            "Check for added or missing mask files."
        )


def select_fold(split: Dict, fold: int, samples: Sequence[Sample]) -> Dict[str, List[Sample]]:
    verify_split(split, samples)
    folds = {f["fold"]: f for f in split["folds"]}
    if fold not in folds:
        raise ValueError(f"Fold {fold} not in split file (available: {sorted(folds)})")
    by_id = {s.sample_id: s for s in samples}
    return {part: [by_id[i] for i in folds[fold][part]] for part in ("train", "val", "test")}


# ----------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Create a frozen k-fold split file.")
    p.add_argument("--data_dir", required=True, help="Folder with images/ and masks/")
    p.add_argument("--out", required=True, help="Output JSON path, e.g. splits/busi_5fold_v1.json")
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--n_inner", type=int, default=8, help="Validation = 1/n_inner of the training pool")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_hamming", type=int, default=2, help="-1 disables duplicate grouping")
    p.add_argument("--max_group_fraction", type=float, default=0.02)
    p.add_argument("--dataset_name", default="BUSI")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)

    if os.path.exists(a.out) and not a.overwrite:
        raise SystemExit(f"{a.out} exists. Split files are meant to be frozen; pass --overwrite to replace.")
    split = build_split(a.data_dir, a.n_folds, a.n_inner, a.seed, a.max_hamming,
                        a.max_group_fraction, a.dataset_name)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)

    print(f"Wrote {a.out}  (sha256 {split_sha256(a.out)[:16]})")
    print(json.dumps(split["summary"], indent=1))
    print(f"Near-duplicate groups (size > 1): {split['n_duplicate_groups']}")
    for fold in split["folds"]:
        print(f"  fold {fold['fold']}: train {len(fold['train'])}  val {len(fold['val'])}  test {len(fold['test'])}")


if __name__ == "__main__":
    main()
