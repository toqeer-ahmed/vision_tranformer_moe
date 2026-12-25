"""Score-blind screen. Groups flag similar scans, not known BUSI patients."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from protocol_v2.files import summarize_samples
from protocol_v2.splits import SPLIT_FORMAT_VERSION, file_list_sha256
from sam_research.remote_results import require, write_json


def features(samples):
    signatures, hashes, small = [], [], []
    for sample in samples:
        with Image.open(sample.image_path) as im:
            gray = im.convert("L")
            signatures.append(hashlib.sha256(str(gray.size).encode() + gray.tobytes()).digest())
            a = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR))
            hashes.append(int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big"))
            small.append(np.asarray(gray.resize((64, 64), Image.Resampling.BILINEAR)).ravel())
    a = np.array(small, dtype=np.float64)
    a -= a.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    require(np.all(norm > 0), "Constant ultrasound frame")
    return signatures, hashes, a / norm


def candidate_pairs(a, b, same=False):
    # Chunk the matrix so large data sets do not require quadratic working memory.
    _, ha, xa = a
    _, hb, xb = b
    for start in range(0, len(ha), 128):
        corr = xa[start : start + 128] @ xb.T
        for offset, row in enumerate(corr):
            i = start + offset
            for j in range(i + 1 if same else 0, len(hb)):
                if (ha[i] ^ hb[j]).bit_count() <= 6 or row[j] >= 0.98:
                    yield i, j


def components(n, pairs):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        x, y = find(i), find(j)
        parent[max(x, y)] = min(x, y)
    return [find(i) for i in range(n)]


def validate(folds, members):
    tests = []
    for fold in folds:
        groups = set()
        ids = []
        for part in ("train", "val", "test"):
            part_groups = {members[k] for k in fold[part]}
            require(part_groups and not groups.intersection(part_groups), "Split group leakage")
            groups.update(part_groups)
            ids.extend(fold[part])
        require(sorted(ids) == sorted(members), "Fold omitted or repeated samples")
        tests.extend(fold["test"])
    require(sorted(tests) == sorted(members), "Incomplete test rotation")


INDEX = Path(__file__).parent / "configs" / "busi_screened_folds.json"


def frozen_folds(samples):
    # Store sorted positions only. Regenerating random folds across sklearn versions
    # can permute assignments even with identical seeds and groups.
    index = json.loads(INDEX.read_text())
    require(file_list_sha256(samples) == index["file_list_sha256"], "Unexpected BUSI release")
    keys = sorted(s.sample_id for s in samples)
    folds = []
    for k, row in enumerate(index["folds"]):
        fold = {part: [keys[i] for i in row[part]] for part in ("val", "test")}
        fold["train"] = sorted(set(keys) - set(fold["val"]) - set(fold["test"]))
        folds.append({"fold": k, **{part: fold[part] for part in ("train", "val", "test")}})
    require(len(folds) == 5, "Wrong split size")
    return folds


def screen(cohorts, root, recovered):
    """Use full data even in smoke mode. Never reassign or mix historical checkpoints."""
    source = cohorts["busi"]
    a = features(source)
    pairs = list(candidate_pairs(a, a, same=True))
    groups = components(len(source), pairs)
    labels = {}
    for x, g in zip(source, groups):
        labels.setdefault(g, set()).add(x.label)
    notes = dict(
        rule="dHash <= 6 OR Pearson r >= 0.98 on 64x64 grayscale",
        busi_pairs=len(pairs),
        busi_groups=len(labels),
        busi_mixed_label_groups=sum(len(y) > 1 for y in labels.values()),
        largest_group=max(Counter(groups).values()),
        human_review=False,
        source_external_candidate_pairs={},
        source_external_identical_pixels={},
    )
    private = []
    for name, samples in cohorts.items():
        if name == "busi":
            continue
        b = features(samples)
        matches = list(candidate_pairs(a, b))
        notes["source_external_candidate_pairs"][name] = len(matches)
        notes["source_external_identical_pixels"][name] = len(set(a[0]) & set(b[0]))
        private.extend([name, source[i].sample_id, samples[j].sample_id] for i, j in matches)
    write_json(root / "private_overlap_candidates.json", private)
    require(not any(notes["source_external_identical_pixels"].values()), "Exact source/external scan overlap")
    if recovered:
        return None, notes
    folds = frozen_folds(source)
    members = {x.sample_id: g for x, g in zip(source, groups)}
    validate(folds, members)
    notes["fold_sizes"] = [[len(f[k]) for k in ("train", "val", "test")] for f in folds]
    payload = dict(
        format_version=SPLIT_FORMAT_VERSION,
        dataset="BUSI",
        file_list_sha256=file_list_sha256(source),
        folds=folds,
        summary=summarize_samples(source),
        params=dict(seed=2026, rule=notes["rule"]),
        samples=[dict(x.to_dict(), group=g) for x, g in zip(source, groups)],
    )
    path = root / "screened_busi.json"
    if path.exists():
        require(json.loads(path.read_text()) == payload, "Screened split changed. Use a new output folder.")
    else:
        write_json(path, payload)
    return path, notes
