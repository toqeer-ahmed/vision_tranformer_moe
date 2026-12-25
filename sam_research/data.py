"""Dataset access for SAM-family evaluation.

Images are used at NATIVE resolution (each model does its own resizing). Masks are the OR of
all mask files of an image (protocol v2 convention, pixel > 127). Identifiers, BUSI class
labels and BUS-BRA case (patient) IDs are preserved. Nothing is silently dropped: images that
fail a check raise an error.
"""

import csv
import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

import numpy as np

from protocol_v2.data import load_image, load_mask_union
from protocol_v2.files import Sample, discover_samples
from protocol_v2.splits import load_split, verify_split


@dataclass
class Item:
    sample_id: str
    dataset: str
    label: str            # benign / malignant / normal / lesion (BUS-BRA)
    patient_id: str       # BUS-BRA case id; BUSI has none -> the image id
    image: np.ndarray     # H x W x 3 uint8 RGB
    mask: np.ndarray      # H x W uint8 {0, 1}


def busbra_cases(data_dir: str) -> Dict[str, str]:
    """Map BUS-BRA image ID -> case (patient) ID from bus_data.csv, if present."""
    for root, _, files in os.walk(data_dir):
        if "bus_data.csv" in files:
            with open(os.path.join(root, "bus_data.csv"), newline="", encoding="utf-8") as f:
                return {r["ID"]: str(r["Case"]) for r in csv.DictReader(f)}
    return {}


class SegDataset:
    """Iterable over Items of one dataset, optionally restricted to a list of IDs."""

    def __init__(self, name: str, data_dir: str, ids: Optional[List[str]] = None):
        self.name = name
        self.data_dir = data_dir
        samples = discover_samples(data_dir)
        self.cases = busbra_cases(data_dir) if name.lower().startswith("busbra") or name == "bus_uclm" else {}
        if ids is not None:
            by_id = {s.sample_id: s for s in samples}
            missing = [i for i in ids if i not in by_id]
            if missing:
                raise KeyError(f"{len(missing)} requested ids not found in {name}, e.g. {missing[:5]}")
            samples = [by_id[i] for i in ids]
        self.samples: List[Sample] = samples

    def __len__(self) -> int:
        return len(self.samples)

    def ids(self) -> List[str]:
        return [s.sample_id for s in self.samples]

    def load(self, s: Sample) -> Item:
        image = load_image(s.image_path)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"{s.sample_id}: expected HxWx3 uint8 image, got {image.shape} {image.dtype}")
        mask = load_mask_union(s.mask_paths, image.shape[:2])
        if mask.shape != image.shape[:2]:
            raise ValueError(f"{s.sample_id}: mask {mask.shape} does not match image {image.shape[:2]}")
        label = s.label if s.label != "unknown" else ("lesion" if mask.any() else "normal")
        pid = self.cases.get(s.sample_id, s.sample_id)
        return Item(s.sample_id, self.name, label, pid, image, mask)

    def __iter__(self) -> Iterator[Item]:
        for s in self.samples:
            yield self.load(s)


def busi_fold_map(split_file: str, busi_dir: str) -> Dict[str, int]:
    """image id -> test fold index in the frozen split (verifies the split against disk)."""
    split = load_split(split_file)
    verify_split(split, discover_samples(busi_dir))
    out = {}
    for f in split["folds"]:
        for i in f["test"]:
            out[i] = int(f["fold"])
    return out
