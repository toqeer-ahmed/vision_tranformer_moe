"""
Deterministic discovery of image / mask pairs.

Differences from the legacy loader (datasets/medical_dataset.py):
  * Results are sorted by sample id, so the order never depends on the file system.
  * Masks are matched exactly (``<stem>_mask.png``, ``<stem>_mask_<n>.png``), never by prefix,
    and ALL masks of an image are kept (they are merged later with a logical OR).
  * Images without a mask raise an error instead of being silently dropped
    (``allow_missing_masks=True`` turns this into a recorded skip).
"""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# <stem>_mask, <stem>_mask_1, <stem>_mask2, <stem>_segmentation, <stem>_gt
_MASK_SUFFIX = re.compile(r"^(?P<stem>.+?)_(?:mask|segmentation|gt)(?:_?\d+)?$", re.IGNORECASE)
_BUSI_CLASS = re.compile(r"^(benign|malignant|normal)\b", re.IGNORECASE)


@dataclass
class Sample:
    sample_id: str                    # image file stem, unique within a dataset
    image_path: str
    mask_paths: List[str] = field(default_factory=list)
    label: str = "unknown"            # benign / malignant / normal / unknown (BUSI naming only)

    def to_dict(self) -> Dict:
        return {"id": self.sample_id, "class": self.label}


def infer_class(sample_id: str) -> str:
    m = _BUSI_CLASS.match(sample_id.strip())
    return m.group(1).lower() if m else "unknown"


def _list_files(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Expected folder not found: {folder}")
    return sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith(".")
    )


def _mask_owner(mask_stem: str) -> Optional[str]:
    """Return the image stem a mask file belongs to, or None if the name is not a mask name."""
    m = _MASK_SUFFIX.match(mask_stem)
    if m:
        return m.group("stem")
    if mask_stem.lower().startswith("mask_"):          # BUS-BRA: mask_0001-l <-> bus_0001-l
        return "bus_" + mask_stem[len("mask_"):]
    return None


def _walk_files(root: str) -> List[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        out.extend(os.path.join(dirpath, f) for f in sorted(filenames)
                   if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith("."))
    return out


def discover_samples(data_dir: str, allow_missing_masks: bool = False) -> List[Sample]:
    """
    Pair every image with all of its masks. Two layouts are accepted:
      * flat:  ``data_dir/images/*`` and ``data_dir/masks/*`` (legacy cache, BUS-BRA);
      * raw:   any folder tree where masks sit next to images and are recognised by name
               (the original ``Dataset_BUSI_with_GT/<class>/`` download).

    Returns samples sorted by ``sample_id``. Raises if an image has no mask (unless
    ``allow_missing_masks``), if a mask has no image, or if two images share a stem.
    """
    images_dir = os.path.join(data_dir, "images")
    masks_dir = os.path.join(data_dir, "masks")
    flat = os.path.isdir(images_dir) and os.path.isdir(masks_dir)

    if flat:
        image_files = [os.path.join(images_dir, f) for f in _list_files(images_dir)]
        mask_files = [os.path.join(masks_dir, f) for f in _list_files(masks_dir)]
    else:
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Dataset folder not found: {data_dir}")
        image_files, mask_files = [], []
        for path in _walk_files(data_dir):
            stem = os.path.splitext(os.path.basename(path))[0]
            (mask_files if _MASK_SUFFIX.match(stem) else image_files).append(path)

    images: Dict[str, str] = {}
    for path in image_files:
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in images:
            raise ValueError(f"Two images share the stem '{stem}': {images[stem]} and {path}")
        images[stem] = path

    masks: Dict[str, List[str]] = {stem: [] for stem in images}
    orphan_masks = []
    for path in mask_files:
        owner = _mask_owner(os.path.splitext(os.path.basename(path))[0])
        if owner is not None and owner in masks:
            masks[owner].append(path)
        else:
            orphan_masks.append(os.path.basename(path))

    if orphan_masks:
        raise ValueError(
            f"{len(orphan_masks)} mask file(s) under {data_dir} match no image, e.g. {orphan_masks[:5]}"
        )

    samples, missing = [], []
    for stem in sorted(images):
        if not masks[stem]:
            missing.append(stem)
            continue
        samples.append(Sample(stem, images[stem], sorted(masks[stem]), infer_class(stem)))

    if missing and not allow_missing_masks:
        raise ValueError(f"{len(missing)} image(s) have no mask, e.g. {missing[:5]}")
    return samples


def summarize_samples(samples: List[Sample]) -> Dict:
    counts: Dict[str, int] = {}
    for s in samples:
        counts[s.label] = counts.get(s.label, 0) + 1
    return {
        "n_images": len(samples),
        "n_masks": sum(len(s.mask_paths) for s in samples),
        "n_multi_mask_images": sum(1 for s in samples if len(s.mask_paths) > 1),
        "class_counts": dict(sorted(counts.items())),
    }
