"""
Datasets for protocol v2.

  * Binary labels only (0 = background, 1 = lesion). All masks of an image are merged
    with a logical OR (BUSI multi-lesion images have ``_mask_1``, ``_mask_2`` files).
  * ``TrainDataset`` returns augmented tensors at ``img_size`` (as before).
  * ``EvalDataset`` returns the resized, normalised image plus the mask at its NATIVE
    resolution, so metrics are computed on the original pixel grid.

The augmentation pipeline is a copy of ``datasets.medical_dataset.get_medical_transforms``
(kept identical for comparability with Phases 9B-12). It is copied rather than imported
because the repository's ``datasets/`` package shadows the HuggingFace ``datasets`` library.
"""

from typing import Dict, List, Sequence, Tuple

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

from protocol_v2.files import Sample

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 2


def load_image(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def load_mask_union(mask_paths: Sequence[str], shape_hw: Tuple[int, int]) -> np.ndarray:
    """Binary uint8 mask (H, W) = OR of all masks (pixel > 127). Masks of a different size
    than the image are resized with nearest-neighbour to the image size."""
    if not mask_paths:
        raise ValueError("Sample has no mask files")
    out = np.zeros(shape_hw, dtype=bool)
    for p in mask_paths:
        with Image.open(p) as im:
            m = im.convert("L")
            if (m.height, m.width) != tuple(shape_hw):
                m = m.resize((shape_hw[1], shape_hw[0]), Image.NEAREST)
            out |= np.asarray(m) > 127
    return out.astype(np.uint8)


def get_transforms(img_size: int = 224):
    train_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.85, 1.15), rotate=(-30, 30), translate_percent=(-0.1, 0.1), p=0.5),
        A.ElasticTransform(alpha=1, sigma=50, p=0.3),
        A.GridDistortion(p=0.3),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.3),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    eval_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    return train_transform, eval_transform


def _check_labels(mask: np.ndarray, sample_id: str) -> None:
    if mask.max() >= NUM_CLASSES:
        raise ValueError(f"{sample_id}: mask contains label {int(mask.max())} >= {NUM_CLASSES}")


class TrainDataset(Dataset):
    """Augmented image + binary mask, both at img_size x img_size."""

    def __init__(self, samples: Sequence[Sample], transform):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        image = load_image(s.image_path)
        mask = load_mask_union(s.mask_paths, image.shape[:2])
        _check_labels(mask, s.sample_id)
        out = self.transform(image=image, mask=mask)
        return out["image"], out["mask"].long()


class EvalDataset(Dataset):
    """Resized, normalised image for the network + native-resolution mask for scoring."""

    def __init__(self, samples: Sequence[Sample], transform):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        image = load_image(s.image_path)
        mask = load_mask_union(s.mask_paths, image.shape[:2])
        _check_labels(mask, s.sample_id)
        return {
            "image": self.transform(image=image)["image"],
            "mask": mask,                       # numpy uint8, native H x W
            "id": s.sample_id,
            "label": s.label,
        }


def eval_collate(batch: List[Dict]) -> Dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "mask": [b["mask"] for b in batch],
        "id": [b["id"] for b in batch],
        "label": [b["label"] for b in batch],
    }
