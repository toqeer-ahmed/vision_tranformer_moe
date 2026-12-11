"""Builders for small synthetic BUSI / BUS-BRA style datasets used by the protocol-v2 tests."""

import os
from typing import Dict

import numpy as np
from PIL import Image


def _save(path: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path)


def _image(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    base = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    return np.stack([base] * 3, axis=-1)


def _disk(h: int, w: int, cy: int, cx: int, r: int) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r).astype(np.uint8) * 255


def make_busi_raw(root: str, n_benign: int = 14, n_malignant: int = 8, n_normal: int = 6,
                  seed: int = 0, n_duplicates: int = 2, multi_mask_every: int = 5) -> Dict:
    """Original BUSI layout: <root>/<class>/<class> (i).png + <class> (i)_mask[_k].png."""
    rng = np.random.default_rng(seed)
    info = {"multi_mask": [], "duplicates": []}
    for cls, n in (("benign", n_benign), ("malignant", n_malignant), ("normal", n_normal)):
        for i in range(1, n + 1):
            h, w = int(rng.integers(60, 90)), int(rng.integers(70, 110))
            stem = f"{cls} ({i})"
            _save(os.path.join(root, cls, f"{stem}.png"), _image(rng, h, w))
            if cls == "normal":
                _save(os.path.join(root, cls, f"{stem}_mask.png"), np.zeros((h, w), np.uint8))
                continue
            _save(os.path.join(root, cls, f"{stem}_mask.png"),
                  _disk(h, w, h // 3, w // 3, max(4, h // 8)))
            if i % multi_mask_every == 0:
                _save(os.path.join(root, cls, f"{stem}_mask_1.png"),
                      _disk(h, w, 2 * h // 3, 2 * w // 3, max(3, h // 10)))
                info["multi_mask"].append(stem)
    # exact duplicates of benign images under new names (BUSI is known to contain duplicates)
    for k in range(n_duplicates):
        src = f"benign ({k + 1})"
        dst = f"benign ({n_benign + k + 1})"
        for suffix in ("", "_mask"):
            with Image.open(os.path.join(root, "benign", f"{src}{suffix}.png")) as im:
                im.save(os.path.join(root, "benign", f"{dst}{suffix}.png"))
        info["duplicates"].append((src, dst))
    return info


def make_busbra_flat(root: str, n: int = 6, seed: int = 1) -> None:
    """BUS-BRA layout: <root>/images/bus_XXXX-l.png + <root>/masks/mask_XXXX-l.png."""
    rng = np.random.default_rng(seed)
    for i in range(1, n + 1):
        h, w = int(rng.integers(64, 96)), int(rng.integers(64, 96))
        stem = f"{i:04d}-{'l' if i % 2 else 'r'}"
        _save(os.path.join(root, "images", f"bus_{stem}.png"), _image(rng, h, w))
        _save(os.path.join(root, "masks", f"mask_{stem}.png"), _disk(h, w, h // 2, w // 2, h // 5))
