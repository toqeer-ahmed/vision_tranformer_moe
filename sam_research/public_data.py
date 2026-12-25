"""Public releases for the remote experiment. No API keys or arbitrary archive extraction."""

import csv
import hashlib
import http.client
import itertools
import re
import tempfile
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from sam_research.remote_results import require

KAGGLE = "https://api.kaggle.com/v1/datasets/download/"
BRA = "https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1"
URLS = {
    "busi": (
        KAGGLE + "aryashah2k/breast-ultrasound-images-dataset",
        "https://scholar.cu.edu.eg/Dataset_BUSI.zip",
    ),
    "busbra": (BRA, KAGGLE + "orvile/bus-bra-a-breast-ultrasound-dataset"),
    "breast": (
        "https://www.cancerimagingarchive.net/wp-content/uploads/"
        "BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip",
    ),
    "bus_uclm": (
        "https://data.mendeley.com/public-api/zip/7fvgj4jsp7/download/3",
        KAGGLE + "orvile/bus-uclm-breast-ultrasound-dataset",
    ),
}
# Digest of the selected, uncompressed files. ZIP folder prefixes and timestamps may differ.
EXPECTED = {
    "busi": "4ed3b0ed11faafe88a14356e80adff9c792da118627711ecf0380c7fbbcd792d",
    "busbra": "b0dddb5775ee49b8a32778c0d33dc75c6430b919ecb0b05aff983e06c9765072",
    "breast": "f177be32d640f409d55d00e2b6896f5317397991f6da128f43d72678e1b9af4b",
    "bus_uclm": "26060b8ba8324320e2ed9c23fcfa3f0602d03a86229373560c1bf9eeaa26eaef",
}
DOI = {
    "busi": "10.1016/j.dib.2019.104863",
    "busbra": "10.1002/mp.16812",
    "breast": "10.1038/s41597-024-02984-z",
    "bus_uclm": "10.1038/s41597-025-04562-3",
}
LIMIT = 1024**3


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def select(ds, entry):
    """Build destinations from allowlisted components only, ignoring mirror extras."""
    path = PurePosixPath(entry.replace("\\", "/"))
    require(not path.is_absolute() and ".." not in path.parts, "Unsafe ZIP path")
    if "__MACOSX" in path.parts or path.name.startswith("."):
        return None
    name, folder = path.name, path.parent.name.lower()
    if ds == "busi" and folder in ("benign", "malignant", "normal") and name.endswith(".png"):
        return f"{folder}/{name}"
    if ds in ("busbra", "bus_uclm"):
        if name == ("bus_data.csv" if ds == "busbra" else "INFO.csv"):
            return name
        if folder in ("images", "masks") and name.endswith(".png"):
            return f"{folder}/{name}"
    if ds == "breast" and re.fullmatch(r"case[0-9]{3}.*\.png", name):
        return name
    return None


def unpack(ds, archive, target):
    with zipfile.ZipFile(archive) as z:
        selected = {}
        require(len(z.infolist()) < 20000, "Too many ZIP entries")
        for item in z.infolist():
            if item.is_dir():
                continue
            key = select(ds, item.filename)
            if key:
                require(key not in selected and item.file_size <= 20 * 1024**2, "Duplicate or oversized item")
                selected[key] = item
        require(0 < sum(x.file_size for x in selected.values()) < 2 * LIMIT, "Unexpected archive size")
        h = hashlib.sha256()
        for key, entry in sorted(selected.items()):
            data = z.read(entry)
            h.update(f"{key}:{hashlib.sha256(data).hexdigest()}\n".encode())
            path = target / key
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(data)
        # Zenodo's publisher ZIP can also be verified independently of repacked mirrors.
        if (
            ds == "busbra"
            and sha256(archive) == "ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff"
        ):
            return h.hexdigest()
        require(h.hexdigest() == EXPECTED[ds], f"{ds} file digest mismatch. Review the release before use.")
        return h.hexdigest()


def download(url, dest):
    with urllib.request.urlopen(url, timeout=120) as stream, dest.open("wb") as f:
        require(stream.geturl().startswith("https://"), "Insecure redirect")
        for chunk in iter(lambda: stream.read(1024**2), b""):
            if not f.tell():
                require(chunk.startswith(b"PK\x03\x04"), "Expected a ZIP, received another format")
            require(f.tell() + len(chunk) <= LIMIT, "Download too large")
            f.write(chunk)
    require(zipfile.is_zipfile(dest), "Truncated archive")


def fetch(ds, cache, target, online=True):
    errors = []
    for n, url in enumerate(URLS[ds]):
        saved = cache / f"{ds}-{n}.zip"
        # Try a verified cache before making ANY network request.
        if saved.exists():
            try:
                return _read(ds, url, saved, target)
            except (OSError, ValueError, zipfile.BadZipFile) as e:
                errors.append(f"cached source {n}: {e}")
    if online:
        for attempt, (n, url) in itertools.product(range(2), enumerate(URLS[ds])):
            print(f"Downloading {ds} from {url} (pass {attempt + 1})", flush=True)
            try:
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    part = Path(tmp) / "archive.part"
                    download(url, part)
                    info = _read(ds, url, part, target)
                    part.replace(cache / f"{ds}-{n}.zip")
                    return info
            except (OSError, ValueError, zipfile.BadZipFile, EOFError, http.client.HTTPException) as e:
                print(f"{ds} source {n} failed: {type(e).__name__} {e}", flush=True)
                errors.append(f"source {n}: {e}")
                time.sleep(1 + attempt)
    raise RuntimeError(f"No verified release for {ds}. Check network access and rerun. {errors}")


def _read(ds, url, archive, target):
    with tempfile.TemporaryDirectory(dir=target.parent) as stage:
        out = Path(stage) / "release"
        digest = unpack(ds, archive, out)
        checksum = sha256(archive)
        out.rename(target)
    return dict(url=url, article_doi=DOI[ds], zip_sha256=checksum, files_sha256=digest)


def uclm_mask(array):
    require(array.ndim == 3 and array.shape[2] == 3, "Expected RGB label")
    red, green, blue = array.transpose(2, 0, 1)
    valid = ((red == 0) | (red == 255)) & ((green == 0) | (green == 255))
    require(valid.all() and not blue.any() and not (red & green).any(), "Unknown BUS-UCLM label")
    return red | green


def normalize(ds, raw, target):
    """Create one binary mask per image, and a case map for clustered evaluation."""
    images, masks = target / "images", target / "masks"
    images.mkdir(parents=True)
    masks.mkdir()
    if ds == "bus_uclm":
        with (raw / "INFO.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
        labels = {r["Image"]: r["Label"] for r in rows}
        require(
            len(rows) == len(labels) == 683
            and Counter(labels.values()) == {"Normal": 419, "Benign": 174, "Malignant": 90},
            "Unexpected BUS-UCLM metadata",
        )
        for d in ("images", "masks"):
            require({p.name for p in (raw / d).glob("*.png")} == labels.keys(), "BUS-UCLM pairing error")
        paths = sorted((raw / "images").glob("*.png"))
    else:
        require(ds == "breast", "Unknown external release")
        paths = [raw / f"case{k:03d}.png" for k in range(1, 257)]
    cases, normals, excluded = {}, [], []
    for p in paths:
        key = p.stem
        with Image.open(p) as img:
            shape = img.height, img.width
        if ds == "bus_uclm":
            require(re.fullmatch(r"[A-Z]{4}_[0-9]{3}", key), "Invalid BUS-UCLM case code")
            with Image.open(raw / "masks" / p.name) as m:
                binary = uclm_mask(np.asarray(m))
            require(bool(binary.any()) == (labels[p.name] != "Normal"), "BUS-UCLM lesion status mismatch")
            if binary.shape != shape:
                excluded.append(key)
                continue
            cases[key] = key.split("_")[0]
        else:
            binary = np.zeros(shape, dtype=np.uint8)
            for mask in sorted(raw.glob(key + "_tumor*.png")):
                with Image.open(mask) as m:
                    a = np.asarray(m.convert("L"))
                require(a.shape == shape and a.any(), "Invalid BrEaST tumor mask")
                binary[a > 0] = 255
            cases[key] = key
        if not binary.any():
            normals.append(key)
        (images / p.name).symlink_to(p.resolve())
        Image.fromarray(binary).save(masks / f"{key}_mask.png")
    if ds == "breast":
        require(normals == ["case045", "case061", "case209", "case213"], "BrEaST tumor mask missing")
    else:
        # All 13 frames of this study are differently cropped from their masks in v3.
        # Exclude the whole study before inference. Resizing would assume unknown offsets.
        require(excluded == [f"HESN_{k:03d}" for k in range(13)], "Unexpected misregistered study")
        require(len(set(cases.values())) == 37 and len(normals) == 410, "Unexpected BUS-UCLM counts")
    with (target / "bus_data.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Case"])
        w.writerows(cases.items())
    return cases, set(normals)


def prepare(cache, work, online=True):
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    dirs, meta, extra = {}, {}, {}
    for ds in URLS:
        raw = work / (ds + "_raw")
        meta[ds] = fetch(ds, cache, raw, online)
        dirs[ds] = raw
        if ds in ("breast", "bus_uclm"):
            dirs[ds] = work / ds
            extra[ds] = normalize(ds, raw, dirs[ds])
            if ds == "bus_uclm":
                meta[ds].update(
                    released=683,
                    retained=670,
                    excluded=13,
                    excluded_cases=1,
                    reason="Image and mask dimensions disagree (4 lesion, 9 normal)",
                )
        print("Verified", ds, meta[ds]["files_sha256"][:12], flush=True)
    return dirs, meta, extra
