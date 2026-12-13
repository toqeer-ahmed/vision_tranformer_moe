"""Generate SAM_Family_Kaggle_T4.ipynb (keeps the notebook reviewable as plain Python).

    python sam_research/notebooks/build_notebook.py
"""

import json
import os

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md(r"""
# SAM family on breast ultrasound — Kaggle T4 notebook

Runs the experiments of `sam_research/SAM_EXPERIMENTAL_PROTOCOL.md`. Each experiment gets its own table, and they are never pooled:

| Exp | Condition | Ground truth at inference? |
|---|---|---|
| 1 | **Oracle-prompted segmentation performance** (box from the GT mask) | **yes**: a box per lesion |
| 2 | Automatic segmentation (AMG + rule R1; SAM 3 text) | no |
| 3 | Predicted-box prompting (v2.1 Swin → box → SAM) | no |

**Before running:**
1. Set Accelerator to **GPU T4 x1** and turn Internet **on**.
2. Attach the BUSI dataset (`benign/ malignant/ normal/`) and the BUS-BRA dataset.
3. *MedSAM:* download `medsam_vit_b.pth` yourself from the official Google Drive folder linked in the MedSAM README, then attach it as a private dataset named `medsam-vit-b`.
4. *SAM 3:* request access at huggingface.co/facebook/sam3 with **your own** account. Then add a Kaggle Secret named `HF_TOKEN` (Add-ons → Secrets). The notebook never prints it.
5. *Exp 3:* attach the Output of the protocol v2.1 notebook version that still holds the `best_model.pth` files (`KEEP_CHECKPOINTS = True` there). Then set `GENERATOR_RUNS`.

**Order:** first run with `MODE = "pilot"` (about 20 min). Check the feasibility table, then rerun with `MODE = "full"`. The pilot is for runtime, memory and bugs only. **No rule, threshold, prompt or margin is chosen from pilot metrics.**
""")

code(r'''
# 1. SETTINGS — edit here only
REPO_URL = "https://github.com/toqeer-ahmed/vision_tranformer_moe.git"
REPO_REF = "main"            # branch / tag / commit holding sam_research/ (recorded in every run)
CODE_DIR = None              # alternative to git: attached dataset holding the repo, e.g. "/kaggle/input/vtr-code"

MODE = "pilot"               # "pilot" (20 + 20 images) or "full"
MODELS = ["boxfill_box", "boxfill_ellipse", "sam_vit_b", "medsam_vit_b", "sam2.1_hiera_small",
          "sam_vit_h", "sam2.1_hiera_large", "sam_vit_l", "sam2.1_hiera_tiny", "sam2.1_hiera_base_plus", "sam3"]
CONDITIONS = ["oracle", "auto", "predicted"]
DATASETS = ["busi", "busbra"]

GENERATOR_RUNS = None        # e.g. "/kaggle/input/<v2.1 output>/protocol_v2_1_runs/swin_vanilla"
OUT_ROOT = "/kaggle/working/sam_runs"
RESUME_FROM = None           # previous session's /kaggle/working output (finished runs are skipped)
TIME_BUDGET_H = 11.0
SAVE_MASKS = True            # needed for figures + recomputation; BUSI masks must stay private
BUSI_ROOT = None             # auto-detected if None
BUSBRA_ROOT = None

# Adopted full-run plan (protocol section 10, 2026-12-13). With MODE = "full", set SESSION to 1, 2 or 3 and run it with
# "Save Version -> Save & Run All" so the Output is kept. Sessions 2 and 3 need RESUME_FROM = the previous session's
# attached Output (e.g. "/kaggle/input/<this-notebook>"). If a session hits TIME_BUDGET_H, run the same SESSION again
# with RESUME_FROM: finished runs are skipped. SESSION = None runs every model x condition in MODELS x CONDITIONS.
SESSION = None
SESSIONS = {   # condition -> models run under it in that session
    1: {"oracle": MODELS},                                               # Exp 1, all models (~5-6 h)
    2: {"auto": ["sam_vit_h", "sam3"]},                                  # Exp 2 full: SAM ViT-H (+ SAM 3 text) (~7.5 h)
    3: {"auto": ["sam2.1_hiera_large"], "predicted": MODELS},            # Exp 2 SAM 2.1-L (~4.5 h) + Exp 3 if GENERATOR_RUNS set
}
PLAN = {c: list(MODELS) for c in CONDITIONS}
if SESSION is not None:
    assert MODE == "full", "SESSION presets are for MODE = 'full'"
    PLAN = {c: list(ms) for c, ms in SESSIONS[SESSION].items()}
    CONDITIONS = list(PLAN)
    MODELS = [m for m in MODELS if any(m in ms for ms in PLAN.values())]   # only what this session needs is installed
    print(f"session {SESSION}:", PLAN)
''')

code(r'''
# 2. CODE, ENVIRONMENT, GPU
import os, sys, subprocess, time, shutil, json, glob, hashlib
T_START = time.time()
os.chdir("/kaggle/working")
REPO = "/kaggle/working/vision_transformer_research"
if CODE_DIR:
    shutil.rmtree(REPO, ignore_errors=True); shutil.copytree(CODE_DIR, REPO)
    COMMIT = "code-dataset:" + CODE_DIR
else:
    if not os.path.exists(REPO):
        subprocess.run(["git", "clone", "--quiet", REPO_URL, REPO], check=True)
    subprocess.run(["git", "-C", REPO, "fetch", "--quiet", "--all", "--tags"], check=False)
    # a branch name must resolve to the freshly fetched remote branch, not a stale local copy
    remote = subprocess.run(["git", "-C", REPO, "rev-parse", "--verify", "--quiet", f"origin/{REPO_REF}"],
                            capture_output=True, text=True).returncode == 0
    subprocess.run(["git", "-C", REPO, "checkout", "--quiet", "--detach", f"origin/{REPO_REF}" if remote else REPO_REF],
                   check=True)
    COMMIT = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("code:", COMMIT)
assert os.path.isdir(os.path.join(REPO, "sam_research")), "sam_research/ missing in this ref"
os.chdir(REPO); sys.path.insert(0, REPO)
for m in [m for m in sys.modules if m == "datasets" or m.startswith("datasets.")]:
    del sys.modules[m]
def pip(*a): subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=True)
pip("-r", "requirements.txt"); pip("scikit-image", "pycocotools", "huggingface_hub")
pip("numpy>=2")   # Kaggle OpenCV 4.13 needs numpy 2; also repairs a session where an earlier run downgraded it
import torch
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4"
print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
''')

code(r'''
# 3. OFFICIAL MODEL CODE (pinned by recorded commit; installed only for families requested)
THIRD = "/kaggle/working/third_party"; os.makedirs(THIRD, exist_ok=True)
FAMILIES = set()
import yaml
for m in MODELS:
    FAMILIES.add(yaml.safe_load(open(f"sam_research/configs/models/{m}.yaml"))["family"])
def clone(url, name):
    d = os.path.join(THIRD, name)
    if not os.path.exists(d):
        subprocess.run(["git", "clone", "--quiet", url, d], check=True)
    return d, subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
THIRD_PARTY = {}
if FAMILIES & {"sam", "medsam"}:
    d, c = clone("https://github.com/facebookresearch/segment-anything.git", "segment-anything")
    pip("-e", d); THIRD_PARTY["segment-anything"] = c
if "sam2.1" in FAMILIES:
    d, c = clone("https://github.com/facebookresearch/sam2.git", "sam2")
    env = dict(os.environ, SAM2_BUILD_CUDA="0")          # official option: skip CUDA extension (post-proc only)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", d], check=True, env=env)
    THIRD_PARTY["sam2"] = c
HF_OK = False
if "sam3" in FAMILIES:
    try:                                                   # gated checkpoint: only install SAM 3 if access works
        from kaggle_secrets import UserSecretsClient
        from huggingface_hub import login
        login(token=UserSecretsClient().get_secret("HF_TOKEN"))   # value never printed
        HF_OK = True
    except Exception as e:
        print(f"SAM 3 unavailable ({type(e).__name__}): add the HF_TOKEN secret after access is granted."
              " SAM 3 rows will be reported as NOT RUN; SAM 3 code not installed.")
if HF_OK:
    d, c = clone("https://github.com/facebookresearch/sam3.git", "sam3")
    # sam3 pins numpy<2, which breaks Kaggle's OpenCV 4.13 (needs numpy>=2). Install the package
    # without its dependency pins and add the remaining declared dependencies explicitly.
    pip("--no-deps", "-e", d)
    pip("timm>=1.0.17", "tqdm", "ftfy==6.1.1", "regex", "iopath>=0.1.10", "typing_extensions", "huggingface_hub")
    THIRD_PARTY["sam3"] = c
    THIRD_PARTY["sam3_install_note"] = "installed --no-deps; declared numpy<2 pin not applied (deviation logged)"
# environment guard: a fresh subprocess must import numpy + cv2 (run.py runs in subprocesses)
chk = subprocess.run([sys.executable, "-c", "import numpy, cv2, albumentations; print(numpy.__version__, cv2.__version__)"],
                     capture_output=True, text=True)
assert chk.returncode == 0, "numpy/OpenCV broken: Session -> Restart session, then run all again\n" + chk.stderr[-1500:]
print("numpy / cv2:", chk.stdout.strip())
THIRD_PARTY["numpy_cv2"] = chk.stdout.strip()
print(json.dumps(THIRD_PARTY, indent=1))
json.dump({"repo": COMMIT, "third_party": THIRD_PARTY}, open("/kaggle/working/code_versions.json", "w"), indent=1)
''')

code(r'''
# 4. CHECKPOINTS (official URLs only; sha256 recorded; nothing is invented)
CKPT = "/kaggle/working/checkpoints"; os.makedirs(CKPT, exist_ok=True)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
CKPT_INFO = {}
for m in list(MODELS):
    cfg = yaml.safe_load(open(f"sam_research/configs/models/{m}.yaml"))
    path, url = cfg.get("checkpoint"), cfg.get("checkpoint_url", "")
    if cfg["family"] == "boxfill":
        continue
    if cfg["family"] == "sam3":
        if HF_OK:
            CKPT_INFO[m] = {"source": url, "note": "downloaded by official builder from HF"}
        else:
            MODELS = [x for x in MODELS if x != m]
        continue
    if cfg["family"] == "medsam":
        if not os.path.exists(path):
            print(f"MedSAM checkpoint not attached at {path}: MedSAM rows reported as NOT RUN.")
            MODELS = [x for x in MODELS if x != m]; continue
    elif not os.path.exists(path):
        subprocess.run(["wget", "-q", "-O", path, url], check=True)
    CKPT_INFO[m] = {"path": path, "source": url, "sha256": sha256(path), "bytes": os.path.getsize(path)}
    print(m, CKPT_INFO[m]["sha256"][:16], round(CKPT_INFO[m]["bytes"] / 2**20), "MiB")
json.dump(CKPT_INFO, open("/kaggle/working/checkpoints.json", "w"), indent=1)
print("models to run:", MODELS)
''')

code(r'''
# 5. DATASETS (same discovery as protocol v2.1; bus_data.csv copied so patient IDs are kept)
from collections import Counter
from protocol_v2.files import discover_samples, summarize_samples
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
def _norm(n): return n.lower().replace("-", "").replace("_", "").replace(" ", "")
def _skip(root):
    # never treat code / result / checkpoint folders (e.g. an attached code dataset) as data
    low = root.lower()
    return ("checkpoint" in low or "sam_research" in low or "protocol_v2" in low
            or os.path.exists(os.path.join(root, "requirements.txt")))
def _has_busbra_content(d):
    for r, ds, fs in os.walk(d, followlinks=True):
        if "bus_data.csv" in fs or any(f.lower().startswith("bus_") and f.lower().endswith(IMG_EXT) for f in fs):
            return True
    return False
def find_busi_root():
    if BUSI_ROOT: return BUSI_ROOT
    for root, dirs, _ in os.walk("/kaggle/input", followlinks=True):
        if _skip(root) or "busbra" in _norm(root): dirs[:] = []; continue
        if {"benign", "malignant", "normal"} <= set(dirs): return root
    raise SystemExit("BUSI not found")
def find_busbra_root():
    if BUSBRA_ROOT: return BUSBRA_ROOT
    hits = []
    for r, ds, _ in os.walk("/kaggle/input", followlinks=True):
        if _skip(r): ds[:] = []; continue
        hits += [os.path.join(r, d) for d in ds if "busbra" in _norm(d)]
    hits = [h for h in hits if not any(h.startswith(o + os.sep) for o in hits)]
    hits = [h for h in hits if _has_busbra_content(h)]
    if len(hits) != 1: raise SystemExit(f"need one BUS-BRA folder, found {hits}: set BUSBRA_ROOT")
    return hits[0]
def build_busbra_flat(src, dst="/kaggle/working/data/busbra"):
    shutil.rmtree(dst, ignore_errors=True); os.makedirs(f"{dst}/images"); os.makedirs(f"{dst}/masks")
    seen, csv_path = {}, None
    for root, dirs, files in os.walk(src, followlinks=True):
        dirs.sort()
        for f in sorted(files):
            low, p = f.lower(), os.path.join(root, f)
            if f == "bus_data.csv" and csv_path is None: csv_path = p
            if not low.endswith(IMG_EXT): continue
            sub = "images" if low.startswith("bus_") else "masks" if low.startswith("mask_") else None
            if sub and f not in seen:
                seen[f] = p; os.symlink(p, os.path.join(dst, sub, f))
    assert csv_path, "bus_data.csv not found: patient-level aggregation needs it"
    shutil.copy(csv_path, os.path.join(dst, "bus_data.csv"))
    return dst
BUSI_DIR = find_busi_root(); BUSBRA_DIR = build_busbra_flat(find_busbra_root())
busi = discover_samples(BUSI_DIR); busbra = discover_samples(BUSBRA_DIR)
print("BUSI", summarize_samples(busi)); print("BUS-BRA", summarize_samples(busbra))
assert len(busi) == 780 and len(busbra) == 1875, "unexpected dataset size: stop and check"
SPLIT_FILE = "splits/busi_5fold_v1.json"
from protocol_v2.splits import split_sha256, load_split, verify_split
verify_split(load_split(SPLIT_FILE), busi)
assert split_sha256(SPLIT_FILE) == "2d434d7b91d63520853595b61830d924d4f132cbf93ad502de6e4fcdbefd05a1"
DATA = {"busi": BUSI_DIR, "busbra": BUSBRA_DIR}
''')

code(r'''
# 6. UNIT TESTS (CPU logic; must pass before any GPU run)
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "sam_research/tests", "-p", "no:cacheprovider"],
                   capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-1000:])
assert r.returncode == 0, "sam_research tests failed: do not run experiments"
''')

code(r'''
# 7. PILOT ID LISTS (deterministic, declared; pilot images remain part of the full evaluation)
os.makedirs("/kaggle/working/ids", exist_ok=True)
def first(samples, label, n): return [s.sample_id for s in samples if s.label == label][:n]
PILOT = {"busi": first(busi, "benign", 8) + first(busi, "malignant", 8) + first(busi, "normal", 4),
         "busbra": [s.sample_id for s in busbra][::94][:20]}
for k, v in PILOT.items():
    open(f"/kaggle/working/ids/pilot_{k}.txt", "w").write("\n".join(v))
print({k: len(v) for k, v in PILOT.items()})
''')

code(r'''
# 8. EXP 3 BOX GENERATOR (v2.1 Swin checkpoints -> predicted masks; scored separately)
GEN_OUT = "/kaggle/working/generator_masks"
if "predicted" in CONDITIONS:
    if GENERATOR_RUNS and glob.glob(os.path.join(GENERATOR_RUNS, "fold*_seed42", "best_model.pth")):
        if not os.path.exists(os.path.join(GEN_OUT, "generator_summary.json")):
            subprocess.run([sys.executable, "-m", "sam_research.box_generator", "--runs_root", GENERATOR_RUNS,
                            "--busi_dir", BUSI_DIR, "--busbra_dir", BUSBRA_DIR, "--split_file", SPLIT_FILE,
                            "--out", GEN_OUT], check=True)
        print(json.dumps(json.load(open(os.path.join(GEN_OUT, "generator_summary.json"))), indent=1)[:3000])
    else:
        print("No v2.1 checkpoints attached: Exp 3 NOT RUN in this session (see SAM_NEXT_STEPS.md).")
        CONDITIONS = [c for c in CONDITIONS if c != "predicted"]
''')

code(r'''
# 9. RUN MATRIX (resumable; one subprocess per model x condition x dataset)
if RESUME_FROM:
    for meta in glob.glob(os.path.join(RESUME_FROM, "sam_runs", "*", "*", "*", "run_metadata.json")):
        src = os.path.dirname(meta); dst = os.path.join(OUT_ROOT, os.path.relpath(src, os.path.join(RESUME_FROM, "sam_runs")))
        if not os.path.exists(dst): shutil.copytree(src, dst)
SUPPORT = {"boxfill": {"oracle", "predicted"}, "sam": {"oracle", "auto", "predicted"},
           "medsam": {"oracle", "predicted"}, "sam2.1": {"oracle", "auto", "predicted"},
           "sam3": {"oracle", "auto", "predicted"}}
out_root = OUT_ROOT + ("_pilot" if MODE == "pilot" else "")
LOG = []
for m in MODELS:
    fam = yaml.safe_load(open(f"sam_research/configs/models/{m}.yaml"))["family"]
    for cond in CONDITIONS:
        if m not in PLAN.get(cond, []):
            continue                                       # not part of this session's plan
        if cond not in SUPPORT[fam]:
            LOG.append({"model": m, "condition": cond, "status": "UNSUPPORTED"}); continue
        for ds in DATASETS:
            run_dir = os.path.join(out_root, m, cond, ds)
            if os.path.exists(os.path.join(run_dir, "run_metadata.json")):
                LOG.append({"model": m, "condition": cond, "dataset": ds, "status": "done-before"}); continue
            if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
                print("time budget reached: save version, resume with RESUME_FROM"); break
            cmd = [sys.executable, "-m", "sam_research.run", "--model_cfg", f"sam_research/configs/models/{m}.yaml",
                   "--condition", cond, "--dataset", ds, "--data_dir", DATA[ds], "--out", out_root,
                   "--split_file", SPLIT_FILE, "--progress", "200"]
            if MODE == "pilot": cmd += ["--ids_file", f"/kaggle/working/ids/pilot_{ds}.txt"]
            if cond == "predicted": cmd += ["--pred_mask_dir", os.path.join(GEN_OUT, ds)]
            if not SAVE_MASKS: cmd += ["--no_masks"]
            t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
            ok = r.returncode == 0
            LOG.append({"model": m, "condition": cond, "dataset": ds, "status": "ok" if ok else "FAILED",
                        "minutes": round((time.time() - t) / 60, 2), "stderr_tail": "" if ok else r.stderr[-800:]})
            print({k: v for k, v in LOG[-1].items() if k != "stderr_tail"}, flush=True)
            if not ok: print(r.stderr[-2500:])
            torch.cuda.empty_cache()
json.dump(LOG, open(os.path.join("/kaggle/working", f"run_log_{MODE}.json"), "w"), indent=1)
''')

code(r'''
# 10. FEASIBILITY TABLE (runtime / memory / storage per run) and projected full cost
import pandas as pd
rows = []
for meta in glob.glob(os.path.join(out_root, "*", "*", "*", "run_metadata.json")):
    d = json.load(open(meta)); mdir = os.path.dirname(meta)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(mdir) for f in fs)
    # model = config name (sam_vit_h), not the family (sam)
    rows.append({"model": d["model_cfg"]["name"], "condition": d["condition"], "dataset": d["dataset"],
                 "n": d["n_images"], "embed_s_per_img": round(d["timing_s"]["embed_per_image"], 3),
                 "prompt_s_per_img": round(d["timing_s"]["prompting_per_image"], 3),
                 "total_min": round(d["timing_s"]["total"] / 60, 2), "peak_gpu_mib": d["peak_gpu_mem_mb"],
                 "storage_mib": round(size / 2**20, 1)})
feas = pd.DataFrame(rows).sort_values(["model", "condition", "dataset"])
N_FULL = {"busi": 780, "busbra": 1875}
feas["projected_full_min"] = [round(r.total_min / r.n * N_FULL[r.dataset], 1) for r in feas.itertuples()]
feas.to_csv(f"/kaggle/working/feasibility_{MODE}.csv", index=False)
pd.set_option("display.width", 250); print(feas.to_string(index=False))
print("projected full matrix (h):", round(feas.projected_full_min.sum() / 60, 2))
''')

code(r'''
# 11. TABLES (separate per experiment, recomputed from per_image.csv) + BUS-BRA figures
REPORT = os.path.join("/kaggle/working", f"sam_report_{MODE}")
subprocess.run([sys.executable, "-m", "sam_research.report", "--runs", out_root, "--out", REPORT,
                "--busbra_meta", os.path.join(BUSBRA_DIR, "bus_data.csv")], check=True)
subprocess.run([sys.executable, "-m", "sam_research.check_busbra_boxes", BUSBRA_DIR,
                os.path.join(REPORT, "busbra_bbox_check.json")], check=True)
if MODE == "full" and "predicted" in CONDITIONS:      # pre-declared primary analysis (protocol section 7)
    subprocess.run([sys.executable, "-m", "sam_research.stats", "--runs", out_root, "--generator", GEN_OUT,
                    "--out", REPORT], check=False)
for f in sorted(glob.glob(os.path.join(REPORT, "exp*.csv"))):
    t = pd.read_csv(f)
    print("\n==", os.path.basename(f)); print(t[[c for c in ("model", "variant", "n_lesion", "dice_mean", "dice_sd",
          "dice_ci_lo", "dice_ci_hi", "det_iou50", "normal_fp_gt1pct", "empty_pred_rate") if c in t]].round(4).to_string(index=False))
# figures with BUS-BRA pixels only (BUSI images may not be redistributed)
vars_ = [f"{m}/oracle/busbra/margin05" for m in MODELS if os.path.exists(os.path.join(out_root, m, "oracle", "busbra", "margin05", "per_image.csv"))]
if len(vars_) >= 2 and SAVE_MASKS:
    for sel in ("worst", "disagree", "median"):
        subprocess.run([sys.executable, "-m", "sam_research.visualization", "--runs", out_root, "--dataset", "busbra",
                        "--data_dir", BUSBRA_DIR, "--variants", *vars_[:6], "--select", sel, "--n", "8",
                        "--out", os.path.join(REPORT, f"fig_busbra_oracle_{sel}.png")], check=False)
''')

code(r'''
# 12. PACKAGE: results zip (CSV/JSON/BUS-BRA figures, no BUSI pixels) and a separate masks zip
import zipfile
def zipdir(zpath, roots, keep):
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root in roots:
            for r, _, fs in os.walk(root):
                for f in fs:
                    p = os.path.join(r, f)
                    if keep(p): z.write(p, os.path.relpath(p, "/kaggle/working"))
    print(zpath, round(os.path.getsize(zpath) / 2**20, 1), "MiB")
extra = [p for p in glob.glob("/kaggle/working/*.json") + glob.glob("/kaggle/working/*.csv")]
with open("/kaggle/working/_extra.txt", "w") as f: f.write("\n".join(extra))
zipdir(f"/kaggle/working/sam_results_{MODE}.zip", [out_root, REPORT, "/kaggle/working/ids", GEN_OUT] ,
       lambda p: (p.endswith((".csv", ".json", ".txt")) or (p.endswith(".png") and "fig_busbra" in p)) and "/masks/" not in p
                 and not (GEN_OUT in p and p.endswith(".png")))
with zipfile.ZipFile(f"/kaggle/working/sam_results_{MODE}.zip", "a") as z:
    for p in extra: z.write(p, os.path.basename(p))
if SAVE_MASKS:
    zipdir(f"/kaggle/working/sam_masks_{MODE}_PRIVATE.zip", [out_root, GEN_OUT], lambda p: p.endswith(".png"))
print("Do NOT commit the *_PRIVATE.zip or any BUSI-derived image to the public repository.")
''')

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SAM_Family_Kaggle_T4.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", out)
