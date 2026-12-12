"""Independent re-derivation of every number in PROTOCOL_V2_1_RESULTS.md from raw per-image CSVs.
Deliberately does NOT use the CSV dice/iou/precision/recall columns for the headline numbers: it
rebuilds them from tp/fp/fn/tn, and cross-checks GT areas / image sizes against the local BUSI masks.
Usage: python -I indep_verify.py <v21_root> <v20_root> <split_json> <busi_raw_dir> <busbra_dir>"""
import json, os, sys, math, itertools, glob, re
import numpy as np, pandas as pd
from PIL import Image
from scipy import stats

V21, V20, SPLIT, BUSI, BRA = sys.argv[1:6]
M = ["swin_vanilla", "swin_standard_moe", "unet", "attention_unet", "resnet50_unet"]
S = dict(swin_vanilla="Swin", swin_standard_moe="SwinMoE", unet="UNet", attention_unet="AttUNet", resnet50_unet="R50UNet")
split = json.load(open(SPLIT))
F = range(5)
out = {}


def load(root, m, f, tag):
    return pd.read_csv(os.path.join(root, m, f"fold{f}_seed42", f"{tag}_per_image.csv"))


# ---------------------------------------------------------------- A. row-level internal consistency
print("== A. row-level consistency (dice/iou/prec/rec/area/detected/fp rebuilt from tp,fp,fn)")
worst = {}
for root, name in ((V21, "v2.1"), (V20, "v2.0")):
    for m in M:
        for f in F:
            for tag in ("busi_test", "busbra"):
                d = load(root, m, f, tag)
                tp, fp, fn = d.tp.astype(float), d.fp.astype(float), d.fn.astype(float)
                both_empty = (tp + fp + fn) == 0
                dice = np.where(both_empty, 1.0, 2 * tp / (2 * tp + fp + fn).replace(0, np.nan))
                iou = np.where(both_empty, 1.0, tp / (tp + fp + fn).replace(0, np.nan))
                chk = {
                    "dice": np.nanmax(np.abs(dice - d.dice)),
                    "iou": np.nanmax(np.abs(iou - d.iou)),
                    "gt_area": (d.gt_area != d.tp + d.fn).sum(),
                    "pred_area": (d.pred_area != d.tp + d.fp).sum(),
                    "prec": np.nanmax(np.abs(tp / (tp + fp).replace(0, np.nan) - d.precision)),
                    "rec": np.nanmax(np.abs(tp / (tp + fn).replace(0, np.nan) - d.recall)),
                    "detected": ((d.gt_area > 0) & ((d.tp > 0).astype(float) != d.detected)).sum(),
                    "fp_img": ((d.gt_area == 0) & ((d.pred_area > 0).astype(float) != d.false_positive_image)).sum(),
                }
                for k, v in chk.items():
                    worst[(name, k)] = max(worst.get((name, k), 0), float(np.nan_to_num(v)))
print({f"{a}:{b}": v for (a, b), v in worst.items()})

# ---------------------------------------------------------------- B. GT vs local masks
print("\n== B. GT area and native size vs local BUSI masks (all masks OR-merged, >127)")
local = {}
for cls in ("benign", "malignant", "normal"):
    for p in glob.glob(os.path.join(BUSI, cls, "*.png")):
        stem = os.path.splitext(os.path.basename(p))[0]
        mm = re.match(r"^(.+?)_mask(?:_\d+)?$", stem)
        if mm:
            local.setdefault(mm.group(1), {"masks": []})["masks"].append(p)
        else:
            local.setdefault(stem, {"masks": []})["img"] = p
gt_local = {}
for sid, v in local.items():
    im = Image.open(v["img"])
    W, H = im.size
    u = np.zeros((H, W), bool)
    for mp in v["masks"]:
        a = np.array(Image.open(mp).convert("L"))
        if a.shape != (H, W):
            a = np.array(Image.open(mp).convert("L").resize((W, H), Image.NEAREST))
        u |= a > 127
    gt_local[sid] = (int(u.sum()), H * W, len(v["masks"]))
print("local BUSI images:", len(gt_local), "masks:", sum(x[2] for x in gt_local.values()),
      "multi-mask images:", sum(x[2] > 1 for x in gt_local.values()))
bad_area = bad_size = 0
for m in M:
    for f in F:
        d = load(V21, m, f, "busi_test")
        for r in d.itertuples():
            a, n, _ = gt_local[r.id]
            bad_area += a != r.gt_area
            bad_size += n != (r.tp + r.fp + r.fn + r.tn)
print("BUSI rows with GT area != local merged mask:", bad_area, "; with pixel count != native H*W:", bad_size)
# BUS-BRA: check GT area for a deterministic sample of 200 images (full set is 1875 x 25 rows)
bra_masks = {os.path.basename(p): p for p in glob.glob(os.path.join(BRA, "**", "mask_*.png"), recursive=True)}
d = load(V21, "swin_vanilla", 0, "busbra")
bad = 0; checked = 0
for r in d.itertuples():
    k = r.id.replace("bus_", "mask_") + ".png"
    if k in bra_masks:
        a = np.array(Image.open(bra_masks[k]).convert("L")) > 127
        checked += 1
        bad += (int(a.sum()) != r.gt_area) or (a.size != r.tp + r.fp + r.fn + r.tn)
print(f"BUS-BRA: {checked} masks found locally; rows with GT area or size mismatch: {bad}")
gt_bra = d.set_index("id").gt_area
gt_consistent = all((load(V21, m, f, "busbra").set_index("id").gt_area.loc[gt_bra.index] == gt_bra).all() for m in M for f in F)
print("BUS-BRA GT areas identical across all 25 runs:", gt_consistent)


# ---------------------------------------------------------------- C. fold summaries from tp/fp/fn
def summ(d):
    tp, fp, fn = d.tp.astype(float), d.fp.astype(float), d.fn.astype(float)
    dice = np.where((tp + fp + fn) == 0, 1.0, 2 * tp / np.maximum(2 * tp + fp + fn, 1))
    iou = np.where((tp + fp + fn) == 0, 1.0, tp / np.maximum(tp + fp + fn, 1))
    les = (d.gt_area > 0).values
    emp = ~les
    pa = d.pred_area.values
    r = dict(
        dice_all=dice.mean(), dice_les=dice[les].mean(), iou_les=iou[les].mean(),
        pooled_dice=2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()),
        pooled_prec=tp.sum() / (tp.sum() + fp.sum()),
        rec_les=(tp[les] / (tp[les] + fn[les])).mean(),
        prec_les_condpred=np.nanmean(np.where(pa[les] > 0, tp[les] / np.maximum(pa[les], 1), np.nan)),
        det=(tp[les] > 0).mean(), nearzero=(dice[les] < 0.1).mean(),
        miss=(pa[les] == 0).mean(),
        area_ratio_med=np.median(pa[les] / d.gt_area.values[les]),
    )
    if emp.any():
        r["fp_rate"] = (pa[emp] > 0).mean()
        r["n_emp"] = int(emp.sum())
    return r


R, R0 = {}, {}
for m in M:
    for f in F:
        for tag in ("busi_test", "busbra"):
            R[(m, f, tag)] = summ(load(V21, m, f, tag))
            R0[(m, f, tag)] = summ(load(V20, m, f, tag))
# metrics.json agreement
md = 0
for m in M:
    for f in F:
        mj = json.load(open(os.path.join(V21, m, f"fold{f}_seed42", "metrics.json")))
        for tag in ("busi_test", "busbra"):
            r = R[(m, f, tag)]
            for a, b in (("dice_all", "img_dice_all"), ("dice_les", "img_dice_lesion"), ("iou_les", "img_iou_lesion"),
                         ("pooled_dice", "pooled_fg_dice"), ("rec_les", "img_recall_lesion"),
                         ("prec_les_condpred", "img_precision_lesion"), ("det", "detection_rate"),
                         ("area_ratio_med", "img_area_ratio_median")):
                md = max(md, abs(r[a] - mj[tag][b]))
            if "fp_rate" in r:
                md = max(md, abs(r["fp_rate"] - mj[tag]["empty_image_fp_rate"]))
print("\n== C. max |independent - metrics.json| =", f"{md:.2e}")

# reported numbers (PROTOCOL_V2_1_RESULTS.md section 3), mean,sd in %
REP = {
    "swin_vanilla": dict(busi_dice_all=(70.7, 3.9), busi_dice_les=(72.3, 2.6), busi_pooled=(76.6, 3.0), fp=(37.1, 10.0), bra_dice=(69.2, 1.8), bra_iou=(57.3, 1.5), bra_rec=(81.3, 4.0), bra_prec=(67.9, 2.7), bra_det=(94.8, 2.4)),
    "swin_standard_moe": dict(busi_dice_all=(68.7, 5.4), busi_dice_les=(71.2, 4.0), busi_pooled=(75.1, 4.3), fp=(42.9, 13.5), bra_dice=(68.8, 3.7), bra_iou=(56.5, 3.7), bra_rec=(82.0, 3.3), bra_prec=(65.9, 3.7), bra_det=(96.3, 1.4)),
    "unet": dict(busi_dice_all=(67.1, 4.0), busi_dice_les=(70.1, 3.4), busi_pooled=(71.0, 5.9), fp=(46.7, 16.5), bra_dice=(60.3, 5.4), bra_iou=(50.4, 4.4), bra_rec=(66.6, 9.0), bra_prec=(74.0, 5.6), bra_det=(86.1, 6.1)),
    "attention_unet": dict(busi_dice_all=(68.5, 3.3), busi_dice_les=(70.6, 2.1), busi_pooled=(72.6, 3.4), fp=(41.6, 13.8), bra_dice=(57.7, 5.3), bra_iou=(48.8, 4.3), bra_rec=(61.2, 7.8), bra_prec=(78.5, 3.4), bra_det=(81.5, 6.4)),
    "resnet50_unet": dict(busi_dice_all=(73.4, 4.0), busi_dice_les=(74.0, 3.3), busi_pooled=(74.7, 4.4), fp=(30.1, 15.1), bra_dice=(57.6, 6.0), bra_iou=(49.2, 5.3), bra_rec=(63.0, 8.5), bra_prec=(78.1, 3.5), bra_det=(76.4, 7.0)),
}
MAP = dict(busi_dice_all=("busi_test", "dice_all"), busi_dice_les=("busi_test", "dice_les"), busi_pooled=("busi_test", "pooled_dice"),
           fp=("busi_test", "fp_rate"), bra_dice=("busbra", "dice_les"), bra_iou=("busbra", "iou_les"), bra_rec=("busbra", "rec_les"),
           bra_prec=("busbra", "prec_les_condpred"), bra_det=("busbra", "det"))
mism = []
for m in M:
    for k, (mu, sd) in REP[m].items():
        tag, key = MAP[k]
        v = np.array([R[(m, f, tag)][key] for f in F]) * 100
        if abs(round(v.mean(), 1) - mu) > 0.05 or abs(round(v.std(ddof=1), 1) - sd) > 0.05:
            mism.append((m, k, mu, sd, round(v.mean(), 2), round(v.std(ddof=1), 2)))
print("table cells checked:", 5 * 9, "mismatches:", mism or "none")

print("\n== C2. precision conditioning: per-image precision excludes images with no prediction")
for m in M:
    pc = np.mean([R[(m, f, "busbra")]["prec_les_condpred"] for f in F]) * 100
    pp = np.mean([R[(m, f, "busbra")]["pooled_prec"] for f in F]) * 100
    mi = np.mean([R[(m, f, "busbra")]["miss"] for f in F]) * 100
    print(f"{S[m]:8s} reported per-image precision {pc:.1f} | pooled precision {pp:.1f} | images with empty prediction (excluded) {mi:.1f}%")
# precision on images that every model predicted something for (common support), fold-averaged
print("per-image precision on the common subset where all 5 models predict something (fold 0..4 averaged):")
cp = {m: [] for m in M}
for f in F:
    ds = {m: load(V21, m, f, "busbra").set_index("id") for m in M}
    common = set.intersection(*[set(d.index[d.pred_area > 0]) for d in ds.values()])
    for m in M:
        dd = ds[m].loc[sorted(common)]
        cp[m].append((dd.tp / dd.pred_area).mean())
print({S[m]: round(100 * np.mean(v), 1) for m, v in cp.items()}, "common subset size fold0:", len(common))

# ---------------------------------------------------------------- D. detection / near-zero
print("\n== D. detection and near-zero Dice on BUS-BRA, pooled over 5x1875 rows and per fold")
for m in M:
    d = pd.concat([load(V21, m, f, "busbra") for f in F])
    dice = d.dice.values
    det_any = (d.tp > 0).mean()
    det_d01 = (dice >= 0.1).mean()
    det_i05 = (d.iou >= 0.5).mean()
    nz = (dice < 0.1).mean()
    nzf = [R[(m, f, "busbra")]["nearzero"] * 100 for f in F]
    print(f"{S[m]:8s} detection(tp>0) {100*det_any:.1f} | Dice>=0.1 {100*det_d01:.1f} | IoU>=0.5 {100*det_i05:.1f} | near-zero {100*nz:.1f}% (per fold {min(nzf):.1f}-{max(nzf):.1f}) | empty pred {100*(d.pred_area==0).mean():.1f}%")

# ---------------------------------------------------------------- E. normal-image FP
print("\n== E. BUSI normal-image false positives")
for m in M:
    rows = []
    for root in (V20, V21):
        d = pd.concat([load(root, m, f, "busi_test") for f in F])
        e = d[d.gt_area == 0]
        n = e.tp + e.fp + e.fn + e.tn
        frac = e.pred_area / n
        rows.append(dict(n=len(e), pooled=(e.pred_area > 0).mean(), gt1pct=(frac > 0.01).mean(), gt5pct=(frac > 0.05).mean(),
                         med_frac=frac[e.pred_area > 0].median()))
    fm0 = np.array([R0[(m, f, "busi_test")]["fp_rate"] for f in F]); fm1 = np.array([R[(m, f, "busi_test")]["fp_rate"] for f in F])
    print(f"{S[m]:8s} n_normal={rows[1]['n']} | fold-mean v2.0 {100*fm0.mean():.1f} -> v2.1 {100*fm1.mean():.1f} (folds up {int((fm1>fm0).sum())}/5, equal {int((fm1==fm0).sum())}) | pooled v2.1 {100*rows[1]['pooled']:.1f} | FP area >1% of image {100*rows[1]['gt1pct']:.1f} (v2.0 {100*rows[0]['gt1pct']:.1f}) | >5% {100*rows[1]['gt5pct']:.1f} | median FP area {100*rows[1]['med_frac']:.2f}% of image")
nn = [R[(M[0], f, "busi_test")]["n_emp"] for f in F]
print("normal images per test fold:", nn)


# ---------------------------------------------------------------- F. paired tests
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (n - i) * p[k]); adj[k] = min(1.0, run)
    return adj


try:
    from statsmodels.stats.multitest import multipletests
except Exception:
    multipletests = None
ntr = np.array([len(split["folds"][f]["train"]) for f in F]); nte = np.array([len(split["folds"][f]["test"]) for f in F])
rho_nb = float(np.mean(nte / ntr))
print("\n== F. paired fold tests. t crit df=4 =", round(stats.t.ppf(.975, 4), 4), "; Nadeau-Bengio n_test/n_train =", round(rho_nb, 3))
ENDP = [("busi_test", "dice_all"), ("busi_test", "dice_les"), ("busbra", "dice_les")]
allp = {}
for tag, key in ENDP:
    rows = []
    for a, b in itertools.combinations(M, 2):
        x = np.array([R[(a, f, tag)][key] for f in F]); y = np.array([R[(b, f, tag)][key] for f in F])
        d = x - y; n = 5; mu = d.mean(); sd = d.std(ddof=1); se = sd / math.sqrt(n)
        t = mu / se; p = 2 * stats.t.sf(abs(t), n - 1)
        h = stats.t.ppf(.975, n - 1) * se
        se_nb = sd * math.sqrt(1 / n + rho_nb); t_nb = mu / se_nb; p_nb = 2 * stats.t.sf(abs(t_nb), n - 1)
        # exact sign-flip permutation test on the 5 differences
        perm = [abs(np.mean(d * np.array(s))) for s in itertools.product([1, -1], repeat=5)]
        p_perm = np.mean([v >= abs(mu) - 1e-15 for v in perm])
        rows.append(dict(pair=f"{S[a]}-{S[b]}", diff=100 * mu, lo=100 * (mu - h), hi=100 * (mu + h), t=t, p=p, wins=int((d > 0).sum()),
                         median=100 * np.median(d), p_nb=p_nb, lo_nb=100 * (mu - stats.t.ppf(.975, 4) * se_nb), hi_nb=100 * (mu + stats.t.ppf(.975, 4) * se_nb), p_perm=p_perm))
    df = pd.DataFrame(rows).set_index("pair")
    df["holm"] = holm(df.p)
    df["holm_nb"] = holm(df.p_nb)
    df["holm_perm"] = holm(df.p_perm)
    if multipletests:
        assert np.allclose(multipletests(df.p, method="holm")[1], df.holm)
    ref = stats.ttest_rel  # cross-check t/p against scipy
    for (a, b), r in zip(itertools.combinations(M, 2), df.itertuples()):
        x = [R[(a, f, tag)][key] for f in F]; y = [R[(b, f, tag)][key] for f in F]
        tt = ref(x, y); assert abs(tt.pvalue - r.p) < 1e-12
    print(f"--- {tag}:{key}")
    print(df.round(4).to_string())
    allp[(tag, key)] = df
# Holm across all 30 tests (3 endpoints x 10 pairs)
cat = pd.concat({f"{t}:{k}": v for (t, k), v in allp.items()})
cat["holm30"] = holm(cat.p.values); cat["holm30_nb"] = holm(cat.p_nb.values)
print("\nTests with Holm<0.05 within endpoint / across all 30 / NB-corrected within / NB across 30:")
print(cat[(cat.holm < .05) | (cat.holm30 < .05) | (cat.holm_nb < .05)][["diff", "p", "holm", "holm30", "p_nb", "holm_nb", "holm30_nb"]].round(4).to_string())
print("smallest achievable two-sided p: exact sign-flip (n=5) =", 2 / 32, "; Wilcoxon exact (n=5) =", stats.wilcoxon([1, 2, 3, 4, 5]).pvalue)

# TOST equivalence Swin vs MoE on BUS-BRA (paired t, df=4)
x = np.array([R[("swin_vanilla", f, "busbra")]["dice_les"] for f in F]); y = np.array([R[("swin_standard_moe", f, "busbra")]["dice_les"] for f in F])
d = (x - y) * 100; se = d.std(ddof=1) / math.sqrt(5)
print("\nSwin-MoE BUS-BRA per-fold diffs (pp):", np.round(d, 2), "mean %.2f median %.2f" % (d.mean(), np.median(d)))
for marg in (2, 3, 5):
    p1 = stats.t.sf((d.mean() + marg) / se, 4); p2 = stats.t.cdf((d.mean() - marg) / se, 4)
    print(f"TOST margin ±{marg} pp: p = {max(p1, p2):.3f}  (90% CI {d.mean()-stats.t.ppf(.95,4)*se:.2f} to {d.mean()+stats.t.ppf(.95,4)*se:.2f})")
seb = d.std(ddof=1) * math.sqrt(1 / 5 + rho_nb)
print(f"NB-corrected 90% CI {d.mean()-stats.t.ppf(.95,4)*seb:.2f} to {d.mean()+stats.t.ppf(.95,4)*seb:.2f}")
x = np.array([R[("swin_vanilla", f, "busi_test")]["dice_les"] for f in F]); y = np.array([R[("swin_standard_moe", f, "busi_test")]["dice_les"] for f in F])
print("Swin-MoE BUSI lesion per-fold diffs (pp):", np.round((x - y) * 100, 2))

# ---------------------------------------------------------------- G. generalization gaps
print("\n== G. generalization gap = BUSI test lesion Dice - BUS-BRA lesion Dice (pp), per fold")
gaps = {}
for m in M:
    g = np.array([R[(m, f, "busi_test")]["dice_les"] - R[(m, f, "busbra")]["dice_les"] for f in F]) * 100
    gaps[m] = g
    t = stats.ttest_1samp(g, 0)
    h = stats.t.ppf(.975, 4) * g.std(ddof=1) / math.sqrt(5)
    gi = np.array([R[(m, f, "busi_test")]["dice_all"] - R[(m, f, "busbra")]["dice_les"] for f in F]) * 100
    print(f"{S[m]:8s} gap {g.mean():+.2f} (95% CI {g.mean()-h:+.2f}..{g.mean()+h:+.2f}; folds {np.round(g,1)}), p={t.pvalue:.4f}; difference of means of table {np.mean([R[(m,f,'busi_test')]['dice_les'] for f in F])*100 - np.mean([R[(m,f,'busbra')]['dice_les'] for f in F])*100:+.2f}; gap using all-image BUSI Dice {gi.mean():+.2f}")
for a, b in [("resnet50_unet", "swin_vanilla"), ("resnet50_unet", "swin_standard_moe"), ("unet", "swin_vanilla"), ("swin_standard_moe", "swin_vanilla")]:
    t = stats.ttest_rel(gaps[a], gaps[b])
    print(f"gap {S[a]} - gap {S[b]}: {np.mean(gaps[a]-gaps[b]):+.2f} pp, p={t.pvalue:.4f}, folds larger {int((gaps[a]>gaps[b]).sum())}/5")

# ---------------------------------------------------------------- H. Spearman
print("\n== H. Spearman audit")
meta = {(m, f): json.load(open(os.path.join(V21, m, f"fold{f}_seed42", "run_metadata.json"))) for m in M for f in F}
be = np.array([meta[k]["best_epoch"] for k in meta]); vl = np.array([meta[k]["best_val_score"] for k in meta])
bra = np.array([R[(m, f, "busbra")]["dice_les"] for m, f in meta]); bt = np.array([R[(m, f, "busi_test")]["dice_les"] for m, f in meta])


def spearman_manual(a, b):
    ra = stats.rankdata(a); rb = stats.rankdata(b)
    return np.corrcoef(ra, rb)[0, 1]


for name, a in (("best epoch", be), ("val lesion Dice", vl), ("BUSI test lesion Dice", bt)):
    r, p = stats.spearmanr(a, bra)
    # permutation p (exchangeability ignores model/fold structure, reported as a check only)
    rng = np.random.default_rng(0)
    perm = np.array([spearman_manual(a, rng.permutation(bra)) for _ in range(20000)])
    print(f"{name:22s} vs BUS-BRA: rho={r:.3f} (manual {spearman_manual(a, bra):.3f}) p={p:.3f} perm p={np.mean(np.abs(perm)>=abs(r)):.3f}; ties in x: {len(a)-len(np.unique(a))}")
# within-model (remove between-model differences): rank within each model then pool -> fold-level
wm = []
for m in M:
    a = np.array([R[(m, f, "busi_test")]["dice_les"] for f in F]); b = np.array([R[(m, f, "busbra")]["dice_les"] for f in F])
    wm.append(stats.spearmanr(a, b)[0])
print("within-model Spearman (n=5 each) BUSI test vs BUS-BRA:", dict(zip([S[m] for m in M], np.round(wm, 2))))
mm_bt = [np.mean([R[(m, f, "busi_test")]["dice_les"] for f in F]) for m in M]; mm_bra = [np.mean([R[(m, f, "busbra")]["dice_les"] for f in F]) for m in M]
print("model-level Spearman (n=5 model means) BUSI lesion vs BUS-BRA: rho=%.2f p=%.3f" % stats.spearmanr(mm_bt, mm_bra))
wv = []
for m in M:
    a = [meta[(m, f)]["best_val_score"] for f in F]; b = [R[(m, f, "busbra")]["dice_les"] for f in F]
    wv.append(stats.spearmanr(a, b)[0])
print("within-model Spearman val lesion Dice vs BUS-BRA:", dict(zip([S[m] for m in M], np.round(wv, 2))))
# v2.0 Spearman best epoch (to check the previously quoted 0.53)
meta0 = {(m, f): json.load(open(os.path.join(V20, m, f"fold{f}_seed42", "run_metadata.json"))) for m in M for f in F}
print("v2.0 Spearman(best epoch, BUS-BRA) = %.3f p=%.4f" % stats.spearmanr([meta0[k]["best_epoch"] for k in meta0], [R0[(m, f, "busbra")]["dice_les"] for m, f in meta0]))

# ---------------------------------------------------------------- I. reported v2.0->v2.1 changes
print("\n== I. v2.1 - v2.0 per run (BUS-BRA lesion Dice, pp), best epochs, and runs that hit the cap")
for m in M:
    s = []
    for f in F:
        s.append(f"f{f} {100*(R[(m,f,'busbra')]['dice_les']-R0[(m,f,'busbra')]['dice_les']):+5.1f} (e{meta0[(m,f)]['best_epoch']}->e{meta[(m,f)]['best_epoch']})")
    dd = np.array([R[(m, f, 'busbra')]['dice_les'] - R0[(m, f, 'busbra')]['dice_les'] for f in F]) * 100
    print(f"{S[m]:8s} mean {dd.mean():+.2f} | " + "; ".join(s))
cap = [(S[m], f, meta[(m, f)]["best_epoch"]) for m, f in meta if meta[(m, f)]["epochs_run"] == 50 and not meta[(m, f)]["early_stopped"]]
print("runs reaching 50 epochs without early stop:", cap)
