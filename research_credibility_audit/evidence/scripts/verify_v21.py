"""Independent re-verification of protocol v2.1 results from per-image CSVs.
Usage: python -I verify_v21.py <runs_dir> <busbra_csv> <out_dir>
Reads only; writes summary CSV/JSON to out_dir.
"""
import sys, os, json, glob, math
import numpy as np, pandas as pd
from scipy import stats

RUNS, BBCSV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
MODELS = ["swin_vanilla", "swin_standard_moe", "unet", "attention_unet", "resnet50_unet"]
NICE = dict(swin_vanilla="Swin", swin_standard_moe="Swin-MoE", unet="U-Net",
            attention_unet="Attention U-Net", resnet50_unet="ResNet-50 U-Net")

allruns = pd.read_csv(os.path.join(RUNS, "all_runs.csv"))
bb = pd.read_csv(BBCSV)
bb_case = dict(zip(bb["ID"].astype(str), bb["Case"]))

rows, maxdiff, per_img = [], 0.0, {}
for m in MODELS:
    for f in range(5):
        d = os.path.join(RUNS, m, f"fold{f}_seed42")
        meta = json.load(open(os.path.join(d, "run_metadata.json")))
        hist = pd.read_csv(os.path.join(d, "history.csv"))
        r = dict(model=m, fold=f, params=meta["parameters_total"], wall_s=meta["wall_time_s"],
                 best_epoch=meta["best_epoch"], epochs_run=meta["epochs_run"],
                 gpu=meta["environment"].get("gpu"), commit=meta["git"]["commit"][:8],
                 dirty=meta["git"]["dirty"], n_train=meta["n_train"], n_val=meta["n_val"], n_test=meta["n_test"],
                 sel_ok=int(hist["val_img_dice_lesion"].idxmax()) + 1 == meta["best_epoch"] if "epoch" not in hist else
                 int(hist.loc[hist["val_img_dice_lesion"].idxmax(), "epoch"]) == meta["best_epoch"])
        for tag, fn in [("busi", "busi_test_per_image.csv"), ("bb", "busbra_per_image.csv")]:
            t = pd.read_csv(os.path.join(d, fn))
            per_img[(m, f, tag)] = t
            les = t[t.gt_area > 0]; nor = t[t.gt_area == 0]
            tp, fp, fn_ = t.tp.sum(), t.fp.sum(), t.fn.sum()
            r[f"{tag}_n"] = len(t)
            r[f"{tag}_dice_all"] = t.dice.mean()
            r[f"{tag}_dice_les"] = les.dice.mean()
            r[f"{tag}_iou_les"] = les.iou.mean()
            r[f"{tag}_pooled_dice"] = 2 * tp / (2 * tp + fp + fn_)
            r[f"{tag}_pooled_iou"] = tp / (tp + fp + fn_)
            r[f"{tag}_prec_nanmean"] = les.precision.mean()  # NaN-skipping, as in protocol
            r[f"{tag}_prec_excluded"] = les.precision.isna().mean()
            r[f"{tag}_prec_pooled_les"] = les.tp.sum() / (les.tp.sum() + les.fp.sum())
            r[f"{tag}_recall"] = les.recall.mean()
            r[f"{tag}_det_tp"] = (les.tp > 0).mean()
            r[f"{tag}_det_iou50"] = (les.iou >= 0.5).mean()
            r[f"{tag}_dice_lt01"] = (les.dice < 0.1).mean()
            r[f"{tag}_empty_pred"] = (les.pred_area == 0).mean()
            if len(nor):
                tot = (nor.tp + nor.fp + nor.fn + nor.tn)
                frac = nor.pred_area / tot
                r[f"{tag}_fp_any"] = (nor.pred_area > 0).mean()
                r[f"{tag}_fp_gt1pct"] = (frac > 0.01).mean()
                r[f"{tag}_fp_area_mean"] = frac.mean()
                r[f"{tag}_n_normal"] = len(nor)
            if tag == "bb":
                t2 = les.assign(case=les["id"].astype(str).map(bb_case))
                r["bb_patient_dice"] = t2.groupby("case").dice.mean().mean()
                r["bb_n_patients"] = t2["case"].nunique()
                r["bb_unmapped_cases"] = int(t2["case"].isna().sum())
        # compare with all_runs.csv
        ar = allruns[(allruns.model == m) & (allruns.fold == f)].iloc[0]
        for mine, theirs in [("busi_dice_all", "busi_test:img_dice_all"), ("busi_dice_les", "busi_test:img_dice_lesion"),
                             ("busi_pooled_dice", "busi_test:pooled_fg_dice"), ("busi_fp_any", "busi_test:empty_image_fp_rate"),
                             ("bb_dice_les", "busbra:img_dice_lesion"), ("bb_iou_les", "busbra:img_iou_lesion"),
                             ("bb_recall", "busbra:img_recall_lesion"), ("bb_prec_nanmean", "busbra:img_precision_lesion"),
                             ("bb_det_tp", "busbra:detection_rate"), ("bb_pooled_dice", "busbra:pooled_fg_dice")]:
            maxdiff = max(maxdiff, abs(r[mine] - ar[theirs]))
        rows.append(r)

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "per_run_recomputed.csv"), index=False)

# coverage checks
cov = {}
for m in MODELS:
    ids = pd.concat([per_img[(m, f, "busi")]["id"] for f in range(5)])
    cov[m] = dict(busi_total=len(ids), busi_unique=ids.nunique(),
                  bb_rows=[len(per_img[(m, f, "bb")]) for f in range(5)],
                  bb_unique=[per_img[(m, f, "bb")]["id"].nunique() for f in range(5)])

agg_cols = [c for c in R.columns if c.startswith(("busi_", "bb_")) and R[c].dtype != object]
A = R.groupby("model")[agg_cols + ["params", "wall_s", "epochs_run", "best_epoch"]].agg(["mean", "std"])
A = A.reindex(MODELS)
A.to_csv(os.path.join(OUT, "per_model_summary.csv"))

# statistics on BUS-BRA lesion Dice and BUSI lesion Dice
def nb_t(diffs, n_tr, n_te):
    k = len(diffs); m = diffs.mean(); v = diffs.var(ddof=1)
    se = math.sqrt((1 / k + n_te / n_tr) * v)
    t = m / se; p = 2 * stats.t.sf(abs(t), k - 1)
    return m, se, t, p

def signflip_p(d):
    d = np.asarray(d); k = len(d); obs = abs(d.mean()); cnt = 0
    for s in range(2 ** k):
        sg = np.array([1 if (s >> i) & 1 else -1 for i in range(k)])
        cnt += abs((sg * d).mean()) >= obs - 1e-12
    return cnt / 2 ** k

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for i, j in enumerate(o):
        run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1, run)
    return adj

n_tr = R.n_train.mean() + R.n_val.mean(); n_te = R.n_test.mean()
stat_rows = []
for ep in ["bb_dice_les", "busi_dice_les", "busi_fp_any"]:
    piv = R.pivot(index="fold", columns="model", values=ep)
    pairs = [(a, b) for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]
    tmp = []
    for a, b in pairs:
        d = (piv[a] - piv[b]).values * 100
        tn = stats.ttest_1samp(d, 0)
        m, se, t, p = nb_t(d, n_tr, n_te)
        tmp.append(dict(endpoint=ep, a=NICE[a], b=NICE[b], mean_pp=m, wins=int((d > 0).sum()),
                        p_naive=tn.pvalue, p_nb=p, se_nb=se, p_signflip=signflip_p(d),
                        nb90_lo=m - stats.t.ppf(0.95, 4) * se, nb90_hi=m + stats.t.ppf(0.95, 4) * se,
                        diffs=";".join(f"{x:+.2f}" for x in d)))
    hn = holm([x["p_naive"] for x in tmp]); hb = holm([x["p_nb"] for x in tmp])
    for x, a1, a2 in zip(tmp, hn, hb):
        x["holm_naive"] = a1; x["holm_nb"] = a2
    stat_rows += tmp
S = pd.DataFrame(stat_rows); S.to_csv(os.path.join(OUT, "pairwise_stats.csv"), index=False)

# TOST Swin vs MoE at +/-3pp (naive and NB SE), BUS-BRA lesion Dice
piv = R.pivot(index="fold", columns="model", values="bb_dice_les")
d = (piv["swin_vanilla"] - piv["swin_standard_moe"]).values * 100
tost = {}
for name, se in [("naive", d.std(ddof=1) / math.sqrt(5)), ("nb", nb_t(d, n_tr, n_te)[1])]:
    p_lo = stats.t.sf((d.mean() + 3) / se, 4); p_hi = stats.t.cdf((d.mean() - 3) / se, 4)
    tost[name] = dict(mean=d.mean(), se=se, p_tost=max(p_lo, p_hi))

# power: MDE (80% power, alpha .05 two-sided) for k=5 folds, NB
mde = {}
for a, b in [("swin_vanilla", "resnet50_unet"), ("swin_vanilla", "swin_standard_moe"), ("swin_vanilla", "unet")]:
    dd = (piv[a] - piv[b]).values * 100; sd = dd.std(ddof=1)
    se_nb = math.sqrt((1 / 5 + n_te / n_tr)) * sd; se_nv = sd / math.sqrt(5)
    mult = stats.t.ppf(0.975, 4) + stats.t.ppf(0.8, 4)
    mde[f"{NICE[a]} vs {NICE[b]}"] = dict(sd_diff=sd, mde_nb=mult * se_nb, mde_naive=mult * se_nv)

json.dump(dict(max_abs_diff_vs_all_runs=maxdiff, coverage=cov, tost=tost, mde=mde,
               n_tr=n_tr, n_te=n_te,
               all_commits=sorted(R.commit.unique().tolist()), any_dirty=bool(R.dirty.any()),
               selection_consistent=bool(R.sel_ok.all()), gpus=sorted(R.gpu.astype(str).unique().tolist()),
               total_gpu_min=R.wall_s.sum() / 60), open(os.path.join(OUT, "checks.json"), "w"), indent=1, default=str)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
show = ["busi_dice_all", "busi_dice_les", "busi_pooled_dice", "busi_fp_any", "busi_fp_gt1pct", "busi_det_iou50",
        "bb_dice_les", "bb_iou_les", "bb_recall", "bb_prec_nanmean", "bb_prec_excluded", "bb_prec_pooled_les",
        "bb_det_tp", "bb_det_iou50", "bb_dice_lt01", "bb_empty_pred", "bb_patient_dice"]
out = pd.DataFrame({c: [f"{A.loc[m,(c,'mean')]*100:.1f} ± {A.loc[m,(c,'std')]*100:.1f}" for m in MODELS] for c in show},
                   index=[NICE[m] for m in MODELS])
print(out.T.to_string())
print("\nparams:", {NICE[m]: int(A.loc[m, ("params", "mean")]) for m in MODELS})
print("wall s/run mean:", {NICE[m]: round(A.loc[m, ("wall_s", "mean")]) for m in MODELS})
print("epochs_run mean:", {NICE[m]: A.loc[m, ("epochs_run", "mean")] for m in MODELS})
print(json.dumps(json.load(open(os.path.join(OUT, "checks.json"))), indent=1, default=str)[:2500])
print(S[["endpoint", "a", "b", "mean_pp", "wins", "p_naive", "holm_naive", "p_nb", "holm_nb", "p_signflip", "nb90_lo", "nb90_hi"]].round(3).to_string())
