"""Duplicate-group audit. Usage: python -I dup_audit.py <split_json> <busi_raw_dir> <busbra_dir> <v21_root> <out_dir>"""
import json, os, sys, glob, re, itertools
import numpy as np, pandas as pd
from PIL import Image

SPLIT, BUSI, BRA, V21, OUT = sys.argv[1:6]
os.makedirs(OUT, exist_ok=True)
sp = json.load(open(SPLIT))
lab = {s["id"]: s["class"] for s in sp["samples"]}
grp = {s["id"]: s["group"] for s in sp["samples"]}
ids = sorted(lab)
paths, masks = {}, {}
for cls in ("benign", "malignant", "normal"):
    for p in glob.glob(os.path.join(BUSI, cls, "*.png")):
        stem = os.path.splitext(os.path.basename(p))[0]
        mm = re.match(r"^(.+?)_mask(?:_\d+)?$", stem)
        if mm:
            masks.setdefault(mm.group(1), []).append(p)
        else:
            paths[stem] = p


def my_dhash(p):  # independent re-implementation (bit-array, numpy)
    a = np.asarray(Image.open(p).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def thumb(p, s=32):
    a = np.asarray(Image.open(p).convert("L").resize((s, s), Image.BILINEAR), dtype=np.float64).flatten()
    a -= a.mean(); n = np.linalg.norm(a)
    return a / n if n else a


H = np.array([my_dhash(paths[i]) for i in ids])
T = np.array([thumb(paths[i]) for i in ids])
D = (H[:, None, :] != H[None, :, :]).sum(-1)
C = T @ T.T
n = len(ids)
iu = np.triu_indices(n, 1)

# 1) reproduce the groups at Hamming <= 2
parent = list(range(n))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i, j in zip(*np.where(np.triu(D <= 2, 1))):
    ri, rj = find(i), find(j)
    if ri != rj: parent[max(ri, rj)] = min(ri, rj)
mine = {}
for k in range(n):
    mine.setdefault(find(k), set()).add(ids[k])
mine_groups = sorted([sorted(g) for g in mine.values() if len(g) > 1])
theirs = sorted([sorted(g) for g in sp["duplicate_groups"]])
print("groups reproduced:", mine_groups == theirs, "| n groups", len(mine_groups), "| images in groups", sum(len(g) for g in mine_groups))
sizes = pd.Series([len(g) for g in theirs]).value_counts().sort_index().to_dict()
print("group sizes:", sizes)

# 2) groups never split across partitions
viol = 0
for f in sp["folds"]:
    part = {i: k for k in ("train", "val", "test") for i in f[k]}
    for g in theirs:
        viol += len({part[i] for i in g}) > 1
print("groups split across train/val/test in any fold:", viol)

# 3) near-duplicates the threshold did NOT group, crossing train<->test
def part_of(f):
    return {i: k for k in ("train", "val", "test") for i in sp["folds"][f][k]}
P = [part_of(f) for f in range(5)]
pairs = pd.DataFrame({"i": iu[0], "j": iu[1], "ham": D[iu], "corr": C[iu]})
pairs["same_group"] = [grp[ids[a]] == grp[ids[b]] for a, b in zip(pairs.i, pairs.j)]
pairs["cross_tt"] = [any({P[f][ids[a]], P[f][ids[b]]} == {"train", "test"} for f in range(5)) for a, b in zip(pairs.i, pairs.j)]
pairs["cross_any"] = [any(P[f][ids[a]] != P[f][ids[b]] and "test" in (P[f][ids[a]], P[f][ids[b]]) for f in range(5)) for a, b in zip(pairs.i, pairs.j)]
print("\nungrouped pairs by dHash distance that put one image in TEST and the other in TRAIN/VAL of the same fold:")
for h in range(3, 11):
    sel = pairs[(pairs.ham == h) & ~pairs.same_group & pairs.cross_any]
    print(f"  ham={h:2d}: {len(sel)} pairs (median 32px-thumbnail corr {sel['corr'].median():.3f})")
for thr in (0.99, 0.98, 0.97, 0.95):
    sel = pairs[(pairs["corr"] >= thr) & ~pairs.same_group & pairs.cross_any]
    print(f"thumbnail corr >= {thr}: {len(sel)} ungrouped test-vs-train/val pairs; dHash of these: {sorted(sel.ham.tolist())[:15]}")
cand = pairs[~pairs.same_group & pairs.cross_any & ((pairs.ham <= 6) | (pairs["corr"] >= 0.97))].sort_values(["ham", "corr"], ascending=[True, False])
cand = cand.assign(a=[ids[k] for k in cand.i], b=[ids[k] for k in cand.j])
cand[["a", "b", "ham", "corr"]].to_csv(os.path.join(OUT, "ungrouped_candidates.csv"), index=False)
print("candidates written:", len(cand))

# montage of the top 24 candidates for visual inspection
def montage(rows, fn, title_n=24):
    tiles = []
    for r in rows[:title_n]:
        a = Image.open(paths[r[0]]).convert("L").resize((160, 120)); b = Image.open(paths[r[1]]).convert("L").resize((160, 120))
        t = Image.new("L", (330, 125), 255); t.paste(a, (0, 0)); t.paste(b, (170, 0)); tiles.append(t)
    cols = 3; rws = (len(tiles) + cols - 1) // cols
    canvas = Image.new("L", (cols * 340, rws * 130), 255)
    for k, t in enumerate(tiles):
        canvas.paste(t, ((k % cols) * 340, (k // cols) * 130))
    canvas.save(os.path.join(OUT, fn))
montage(list(zip(cand.a, cand.b)), "ungrouped_candidates.png")
with open(os.path.join(OUT, "ungrouped_candidates_order.txt"), "w") as fh:
    for k, r in enumerate(cand.head(24).itertuples()):
        fh.write(f"{k}: {r.a} | {r.b} ham={r.ham} corr={r.corr:.3f}\n")

# 4) mixed-class groups
def mask_area(i):
    tot = None
    for mp in masks.get(i, []):
        a = np.array(Image.open(mp).convert("L")) > 127
        tot = a if tot is None else (tot | a if tot.shape == a.shape else tot)
    return int(tot.sum()) if tot is not None else -1
print("\nmixed-class groups (id:class:mask_area_px:size):")
mixed = [g for g in theirs if len({lab[i] for i in g}) > 1]
for g in mixed:
    print("  ", [f"{i}:{lab[i]}:{mask_area(i)}:{Image.open(paths[i]).size}" for i in g])
montage([(g[0], g[1]) for g in mixed] + [(g[1], g[2]) for g in mixed if len(g) > 2], "mixed_groups.png")
with open(os.path.join(OUT, "mixed_groups_order.txt"), "w") as fh:
    for k, g in enumerate([(g[0], g[1]) for g in mixed] + [(g[1], g[2]) for g in mixed if len(g) > 2]):
        fh.write(f"{k}: {g[0]} ({lab[g[0]]}) | {g[1]} ({lab[g[1]]})\n")
nm_in_mixed = [i for g in mixed for i in g if lab[i] == "normal"]
print("normal images inside mixed groups:", nm_in_mixed)

# grouped pairs: how similar are the lesion masks? (same-image copies vs different annotation)
print("\nwithin-group mask agreement (pairs with both lesion masks of equal size):")
dl = []
for g in theirs:
    for a, b in itertools.combinations(g, 2):
        if lab[a] == "normal" or lab[b] == "normal":
            continue
        ma = [np.array(Image.open(p).convert("L")) > 127 for p in masks[a]]; mb = [np.array(Image.open(p).convert("L")) > 127 for p in masks[b]]
        A = np.logical_or.reduce(ma) if len({x.shape for x in ma}) == 1 else ma[0]
        B = np.logical_or.reduce(mb) if len({x.shape for x in mb}) == 1 else mb[0]
        if A.shape == B.shape:
            dl.append(2 * (A & B).sum() / max(A.sum() + B.sum(), 1))
dl = np.array(dl)
print(f"  n={len(dl)} pairs with equal shape; mask Dice median {np.median(dl):.3f}; >0.95: {(dl>0.95).mean():.2f}; <0.5: {(dl<0.5).mean():.2f}")

# 5) BUSI vs BUS-BRA cross-dataset near-duplicates
bra = sorted(glob.glob(os.path.join(BRA, "**", "bus_*.png"), recursive=True))
HB = np.array([my_dhash(p) for p in bra])
DB = (H[:, None, :] != HB[None, :, :]).sum(-1)
print(f"\nBUSI x BUS-BRA ({len(bra)} BUS-BRA files): min dHash distance {DB.min()}, pairs <=2: {(DB<=2).sum()}, <=4: {(DB<=4).sum()}")

# 6) dependence: BUSI test metrics with each duplicate group counted once
print("\nBUSI test lesion Dice: image-weighted vs group-weighted (fold mean, %), and cluster bootstrap of pooled image-level differences")
M = ["swin_vanilla", "swin_standard_moe", "unet", "attention_unet", "resnet50_unet"]
allr = {}
for m in M:
    d = pd.concat([pd.read_csv(os.path.join(V21, m, f"fold{f}_seed42", "busi_test_per_image.csv")).assign(fold=f) for f in range(5)])
    d["group"] = d.id.map(grp)
    allr[m] = d.set_index("id")
    les = d[d.gt_area > 0]
    iw = les.groupby("fold").dice.mean().mean() * 100
    gw = les.groupby(["fold", "group"]).dice.mean().groupby("fold").mean().mean() * 100
    print(f"  {m:18s} image-weighted {iw:.2f} | group-weighted {gw:.2f}")
rng = np.random.default_rng(2026)
les_ids = allr[M[0]][allr[M[0]].gt_area > 0].index
groups = allr[M[0]].loc[les_ids, "group"]
ug = groups.unique()
gidx = {g: np.where(groups.values == g)[0] for g in ug}
for a, b in [("swin_standard_moe", "swin_vanilla"), ("resnet50_unet", "swin_vanilla"), ("swin_vanilla", "unet")]:
    diff = (allr[a].loc[les_ids, "dice"] - allr[b].loc[les_ids, "dice"]).values
    boots = []
    for _ in range(5000):
        pick = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([gidx[g] for g in pick])
        boots.append(diff[idx].mean())
    boots = np.array(boots)
    naive = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)])
    print(f"  {a}-{b}: mean {100*diff.mean():+.2f} pp | cluster-bootstrap 95% CI {100*np.percentile(boots,2.5):+.2f}..{100*np.percentile(boots,97.5):+.2f} | naive iid CI {100*np.percentile(naive,2.5):+.2f}..{100*np.percentile(naive,97.5):+.2f} | n groups {len(ug)} n imgs {len(diff)}")
