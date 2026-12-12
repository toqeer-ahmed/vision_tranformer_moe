"""Proposed v3 BUSI grouping from IMAGE CONTENT ONLY (no masks for grouping, no predictions, no metrics).
Rule: dHash(8x8) Hamming <= 6  OR  32x32 grayscale-thumbnail Pearson corr >= 0.98, union-find.
argv: busi_raw_dir  v1_split_json  out_dir
Writes: groups CSV, pair-edge CSV, contact sheets per group, mask-agreement table for grouped pairs,
        a DRAFT fold assignment (StratifiedGroupKFold, same scheme as protocol_v2.splits) for the report only.
"""
import json, os, re, sys, glob, hashlib
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from sklearn.model_selection import StratifiedGroupKFold

BUSI, V1, OUT = sys.argv[1:4]
os.makedirs(os.path.join(OUT, "sheets"), exist_ok=True)
imgs, masks = {}, {}
for cls in ("benign", "malignant", "normal"):
    for p in sorted(glob.glob(os.path.join(BUSI, cls, "*.png"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        m = re.match(r"^(.+?)_mask(?:_\d+)?$", stem)
        (masks.setdefault(m.group(1), []).append(p)) if m else imgs.__setitem__(stem, p)
ids = sorted(imgs); n = len(ids); cls = np.array([i.split(" (")[0] for i in ids])
print("images", n, dict(pd.Series(cls).value_counts()))

def dh(p):
    a = np.asarray(Image.open(p).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()
def th(p):
    a = np.asarray(Image.open(p).convert("L").resize((32, 32), Image.BILINEAR), dtype=float).flatten()
    a -= a.mean(); return a / np.linalg.norm(a)
H = np.array([dh(imgs[i]) for i in ids]); T = np.array([th(imgs[i]) for i in ids])
D = (H[:, None] != H[None]).sum(-1); C = T @ T.T
A = (D <= 6) | (C >= 0.98); np.fill_diagonal(A, False)
v1 = json.load(open(V1)); v1g = {s["id"]: s["group"] for s in v1["samples"]}

par = list(range(n))
def fd(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
ei, ej = np.where(np.triu(A, 1))
for a, b in zip(ei, ej):
    ra, rb = fd(a), fd(b)
    if ra != rb: par[max(ra, rb)] = min(ra, rb)
root = np.array([fd(i) for i in range(n)])
uniq = {r: k for k, r in enumerate(sorted(set(root)))}; gid = np.array([uniq[r] for r in root])
sizes = np.bincount(gid)
multi = [g for g in range(len(sizes)) if sizes[g] > 1]
print(f"groups(size>1) {len(multi)}  images in them {int(sizes[multi].sum())}  largest {sizes.max()}  "
      f"size histogram {dict(pd.Series(sizes[multi]).value_counts().sort_index())}  total units {len(sizes)}")

# edges table
edges = pd.DataFrame({"a": [ids[i] for i in ei], "b": [ids[j] for j in ej], "ham": D[ei, ej], "corr": C[ei, ej].round(4),
                      "by_ham": D[ei, ej] <= 6, "by_corr": C[ei, ej] >= 0.98,
                      "v1_same_group": [v1g[ids[i]] == v1g[ids[j]] for i, j in zip(ei, ej)]})
edges.to_csv(os.path.join(OUT, "proposed_edges.csv"), index=False)
print("edges", len(edges), "| admitted by ham only", int((edges.by_ham & ~edges.by_corr).sum()),
      "| corr only", int((~edges.by_ham & edges.by_corr).sum()), "| both", int((edges.by_ham & edges.by_corr).sum()),
      "| edges already inside a v1 group", int(edges.v1_same_group.sum()))

# chaining diagnostic: within-group worst pair
rows = []
for g in multi:
    mem = np.where(gid == g)[0]
    sub = D[np.ix_(mem, mem)]; subc = C[np.ix_(mem, mem)]
    iu = np.triu_indices(len(mem), 1)
    v1set = {v1g[ids[k]] for k in mem}
    rows.append({"group": g, "size": len(mem), "members": "; ".join(ids[k] for k in mem),
                 "classes": "/".join(sorted(set(cls[mem]))), "mixed": len(set(cls[mem])) > 1,
                 "max_ham": int(sub[iu].max()), "min_corr": round(float(subc[iu].min()), 4),
                 "v1_groups_spanned": len(v1set), "new_vs_v1": len(v1set) > 1 or len(mem) != sum(1 for s in v1["samples"] if s["group"] == v1g[ids[mem[0]]])})
G = pd.DataFrame(rows).sort_values(["mixed", "size"], ascending=[False, False])
G.to_csv(os.path.join(OUT, "proposed_groups.csv"), index=False)
print("mixed-class groups", int(G.mixed.sum()), "| groups with max pairwise ham > 10 (chaining check):", int((G.max_ham > 10).sum()),
      "| min within-group corr <0.9:", int((G.min_corr < 0.9).sum()))
print(G[G.mixed][["group", "size", "members", "classes", "max_ham", "min_corr"]].to_string(index=False))

# mask agreement inside groups (annotation consistency; uses GT masks only, not predictions)
def mask_union(i, shape):
    out = np.zeros(shape, bool)
    for p in masks.get(i, []):
        m = Image.open(p).convert("L")
        if m.size != (shape[1], shape[0]): m = m.resize((shape[1], shape[0]), Image.NEAREST)
        out |= np.asarray(m) > 127
    return out
ma = []
for a, b in zip(edges.a, edges.b):
    ia, ib = Image.open(imgs[a]), Image.open(imgs[b])
    same = ia.size == ib.size
    sa = (ia.size[1], ia.size[0]); ma_ = mask_union(a, sa); mb_ = mask_union(b, sa if same else (ib.size[1], ib.size[0]))
    if not same: mb_ = np.asarray(Image.fromarray(mb_.astype(np.uint8) * 255).resize(ia.size, Image.NEAREST)) > 127
    inter, uni = (ma_ & mb_).sum(), (ma_ | mb_).sum()
    ma.append({"a": a, "b": b, "same_size": same, "area_a": int(ma_.sum()), "area_b": int(mb_.sum()),
               "mask_iou": (inter / uni) if uni else 1.0})
MA = pd.DataFrame(ma); MA.to_csv(os.path.join(OUT, "grouped_pair_mask_agreement.csv"), index=False)
both = MA[(MA.area_a > 0) & (MA.area_b > 0)]
print(f"grouped pairs {len(MA)} | same native size {int(MA.same_size.sum())} | both annotated {len(both)} | "
      f"mask IoU median {both.mask_iou.median():.3f}, <0.5: {int((both.mask_iou < 0.5).sum())} | one empty one not: "
      f"{int(((MA.area_a > 0) ^ (MA.area_b > 0)).sum())}")

# contact sheets (every multi-image group) for visual verification
def tile(i, w=200, h=150):
    im = Image.open(imgs[i]).convert("L").resize((w, h)).convert("RGB")
    d = ImageDraw.Draw(im); d.rectangle([0, 0, w, 14], fill=(0, 0, 0)); d.text((3, 1), i, fill=(255, 255, 0)); return im
order = list(G.group); per = 6; sheet_rows = []
for s in range(0, len(order), per):
    chunk = order[s:s + per]; W = 7 * 205; Hh = len(chunk) * 155
    cv = Image.new("RGB", (W, Hh), (255, 255, 255))
    for r, g in enumerate(chunk):
        for c, k in enumerate(np.where(gid == g)[0][:7]): cv.paste(tile(ids[k]), (c * 205, r * 155))
    fn = f"groups_{s // per:03d}.png"; cv.save(os.path.join(OUT, "sheets", fn)); sheet_rows.append((fn, chunk))
json.dump(sheet_rows, open(os.path.join(OUT, "sheets", "index.json"), "w"), default=int)
print("contact sheets", len(sheet_rows))

# DRAFT fold assignment, same algorithm as protocol_v2.splits.make_folds (for the report only; not frozen)
order_ = np.argsort(np.array(ids)); y = cls[order_]; g_ = gid[order_]; ids_ = np.array(ids)[order_]
draft = []
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2027)
for k, (pool, test) in enumerate(outer.split(ids_, y, g_)):
    inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=2027 + 1 + k)
    tr, va = next(inner.split(ids_[pool], y[pool], g_[pool]))
    parts = {"train": ids_[pool][tr], "val": ids_[pool][va], "test": ids_[test]}
    cnt = {p: dict(pd.Series([c.split(" (")[0] for c in v]).value_counts()) for p, v in parts.items()}
    # leakage check under the proposed rule itself
    idx = {i: q for q, i in enumerate(ids)}
    trv = set(parts["train"]) | set(parts["val"])
    leak = sum(any(A[idx[t], idx[j]] for j in trv) for t in parts["test"])
    vleak = sum(any(A[idx[t], idx[j]] for j in parts["train"]) for t in parts["val"])
    draft.append({"fold": k, **{f"n_{p}": len(v) for p, v in parts.items()}, **{f"{p}_classes": cnt[p] for p in parts},
                  "test_leak_under_rule": leak, "val_leak_under_rule": vleak})
print(pd.DataFrame(draft).to_string(index=False))
pd.DataFrame({"id": ids, "class": cls, "group_v3": gid, "group_v1": [v1g[i] for i in ids]}).to_csv(
    os.path.join(OUT, "proposed_group_assignment.csv"), index=False)
