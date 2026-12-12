"""Near-duplicate screen within BUS-BRA and between BUSI and BUS-BRA.
Usage: python -I dup_cross.py <busi_root> <busbra_root> <out_dir>
Image content only (dHash 8x8 + 32x32 grey-thumbnail correlation); no predictions used.
"""
import sys, os, glob, json
import numpy as np, pandas as pd
from PIL import Image

BUSI, BB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)

def feats(p):
    im = Image.open(p).convert("L")
    d = np.asarray(im.resize((9, 8), Image.LANCZOS), dtype=np.float32)
    h = (d[:, 1:] > d[:, :-1]).flatten()
    t = np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.float32).flatten()
    t = (t - t.mean()) / (t.std() + 1e-6)
    return h, t

busi = []
for cls in ["benign", "malignant", "normal"]:
    for p in sorted(glob.glob(os.path.join(BUSI, cls, "*.png"))):
        if "_mask" in os.path.basename(p):
            continue
        busi.append((os.path.basename(p)[:-4], cls, p))
bb = [(os.path.basename(p)[:-4], "busbra", p) for p in sorted(glob.glob(os.path.join(BB, "Images", "*.png")))]
meta = pd.read_csv(os.path.join(BB, "bus_data.csv"))
case = dict(zip(meta.ID, meta.Case)); dev = dict(zip(meta.ID, meta.Device))

def stack(lst):
    H, T = zip(*[feats(p) for _, _, p in lst])
    return np.array(H), np.array(T)

Hb, Tb = stack(busi); Hr, Tr = stack(bb)
print("BUSI images", len(busi), "BUS-BRA images", len(bb), "BUS-BRA cases", meta.Case.nunique())

def pairs(HA, TA, HB, TB, same):
    ham = (HA[:, None, :] != HB[None, :, :]).sum(-1)
    cor = TA @ TB.T / TA.shape[1]
    hit = (ham <= 6) | (cor >= 0.98)
    if same:
        hit = np.triu(hit, 1)
    ii, jj = np.nonzero(hit)
    return ii, jj, ham, cor

# within BUS-BRA
ii, jj, ham, cor = pairs(Hr, Tr, Hr, Tr, True)
rows = []
for i, j in zip(ii, jj):
    a, b = bb[i][0], bb[j][0]
    rows.append(dict(a=a, b=b, ham=int(ham[i, j]), corr=round(float(cor[i, j]), 4),
                     same_case=case[a] == case[b], dev_a=dev[a], dev_b=dev[b]))
W = pd.DataFrame(rows); W.to_csv(os.path.join(OUT, "busbra_within_pairs.csv"), index=False)
# connected components across cases
par = {}
def find(x):
    while par.get(x, x) != x:
        x = par[x]
    return x
for r in rows:
    if not r["same_case"]:
        ra, rb = find(r["a"]), find(r["b"])
        if ra != rb: par[ra] = rb
cross_case_imgs = set(W.loc[~W.same_case, "a"]) | set(W.loc[~W.same_case, "b"]) if len(W) else set()

# BUSI vs BUS-BRA
ii2, jj2, ham2, cor2 = pairs(Hb, Tb, Hr, Tr, False)
X = pd.DataFrame([dict(busi=busi[i][0], busbra=bb[j][0], ham=int(ham2[i, j]), corr=round(float(cor2[i, j]), 4))
                  for i, j in zip(ii2, jj2)])
X.to_csv(os.path.join(OUT, "busi_busbra_cross_pairs.csv"), index=False)
# nearest cross-dataset distances for context
min_ham = ham2.min(); max_cor = cor2.max()
res = dict(
    busbra_pairs_total=len(W),
    busbra_pairs_same_case=int(W.same_case.sum()) if len(W) else 0,
    busbra_pairs_cross_case=int((~W.same_case).sum()) if len(W) else 0,
    busbra_images_in_cross_case_pairs=len(cross_case_imgs),
    busbra_cross_case_by_ham_only=int(((W.ham <= 6) & (W["corr"] < 0.98) & ~W.same_case).sum()) if len(W) else 0,
    busi_busbra_pairs=len(X),
    busi_busbra_min_hamming=int(min_ham), busi_busbra_max_corr=round(float(max_cor), 4),
    busi_busbra_pairs_ham_le10=int((ham2 <= 10).sum()), busi_busbra_pairs_corr_ge095=int((cor2 >= 0.95).sum()),
    images_per_case=meta.groupby("Case").size().value_counts().sort_index().to_dict(),
    devices=meta.Device.value_counts().to_dict(),
    pathology=meta.Pathology.value_counts().to_dict(),
)
json.dump(res, open(os.path.join(OUT, "dup_cross_summary.json"), "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
if len(W):
    print(W[~W.same_case].sort_values("ham").head(15).to_string())
