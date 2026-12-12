"""Leakage quantification with a broader near-duplicate rule. argv: split busi_dir v21_root out_dir"""
import json,os,sys,glob,re,numpy as np,pandas as pd
from PIL import Image
SPLIT,BUSI,V21,OUT=sys.argv[1:5]
sp=json.load(open(SPLIT)); lab={s["id"]:s["class"] for s in sp["samples"]}; ids=sorted(lab)
P=lambda i: os.path.join(BUSI,i.split(" (")[0],i+".png")
def dh(p):
    a=np.asarray(Image.open(p).convert("L").resize((9,8),Image.BILINEAR),dtype=np.int16); return (a[:,1:]>a[:,:-1]).flatten()
def th(p):
    a=np.asarray(Image.open(p).convert("L").resize((32,32),Image.BILINEAR),dtype=float).flatten(); a-=a.mean(); return a/np.linalg.norm(a)
H=np.array([dh(P(i)) for i in ids]); T=np.array([th(P(i)) for i in ids])
D=(H[:,None]!=H[None]).sum(-1); C=T@T.T; n=len(ids)
rules={"split (ham<=2)":D<=2,"strict (ham<=6 or corr>=0.98)":(D<=6)|(C>=0.98),"broad (ham<=8 or corr>=0.97)":(D<=8)|(C>=0.97)}
np.fill_diagonal(C,0)
# spot-check: lowest-correlation pairs admitted by the broad rule but not the strict rule
bro=np.triu(rules["broad (ham<=8 or corr>=0.97)"]&~rules["strict (ham<=6 or corr>=0.98)"],1)
ii,jj=np.where(bro); o=np.argsort(C[ii,jj])[:16]
tiles=[]
for k in o:
    a=Image.open(P(ids[ii[k]])).convert("L").resize((160,120)); b=Image.open(P(ids[jj[k]])).convert("L").resize((160,120))
    t=Image.new("L",(330,125),255); t.paste(a,(0,0)); t.paste(b,(170,0)); tiles.append(t)
    print("spot",len(tiles)-1,ids[ii[k]],"|",ids[jj[k]],"ham",D[ii[k],jj[k]],"corr %.3f"%C[ii[k],jj[k]])
cv=Image.new("L",(4*340,4*130),255)
for k,t in enumerate(tiles): cv.paste(t,((k%4)*340,(k//4)*130))
cv.save(os.path.join(OUT,"broad_rule_spotcheck.png"))
M=["swin_vanilla","swin_standard_moe","unet","attention_unet","resnet50_unet"]
res={m:pd.concat([pd.read_csv(f"{V21}/{m}/fold{f}_seed42/busi_test_per_image.csv").assign(fold=f) for f in range(5)]).set_index("id") for m in M}
for name,A in rules.items():
    A=A.copy(); np.fill_diagonal(A,False)
    leaked=set(); per=[]
    for f in range(5):
        fo=sp["folds"][f]; tr=set(fo["train"])|set(fo["val"]); te=fo["test"]
        idx={i:k for k,i in enumerate(ids)}
        L=[i for i in te if any(A[idx[i],idx[j]] for j in tr)]
        Ltr=[i for i in te if any(A[idx[i],idx[j]] for j in fo["train"])]
        leaked|=set(L); per.append((len(L),len(Ltr),len(te)))
    # union-find group count
    par=list(range(n))
    def fd(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    for a,b in zip(*np.where(np.triu(A,1))):
        ra,rb=fd(a),fd(b)
        if ra!=rb: par[max(ra,rb)]=min(ra,rb)
    roots=pd.Series([fd(i) for i in range(n)]); gs=roots.value_counts()
    mixed=sum(len({lab[ids[k]] for k in np.where(roots.values==r)[0]})>1 for r in gs.index[gs>1])
    print(f"\n{name}: groups(size>1) {int((gs>1).sum())}, images in groups {int(gs[gs>1].sum())}, largest {int(gs.max())}, mixed-class groups {mixed}")
    print("  test images with a near-duplicate in train/val of same fold (train only), per fold:", per, "total", len(leaked), f"({100*len(leaked)/780:.1f}% of 780)")
    lk=pd.Series({i:(i in leaked) for i in ids})
    print("  lesion Dice: leaked vs clean test images (pooled over folds), and model means on clean subset (fold-averaged):")
    for m in M:
        d=res[m]; les=d.gt_area>0
        dl=d[les & lk.loc[d.index].values].dice.mean(); dc=d[les & ~lk.loc[d.index].values].dice.mean()
        clean=d[les & ~lk.loc[d.index].values].groupby("fold").dice.mean().mean()
        e=d[(d.gt_area==0)]; fpl=(e[lk.loc[e.index].values].pred_area>0).mean(); fpc=(e[~lk.loc[e.index].values].pred_area>0).mean()
        print(f"   {m:18s} leaked {100*dl:.1f} (n={int((les & lk.loc[d.index].values).sum())}) | clean {100*dc:.1f} | clean fold-mean {100*clean:.2f} | normal FP leaked {100*fpl:.0f}% clean {100*fpc:.0f}%")
