"""Exact archived pairing, privacy-preserving scan mapping, fixed pretrained embeddings."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from fp_suppression_research.data import verify,require,sha_file

ARCHIVE_SHA="0565cc942367fdfe4114cfb2f3dc48fab703858de8b95c347212ef1ccd51c0f7"
DOMAINS=("busi","busbra","breast","bus_uclm")
GENERATORS=("swin_vanilla","deeplabv3")
COUNTS=dict(busi=779,busbra=1868,breast=255,bus_uclm=581)
RELEASES=dict(busi="4ed3b0ed11faafe88a14356e80adff9c792da118627711ecf0380c7fbbcd792d",
              busbra="7121668a9095dec7250a608a0b84faf22199b6509c24c558b4b1b582346fbeb3",
              breast="f177be32d640f409d55d00e2b6896f5317397991f6da128f43d72678e1b9af4b",
              bus_uclm="26060b8ba8324320e2ed9c23fcfa3f0602d03a86229373560c1bf9eeaa26eaef")
RESNET_SHA="0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"
KEY=["dataset","generator","seed","fold","image"]
ID=["dataset","image"]
TAGS=("holdout",*("lodo_"+d for d in DOMAINS))
METHODS=("raw","consistency","joint")
METRICS=["dice","iou","detected_any","detected_iou50","fp_any","fp_gt1pct"]
COLS=KEY+["method","cluster","gt_area","pixels","tp","fp","fn","tn","presence_rank_score",*METRICS]

def alias(salt,ds,kind,key):
    return hashlib.sha256((salt+"|"+ds+"|"+kind+"|"+str(key)).encode()).hexdigest()[:24]

def locate(base):
    candidates=[base/"fp_suppression_v1/full/RETURN_fp_suppression_full.zip",base/"RETURN_fp_suppression_full.zip",*sorted(base.glob("*/full/RETURN_fp_suppression_full.zip")),Path.home()/"Downloads/RETURN_fp_suppression_full.zip"]
    for p in dict.fromkeys(candidates):
        if p.is_file() and sha_file(p)==ARCHIVE_SHA:return p
    raise FileNotFoundError("Restore the exact audited RETURN_fp_suppression_full.zip (SHA "+ARCHIVE_SHA+").")

def archive_inputs(path):
    with verify(path,ARCHIVE_SHA) as z:
        m=json.loads(z.read("manifest.json"))
        require(m["status"]=="complete_development_only" and m["candidate_records"]==85794 and m["screened_images"]==COUNTS,"Wrong parent archive")
        gp=pd.read_csv(z.open("group_partitions.csv"),dtype={"cluster":str})
        scenarios={}
        for tag in TAGS:
            chunks=[]
            for c in pd.read_csv(z.open(tag+"_per_image.csv"),usecols=COLS,dtype={"image":str,"cluster":str},chunksize=50000):
                chunks.append(c[c.method.isin(METHODS)])
            d=pd.concat(chunks,ignore_index=True)
            require(not d.duplicated(KEY+["method"]).any(),"Repeated prediction key")
            base=d[d.method.eq("consistency")].set_index(KEY).sort_index()
            for method in METHODS:
                a=d[d.method.eq(method)].set_index(KEY).sort_index()
                require(a.index.equals(base.index) and a[["cluster","gt_area","pixels"]].equals(base[["cluster","gt_area","pixels"]]),"Unpaired methods")
                require((a.tp+a.fn).eq(a.gt_area).all() and (a.tp+a.fp+a.fn+a.tn).eq(a.pixels).all(),"Invalid mask counts")
            scenarios[tag]=d
        union=pd.concat([scenarios["lodo_"+ds].query("method == 'consistency'") for ds in DOMAINS],ignore_index=True)
        require(len(union)==85794,"Wrong parent candidate count")
        v=union[ID+["cluster","gt_area","pixels"]].drop_duplicates()
        require(not v.duplicated(ID).any(),"Image label/group/geometry inconsistency")
        v=v.sort_values(ID).reset_index(drop=True)
        v["y"]=v.gt_area.gt(0).astype(int)
        require(v.groupby("dataset").image.nunique().to_dict()==COUNTS,"Wrong image roster")
        roles={}
        for tag in TAGS:
            g=gp[gp.evaluation.eq(tag)]
            require(not g.duplicated(["dataset","cluster"]).any(),"Group overlap")
            d=v.merge(g[["dataset","cluster","partition_role"]],on=["dataset","cluster"],validate="many_to_one",how="left")
            require(len(d)==len(v) and d.partition_role.isin(["fit","calibrate","evaluate"]).all(),"Missing group role")
            require(d.groupby(["dataset","cluster"]).partition_role.nunique().eq(1).all(),"Leakage")
            baseline=scenarios[tag].query("method == 'consistency'")
            require(set(map(tuple,baseline[ID].drop_duplicates().to_numpy()))==set(map(tuple,d[d.partition_role.eq("evaluate")][ID].to_numpy())),"Evaluation roster mismatch")
            if tag!="holdout":
                require(d.partition_role.eq("evaluate").eq(d.dataset.eq(tag[5:])).all(),"Target entered fit/calibration")
            roles[tag]=d.partition_role.to_numpy()
        require(int((roles["holdout"]=="evaluate").sum())==857,"Wrong holdout count")
        return v,roles,scenarios,union,m

def prepare_releases(cache,work,root,prior,online,v):
    # Reuse exact author-release loader; no arbitrary archive extraction.
    from sam_research.remote_gpu import public_inputs
    from protocol_v2.data import load_mask_union
    _,samples,_,_,_,_,provenance=public_inputs(cache,work,root,False,True,online)
    for ds in DOMAINS:require(provenance["releases"][ds]["files_sha256"]==RELEASES[ds],"Release changed: "+ds)
    saltfile=prior/"private_alias_key.txt"
    require(saltfile.is_file(),"Restore reliability_v1/full/private_alias_key.txt; cannot reconstruct the exact audited scan mapping otherwise")
    salt=saltfile.read_text()
    lookup={(ds,alias(salt,ds,"image",s.sample_id)):s for ds,vals in samples.items() for s in vals}
    require(all(k in lookup for k in v[ID].itertuples(index=False,name=None)),"Alias mismatch: do not recreate the key")
    paths=[]
    for r in v.itertuples(index=False):
        s=lookup[(r.dataset,r.image)]
        # Check reference counts only for roster validation; masks are never model input.
        with Image.open(s.image_path) as im:
            size=im.size
        mask=load_mask_union(s.mask_paths,(size[1],size[0]))
        require(int(mask.sum())==r.gt_area and mask.size==r.pixels,"Archived reference counts differ")
        paths.append(Path(s.image_path))
    return paths,samples,provenance

def weight_paths(weights,online):
    from sam_research.remote_gpu import swin_init,SWIN_FILES
    from confidence_research.run import resnet_init
    weights.mkdir(parents=True,exist_ok=True)
    r=resnet_init(weights,online)
    require(sha_file(r)==RESNET_SHA,"ResNet50 full hash mismatch")
    s=swin_init(weights,online)
    require(all(sha_file(s/n)==h for n,h in SWIN_FILES.items()),"Swin weights mismatch")
    return r,s,{"resnet50":RESNET_SHA,"swin_tiny":dict(SWIN_FILES)}

def tensor_image(im):
    # Grayscale only, no label-derived cropping, overlays may remain. Full-frame
    # resize (full frame to 224x224) and ImageNet normalization identical across arms.
    a=np.asarray(im.convert("L").resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)/255.
    a=np.repeat(a[None],3,axis=0)
    return (a-np.array([.485,.456,.406],np.float32)[:,None,None])/np.array([.229,.224,.225],np.float32)[:,None,None]

def extract(paths,wp,batch):
    import torch
    from torchvision.models import resnet50
    from transformers import SwinModel
    require(torch.cuda.is_available(),"CUDA unavailable")
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    arrays={}
    for name in ("cnn","swin"):
        if name=="cnn":
            model=resnet50(weights=None)
            model.load_state_dict(torch.load(wp[0],map_location="cpu",weights_only=True),strict=True)
            model.fc=torch.nn.Identity()
        else:
            model,info=SwinModel.from_pretrained(str(wp[1]),local_files_only=True,output_loading_info=True)
            require(not info['missing_keys'] and not info['mismatched_keys'], 'Swin encoder not fully pretrained')
        model.eval().cuda()
        chunks=[]
        with torch.inference_mode():
            for i in range(0,len(paths),batch):
                ims=[]
                for p in paths[i:i+batch]:
                    if isinstance(p,Image.Image):ims.append(tensor_image(p))
                    else:
                        with Image.open(p) as im:ims.append(tensor_image(im))
                x=torch.from_numpy(np.stack(ims)).cuda()
                def call(t):
                    if name=="cnn":return model(t)
                    o=model(pixel_values=t)
                    return o.pooler_output
                # Fixed horizontal-flip TTA; no target adaptation.
                y=(call(x)+call(torch.flip(x,[-1])))/2
                chunks.append(y.float().cpu().numpy())
                if i//batch%50==0: print("Embeddings",name,i,len(paths),flush=True)
        arrays[name]=np.concatenate(chunks)
        require(arrays[name].shape==(len(paths),2048 if name=="cnn" else 768) and np.isfinite(arrays[name]).all(),"Unexpected embedding shape")
        del model
        torch.cuda.empty_cache()
    return arrays

def expanded(arrays,name):
    def norm(a):return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
    if name=="fused":return np.concatenate([norm(arrays["cnn"]),norm(arrays["swin"])],axis=1)/np.sqrt(2)
    return norm(arrays[name])
