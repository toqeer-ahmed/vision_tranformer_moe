"""Author-provided, versioned OASBUD adapter; optional authorized cohort manifest.
No mask pixels influence RF reconstruction, screening, prompts or inference.
"""
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.signal import hilbert

URL="https://zenodo.org/records/545928/files/OASBUD.mat?download=1"
MD5="e2b770a6ee2f06ebe480ed0962252100"
DOI="10.5281/zenodo.545928"
CONVERSION="hilbert_axis0_relative50dB_isotropic_lateral_v1"
GROUPING="published_patient_id_nfkc_strip_casefold_v1"
REPORTED_PATIENTS=78

def require(x,msg):
    if not x:raise ValueError(msg)

def digest(path,alg="sha256"):
    h=hashlib.new(alg)
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()

def fetch(cache,online):
    cache.mkdir(parents=True,exist_ok=True)
    path=cache/"OASBUD_v1.mat"
    if not path.exists():
        require(online,"Enable DOWNLOAD_PUBLIC or place original OASBUD.mat at "+str(path))
        print("Download author release",URL,flush=True)
        tmp=path.with_suffix(".partial")
        try:
            with urlopen(URL,timeout=120) as r,tmp.open("wb") as f:
                require(r.geturl().startswith("https://"),"Insecure redirect")
                while True:
                    b=r.read(2**20)
                    if not b:break
                    require(f.tell()+len(b)<400*2**20,"Unexpected archive size")
                    f.write(b)
            require(digest(tmp,"md5")==MD5,"Zenodo published MD5 mismatch")
            tmp.replace(path)
        finally:
            if tmp.exists():tmp.unlink()
    require(digest(path,"md5")==MD5,"Cached OASBUD differs from published checksum")
    return path

def reconstruct(rf):
    rf=np.asarray(rf,dtype=np.float64)
    require(rf.ndim==2 and min(rf.shape)>1 and np.isfinite(rf).all(),"Invalid RF matrix")
    envelope=np.abs(hilbert(rf,axis=0))
    top=envelope.max()
    require(top>0,"Zero RF signal")
    db=20*np.log10(np.maximum(envelope/top,10**(-50/20)))
    img=np.rint(np.clip((db+50)/50,0,1)*255).astype(np.uint8)
    # Published acquisition: 40 MHz sampling, speed 1540 m/s, 38 mm aperture.
    # Axial sample spacing 0.01925 mm; lateral 38/(width-1) mm.
    h=max(2,round((img.shape[0]-1)*.01925/(38/(img.shape[1]-1)))+1)
    return Image.fromarray(img).resize((img.shape[1],h),Image.Resampling.BILINEAR)

def published_patient_id(value):
    """Decode the published MATLAB patient ID without guessing aliases."""
    a=np.asarray(value).squeeze()
    if a.ndim==0:
        value=a.item()
    elif a.ndim==1 and a.dtype.kind in ("U","S"):
        chars=a.tolist()
        if a.dtype.kind=="S":chars=[v.decode("utf-8",errors="strict") for v in chars]
        require(all(len(v)==1 for v in chars),"Non-scalar OASBUD patient ID")
        value="".join(chars)
    else:
        raise ValueError("Missing or malformed OASBUD patient ID")
    if isinstance(value,bytes):value=value.decode("utf-8",errors="strict")
    require(isinstance(value,(str,int,float)) and not isinstance(value,bool),
            "Missing or malformed OASBUD patient ID")
    if isinstance(value,float):
        require(np.isfinite(value) and value.is_integer(),"Invalid numeric OASBUD patient ID")
        value=int(value)
    key=unicodedata.normalize("NFKC",str(value)).strip().casefold()
    require(key and key not in ("nan","none","null","<missing>"),"Missing OASBUD patient ID")
    return key

def oasbud_groups(cases):
    # The paper reports 100 lesions in 78 women, NOT 100 distinct patients.
    # Keep every lesion record and both views; assign repeated IDs one group.
    ids=[published_patient_id(getattr(r,"id",None)) for r in cases]
    counts=Counter(ids)
    aliases={v:f"patient{i:03d}" for i,v in enumerate(counts)}
    n=len(counts)
    return [aliases[v] for v in ids],dict(
        grouping_rule=GROUPING,source_reported_patients=REPORTED_PATIENTS,
        published_id_groups=n,patient_count_matches_source=n==REPORTED_PATIENTS,
        group_bootstrap_allowed=n==REPORTED_PATIENTS,
        grouping_status=("published_id_count_matches_source" if n==REPORTED_PATIENTS
                         else "provisional_id_groups_count_mismatch"),
        lesion_records_per_id_histogram={str(k):v for k,v in sorted(Counter(counts.values()).items())},
        grouping_caveat="Published IDs grouped by normalized exact equality; no fuzzy aliases. Count match is not proof of identity. If count differs from the paper, ID-group metrics are descriptive and group bootstrap intervals are withheld.")

def convert_oasbud(path,root):
    from protocol_v2.files import Sample
    root.mkdir(parents=True,exist_ok=True)
    data=loadmat(path,squeeze_me=True,struct_as_record=False)
    require("data" in data,"Unexpected MATLAB layout (expected data struct)")
    cases=np.asarray(data["data"],dtype=object).ravel()
    require(len(cases)==100,"Expected 100 lesion records")
    aliases,grouping=oasbud_groups(cases)
    samples=[];groups={}
    for i,r in enumerate(cases):
        # Unique lesion/view filenames, separate patient-group identifier.
        group=aliases[i]
        for k in (1,2):
            rf=np.asarray(getattr(r,f"rf{k}"))
            roi=np.asarray(getattr(r,f"roi{k}"))
            require(roi.shape==rf.shape and np.isin(roi,[0,1]).all() and roi.any(),"Unexpected/empty RF ROI")
            im=reconstruct(rf)
            ma=Image.fromarray(roi.astype(np.uint8)*255).resize(im.size,Image.Resampling.NEAREST)
            require(np.asarray(ma).any(),"ROI vanished during physical aspect conversion")
            name=f"case{i:03d}_view{k}"
            img=root/(name+".png"); mask=root/(name+"_mask.png")
            im.save(img);ma.save(mask)
            samples.append(Sample(name,str(img),[str(mask)],"lesion"))
            groups[name]=group
    return samples,groups,dict(dataset="oasbud",source=URL,doi=DOI,license="CC BY-NC 4.0",
        archive_sha256=digest(path),archive_md5=MD5,conversion=CONVERSION,
        images=200,cases=100,lesion_records=100,normal_images=0,independent_normal_endpoint=False,
        **grouping)

def load_authorized(manifest):
    """Strict explicit manifest; data not bundled/redistributed. No label guessing."""
    from protocol_v2.files import Sample
    import pandas as pd
    m=json.loads(manifest.read_text())
    for k in ("dataset","source","license","cohort_provenance","untouched_attestation","patient_ids_confirmed","csv"):
        require(k in m and bool(m[k]),"Missing independent manifest "+k)
    require(m["untouched_attestation"] is True and m["patient_ids_confirmed"] is True,
            "Independent approval and case IDs required")
    require(m["dataset"] not in ("busi","busbra","breast","bus_uclm","oasbud"),"Reserved domain name")
    f=(manifest.parent/m["csv"]).resolve()
    q=pd.read_csv(f,dtype=str,keep_default_na=False)
    require(set(q.columns)=={"image_id","case_id","image_path","mask_path","label"},
            "CSV must have image_id,case_id,image_path,mask_path,label")
    require(len(q)>0 and not q.image_id.duplicated().any() and (q!="").all().all()
            and q.label.isin(["normal","lesion"]).all(),"Incomplete independent cohort")
    samples=[];groups={};hashes=[]
    for r in q.itertuples(index=False):
        im=(f.parent/r.image_path).resolve();ma=(f.parent/r.mask_path).resolve()
        require(im.is_file() and ma.is_file(),"Missing authorized image or mask")
        with Image.open(im) as x,Image.open(ma) as y:
            a=np.asarray(y.convert("L"))
            require(x.size==y.size and np.isin(a,[0,255]).all()
                    and bool(a.any())==(r.label=="lesion"),"Invalid mask geometry/label; no inferred normals")
        samples.append(Sample(r.image_id,str(im),[str(ma)],r.label));groups[r.image_id]=r.case_id
        hashes.append([r.image_id,r.case_id,digest(im),digest(ma)])
    return samples,groups,dict(dataset=m["dataset"],source=m["source"],license=m["license"],
        cohort_provenance=m["cohort_provenance"],manifest_sha256=digest(manifest),
        csv_sha256=digest(f),content_sha256=hashlib.sha256(json.dumps(sorted(hashes)).encode()).hexdigest(),
        images=len(q),cases=q.case_id.nunique(),normal_images=int(q.label.eq("normal").sum()),
        independent_normal_endpoint=bool(q.label.eq("normal").any()))
