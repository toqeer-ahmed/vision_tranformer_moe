"""Transfer *only* sealed, pre-policy development caches from the interrupted run."""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from selective_research.run import digest
from .cache_reader import read_localizer,READER_ID
from .policy import require
from multidomain_research.development import SEEDS
from multidomain_research.policy import DOMAINS

ORIGIN_COMMIT="3cb05f6d0db7edf1458e5f5d4d9fe71071f11548"

def read(p):return json.loads(p.read_text())

def check_files(folder,meta,expected):
    require(set(meta["files"])==set(expected),"Unexpected cache payload set")
    for n,h in meta["files"].items():
        p=folder/n
        require(not p.is_symlink() and p.is_file() and digest(p)==h,"Source cache checksum mismatch: "+str(p))

def inspect(origin,new_plan):
    """Caller holds origin/full/.lock. No modification to the origin."""
    root=origin/"full";p=root/"plan.json";old=read(p)
    require(old["commit"]==ORIGIN_COMMIT,"This migration is only for the diagnosed original revision")
    require(old["study"]=="failure-aware-v1","Wrong origin study")
    # No scientific setting or runtime environment change allowed.
    compare=dict(new_plan)
    compare.pop("csv_reader",None);compare.pop("cache_migration",None)
    compare["commit"]=old["commit"];compare["code_sha256"]=old["code_sha256"]
    require(old==compare,"Original frozen settings differ from corrected run")
    smoke=read(origin/"smoke"/"manifest.json");rt=read(root/"runtime.json")
    require(smoke==dict(status="smoke_passed",plan=old,runtime=rt),"Original smoke/runtime mismatch")
    for f in ("policy_seal.json","cohort_seal.json","action_seal.json","return/manifest.json"):
        require(not (root/f).exists(),"Original run reached policy/independent stage; this migration is not valid")
    private=root/"private";headseal=read(root/"head_seal.json")
    expected_heads={f"{s}/{f}" for s in SEEDS for f in range(5)}
    require(set(headseal)==expected_heads,"Original head seal incomplete")
    bundles=[];counts={}
    for s in SEEDS:
        for f in range(5):
            folder=private/"heads"/f"fold{f}_seed{s}"
            mark=folder/"complete.json";meta=read(mark)
            require(meta==headseal[f"{s}/{f}"] and meta["seed"]==s and meta["fold"]==f
                    and meta["epochs_limit"]==old["epochs"] and not meta["smoke"],"Head seal mismatch")
            check_files(folder,meta,["best.pt","history.csv"])
            bundles.append((folder.relative_to(private),["best.pt","history.csv","complete.json"]))
    for ds in DOMAINS:
        count=0
        for mark in sorted((private/"dev_candidates"/ds).glob("*/complete.json")):
            folder=mark.parent;k=folder.name
            require(re.fullmatch(r"[0-9a-f]{24}",k) is not None,"Unexpected source scan identifier")
            meta=read(mark);check_files(folder,meta,["localizer.csv"])
            r=read_localizer(folder/"localizer.csv",True)
            require(r.dataset.eq(ds).all() and r.image.eq(k).all() and not r.duplicated(["seed","fold"]).any(),"Source localizer cache identity mismatch")
            require(set(r.seed)==set(SEEDS) and r.fold.between(0,4).all(),"Source localizer seed/fold mismatch")
            if ds=="busi":require(len(r)==3 and r.fold.nunique()==1,"BUSI source fold mismatch")
            else:require(len(r)==15 and r.fold.nunique()==5,"External development fold mismatch")
            bundles.append((folder.relative_to(private),["localizer.csv","complete.json"]));count+=1
        counts[ds]=count
    # Hash every sealed file, but export only aggregate counts + digest, not scan identifiers.
    items=[(str(rel/n),digest(private/rel/n)) for rel,names in bundles for n in names]
    summary=dict(origin_commit=old["commit"],origin_plan_sha256=digest(p),origin_code_sha256=old["code_sha256"],
        origin_head_seal_sha256=digest(root/"head_seal.json"),origin_runtime_sha256=digest(root/"runtime.json"),
        heads=len(expected_heads),development_recovery=counts,cache_payload_inventory_sha256=hashlib.sha256(
          json.dumps(items,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
        reason="Repeated SIGSEGV in pandas C CSV parser during development cache replay",
        reader=READER_ID)
    return summary,rt,bundles,items

def transfer(origin,target,bundles,items):
    src=origin/"full"/"private";dst=target/"private"
    hashes=dict(items)
    for rel,names in bundles:
        folder=dst/rel;folder.mkdir(parents=True,exist_ok=True)
        # Marker copied last. Never overwrite a previously completed different cache.
        if (folder/"complete.json").exists():
            require(all((folder/n).is_file() and digest(folder/n)==hashes[str(rel/n)] for n in names),
                    "Destination sealed cache differs from origin")
            continue
        for name in names:
            p=src/rel/name;out=folder/name;tmp=out.with_name(out.name+".migration.tmp")
            shutil.copyfile(p,tmp)
            require(digest(tmp)==hashes[str(rel/name)],"Copied file checksum mismatch")
            os.replace(tmp,out)
    print("Imported",len(bundles),"checksum-verified cache bundles; original remains unchanged.",flush=True)
