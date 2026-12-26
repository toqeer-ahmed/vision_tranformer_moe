"""Remote experiment: freeze validation-only confidence gates, compare two generators and SAM variants."""
import argparse
import copy
import gc
import fcntl
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from protocol_v2 import train
from protocol_v2.files import discover_samples
from protocol_v2.evaluate import make_eval_loader
from protocol_v2.splits import load_split, select_fold
from protocol_v2.provenance import environment_info,git_info
from sam_research import remote_gpu as old
from sam_research.evaluation import image_record
from .policy import calibrate, confidence, gate, THRESHOLDS, DICE_TOL, DETECTION_TOL, MARGIN, MIN_PIXELS, CONSISTENCY_IOU, AREA_RANGE
from .worker import dump, digest, csv_out, record, SAM3_SOURCE
from .analysis import validate_and_combine, write_analysis, report_table

REPO=Path(__file__).resolve().parents[1]
GENERATORS=("swin_vanilla","resnet50_unet")
MODELS=("boxfill_box","boxfill_ellipse","sam_vit_h","medsam_vit_b","sam2.1_hiera_large","sam3")
EXPECTED={"busi":(780,647),"busbra":(1875,1875),"breast":(256,252),"bus_uclm":(670,260)}
PRIOR=REPO/"research_audit/sam_refinement_2026_12_27/prior_manifest.json"


def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def alias(salt, ds, kind, val):
    return hashlib.sha256((salt+"|"+ds+"|"+kind+"|"+str(val)).encode()).hexdigest()[:24]


def code_signature():
    paths=sorted(p for p in (REPO/"confidence_research").glob("*.py"))
    paths+=sorted((REPO/"models").rglob("*.py"))
    paths+=sorted((REPO/"configs/protocol_v2").glob("*.yaml"))
    return hashlib.sha256((old.signature()+"".join(digest(p) for p in paths)).encode()).hexdigest()


def resnet_init(weights, download):
    from torchvision.models import ResNet50_Weights
    from urllib.parse import urlparse
    url=ResNet50_Weights.IMAGENET1K_V1.url
    name=Path(urlparse(url).path).name
    dest=weights/name
    if not dest.exists():
        require(download,"Missing cached ResNet weights; enable downloads")
        torch.hub.load_state_dict_from_url(url,model_dir=str(weights),check_hash=True,map_location="cpu")
    require(dest.is_file() and digest(dest).startswith(name.split("-")[-1].split(".")[0]),"ResNet initial weight checksum mismatch")
    return dest


def prior_folder(previous,k,split,init):
    if previous is None or not PRIOR.exists():
        return None
    prior=json.loads(PRIOR.read_text())
    require(digest(split)==prior["split_sha256"],"Prior screened split differs; do not reuse checkpoint")
    folder=previous/"replacement"/"swin_vanilla"/f"fold{k}_seed42"
    if not all((folder/name).is_file() for name in ("best_model.pth","config_resolved.yaml","run_metadata.json","history.csv")):
        return None
    g=next(x for x in prior["generators"] if x["fold"]==k)
    require(digest(folder/"best_model.pth")==g["checkpoint_sha256"] and
            digest(folder/"config_resolved.yaml")==g["config_sha256"],
            f"Prior fold {k} checkpoint/config hash inconsistent with audited ZIP; disable recovery or restore original files")
    cfg,meta=old.validate_fold(folder,k,False,split)
    require(meta is not None and meta["best_epoch"]==g["best_epoch"],"Prior checkpoint metadata mismatch")
    # The historical run used the same pinned initialization.
    require(old.files_digest(sorted(p for p in init.iterdir() if p.is_file()))==prior["weights"]["swin_initial"],
            "Initial Swin weights differ from prior manifest")
    return folder


def train_or_recover(root,ds_dir,split,gen,seed,k,init,smoke,previous):
    actual=prior_folder(previous,k,split,init) if gen=="swin_vanilla" and seed==42 and not smoke else None
    folder=root/"training"/gen/f"fold{k}_seed{seed}"
    cfg=train.load_config(str(REPO/"configs/protocol_v2"/(gen+".yaml")))
    cfg["data"].update(busi_dir=str(ds_dir),split_file=str(split))
    cfg["external"]=[]
    cfg["training"]["num_workers"]=0
    cfg["model"]["backbone" if gen=="swin_vanilla" else "weights"]=str(init)
    if actual:
        return actual,True
    if not (folder/"run_metadata.json").exists():
        original=train.get_transforms
        def seeded(size):
            tf,val=original(size)
            tf.set_random_seed(seed)
            return tf,val
        try:
            train.get_transforms=seeded
            train.run(cfg,k,seed,str(root/"training"),overwrite=folder.exists(),
                      smoke={"epochs":1,"limit_batches":1} if smoke else None)
        finally:
            train.get_transforms=original
    meta=json.loads((folder/"run_metadata.json").read_text())
    require(meta["architecture"]==gen and meta["seed"]==seed and meta["fold"]==k
            and meta["split_sha256"]==digest(split) and meta["smoke_test"]==smoke,"Invalid resume metadata")
    saved=yaml.safe_load((folder/"config_resolved.yaml").read_text())
    # Temporary extraction paths vary on resume, so compare effective model/recipe only.
    require(saved["model"]==cfg["model"] and saved["training"]==cfg["training"]
            and saved["data"]["img_size"]==224 and saved["external"]==[],"Resume config changed")
    return folder,False


@torch.no_grad()
def infer(model, samples, device):
    for batch in make_eval_loader(samples,224,16,0):
        with torch.autocast(device_type="cuda",enabled=device.type=="cuda"):
            logits=model(batch["image"].to(device))
        logits=logits.float()
        for i,gt in enumerate(batch["mask"]):
            up=F.interpolate(logits[i:i+1],size=gt.shape,mode="bilinear",align_corners=False)
            prob=up.softmax(dim=1)[0,1].cpu().numpy()
            raw=(up.argmax(dim=1)[0]==1).cpu().numpy()
            yield batch["id"][i],gt>0,raw,confidence(prob,raw)


def generator(root,folder,reused,gen,seed,k,init,samples,cases,folds,parts,salt,flagged,hd95):
    target=root/"predictions"/gen/f"fold{k}_seed{seed}"
    target.mkdir(parents=True,exist_ok=True)
    ckpt=folder/"best_model.pth"
    identity=dict(checkpoint_sha256=digest(ckpt),config_sha256=digest(folder/"config_resolved.yaml"),reused=reused)
    marker=target/"complete.json"
    if marker.exists():
        info=json.loads(marker.read_text())
        require(info["identity"]==identity,"Generator checkpoint changed")
        for name,sha in info["files"].items():
            require(digest(target/name)==sha,"Generator evidence missing/changed")
        return info
    cfg=yaml.safe_load((folder/"config_resolved.yaml").read_text())
    mc=dict(cfg["model"],pretrained=False)
    if gen=="swin_vanilla":
        mc["backbone"]=str(init)
    state=torch.load(ckpt,map_location="cpu",weights_only=True)
    require(state["selection_metric"]=="img_dice_lesion","Invalid checkpoint selection")
    device=torch.device("cuda")
    model=train.build_model(mc)
    model.load_state_dict(state["state_dict"],strict=True)
    model.to(device).eval()
    del state
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    validation=[]
    for key,gt,raw,score in infer(model,parts["val"],device):
        validation.append(dict(role="validation",image=alias(salt,"busi","image",key),confidence=score,
                               **image_record(raw,gt,False)))
    threshold,grid=calibrate(validation)
    csv_out(target/"validation.csv",validation)
    csv_out(target/"threshold_grid.csv",grid)
    files={}
    for ds,scans in samples.items():
        subset=[s for s in scans if ds!="busi" or folds[s.sample_id]==k]
        dest=target/ds;dest.mkdir(exist_ok=True)
        rows=[]; entries=[]
        for key,gt,raw,score in infer(model,subset,device):
            ident=alias(salt,ds,"image",key)
            path=dest/(ident+".png")
            Image.fromarray(raw.astype(np.uint8)*255).save(path)
            files[str(path.relative_to(target))]=digest(path)
            case=cases[ds][key]
            entry=dict(dataset=ds,image=ident,case=alias(salt,ds,"case",case),
                       overlap_flagged_case=int(case in flagged.get(ds,set())),
                       generator=gen,seed=seed,fold=k,confidence=score,threshold=threshold,raw_path=str(path))
            entries.append({**entry})
            for method,mask in [("raw",raw),("gate_only",gate(raw,score,threshold))]:
                rows.append(record(mask,gt,entry,method,"none",hd95=hd95))
        csv_out(target/(ds+".csv"),rows)
        dump(target/(ds+"_entries.json"),entries)
        for name in (ds+".csv",ds+"_entries.json"):
            files[name]=digest(target/name)
    for name in ("validation.csv","threshold_grid.csv"):
        files[name]=digest(target/name)
    meta=json.loads((folder/"run_metadata.json").read_text())
    history=pd.read_csv(folder/"history.csv")
    require(int(history.loc[history.val_img_dice_lesion.idxmax(),"epoch"])==meta["best_epoch"],
            "Selected checkpoint is not the validation maximum")
    info=dict(identity=identity,gen=gen,seed=seed,fold=k,threshold=threshold,
              best_epoch=meta["best_epoch"],parameters=meta["parameters_total"],
              training_seconds=meta["wall_time_s"],generation_seconds=time.perf_counter()-start,
              peak_mib=torch.cuda.max_memory_allocated()/2**20,files=files,
              training_git={k:meta["git"].get(k) for k in ("commit","dirty")})
    dump(marker,info)
    del model
    gc.collect();torch.cuda.empty_cache()
    return info


def main():
    p=argparse.ArgumentParser()
    for name in ("cache","weights","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--previous",type=Path)
    p.add_argument("--sam3-python",type=Path)
    p.add_argument("--sam3-checkpoint",type=Path)
    p.add_argument("--mode",choices=("full","smoke"),required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[42])
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--download",action="store_true")
    p.add_argument("--hd95",action="store_true")
    a=p.parse_args()
    require(torch.cuda.is_available(),"Use the CUDA virtual environment")
    require(len(set(a.seeds))==len(a.seeds) and all(s>=0 for s in a.seeds),"Invalid seeds")
    require(len(set(a.models))==len(a.models),"Repeated model name")
    root=a.output.expanduser().resolve()/a.mode
    require(not root.is_relative_to(REPO),"Output must be private, outside the repository")
    train.set_seed(42)
    status=git_info()
    require(status["commit"] is not None,"Run from the Git checkout")
    if status["dirty"]:
        print("WARNING: checkout is dirty; recorded as exploratory. Do not use for confirmatory publication.",flush=True)
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    run_lock=(root/".experiment.lock").open("a")
    try:
        fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another experiment owns this output directory")
    a.weights.mkdir(parents=True,exist_ok=True);a.cache.mkdir(parents=True,exist_ok=True)
    smoke=a.mode=="smoke"
    with tempfile.TemporaryDirectory(dir=root) as work:
        dirs,samples,cases,folds,fingerprint,split,cohorts=old.public_inputs(a.cache,Path(work),root,smoke,False,a.download)
        split_hash=digest(split)
        if PRIOR.exists():
            require(split_hash==json.loads(PRIOR.read_text())["split_sha256"],"Frozen split does not match audited experiment")
        prior_ok=not smoke and a.previous is not None and a.previous.is_dir()
        initial={"swin_vanilla":old.swin_init(a.weights,a.download),
                 "resnet50_unet":resnet_init(a.weights,a.download)}
        cfgs={};weights={}
        for name in a.models:
            if name=="sam3":
                cfg=yaml.safe_load((REPO/"sam_research/configs/models/sam3.yaml").read_text())
                if a.sam3_checkpoint:
                    cfg["checkpoint"]=str(a.sam3_checkpoint.expanduser().resolve())
                    require(Path(cfg["checkpoint"]).is_file(),"SAM 3 checkpoint path does not exist")
                cfgs[name]=cfg
            else:
                cfgs[name],weights[name]=old.config_for(name,a.weights,a.download)
        prior_hashes={}
        if prior_ok and 42 in a.seeds:
            for k in range(5):
                recovered=prior_folder(a.previous,k,split,initial["swin_vanilla"])
                if recovered is not None:
                    prior_hashes[str(k)]=digest(recovered/"best_model.pth")
        plan=dict(mode=a.mode,seeds=a.seeds,models=a.models,generators=list(GENERATORS),split_sha256=split_hash,
                  dataset_fingerprint=fingerprint,cohorts=cohorts,code_sha256=code_signature(),
                  commit=status["commit"],environment=environment_info(),
                  package_versions=old.versions(),weights=weights,
                  initial_swin=old.files_digest(sorted(p for p in initial["swin_vanilla"].iterdir() if p.is_file())),
                  initial_resnet=digest(initial["resnet50_unet"]),recovery=prior_hashes,
                  hd95=a.hd95,thresholds=list(THRESHOLDS),dice_tolerance=DICE_TOL,detection_tolerance=DETECTION_TOL,
                  agreement_iou=CONSISTENCY_IOU,area_range=list(AREA_RANGE),margin=MARGIN,min_pixels=MIN_PIXELS,
                  sam3_source=SAM3_SOURCE,sam3_explicit_weight=digest(a.sam3_checkpoint) if a.sam3_checkpoint else None,
                  interpretation="Exploratory: all four cohorts have been inspected previously. Conditional patient intervals only.")
        lock=root/"plan.json"
        if lock.exists():
            require(json.loads(lock.read_text())==plan,"Plan changed. Use another output directory instead of mixing runs.")
        else:
            require(not (root/"training").exists() and not (root/"predictions").exists(),"Untracked previous results")
            dump(lock,plan)
        salt_file=root/"private_alias_key.txt"
        if not salt_file.exists():
            salt_file.write_text(secrets.token_hex(32));salt_file.chmod(0o600)
        salt=salt_file.read_text()
        flagged={}
        for ds,_,key in json.loads((root/"private_overlap_candidates.json").read_text()):
            if key in cases[ds]:
                flagged.setdefault(ds,set()).add(cases[ds][key])
        full_busi=discover_samples(dirs["busi"])
        split_obj=load_split(split)
        infos=[];base_paths=[];jobs={ds:{s.sample_id:dict(image_path=s.image_path,mask_paths=s.mask_paths,entries=[])
                                        for s in scans} for ds,scans in samples.items()}
        for gen in GENERATORS:
            for seed in a.seeds:
                for k in range(5):
                    folder,reused=train_or_recover(root,dirs["busi"],split,gen,seed,k,initial[gen],smoke,a.previous if prior_ok else None)
                    info=generator(root,folder,reused,gen,seed,k,initial[gen],samples,cases,folds,
                                   select_fold(split_obj,k,full_busi),salt,flagged,a.hd95)
                    target=root/"predictions"/gen/f"fold{k}_seed{seed}"
                    infos.append((info,target,folder))
                    for ds in samples:
                        base_paths.append(target/(ds+".csv"))
                        by_id={alias(salt,ds,"image",key):key for key in jobs[ds]}
                        for e in json.loads((target/(ds+"_entries.json")).read_text()):
                            jobs[ds][by_id[e["image"]]]["entries"].append(e)
        for ds,lookup in jobs.items():
            for key,j in lookup.items():
                require(len(j["entries"])==len(GENERATORS)*len(a.seeds)*(1 if ds=="busi" else 5),
                        "Incorrect number of paired generators")
        generator_signature=hashlib.sha256(json.dumps([{"identity":i["identity"],"files":i["files"]}
                                               for i,_,_ in infos],sort_keys=True).encode()).hexdigest()
        worker_plan=dict(plan_sha=digest(lock)+":"+generator_signature,models=cfgs,jobs={ds:list(v.values()) for ds,v in jobs.items()},hd95=a.hd95)
        task=root/"private_job.json"
        dump(task,worker_plan)
        paths=list(base_paths);completed=[];missing={};profiles=[]
        for name in a.models:
            worker=root/"foundation"/name
            python=str(a.sam3_python) if name=="sam3" and a.sam3_python else sys.executable
            cmd=[python,"-u","-m","confidence_research.worker","--plan",str(task),"--model",name,"--out",str(worker)]
            if not a.download:
                cmd.append("--offline")
            # A missing gated model does not discard completed comparisons.
            try:
                safe_env=dict(os.environ,NO_ALBUMENTATIONS_UPDATE="1")
                subprocess.run(cmd,cwd=REPO,env=safe_env,check=True)
                for ds in samples:
                    require(digest(worker/(ds+".csv"))==json.loads((worker/(ds+".json")).read_text())["sha256"],"Worker hash mismatch")
                paths.extend(worker/(ds+".csv") for ds in samples)
                completed.append(name)
                for ds in samples:
                    profiles.append(dict(model=name,dataset=ds,**json.loads((worker/(ds+".json")).read_text())))
            except (subprocess.CalledProcessError,OSError,RuntimeError,KeyError,ValueError) as exc:
                missing[name]=f"{type(exc).__name__}: worker failed or incomplete; see server log"
                print("Incomplete arm:",name,missing[name],flush=True)
        expected=sum(len(j["entries"]) for lookup in jobs.values() for j in lookup.values())
        all_rows=validate_and_combine(paths,expected)
        required={("none","raw"),("none","gate_only")}|{(n,v) for n in completed for v in ("ungated","gated","consistency")}
        require(set(zip(all_rows.foundation,all_rows.method))==required,"Missing result arm")
        if not smoke:
            base=all_rows[(all_rows.foundation=="none")&(all_rows.method=="raw")]
            for ds,(n,les) in EXPECTED.items():
                q=base[base.dataset==ds].drop_duplicates("image")
                require(len(q)==n and (q.gt_area>0).sum()==les,"Dataset coverage mismatch")
        export=root/"return"
        if export.exists():
            shutil.rmtree(export)
        export.mkdir()
        all_rows.to_csv(export/"per_image.csv",index=False)
        summary=write_analysis(export,all_rows,smoke)
        if not smoke and 42 in a.seeds:
            baseline=all_rows[(all_rows.generator=="swin_vanilla")&(all_rows.seed==42)&
                              (all_rows.foundation=="none")&(all_rows.method=="raw")&(all_rows.gt_area>0)]
            observed=baseline.groupby(["dataset","image"]).dice.mean().groupby("dataset").mean()*100
            archived=pd.read_csv(PRIOR.with_name("prior_comparison.csv"))
            archived=archived[archived.model=="swin"].set_index("dataset").lesion_dice_pct
            pd.DataFrame({"current_dice_pct":observed,"archived_dice_pct":archived,
                          "difference_pp":observed-archived}).to_csv(export/"prior_swin_reproduction.csv")
        calibrations=[]; grids=[]; histories=[]; generator_info=[]
        for info,target,folder in infos:
            cols={k:info[k] for k in ("gen","seed","fold")}
            calibrations.append(pd.read_csv(target/"validation.csv").assign(**cols))
            grids.append(pd.read_csv(target/"threshold_grid.csv").assign(**cols,selected=lambda x:x.threshold==info["threshold"]))
            histories.append(pd.read_csv(folder/"history.csv").assign(**cols))
            generator_info.append({k:v for k,v in info.items() if k!="files"})
        pd.concat(calibrations,ignore_index=True).to_csv(export/"validation_scores.csv",index=False)
        pd.concat(grids,ignore_index=True).to_csv(export/"calibration_grid.csv",index=False)
        pd.concat(histories,ignore_index=True).to_csv(export/"training_history.csv",index=False)
        pd.DataFrame(profiles).to_csv(export/"timing.csv",index=False)
        manifest=dict(**plan,dirty=git_info()["dirty"],generator_signature=generator_signature,completed_models=completed,incomplete_models=missing,
                      generator_details=generator_info,worker_provenance={n:json.loads((root/"foundation"/n/"worker_plan.json").read_text()) for n in completed},
                      total_rows=len(all_rows),status="partial" if missing else "complete")
        dump(export/"manifest.json",manifest)
        (export/"RESULTS.md").write_text("# "+("SMOKE ONLY" if smoke else "Exploratory confidence-aware comparison")+"\n\n"
                 +"Missing arms: "+str(list(missing))+"\n\n"
                 +"Each image contributes once after averaging scores across available folds and seeds. No ensemble masks. "
                 +"Confidence thresholds calibrated on inner BUSI validation only; all test cohorts are previously inspected. "
                 +"Patient-level intervals are conditional, unadjusted, and not proof of clinical utility.\n\n"+report_table(summary)+"\n",encoding="utf8")
        dump(export/"checksums.json",{f.name:digest(f) for f in sorted(export.iterdir())})
        archive=root/("RETURN_confidence_"+a.mode+("_partial" if missing else "")+".zip")
        temp=archive.with_suffix(".tmp")
        with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED) as z:
            for f in sorted(export.iterdir()):
                z.write(f,f.name)
        temp.replace(archive)
        print("Private return ZIP:",archive,"sha256",digest(archive),flush=True)
        if missing:
            print("Partial results. Fix missing worker access/environment and rerun with identical settings.",flush=True)

if __name__=="__main__":
    main()
